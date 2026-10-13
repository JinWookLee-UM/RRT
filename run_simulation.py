import pickle
from multiprocessing import Pool, cpu_count
import numpy as np
from tqdm import tqdm
from rrtree import RRTree, randomForest
from utils import compute_r_squared
from sklearn.metrics import roc_auc_score
import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from baselines import standard_baselines, auc_vs_noise   # published baselines: standard MDI + MDI-oob
try:
    import shap                              # only used by old baseline funcs; optional
except ImportError:
    shap = None


def _compute_mdi_oob_sklearn(forest, X, y):
    n, p = X.shape
    importances = np.zeros(p)
    n_trees = len(forest.estimators_)

    for tree_idx, tree in enumerate(forest.estimators_):
        in_bag = forest.estimators_samples_[tree_idx]
        oob_idx = np.setdiff1d(np.arange(n), in_bag)

        if len(oob_idx) == 0:
            continue

        X_oob = X[oob_idx]
        y_oob = y[oob_idx]

        tree_ = tree.tree_
        feature = tree_.feature           # shape: (n_nodes,); -2 at leaves
        threshold = tree_.threshold       # shape: (n_nodes,)
        children_left = tree_.children_left   # -1 at leaves
        children_right = tree_.children_right
        value = tree_.value[:, 0, 0]     # mean response at each node

        tree_contrib = np.zeros(p)

        for i in range(len(oob_idx)):
            x = X_oob[i]
            node = 0
            while children_left[node] != -1:  # not a leaf
                feat = feature[node]
                child = children_left[node] if x[feat] <= threshold[node] else children_right[node]
                tree_contrib[feat] += (value[child] - value[node]) * y_oob[i]
                node = child

        tree_contrib /= len(oob_idx)
        importances += tree_contrib

    return importances / n_trees


def _draw_X(n):
      return np.column_stack([
          np.random.binomial(1, 0.5, size=n),
          np.random.randint(0, 4, size=n),
          np.random.randint(0, 10, size=n),
          np.random.randint(0, 20, size=n),
          np.random.randint(0, 40, size=n),
          np.random.normal(0, 1, size=n),
          np.random.normal(0, 1, size=n)
      ])
def _signal_A(X, rho):
    return rho * (2 * X[:, 0] - 1)

def _signal_B(X):
    Z1 = 2 * X[:, 0] - 1
    Z3 = 2 * (X[:, 2] >= 5) - 1
    Z6 = 2 * (X[:, 5] > 0) - 1
    return 0.5 * Z1 + 0.4 * Z3 + 0.3 * Z6

# Simulation setting 0
def generate_simulation_data0(n, sigma):
    X = _draw_X(n)
    y = np.random.normal(0, sigma, size=n)                               
                                                                            
    X_test = _draw_X(n)                                                                      
    y_test = np.random.normal(0, sigma, size=n)
                                                                            
    return X, y, X_test, y_test


def generate_simulation_dataA(n, sigma, rho):
    X = _draw_X(n)
    y = _signal_A(X, rho) + np.random.normal(0, sigma, size=n)
    X_test = _draw_X(n)
    y_test = _signal_A(X_test, rho) + np.random.normal(0, sigma, size=n)
    return X, y, X_test, y_test


def generate_simulation_dataB(n, sigma):
    X = _draw_X(n)
    y = _signal_B(X) + np.random.normal(0, sigma, size=n)
    X_test = _draw_X(n)
    y_test = _signal_B(X_test) + np.random.normal(0, sigma, size=n)
    return X, y, X_test, y_test




def generate_simulation_data1(n, sigma):                             
    X1 = np.random.binomial(1, 0.5, size = n)                                   
    X2 = np.random.randint(0, 4, size = n)
    X3 = np.random.randint(0, 10, size = n)                                     
    X4 = np.random.randint(0, 20, size = n)
    X5 = np.random.randint(0, 40, size = n)
    X6 = np.random.normal(0,1, size = n)
    X7 = np.random.normal(0,1,size = n)
    X8 = 0.8 * X7 + np.sqrt(1 - 0.8**2) * np.random.normal(0,1,size = n)
                                                                                
    X = np.column_stack([X1, X2, X3, X4, X5, X6, X7])
    y = 0.1 * X1 / np.std(X1) + 0.3 * X3 / np.std(X3) + 0.5 * X5 / np.std(X5) + np.random.normal(0,sigma, size = n)                     
                                                                                
    X_test = np.column_stack([                                                                                     
          np.random.binomial(1, 0.5, size=n),                                   
          np.random.randint(0, 4, size=n),                                      
          np.random.randint(0, 10, size=n),                                     
          np.random.randint(0, 20, size=n),
          np.random.randint(0, 40, size = n),
          np.random.normal(0,1,size = n),
          np.random.normal(0,1,size = n)                                     
      ])
    y_test = 0.1 * X_test[:, 0] / np.std(X_test[:, 0]) + 0.3 * X_test[:, 2] / np.std(X_test[:, 2]) + 0.5 * X_test[:, 4] / np.std(X_test[:, 4]) + np.random.normal(0,sigma, size = n)                                                                        
                                                                                
    return X, y, X_test, y_test



def _compute_auc(relevant_columns, p, results,
                 names=("mdi", "corrected_mdi", "corrected_mdi_bhq", "corrected_mdi_bhq_oob")):

    true_labels = np.array([1 if i in relevant_columns else 0 for i in range(p)])

    aucs = {}
    for name, df in zip(names, results[:len(names)]):

        df_sorted = df.copy()
        df_sorted["FeatureIdx"] = df_sorted["Feature"].str.extract(r"(\d+)").astype(int)
        df_sorted = df_sorted.sort_values("FeatureIdx")
        aucs[name] = roc_auc_score(true_labels, df_sorted["Importance"].to_numpy())

    return aucs




def _importance_vec_to_df(vec):

    feature_names = [f"feature_{i+1}" for i in range(len(vec))]
    order = sorted(enumerate(vec), key=lambda x: x[1], reverse=True)
    return pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in order],
        "Importance": [score for _, score in order],
    })


def _sanity_single_forest(arg):

    (X, y, X_test, y_test, n_estimators, max_features, min_samples_split,
     min_proportion, min_bucket, tau, max_depth, subsamp) = arg

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    ss = X.shape[0]

    # --- RRT filtered methods (on the randomized trees) ---
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau,
        subsamp=subsamp,
    )
    forest.fit(X, y)
    forest.corrected_mdi.to_csv(f"corrected_mdi_samplesize_{ss}_rep_{job_id}.csv", index=False)
    forest.corrected_mdi_oob.to_csv(f"corrected_mdi_oob_samplesize_{ss}_rep_{job_id}.csv", index=False)

    # --- published baselines (standard sklearn forest, same leaf size) ---
    base = standard_baselines(
        X, y,
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float("inf") else max_depth,
    )
    _importance_vec_to_df(base["standard_mdi"]).to_csv(
        f"standard_mdi_samplesize_{ss}_rep_{job_id}.csv", index=False)
    _importance_vec_to_df(base["mdi_oob"]).to_csv(
        f"mdi_oob_samplesize_{ss}_rep_{job_id}.csv", index=False)




def generate_simulation_data2(n, p, sigma, n_signal=5):
    # feature i takes integer values uniform on {0, ..., i+1}: cardinality i+2
    X = np.column_stack([np.random.randint(0, i + 2, size=n) for i in range(p)])
    relevant_columns = list(range(n_signal))   # signal in the low-cardinality features
    signal = sum(X[:, j] / np.std(X[:, j]) for j in relevant_columns)
    y = signal + np.random.normal(0, sigma, size=n)

    X_test = np.column_stack([np.random.randint(0, i + 2, size=n) for i in range(p)])
    signal_test = sum(X_test[:, j] / np.std(X_test[:, j]) for j in relevant_columns)
    y_test = signal_test + np.random.normal(0, sigma, size=n)

    return X, y, X_test, y_test, relevant_columns


def generate_simulation_data_strobl(n, sigma, rho=0.9):
    
    p = 12
    beta = np.array([5, 5, 2, 0, -5, -5, -2, 0, 0, 0, 0, 0], dtype=float)
    relevant_columns = [j for j in range(p) if beta[j] != 0]   # [0, 1, 2, 4, 5, 6]

    # Block correlation: first 4 correlated at rho, rest independent; unit variance.
    Sigma = np.eye(p)
    for i in range(4):
        for j in range(4):
            if i != j:
                Sigma[i, j] = rho

    mean = np.zeros(p)
    X = np.random.multivariate_normal(mean, Sigma, size=n)
    y = X @ beta + np.random.normal(0, sigma, size=n)

    X_test = np.random.multivariate_normal(mean, Sigma, size=n)
    y_test = X_test @ beta + np.random.normal(0, sigma, size=n)

    return X, y, X_test, y_test, relevant_columns


def _auc_single_forest(arg):

    (X, y, X_test, y_test, relevant_columns, n_estimators, max_features,
     min_samples_split, min_proportion, min_bucket, tau, max_depth, subsamp) = arg

    p = X.shape[1]
    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")

    # --- RRT filtered methods (on the randomized trees) ---
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau,
        subsamp=subsamp,
    )
    forest.fit(X, y)

    # --- published baselines (standard sklearn forest, same leaf size) ---
    base = standard_baselines(
        X, y,
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float("inf") else max_depth,
    )

    # --- AUC (relevant vs noise) for all four methods ---
    rrt_auc = _compute_auc(relevant_columns, p,
                           (forest.corrected_mdi, forest.corrected_mdi_oob),
                           names=("corrected_mdi", "corrected_mdi_oob"))
    auc = {
        "standard_mdi":      auc_vs_noise(base["standard_mdi"], set(relevant_columns), p),
        "mdi_oob":           auc_vs_noise(base["mdi_oob"], set(relevant_columns), p),
        "corrected_mdi":     rrt_auc["corrected_mdi"],
        "corrected_mdi_oob": rrt_auc["corrected_mdi_oob"],
    }
    pd.DataFrame({"method": list(auc.keys()), "auc": list(auc.values())}).to_csv(
        f"auc_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)


## _tau_single_tree_mse for full dataset
def _tau_single_tree_mse(arg):
    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    tree = RRTree(
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )

    tree.fit(X, y)
    mse = np.mean((y_test - tree.predict(X_test))**2)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")

    pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"tree_mse_tau_{tau}_rep_{job_id}.csv", index=False)


## _tau_single_tree_mse for subsampling version
def _tau_single_tree_mse(arg):
    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    n = X.shape[0]
    subsample_size = int(np.floor(0.63 * n))
    idxs = np.random.choice(n, subsample_size, replace=False)
    oob_idxs = np.setdiff1d(np.arange(n), idxs)

    tree = RRTree(
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )

    tree.fit(X[idxs], y[idxs])
    mse = np.mean((y[oob_idxs] - tree.predict(X[oob_idxs]))**2)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"tree_mse_tau_{tau}_rep_{job_id}.csv", index=False)

# For full dataset
def _tau_single_forest_mse(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth, subsample = arg

    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau,
        subsamp=subsample,
        compute_pvals=False        # MSE only -> skip the expensive p-value pass + MDI
    )

    forest.fit(X, y)
    mse = np.mean((y_test - forest.predict(X_test))**2)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")

    pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"forest_mse_tau_{tau}_rep_{job_id}.csv", index=False)


def _main_single_forest(arg):

    (X, y, setting, rep, n_estimators, max_features, min_samples_split,
     min_proportion, min_bucket, tau, max_depth, subsamp) = arg

    n, p = X.shape

    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau,
        subsamp=subsamp,
        sub_pvals=False       
    )
    forest.fit(X, y)

    rows = []
    for t, estimator in enumerate(forest.estimators):
        for node in estimator.traverse_internal():
            rows.append((t, node.feature_index, len(node.membership), node.p_val_full,
                         node.p_val_naive, node.impurity_decrease))
    splits = pd.DataFrame(rows, columns=["tree", "feature", "m", "p_val_full",
                                         "p_val_naive", "impurity_decrease"]).assign(rep=rep)
    splits.to_csv(f"splits_{setting}_n_{n}_rep_{rep}.csv", index=False)

    # Filtered MDI: impurity decrease of significant splits, averaged over trees
    significant = splits[splits["p_val_full"] < 0.05]
    filtered_mdi = (significant.groupby("feature")["impurity_decrease"].sum()
                    .reindex(range(p), fill_value=0.0).to_numpy() / n_estimators)

    base = standard_baselines(
        X, y,
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float("inf") else max_depth,
    )
    standard_mdi = base["standard_mdi_raw"]

    def _normalize(v):
        return v / v.sum() if v.sum() > 0 else np.zeros_like(v)

    pd.DataFrame({
        "feature": [f"X{j+1}" for j in range(p)],
        "filtered_mdi": filtered_mdi,
        "filtered_mdi_norm": _normalize(filtered_mdi),
        "standard_mdi": standard_mdi,
        "standard_mdi_norm": _normalize(standard_mdi),
        "mdi_oob": base["mdi_oob"],
    }).assign(rep=rep).to_csv(f"mdi_{setting}_n_{n}_rep_{rep}.csv", index=False)

# # For subsampling version, we will compute OOB MSE instead of test MSE since the test set is not used 
# def _tau_single_forest_mse(arg):
#       X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

#       forest = randomForest(
#           n_estimators=n_estimators,
#           max_features=max_features,
#           min_samples_split=min_samples_split,
#           max_depth=max_depth,
#           min_bucket=min_bucket,
#           min_proportion=min_proportion,
#           tau=tau,
#           subsamp=0.63
#       )

#       forest.fit(X, y)

#       n = X.shape[0]
#       oob_preds = np.zeros(n)
#       num_trees = np.zeros(n)

#       for estimator, oob_index in zip(forest.estimators, forest.oob_indices):
#           oob_preds[oob_index] += estimator.predict(X[oob_index])
#           num_trees[oob_index] += 1

#       valid = num_trees > 0
#       oob_preds[valid] /= num_trees[valid]
#       mse = np.mean((y[valid] - oob_preds[valid])**2)

#       job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
#       pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"forest_mse_tau_{tau}_rep_{job_id}.csv", index=False)


    


def _alt_single_other_forest(arg):

    X, y, X_test, y_test, relevant_columns, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, max_depth, noise_multiplier = arg

    classic_forest = RandomForestRegressor(
        n_estimators = n_estimators,
        max_features = max_features,
        min_samples_split = min_samples_split,
        max_depth = None if max_depth == float('inf') else max_depth,
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count()))
    )

    classic_forest.fit(X, y)

    explainer = shap.TreeExplainer(classic_forest)
    shap_values = explainer.shap_values(X)
    shap_mdi = np.abs(shap_values).mean(axis=0)

    result = permutation_importance(classic_forest, X_test, y_test)
    permimp_mdi = result.importances_mean

    classic_mdi = classic_forest.feature_importances_

    mdi_oob_scores = _compute_mdi_oob_sklearn(classic_forest, X, y)

    true_labels = np.array([1 if i in relevant_columns else 0 for i in range(X.shape[1])])
    classic_auc = roc_auc_score(true_labels, classic_mdi)
    permimp_auc = roc_auc_score(true_labels, permimp_mdi)
    shap_auc = roc_auc_score(true_labels, shap_mdi)
    mdi_oob_auc = roc_auc_score(true_labels, mdi_oob_scores)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    pd.DataFrame({"method": ["naive_mdi", "permutation_importance", "shap_mdi", "mdi_oob_classic"], "auc": [classic_auc, permimp_auc, shap_auc, mdi_oob_auc]}).to_csv(f"baseline_auc_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)
    pd.DataFrame({"method": ["naive_mdi", "permutation_importance", "shap_mdi"], "auc": [classic_auc, permimp_auc, shap_auc]}).to_csv(f"baseline_auc_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False) 
    feature_names = [f"feature_{i+1}" for i in range(len(classic_mdi))]

    classic_mdi = sorted(enumerate(classic_mdi), key = lambda x: x[1], reverse = True)
    permimp_mdi = sorted(enumerate(permimp_mdi), key = lambda x: x[1], reverse = True)
    shap_mdi = sorted(enumerate(shap_mdi), key = lambda x: x[1], reverse = True)
    mdi_oob_sorted = sorted(enumerate(mdi_oob_scores), key = lambda x: x[1], reverse = True)

    classic_mdi_df = pd.DataFrame({"Feature": [feature_names[i] for i, _ in classic_mdi], "Importance": [score for _, score in classic_mdi]})
    permimp_df = pd.DataFrame({"Feature": [feature_names[i] for i, _ in permimp_mdi], "Importance": [score for _, score in permimp_mdi]})
    shap_mdi_df = pd.DataFrame({"Feature": [feature_names[i] for i, _ in shap_mdi], "Importance": [score for _, score in shap_mdi]})
    mdi_oob_df = pd.DataFrame({"Feature": [feature_names[i] for i, _ in mdi_oob_sorted], "Importance": [score for _, score in mdi_oob_sorted]})

    classic_mdi_df["true_label"] = classic_mdi_df["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    permimp_df["true_label"] = permimp_df["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    shap_mdi_df["true_label"] = shap_mdi_df["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    mdi_oob_df["true_label"] = mdi_oob_df["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)

    classic_mdi_df.to_csv(f"naive_mdi_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)
    permimp_df.to_csv(f"permutation_importance_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)
    shap_mdi_df.to_csv(f"shap_mdi_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)
    mdi_oob_df.to_csv(f"mdi_oob_classic_alt_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)

        
       
    



def _alt_single_forest(arg):
    
    X, y, X_test, y_test, relevant_columns, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth, noise_multiplier = arg
    
    true_labels = np.array([1 if i in relevant_columns else 0 for i in range(X.shape[1])])

    # Fit model
    forest = randomForest(
        n_estimators = n_estimators,
        max_features = max_features,
        min_samples_split = min_samples_split,
        max_depth = max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau = tau
    )
    
    forest.fit(X, y)

    r_squared = compute_r_squared(forest, X_test, y_test)

    results = forest.mdi, forest.corrected_mdi, forest.corrected_mdi_bhq, forest.corrected_mdi_bhq_oob ,forest.oob_score, r_squared

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")   
    if relevant_columns is not None:
       auc = _compute_auc(relevant_columns, X.shape[1], results)
       pd.DataFrame({"method": list(auc.keys()), "auc": list(auc.values())}).to_csv(f"auc_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)

    forest.mdi["true_label"] = forest.mdi["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    forest.corrected_mdi["true_label"] = forest.corrected_mdi["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    forest.corrected_mdi_bhq["true_label"] = forest.corrected_mdi_bhq["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)
    forest.corrected_mdi_bhq_oob["true_label"] = forest.corrected_mdi_bhq_oob["Feature"].str.extract(r"(\d+)").squeeze().astype(int).apply(lambda i: 1 if (i-1) in relevant_columns else 0)  

    forest.mdi.to_csv(f"mdi_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)                                                                                                                                   
    forest.corrected_mdi.to_csv(f"corrected_mdi_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)                                                                                                               
    forest.corrected_mdi_bhq.to_csv(f"corrected_mdi_bhq_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)  
    forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)                                                                                                        
    pd.DataFrame({"oob_score": [forest.oob_score], "r_squared": [r_squared]}).to_csv(f"scores_alt_tau_{tau}_rep_{job_id}_noisemultiplier_{noise_multiplier}.csv", index=False)                                                                  
    




def _minbucket_single_forest(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    # RRT forest
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )
    forest.fit(X, y)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    forest.corrected_mdi.to_csv(f"corrected_mdi_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)
    forest.corrected_mdi_bhq.to_csv(f"corrected_mdi_bhq_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)

    # forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_minbucket_{min_bucket}_rep_{job_id}.csv", index = False)

    # Sklearn naive MDI
    classic_forest = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float('inf') else max_depth,
        n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count()))
    )
    classic_forest.fit(X, y)

    classic_mdi = classic_forest.feature_importances_
    feature_names = [f"feature_{i+1}" for i in range(len(classic_mdi))]
    classic_mdi_sorted = sorted(enumerate(classic_mdi), key=lambda x: x[1], reverse=True)
    classic_mdi_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in classic_mdi_sorted],
        "Importance": [score for _, score in classic_mdi_sorted]
    })
    classic_mdi_df.to_csv(f"naive_mdi_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)


def _minbucket_single_forest2(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    # RRT forest
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )
    forest.fit(X, y)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)

    # forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_minbuclet_{min_bucket}_rep_{job_id}.csv", index = False)

    # Sklearn naive MDI
    classic_forest = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float('inf') else max_depth,
        n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count()))
    )
    classic_forest.fit(X, y)

    mdi_oob = _compute_mdi_oob_sklearn(classic_forest, X, y)

    feature_names = [f"feature_{i+1}" for i in range(len(mdi_oob))]
    mdi_oob_sorted = sorted(enumerate(mdi_oob), key=lambda x: x[1], reverse=True)
    mdi_oob_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in mdi_oob_sorted],
        "Importance": [score for _, score in mdi_oob_sorted]
    })
    mdi_oob_df.to_csv(f"mdi_oob_minbucket_{min_bucket}_rep_{job_id}.csv", index=False)


def _samplesize_single_forest(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    # RRT forest
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )
    forest.fit(X, y)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    forest.corrected_mdi.to_csv(f"corrected_mdi_samplesize_{X.shape[0]}_rep_{job_id}.csv", index=False)
    forest.corrected_mdi_bhq.to_csv(f"corrected_mdi_bhq_samplesize_{X.shape[0]}_rep_{job_id}.csv", index=False)

    # forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_minbuclet_{min_bucket}_rep_{job_id}.csv", index = False)

    # Sklearn naive MDI
    classic_forest = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float('inf') else max_depth,
        n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count()))
    )
    classic_forest.fit(X, y)

    classic_mdi = classic_forest.feature_importances_
    feature_names = [f"feature_{i+1}" for i in range(len(classic_mdi))]
    classic_mdi_sorted = sorted(enumerate(classic_mdi), key=lambda x: x[1], reverse=True)
    classic_mdi_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in classic_mdi_sorted],
        "Importance": [score for _, score in classic_mdi_sorted]
    })
    classic_mdi_df.to_csv(f"naive_mdi_samplesize_{X.shape[0]}_rep_{job_id}.csv", index=False)

def _samplesize_single_forest2(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    # RRT forest
    forest = randomForest(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )
    forest.fit(X, y)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_samplesize_{X.shape[0]}_rep_{job_id}.csv", index=False)

    # forest.corrected_mdi_bhq_oob.to_csv(f"corrected_mdi_bhq_oob_minbuclet_{min_bucket}_rep_{job_id}.csv", index = False)

    # Sklearn naive MDI
    classic_forest = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float('inf') else max_depth,
        n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count()))
    )
    classic_forest.fit(X, y)

    mdi_oob = _compute_mdi_oob_sklearn(classic_forest, X, y)

    feature_names = [f"feature_{i+1}" for i in range(len(mdi_oob))]
    mdi_oob_sorted = sorted(enumerate(mdi_oob), key=lambda x: x[1], reverse=True)
    mdi_oob_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in mdi_oob_sorted],
        "Importance": [score for _, score in mdi_oob_sorted]
    })
    mdi_oob_df.to_csv(f"mdi_oob_samplesize_{X.shape[0]}_rep_{job_id}.csv", index=False)



###################################################################################################
# This is for aggregating all p-values to check validity under null
def _single_tree_pvals(arg):
    
    X,y, _,_, _, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

    tree = RRTree(
        max_features=max_features,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau=tau
    )
    
    
    tree.fit(X, y)
    tree.assign_membership()
    tree.compute_p_values()

    simulation_results = tree.inter_p_values

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    filename = f"tree_under_null_tau_{tau}_rep_{job_id}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

def _single_forest_pvals(arg):
    
    X,y, _,_, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg


    # Fit model
    forest = randomForest(
        n_estimators = n_estimators,
        max_features = max_features,
        min_samples_split = min_samples_split,
        max_depth = max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau = tau
    )
    
    forest.fit(X, y)


    simulation_results = []
    for estimator in forest.estimators:
        simulation_results.extend(estimator.inter_p_values)
    
    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    filename = f"forest_under_null_tau_{tau}_rep_{job_id}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

def _null_single_forest(arg):
    
    n, p, sigma, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg
    

    X = np.random.normal(loc=0, scale=1, size=(n, p))
    y = np.random.normal(loc=0, scale=sigma, size=n)

    # Fit model
    forest = randomForest(
        n_estimators = n_estimators,
        max_features = max_features,
        min_samples_split = min_samples_split,
        max_depth = max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau = tau
    )
    
    forest.fit(X, y)

    # X_test = np.random.normal(loc=0, scale=1, size=(n, p))
    # y_test = np.random.normal(loc=0, scale=sigma, size=n)

    # r_squared = compute_r_squared(forest, X_test, y_test)

    #simulation_results = forest.mdi, forest.corrected_mdi, forest.corrected_mdi_bhq, forest.oob_score, r_squared

    simulation_results = []
    for estimator in forest.estimators:
        simulation_results.extend(estimator.inter_p_values)

    # return simulation_results
    
    filename = f"forest_under_null_tau_{tau}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

    

    

def _run_single_simulation(arg):
    
    X, sigma, min_bucket, min_proportion, tau, max_depth = arg
    n = X.shape[0]
    
    # Generate y for this simulation. Different y for each simulation. Same X.
    y = np.random.normal(loc=0, scale=sigma, size=n)

    # Fit model
    model = RRTree(
        max_depth = max_depth,
        min_bucket=min_bucket,
        min_proportion=min_proportion,
        tau = tau
    )
    
    model.fit(X, y)
    model.assign_membership()
    model.compute_p_values()

    if model.root is not None:
        return model.features, model.inter_p_values, model.root
    else:
        return None



if __name__ == '__main__':
    
    # n = 200
    # p = 5
    # sigma = 1
    # tau = 6
    # n_sims = 500
    # min_proportion = 0.2
    # min_bucket = 2
    # max_depth = float('inf')
    # n_estimators = 100
    # max_features = None
    # min_samples_split = 2


    # for tau in tau_levels:
    #     _model_tree(
    #         n= n, 
    #         p= p, 
    #         sigma=sigma,
    #         tau = tau,
    #         n_sims = n_sims,
    #         min_bucket = min_bucket,        
    #         min_proportion = min_proportion, 
    #         max_depth = max_depth
    #     )

    

    # arg = (n, p, sigma, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    # _null_single_forest(arg)

    # simulation_data1 = generate_simulation_data1(1, 2, n, p, sigma = 1)
    # for tau in tau_levels:
    #     arg = (*simulation_data1, None, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    #     _alt_single_forest(arg)

    # simulation_data1 = generate_simulation_data1(3, 1, n, p, sigma = 1)
    # arg = (*simulation_data1, None, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    # _alt_single_forest(arg)


    # n = 500
    # p = 20 
    # tau = 1
    # min_proportion = 0.2
    # min_bucket = 2
    # max_depth = float('inf')
    # n_estimators = 100
    # max_features = 1/3
    # min_samples_split = 2
    # tau_levels = [0.1,0.5,0.8,1.0,2.0, 10]
    

    # noise_multipliers = [4,100]
    # for multiplier in noise_multipliers:
    #     simulation_data2 = generate_simulation_data2(n, p, multiplier)
    #     arg = (*simulation_data2, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, max_depth, multiplier)
    #     _alt_single_other_forest(arg)

    #     for tau in tau_levels:
    #         arg = (*simulation_data2, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth, multiplier)
    #         _alt_single_forest(arg)

    
    

    

    # Thesis Setting
   
    max_features = 1/3
    min_samples_split = 2
    min_proportion = 0.2
    max_depth = float('inf')
    n_estimators = 100
    min_bucket = 2

    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))
    n_reps = 100
    setting = ["null", "A", "B"][(task_id - 1) // n_reps]
    rep = (task_id - 1) % n_reps + 1

    main_tau = 3.0
    main_sigma = 1
    main_subsamp = 0.7
    rho = 0.3
    sample_size_levels = [100, 200, 300, 400, 500]

    for ss in sample_size_levels:
        np.random.seed(rep * 1000 + ss)
        if setting == "null":
            data = generate_simulation_data0(n=ss, sigma=main_sigma)
        elif setting == "A":
            data = generate_simulation_dataA(n=ss, sigma=main_sigma, rho=rho)
        else:
            data = generate_simulation_dataB(n=ss, sigma=main_sigma)
        arg = (data[0], data[1], setting, rep, n_estimators, max_features, min_samples_split,
               min_proportion, min_bucket, main_tau, max_depth, main_subsamp)
        _main_single_forest(arg)


    # job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    # np.random.seed(0 if job_id == "local" else int(job_id))
    #
    # tau_n       = 200          # fixed sample size for tau selection
    # tau_sigma   = 1
    # tau_subsamp = 0.7
    # tau_levels  = [0.0, 1e-22, 1e-14, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1,
    #                1.0, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    #
    # # Same X, y across all tau (only tau varies); fresh data per rep via the seed.
    # tau_data = generate_simulation_dataB(n=tau_n, sigma=tau_sigma)
    # for tau in tau_levels:
    #     arg = (*tau_data, n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, tau, max_depth, tau_subsamp)
    #     _tau_single_forest_mse(arg)

    
    # job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    # np.random.seed(0 if job_id == "local" else int(job_id))
    # tau_levels = [0.0, 1e-22, 1e-14, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1,
    #               1.0, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    # s2_tau_n          = 1000
    # s2_tau_p          = 50
    # s2_tau_sigma      = 4.0           # match the Stage 2 noise level
    # s2_tau_mtry       = 10 / s2_tau_p
    # s2_tau_min_bucket = 5            # fixed leaf size for tau selection
    # s2_tau_subsamp    = 0.7
    # X2t, y2t, X2tt, y2tt, _ = generate_simulation_data2(s2_tau_n, s2_tau_p, s2_tau_sigma)
    # for tau in tau_levels:
    #     arg = (X2t, y2t, X2tt, y2tt, n_estimators, s2_tau_mtry, min_samples_split,
    #            min_proportion, s2_tau_min_bucket, tau, max_depth, s2_tau_subsamp)
    #     _tau_single_forest_mse(arg)

    
    # np.random.seed(0 if job_id == "local" else int(job_id))
    # tau_levels = [0.0, 1e-22, 1e-14, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1,
    #               1.0, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    # s3_tau_n       = 200
    # s3_tau_sigma   = 4.0          # match the Stage 3 noise level
    # s3_tau_subsamp = 0.7
    # X3t, y3t, X3tt, y3tt, _ = generate_simulation_data_strobl(s3_tau_n, s3_tau_sigma)
    # for tau in tau_levels:
    #     arg = (X3t, y3t, X3tt, y3tt, n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, tau, max_depth, s3_tau_subsamp)
    #     _tau_single_forest_mse(arg)

    
    # job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    # np.random.seed(0 if job_id == "local" else int(job_id))
    #
    # sample_size_levels = [50, 100, 200, 500]
    # sanity_sigma   = 1
    # sanity_tau     = 1.0          # <-- set to the tau chosen from the MSE boxplot
    # sanity_subsamp = 0.7
    #
    # # ---- data0: null ----
    # for ss in sample_size_levels:
    #     data0 = generate_simulation_data0(n=ss, sigma=sanity_sigma)
    #     arg = (*data0, n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, sanity_tau, max_depth, sanity_subsamp)
    #     _sanity_single_forest(arg)
    #
    # # ---- data1: signal at X1, X3, X5 -> indices 0, 2, 4 (run separately) ----
    # for ss in sample_size_levels:
    #     data1 = generate_simulation_data1(n=ss, sigma=sanity_sigma)
    #     arg = (*data1, n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, sanity_tau, max_depth, sanity_subsamp)
    #     _sanity_single_forest(arg)

    
    # job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    # np.random.seed(0 if job_id == "local" else int(job_id))
    #
    # s2_n       = 1000
    # s2_p       = 50
    # s2_sigma   = 4.0          # ~R^2 0.25; tune so mdi_oob lands ~0.75-0.9, not 1.0
    # s2_tau     = 1.0          # <-- set to tau chosen for THIS setting
    # s2_subsamp = 0.7
    # s2_mtry    = 10 / s2_p    # paper uses mtry = 10 out of 50
    # s2_min_bucket_levels = [1, 5, 10, 50, 100]
    #
    # X2, y2, X2_test, y2_test, relevant2 = generate_simulation_data2(s2_n, s2_p, s2_sigma)
    # for mb in s2_min_bucket_levels:
    #     arg = (X2, y2, X2_test, y2_test, relevant2, n_estimators, s2_mtry,
    #            min_samples_split, min_proportion, mb, s2_tau, max_depth, s2_subsamp)
    #     _auc_single_forest(arg)

   
    # job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    # np.random.seed(0 if job_id == "local" else int(job_id))
    #
    # s3_sample_size_levels = [50, 100, 200, 500]
    # s3_sigma   = 4.0          # > Strobl's sqrt(0.5); keeps mdi_oob below 1.0 so methods discriminate
    # s3_tau     = 1.0          # <-- set to tau chosen for THIS setting
    # s3_subsamp = 0.7
    #
    # for ss in s3_sample_size_levels:
    #     data3 = generate_simulation_data_strobl(n=ss, sigma=s3_sigma)
    #     arg = (*data3[:4], n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, s3_tau, max_depth, s3_subsamp)
    #     _sanity_single_forest(arg)

    # sim_data0 = generate_simulation_data0(n = 200, sigma = 1)
    # tau = 6
    
    # arg = (*sim_data0, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    # _single_forest_pvals(arg)
      

    # tau = 1
    # sim_data0 = generate_simulation_data0(n = 200, sigma = 1)  
    # for mb in min_bucket_levels:
    #     arg = (*sim_data0, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest(arg)

    
    # for ss in sample_size_levels:
    #     sim_data0 = generate_simulation_data0(n = ss, sigma = 1)
    #     arg = (*sim_data0, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    #     _samplesize_single_forest2(arg)

    # sim_data0 = generate_simulation_data0(n = 200, sigma = 1)
    # for mb in min_bucket_levels:
    #     arg = (*sim_data0, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest2(arg)



    


    

    

    
    # sim_data3 = generate_simulation_data3(n = 200, sigma = 1)
    # for mb in min_bucket_levels:
    #     arg = (*sim_data3, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest(arg)

    # sim_data4 = generate_simulation_data4(n = 200, sigma = 1)
    # for mb in min_bucket_levels:
    #     arg = (*sim_data4, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest(arg)

    #Simulation_Results7
    # sim_data5 = generate_simulation_data5(n = 200, sigma = 1)
    # for mb in min_bucket_levels:
    #     arg = (*sim_data5, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest(arg)

    #Simulation_Results8
    # sim_data6 = generate_simulation_data6(n = 200, sigma = 1)
    # for mb in min_bucket_levels:
    #     arg = (*sim_data6, n_estimators, max_features, min_samples_split, min_proportion, mb, tau, max_depth)
    #     _minbucket_single_forest(arg)
    




    # for tau in tau_levels:
    #     _model_forest(
    #         n = n,
    #         p = p,
    #         sigma = sigma, 
    #         n_estimators = n_estimators,
    #         max_features = max_features, 
    #         min_samples_split = min_samples_split,
    #         min_proportion = min_proportion,
    #         min_bucket = min_bucket,
    #         tau = tau, 
    #         max_depth = max_depth
    #     )
    

    
