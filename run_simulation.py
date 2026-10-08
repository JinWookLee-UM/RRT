import pickle
from multiprocessing import Pool, cpu_count
import numpy as np
from tqdm import tqdm
from rrtree import RRTree
from rrtree import randomForest
from utils import compute_r_squared
from sklearn.metrics import roc_auc_score
import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
import shap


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

# Simulation setting 0
def generate_simulation_data0(n, sigma):
    X1 = np.random.binomial(1, 0.5, size = n)                                   
    X2 = np.random.randint(0, 4, size = n)
    X3 = np.random.randint(0, 10, size = n)                                     
    X4 = np.random.randint(0, 20, size = n)
    X5 = np.random.randint(0, 40, size = n)
    X6 = np.random.normal(0,1, size = n)
    X7 = np.random.normal(0,1,size = n)
                                                                            
    X = np.column_stack([X1, X2, X3, X4, X5, X6, X7])
    y = np.random.normal(0, sigma, size=n)                               
                                                                            
    X_test = np.column_stack([                                                                                     
        np.random.binomial(1, 0.5, size=n),                                   
        np.random.randint(0, 4, size=n),                                      
        np.random.randint(0, 10, size=n),                                     
        np.random.randint(0, 20, size=n),
        np.random.randint(0, 40, size = n),
        np.random.normal(0,1, size = n),
        np.random.normal(0,1, size = n)
    ])                                                                        
    y_test = np.random.normal(0, sigma, size=n)
                                                                            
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
    y = 0.5 * X1 / np.std(X1) + 0.3 * X3 / np.std(X3) + 0.1 * X5 / np.std(X5) + np.random.normal(0,sigma, size = n)
    # y = 0.5 * X1 / np.std(X1) + 0.3 * X5 / np.std(X5) + 0.1 * X7 / np.std(X7) + np.random.normal(0,sigma, size = n)
    # y = X1 / np.std(X1) + np.random.normal(0, sigma, size=n) 
    # y = X6 / np.std(X6) + np.random.normal(0, sigma, size=n)  
    # y = X1 / np.std(X1) + X6 / np.std(X6) + X7 / np.std(X7) + np.random.normal(0, sigma, size=n) 
    # y = X1 / np.std(X1) + 2* X6 / np.std(X6) + 2* X7 / np.std(X7) + np.random.normal(0, sigma, size=n)  
    # #y = 0.5 * X1 * X5 / np.std(X1*X5) + 0.3 * X2*X3*X4 / np.std(X2*X3*X4) + np.random.normal(0,sigma,size=n)
    #y = 0.5 * X1 * X5 / np.std(X1*X5) + 0.3 * X2 / np.std(X2) + np.random.normal(0,sigma,size=n)
    # y = 0.5 * X1 / np.std(X1) + 0.3 * X3 / np.std(X3) + 0.1 * X5 / np.std(X5) + np.random.normal(0,sigma, size = n)
    # y = 0.5 * X1 / np.std(X1) + 0.3 * X5 / np.std(X5) + 0.1 * X7 / np.std(X7) + np.random.normal(0,sigma, size = n)
    # y = X1 / np.std(X1) + np.random.normal(0, sigma, size=n) 
    # y = X6 / np.std(X6) + np.random.normal(0, sigma, size=n)  
    # y = X1 / np.std(X1) + X6 / np.std(X6) + X7 / np.std(X7) + np.random.normal(0, sigma, size=n) 
    # y = X1 / np.std(X1) + 2* X6 / np.std(X6) + 2* X7 / np.std(X7) + np.random.normal(0, sigma, size=n)                         
                                                                                
    X_test = np.column_stack([                                                                                     
          np.random.binomial(1, 0.5, size=n),                                   
          np.random.randint(0, 4, size=n),                                      
          np.random.randint(0, 10, size=n),                                     
          np.random.randint(0, 20, size=n),
          np.random.randint(0, 40, size = n),
          np.random.normal(0,1,size = n),
          np.random.normal(0,1,size = n)                                     
      ])
    y_test = 0.5 * X_test[:, 0] / np.std(X_test[:, 0]) + 0.3 * X_test[:, 2] / np.std(X_test[:, 2]) + 0.1 * X_test[:, 4] / np.std(X_test[:, 4]) + np.random.normal(0,sigma, size = n)                                                                        
                                                                                
    return X, y, X_test, y_test


# def generate_simulation_data5(n, sigma):
#       p = 15
#       X1 = np.random.binomial(1, 0.5, size = n)                                   
#       X2 = np.random.randint(0, 4, size = n)                                                                                                         
#       X = np.column_stack([X1,X2,[np.random.randint(0, 2**(i+1) * 10, size=n) for i in       
#   range(p)]])                                                                    
                                                                                                                                
#       y = X[:, 0] / np.std(X[:, 0]) + X[:, 1] /np.std(X[:, 1])+ X[:, 2] / np.std(X[:, 2]) + np.random.normal(0, sigma, size=n)
                                                                                
#       X_test = np.column_stack([np.random.randint(0, 2*(i+1), size=n) for i in  
#   range(p)])                                                                    
#       y_test = X_test[:, 0]/ np.std(X[:, 0]) + X_test[:, 1]/ np.std(X[:, 1]) + X_test[:, 2]/np.std(X[:, 2]) + np.random.normal(0, sigma, size=n)                                            
   
#       return X, y, X_test, y_test

# def generate_simulation_data6(n, sigma):
#       p = 15                                                                                                         
#       X = np.column_stack([np.random.randint(0, 20*(i+1), size=n) for i in       
#   range(p)])                                                                    
                                                                                                                                
#       y = X[:, 12] / np.std(X[:, 12]) + X[:, 13] /np.std(X[:, 13])+ X[:, 14] / np.std(X[:, 14]) + np.random.normal(0, sigma, size=n)
                                                                                
#       X_test = np.column_stack([np.random.randint(0, 2*(i+1), size=n) for i in  
#   range(p)])                                                                    
#       y_test = X_test[:, 12]/ np.std(X[:, 12]) + X_test[:, 13]/ np.std(X[:, 13]) + X_test[:, 14]/np.std(X[:, 14]) + np.random.normal(0, sigma, size=n)                                            
   
#       return X, y, X_test, y_test


def generate_simulation_data5(n, sigma):                             
    X1 = np.random.binomial(1, 0.5, size = n)                                   
    X2 = np.random.randint(0, 4, size = n)
    X3 = np.random.randint(0, 10, size = n)                                     
    X4 = np.random.randint(0, 20, size = n)
    X5 = np.random.randint(0, 40, size = n)
    X6 = np.random.normal(0,1, size = n)
    X7 = np.random.normal(0,1,size = n)
                                                                                
    X = np.column_stack([X1, X2, X3, X4, X5, X6, X7])
    y = X6 / np.std(X6) + np.random.normal(0, sigma, size=n)                               
                                                                                
    X_test = np.column_stack([                                                                                     
          np.random.binomial(1, 0.5, size=n),                                   
          np.random.randint(0, 4, size=n),                                      
          np.random.randint(0, 10, size=n),                                     
          np.random.randint(0, 20, size=n),
          np.random.randint(0, 40, size = n),
          np.random.normal(0,1,size = n),
          np.random.normal(0,1,size = n)                                     
      ])                                                                        
    y_test = X_test[:, 5] / np.std(X_test[:, 5]) + np.random.normal(0, sigma, size=n)
                                                                                
    return X, y, X_test, y_test

def generate_simulation_data4(n, sigma):                             
    X1 = np.random.binomial(1, 0.5, size = n)                                   
    X2 = np.random.randint(0, 4, size = n)
    X3 = np.random.randint(0, 10, size = n)                                     
    X4 = np.random.randint(0, 20, size = n)
    X5 = np.random.randint(0, 40, size = n)
    X6 = np.random.normal(0,1, size = n)
    X7 = np.random.normal(0,1,size = n)
                                                                                
    X = np.column_stack([X1, X2, X3, X4, X5, X6, X7])
    y = X6 / np.std(X6) + np.random.normal(0, sigma, size=n)                               
                                                                                
    X_test = np.column_stack([                                                                                     
          np.random.binomial(1, 0.5, size=n),                                   
          np.random.randint(0, 4, size=n),                                      
          np.random.randint(0, 10, size=n),                                     
          np.random.randint(0, 20, size=n),
          np.random.randint(0, 40, size = n),
          np.random.normal(0,1,size = n),
          np.random.normal(0,1,size = n)                                     
      ])                                                                        
    y_test = X_test[:, 5] / np.std(X_test[:, 5]) + np.random.normal(0, sigma, size=n)
                                                                                
    return X, y, X_test, y_test


def generate_simulation_data3(n, sigma):                             
    X1 = np.random.binomial(1, 0.5, size = n)                                   
    X2 = np.random.randint(0, 4, size = n)
    X3 = np.random.randint(0, 10, size = n)                                     
    X4 = np.random.randint(0, 20, size = n)
    X5 = np.random.randint(0, 40, size = n)
    X6 = np.random.normal(0,1, size = n)
    X7 = np.random.normal(0,1,size = n)
                                                                                
    X = np.column_stack([X1, X2, X3, X4, X5, X6, X7])
    y = X1 / np.std(X1) + np.random.normal(0, sigma, size=n) 
    # y = X6 / np.std(X6) + np.random.normal(0, sigma, size=n)  
    # y = X1 / np.std(X1) + X6 / np.std(X6) + X7 / np.std(X7) + np.random.normal(0, sigma, size=n)                                  
                                                                                
    X_test = np.column_stack([                                                                                      
        np.random.binomial(1, 0.5, size=n),                                   
        np.random.randint(0, 4, size=n),                                      
        np.random.randint(0, 10, size=n),                                     
        np.random.randint(0, 20, size=n), 
        np.random.randint(0, 40, size = n),
        np.random.normal(0, 1, size=n), 
        np.random.normal(0, 1, size=n)                                      
    ])                                                                        
    y_test = X_test[:, 1] + np.random.normal(0, sigma, size=n)
                                                                                
    return X, y, X_test, y_test


def _compute_auc(relevant_columns, p, results):

    true_labels = np.array([1 if i in relevant_columns else 0 for i in range(p)])

    aucs = {}
    for name, df in zip(["mdi", "corrected_mdi", "corrected_mdi_bhq", "corrected_mdi_bhq_oob"], results[:4]):

        df_sorted = df.copy()
        df_sorted["FeatureIdx"] = df_sorted["Feature"].str.extract(r"(\d+)").astype(int)
        df_sorted = df_sorted.sort_values("FeatureIdx")
        aucs[name] = roc_auc_score(true_labels, df_sorted["Importance"].to_numpy())

    return aucs


def generate_simulation_data2(n, p, noise_multiplier):

    # Training set
    X = np.random.randint(0, np.arange(3,p+3), size = (n, p))
    relevant_columns = np.random.choice(np.arange(0,10), 5, replace = False)
    noise = np.random.normal(loc = 0, scale = np.sqrt(noise_multiplier * np.var(0.2 * np.sum(X[:,relevant_columns] / (relevant_columns + 1), axis = 1))), size = (n))
    y = 0.2 * np.sum(X[:,relevant_columns] / (relevant_columns + 1), axis = 1) + noise

    # Test set
    X_test = np.random.randint(0, np.arange(3,p+3), size = (n, p))
    noise = np.random.normal(loc = 0, scale = np.sqrt(noise_multiplier * np.var(0.2 * np.sum(X_test[:,relevant_columns] / (relevant_columns + 1), axis = 1))), size = (n))
    y_test = 0.2 * np.sum(X_test[:,relevant_columns] / (relevant_columns + 1), axis = 1) + noise

    return X, y, X_test, y_test #, relevant_columns


# def generate_simulation_data1(a, b, n, p, sigma):
#     X = np.random.normal(loc=0, scale=1, size=(n, p))
#     mu = b * ((X[:,0] <= 0) * (1 + a * (X[:,1] > 0) + (X[:,2] * X[:,1] > 0)))
#     noise = np.random.normal(loc=0, scale=sigma, size=n)
#     y = mu + noise
#     X_test = np.random.normal(loc=0, scale=1, size=(n, p))
#     mu = b * ((X_test[:,0] <= 0) * (1 + a * (X_test[:,1] > 0) + (X_test[:,2] * X_test[:,1] > 0)))
#     noise = np.random.normal(loc=0, scale=sigma, size=n)
#     y_test = mu + noise

#     return X, y, X_test, y_test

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
        subsamp=subsample
    )

    forest.fit(X, y)
    mse = np.mean((y_test - forest.predict(X_test))**2)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")

    pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"forest_mse_tau_{tau}_rep_{job_id}.csv", index=False)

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

def _tau_single_forest(arg):

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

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

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    
    pd.DataFrame({"r_squared": [r_squared], "tau":[tau]}).to_csv(f"forest_r_squared_tau_{tau}_rep_{job_id}.csv", index = False)

    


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
    


def _oob_single_forest(arg):
    
    # n, p, sigma, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg
    # a = 1
    # b = 2
    # X = np.random.normal(loc=0, scale=1, size=(n, p))
    # mu = b * ((X[:,0] <= 0) * (1 + a * (X[:,1] > 0) + (X[:,2] * X[:,1] > 0)))
    # noise = np.random.normal(loc=0, scale=sigma, size=n)
    # y = mu + noise

    X, y, X_test, y_test, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth = arg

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
    # mu = b * ((X_test[:,0] <= 0) * (1 + a * (X_test[:,1] > 0) + (X_test[:,2] * X_test[:,1] > 0)))
    # noise = np.random.normal(loc=0, scale=sigma, size=n)
    # y_test = mu + noise

    # r_squared = compute_r_squared(forest, X_test, y_test)

    # simulation_results = forest.mdi, forest.corrected_mdi, forest.oob_score, r_squared

    simulation_results = forest.oob_score

    # return simulation_results
    
    filename = f"forest_under_alt_tau_{tau}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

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

def _model_forest(n, p, sigma, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth,
                  n_sims, n_jobs = None):
    # Use all cores available. May want to modify this when using Greak Lakes Cluster.
    if n_jobs is None:
        n_jobs = cpu_count()  
    
    # Assigning rguments for each simulation
    args_list = [(n, p, sigma, n_estimators, max_features, min_samples_split, min_bucket, min_proportion, tau, max_depth) 
                    for _ in range(n_sims)]
    
    # Running the simulations
    with Pool(processes=n_jobs) as pool:
        simulation_results = list(tqdm(
            pool.imap(_run_single_simulation, args_list),
            total=n_sims
        ))

    # Filter out any simulation_results that may have returned None
    simulation_results = [r for r in simulation_results if r is not None]

    # Saving the simulation results as pickle files to feed into plot functions
    filename = f"forests_under_null_tau_{tau}.pkl"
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
    model.compute_p_values()

    if model.root is not None:
        return model.features, model.inter_p_values, model.root
    else:
        return None


# # Could add in max_depth if I want to limit that in my RRTree object
# def _model_tree(n, p, sigma, n_sims, tau, min_bucket, min_proportion, max_depth, n_jobs=None):

#     X = np.random.normal(0, 1, size=(n, p))
    
#     # Use all cores available. May want to modify this when using Greak Lakes Cluster.
#     if n_jobs is None:
#         n_jobs = cpu_count()  
    
#     # Assigning rguments for each simulation
#     args_list = [(X, sigma, min_bucket, min_proportion, tau, max_depth) 
#                     for _ in range(n_sims)]
    
#     # Running the simulations
#     with Pool(processes=n_jobs) as pool:
#         simulation_results = list(tqdm(
#             pool.imap(_run_single_simulation, args_list),
#             total=n_sims
#         ))

#     # Filter out any simulation_results that may have returned None
#     simulation_results = [r for r in simulation_results if r is not None]

#     # Saving the simulation results as pickle files to feed into plot functions
#     filename = f"results_tau_{tau}_sigma_{sigma}2.pkl"
#     with open(filename, "wb") as f:
#         pickle.dump(simulation_results, f)

# # Same logic as _run_single_simulation function
# def _grow_single_tree(arg):
#     X, y, tau, min_bucket, min_proportion, max_depth = arg
    
#     model = RRTree(tau=tau, min_proportion=min_proportion,
#                    min_bucket=min_bucket, max_depth=max_depth)
#     model.fit(X, y)
#     model.compute_p_values()
    
#     if not model.quad_p_values:
#         return None
    
#     return model.features, model.quad_p_values


# def _model_forest(n, p, sigma, tau, min_bucket, min_proportion, max_depth, B=500, n_jobs=None):

#     if n_jobs is None:
#         n_jobs = cpu_count()

#     X = np.random.normal(loc=0, scale=1, size=(n, p))
#     y = np.random.normal(loc=0, scale=sigma, size=n)

#     args_list = [(X, y, tau, min_bucket, min_proportion, max_depth) for _ in range(B)]

#     # Parallelization. Otherwise too slow.
#     with Pool(processes=n_jobs) as pool:
#         tree_results = list(tqdm(pool.imap(_grow_single_tree, args_list), total=B))

#     # Make into flat list and save them into pickle file
#     tree_results = [r for r in tree_results if r is not None]

#     all_features = [feat for r in tree_results for feat in r[0]]
#     all_p_values = [pval for r in tree_results for pval in r[1]]

#     filename = f"results_tau_{tau}_sigma_{sigma}_B={B}.pkl"
#     with open(filename, "wb") as f:
#         pickle.dump([(all_features, all_p_values)], f)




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
    n = 500
    p = 20 
    max_features = 1/3
    min_samples_split = 2
    min_proportion = 0.2
    max_depth = float('inf')
    n_estimators = 100
    min_bucket = 2
    min_bucket_levels = [2, 5, 10, 20, 30, 40, 50]
    sample_size_levels = [50,100,200,500]
    tau_levels = [0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

    # noise_multipliers = [4,100]
    # for multiplier in noise_multipliers:
    #     simulation_data2 = generate_simulation_data2(n, p, multiplier)
    #     arg = (*simulation_data2, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, max_depth, multiplier)
    #     _alt_single_other_forest(arg)

    #     for tau in tau_levels:
    #         arg = (*simulation_data2, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth, multiplier)
    #         _alt_single_forest(arg)

    
    
    
    max_features = 1/3
    min_samples_split = 2
    min_proportion = 0.2
    max_depth = float('inf')
    n_estimators = 100
    min_bucket = 2
    min_bucket_levels = [2, 5, 10, 20, 30, 40, 50]
    sample_size_levels = [50,100,200,500]

    tau_levels = [0.0, 0.0000000000000000000001, 0.00000000000001, 0.00000001, 0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0,128.0]
    #(null data) Simulation_Results9
    sim_data0 = generate_simulation_data1(n = 200, sigma = 1)   
    for tau in tau_levels:
        arg = (*sim_data0, n_estimators, max_features, min_samples_split, min_proportion, min_bucket, tau, max_depth)
    #    _tau_single_tree_mse(arg)
        _tau_single_forest_mse(arg)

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
    

    
