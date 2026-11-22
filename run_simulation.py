import os
import numpy as np
import pandas as pd
from rrtree import randomForest
from baselines import standard_baselines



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

# Simulation null setting
def generate_simulation_data_null(n, sigma):
    X = _draw_X(n)
    y = np.random.normal(0, sigma, size=n)                               
                                                                            
    X_test = _draw_X(n)                                                                      
    y_test = np.random.normal(0, sigma, size=n)
                                                                            
    return X, y, X_test, y_test

# Setting A: y = rho * X1 + epsilon 
def _signal_A(X, rho):
    return rho * X[:, 0]

def generate_simulation_dataA(n, sigma, rho):
    X = _draw_X(n)
    y = _signal_A(X, rho) + np.random.normal(0, sigma, size=n)
    X_test = _draw_X(n)
    y_test = _signal_A(X_test, rho) + np.random.normal(0, sigma, size=n)
    return X, y, X_test, y_test

# Setting B: y = 0.5 * Z1 + 0.4 * Z3 + 0.3 * Z6 + epsilon
def _signal_B(X):
    Z1 = 2 * X[:, 0] - 1
    Z3 = 2 * (X[:, 2] >= 5) - 1
    Z6 = 2 * (X[:, 5] > 0) - 1
    return 0.5 * Z1 + 0.4 * Z3 + 0.3 * Z6

def generate_simulation_dataB(n, sigma):
    X = _draw_X(n)
    y = _signal_B(X) + np.random.normal(0, sigma, size=n)
    X_test = _draw_X(n)
    y_test = _signal_B(X_test) + np.random.normal(0, sigma, size=n)
    return X, y, X_test, y_test



# compute test MSE of randomized forest for one temperature constant 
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
        compute_pvals=False        # we do not compute p-values. Only checking MSE.
    )

    forest.fit(X, y)
    mse = np.mean((y_test - forest.predict(X_test))**2)

    job_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")

    pd.DataFrame({"mse": [mse], "tau": [tau]}).to_csv(f"forest_mse_tau_{tau}_rep_{job_id}.csv", index=False)


def _main_single_forest(arg):

    (X, y, setting, rep, n_estimators, max_features, min_samples_split,
     min_proportion, min_bucket, tau, max_depth, subsamp) = arg

    n, p = X.shape

    # Randomized Forest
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
            rows.append((t, node.feature_index, len(node.membership), node.p_val_full, node.p_val_naive, node.impurity_decrease))
    splits = pd.DataFrame(rows, columns=["tree", "feature", "m", "p_val_full", "p_val_naive", "impurity_decrease"]).assign(rep=rep)
    splits.to_csv(f"splits_{setting}_n_{n}_rep_{rep}.csv", index=False)

    # Filtered MDI
    significant = splits[splits["p_val_full"] < 0.05]
    filtered_mdi = (significant.groupby("feature")["impurity_decrease"].sum().reindex(range(p), fill_value=0.0).to_numpy() / n_estimators)

    # Baseline
    base = standard_baselines(
        X, y,
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_bucket,
        max_depth=None if max_depth == float("inf") else max_depth,
        compute_oob=False,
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



if __name__ == '__main__':


    # Thesis Setting
   
    max_features = 1/3
    min_samples_split = 2
    min_proportion = 0.2
    max_depth = float('inf')
    n_estimators = 100
    min_bucket = 2

    # Temperature constant search (Section 6.2 of thesis)
    # task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))
    # np.random.seed(task_id)
    
    # tau_n       = 200     
    # tau_sigma   = 1
    # tau_subsamp = 0.7
    # tau_levels  = [0.0, 1e-8, 1e-4, 1e-3, 0.01, 0.1, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    
    # # Run once per setting with array tasks 1-50
    # # For null setting:
    # tau_data = generate_simulation_data_null(n=tau_n, sigma=tau_sigma)
    # # For Setting A:
    # tau_data = generate_simulation_dataA(n=tau_n, sigma=tau_sigma, rho = 0.8)
    # # For Setting B:
    # tau_data = generate_simulation_dataB(n=tau_n, sigma=tau_sigma)
    # for tau in tau_levels:
    #     arg = (*tau_data, n_estimators, max_features, min_samples_split,
    #            min_proportion, min_bucket, tau, max_depth, tau_subsamp)
    #     _tau_single_forest_mse(arg)

    # Main simulation (Section 6.3 and 6.4 of thesis): array tasks 1-300, 100 reps for each of 3 settings
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))
    n_reps = 100
    setting = ["null", "A", "B"][(task_id - 1) // n_reps]
    rep = (task_id - 1) % n_reps + 1

    main_tau = {"null": 0.1, "A": 0.1, "B": 0.01}[setting]
    main_sigma = 1
    main_subsamp = 0.7
    rho = 0.8
    sample_size_levels = [100, 200, 300, 400, 500]

    for ss in sample_size_levels:
        np.random.seed(rep * 1000 + ss)
        if setting == "null":
            data = generate_simulation_data_null(n=ss, sigma=main_sigma)
        elif setting == "A":
            data = generate_simulation_dataA(n=ss, sigma=main_sigma, rho=rho)
        else:
            data = generate_simulation_dataB(n=ss, sigma=main_sigma)
        arg = (data[0], data[1], setting, rep, n_estimators, max_features, min_samples_split,min_proportion, min_bucket, main_tau, max_depth, main_subsamp)
        _main_single_forest(arg)
