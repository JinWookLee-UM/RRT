import pickle
from multiprocessing import Pool, cpu_count
import numpy as np
from tqdm import tqdm
from rrtree import RRTree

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
        return model.features, model.quad_p_values, model.root
    else:
        return None


# Could add in max_depth if I want to limit that in my RRTree object
def _model_tree(n, p, sigma, n_sims, tau, min_bucket, min_proportion, max_depth, n_jobs=None):

    X = np.random.normal(0, 1, size=(n, p))
    
    # Use all cores available. May want to modify this when using Greak Lakes Cluster.
    if n_jobs is None:
        n_jobs = cpu_count()  
    
    # Assigning rguments for each simulation
    args_list = [(X, sigma, min_bucket, min_proportion, tau, max_depth) 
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
    filename = f"results_tau_{tau}_sigma_{sigma}2.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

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
    
    n = 200
    p = 5
    sigma = 1
    tau_levels = [1]
    n_sims = 500
    min_proportion = 0.2
    min_bucket = 2
    max_depth = float('inf')

    for tau in tau_levels:
        _model_tree(
            n= n, 
            p= p, 
            sigma=sigma,
            tau = tau,
            n_sims = n_sims,
            min_bucket = min_bucket,        
            min_proportion = min_proportion, 
            max_depth = max_depth
        )

    # for tau in tau_levels:
    #     _model_forest(
    #         n= n, 
    #         p= p, 
    #         sigma=sigma,
    #         tau = tau,
    #         min_bucket = min_bucket,        
    #         min_proportion = min_proportion,
    #         max_depth = max_depth
    #     )
    

