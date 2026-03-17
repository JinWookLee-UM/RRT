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

    if model.root is not None:
        return model.root
    else:
        return None
    

# Could add in max_depth if I want to limit that in my RRTree object
def _model_tree(n, p, sigma, n_sims, tau, min_bucket, min_proportion, max_depth, n_jobs=None):

    X = np.random.normal(loc=0, scale=1, size=(n, p))
    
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
    filename = f"results_tau_{tau}_sigma_{sigma}_n=200.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)

if __name__ == '__main__':
    
    n = 200
    p = 5
    sigma = 1
    tau_levels = [0.1]
    n_sims = 500
    min_proportion = 0.2
    min_bucket = 5
    max_depth = 4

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
    
