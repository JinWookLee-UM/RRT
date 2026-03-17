import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot(results, sigma):

        # (Task) Need to account for cases where the tree does not split at all.
        
    quad_p = [x[0] for x in results]
    inter_p = [x[1] for x in results]
    naive_p = [x[2] for x in results]

    #Empirical cdf
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(quad_p, color="blue", label="quad based p-values", linewidth = 3)
    sns.ecdfplot(inter_p, color="orange", label="interpolation based p-values")
    sns.ecdfplot(naive_p, color="green", label="naive p-values", linestyle="--", linewidth = 2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of P-values-- sigma{sigma}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(f"Empirical CDF of P-values-- sigma{sigma}.png", dpi=300, bbox_inches="tight")
    plt.close()


    # Q-Q Plot
    plt.figure(figsize=(8, 5))
    sorted_p_values_quad = np.sort(quad_p)
    sorted_p_values_inter = np.sort(inter_p)
    sorted_p_values_naive = np.sort(naive_p)
    theoretical_quantiles = np.linspace(0, 1, len(results))

    plt.plot(theoretical_quantiles, sorted_p_values_quad, marker = ".", linestyle='', color="blue",
            label="quad based p-values", alpha = 0.4, markersize=10)
    plt.plot(theoretical_quantiles, sorted_p_values_inter, marker = ".", linestyle='', color="orange", label="interpolation based p-values", alpha = 0.6, markersize = 8)
    plt.plot(theoretical_quantiles, sorted_p_values_naive, marker = ".", linestyle='', color="green", label="naive based p-values", alpha = 0.8, markersize = 6)
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("Theoretical Uniform Quantiles")
    plt.ylabel("Empirical P-values")
    plt.title(f"Q-Q Plot: P-values-- sigma{sigma}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(f"Q-Q Plot: P-values-- sigma{sigma}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_time_comparison(results, sigma):
    clean_results = [x for x in results if x is not None and len(x) == 5]
    
    time_quad = np.array([x[3] for x in clean_results])
    time_inter = np.array([x[4] for x in clean_results])
    
    plt.figure(figsize=(7, 7))

    plt.scatter(time_quad, time_inter, color='purple', alpha=0.5, s=10)

    # Drawing the diagonal line. We expect the points to fall below this line since quad takes longer.
    min_val = min(np.min(time_quad), np.min(time_inter))
    max_val = max(np.max(time_quad), np.max(time_inter))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel("Quad Time (seconds)")
    plt.ylabel("Interpolation Time (seconds)")
    plt.title(f"Execution time comparison (Sigma={sigma})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3, which="both") 

    plt.tight_layout()
    plt.savefig(f"Execution time comparison_sigma{sigma}.png", dpi=300)
    plt.close()


def plot_histo_diff(results, sigma):

    clean_results = [x for x in results if x is not None and len(x) == 5]

    quad_p = np.array([x[3] for x in clean_results])
    inter_p = np.array([x[4] for x in clean_results])
    
    differences = quad_p - inter_p

    plt.figure(figsize=(8, 5))
    sns.histplot(differences, bins=50, color="purple", alpha=0.6)

    plt.title(f"P-value Difference (Quad - Interp) for Sigma={sigma}")
    plt.xlabel("P-value Difference")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"P-Diff_Hist_sigma{sigma}.png", dpi=300)
    plt.close()

def load_and_plot(sigma):
    filename = f"results_sigma_{sigma}.pkl"
    
    try:
        print(f"Loading {filename}...")
        with open(filename, "rb") as f:
            simulation_results = pickle.load(f)
            
        print(f"Loaded {len(simulation_results)} records. Plotting...")
        
        # Now call your plotting functions on the loaded data
        plot(simulation_results, sigma)
        plot_time_comparison(simulation_results, sigma)
        plot_histo_diff(simulation_results, sigma)
        
        print("Done!")
        
    except FileNotFoundError:
        print(f"Error: Could not find file {filename}. Did you run the simulation?")

if __name__ == "__main__":
    # Just change this list to whichever sigmas you want to re-plot
    for s in [0.1, 1, 10]:
        load_and_plot(s)