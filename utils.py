import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f
import pickle
import glob
import os



def _split(X, y, R_idx, feature_index, threshold):
    
    left_reg = X[:, feature_index] <= threshold
    right_reg = X[:, feature_index] > threshold

    return X[left_reg], y[left_reg], X[right_reg], y[right_reg], R_idx[left_reg], R_idx[right_reg]


def _calculate_information_gain(y, y_left, y_right):
    
    var_total = np.var(y) * len(y)
    var_left = np.var(y_left) * len(y_left)
    var_right = np.var(y_right) * len(y_right)

    return (var_total - (var_left + var_right))/ np.sqrt(len(y))

def build_P0_P1_P2(n, R1_idx, R2_idx):

    #P0 matrix
    nu_R = np.zeros((n, 1))
    nu_R[R1_idx] = 1.0/len(R1_idx)
    nu_R[R2_idx] = -1.0/len(R2_idx)
    P0 = (nu_R @ nu_R.T) / (nu_R.T @ nu_R).item()

    #P1 matrix
    e1 = np.zeros((n, 1))
    e1[R1_idx] = 1
    e2 = np.zeros((n, 1)) 
    e2[R2_idx] = 1
    P1 = (np.diagflat(e1) - (e1 @ e1.T)/len(R1_idx)) + (np.diagflat(e2) - (e2 @ e2.T)/len(R2_idx))

    #P2 matrix
    P2 = np.eye(n) - P1 - P0
    
    return P0, P1, P2

def compute_m(R1_idx, R2_idx):
    
    m = len(R1_idx) + len(R2_idx)

    return m 

def compute_comp(Y, P0, P1, P2, m):

    P2Y = P2 @ Y
    
    obs_r = (m - 2) * (np.linalg.norm(P0@Y)**2) / (np.linalg.norm(P1@Y)**2)
    
    T = np.linalg.norm(P0@Y)**2 + np.linalg.norm(P1@Y)**2

    R0 = P0@Y / np.linalg.norm(P0@Y) 
    R1 = P1@Y / np.linalg.norm(P1@Y)
    
    return obs_r, T, R0, R1, P2Y  

def reconstruct_Y(r, R0, R1, P2Y, T, m):
    y_reconstructed = (np.sqrt(r / (m - 2 + r)) * R0 + np.sqrt((m - 2) / (m - 2 + r)) * R1) * np.sqrt(T) + P2Y

    return y_reconstructed

def naive_conditional_cdf(obs_r, m):

    return f.cdf(obs_r, dfn=1, dfd=m-2)


def plot(results, tau):
        
    quad_p = [x[0][-1] for x in results]
    inter_p = [x[1][-1] for x in results]
    naive_p = [x[2] for x in results]

    #Empirical cdf
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(quad_p, color="blue", label="quad based p-values")
    sns.ecdfplot(inter_p, color="orange", label="interpolation based p-values")
    sns.ecdfplot(naive_p, color="green", label="naive p-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of P-values-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

    # Q-Q Plot
    plt.figure(figsize=(8, 5))
    sorted_p_values_quad = np.sort(quad_p)
    sorted_p_values_inter = np.sort(inter_p)
    sorted_p_values_naive = np.sort(naive_p)
    theoretical_quantiles = np.linspace(0, 1, len(results))

    plt.plot(theoretical_quantiles, sorted_p_values_quad, marker = ".", linestyle='', color="blue",
            label="quad based p-values")
    plt.plot(theoretical_quantiles, sorted_p_values_inter, marker = ".", linestyle='', color="orange", label="interpolation based p-values")
    plt.plot(theoretical_quantiles, sorted_p_values_naive, marker = ".", linestyle='', color="green", label="naive based p-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("Theoretical Uniform Quantiles")
    plt.ylabel("Empirical P-values")
    plt.title(f"Q-Q Plot: P-values-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()


def plot_time_comparison(results, tau):
    
    time_quad = np.array([x[3] for x in results])
    time_inter = np.array([x[4] for x in results])
    
    plt.figure(figsize=(7, 7))

    plt.scatter(time_quad, time_inter, color='purple', alpha=0.5, s=10)

    # Drawing the diagonal line. We expect the points to fall below this line since quad takes longer.
    min_val = min(np.min(time_quad), np.min(time_inter))
    max_val = max(np.max(time_quad), np.max(time_inter))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel("Quad Time (seconds)")
    plt.ylabel("Interpolation Time (seconds)")
    plt.title(f"Execution time comparison (Tau={tau})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3, which="both") 

    plt.tight_layout()
    plt.show()


def plot_histo_diff(results, tau):

    quad_p = np.array([x[0][-1] for x in results])
    inter_p = np.array([x[1][-1] for x in results])
    
    differences = quad_p - inter_p

    plt.figure(figsize=(8, 5))
    sns.histplot(differences, bins=50, color="purple", alpha=0.6)

    plt.title(f"P-value Difference (Quad - Interp) for Tau={tau}")
    plt.xlabel("P-value Difference")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_layers_quad(results, tau):

    quad_p_list = [x[0] for x in results]

    if not quad_p_list:
        print("No valid results to plot.")
        return

    # Determin max depth of the grown tree
    max_depth = max(len(p_arr) for p_arr in quad_p_list)

    plt.figure(figsize=(10, 6))

    # Prepare enough color palettes for the number of splits
    palette = sns.color_palette("viridis", max_depth)

    for depth in range(max_depth):
        
        # Each simulation will have differing depths
        p_vals = [p_val[depth] for p_val in quad_p_list if len(p_val) > depth]

        if p_vals:
            sns.ecdfplot(
                p_vals, 
                color=palette[depth], 
                label=f"Depth {depth + 1} (n={len(p_vals)})"
            )

    # This is the expected uniform line
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")

    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of Quad P_values at each split (tau={tau})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_layers_inter(results, tau):

    inter_p_list = [x[1] for x in results]

    if not inter_p_list:
        print("No valid results to plot.")
        return

    # Determin max depth of the grown tree
    max_depth = max(len(p_arr) for p_arr in inter_p_list)

    plt.figure(figsize=(10, 6))

    # Prepare enough color palettes for the number of splits
    palette = sns.color_palette("viridis", max_depth)

    for depth in range(max_depth):

        p_vals = [p_val[depth] for p_val in inter_p_list if len(p_val) > depth]

        if p_vals:
            sns.ecdfplot(
                p_vals, 
                color=palette[depth], 
                label=f"Depth {depth + 1} (n={len(p_vals)})"
            )

    # This is the expected uniform line
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")

    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of Interpolation P_values at each split (tau={tau})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
   

def quad_all_tau_comparison():
    
    # Dictionary to store p_values from final split linked to corresponding tau_value. {Tau_value = [p_values]}
    p_values = {}

    # 1. Find all matching files in the current directory
    pkl_files = glob.glob("results_tau_*.pkl")
    
    if not pkl_files:
        print("No 'results_tau_*.pkl' files found in the directory.")
        return

    for filename in pkl_files:   
        # File name as stated in _model_tree function is of this form: f"results_tau_{tau}_sigma_{sigma}.pkl"
        # Want to extract only the tau
        tau_str = filename.split("tau_")[-1].split("_sigma")[0]
        tau_val = float(tau_str)

        with open(filename, "rb") as f:
            results = pickle.load(f)
                    
        # Extract final split p-value 
        final_p_values = [x[0][-1] for x in results]
        
        # Add to dictionary
        p_values[tau_val] = final_p_values


    sorted_taus = sorted(p_values.keys())

    plt.figure(figsize=(10, 6))
    
    # Create a distinct color for each tau level
    palette = sns.color_palette("viridis", len(sorted_taus))
    
    # Enumerate/.items functions helps unpack dictionary: Ex) {tau1: [p_vals], tau2: p_vals} -> Iteration 0: (0, tau1, [p_vals])
    for i, tau in enumerate(sorted_taus):
        p_vals = p_values[tau]

        sns.ecdfplot(
            p_vals, 
            color=palette[i], 
            label=f"tau={tau}", 
            linewidth=2
        )

    # Plot the expected Uniform line
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)", linewidth=2)

    plt.xlabel("P-value", fontsize=12)
    plt.ylabel("ECDF", fontsize=12)
    plt.title("Comparison of P-values at Final Split Across Different Tau Levels", fontsize=14)
    plt.legend(title="Tau Parameter")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def inter_all_tau_comparison():
    
    # Dictionary to store p_values from final split linked to corresponding tau_value. {Tau_value = [p_values]}
    p_values = {}

    # 1. Find all matching files in the current directory
    pkl_files = glob.glob("results_tau_*.pkl")
    
    if not pkl_files:
        print("No 'results_tau_*.pkl' files found in the directory.")
        return

    for filename in pkl_files:   
        # File name as stated in _model_tree function is of this form: f"results_tau_{tau}_sigma_{sigma}.pkl"
        # Want to extract only the tau
        tau_str = filename.split("tau_")[-1].split("_sigma")[0]
        tau_val = float(tau_str)

        with open(filename, "rb") as f:
            results = pickle.load(f)
                    
        # Extract final split p-value 
        final_p_values = [x[1][-1] for x in results]
        
        # Add to dictionary
        p_values[tau_val] = final_p_values


    sorted_taus = sorted(p_values.keys())

    plt.figure(figsize=(10, 6))
    
    # Create a distinct color for each tau level
    palette = sns.color_palette("viridis", len(sorted_taus))
    
    # Enumerate/.items functions helps unpack dictionary: Ex) {tau1: [p_vals], tau2: p_vals} -> Iteration 0: (0, tau1, [p_vals])
    for i, tau in enumerate(sorted_taus):
        p_vals = p_values[tau]

        sns.ecdfplot(
            p_vals, 
            color=palette[i], 
            label=f"tau={tau}", 
            linewidth=2
        )

    # Plot the expected Uniform line
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)", linewidth=2)

    plt.xlabel("P-value", fontsize=12)
    plt.ylabel("ECDF", fontsize=12)
    plt.title("Comparison of P-values at Final Split Across Different Tau Levels", fontsize=14)
    plt.legend(title="Tau Parameter")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()