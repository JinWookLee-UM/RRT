import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f
import pickle
import glob
import pandas as pd 

def print_pertau_boxplot(filename):
    df = pd.read_csv(filename)
    sns.boxplot(x = "tau", y = "r_squared", data = df)
    plt.xlabel(r"$\tau^{*}$")
    plt.ylabel("R-squared")
    plt.tight_layout()
    plt.show()

def print_oob_boxplot(filename):
    df = pd.read_csv(filename)
    sns.boxplot(x = "tau", y = "oob_score", data = df)
    plt.xlabel(r"$\tau^{*}$")
    plt.ylabel("Oob Score")
    plt.tight_layout()
    plt.show()
 


def print_baseline_auc(filename, noise_multipliers):
      
    for multiplier in noise_multipliers:                                                                                                                                                                    
        df = pd.read_csv(filename.format(multiplier = multiplier))
        stats = df.groupby("method")["auc"].agg(                                                                                                                                                            
            mean="mean",
            se=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()   

        stats["mean_se"] = stats.apply(lambda r: f"{r['mean']:.3f} ± {r['se']:.3f}", axis=1)

        print(f"\nNoise multiplier = {multiplier}")
        print(stats[["method", "mean_se"]])

def print_importance(filename, method, tau, nm):
    df = pd.read_csv(filename.format(method = method, tau = tau, nm = nm))
    df["rep"] = df.index // 20
                                                                                                                                                                                                        
    for rep_id, group in df.groupby("rep"):                                                                                                                                                                 
        group_display = group[["FeatureIdx", "Importance"]].sort_values("FeatureIdx").reset_index(drop=True)
        print(f"Rep {rep_id + 1} ==============")                                                                                                                                                                  
        print(group_display.to_string(index=False))                                                                                                                                                         
        print()

def plot_mdi_table(filename, tau_levels, noise_multipliers):
    for multiplier in noise_multipliers:
        rows = []
        for tau in tau_levels:
            df = pd.read_csv(filename.format(tau = tau, multiplier = multiplier))
            stats = df.groupby("method")["auc"].agg(
                mean="mean",
                se=lambda x: x.std() / np.sqrt(len(x))
            ).reset_index()
            stats["tau"] = tau
            rows.append(stats)

        long_df = pd.concat(rows, ignore_index=True)
        long_df["mean_se"] = long_df.apply(lambda r: f"{r['mean']:.3f} ± {r['se']:.3f}", axis=1)

        table = long_df.pivot_table(index="method", columns="tau", values="mean_se", aggfunc="first")
        keep = ["mdi", "corrected_mdi", "corrected_mdi_bhq"]                                    
        table = table.loc[keep] 
        print(f"\nNoise multiplier = {multiplier}")
        display(table)


def plot_minbucket_importance_aggregated(results_dir, min_bucket_levels, p):

    feature_names = [f"X{i+1}" for i in range(p)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, prefix, ylabel in zip(axes,
                                   ["corrected_mdi_bhq", "naive_mdi"],
                                   ["Corrected MDI (BHQ)", "MDI"]):
        mean_matrix = np.zeros((p, len(min_bucket_levels)))
        se_matrix = np.zeros((p, len(min_bucket_levels)))

        for j, mb in enumerate(min_bucket_levels):
            df = pd.read_csv(f"{results_dir}/{prefix}_minbucket_{mb}_combined.csv")
            df["FeatureIdx"] = df["Feature"].str.extract(r"(\d+)").astype(int) - 1
            stats = df.groupby("FeatureIdx")["Importance"].agg(["mean", "sem"]).sort_index()
            mean_matrix[:, j] = stats["mean"].values
            se_matrix[:, j] = stats["sem"].values

        for i in range(p):
            ax.plot(min_bucket_levels, mean_matrix[i], marker="o", label=feature_names[i])
            ax.fill_between(min_bucket_levels,
                            mean_matrix[i] - se_matrix[i],
                            mean_matrix[i] + se_matrix[i],
                            alpha=0.15)

        ax.set_xlabel("Minimum leaf size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.show()

def plot_samplesize_importance_aggregated(results_dir, sample_size_levels, p):

    feature_names = [f"X{i+1}" for i in range(p)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, prefix, ylabel in zip(axes,
                                   ["corrected_mdi_bhq", "naive_mdi"],
                                   ["Corrected MDI (BHQ)", "MDI"]):
        mean_matrix = np.zeros((p, len(sample_size_levels)))
        se_matrix = np.zeros((p, len(sample_size_levels)))

        for j, mb in enumerate(sample_size_levels):
            df = pd.read_csv(f"{results_dir}/{prefix}_samplesize_{mb}_combined.csv")
            df["FeatureIdx"] = df["Feature"].str.extract(r"(\d+)").astype(int) - 1
            stats = df.groupby("FeatureIdx")["Importance"].agg(["mean", "sem"]).sort_index()
            mean_matrix[:, j] = stats["mean"].values
            se_matrix[:, j] = stats["sem"].values

        for i in range(p):
            ax.plot(sample_size_levels, mean_matrix[i], marker="o", label=feature_names[i])
            ax.fill_between(sample_size_levels,
                            mean_matrix[i] - se_matrix[i],
                            mean_matrix[i] + se_matrix[i],
                            alpha=0.15)

        ax.set_xlabel("Sample size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.show()

def plot_samplesize_importance_aggregated2(results_dir, sample_size_levels, p):

    feature_names = [f"X{i+1}" for i in range(p)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, prefix, ylabel in zip(axes,
                                   ["corrected_mdi_bhq_oob", "mdi_oob"],
                                   ["Corrected MDI_OOB (BHQ)", "MDI_OOB"]):
        mean_matrix = np.zeros((p, len(sample_size_levels)))
        se_matrix = np.zeros((p, len(sample_size_levels)))

        for j, mb in enumerate(sample_size_levels):
            df = pd.read_csv(f"{results_dir}/{prefix}_samplesize_{mb}_combined.csv")
            df["FeatureIdx"] = df["Feature"].str.extract(r"(\d+)").astype(int) - 1
            stats = df.groupby("FeatureIdx")["Importance"].agg(["mean", "sem"]).sort_index()
            mean_matrix[:, j] = stats["mean"].values
            se_matrix[:, j] = stats["sem"].values

        for i in range(p):
            ax.plot(sample_size_levels, mean_matrix[i], marker="o", label=feature_names[i])
            ax.fill_between(sample_size_levels,
                            mean_matrix[i] - se_matrix[i],
                            mean_matrix[i] + se_matrix[i],
                            alpha=0.15)

        ax.set_xlabel("Sample size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.show()

def plot_minbucket_importance_aggregated2(results_dir, min_bucket_levels, p):

    feature_names = [f"X{i+1}" for i in range(p)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, prefix, ylabel in zip(axes,
                                   ["corrected_mdi_bhq_oob", "mdi_oob"],
                                   ["Corrected MDI_OOB (BHQ)", "MDI_OOB"]):
        mean_matrix = np.zeros((p, len(min_bucket_levels)))
        se_matrix = np.zeros((p, len(min_bucket_levels)))

        for j, mb in enumerate(min_bucket_levels):
            df = pd.read_csv(f"{results_dir}/{prefix}_minbucket_{mb}_combined.csv")
            df["FeatureIdx"] = df["Feature"].str.extract(r"(\d+)").astype(int) - 1
            stats = df.groupby("FeatureIdx")["Importance"].agg(["mean", "sem"]).sort_index()
            mean_matrix[:, j] = stats["mean"].values
            se_matrix[:, j] = stats["sem"].values

        for i in range(p):
            ax.plot(min_bucket_levels, mean_matrix[i], marker="o", label=feature_names[i])
            ax.fill_between(min_bucket_levels,
                            mean_matrix[i] - se_matrix[i],
                            mean_matrix[i] + se_matrix[i],
                            alpha=0.15)

        ax.set_xlabel("Minimum leaf size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.show()



def plot_minbucket_importance(filename, min_bucket_levels, p):
    
    feature_names = [f"X{i+1}" for i in range(p)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, prefix, ylabel in zip(axes,
                                   ["corrected_mdi_bhq", "naive_mdi"],
                                   ["Corrected MDI (BHQ)", "MDI"]):
        importance_matrix = np.zeros((p, len(min_bucket_levels)))

        for j, mb in enumerate(min_bucket_levels):
            df = pd.read_csv(filename.format(prefix=prefix, mb=mb))
            df["FeatureIdx"] = df["Feature"].str.extract(r"(\d+)").astype(int) - 1
            df = df.set_index("FeatureIdx").sort_index()
            importance_matrix[:, j] = df["Importance"].values

        for i in range(p):
            ax.plot(min_bucket_levels, importance_matrix[i], marker="o", label=feature_names[i])

        ax.set_xlabel("Minimum leaf size")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} against min leaf size")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.show()


def compute_r_squared(forest_model, test_X, test_y):

    r_squared = 1 - np.sum((test_y - forest_model.predict(test_X))**2)/ np.sum((test_y - np.mean(test_y))**2)

    return r_squared


                   
    

def traverse_internal(node, result=None):
    if result is None:
        result = []
    if node is None or node.terminal:
        return result
    result.append(node)
    traverse_internal(node.left, result)
    traverse_internal(node.right, result)
    return result

def compute_MDI(results, threshold):

    # model.root from result
    trees = [x[2] for x in results]

    # Number of feature indexes
    p = len(set(feat for x in results for feat in x[0]))
    feature_importance = np.zeros(p)
    corrected_feature_importance = np.zeros(p)

    for tree in trees:
        internal_nodes = traverse_internal(tree)
        for node in internal_nodes:
            feature_importance[node.feature_index] += node.impurity_decrease
            if node.p_val < threshold:
                corrected_feature_importance[node.feature_index] += node.impurity_decrease

    feature_importance /= len(trees)
    corrected_feature_importance /= len(trees)

    fi = sorted(enumerate(feature_importance), key=lambda x: x[1], reverse=True)
    cfi = sorted(enumerate(corrected_feature_importance), key=lambda x: x[1], reverse=True)

    feature_names = [f"feature_{i+1}" for i in range(len(fi))]
    
    fi_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in fi],
        "Importance": [score for _, score in fi]
    })

    cfi_df = pd.DataFrame({
        "Feature": [feature_names[i] for i, _ in cfi],
        "Importance": [score for _, score in cfi]
    })

    print("MDI Feature Importance:")
    print(fi_df.to_string(index=False))
    print("\nCorrected MDI Feature Importance:")
    print(cfi_df.to_string(index=False))



def compute_threshold(results, alpha):
    pvals_flat = [pval for x in results for pval in x[1]]
    pvals = sorted(pvals_flat)
    G = len(pvals)
    reshaping_constant = sum(1/i for i in range(1, G+1))

    p_val_idx = 0
    for k, p in enumerate(pvals, 1):
        if p <= (k * alpha) / (G * reshaping_constant):
            p_val_idx = k

    if p_val_idx < G:
        first_insignificant = pvals[p_val_idx]  # index starts from 0, so this is the next one after the final significant p-value
    else:
        first_insignificant = None

    return first_insignificant

def compute_forest_threshold(p_vals, alpha):

    pvals = sorted(p_vals)
    G = len(pvals)
    reshaping_constant = sum(1/i for i in range(1, G+1))

    p_val_idx = 0
    for k, p in enumerate(pvals, 1):
        if p <= (k * alpha) / (G * reshaping_constant):
            p_val_idx = k

    if p_val_idx == 0:
        first_insignificant = 0
    elif p_val_idx < G:
        first_insignificant = pvals[p_val_idx] # index starts from 0, so this is the next one after the final significant p-value
    else:
        first_insignificant = None



    return first_insignificant



# Plot table (feature index, #total splits #of splits with p-values < 0.05, #of splits with p-values > 0.05)
# QQ/ecdf plot 
def plot_table(results, tau, threshold = 0.05):

    features_flat = [feat for x in results for feat in x[0]]
    pvals_flat = [pval for x in results for pval in x[1]]

    unique_features = sorted(set(features_flat))

    table_data = []
    for feat in unique_features:
        feat_pvals = [pval for f,pval in zip(features_flat,pvals_flat) if f==feat]
        
        total = len(feat_pvals)
        below = sum(1 for p in feat_pvals if p < threshold)
        above = sum(1 for p in feat_pvals if p >= threshold)
        index = feat + 1
        table_data.append([index,total, below, above])

    df = pd.DataFrame(table_data,
                      columns=["Feature Index", "Total Splits", f"P-value < {threshold}", f"P-value >= {threshold}"])

    fig, ax = plt.subplots(figsize=(8, len(unique_features) * 0.5 + 1))
    ax.axis("off")
    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(df.columns))))
    plt.title(f"Split by Feature -- tau={tau}")
    plt.show()
 
def plot_pvals(results, tau):
    
    p_vals = results

    #Empirical cdf
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(p_vals, color="blue", label="p-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of P-values of all splits-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

    # Q-Q Plot
    plt.figure(figsize=(8, 5))
    sorted_p_values= np.sort(p_vals)
    theoretical_quantiles = np.linspace(0, 1, len(p_vals))

    plt.plot(theoretical_quantiles, sorted_p_values, marker = ".", linestyle='', color="blue",
            label="P-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("Theoretical Uniform Quantiles")
    plt.ylabel("Empirical P-values")
    plt.title(f"Q-Q Plot: P-values of all splits-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

def plot(results, tau):
        
    p_vals = [pval for x in results for pval in x[1]]

    #Empirical cdf
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(p_vals, color="blue", label="p-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("P-value")
    plt.ylabel("ECDF")
    plt.title(f"Empirical CDF of P-values of all splits-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

    # Q-Q Plot
    plt.figure(figsize=(8, 5))
    sorted_p_values= np.sort(p_vals)
    theoretical_quantiles = np.linspace(0, 1, len(p_vals))

    plt.plot(theoretical_quantiles, sorted_p_values, marker = ".", linestyle='', color="blue",
            label="P-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("Theoretical Uniform Quantiles")
    plt.ylabel("Empirical P-values")
    plt.title(f"Q-Q Plot: P-values of all splits-- tau{tau}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

def get_path_to_root(node):
    
    path = []
    
    current = node
    
    while current is not None:
        path.append(current)
        current = current.prev_node
    
    return path

def _split(X, y, R_idx, feature_index, threshold):
    
    left_reg = X[:, feature_index] <= threshold
    right_reg = X[:, feature_index] > threshold

    return X[left_reg], y[left_reg], X[right_reg], y[right_reg], R_idx[left_reg], R_idx[right_reg]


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








def plot_layers_inter(results, tau):

    inter_p_list = [x[1] for x in results]

    if not inter_p_list:
        print("No valid results to plot.")
        return

    # Determin max depth of the grown tree
    max_depth = max(len(p_arr) for p_arr in inter_p_list)
    trees = [p_arr for p_arr in inter_p_list if len(p_arr) == max_depth]

    plt.figure(figsize=(10, 6))

    # Prepare enough color palettes for the number of splits
    palette = sns.color_palette("viridis", max_depth)

    for layer in range(max_depth):
        
        # Collect p-values from each layer and plot ecdf
        p_vals = [tree[layer] for tree in trees]
        sns.ecdfplot(
            p_vals, 
            color=palette[layer], 
            label=f"Split {layer + 1} (n={len(p_vals)})"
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
        final_p_values = [float(x[0]) for x in results]
        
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
    plt.title("Comparison of quad based P-values at Final Split Across Different Tau Levels", fontsize=14)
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
    plt.title("Comparison of Interpolation based P-values at Final Split Across Different Tau Levels", fontsize=14)
    plt.legend(title="Tau Parameter")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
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

    quad_p = np.array([x[0] for x in results])

    # Sometimes an error occurs where the tree splits once and the list simply turns into float
    inter_p = np.array([np.atleast_1d(x[1])[-1] for x in results])
    
    differences = quad_p - inter_p

    plt.figure(figsize=(8, 5))
    sns.histplot(differences, bins=100, color="purple", alpha=0.6)

    plt.title(f"P-value Difference (Quad - Interp) for Tau={tau}")
    plt.xlabel("P-value Difference")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.show()