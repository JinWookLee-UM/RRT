import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f
import pandas as pd 



def print_mse_boxplot(filename, save_path=None, highlight=None, figsize=(9, 5)):
    df = pd.read_csv(filename).sort_values("tau")

    base_tau = 0.0 if (df["tau"] == 0.0).any() else df["tau"].min()
    med = df.loc[df["tau"] == base_tau, "mse"].median()

    labels = [f"{t:g}" for t in df["tau"].unique()]
    df = df.assign(tau=df["tau"].map(lambda t: f"{t:g}"))

    plt.figure(figsize=figsize)
    ax = sns.boxplot(x="tau", y="mse", data=df, order=labels,
                     color="#9DB7D6", linewidth=1.1, fliersize=2)
    if highlight is not None:
        box = ax.patches[labels.index(f"{highlight:g}")]
        box.set_facecolor("#4C78B0")  
        box.set_linewidth(2.2)
        box.set_edgecolor("#333333")
        x0, x1 = box.get_path().get_extents().intervalx
        for line in ax.lines:
            xs = np.asarray(line.get_xdata(), dtype=float)
            if xs.size and x0 - 1e-9 <= xs.min() and xs.max() <= x1 + 1e-9:
                line.set_linewidth(2.2)
                line.set_color("#333333")
    ax.axhline(med, color="#C44E52", ls="--", lw=1.3,
               label=fr"$\tau = {base_tau:g}$ baseline")
    ax.legend(frameon=False, fontsize=10)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Test MSE")
    plt.xticks(rotation=30)
    sns.despine()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def get_path_to_root(node):
    
    path = []
    
    current = node
    
    while current is not None:
        path.append(current)
        current = current.prev_node
    
    return path


def _split(X, y, feature_index, threshold):
    left_reg = X[:, feature_index] <= threshold
    right_reg = X[:, feature_index] > threshold

    return X[left_reg], y[left_reg], X[right_reg], y[right_reg]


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


def plot_null_pvals(results_dir, n):
    splits = pd.read_csv(f"{results_dir}/splits_null_n_{n}_combined.csv")
    print(splits["rep"].nunique(), "replications")
    p_vals = splits["p_val_full"].to_numpy()

    # Empirical cdf
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(p_vals, color="blue", label="Conditional p-values")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("p-value")
    plt.ylabel("ECDF")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

    # Q-Q Plot
    plt.figure(figsize=(8, 5))
    sorted_p_values = np.sort(p_vals)
    theoretical_quantiles = np.linspace(0, 1, len(p_vals))
    plt.plot(theoretical_quantiles, sorted_p_values, marker=".", linestyle="", color="blue",
             label="Conditional p-values", rasterized=True)
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
    plt.xlabel("Theoretical Uniform Quantiles")
    plt.ylabel("Empirical p-values")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()


def rejection_rate(splits, p_col, alpha, features=None):
    if features is not None:
        splits = splits[splits["feature"].isin(features)]
    per_rep = (splits[p_col] < alpha).groupby(splits["rep"]).mean()
    return per_rep.mean(), per_rep.std() / np.sqrt(len(per_rep))


def _fmt(mean, se):
    return f"{mean:.3f} ({se:.3f})"

# Table 1 of thesis
def null_rejection_table(results_dir, sample_sizes, alphas=(0.01, 0.05, 0.10)):
    tests = {"F-test": "p_val_naive", "Conditional": "p_val_full"}

    rows, max_se = {}, 0
    for n in sample_sizes:
        splits = pd.read_csv(f"{results_dir}/splits_null_n_{n}_combined.csv")
        row = {}
        for alpha in alphas:
            for test, col in tests.items():
                mean, se = rejection_rate(splits, col, alpha)
                row[(rf"$\alpha = {alpha:.2f}$", test)] = f"{mean:.3f}"
                max_se = max(max_se, se)
        rows[f"$n = {n}$"] = row
    print(f"max SE = {max_se:.4f}")
    return pd.DataFrame(rows).T

# Table 2 of thesis
def per_feature_table(results_dir, n=500, alpha=0.05, n_trees=100):
    feature_names = ["$X_1$ (2)", "$X_2$ (4)", "$X_3$ (10)", "$X_4$ (20)", "$X_5$ (40)", "$X_6$ (cont.)", "$X_7$ (cont.)"]
    tests = {"F-test": "p_val_naive", "Conditional": "p_val_full"}

    splits = pd.read_csv(f"{results_dir}/splits_null_n_{n}_combined.csv")

    per_tree = splits.groupby(["rep", "feature"]).size().unstack(fill_value=0) / n_trees
    per_split = splits.groupby(["rep", "feature"])["impurity_decrease"].mean().unstack() * 1e3

    rows = {}
    for j, name in enumerate(feature_names):
        counts, decrease = per_tree[j], per_split[j].dropna()
        row = {"Splits per tree": f"{counts.mean():.1f} ({counts.std() / np.sqrt(len(counts)):.1f})",
               "Mean impurity decrease (x1e-3)":
                   f"{decrease.mean():.2f} ({decrease.std() / np.sqrt(len(decrease)):.2f})"}
        row.update({test: _fmt(*rejection_rate(splits, col, alpha, [j]))
                    for test, col in tests.items()})
        rows[name] = row
    return pd.DataFrame(rows).T

# Table 3 of thesis
def power_table(results_dir, sample_sizes, alpha=0.05):
    tests = {"F-test": "p_val_naive", "Conditional": "p_val_full"}

    rows = {}
    for n in sample_sizes:
        splits = pd.read_csv(f"{results_dir}/splits_A_n_{n}_combined.csv")
        rows[f"$n = {n}$"] = {("Power ($X_1$)", test): _fmt(*rejection_rate(splits, col, alpha, [0]))
                              for test, col in tests.items()}
    return pd.DataFrame(rows).T

def load_mdi(results_dir, setting, sample_sizes, alpha=0.05, n_trees=100):
    frames = []
    for n in sample_sizes:
        mdi_n = pd.read_csv(f"{results_dir}/mdi_{setting}_n_{n}_combined.csv")
        if alpha != 0.05:
            splits = pd.read_csv(f"{results_dir}/splits_{setting}_n_{n}_combined.csv",
                                 usecols=["feature", "p_val_full", "impurity_decrease", "rep"])
            significant = splits[splits["p_val_full"] < alpha]
            filtered = (significant.groupby(["rep", "feature"])["impurity_decrease"].sum() / n_trees
                        ).rename("filtered_mdi").reset_index()
            filtered["feature"] = "X" + (filtered["feature"] + 1).astype(str)
            mdi_n = (mdi_n.drop(columns="filtered_mdi")
                     .merge(filtered, on=["rep", "feature"], how="left")
                     .fillna({"filtered_mdi": 0.0}))
        frames.append(mdi_n.assign(n=n))
    return pd.concat(frames)

# Summarizing MDI over replications
def summarize_mdi(results_dir, setting, sample_sizes, alpha=0.05,
                  methods=("standard_mdi", "filtered_mdi"), save_path=None):
    mdi = load_mdi(results_dir, setting, sample_sizes, alpha)
    long = mdi.melt(id_vars=["feature", "n"], value_vars=list(methods),
                    var_name="method", value_name="mdi")
    summary = (long.groupby(["method", "feature", "n"])["mdi"]
                   .agg(mean="mean", sd="std", count="count")
                   .reset_index())
    summary["se"] = summary["sd"] / np.sqrt(summary["count"])
    if save_path is not None:
        summary.to_csv(save_path, index=False)
    return summary

# Plotting MDI by sample size
def plot_mdi_samplesize(summary, setting, sample_sizes, alpha=0.05,
                        methods=("standard_mdi", "filtered_mdi"), band="se", p=7):
    titles = {"standard_mdi": "Standard MDI",
              "filtered_mdi": "Filtered MDI" if alpha == 0.05 else rf"Filtered MDI ($\alpha = {alpha}$)",
              "mdi_oob": "MDI-oob"}
    feature_labels = [f"X{i+1}" for i in range(p)]
    colors = [
        "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
        "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"
    ]
    signal_features = {"null": set(), "A": {0}, "B": {0, 2, 5}}

    fig, axes = plt.subplots(1, len(methods), figsize=(3.7 * len(methods), 3.6), sharey=True)
    for ax, col in zip(axes, methods):
        stats = summary[summary["method"] == col].set_index(["feature", "n"])
        for i, name in enumerate(feature_labels):
            s = stats.loc[name].reindex(sample_sizes)
            width = s["sd"] if band == "sd" else s["se"]
            color = colors[i % len(colors)]
            style = "-" if i in signal_features[setting] else "--"
            ax.fill_between(sample_sizes, s["mean"] - width, s["mean"] + width,
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(sample_sizes, s["mean"], style, color=color, lw=2, marker="o", ms=4, label=name)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(titles[col])
        ax.set_xlabel("Sample size")
        ax.set_xticks(sample_sizes)
        sns.despine(ax=ax)
    axes[0].set_ylabel("MDI")
    axes[-1].legend(title="Feature", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.show()
