import pandas as pd
import glob
import pickle
import re
import os

tau_levels = [0.01, 0.1, 0.5, 1, 2, 4, 8, 16]

noise_multipliers = [4, 100]
min_bucket_levels = [2, 5, 10, 20, 30, 40, 50]
sample_size_levels = [100,200,300,400,500]

tau = 4


def combine_csvs(files, out):
    if not files:
        return
    pd.concat([pd.read_csv(f) for f in files]).to_csv(out, index=False)
    for f in files:
        os.remove(f)


def combine_pkls(files, out):
    if not files:
        return
    combined = []
    for f in files:
        with open(f, "rb") as fh:
            combined.extend(pickle.load(fh))
    with open(out, "wb") as fh:
        pickle.dump(combined, fh)
    for f in files:
        os.remove(f)


combine_pkls(glob.glob(f"forest_under_null_tau_{tau}_rep_*.pkl"),
             f"forest_under_null_tau_{tau}_combined.pkl")

combine_pkls(glob.glob(f"tree_under_null_tau_{tau}_rep_*.pkl"),
             f"tree_under_null_tau_{tau}_combined.pkl")

combine_csvs(glob.glob(f"tree_mse_tau_*_rep_*.csv"), f"tree_mse_combined.csv")

combine_csvs(glob.glob(f"forest_oob_score_tau_*_rep_*.csv"), f"forest_oob_score_combined.csv")

combine_csvs(glob.glob(f"forest_r_squared_tau_*_rep_*.csv"), f"forest_r_squared_combined.csv")

combine_csvs(glob.glob(f"forest_mse_tau_*_rep_*.csv"), f"forest_mse_combined.csv")

for mb in min_bucket_levels:
    for prefix in ["corrected_mdi", "corrected_mdi_bhq", "naive_mdi"]:
        combine_csvs(glob.glob(f"{prefix}_minbucket_{mb}_rep_*.csv"),
                     f"{prefix}_minbucket_{mb}_combined.csv")

for mb in min_bucket_levels:
    for prefix in ["corrected_mdi_bhq_oob", "mdi_oob"]:
        combine_csvs(glob.glob(f"{prefix}_minbucket_{mb}_rep_*.csv"),
                     f"{prefix}_minbucket_{mb}_combined.csv")

# Stage 1 sanity (sample-size sweep): new 4-method set
for ss in sample_size_levels:
    for prefix in ["corrected_mdi", "corrected_mdi_oob", "standard_mdi", "mdi_oob"]:
        combine_csvs(glob.glob(f"{prefix}_samplesize_{ss}_rep_*.csv"),
                     f"{prefix}_samplesize_{ss}_combined.csv")

# Main experiment (null, A, B): one combined file per setting and sample size
for setting in ["null", "A", "B"]:
    for ss in sample_size_levels:
        combine_csvs(glob.glob(f"splits_{setting}_n_{ss}_rep_*.csv"), f"splits_{setting}_n_{ss}_combined.csv")
        combine_csvs(glob.glob(f"mdi_{setting}_n_{ss}_rep_*.csv"), f"mdi_{setting}_n_{ss}_combined.csv")

# Stage 2 (min-leaf sweep): AUC per method, one combined file per leaf size
auc_files = glob.glob("auc_minbucket_*_rep_*.csv")
auc_mbs = sorted(set(re.search(r"auc_minbucket_(.+?)_rep_", f).group(1) for f in auc_files))
for mb in auc_mbs:
    combine_csvs(glob.glob(f"auc_minbucket_{mb}_rep_*.csv"),
                 f"auc_minbucket_{mb}_combined.csv")

tau = 1.0

for multiplier in noise_multipliers:
    for prefix in ["mdi", "corrected_mdi", "corrected_mdi_bhq", "corrected_mdi_bhq_oob"]:
        combine_csvs(glob.glob(f"{prefix}_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv"),
                     f"{prefix}_combined_tau_{tau}_noisemultiplier_{multiplier}.csv")

    combine_csvs(glob.glob(f"scores_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv"),
                 f"scores_combined_tau_{tau}_noisemultiplier_{multiplier}.csv")

    combine_csvs(glob.glob(f"auc_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv"),
                 f"auc_combined_tau_{tau}_noisemultiplier_{multiplier}.csv")

    for prefix in ["naive_mdi", "permutation_importance", "shap_mdi", "mdi_oob_classic"]:
        files = glob.glob(f"{prefix}_alt_tau_*_*_noisemultiplier_{multiplier}.csv")
        files += glob.glob(f"{prefix}_alt_rep_*_noisemultiplier_{multiplier}.csv")
        combine_csvs(files, f"{prefix}_combined_noisemultiplier_{multiplier}.csv")

    files = glob.glob(f"baseline_auc_alt_tau_*_*_noisemultiplier_{multiplier}.csv")
    files += glob.glob(f"baseline_auc_alt_rep_*_noisemultiplier_{multiplier}.csv")
    combine_csvs(files, f"baseline_auc_combined_noisemultiplier_{multiplier}.csv")
