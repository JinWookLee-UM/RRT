import pandas as pd
import glob
import pickle

tau_levels = [0.01, 0.1, 0.5, 1, 2, 4, 8, 16]

noise_multipliers = [4, 100]
min_bucket_levels = [2, 5, 10, 20, 30, 40, 50]
sample_size_levels = [50,100,200,500]

tau = 4

files = glob.glob(f"forest_under_null_tau_{tau}_rep_*.pkl")
if files:
    combined = []
    for f in files:
        with open(f, "rb") as fh:
            combined.extend(pickle.load(fh))
    with open(f"forest_under_null_tau_{tau}_combined.pkl", "wb") as fh:
        pickle.dump(combined, fh)

files = glob.glob(f"tree_under_null_tau_{tau}_rep_*.pkl")
if files:
    combined = []
    for f in files:
        with open(f, "rb") as fh:
            combined.extend(pickle.load(fh))
    with open(f"tree_under_null_tau_{tau}_combined.pkl", "wb") as fh:
        pickle.dump(combined, fh)

files = glob.glob(f"tree_mse_tau_*_rep_*.csv")
if files:
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"tree_mse_combined.csv", index=False)

files = glob.glob(f"forest_oob_score_tau_*_rep_*.csv")
if files: 
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"forest_oob_score_combined.csv", index= False)

files = glob.glob(f"forest_r_squared_tau_*_rep_*.csv")
if files:
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"forest_r_squared_combined.csv", index= False)

files = glob.glob(f"forest_mse_tau_*_rep_*.csv")
if files:
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"forest_mse_combined.csv", index=False)

for mb in min_bucket_levels:
    for prefix in ["corrected_mdi","corrected_mdi_bhq", "naive_mdi"]:
        files = glob.glob(f"{prefix}_minbucket_{mb}_rep_*.csv")
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_minbucket_{mb}_combined.csv", index=False)

for mb in min_bucket_levels:
    for prefix in ["corrected_mdi_bhq_oob", "mdi_oob"]:
        files = glob.glob(f"{prefix}_minbucket_{mb}_rep_*.csv")
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_minbucket_{mb}_combined.csv", index=False)

for ss in sample_size_levels:
    for prefix in ["corrected_mdi", "corrected_mdi_bhq", "naive_mdi"]:
        files = glob.glob(f"{prefix}_samplesize_{ss}_rep_*.csv")
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_samplesize_{ss}_combined.csv", index=False)

for ss in sample_size_levels:
    for prefix in ["corrected_mdi_bhq_oob", "mdi_oob"]:
        files = glob.glob(f"{prefix}_samplesize_{ss}_rep_*.csv")
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_samplesize_{ss}_combined.csv", index=False)

tau = 1.0

for multiplier in noise_multipliers:
    for prefix in ["mdi", "corrected_mdi", "corrected_mdi_bhq", "corrected_mdi_bhq_oob"]:
        files = glob.glob(f"{prefix}_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv")
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_combined_tau_{tau}_noisemultiplier_{multiplier}.csv", index=False)

    files = glob.glob(f"scores_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv")
    if files:
        pd.concat([pd.read_csv(f) for f in files]).to_csv(f"scores_combined_tau_{tau}_noisemultiplier_{multiplier}.csv", index=False)

    files = glob.glob(f"auc_alt_tau_{tau}_*_noisemultiplier_{multiplier}.csv")
    if files:
        pd.concat([pd.read_csv(f) for f in files]).to_csv(f"auc_combined_tau_{tau}_noisemultiplier_{multiplier}.csv", index=False)

    for prefix in ["naive_mdi", "permutation_importance", "shap_mdi", "mdi_oob_classic"]:
        files = glob.glob(f"{prefix}_alt_tau_*_*_noisemultiplier_{multiplier}.csv")   
        files += glob.glob(f"{prefix}_alt_rep_*_noisemultiplier_{multiplier}.csv")   
        if files:
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_combined_noisemultiplier_{multiplier}.csv", index=False)

    files = glob.glob(f"baseline_auc_alt_tau_*_*_noisemultiplier_{multiplier}.csv") 
    files += glob.glob(f"baseline_auc_alt_rep_*_noisemultiplier_{multiplier}.csv")   
    if files:
        pd.concat([pd.read_csv(f) for f in files]).to_csv(f"baseline_auc_combined_noisemultiplier_{multiplier}.csv", index=False)
