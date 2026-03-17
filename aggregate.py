import pandas as pd
import glob

tau_levels = [0.1,0.5,1.0,2.0, 10]
for tau in tau_levels:
    for prefix in ["mdi", "corrected_mdi", "mdi_oob", "corrected_mdi_bhq", "corrected_mdi_bhq_oob", "naive_mdi",
                "permutation_importance", "shap_mdi"]:
        files = glob.glob(f"{prefix}_alt_tau_{tau}_*.csv")
        if files:                                                                                                                                                                                               
            pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{prefix}_combined_tau_{tau}.csv", index=False)

    files = glob.glob(f"scores_alt_tau_{tau}_*.csv")
    if files:                                                    
        pd.concat([pd.read_csv(f) for f in files]).to_csv(f"scores_combined_tau_{tau}.csv", index=False)

    files = glob.glob(f"auc_alt_tau_{tau}_*.csv")
    if files:  
        pd.concat([pd.read_csv(f) for f in files]).to_csv(f"auc_combined_tau_{tau}.csv", index=False)

files = glob.glob("baseline_auc_alt_tau_*.csv")
pd.concat([pd.read_csv(f) for f in files]).to_csv("baseline_auc_combined.csv", index=False)
