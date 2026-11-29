import pandas as pd
import glob
import os

sample_size_levels = [100,200,300,400,500]


def combine_csvs(files, out):
    if not files:
        return
    pd.concat([pd.read_csv(f) for f in files]).to_csv(out, index=False)
    for f in files:
        os.remove(f)


combine_csvs(glob.glob(f"forest_mse_tau_*_rep_*.csv"), f"forest_mse_combined.csv")

# One combined file per setting and sample size for null setting, Setting A, Setting B
for setting in ["null", "A", "B"]:
    for ss in sample_size_levels:
        combine_csvs(glob.glob(f"splits_{setting}_n_{ss}_rep_*.csv"), f"splits_{setting}_n_{ss}_combined.csv")
        combine_csvs(glob.glob(f"mdi_{setting}_n_{ss}_rep_*.csv"), f"mdi_{setting}_n_{ss}_combined.csv")
