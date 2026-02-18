#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute mean differences between upper and lower HRLDAS sensitivity runs.

For each unique parameter:
    • Look for extracted_hourly_data_<param>_1.npz (lower)
    • Look for extracted_hourly_data_<param>_2.npz (upper)
    • Load variables 
    • Compute multisite mean time series for each variable
    • Compute mean difference (upper − lower)
    • Store results in a table and write to CSV
"""

import os
import numpy as np
import pandas as pd


# Directories
Directories = pd.read_csv("Calibration_Directories.csv", index_col=[0])
Outdir_raw_parent = Directories.Path.loc["OUTDIR_INIT_sensitivity"]
NPZ_DIR = os.path.join(Outdir_raw_parent, "analysis/")  
tmp_dir = "tmp_data_sensitivity/"

# Path to the experiment summary file
EXPERIMENT_DF = os.path.join(tmp_dir, "df_exp_sum_sensitivity.csv")
 
# Variables that were saved into each NPZ file
VARS = ["HFX", "LH", "SM1", "SM2", "SM3","NEE"]

# Output CSV filename
OUTFILE = os.path.join(tmp_dir, "mean_upper_minus_lower_ABSdifferences.xlsx")
TXTFILE = os.path.join(tmp_dir, "top_sensitivity_parameters.txt")

# ================================
# Load experiment table
# ================================
df = pd.read_csv(EXPERIMENT_DF)

# Unique parameters to loop through
unique_params = sorted(df["param"].unique())

results = []

# Remove first 24*30 hours (30 days) / spinup
cut = 24 * 30

# ================================
# Main loop over parameters
# ================================
for param in unique_params:

    file_lower = os.path.join(NPZ_DIR, f"extracted_hourly_data_{param}_1.npz")
    file_upper = os.path.join(NPZ_DIR, f"extracted_hourly_data_{param}_2.npz")

    # Check that both exist
    if not (os.path.exists(file_lower) and os.path.exists(file_upper)):
        print(f"Skipping {param}: missing one or both NPZ files.")
        continue

    # Load both NPZ files
    lower = np.load(file_lower)
    upper = np.load(file_upper)

    # Store results for this parameter
    row = {"param": param}

    # --------------------------------------
    # Compute upper-lower mean differences
    # --------------------------------------
    for v in VARS:

        arr_low = lower[v]      # shape (time, sites)
        arr_up  = upper[v]
        
        arr_low = np.where(arr_low < -9999, np.nan, arr_low)
        arr_up  = np.where(arr_up  < -9999, np.nan, arr_up)

        # Multisite mean → 1D time series
        ts_low = np.nanmean(arr_low, axis=1)
        ts_up  = np.nanmean(arr_up, axis=1)
        
        # Remove first month
        ts_low = ts_low[cut:]
        ts_up  = ts_up[cut:]

        # Mean difference (UPPER − LOWER)
        mean_diff = np.nanmean(np.abs(ts_up - ts_low))

        row[v] = mean_diff
        
        print("================")   
        print(param)
        print(v)
        print(mean_diff)
        print(np.nanmean(ts_up))
        print(np.nanmean(ts_low))
        print(ts_up.shape)
        print("================")        
    results.append(row)

# ================================
# Convert to DataFrame and save
# ================================
df_out = pd.DataFrame(results)
# Sort for readability
df_out = df_out.sort_values("param").reset_index(drop=True)
# Write to Excel
df_out.to_excel(OUTFILE, index=False)
print("\n✅ Finished computing mean differences.")
print(f"Saved output table to: {OUTFILE}")

# ================================================================
# === Load output table and print most sensitive parameters
# === and write results to a text file
# ================================================================

print("\n=== Sensitivity Ranking (Top 10 per variable) ===")

df_rank = pd.read_excel(OUTFILE)

variables = ["HFX", "LH", "SM1", "SM2", "SM3","NEE"]

# Build text output
lines = []
lines.append("Most Sensitive Parameters per Variable\n")
lines.append("============================================\n")

for v in variables:
    if v not in df_rank.columns:
        lines.append(f"\nVariable {v} not found in output table — skipping.\n")
        continue

    df_sorted = df_rank.sort_values(by=v, ascending=False)
    top10_params = df_sorted["param"].head(10).tolist()

    lines.append(f"\nThe most sensitive parameters for {v} are:\n")
    for i, p in enumerate(top10_params, start=1):
        lines.append(f"  {i}. {p}\n")

# Convert list → single text block
text_output = "".join(lines)

# Print to screen
print(text_output)

# Save to a text file
with open(TXTFILE, "w") as f:
    f.write(text_output)

print(f"\n✅ Saved sensitivity ranking to: {TXTFILE}")

