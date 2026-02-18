#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 08:20:13 2025

@author: abolafia
"""

import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import re
import xarray as xr
 
# === Ensure script runs from its folder ===
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Jupyter or interactive shell
    script_dir = os.getcwd()
os.chdir(script_dir)
print("Current working directory:", os.getcwd())

# Sort files by timestamp in filename
def extract_datetime_from_filename(fname):
     m = re.match(r"(\d{10})\.LDASOUT_DOMAIN1", fname)
     return datetime.strptime(m.group(1), "%Y%m%d%H") if m else datetime.min
 
# === Read in needed parameters ===
Calib_Param_Filename = "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename, index_col=[0])["Values"].to_dict()

n_init = int(CalibParams["n_init"])
start_year  = int(CalibParams["start_year"])
start_month = int(CalibParams["start_month"])
start_day   = int(CalibParams["start_day"])
start_hour  = int(CalibParams["start_hour"])
KDAY        = int(CalibParams["KDAY_Sensitivity"])

start_dt = datetime(start_year, start_month, start_day, start_hour)
end_dt   = start_dt + timedelta(days=KDAY - 1)
end_dt   = end_dt.replace(hour=23)

# Full hourly range
all_hours = pd.date_range(start=start_dt, end=end_dt, freq="h", inclusive="both")
nhours = len(all_hours)
times_iso = [dt.isoformat() for dt in all_hours]

# === Read directories ===
Directories = pd.read_csv("Calibration_Directories.csv", index_col=[0])
Outdir_raw_parent = Directories.Path.loc["OUTDIR_INIT_sensitivity"]
HRLDAS_SETUP_FILE = Directories.Path.loc["HRLDAS_SETUP_FILE"]
# Output directory for analysis results
outdir = os.path.join(Outdir_raw_parent, "analysis/")
os.makedirs(outdir, exist_ok=True)

# --- Determine nsites from HRLDAS setup file ---
ds = xr.open_dataset(HRLDAS_SETUP_FILE, engine="netcdf4")
XLAT = np.squeeze(ds["XLAT"].values)
nsites = len(XLAT)
ds.close()

# --- Clear existing NPZ files in the output directory ---
for f in os.listdir(outdir):
    if f.endswith(".npz"):
        os.remove(os.path.join(outdir, f))
print(f"Removed existing .npz files in {outdir}")

# === Variables to extract ===
vars_of_interest = ["HFX", "LH", "SM1", "SM2", "SM3","NEE"]

#read in file of experiments to loop through:
tmp_dir = "tmp_data_sensitivity/"
df_exp_sum_filename = os.path.join(tmp_dir, "df_exp_sum_sensitivity.csv")
Experiment_df = pd.read_csv(df_exp_sum_filename)
# Ensure iteration is treated as integer
Experiment_df["iteration"] = Experiment_df["iteration"].astype(int)
# Get unique iteration numbers, sorted
unique_iterations = sorted(Experiment_df["iteration"].unique())    
    
# ===============================================================
# === MAIN LOOP: Extract data from multi-time-slice LDASOUT files
# ===============================================================
for it in unique_iterations:
    # Subset for this iteration
    sub = Experiment_df[Experiment_df["iteration"] == it]

    # Extract param_name (col 1) and init_val (col 3) from the first row
    param_name_tmp = sub["param"].iloc[0]
    init_val       = sub["init"].iloc[0]

    # Build sim_dir with a slash between directory and run name
    sim_dir = f"{Outdir_raw_parent}/run.Sensitivity_{param_name_tmp}_{init_val}"
    print(sim_dir)
    
    # Print result
    print(sim_dir)
    if not os.path.exists(sim_dir):
        print(f"Simulation directory not found: {sim_dir} — skipping iteration {param_name_tmp} val {init_val}")
        continue

    all_files = [f for f in os.listdir(sim_dir) if f.endswith(".LDASOUT_DOMAIN1")]
    if not all_files:
        print(f"No LDASOUT files found in {sim_dir} — skipping iteration {param_name_tmp} val {init_val}")
        continue

    all_files_sorted = sorted(all_files, key=extract_datetime_from_filename)

    # --- Pre-allocate arrays ---
    data_arrays = {var: np.full((nhours, nsites), np.nan) for var in vars_of_interest}
    time_total = np.array(all_hours, dtype="datetime64[ns]")

    # --- Fill arrays from files ---
    current_index = 0  # row index along Time
    n_slices_total = 0
    for f_idx, f in enumerate(all_files_sorted):
        fpath = os.path.join(sim_dir, f)
        print("fpath:", fpath)
        try:
            ds = xr.open_dataset(fpath, engine="netcdf4")
        except Exception as e:
            print(f"⚠️ Could not open {fpath}: {e}")
            continue
        Time_dim = ds["Time"].values  # scalar array
        n_slices = int(Time_dim[-1] + 1)  # convert to integer
        n_slices_total = n_slices_total+n_slices
    #only collect data for completed simulations
    if n_slices_total-1==KDAY*24:
        for f_idx, f in enumerate(all_files_sorted):
            fpath = os.path.join(sim_dir, f)
            print("fpath:", fpath)
            try:
                ds = xr.open_dataset(fpath, engine="netcdf4")
            except Exception as e:
                print(f"⚠️ Could not open {fpath}: {e}")
                continue
        
            Time_dim = ds["Time"].values  # scalar array
            n_slices = int(Time_dim[-1] + 1)  # convert to integer
        
            if n_slices > 0:
                # --- Extract HFX / LH ---
                for var in ["HFX", "LH","NEE"]:
                    if var not in ds:
                        print(f"Warning: {var} missing in {fpath}")
                        continue
                    data = np.squeeze(ds[var].values)  # shape (nsites, 1, Time) or similar
        
                    # Ensure data has shape (Time, nsites)
                    data = np.atleast_2d(data)
                    if n_slices > 1:
                        if data.shape[0] == nsites and data.shape[1] == n_slices:
                            data = data.T
                        elif data.shape[0] == n_slices and data.shape[1] == nsites:
                            pass
                        else:
                            raise ValueError(f"Unexpected data shape {data.shape}, cannot assign to array")
                        # --- Remove last time slice if this is the last file ---
                        if f_idx == len(all_files_sorted) - 1:
                            print("removing last time slice")
                            print(n_slices)
                            data = data[:-1, :]  # drop last time slice
                    else:
                        # n_slices == 1 → ensure shape is (1, nsites)
                        if data.shape[0] == nsites:
                            data = data[np.newaxis, :]
                    
                    # Assign into pre-allocated array
                    data_arrays[var][current_index:current_index + n_slices, :] = data
                    
                # --- Extract SM1–SM3 from SOIL_M ---
                if "SOIL_M" in ds:
                    soil_data = np.squeeze(ds["SOIL_M"].values)  # (nsites, nsoil_layers, Time)
                    if soil_data.ndim == 3 and soil_data.shape[1] >= 3:
                        for layer_idx, sm_name in enumerate(["SM1", "SM2", "SM3"]):
                            layer_data = soil_data[:, layer_idx, :]  # Time x nsites
                            
                            # Ensure data has shape (Time, nsites)
                            if n_slices>1:
                                if layer_data.shape[0] == nsites and layer_data.shape[1] == n_slices:
                                    layer_data = layer_data.T  # transpose to (Time, nsites)
                                elif layer_data.shape[0] == n_slices and layer_data.shape[1] == nsites:
                                    pass  # already correct
                                else:
                                    raise ValueError(f"Unexpected data shape {data.shape}, cannot assign to array")
                                    
                                # --- Remove last time slice if this is the last file ---
                                if f_idx == len(all_files_sorted) - 1:
                                      print("removing last time slice SM")
                                      layer_data = layer_data[:-1, :]  # drop last time slice
                            data_arrays[sm_name][current_index:current_index+n_slices, :] = layer_data
                    else:
                        print(f"⚠️ SOIL_M in {fpath} has insufficient layers")
                else:
                    print(f"⚠️ SOIL_M missing in {fpath}")
        
                current_index += n_slices
                ds.close()

    # --- Save NPZ ---
    out_filename = f"extracted_hourly_data_{param_name_tmp}_{init_val}.npz"
    out_path = os.path.join(outdir, out_filename)
    np.savez(
        out_path,
        HFX=data_arrays["HFX"],
        LH=data_arrays["LH"],
        NEE=data_arrays["NEE"],
        SM1=data_arrays["SM1"],
        SM2=data_arrays["SM2"],
        SM3=data_arrays["SM3"],
        time=time_total
    )
    print(f"✅ Saved {out_filename} ({nhours} x {nsites}) to {outdir}")

print("Done.")
