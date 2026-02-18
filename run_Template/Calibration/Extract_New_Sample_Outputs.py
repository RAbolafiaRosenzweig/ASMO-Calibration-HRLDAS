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
import sys


#read in which metrics will be calculated:
Metric_Filename = "Evaluation_metrics.csv"
MetricSelection = pd.read_csv(Metric_Filename, index_col=[0])["Logic"].to_dict()
SHbias_logic = int(MetricSelection["SHbias"])
SHcorrelation_logic = int(MetricSelection["SHcorrelation"])
LHbias_logic = int(MetricSelection["LHbias"])
LHcorrelation_logic = int(MetricSelection["LHcorrelation"])
SMLHcouplingBias_logic = int(MetricSelection["SMLHcouplingBias"])
SMLHcouplingCorrelation_logic = int(MetricSelection["SMLHcouplingCorrelation"])
NEEbias_logic = int(MetricSelection["NEEbias"])
NEEcorrelation_logic = int(MetricSelection["NEEcorrelation"])

iteration = int(sys.argv[1])
print(f"Received iteration = {iteration}")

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

n_new = int(CalibParams["n_new"])
start_year  = int(CalibParams["start_year"])
start_month = int(CalibParams["start_month"])
start_day   = int(CalibParams["start_day"])
start_hour  = int(CalibParams["start_hour"])
KDAY        = int(CalibParams["KDAY"])

start_dt = datetime(start_year, start_month, start_day, start_hour)
end_dt   = start_dt + timedelta(days=KDAY - 1)
end_dt   = end_dt.replace(hour=23)

# Full hourly range
all_hours = pd.date_range(start=start_dt, end=end_dt, freq="h", inclusive="both")
nhours = len(all_hours)
times_iso = [dt.isoformat() for dt in all_hours]
nslices_total = len(times_iso)

# === Read directories ===
Directories = pd.read_csv("Calibration_Directories.csv", index_col=[0])
OUTDIR_NewSamples_parent =  Directories.Path.loc["OUTDIR_NewSamples_parent"]
HRLDAS_SETUP_FILE = Directories.Path.loc["HRLDAS_SETUP_FILE"]
# Output directory for analysis results
outdir = OUTDIR_NewSamples_parent+"/Batch%d/analysis/"%iteration
os.makedirs(outdir, exist_ok=True)
print(f"Created output directory: {outdir}")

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
vars_of_interest = []
# HFX
if SHbias_logic == 1 or SHcorrelation_logic == 1:
    vars_of_interest.append("HFX")
# LH
if LHbias_logic == 1 or LHcorrelation_logic == 1 or SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:
    vars_of_interest.append("LH")
# SM1, SM2, SM3
if SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:
    vars_of_interest.extend(["SM1", "SM2", "SM3"])
# NEE
if NEEbias_logic == 1 or NEEcorrelation_logic == 1:
    vars_of_interest.append("NEE")

# ===============================================================
# === MAIN LOOP: Extract data from multi-time-slice LDASOUT files
# ===============================================================
for iter_index in range(1, n_new + 1):
    sim_dir = os.path.join(OUTDIR_NewSamples_parent, f"Batch{iteration}/run.NewSample{iter_index}")
    if not os.path.exists(sim_dir):
        print(f"Simulation directory not found: {sim_dir} — skipping iteration {iter_index}")
        continue

    all_files = [f for f in os.listdir(sim_dir) if f.endswith(".LDASOUT_DOMAIN1")]
    if not all_files:
        print(f"No LDASOUT files found in {sim_dir} — skipping iteration {iter_index}")
        continue

    all_files_sorted = sorted(all_files, key=extract_datetime_from_filename)

    # --- Pre-allocate arrays ---
    data_arrays = {var: np.full((nhours, nsites), np.nan) for var in vars_of_interest}
    time_total = np.array(all_hours, dtype="datetime64[ns]")

    # --- Fill arrays from files ---
    current_index = 0  # row index along Time
    for f_idx, f in enumerate(all_files_sorted):
        fpath = os.path.join(sim_dir, f)
        #print("fpath:", fpath)
        try:
            ds = xr.open_dataset(fpath, engine="netcdf4")
        except Exception as e:
            print(f"⚠️ Could not open {fpath}: {e}")
            continue
    
        Time_dim = ds["Time"].values  # scalar array
        n_slices = int(Time_dim[-1] + 1)  # convert to integer
        # --- Extract variables of interest ---
        if n_slices > 0:
            # === HFX ===
            if "HFX" in vars_of_interest:
                if "HFX" in ds:
                    data = np.squeeze(ds["HFX"].values)
                    # Ensure (Time, nsites)
                    data = np.atleast_2d(data)
                    if n_slices > 1:
                        if data.shape[0] == nsites and data.shape[1] == n_slices:
                            data = data.T
                        if f_idx == len(all_files_sorted) - 1:
                            data = data[:-1, :]
                    
                    nrows = data.shape[0]
                    if nrows == n_slices + 1:
                        # data has one extra row → drop last row
                        data = data[:-1, :]
                    elif n_slices == nrows + 1:
                        # n_slices is one too large → reduce it
                        n_slices -= 1
                    data_arrays["HFX"][current_index:current_index+n_slices, :] = data
                else:
                    print(f"⚠️ HFX missing in {fpath}")

            # === LH ===
            if "LH" in vars_of_interest or SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:
                if "LH" in ds:
                    data = np.squeeze(ds["LH"].values)
                    data = np.atleast_2d(data)
                    if n_slices > 1:
                        if data.shape[0] == nsites and data.shape[1] == n_slices:
                            data = data.T
                        if f_idx == len(all_files_sorted) - 1:
                            data = data[:-1, :]
                    nrows = data.shape[0]
                    if nrows == n_slices + 1:
                        # data has one extra row → drop last row
                        data = data[:-1, :]
                    elif n_slices == nrows + 1:
                        # n_slices is one too large → reduce it
                        n_slices -= 1
                    data_arrays["LH"][current_index:current_index+n_slices, :] = data
                else:
                    print(f"⚠️ LH missing in {fpath}")

            # === SOIL_M → SM1, SM2, SM3 ===
            if any(sm in vars_of_interest for sm in ["SM1","SM2","SM3"]):
                if "SOIL_M" in ds:
                    soil_data = np.squeeze(ds["SOIL_M"].values)
                    if soil_data.ndim == 3 and soil_data.shape[1] >= 3:
                        for layer_idx, sm_name in enumerate(["SM1", "SM2", "SM3"]):
                            if sm_name not in vars_of_interest:
                                continue

                            layer = soil_data[:, layer_idx, :]  # (nsites, Time) or (Time, nsites)
                            if layer.shape[0] == nsites:
                                layer = layer.T
                            if f_idx == len(all_files_sorted) - 1:
                                layer = layer[:-1,:]
                                
                            nrows = data.shape[0]
                            if nrows == n_slices + 1:
                                # data has one extra row → drop last row
                                data = data[:-1, :]
                            elif n_slices == nrows + 1:
                                # n_slices is one too large → reduce it
                                n_slices -= 1
                            data_arrays[sm_name][current_index:current_index+n_slices, :] = layer
                    else:
                        print(f"⚠️ SOIL_M in {fpath} has insufficient layers")
                else:
                    print(f"⚠️ SOIL_M missing in {fpath}")

            # === NEE ===
            if "NEE" in vars_of_interest:
                if "NEE" in ds:
                    data = np.squeeze(ds["NEE"].values)
                    if data.shape[0] == nsites:
                        data = data.T
                    if f_idx == len(all_files_sorted) - 1:
                        data = data[:-1,:]
                    nrows = data.shape[0]
                    if nrows == n_slices + 1:
                        # data has one extra row → drop last row
                        data = data[:-1, :]
                    elif n_slices == nrows + 1:
                        # n_slices is one too large → reduce it
                        n_slices -= 1
                    data_arrays["NEE"][current_index:current_index+n_slices, :] = data
                else:
                    print(f"⚠️ NEE missing in {fpath}")

            current_index += n_slices
            ds.close()

    # --- Save NPZ ---
    out_filename = f"extracted_hourly_data_iter{iter_index}.npz"
    out_path = os.path.join(outdir, out_filename)
    save_dict = {var: data_arrays[var] for var in vars_of_interest}
    save_dict["time"] = time_total
    np.savez(out_path, **save_dict)
    print(f"✅ Saved {out_filename} ({nhours} x {nsites}) to {outdir}")

print("Done.")
