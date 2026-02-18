#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 12:38:14 2025

@author: abolafia
"""

#import libraries
import os
import shutil
#from scipy.stats import qmc
import numpy as np
import pandas as pd
# from sklearn.preprocessing import StandardScaler
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
# from noahmptbl_io import float_nsf,write_noahmptbl,read_noahmp_table
# from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import glob
# import subprocess
# import re
# import time
# import sys
from scipy.io import savemat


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

#Read in needed calibration parameters:
Calib_Param_Filename= "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename,index_col=[0])    
CalibParams = CalibParams["Values"].to_dict()
tolerance = float(CalibParams["tolerance"])

#Read in directories:
Directory_Filename= "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename,index_col=[0])    
dir_lis = Directories.index.values
OUTDIR_INIT_parent =  Directories.Path.loc["OUTDIR_INIT_parent"]
OUTDIR_NewSamples_parent =  Directories.Path.loc["OUTDIR_NewSamples_parent"]
Final_Outdir =  Directories.Path.loc["Final_Outdir"]
tmp_dir = "tmp_data/"

#read in parameters:
AdjParam_Filename = "Adjustable_Parameters.csv"
AdjParams = pd.read_csv(AdjParam_Filename,index_col=[0])    
# Keep only rows where 'Adjust' == 1
df_sel = AdjParams[AdjParams['Adjust'] == 1]
param_list = df_sel.index.values

def is_pareto(costs, maximize=None, tol=0.0):
    """
    Correct Pareto non-dominated filter.
    Assumes minimization unless `maximize` is specified.
    """
    costs = np.asarray(costs, dtype=float)

    # Convert maximization to minimization
    if maximize is not None:
        costs = costs.copy()
        for col in maximize:
            costs[:, col] *= -1

    n_points = costs.shape[0]
    is_dominated = np.zeros(n_points, dtype=bool)

    for i in range(n_points):
        if is_dominated[i]:
            continue

        # Compare all points j against i
        diff = costs - costs[i]   # j - i

        # j dominates i if j <= i in all objectives
        # and strictly better in at least one
        dominates_i = (
            np.all(diff <= tol, axis=1) &
            np.any(diff < -tol, axis=1)
        )

        dominates_i[i] = False  # ignore self

        if np.any(dominates_i):
            is_dominated[i] = True

    return ~is_dominated

#get the full list of objective functions:
# Start with the INIT file, then the "NewSample" files in sorted order
init_file = os.path.join(tmp_dir, "Eval_Metrics_INIT.npz")
new_files = sorted(glob.glob(os.path.join(tmp_dir, "Eval_Metrics_NewSample*.npz")))
# Combine them into a list in the desired order
all_files = [init_file] + new_files
# --- 2. Loop and aggregate ---
print("aggregating objective functions")
Y_list = []
for f in all_files:
    if not os.path.exists(f):
        print(f"Warning: file not found -> {f}")
        continue

    data = np.load(f)
    if "objective_matrix" not in data:
        print(f"Warning: 'objective_matrix' not found in {f}")
        continue

    objective_matrix = data["objective_matrix"]
    Y_list.append(objective_matrix)

# --- 3. Stack and clean ---
if len(Y_list) == 0:
    raise ValueError("No valid objective_matrix data found in tmp_dir")
# Vertically concatenate all matrices
Y_all = np.vstack(Y_list)
print(f"Final shape of Y_all: {Y_all.shape}")

#get X:
print("aggregating predictors")

init_file = os.path.join(tmp_dir, "Param_Perturbations_INIT.csv")
new_files = sorted(glob.glob(os.path.join(tmp_dir, "X_new_iter*.csv")))

# Combine in desired order
all_files = [init_file] + new_files

X_list = []
ncols_ref = None

#for f in all_files:
iteration= 0
for f in all_files:
    if not os.path.exists(f):
        print(f"Warning: file not found -> {f}")
        continue

    df = pd.read_csv(f)
    arr = df.to_numpy()  # convert to numpy array

    if ncols_ref is None:
        ncols_ref = arr.shape[1]  # first file sets expected number of columns
    else:
        if arr.shape[1] != ncols_ref:
            print(f"⚠️ Skipping {f}: expected {ncols_ref} cols, found {arr.shape[1]}")
            continue

    X_list.append(arr)
    iteration = iteration+1
# Concatenate along rows (stack vertically)
if len(X_list) == 0:
    raise ValueError("No valid parameter arrays found")

X_all = np.vstack(X_list)
print(f"✅ Final X_all shape: {X_all.shape}")

# remove NaN rows
if X_all.shape[0] != Y_all.shape[0]:
    raise ValueError("X_all and Y_all must have the same number of rows before cleaning.")

# Create a boolean mask where rows are valid (no NaNs in either array)
mask = ~(
    np.isnan(X_all).any(axis=1) |  # any NaN in a row of X_all
    np.isnan(Y_all).any(axis=1)    # or any NaN in a row of Y_all
)

# Apply mask to both arrays
X_all_clean = X_all[mask]
Y_all_clean = Y_all[mask]

#After convergence derive the latest pareto front  
acq_for_pareto = Y_all_clean.copy()

pareto_mask = is_pareto(acq_for_pareto)
cand_idx = np.where(pareto_mask)[0]
print("n non-dominated solutions:",len(cand_idx))

Pareto_Y = acq_for_pareto[cand_idx,:]
#select a single best parameter perturbation set:
col_mins = Pareto_Y.min(axis=0)
col_maxs = Pareto_Y.max(axis=0)

print(Pareto_Y)
print("Column-wise minimum values:", col_mins)
print("Column-wise maximum values:", col_maxs)

# acq_for_pareto: shape (n_sims, n_obj)
col_means = np.mean(Pareto_Y, axis=0)  # mean per objective (column)
# fractional difference for each value relative to its column mean
Pareto_Y_fracDiff = (Pareto_Y - col_means) / np.abs(col_means)
# sum across objectives (columns), keeping one value per simulation (row)
row_scores = np.mean(Pareto_Y_fracDiff, axis=1)

# select the index of the best (smallest) total fractional difference
best_row_idx_tmp = np.argmin(row_scores)
best_row_idx = cand_idx[best_row_idx_tmp]

Best_metrics = Y_all_clean[best_row_idx,:]

metric_names = []
if SHbias_logic == 1:
    metric_names.append("Mean |bias| SH")
if SHcorrelation_logic == 1:
    metric_names.append("R(SH)")
if LHbias_logic == 1: 
    metric_names.append("Mean |bias| LH")
if LHcorrelation_logic == 1: 
    metric_names.append("R(LH)")
if SMLHcouplingBias_logic == 1: 
    metric_names.append("SM-LH coupling |bias|")
if SMLHcouplingCorrelation_logic == 1:    
    metric_names.append("R(SM-LH) coupling")
if NEEbias_logic == 1: 
    metric_names.append("Mean |bias| NEE")
if NEEcorrelation_logic == 1:
    metric_names.append("R(NEE)")

for name, value in zip(metric_names, Best_metrics):
    print(f"{name}: {value:.4f}")

Best_Parameter_Perturbations = X_all_clean[best_row_idx,:]
print("Best_Parameter_Perturbations:",Best_Parameter_Perturbations)
output_file = os.path.join(tmp_dir, "Best_Parameter_Perturbations.csv")
df_best = pd.DataFrame([Best_Parameter_Perturbations.ravel()], columns=param_list)
df_best.to_csv(output_file, index=False)

#determine which simulation produced this best solution:
batch_idx = None
sample_idx = None

# Check INIT file first
df_init = pd.read_csv(init_file)
for idx, row in df_init.iterrows():
    if np.allclose(row.values, Best_Parameter_Perturbations, atol=tolerance):
        batch_idx = 0
        sample_idx = idx
        break  # stop after first match

# If not found in INIT, check X_new_iter*.csv files
if batch_idx is None:
    for i in range(1, iteration):
        xnew_file = os.path.join(tmp_dir, f"X_new_iter{i}.csv")
        if not os.path.exists(xnew_file):
            continue
        df_xnew = pd.read_csv(xnew_file)
        for idx, row in df_xnew.iterrows():
            if np.allclose(row.values, Best_Parameter_Perturbations, atol=tolerance):
                batch_idx = i
                sample_idx = idx
                break
        if batch_idx is not None:
            break  # stop searching after first match

# Create dataframe with single row
found_df = pd.DataFrame({"batch_idx": [batch_idx], "sample_idx": [sample_idx]})

print(f"Best solution is Batch {batch_idx} Sample {sample_idx}")
output_file = os.path.join(tmp_dir, "Best_Simulation_Batch_and_Sample.csv")
found_df.to_csv(output_file, index=False)
print(f"Saved results to {output_file}")

#export the data:
if batch_idx==0:
    outfilepath = OUTDIR_INIT_parent+"/analysis/"+f"extracted_hourly_data_iter{sample_idx}.npz"
else:
    outfilepath = OUTDIR_NewSamples_parent+f"/Batch{batch_idx}/"+"/analysis/"+f"extracted_hourly_data_iter{sample_idx}.npz"

# --- Copy the .npz file ---
if os.path.exists(Final_Outdir):
    shutil.rmtree(Final_Outdir)
os.makedirs(Final_Outdir, exist_ok=True)
npz_copy_path = os.path.join(Final_Outdir, os.path.basename(outfilepath))
shutil.copy2(outfilepath, npz_copy_path)
print(f"Copied .npz file to: {npz_copy_path}")

# --- Save also as a .mat file ---
# Load npz data
npz_data = np.load(outfilepath)

# Convert to dictionary for savemat
mat_dict = {key: npz_data[key] for key in npz_data.files}

# Define .mat file path (same name, just different extension)
mat_path = os.path.join(
    Final_Outdir,
    os.path.splitext(os.path.basename(outfilepath))[0] + ".mat"
)

savemat(mat_path, mat_dict)
print(f"Saved .mat file to: {mat_path}")