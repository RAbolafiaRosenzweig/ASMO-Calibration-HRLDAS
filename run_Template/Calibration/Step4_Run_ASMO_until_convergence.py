#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 15:31:07 2025

@author: abolafia
"""
#import libraries
import os
import shutil
from scipy.stats import qmc
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.model_selection import KFold, cross_val_predict
from noahmptbl_io import float_nsf,write_noahmptbl,read_noahmp_table
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import glob
import subprocess
import re
import time
import sys

#read in parameter bounds:
AdjParam_Filename = "Adjustable_Parameters.csv"
AdjParams = pd.read_csv(AdjParam_Filename,index_col=[0])    
# Keep only rows where 'Adjust' == 1
df_sel = AdjParams[AdjParams['Adjust'] == 1]
param_list = df_sel.index.values

param_tollist = param_list.tolist()
nparams = len(param_list)
l_bounds = df_sel["Min"]
u_bounds = df_sel["Max"]

if "DRYSMC" in param_list and "WLTSMC" in param_list:
    idx_DRYSMC = param_tollist.index("DRYSMC")
    idx_WLTSMC = param_tollist.index("WLTSMC")

if "HVT" in param_list and "HVB" in param_list:
    idx_HVT = param_tollist.index("HVT")
    idx_HVB = param_tollist.index("HVB")

if "ALBSAT_VIS" in param_list and "ALBSAT_NIR" in param_list:
    idx_ALBSAT_VIS = param_tollist.index("ALBSAT_VIS")
    idx_ALBSAT_NIR = param_tollist.index("ALBSAT_NIR")
    
if "ALBDRY_VIS" in param_list and "ALBDRY_NIR" in param_list:
    idx_ALBDRY_VIS = param_tollist.index("ALBDRY_VIS")
    idx_ALBDRY_NIR = param_tollist.index("ALBDRY_NIR")
    
if "RHOL_VIS" in param_list and "RHOL_NIR" in param_list:
    idx_RHOL_VIS = param_tollist.index("RHOL_VIS")
    idx_RHOL_NIR = param_tollist.index("RHOL_NIR")

if "RHOS_VIS" in param_list and "RHOS_NIR" in param_list:
    idx_RHOS_VIS = param_tollist.index("RHOS_VIS")
    idx_RHOS_NIR = param_tollist.index("RHOS_NIR")
    
if "TAUL_VIS" in param_list and "TAUL_NIR" in param_list:
    idx_TAUL_VIS = param_tollist.index("TAUL_VIS")
    idx_TAUL_NIR = param_tollist.index("TAUL_NIR")
    
if "TAUS_VIS" in param_list and "TAUS_NIR" in param_list:
    idx_TAUS_VIS = param_tollist.index("TAUS_VIS")
    idx_TAUS_NIR = param_tollist.index("TAUS_NIR")
    
#Read in needed calibration parameters:
Calib_Param_Filename= "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename,index_col=[0])    
CalibParams = CalibParams["Values"].to_dict()
max_iter = int(CalibParams["max_iter"])
seed = int(CalibParams["seed"])
candidate_pool = int(CalibParams["candidate_pool"])
n_new = int(CalibParams["n_new"])
tolerance = float(CalibParams["tolerance"])
convergence_counter_max = float(CalibParams["convergence_counter_max"])
project_number = str(CalibParams["PRJnumber"])
start_year = str(CalibParams["start_year"])
start_month = str(CalibParams["start_month"])
start_day = str(CalibParams["start_day"])
start_hour = str(CalibParams["start_hour"])
start_minute = str(CalibParams["start_minute"])
KDAY = str(CalibParams["KDAY"])
SPLIT_OUTPUT_COUNT = str(CalibParams["SPLIT_OUTPUT_COUNT"])
current_iter = int(CalibParams["current_iter"])

#Read in directories:
Directory_Filename= "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename,index_col=[0])    
dir_lis = Directories.index.values
Template_rundir =  Directories.Path.loc["TemplateDir"]
SAMPLES_rundir_Parent =  Directories.Path.loc["SAMPLES_rundir_Parent"]
PBS_run_filename =  Directories.Path.loc["PBS_run_FileName"]
Executable_filename =  Directories.Path.loc["Executable"]
#define information that will be used to update the namelist file:
HRLDAS_SETUP_FILE =  Directories.Path.loc["HRLDAS_SETUP_FILE"]
INDIR_namelist =  Directories.Path.loc["INDIR"]
OUTDIR_NewSamples_parent =  Directories.Path.loc["OUTDIR_NewSamples_parent"]
RESTART_FILENAME =  Directories.Path.loc["RESTART_FILENAME"]
Final_Outdir =  Directories.Path.loc["Final_Outdir"]

script_dir = os.path.dirname(os.path.abspath(__file__))
tmp_dir = "tmp_data/"

os.makedirs(SAMPLES_rundir_Parent, exist_ok=True)
os.makedirs(OUTDIR_NewSamples_parent, exist_ok=True)

extraction_script = "Extract_New_Sample_Outputs.py"
ObjFunc_script = "Calculate_NewSample_Objective_Functions.py"

Param_perturb_filename_INIT = os.path.join(tmp_dir, "Param_Perturbations_INIT.csv")
Param_perturb_filename2_INIT = os.path.join(tmp_dir, "Param_Perturbations_INIT_Long.csv")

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


def get_last_LDASOUT_file(out_dir_raw):
    """Return the name of the last .LDASOUT_DOMAIN1 file sorted by timestamp."""
    if not os.path.exists(out_dir_raw):
        return None
    files = [f for f in os.listdir(out_dir_raw) if f.endswith(".LDASOUT_DOMAIN1")]
    if not files:
        return None
    
    # Sort by timestamp in filename (YYYYMMDDHH)
    def extract_datetime_from_filename(fname):
        m = re.match(r"(\d{10})\.LDASOUT_DOMAIN1", fname)
        return m.group(1) if m else ""
    
    files_sorted = sorted(files, key=extract_datetime_from_filename)
    return files_sorted[-1]  # last file
    
def wait_for_file(filepath, interval=60):
    """Wait until a file exists."""
    print(f"⏳ Waiting for file to appear: {filepath}")
    while not os.path.exists(filepath):
        time.sleep(interval)
    print(f"✅ File found: {filepath}")
    
# Remove all subdirectories if the parent run directory already existed
if current_iter==1:
    for item in os.listdir(SAMPLES_rundir_Parent):
        item_path = os.path.join(SAMPLES_rundir_Parent, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
    #create parent run directory if it does not exist       
    os.makedirs(SAMPLES_rundir_Parent, exist_ok=True)
    
    # Remove all subdirectories if the parent output directory already existed
    for item in os.listdir(OUTDIR_NewSamples_parent):
        item_path = os.path.join(OUTDIR_NewSamples_parent, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
            
#create parent run directory if it does not exist       
os.makedirs(OUTDIR_NewSamples_parent, exist_ok=True)
   
#define other filenames in the template directory:
namelist_filename = "namelist.hrldas"
Urban_Param_tables = "URBPARM*"
snicar_params = "snicar*"
noahmptable = Template_rundir+'NoahmpTable.TBL'

#if we are not starting the 1st iteration, then gather data across the former iterations that will be used in the ML training:

#read in param perturbations applied in INIT runs (Step 1):
df_param_perturbs = pd.read_csv(Param_perturb_filename2_INIT)
#remove the "x"
df_param_perturbs["value"] = (
    df_param_perturbs["value"]
    .astype(str)
    .str.replace(r"[^0-9.\-eE+]", "", regex=True)  # keep digits, ., -, e, E
    .astype(float)
)
#convert to array of param values of ninit x nparams
param_order = df_param_perturbs["param"].drop_duplicates().tolist()
X = df_param_perturbs.pivot(index="init", columns="param", values="value")
X = X[param_order]
X_array = X.to_numpy()

#normalize the predictors:
x_scaler = StandardScaler().fit(X_array)
Xs = x_scaler.transform(X)

#read in objective functions from INIIT (Step 3):
objfunc_filename_INIT = os.path.join(tmp_dir, "Eval_Metrics_INIT.npz")
data = np.load(objfunc_filename_INIT)
objective_matrix = data["objective_matrix"]
objfunc_data = pd.DataFrame(objective_matrix)

#if objfunc_data shows NaN for a specific row, remove this from both objfunc_data & Xs
objfunc_data_clean = objfunc_data.dropna() #maintains original indices
objfunc_data_clean_array = objfunc_data_clean.to_numpy()
Xs_clean = Xs[objfunc_data_clean.index, :]

#create the Gaussian Process model that relates param vals to obj funcs
#if params use a multiplier, the specific multiplier will be used as the predictor:
# Create an empty list or dict to store GPR models
n_metrics = objfunc_data.shape[1]
gp_models = []
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))

# Loop over each objective function column
kf = KFold(n_splits=5, shuffle=True, random_state=0)
for i in range(n_metrics):
    y = objfunc_data_clean_array[:,i]
    
    # Initialize and fit Gaussian Process model
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,          # regularization term (nugget)
        normalize_y=True,    # normalize target
        n_restarts_optimizer=5,
        random_state=0
    )
    gp.fit(Xs_clean, y)
    gp_models.append(gp)
    
    #how well do these models fit the data?
    yfit = gp.predict(Xs_clean)
    corr = np.corrcoef(y, yfit)[0, 1]
    print(f"Objective {i+1}: correlation-fit = {corr:.4f}")
    
    #how well do they provide out-of-bag predictions?
    y_oob = cross_val_predict(gp, Xs_clean, y, cv=kf)
    corr_oob = np.corrcoef(y, y_oob)[0, 1]
    print(f"Objective {i+1}: out-of-box correlation = {corr_oob:.4f}")
    
print(f"✅ Trained {len(gp_models)} Gaussian Process models, one per objective function.")    

# --- Pareto front (same logic, adjusted for original indexing) ---
pareto_mask_clean = is_pareto(objfunc_data_clean_array)
pareto_indices_clean = np.where(pareto_mask_clean)[0]

# Now map back to original objfunc_data index positions
orig_indices = objfunc_data_clean.index.to_numpy()  # original row indices that survived dropna
pareto_mask_full = np.zeros(len(objfunc_data), dtype=bool)
pareto_mask_full[orig_indices[pareto_indices_clean]] = True
prev_pareto_indices = np.where(pareto_mask_full)[0]
initial_pareto_indices  = prev_pareto_indices.copy()
    
# --- Initialize aggregated containers (based on the initial INIT data above) ---
Y_all = objfunc_data_clean_array.copy()   # aggregated cleaned-objective rows (grows as before)
Y_all_full = objfunc_data.to_numpy()      # NEW: aggregated "full" rows (includes NaNs)
# mapping: for each row in Y_all (clean aggregated) store the corresponding row index in Y_all_full
clean_to_full = objfunc_data_clean.index.to_numpy().tolist()

#----start the main calibration loop:
convergence_counter = 0
for iteration in range(current_iter, max_iter + 1):
    print(f"iteration: {iteration}")
    
    #remove files that will be searched for:
    New_analysis_dir = OUTDIR_NewSamples_parent+"/Batch%d/analysis/"%iteration
    file_after_extraction = New_analysis_dir+"extracted_hourly_data_iter%d.npz"%n_new    
    file_after_ObjFunc = tmp_dir+"Eval_Metrics_NewSample%d.npz"%iteration
    
    if os.path.exists(New_analysis_dir):
        shutil.rmtree(New_analysis_dir)  
    os.makedirs(New_analysis_dir)        

    if os.path.exists(file_after_extraction):
        os.remove(file_after_extraction)
    
    if os.path.exists(file_after_ObjFunc):
        os.remove(file_after_ObjFunc)
    
    # Candidate pool for this iteration
    X_cand = qmc.LatinHypercube(d=nparams, seed=seed + iteration).random(candidate_pool)
    X_scaled = qmc.scale(X_cand, l_bounds, u_bounds)
    
    #enforce same multipliers across subset of parameters:
    if "DRYSMC" in param_list and "WLTSMC" in param_list:
        idx_DRYSMC = param_tollist.index("DRYSMC")
        idx_WLTSMC = param_tollist.index("WLTSMC")
        X_scaled[:, idx_DRYSMC] = X_scaled[:, idx_WLTSMC]
    if "HVT" in param_list and "HVB" in param_list:
        idx_HVT = param_tollist.index("HVT")
        idx_HVB = param_tollist.index("HVB")
        X_scaled[:, idx_HVT] = X_scaled[:, idx_HVB]
    if "ALBSAT_VIS" in param_list and "ALBSAT_NIR" in param_list:
        idx_ALBSAT_VIS = param_tollist.index("ALBSAT_VIS")
        idx_ALBSAT_NIR = param_tollist.index("ALBSAT_NIR")
        X_scaled[:, idx_ALBSAT_VIS] = X_scaled[:, idx_ALBSAT_NIR]
    if "ALBDRY_VIS" in param_list and "ALBDRY_NIR" in param_list:
        idx_ALBDRY_VIS = param_tollist.index("ALBDRY_VIS")
        idx_ALBDRY_NIR = param_tollist.index("ALBDRY_NIR")
        X_scaled[:, idx_ALBDRY_VIS] = X_scaled[:, idx_ALBDRY_NIR]
    if "RHOL_VIS" in param_list and "RHOL_NIR" in param_list:
        idx_RHOL_VIS = param_tollist.index("RHOL_VIS")
        idx_RHOL_NIR = param_tollist.index("RHOL_NIR")
        X_scaled[:, idx_RHOL_VIS] = X_scaled[:, idx_RHOL_NIR]
    if "RHOS_VIS" in param_list and "RHOS_NIR" in param_list:
        idx_RHOS_VIS = param_tollist.index("RHOS_VIS")
        idx_RHOS_NIR = param_tollist.index("RHOS_NIR")
        X_scaled[:, idx_RHOS_VIS] = X_scaled[:, idx_RHOS_NIR]
    if "TAUL_VIS" in param_list and "TAUL_NIR" in param_list:
        idx_TAUL_VIS = param_tollist.index("TAUL_VIS")
        idx_TAUL_NIR = param_tollist.index("TAUL_NIR")
        X_scaled[:, idx_TAUL_VIS] = X_scaled[:, idx_TAUL_NIR]
    if "TAUS_VIS" in param_list and "TAUS_NIR" in param_list:
        idx_TAUS_VIS = param_tollist.index("TAUS_VIS")
        idx_TAUS_NIR = param_tollist.index("TAUS_NIR")
        X_scaled[:, idx_TAUS_VIS] = X_scaled[:, idx_TAUS_NIR]
    #scale
    Xc_s = x_scaler.transform(X_scaled)
   
    #these are the predicted obj funcs from the surrogate model
    # Preallocate storage for predictions
    n_models = len(gp_models)
    n_candidates = Xc_s.shape[0]
    acq_vals_All = np.full((n_candidates, n_models), np.nan)
    kappa = 1.0
    # Loop through each trained GP model
    gp_iter = 0
    for gp in gp_models:
        mu_s, sigma = gp.predict(Xc_s, return_std=True)
        acq_vals = mu_s - kappa * sigma
        acq_vals_All[:, gp_iter] = acq_vals
        gp_iter = gp_iter+1
    acq_for_pareto = acq_vals_All.copy()    
    #  Compute non-dominated set indices
    nds = NonDominatedSorting()
    front = nds.do(acq_for_pareto, only_non_dominated_front=True)
    cand_idx = np.array(front).flatten()
    
    # If fewer than 20 solutions, fill by best column-wise candidates
    acq_for_new_best_pareto = acq_for_pareto[cand_idx,:]
    acq_for_new_best = acq_for_pareto.copy()
        
    if len(cand_idx) < n_new:
        print("pareto front less than n_new samples")
        all_selected = set(cand_idx.tolist())
        # Keep looping until we have n_new
        while len(all_selected) < n_new:
            for j in range(acq_for_pareto.shape[1]):
                # Mask out already-selected rows
                mask = np.array([i not in all_selected for i in range(acq_for_new_best.shape[0])])
                if not np.any(mask):
                    continue  # no rows left to select
                # Select best remaining row for this column
                best_idx = np.nanargmin(acq_for_new_best[mask, j])
                row_idx = np.where(mask)[0][best_idx]  # map back to original row index
                all_selected.add(row_idx)
                if len(all_selected) >= n_new:
                    break
        cand_idx = np.array(sorted(all_selected))

    #If more than 20, trim down
    if len(cand_idx) > n_new:
        print("pareto front more than n_new samples")
        # assume acq_for_new_best_pareto is a NumPy array
        mean_col = np.nanmean(acq_for_new_best_pareto, axis=0)
        std_col  = np.nanstd(acq_for_new_best_pareto, axis=0)
        
        # avoid division by zero - can be used if we wanted to used standardized anomalies instead of relative difference
        #std_col[std_col == 0] = 1
      
        # relative difference:
        acq_std = (acq_for_new_best_pareto - mean_col) / mean_col
        
        acq_mean = np.nanmean(acq_std, axis=1, keepdims=True)
        acq_mean_flat = acq_mean.ravel()
        cand_idx = np.argsort(acq_mean_flat)[:n_new]
    
    # sort cand_idx for reproducibility
    cand_idx = np.sort(cand_idx)
    #derive candidate Xvals
    X_new = X_scaled[cand_idx,:]
    
    #export X_new:
    Param_perturb_filename_New = os.path.join(tmp_dir, "X_new_iter%d.csv" % iteration)
    X_new_df = pd.DataFrame(X_new, columns=param_list)
    X_new_df.to_csv(Param_perturb_filename_New, index=False)
    #reshape:
    n_runs, nparams = X_new.shape
    X_new_df_long = X_new_df.melt(var_name="param", value_name="value", ignore_index=False)
    X_new_df_long["init"] = X_new_df_long.index
    
    # Reorder columns
    X_new_df_long = X_new_df_long[["param", "value", "init"]]
    
    # Ensure parameter order follows param_list
    X_new_df_long["param"] = pd.Categorical(X_new_df_long["param"], categories=param_list, ordered=True)
    X_new_df_long = X_new_df_long.sort_values(by=["init", "param"])
    
    # Optional: reset index for a clean DataFrame
    X_new_df_long = X_new_df_long.reset_index(drop=True)
    
    #entering for loop to update NoahMP table
    for init_val in X_new_df_long['init'].unique():
        # Create a trimmed dataframe for this specific init value
        df_exp_sum_tmp = X_new_df_long[X_new_df_long['init'] == init_val]
        
        #define the output directory for this experiment
        new_rundir = SAMPLES_rundir_Parent+'run.SAMPLE%d/'%(init_val+1)
        # If the directory exists, remove it
        if os.path.exists(new_rundir):
            shutil.rmtree(new_rundir)
        print(new_rundir)
        # Create the directory
        os.makedirs(new_rundir)
        #copy the default noahmptable to this new directory:
        dest_path = os.path.join(new_rundir, os.path.basename(noahmptable))
        shutil.copy(noahmptable, dest_path)
        current_noahmptable = dest_path
        
        for row in df_exp_sum_tmp.iterrows():
            # read in the table
            dict_value,dict_format,dict_parameters_format_section,dict_parameters_section=read_noahmp_table(current_noahmptable)
            dict_parameters_section_exp = dict_parameters_section
            exp_id = row[0]
            param = row[1]['param']
            value = row[1]['value']
            value_type = df_sel['Multiplier'].loc[param]
            section_ = df_sel.loc[param]['Section']
            section_list = section_.split('/')
            #print(exp_id,param)
            for section in section_list:
                section_param = "%s:%s"%(section, param)
                default_values = dict_parameters_section[section][section_param]
                #print(exp_id,param,value, "Default param", section, default_values)
                if value_type == 1:
                    update_value = [float_nsf(x * np.float32(value),3) for x in default_values]
                    if param == 'QTZ':
                        # Constrain all values in update_value to be ≤ 0.99
                        update_value = np.minimum(update_value, 0.99)
                    dict_parameters_section_exp[section][section_param] = update_value
                else:
                    update_value = [float_nsf(np.float32(value),3)]*len(default_values)
                    dict_parameters_section_exp[section][section_param] = update_value
                #print(exp_id,param,value, "Updated param", section, update_value)
            #print("----------------------------------")
            ofilename = new_rundir + '/NoahmpTable.TBL'
            write_noahmptbl(ofilename,
                            dict_value,
                            dict_format,
                            dict_parameters_format_section,
                            dict_parameters_section_exp)
    #Copy the executable and other parameter files from the temple directory to the new directories:
    for init_val in X_new_df_long['init'].unique():
        #define the output directory for this experiment
        new_rundir = SAMPLES_rundir_Parent+'run.SAMPLE%d/'%(init_val+1)
        
        #copy other files to this new directory:
        dest_path_PBSrun = os.path.join(new_rundir, os.path.basename(PBS_run_filename))
        shutil.copy(Template_rundir+PBS_run_filename, dest_path_PBSrun)
        
        dest_path_exe = os.path.join(new_rundir, os.path.basename(Executable_filename))
        shutil.copy(Template_rundir+Executable_filename, dest_path_exe)
    
        dest_path_namelist = os.path.join(new_rundir, os.path.basename(namelist_filename))
        shutil.copy(Template_rundir+namelist_filename, dest_path_namelist)
        
        search_files = os.path.join(Template_rundir, Urban_Param_tables)
        files_to_copy = glob.glob(search_files)
        for f in files_to_copy:
            dest_path_urban_in = os.path.join(Template_rundir, os.path.basename(f))
            dest_path_urban = os.path.join(new_rundir, os.path.basename(f))
            shutil.copy(dest_path_urban_in, dest_path_urban)
        
        search_files = os.path.join(Template_rundir, snicar_params)
        files_to_copy = glob.glob(search_files)
        for f in files_to_copy:
            dest_path_snicar_in = os.path.join(Template_rundir, os.path.basename(f))
            dest_path_snicar = os.path.join(new_rundir, os.path.basename(f))
            shutil.copy(dest_path_snicar_in, dest_path_snicar)
        
        #update the namelist file:
        OUTDIR_for_namelist = OUTDIR_NewSamples_parent+'Batch%d/'%iteration+'run.NewSample%d'%(init_val+1)
        with open(dest_path_namelist, 'r') as file:
            text = file.read()
    
        # Perform replacements
        text = text.replace("<HRLDAS_SETUP_FILE>", HRLDAS_SETUP_FILE)
        text = text.replace("<INDIR>", INDIR_namelist)
        text = text.replace("<OUTPUTPATH>", OUTDIR_for_namelist)
        text = text.replace("<RESTARTFILENAME>", RESTART_FILENAME)
        
        text = text.replace("<START_YEAR>", start_year)
        text = text.replace("<START_MONTH>", start_month)
        text = text.replace("<START_DAY>", start_day)
        text = text.replace("<START_HOUR>", start_hour)
        text = text.replace("<START_MIN>", start_minute)
        text = text.replace("<KDAY>", KDAY)
        text = text.replace("<SPLIT_OUTPUT_COUNT>", SPLIT_OUTPUT_COUNT)
        
        # Write the updated file
        with open(dest_path_namelist, 'w') as file:
            file.write(text)
        
        #update the PBS run file:
        with open(dest_path_PBSrun, 'r') as file:
            text = file.read()
    
            # Perform replacements
            text = text.replace("XXITERXX", '%d'%(init_val+1))
            text = text.replace("XXPRJNUMBERXX", project_number)        
            # Write the updated file
            with open(dest_path_PBSrun, 'w') as file:
                file.write(text)
        
        #create Noah-MP output directory
        print("rm and create new outdir:",OUTDIR_for_namelist)
        if os.path.exists(OUTDIR_for_namelist):
            shutil.rmtree(OUTDIR_for_namelist)
        os.makedirs(OUTDIR_for_namelist)       
        
        #launch simulation
        print("launching from new rundir:",new_rundir)
        os.chdir(new_rundir)
        result = subprocess.run(["qsub", PBS_run_filename], check=True, capture_output=True, text=True)
        print(result.stdout)
        
    #pause script until the sample simulations have all completed:
    prev_last_files = [None] * n_new
    while True:
        last_files = []
        # Loop through all run directories
        for i in range(1, n_new + 1):
            outputdir =  OUTDIR_NewSamples_parent+'Batch%d/'%iteration+'run.NewSample%d'%i
            last_file = get_last_LDASOUT_file(outputdir)
            last_files.append(last_file)
            print(f"run.SAMPLE{i}: last file = {last_file}")
        # Check if last files have changed
        if last_files == prev_last_files and any(f is not None for f in last_files):
            print("No changes detected in last files across all runs. Proceeding...")
            break  # exit loop
        else:
            prev_last_files = last_files.copy()
            print("Changes detected. Waiting 2 minutes before checking again...")
            time.sleep(120)  # wait 2 minutes
    
    #switch back to working directory:
    os.chdir(script_dir)

    #extract data from this new simulation:
    print(f"\n🚀 Running {extraction_script} ...")
    subprocess.run([sys.executable, extraction_script, str(iteration)], check=True)
    print(f"✅ Finished {extraction_script}\n")
    wait_for_file(file_after_extraction, 60)
    
    
    #compute objective functions from this new simulation:
    print(f"\n🚀 Running {ObjFunc_script} ...")
    subprocess.run([sys.executable, ObjFunc_script, str(iteration)], check=True)
    print(f"✅ Finished {ObjFunc_script}\n")
    
    wait_for_file(file_after_ObjFunc, 60)
    print(f"Obj Funcs from iter{iteration} are calculated")

    #consider convergence criteria:
    data = np.load(file_after_ObjFunc)
    objective_matrix = data["objective_matrix"]
    new_objfunc_data = pd.DataFrame(objective_matrix)
    
    # keep full version (before NaN removal)
    new_objfunc_data_full = new_objfunc_data.copy()
    Y_iter_full = new_objfunc_data_full.to_numpy()
    
    # drop NaNs for modeling (keeps same behavior as before)
    objfunc_data_clean_new = new_objfunc_data.dropna()  # maintains original indices within this iteration block
    objfunc_data_clean_new_array = objfunc_data_clean_new.to_numpy()
    X_new_df_clean = X_new_df.iloc[objfunc_data_clean_new.index]
    
    # --- Update aggregated cleaned arrays (same as your original behavior) ---
    X_all = np.vstack([Xs_clean, X_new_df_clean])
    Y_all = np.vstack([objfunc_data_clean_array, objfunc_data_clean_new_array])
    
    # --- NEW: update aggregated full array and mapping from clean->full ---
    # offset = index in the global Y_all_full where this iteration's block will start
    offset_full = Y_all_full.shape[0]
    # append the full-iteration block (including NaNs) to the global full array
    Y_all_full = np.vstack([Y_all_full, Y_iter_full])
    
    # compute global full-indices for the clean rows of this iteration
    # (these are relative indices in this iteration's full-block)
    orig_clean_indices_iter = objfunc_data_clean_new.index.to_numpy()  # 0..n_iter_rows-1 for this iteration
    # global indices for these clean rows in Y_all_full:
    global_clean_indices_iter = (offset_full + orig_clean_indices_iter).tolist()
    
    # extend the clean_to_full mapping so that each row in Y_all (clean aggregated)
    # has a corresponding row index in Y_all_full (full aggregated)
    clean_to_full.extend(global_clean_indices_iter)
    
    # === Recompute Pareto on aggregated CLEAN set ===
    pareto_mask_clean = is_pareto(Y_all)
    pareto_indices_clean = np.where(pareto_mask_clean)[0]
    
    # Map pareto indices (which index into Y_all) to indices in the full aggregated array:
    pareto_indices_full_global = np.array([clean_to_full[idx] for idx in pareto_indices_clean], dtype=int)
    
    # Use the full-space Pareto indices / mask for convergence comparisons and any downstream steps:
    pareto_mask = np.zeros(Y_all_full.shape[0], dtype=bool)
    pareto_mask[pareto_indices_full_global] = True
    pareto_indices = pareto_indices_full_global
    
    # --- convergence check (unchanged) ---
    print("Y_all.shape", Y_all.shape)
    #only start to consider convergence once the new pareto front starts to differ from that from the initial sample:
    if not np.array_equal(initial_pareto_indices, pareto_indices):
        if np.array_equal(pareto_indices, prev_pareto_indices):
            print("No new Pareto values found — Calibration loop converging.")
            convergence_counter = convergence_counter + 1
        else:
            convergence_counter = 0
            print("pareto_indices.shape", pareto_indices.shape)
        
        if convergence_counter == convergence_counter_max:
            print("Calibration loop converged.")
            break
    else:
        print("pareto front is from INIT")
    
    # update prev_pareto_indices to the full-space indices for the next iteration's comparison
    prev_pareto_indices = pareto_indices
    
    #reset values for next iteration:
    Xs_clean = X_all
    objfunc_data_clean_array = Y_all

    #retrain GP models:
    gp_models = []
    for i in range(n_metrics):
        y = objfunc_data_clean_array[:,i]
        
        # Initialize and fit Gaussian Process model
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,          # regularization term (nugget)
            normalize_y=True,    # normalize target
            n_restarts_optimizer=5,
            random_state=0
        )
        gp.fit(Xs_clean, y)
        gp_models.append(gp)


dst_dir = "Storing_tmp_dir"
# If destination exists, remove it first (optional, to overwrite)
if os.path.exists(dst_dir):
    shutil.rmtree(dst_dir)

# Copy entire directory tree
shutil.copytree(tmp_dir, dst_dir)




