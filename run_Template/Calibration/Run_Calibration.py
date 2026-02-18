#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
import time
import pandas as pd
import re

#Read in directories:
Directory_Filename= "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename,index_col=[0])    
dir_lis = Directories.index.values
OUTDIR_INIT_parent =  Directories.Path.loc["OUTDIR_INIT_parent"]

#Read in needed parameters:
Calib_Param_Filename= "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename,index_col=[0])    
CalibParams = CalibParams["Values"].to_dict()
n_init = int(CalibParams["n_init"])


# === USER SETTINGS ===========================================================
# Paths to scripts
step1_script = "Step1_Run_Initial_LHS_Simulations.py"
step2_script = "Step2_Extract_Initial_Sample_Outputs.py"
step3_script = "Step3_Calculate_Initial_Objective_Functions.py"
step4_script = "Step4_Run_ASMO_until_convergence.py"
step5_script = "Step5_Get_Optimal_Solution.py"
# Files to wait for
file_after_step2 = OUTDIR_INIT_parent+"/analysis/extracted_hourly_data_iter%d.npz"%n_init    
file_after_step3 = "./tmp_data/Eval_Metrics_INIT.npz"

# How often to check (seconds)
poll_interval = 60  # check every 1 minute
# ============================================================================


def wait_for_file(filepath, interval=60):
    """Wait until a file exists."""
    print(f"⏳ Waiting for file to appear: {filepath}")
    while not os.path.exists(filepath):
        time.sleep(interval)
    print(f"✅ File found: {filepath}")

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

def run_python_script(script_name):
    """Run a Python script and wait for it to finish."""
    print(f"\n🚀 Running {script_name} ...")
    subprocess.run(["python", script_name], check=True)
    print(f"✅ Finished {script_name}\n")


# === RUN SEQUENCE ============================================================

# (1) Run step 1 - initial LHS sampling
run_python_script(step1_script)

# (2) Wait for simulations from step 1 to finish
prev_last_files = [None] * n_init
while True:
    last_files = []
    # Loop through all run directories
    for i in range(1, n_init + 1):
        step1_outputdir = os.path.join(OUTDIR_INIT_parent, f'run.INIT{i}/')
        last_file = get_last_LDASOUT_file(step1_outputdir)
        last_files.append(last_file)
        print(f"run.INIT{i}: last file = {last_file}")

    # Only proceed if last_files is not all None and has not changed
    if last_files == prev_last_files and any(f is not None for f in last_files):
        print("No changes detected in last files across all runs. Proceeding...")
        break  # exit loop
    else:
        prev_last_files = last_files.copy()
        print("Changes detected. Waiting 2 minutes before checking Step 1 completion")
        time.sleep(120)  # wait 2 minutes

# (3) Run step 2 - extracting data from initial LHS samples
if os.path.exists(file_after_step2):
    os.remove(file_after_step2)
run_python_script(step2_script)

# (4) Wait for file from step 2
wait_for_file(file_after_step2, poll_interval)

# (5) Run step 3 - compute objective functions
if os.path.exists(file_after_step3):
    os.remove(file_after_step3)
run_python_script(step3_script)

# (6) Wait for file from step 3
wait_for_file(file_after_step3, poll_interval)

#(7) Run step 4 - perform the main calibration loop 
run_python_script(step4_script)
print("🎯 Calibration Complete")

#(8) Run step 5 - derive single best solution
run_python_script(step5_script)
print("🎯 Best solution derived")