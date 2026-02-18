#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
import time
import pandas as pd

# === READ DIRECTORIES =======================================================
Directory_Filename = "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename, index_col=[0])    
OUTDIR_INIT_Sensitivity = Directories.Path.loc["OUTDIR_INIT_sensitivity"]
outdir_npz = os.path.join(OUTDIR_INIT_Sensitivity, "analysis/")

# Experiment summary file
tmp_dir = "tmp_data_sensitivity/"
EXPERIMENT_DF = os.path.join(tmp_dir, "df_exp_sum_sensitivity.csv")

# Pattern for subdirectories to monitor
RUN_PREFIX = "run.Sensitivity"

# Polling interval (seconds)
poll_interval = 120

# Paths to scripts
step1_script = "Step00_Initial_Sensitivity_Runs.py"
step2_script = "Step01_Extract_Initial_Sensitivity_Outputs.py"
step3_script = "Step02_Report_Sensitivity_Summary.py"

# Files to wait for
file_after_step3 = os.path.join(tmp_dir, "top_sensitivity_parameters.txt")


# === HELPER FUNCTIONS =======================================================

def get_sensitivity_subdirs(parent_dir, prefix):
    """Return all subdirectories starting with prefix."""
    return [os.path.join(parent_dir, d)
            for d in os.listdir(parent_dir)
            if d.startswith(prefix) and os.path.isdir(os.path.join(parent_dir, d))]

def run_python_script(script_name):
    """Run a Python script and wait for it to finish."""
    print(f"\n🚀 Running {script_name} ...")
    subprocess.run(["python3", script_name], check=True)
    print(f"✅ Finished {script_name}\n")

def wait_for_file(filepath, interval=poll_interval):
    """Wait until a file exists."""
    print(f"⏳ Waiting for file to appear: {filepath}")
    while not os.path.exists(filepath):
        time.sleep(interval)
    print(f"✅ File found: {filepath}")

def wait_for_npz_files(directory, interval=poll_interval):
    """Wait until NPZ files start appearing, then monitor until no new files are created."""
    prev_file_count = 0
    print(f"Monitoring {directory} for NPZ files...")
    while True:
        files = [f for f in os.listdir(directory) if f.endswith(".npz")]
        file_count = len(files)
        if file_count == 0:
            print("waiting for sensitivity npz files to generate")
            time.sleep(interval)
            continue
        if file_count > prev_file_count:
            prev_file_count = file_count
            print(f"{file_count} NPZ files detected. Continuing to monitor...")
            time.sleep(interval)
            continue
        # No new files since last iteration
        print("No new NPZ files detected. Monitoring complete.")
        break

def wait_for_sensitivity_subdirs(parent_dir, prefix, interval=poll_interval):
    """Wait until subdirectories appear and monitor files until they stop changing."""
    prev_file_counts = {}
    while True:
        subdirs = get_sensitivity_subdirs(parent_dir, prefix)
        if not subdirs:
            print("No sensitivity run subdirectories found — waiting...")
            time.sleep(interval)
            continue

        new_files_created = False
        for subdir in subdirs:
            files = [f for f in os.listdir(subdir) if os.path.isfile(os.path.join(subdir, f))]
            count = len(files)
            if subdir not in prev_file_counts:
                prev_file_counts[subdir] = count
                if count == 0:
                    new_files_created = True
            else:
                if count > prev_file_counts[subdir]:
                    new_files_created = True
                prev_file_counts[subdir] = count
            print(f"{subdir}: {count} files")
        
        # Pause once per iteration (after checking all subdirs)
        time.sleep(interval)

        if all(count == 0 for count in prev_file_counts.values()):
            print("Waiting on sensitivity simulations to launch...")
            continue
        if not new_files_created:
            print("No new files detected. All simulations appear to have finished populating.")
            break
        print("Detected new files, continuing to monitor...")


# === RUN SEQUENCE ===========================================================

# (1) Run step 1 - initial LHS sampling
print("launching first sensitivity script - simulations")
run_python_script(step1_script)

# (2) Wait for simulations from step 1 to finish
wait_for_sensitivity_subdirs(OUTDIR_INIT_Sensitivity, RUN_PREFIX, poll_interval)

# (3) Run step 2 - extracting data from initial sensitivity simulations
print("launching second sensitivity script - extracting data from simulations")
if os.path.exists(outdir_npz):
    # Remove only .npz files, not the directory itself
    for f in os.listdir(outdir_npz):
        if f.endswith(".npz"):
            os.remove(os.path.join(outdir_npz, f))

run_python_script(step2_script)

# (4) Wait for NPZ files to appear and stabilize
wait_for_npz_files(outdir_npz, poll_interval)

# (5) Run step 3 - compute objective functions
print("launching third sensitivity script - exporting summary of results")
if os.path.exists(file_after_step3):
    os.remove(file_after_step3)

run_python_script(step3_script)

# (6) Wait for file from step 3
wait_for_file(file_after_step3, poll_interval)
