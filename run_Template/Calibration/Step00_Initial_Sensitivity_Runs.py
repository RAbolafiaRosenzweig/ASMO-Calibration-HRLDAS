#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 12:45:25 2025

@author: abolafia
"""

#import libraries
import numpy as np
import pandas as pd
from scipy.stats import qmc
from noahmptbl_io import float_nsf,write_noahmptbl,read_noahmp_table
import os
import shutil
import glob
import subprocess

#Read in directories:
Directory_Filename= "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename,index_col=[0])    
dir_lis = Directories.index.values
Template_rundir =  Directories.Path.loc["TemplateDir"]
Sensitivity_Parent_RunDir =  Directories.Path.loc["Sensitivity_rundir_Parent"]
PBS_run_filename =  Directories.Path.loc["PBS_run_FileName"]
Executable_filename =  Directories.Path.loc["Executable"]

tmp_dir = "tmp_data_sensitivity/"

#define information that will be used to update the namelist file:
HRLDAS_SETUP_FILE =  Directories.Path.loc["HRLDAS_SETUP_FILE"]
INDIR_namelist =  Directories.Path.loc["INDIR"]
OUTDIR_INIT_Sensitivity =  Directories.Path.loc["OUTDIR_INIT_sensitivity"]
RESTART_FILENAME =  Directories.Path.loc["RESTART_FILENAME"]

#clean the output directory:
os.makedirs(OUTDIR_INIT_Sensitivity, exist_ok=True)
for entry in os.scandir(OUTDIR_INIT_Sensitivity):
    if entry.is_dir():
        shutil.rmtree(entry.path)
        
#define other filenames in the template directory:
namelist_filename = "namelist.hrldas"
Urban_Param_tables = "URBPARM*"
snicar_params = "snicar*"
noahmptable = Template_rundir+'NoahmpTable.TBL'

#get namelist parameters:
#Read in needed parameters:
Calib_Param_Filename= "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename,index_col=[0])    
CalibParams = CalibParams["Values"].to_dict()
project_number = str(CalibParams["PRJnumber"])
start_year = str(CalibParams["start_year"])
start_month = str(CalibParams["start_month"])
start_day = str(CalibParams["start_day"])
start_hour = str(CalibParams["start_hour"])
start_minute = str(CalibParams["start_minute"])
KDAY = str(CalibParams["KDAY_Sensitivity"])
SPLIT_OUTPUT_COUNT = str(CalibParams["SPLIT_OUTPUT_COUNT"])

n_init = int(CalibParams["n_init"])
seed = int(CalibParams["seed"])

# Read the csv file for adjustable parameters
AdjParam_Filename = "Adjustable_Parameters.csv"
AdjParams = pd.read_csv(AdjParam_Filename,index_col=[0])    
df_sel = AdjParams
param_list = df_sel.index.values
nparams = len(param_list)

#LHS the parameter space
sampler = qmc.LatinHypercube(d=nparams, seed=seed)
lhs_unit = sampler.random(n_init)  # shape = (n_init, nparams)
# Scale the samples to the parameter bounds
bounds = df_sel[["Min", "Max"]].to_numpy()  # shape = (n_params, 2)


# Prepare long-format dataframe
records = []
iteration_counter = 0
for j, param_name in enumerate(param_list):
    lb = bounds[j,0]
    ub = bounds[j,1]
    if df_sel["Multiplier"].iloc[j] == 1:
        val_lb = f"x{lb:.6g}"  # string with 'x' prefix
        val_ub = f"x{ub:.6g}"  # string with 'x' prefix
    else:
        val_lb = lb
        val_ub = ub
    iteration_counter = iteration_counter+1
    records.append({"param": param_name, "value": val_lb, "init": 1,"iteration":iteration_counter})
    
    iteration_counter = iteration_counter+1
    records.append({"param": param_name, "value": val_ub, "init": 2,"iteration":iteration_counter})
    
df_exp_sum = pd.DataFrame(records)

#handle parameters that need to be adjusted together:
def adjust_iterations(df):
    # Ensure we do not modify original
    df = df.copy()
    # Define the required pairs
    PAIRS = [
        ("HVT", "HVB"),
        ("WLTSMC", "DRYSMC")
    ]
    # Process each pair for init = 1 and init = 2
    for p1, p2 in PAIRS:
        for init_val in [1, 2]:

            df1 = df[(df["param"] == p1) & (df["init"] == init_val)]
            df2 = df[(df["param"] == p2) & (df["init"] == init_val)]

            found1 = len(df1) == 1
            found2 = len(df2) == 1

            # Error if only one exists
            if found1 and not found2:
                raise ValueError(f"If adjusting {p1} (init {init_val}), then {p2} must also be adjusted.")
            if found2 and not found1:
                raise ValueError(f"If adjusting {p2} (init {init_val}), then {p1} must also be adjusted.")
            # If both exist → set both to the minimum existing iteration
            if found1 and found2:
                min_iter = min(df1["iteration"].iloc[0], df2["iteration"].iloc[0])
                df.loc[df1.index, "iteration"] = min_iter
                df.loc[df2.index, "iteration"] = min_iter
    # -------------------------------------------------------
    # Renumber all iterations sequentially while preserving ties
    # -------------------------------------------------------
    # Sort by current iteration, but keep original ordering within ties
    df = df.sort_values(by="iteration", kind="stable")
    # Generate new iteration numbers while preserving equality for tied rows
    new_iters = []
    current_iter = None
    new_iter_val = 0
    for old_iter in df["iteration"]:
        if old_iter != current_iter:
            new_iter_val += 1
            current_iter = old_iter
        new_iters.append(new_iter_val)

    df["iteration"] = new_iters

    # Resort the dataframe so the final order respects iteration
    df = df.sort_values(by="iteration", kind="stable").reset_index(drop=True)

    return df

df_exp_sum = adjust_iterations(df_exp_sum)

#export df_exp_sum:
df_exp_sum_filename = os.path.join(tmp_dir, "df_exp_sum_sensitivity.csv")
#Remove the folder if it exists
if os.path.exists(tmp_dir):
    shutil.rmtree(tmp_dir)
#Create the folder
os.makedirs(tmp_dir, exist_ok=True)
pd.DataFrame(df_exp_sum).to_csv(df_exp_sum_filename, index=False)

# make output directory
if os.path.exists(Sensitivity_Parent_RunDir):
    shutil.rmtree(Sensitivity_Parent_RunDir)
os.makedirs(Sensitivity_Parent_RunDir)

#entering for loop to update NoahMPTables
for init_val in df_exp_sum['iteration'].unique():
    # Create a trimmed dataframe for this specific init value
    df_exp_sum_tmp = df_exp_sum[df_exp_sum['iteration'] == init_val]
    #define the output directory for this experiment
    param_name_tmp = df_exp_sum_tmp["param"].iloc[0]
    init_val = df_exp_sum_tmp["init"].iloc[0]
    new_rundir = Sensitivity_Parent_RunDir+'run.Sensitivity_%s_%d'%(param_name_tmp,init_val)
    
    # If the directory exists, remove it
    if os.path.exists(new_rundir):
        shutil.rmtree(new_rundir)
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
        for section in section_list:
            section_param = "%s:%s"%(section, param)
            default_values = dict_parameters_section[section][section_param]
            if value_type == 1:
                update_value = [float_nsf(x * np.float32(value.split('x')[1]),3) for x in default_values]
                if param == 'QTZ':
                    # Constrain all values in update_value to be ≤ 0.99
                    update_value = np.minimum(update_value, 0.99)
                dict_parameters_section_exp[section][section_param] = update_value
            else:
                update_value = [float_nsf(np.float32(value),3)]*len(default_values)
                dict_parameters_section_exp[section][section_param] = update_value
        print("----------------------------------")
        ofilename = new_rundir + '/NoahmpTable.TBL'
        print(ofilename)
        write_noahmptbl(ofilename,
                        dict_value,
                        dict_format,
                        dict_parameters_format_section,
                        dict_parameters_section_exp)

#Copy the executable and other parameter files from the temple directory to the new directories:
for init_val in df_exp_sum['iteration'].unique():
    #define the output directory for this experiment
    df_exp_sum_tmp = df_exp_sum[df_exp_sum['iteration'] == init_val]
    param_name_tmp = df_exp_sum_tmp["param"].iloc[0]
    init_val = df_exp_sum_tmp["init"].iloc[0]
    new_rundir = Sensitivity_Parent_RunDir+'run.Sensitivity_%s_%d'%(param_name_tmp,init_val)
    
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
    OUTDIR_for_namelist = OUTDIR_INIT_Sensitivity+'run.Sensitivity_%s_%d'%(param_name_tmp,init_val)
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
        text = text.replace("XXITERXX", '%d'%init_val)
        text = text.replace("XXPRJNUMBERXX", project_number)        
        # Write the updated file
        with open(dest_path_PBSrun, 'w') as file:
            file.write(text)
    
    #create Noah-MP output directory
    if os.path.exists(OUTDIR_for_namelist):
        shutil.rmtree(OUTDIR_for_namelist)
    os.makedirs(OUTDIR_for_namelist)       
    
    #launch simulation
    os.chdir(new_rundir)
    result = subprocess.run(["qsub", PBS_run_filename], check=True, capture_output=True, text=True)
    print(result.stdout)
