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
INIT_Parent_RunDir =  Directories.Path.loc["INIT_rundir_Parent"]
PBS_run_filename =  Directories.Path.loc["PBS_run_FileName"]
Executable_filename =  Directories.Path.loc["Executable"]

tmp_dir = "tmp_data/"

#define information that will be used to update the namelist file:
HRLDAS_SETUP_FILE =  Directories.Path.loc["HRLDAS_SETUP_FILE"]
INDIR_namelist =  Directories.Path.loc["INDIR"]
OUTDIR_INIT_Parent =  Directories.Path.loc["OUTDIR_INIT_parent"]
RESTART_FILENAME =  Directories.Path.loc["RESTART_FILENAME"]

#clean the output directory:
os.makedirs(OUTDIR_INIT_Parent, exist_ok=True)
for entry in os.scandir(OUTDIR_INIT_Parent):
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
KDAY = str(CalibParams["KDAY"])
SPLIT_OUTPUT_COUNT = str(CalibParams["SPLIT_OUTPUT_COUNT"])

n_init = int(CalibParams["n_init"])
seed = int(CalibParams["seed"])

# Read the csv file for adjustable parameters
AdjParam_Filename = "Adjustable_Parameters.csv"
AdjParams = pd.read_csv(AdjParam_Filename,index_col=[0])    
# Keep only rows where 'Adjust' == 1
df_sel = AdjParams[AdjParams['Adjust'] == 1]
param_list = df_sel.index.values
nparams = len(param_list)


#LHS the parameter space
sampler = qmc.LatinHypercube(d=nparams, seed=seed)
lhs_unit = sampler.random(n_init)  # shape = (n_init, nparams)
# Scale the samples to the parameter bounds
bounds = df_sel[["Min", "Max"]].to_numpy()  # shape = (n_params, 2)
lhs_scaled = qmc.scale(lhs_unit, bounds[:,0], bounds[:,1])  # shape = (n_init, n_params)

#export lhs_scaled:
param_filename = os.path.join(tmp_dir, "Param_Perturbations_INIT.csv")
param_filename2 = os.path.join(tmp_dir, "Param_Perturbations_INIT_Long.csv")

#Remove the folder if it exists
if os.path.exists(tmp_dir):
    shutil.rmtree(tmp_dir)
#Create the folder
os.makedirs(tmp_dir, exist_ok=True)
pd.DataFrame(lhs_scaled).to_csv(param_filename, index=False)

# Prepare long-format dataframe
records = []
for i in range(n_init):
    for j, param_name in enumerate(param_list):
        val = lhs_scaled[i, j]
        if df_sel["Multiplier"].iloc[j] == 1:
            val = f"x{val:.6g}"  # string with 'x' prefix
        records.append({"param": param_name, "value": val, "init": i+1})

df_exp_sum = pd.DataFrame(records)

#WLTSMC = DRYSMC:
if all(x in df_exp_sum["param"].values for x in ["WLTSMC", "DRYSMC"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "DRYSMC", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "WLTSMC", "value"] = val

#use same multiplier for HVT and HVB
if all(x in df_exp_sum["param"].values for x in ["HVT", "HVB"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "HVB", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "HVT", "value"] = val

#use same multiplier for ALBSAT_VIS and ALBSAT_NIR
if all(x in df_exp_sum["param"].values for x in ["ALBSAT_VIS", "ALBSAT_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "ALBSAT_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "ALBSAT_VIS", "value"] = val


#use same multiplier for ALBDRY_VIS and ALBDRY_NIR
if all(x in df_exp_sum["param"].values for x in ["ALBDRY_VIS", "ALBDRY_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "ALBDRY_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "ALBDRY_VIS", "value"] = val

#use same multiplier for RHOL_VIS and RHOL_NIR
if all(x in df_exp_sum["param"].values for x in ["RHOL_VIS", "RHOL_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "RHOL_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "RHOL_VIS", "value"] = val
    
#use same multiplier for RHOS_VIS and RHOS_NIR
if all(x in df_exp_sum["param"].values for x in ["RHOS_VIS", "RHOS_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "RHOS_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "RHOS_VIS", "value"] = val

#use same multiplier for TAUL_VIS and TAUL_NIR
if all(x in df_exp_sum["param"].values for x in ["TAUL_VIS", "TAUL_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "TAUL_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "TAUL_VIS", "value"] = val

#use same multiplier for TAUS_VIS and TAUS_NIR
if all(x in df_exp_sum["param"].values for x in ["TAUS_VIS", "TAUS_NIR"]):
    val = df_exp_sum.loc[df_exp_sum["param"] == "TAUS_NIR", "value"].values
    df_exp_sum.loc[df_exp_sum["param"] == "TAUS_VIS", "value"] = val
    
df_exp_sum.to_csv(param_filename2, index=False)

# make output directory
if os.path.exists(INIT_Parent_RunDir):
    shutil.rmtree(INIT_Parent_RunDir)
os.makedirs(INIT_Parent_RunDir)

#entering for loop to update NoahMPTables
for init_val in df_exp_sum['init'].unique():
    # Create a trimmed dataframe for this specific init value
    df_exp_sum_tmp = df_exp_sum[df_exp_sum['init'] == init_val]
    #define the output directory for this experiment
    new_rundir = INIT_Parent_RunDir+'run.INIT%d'%init_val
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

#Copy the executable and other parameter files from the template directory to the new directories:
for init_val in df_exp_sum['init'].unique():
    #define the output directory for this experiment
    new_rundir = INIT_Parent_RunDir+'run.INIT%d'%init_val
    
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
    OUTDIR_for_namelist = OUTDIR_INIT_Parent+'run.INIT%d'%init_val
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
