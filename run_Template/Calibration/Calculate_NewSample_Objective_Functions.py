#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 14:26:26 2025

@author: abolafia
"""

import pandas as pd
import numpy as np
import xarray as xr
import os
from datetime import datetime
from datetime import timedelta
import sys

iteration = int(sys.argv[1])
print(f"Received iteration = {iteration}")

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

MetricOptDirection = pd.read_csv(Metric_Filename, index_col=[0])["Minimize"].to_dict()
SHbias_OptDirection = int(MetricOptDirection["SHbias"])
SHcorrelation_OptDirection = int(MetricOptDirection["SHcorrelation"])
LHbias_OptDirection = int(MetricOptDirection["LHbias"])
LHcorrelation_OptDirection = int(MetricOptDirection["LHcorrelation"])
SMLHcouplingBias_OptDirection = int(MetricOptDirection["SMLHcouplingBias"])
SMLHcouplingCorrelation_OptDirection = int(MetricOptDirection["SMLHcouplingCorrelation"])
NEEbias_OptDirection = int(MetricOptDirection["NEEbias"])
NEEcorrelation_OptDirection = int(MetricOptDirection["NEEcorrelation"])

#Read in needed parameters:
Calib_Param_Filename= "Calibration_parameters.csv"
CalibParams = pd.read_csv(Calib_Param_Filename,index_col=[0])    
CalibParams = CalibParams["Values"].to_dict()
n_new = int(CalibParams["n_new"])
start_year = int(CalibParams["start_year"])
start_month = int(CalibParams["start_month"])
start_day = int(CalibParams["start_day"])
start_hour = int(CalibParams["start_hour"])
start_minute = int(CalibParams["start_minute"])
KDAY = int(CalibParams["KDAY"])
KDAY_Init = int(CalibParams["KDAY_Init"])
LCtype_cal = int(CalibParams["LCtype_cal"])

start_dt = datetime(start_year, start_month, start_day, start_hour)
end_dt = start_dt + timedelta(days=KDAY-1)

end_year  = end_dt.year
end_month = end_dt.month
end_day   = end_dt.day
end_hour  = 23
end_dt   = datetime(end_year, end_month, end_day, end_hour)


#Read in directories:
Directory_Filename= "Calibration_Directories.csv"
Directories = pd.read_csv(Directory_Filename,index_col=[0])    
dir_lis = Directories.index.values
OUTDIR_NewSamples_parent =  Directories.Path.loc["OUTDIR_NewSamples_parent"]
ObsFilename = Directories.Path.loc["ObsFile"]
tmp_dir = "tmp_data/"

#calibrate over specified landcover types if desired:
if LCtype_cal == 1:
    HRLDAS_SETUP_FILE =  Directories.Path.loc["HRLDAS_SETUP_FILE"]
    ds = xr.open_dataset(HRLDAS_SETUP_FILE)
    ivgtyp = ds['IVGTYP'].astype(np.int32)
    ivgtyp = np.squeeze(ivgtyp)
    LCtypes = CalibParams["LCtypes"]
    LCtypes = [int(x) for x in LCtypes.split(",")]
    LCtypes = np.array(LCtypes).astype(int)
    LC_mask = np.isin(ivgtyp, LCtypes)
    LC_mask_idx = np.where(LC_mask)[0]
    
def matlab_datenum_to_datetime(datenum):
    return datetime.fromordinal(int(datenum)) + timedelta(days=datenum % 1) - timedelta(days=366)


#Get the observed data:
# Open the NetCDF file
ds = xr.open_dataset(ObsFilename, engine='netcdf4')

# Load time variable
obs_time = ds["time"].values
obs_datetime = np.array([matlab_datenum_to_datetime(dn) for dn in obs_time])

#trim data to the analysis period:
time_mask = (obs_datetime >= start_dt) & (obs_datetime <= end_dt)
Obs_time_trimmed = obs_datetime[time_mask]

#define functions to calculate daily averages, only considering instances where days have at leat 12 hours of valid obs:
time_hours = Obs_time_trimmed
def daily_mean_with_nan_threshold(x):
    valid_count = x.notna().sum()
    return x.mean() if valid_count >= 12 else np.nan
# ---Aggregate daily for one variable and capture daily dates
def aggregate_daily(var_2d):
    df = pd.DataFrame(var_2d.T, index=time_hours)  # (nhours, nsites)
    daily_df = df.resample('D').apply(daily_mean_with_nan_threshold)
    daily_dates = daily_df.index.to_pydatetime()  # array of datetime objects (start of each day)
    return daily_df.to_numpy().T, daily_dates  # (nsites x ndays), daily dates

# Extract variables and assign to Python variables
if SHbias_logic == 1 or SHcorrelation_logic == 1:
    HFX = ds["H"].values
    HFX_trimmed      = HFX[:,time_mask]
    HFX_trimmed = HFX_trimmed.astype(float)
    mask_HFX_NaN       = np.isnan(HFX_trimmed) | (HFX_trimmed<-200) | (HFX_trimmed>1000)
    HFX_trimmed[mask_HFX_NaN] = np.nan
    HFX_daily_obs, daily_dates = aggregate_daily(HFX_trimmed)
    if LCtype_cal == 1:
        HFX_daily_obs = HFX_daily_obs[LC_mask_idx, :]
    HFX_daily_SiteAveraged_Obs = np.nanmean(HFX_daily_obs,0)
    HFX_daily_SiteAveraged_Obs = HFX_daily_SiteAveraged_Obs[KDAY_Init:]
    
if LHbias_logic == 1 or LHcorrelation_logic == 1 or SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:
    LH  = ds["LE"].values
    LH_trimmed       = LH[:,time_mask]
    LH_trimmed = LH_trimmed.astype(float)
    mask_LH_NaN        = np.isnan(LH_trimmed) | (LH_trimmed<-50) | (LH_trimmed>1000)
    LH_trimmed[mask_LH_NaN] = np.nan
    LH_daily_obs, daily_dates           = aggregate_daily(LH_trimmed)  # use same daily_dates
    if LCtype_cal == 1:
        LH_daily_obs = LH_daily_obs[LC_mask_idx, :]
    LH_daily_SiteAveraged_Obs = np.nanmean(LH_daily_obs,0)
    LH_daily_SiteAveraged_Obs = LH_daily_SiteAveraged_Obs[KDAY_Init:]
    
if NEEbias_logic == 1 or NEEcorrelation_logic == 1:
    NEE  = ds["NEE"].values
    NEE_trimmed  = NEE[:,time_mask]
    NEE_trimmed = NEE_trimmed.astype(float)
    mask_NEE_NaN        = np.isnan(NEE_trimmed) | np.abs(NEE_trimmed)>0.002
    NEE_trimmed[mask_NEE_NaN] = np.nan
    NEE_daily_obs, daily_dates           = aggregate_daily(NEE_trimmed)  # use same daily_dates
    if LCtype_cal == 1:
        NEE_daily_obs = NEE_daily_obs[LC_mask_idx, :]
    NEE_daily_SiteAveraged_Obs = np.nanmean(NEE_daily_obs,0)
    NEE_daily_SiteAveraged_Obs = NEE_daily_SiteAveraged_Obs[KDAY_Init:]
    
if SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:
    Obs_SWC1 = ds["SWC1"].values / 100
    Obs_SWC2 = ds["SWC2"].values / 100
    Obs_SWC3 = ds["SWC3"].values / 100
    Obs_rz_SM = (Obs_SWC1*0.1 + Obs_SWC2*0.3 + Obs_SWC3*0.6);
    Obs_rz_SM_trimmed = Obs_rz_SM[:,time_mask]
    Obs_rz_SM_trimmed = Obs_rz_SM_trimmed.astype(float)
    mask_Obs_rz_SM_NaN = np.isnan(Obs_rz_SM_trimmed) | (Obs_rz_SM_trimmed<0.05) | (Obs_rz_SM_trimmed>0.5)
    Obs_rz_SM_trimmed[mask_Obs_rz_SM_NaN] = np.nan
    Obs_rz_SM_daily, daily_dates    = aggregate_daily(Obs_rz_SM_trimmed)
    if LCtype_cal == 1:
        Obs_rz_SM_daily = Obs_rz_SM_daily[LC_mask_idx, :]
    # RZ_SM_daily_SiteAveraged_Obs = np.nanmean(Obs_rz_SM_daily,0)
    # RZ_SM_daily_SiteAveraged_Obs = RZ_SM_daily_SiteAveraged_Obs[KDAY_Init:]
    
    #initialize variables needed later:
    nsites, ndays = Obs_rz_SM_daily.shape
    # Define seasons as lists of month numbers
    season_months = {
        "MAM": [3, 4, 5],
        "JJA": [6, 7, 8],
        "SON": [9, 10, 11],
        "DJF": [12, 1, 2]
    }

    # Initialize output array: shape (nsites, nseasons)
    nseasons = len(season_months)
    LH_SM_coupling_obs = np.full((nsites, nseasons), np.nan)
    # Convert daily_dates to pandas DatetimeIndex for easy month extraction
    daily_index = pd.DatetimeIndex(daily_dates)
    # --- Compute seasonal metric
    for s_idx, (season_name, months) in enumerate(season_months.items()):
        # Boolean mask for days in this season
        season_mask = daily_index.month.isin(months)
        
        for i in range(nsites):
            LH_i = LH_daily_obs[i, season_mask]
            SM_i = Obs_rz_SM_daily[i, season_mask]
            valid_mask = ~np.isnan(LH_i) & ~np.isnan(SM_i)
            if i == 0 and s_idx == 0:
                store1 = LH_i
                store2 = SM_i
                store3 = valid_mask

            if np.sum(valid_mask) > 15:  # need at least 15 valid days
                LH_valid = LH_i[valid_mask]
                SM_valid = SM_i[valid_mask]
                
                std_LH = np.std(LH_valid, ddof=1)
                corr_LH_SM = np.corrcoef(LH_valid, SM_valid)[0, 1]
                LH_SM_coupling_obs[i, s_idx] = std_LH * corr_LH_SM
                
    # --- flatten for nsites*nseasons
    LH_SM_coupling_obs_flat = LH_SM_coupling_obs.flatten(order='C')  # row-major
    
# Close the dataset when done
ds.close()

# Get the Simulation data:
outdir = OUTDIR_NewSamples_parent+"/Batch%d/analysis/"%iteration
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

#get simulation data and derive evaluation metrics
n_metrics = SHbias_logic+SHcorrelation_logic+LHbias_logic+LHcorrelation_logic+SMLHcouplingBias_logic+SMLHcouplingCorrelation_logic+NEEbias_logic+NEEcorrelation_logic       

# Preallocate array to store results
objective_matrix = np.full((n_new, n_metrics), np.nan)
for iter_index in range(1, n_new + 1):
    # Output filename (inside outdir)
    infilename = "extracted_hourly_data_iter%d.npz"%iter_index
    file_path = outdir+infilename
    print(file_path)
    # --- Skip iteration if file does not exist to account for instances where parameter sets caused simulation crash ---
    if not os.path.exists(file_path):
      print(f"File not found: {file_path} — skipping iteration {iter_index}")
      continue
    # ---------------------------------------------
  
    # Load the .npz file
    data = np.load(file_path)

    # Create a dictionary to hold the extracted variables
    extracted_data = {}
    for var in vars_of_interest:
        if var in data:
            extracted_data[var] = data[var]
        else:
            print(f"Warning: {var} not found in the file.")
    #define variables:
    metric_counter = -1 #initialized at start of each new run iteration (iter_index)
    if SHbias_logic == 1 or SHcorrelation_logic == 1:
        HFX_sim =extracted_data["HFX"]
        mean_last_row = np.mean(HFX_sim[-1, :]) #some simulations crashed early, ensure this simulation completed or ignore calculating its eval metrics:
        if not np.isnan(mean_last_row):
            #the last output was on hour 0 (using KDAY) - remove this last value:
            HFX_sim = HFX_sim[:-1, :]
            HFX_sim = HFX_sim.T
            HFX_sim[mask_HFX_NaN] = np.nan
            HFX_daily_sim, _ = aggregate_daily(HFX_sim)
            if LCtype_cal == 1:
                HFX_daily_sim = HFX_daily_sim[LC_mask_idx, :]
            HFX_daily_SiteAveraged_Sim = np.nanmean(HFX_daily_sim,0)
            #remove warm start period:
            HFX_daily_SiteAveraged_Sim = HFX_daily_SiteAveraged_Sim[KDAY_Init:]
            #perform data screening to ensure physically realistic values:
            mask_SH = (HFX_daily_SiteAveraged_Sim < -200) | \
            (HFX_daily_SiteAveraged_Sim > 1000) | \
            (HFX_daily_SiteAveraged_Obs < -200) | \
            (HFX_daily_SiteAveraged_Obs > 1000)
            
            # Apply the mask to both arrays
            HFX_daily_SiteAveraged_Sim[mask_SH] = np.nan
            HFX_daily_SiteAveraged_Obs[mask_SH] = np.nan
            
            valid_mask = ~np.isnan(HFX_daily_SiteAveraged_Obs) & ~np.isnan(HFX_daily_SiteAveraged_Sim)
            R_SH  = np.corrcoef(HFX_daily_SiteAveraged_Obs[valid_mask], HFX_daily_SiteAveraged_Sim[valid_mask])[0, 1]     
            MeanAbsBias_SH  = np.nanmean(abs(HFX_daily_SiteAveraged_Obs- HFX_daily_SiteAveraged_Sim))   
            
    if LHbias_logic == 1 or LHcorrelation_logic == 1 or SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:    
        LE_sim =extracted_data["LH"]
        mean_last_row = np.mean(LE_sim[-1, :]) #some simulations crashed early, ensure this simulation completed or ignore calculating its eval metrics:
        if not np.isnan(mean_last_row):
            #the last output was on hour 0 (using KDAY) - remove this last value:
            LE_sim = LE_sim[:-1, :]
            LE_sim = LE_sim.T
            LE_sim[mask_LH_NaN] = np.nan
            LH_daily_sim, _           = aggregate_daily(LE_sim)  # use same daily_dates
            if LCtype_cal == 1:
                LH_daily_sim = LH_daily_sim[LC_mask_idx, :]
            LH_daily_SiteAveraged_Sim = np.nanmean(LH_daily_sim,0)
            #remove warm start period:
            LH_daily_SiteAveraged_Sim = LH_daily_SiteAveraged_Sim[KDAY_Init:]
            #perform data screening to ensure physically realistic values:
            mask_LH = (LH_daily_SiteAveraged_Sim < -50) | \
            (LH_daily_SiteAveraged_Sim > 1000) | \
            (LH_daily_SiteAveraged_Obs < -50) | \
            (LH_daily_SiteAveraged_Obs > 1000)
            # Apply the mask to both arrays
            LH_daily_SiteAveraged_Sim[mask_LH] = np.nan
            LH_daily_SiteAveraged_Obs[mask_LH] = np.nan
            
            valid_mask = ~np.isnan(LH_daily_SiteAveraged_Obs) & ~np.isnan(LH_daily_SiteAveraged_Sim)
            R_LH  = np.corrcoef(LH_daily_SiteAveraged_Obs[valid_mask], LH_daily_SiteAveraged_Sim[valid_mask])[0, 1]
            MeanAbsBias_LH  = np.nanmean(abs(LH_daily_SiteAveraged_Obs- LH_daily_SiteAveraged_Sim))
        
    if SMLHcouplingBias_logic == 1 or SMLHcouplingCorrelation_logic == 1:    
        SM1_sim =extracted_data["SM1"]
        SM2_sim =extracted_data["SM2"]
        SM3_sim =extracted_data["SM3"]
        Sim_rz_SM = (SM1_sim*0.1 + SM2_sim*0.3 + SM3_sim*0.6);
        mean_last_row = np.mean(Sim_rz_SM[-1, :]) #some simulations crashed early, ensure this simulation completed or ignore calculating its eval metrics:
        if not np.isnan(mean_last_row):
            #the last output was on hour 0 (using KDAY) - remove this last value:
            Sim_rz_SM = Sim_rz_SM[:-1, :]   
            Sim_rz_SM = Sim_rz_SM.T
            Sim_rz_SM[mask_Obs_rz_SM_NaN] = np.nan
            rz_SM_daily_sim, _    = aggregate_daily(Sim_rz_SM)
            if LCtype_cal == 1:
                rz_SM_daily_sim = rz_SM_daily_sim[LC_mask_idx, :]
            # RZ_SM_daily_SiteAveraged_Sim = np.nanmean(rz_SM_daily_sim,0)
            # #remove warm start period:
            # RZ_SM_daily_SiteAveraged_Sim = RZ_SM_daily_SiteAveraged_Sim[KDAY_Init:]
            #perform data screening to ensure physically realistic values:
            mask_RZSM = (rz_SM_daily_sim < 0.05) | \
            (rz_SM_daily_sim > 0.5) | \
            (Obs_rz_SM_daily < 0.05) | \
            (Obs_rz_SM_daily > 0.5)
            rz_SM_daily_sim[mask_RZSM] = np.nan
            Obs_rz_SM_daily[mask_RZSM] = np.nan
            
            #derive coupling metric:
            LH_SM_coupling_sim = np.full((nsites, nseasons), np.nan)
            
            # --- Compute seasonal metric
            for s_idx, (season_name, months) in enumerate(season_months.items()):
                # Boolean mask for days in this season
                season_mask = daily_index.month.isin(months)
                
                for i in range(nsites):
                    LH_i = LH_daily_sim[i, season_mask]
                    SM_i = rz_SM_daily_sim[i, season_mask]
                    valid_mask = ~np.isnan(LH_i) & ~np.isnan(SM_i)
        
                    if np.sum(valid_mask) > 15:  # need at least 15 valid days
                        LH_valid = LH_i[valid_mask]
                        SM_valid = SM_i[valid_mask]
                        std_LH = np.std(LH_valid, ddof=1)
                        corr_LH_SM = np.corrcoef(LH_valid, SM_valid)[0, 1]
                        LH_SM_coupling_sim[i, s_idx] = std_LH * corr_LH_SM                    
            # --- flatten for nsites*nseasons
            LH_SM_coupling_sim_flat = LH_SM_coupling_sim.flatten(order='C')  # row-major
            
            #perform NaN homogenization:
            mask_nan = np.isnan(LH_SM_coupling_sim_flat) | np.isnan(LH_SM_coupling_obs_flat)
            LH_SM_coupling_sim_flat[mask_nan] = np.nan
            LH_SM_coupling_obs_flat[mask_nan] = np.nan
            
            valid_mask = ~np.isnan(LH_SM_coupling_sim_flat) & ~np.isnan(LH_SM_coupling_obs_flat)
            R_Coupling = np.corrcoef(LH_SM_coupling_sim_flat[valid_mask], LH_SM_coupling_obs_flat[valid_mask])[0, 1]
            CouplingBias = np.nanmean(abs(LH_SM_coupling_sim_flat-LH_SM_coupling_obs_flat))
       
        
    if NEEbias_logic == 1 or NEEcorrelation_logic == 1:
        NEE_sim =extracted_data["NEE"]
        mean_last_row = np.mean(NEE_sim[-1, :]) #some simulations crashed early, ensure this simulation completed or ignore calculating its eval metrics:
        if not np.isnan(mean_last_row):
            #the last output was on hour 0 (using KDAY) - remove this last value:
            NEE_sim = NEE_sim[:-1, :] 
            NEE_sim = NEE_sim.T
            NEE_sim[mask_NEE_NaN] = np.nan
            NEE_daily_sim, _           = aggregate_daily(NEE_sim)  # use same daily_dates
            if LCtype_cal == 1:
                NEE_daily_sim = NEE_daily_sim[LC_mask_idx, :]
            NEE_daily_SiteAveraged_Sim = np.nanmean(NEE_daily_sim,0)
            #remove warm start period:
            NEE_daily_SiteAveraged_Sim = NEE_daily_SiteAveraged_Sim[KDAY_Init:]
            #perform data screening to ensure physically realistic values:
            mask_NEE = (NEE_daily_SiteAveraged_Sim < -0.002) | \
            (NEE_daily_SiteAveraged_Sim > 0.002) | \
            (NEE_daily_SiteAveraged_Obs < -0.002) | \
            (NEE_daily_SiteAveraged_Obs > 0.002)
            # Apply the mask to both arrays
            NEE_daily_SiteAveraged_Sim[mask_NEE] = np.nan
            NEE_daily_SiteAveraged_Obs[mask_NEE] = np.nan
            
            valid_mask = ~np.isnan(NEE_daily_SiteAveraged_Obs) & ~np.isnan(NEE_daily_SiteAveraged_Sim)
            R_NEE  = np.corrcoef(NEE_daily_SiteAveraged_Obs[valid_mask], NEE_daily_SiteAveraged_Sim[valid_mask])[0, 1]
            MeanAbsBias_NEE  = np.nanmean(abs(NEE_daily_SiteAveraged_Obs- NEE_daily_SiteAveraged_Sim))
    
    #store the evaluation metrics:
    if SHbias_logic == 1:
        metric_counter = metric_counter+1
        objective_matrix[iter_index-1, metric_counter] = MeanAbsBias_SH*SHbias_OptDirection
    if SHcorrelation_logic == 1:
        metric_counter = metric_counter+1
        objective_matrix[iter_index-1, metric_counter] = R_SH*SHcorrelation_OptDirection
    if LHbias_logic == 1: 
        metric_counter = metric_counter+1   
        objective_matrix[iter_index-1, metric_counter] = MeanAbsBias_LH*LHbias_OptDirection
    if LHcorrelation_logic == 1: 
        metric_counter = metric_counter+1
        objective_matrix[iter_index-1, metric_counter] = R_LH*LHcorrelation_OptDirection
    if SMLHcouplingBias_logic == 1: 
        metric_counter = metric_counter+1    
        objective_matrix[iter_index-1, metric_counter] = CouplingBias*SMLHcouplingBias_OptDirection
    if SMLHcouplingCorrelation_logic == 1:    
        metric_counter = metric_counter+1
        objective_matrix[iter_index-1, metric_counter] = R_Coupling*SMLHcouplingCorrelation_OptDirection
    if NEEbias_logic == 1: 
        metric_counter = metric_counter+1
        objective_matrix[iter_index-1, metric_counter] = MeanAbsBias_NEE*NEEbias_OptDirection
    if NEEcorrelation_logic == 1:
        metric_counter = metric_counter+1     
        objective_matrix[iter_index-1, metric_counter] = R_NEE*NEEcorrelation_OptDirection

#Export the evaluation metrics:
print("objective_matrix")
print(objective_matrix)

#create temporary data folder
npz_filename = tmp_dir+"Eval_Metrics_NewSample%d.npz"%iteration

#Save the objective_matrix as a .npz file
# This allows you to load it later with np.load
np.savez(npz_filename, objective_matrix=objective_matrix)
print(f"Saved objective metrics to {npz_filename}")
