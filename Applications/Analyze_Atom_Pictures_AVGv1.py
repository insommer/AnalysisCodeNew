from ImageAnalysis import ImageAnalysisCode
import numpy as np
import matplotlib.pyplot as plt
# from scipy.ndimage import rotate
import pandas as pd
import os
# from scipy import constants

plt.close('all')

####################################
#Set the date and the folder name
#################################### 1.0 = 85.5A , 0.9 = 77.4A , 0.8 = 69.5A , 0.7 = 61.6A 
# dataRootFolder = r"C:\Users\insommer\Lehigh University Dropbox\Ariel Sommer\Sommer Lab Shared\Data"
# dataRootFolder = r'D:\Lehigh University Dropbox\Ariel Sommer\Sommer Lab Shared\Data'
dataRootFolder = r'C:\Users\wmmax\Documents\Lehigh\Sommer Group\Experiment Data'


# date = '10/23/2026'

date = '12/5/2026'

data_folder = [    
    # 'FOR AVERAGING_ODT evap HF power law_ramp to 1.4 V over 3 s_TOF 0 ms'
    
    # 'For averaging 5 runs_HF evap to 1.38 V over 6 s_field 826 G'
    'For averaging 5 runs_HF evap to 1.38 V over 6 s_field 829 G'
    # 'For averaging 5 runs_HF evap to 1.38 V over 6 s_field 832 G'
]

####################################
# Parameter Setting'
####################################
cameras = [
    'zyla',
    # 'chameleon'
]

cloudType = 'ODT'

reanalyze = 1
saveresults = 0
overwriteOldResults = 1

examNum = None #The number of runs to exam.
examFrom = None #Set to None if you want to check the last several runs. 
autoCrop = 0
showRawImgs = 0


# in the format of [zyla, chameleon]
runParams = {
    'subtract_burntin': [0, 0],
    'skip_first_img': ['auto', 0],
    'rotate_angle': [-1.5, 0], #rotates ccw
    'ROI': [
        # rowStart, rowEnd, colStart, colEnd, for each camera
        
        # [750, 850, 400, -400], 
        [750, 1050, 850, 1200],
        # [10, -10, 10, -10],
        
        [10, -10, 10, -10],
        # [420, 520, 700, 1000],        
        # [850, 975, 750, 1250]
    ], 
    
    'subtract_bg': [0, 0], 
    'y_feature': ['wide', 'wide'], 
    'x_feature': ['wide', 'wide'], 
    'y_peak_width': [10, 10], # The narrower the signal, the bigger the number.
    'x_peak_width': [10, 10], # The narrower the signal, the bigger the number.
    'fitbgDeg': [5, 5],
    
    'optical_path': ['side', 'top']
}

# runParams['ROI'] = [[300, 700, 300, 1100], [850, 1025, 800, 1050]]

# Set filters for the data, NO SPACE around the operator.
filterLists = [[]] 

####################################
dayfolder = ImageAnalysisCode.GetDayFolder(date, root=dataRootFolder)
paths_zyl = [ os.path.join(dayfolder, 'Andor', f) for f in data_folder]
paths_cha = [ os.path.join(dayfolder, 'FLIR', f) for f in data_folder]
runParams['paths'] = [paths_zyl, paths_cha]

runParams['expmntParams'] = np.vectorize(ImageAnalysisCode.ExperimentParams)(
    date, axis=runParams['optical_path'], cam_type=cameras)

runParams['dx_micron'] = np.vectorize(lambda a: a.camera.pixelsize_microns / a.magnification)(runParams['expmntParams'])

runParams = pd.DataFrame.from_dict(runParams, orient='index', columns=['zyla', 'chameleon'])
examRange = ImageAnalysisCode.GetExamRange(examNum, examFrom)
####################################


#%%
OD = {}
varLog = {}
fits = {}
results = {}
rawImgs = {}

for cam in cameras:
    params = runParams[cam]

    OD[cam], varLog[cam], rawImgs[cam] = ImageAnalysisCode.PreprocessBinImgs(*params.paths, camera=cam, examRange=examRange,
                                                     rotateAngle=params.rotate_angle, 
                                                               ROI=params.ROI,
                                                      subtract_burntin=params.subtract_burntin, 
                                                      skipFirstImg=params.skip_first_img,
                                                      showRawImgs=showRawImgs,
                                                      returnRawImgs=1,
                                                      #!!!!!!!!!!!!!!!!!
                                                      #! Keep rebuildCatalogue = 0 unless necessary!
                                                      rebuildCatalogue=0,
                                                      ##################
                                                      # filterLists=[['TOF!=0']]
                                                      # filterLists=[['D1_AOM_Attn>7']]
                                                      # filterLists=[['D1CoolingPowerRamp_mW==6']]
                                                     )

    if autoCrop:
        OD[cam] = ImageAnalysisCode.AutoCrop(OD[cam], sizes=[120, 70])
        print('opticalDensity auto cropped.')

    # columnDensities[cam] = OD[cam] / params.expmntParams.cross_section
    # popts[cam], bgs[cam]
    fits[cam] = ImageAnalysisCode.FitColumnDensity(OD[cam]/params.expmntParams.cross_section, 
                                                    dx = params.dx_micron, mode='both', yFitMode='single',
                                                    subtract_bg=params.subtract_bg, Xsignal_feature=params.x_feature, 
                                                              Ysignal_feature=params.y_feature)

    results[cam] = ImageAnalysisCode.AnalyseFittingResults(fits[cam][0], logTime=varLog[cam].index)
    results[cam] = results[cam].join(varLog[cam])
    
    # add calculation for 3D atom density in cm-3, Fermi energy in uK
    results[cam] = ImageAnalysisCode.AtomDensity_AddToDF(results[cam], cloudType=cloudType)
    results[cam] = ImageAnalysisCode.FermiEnergy_AddToDF(results[cam], unit='uK')
    
    if saveresults:
        ImageAnalysisCode.SaveResultsDftoEachFolder(results[cam], overwrite=overwriteOldResults)    

    print('='*20)


#%% Group, average, and fit OD by condition
cam = 'zyla'
params = runParams[cam]
scan_vars = 'TOF'  # Or a list of variables, e.g. ['TOF', 'ZSBiasCurrent']

OD_avg_by_cond = {}
OD_avg_stack = {}
fits_avg = {}
results_avg = {}

for cam in cameras:
    params = runParams[cam]

    # Optional: pre-filter before averaging (IterationNum preserves alignment with OD[cam])
    # df_to_avg = ImageAnalysisCode.DataFilter(results[cam], filterLists=[['wait==100']])
    df_to_avg = results[cam]

    OD_avg_by_cond[cam], avg_varLog = ImageAnalysisCode.AverageODByCondition(
        OD[cam], df_to_avg, varLog[cam], group_vars=scan_vars
    )

    # Stack 2D averaged images into (N_conditions, X, Y) to match OD[cam] shape
    OD_avg_stack[cam] = np.stack(list(OD_avg_by_cond[cam].values()), axis=0)

    # Reuse the exact same fitting and analysis functions
    fits_avg[cam] = ImageAnalysisCode.FitColumnDensity(
        OD_avg_stack[cam] / params.expmntParams.cross_section,
        dx=params.dx_micron,
        mode='both',
        yFitMode='single',
        subtract_bg=params.subtract_bg,
        Xsignal_feature=params.x_feature,
        Ysignal_feature=params.y_feature
    )

    results_avg[cam] = ImageAnalysisCode.AnalyseFittingResults(
        fits_avg[cam][0], logTime=avg_varLog.index
    )
    results_avg[cam] = results_avg[cam].join(avg_varLog)

    # add 3D density and Fermi energy to the averaged results DataFrame
    results_avg[cam] = ImageAnalysisCode.AtomDensity_AddToDF(results_avg[cam], cloudType=cloudType)
    results_avg[cam] = ImageAnalysisCode.FermiEnergy_AddToDF(results_avg[cam], unit='uK')
    results_avg[cam] = ImageAnalysisCode.AspectRatio_AddToDF(results_avg[cam])
    

#%%
for cam in cameras:
    
    # ImageAnalysisCode.PlotResults(results[cam], 'wait', 'Xcenter',
    #                               # filterLists=filterLists,
    #                               # iterateVariable='VerticalBiasCurrent', 
    #                               # groupby='ODT_Position', 
    #                                 groupbyX=1, 
    #                               threeD=0,
    #                               figSize = 0.5
    #                               )  

#######################
#######################
    intermediatePlot = 1
    plotPWindow = 5
    plotRate = 1
    uniformscale = 0.5
    rcParams = {'font.size': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                # 'image.interpolation': 'nearest'
                }

    variablesToDisplay = [        
                            'TOF',
                            
                            
                          ]
    
    showTimestamp = False
    textY = 1
    textVA = 'bottom'

    # filterLists = [['RF_FRQ_MHz>228.26']]

    if intermediatePlot:
        ImageAnalysisCode.plotImgAndFitResult(OD_avg_stack[cam]/runParams[cam].expmntParams.cross_section, 
                                              fits_avg[cam][0], bgs=fits_avg[cam][1], 
                                              dx=runParams[cam].dx_micron, 
                                              imgs2=OD_avg_stack[cam],
                                              
                                              filterLists=filterLists,
                                              plotRate=plotRate, plotPWindow=plotPWindow,
                                              variablesToDisplay = variablesToDisplay,
                                              showTimestamp=showTimestamp,
                                              variableLog=results_avg[cam], 
                                              # logTime=varLog[cam].index,
                                              uniformscale=uniformscale,
                                              fontSizeRate=1.2,
                                              textLocationY=0.1, rcParams=rcParams,
                                              figSizeRate=1, 
                                              sharey='col'
                                             )


#%%

scanVar1 = 'TOF'
scanVar2 = 'B_Field'

dependentVar = 'Aspect Ratio'
ImageAnalysisCode.Plot_2Dscan_Errbars(results_avg['zyla'], scanVar1, scanVar2, dependentVar)
plt.tight_layout()

#%%

var1 = 'B_Field'
var2 = 'EvapExp_FinalV'

fitYVar = 'Ywidth'

df1 = ImageAnalysisCode.multiVariableThermometry_v2(
                                            results_avg['zyla'],
                                            var1, 
                                            var2, 
                                            fitXVar='TOF',
                                            fitYVar=fitYVar,
                                            do_plot=1, add_Text=1)

df1 = df1.reset_index()


# Temperature plot
plt.figure(figsize=(5,4))
for val2, group in df1.groupby(var2):
    plt.errorbar(group[var1], group['T (K)']*1e6, yerr=group['T error (K)']*1e6,
                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
plt.xlabel(var1)
plt.ylabel('T ($\mu$K)')
plt.legend()
plt.tight_layout()
plt.grid(True, alpha=0.3)



# PSD plot
fig, ax = plt.subplots(1,2,figsize=(8,4))
for val2, group in df1.groupby(var2):
    
    yerr = None if group['PSD error'].isna().all() else group['PSD error']
    
    ax[0].errorbar(group[var1], group['PSD'], yerr=yerr,
                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
    
    ax[1].errorbar(group['AtomNum'], group['PSD'], yerr=yerr,
                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
    
    lnPSD = np.log(group['PSD'])
    lnN = np.log(group['AtomNum'])
    
    
ax[0].set_xlabel(var1)
ax[0].set_ylabel('PSD')
ax[0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
ax[0].legend()
ax[0].grid(True, alpha=0.3)

ax[1].set_xlabel('AtomNum')
ax[1].set_ylabel('PSD')
ax[1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
ax[1].grid(True, alpha=0.3)
ax[1].set_xscale('log')
ax[1].set_yscale('log')

plt.tight_layout()
