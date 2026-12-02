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
dataRootFolder = r'D:\Lehigh University Dropbox\Ariel Sommer\Sommer Lab Shared\Data'


date = '11/7/2026'

data_folder = [
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 500 ms_226.596 vary pulse time_1',
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 500 ms_226.596 vary pulse time_2',
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 500 ms_226.596 vary pulse time_3',
    
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 50 ms_226.596 vary pulse time',
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 50 ms_226.596 vary pulse time_1',
    # 'ODT LF RF scan_initial bias vals_2 to 3 wait 50 ms_226.596 vary pulse time_2',
    
    
    # 'Rabi oscill_228.217 MHz vary pulse time',
    # 'Rabi oscill_228.217 MHz vary pulse time_1'
    # 'Test new antenna_clock 228.217 MHz_vary pulse time',
    # 'Test new antenna_clock 228.217 MHz_vary pulse time_1'
    'Test 5 loop antenna_initial biases_228.217 MHz vary pulse time_power 3 W'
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
    'rotate_angle': [-1.5, 40], #rotates ccw
    'ROI': [
        # rowStart, rowEnd, colStart, colEnd, for each camera
        # [500, 1000, 100, -100], 
        # [500, 1100, 30, -30],
        # [700, 900, 550, 1250], 
        [700, 900, 550, 1250], 
        # [750, 850, 750, 1100],
        # [700, 1000, 750, 1200],
        # [10, -10, 10, -10],
        # [10, -10, 10, -10],
        [600, 1000, 500, 1250]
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
####################################


# %%
# if not reanalyze:
#     resultsList = []
#     for pp in dataPath:
#         resutlsPath = os.path.join(pp, 'results.pkl')        
#         if os.path.exists(resutlsPath):
#             with open(resutlsPath, 'rb') as f:
#                 resultsList.append( pickle.load(f) )



#%%
OD = {}
varLog = {}
fits = {}
results = {}

for cam in cameras:
    params = runParams[cam]

    OD[cam], varLog[cam] = ImageAnalysisCode.PreprocessBinImgs(*params.paths, camera=cam, examRange=examRange,
                                                     rotateAngle=params.rotate_angle, 
                                                               ROI=params.ROI,
                                                      subtract_burntin=params.subtract_burntin, 
                                                      skipFirstImg=params.skip_first_img,
                                                      showRawImgs=showRawImgs, 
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
    
# %% Filter zyla df if there are bad fits

# col1 = 'YatomNumber'
# col2 = None
# thresh = 2e7

# if (results['zyla'][col1] > thresh).any() or (results['zyla'][col2] > thresh).any():

#     results['zyla'] = ImageAnalysisCode.FilterDataframe(results['zyla'], col1, thresh, col2=col2)
    
# results['zyla']['YatomNumber'] = np.clip(results['zyla']['YatomNumber'], a_min=0, a_max=1e7)

# %%

# results['zyla'] = results['zyla'].dropna()

# %%

for cam in cameras:
    
    # ImageAnalysisCode.PlotResults(results[cam], 'wait', 'Xcenter',
    #                               # filterLists=filterLists,
    #                               # iterateVariable='VerticalBiasCurrent', 
    #                               # groupby='ODT_Position', 
    #                                 groupbyX=1, 
    #                               threeD=0,
    #                               figSize = 0.5
    #                               )  
    
    # ImageAnalysisCode.PlotResults(results[cam], 'wait', 'Ycenter',
    #                               # filterLists=[['Xwidth>60']],
    #                               # iterateVariable='VerticalBiasCurrent', 
    #                               # groupby='ODT_Position', 
    #                                 groupbyX=1, 
    #                               threeD=0,
    #                               figSize = 0.5
    #                               )    
      
    
    # ImageAnalysisCode.PlotResults(results[cam], 'wait', 'Density cm3',
    #                               # filterLists=[['Xwidth>60']],
    #                               # iterateVariable='VerticalBiasCurrent', 
    #                               # groupby='ODT_Position', 
    #                                 groupbyX=1, 
    #                               threeD=0,
    #                               figSize = 0.5
    #                               )
#######################
#######################
    intermediatePlot = 0
    plotPWindow = 4
    plotRate = 1
    uniformscale = 0.5
    rcParams = {'font.size': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                # 'image.interpolation': 'nearest'
                }

    variablesToDisplay = [
                        # # 'Coil_medB', 
                            # 'RF_FRQ_MHz',
                            # 'D1_AOM_VCO',
                            # 'D1_Re_VCO'
                            # 'D1Time_ms',
                            # 'D1RampTime_ms',
                            # 'D1CoolingPowerRamp_mW'
                            # 'D1Cooling_RampFinalV',
                            # 'D1Repump_RampFinalV'
                            # 'LF_AOM_freq',
                            # 'LFImg_Atten'
                            # 'D1_Cooling_FRQ',
                            # 'D1_Re_FRQ',
                            # 'Delta1_MHz',
                            # 'RamanDelta_MHz',
                            # 'D1_Re_VCO'
                            # 'wait',
                            # 'Med_B_Attn',
                            # 'L5_mount'
                            # 'ODT_Position',
                            # 'D1Time_ms',
                            # 'ZSBiasCurrent',
                            # 'CamBiasCurrent',
                            # 'VerticalBiasCurrent',
                            # 'RF_FRQ_MHz',
                            # 'RF_pulsetime_us'
                            # 'LowServo1',
                            # 'Lens_Position',
                            # 'RF_FRQ_MHz',
                            # 'RF_pulsetime_us'
                            # 'VericalBiasCurrent',
                            # 'D1_Re_VCO',
                            'TOF',
                            # 'MedB_Hold',
                            # 'HighServo1',
                            # 'HighServo2',
                            # 'Evap_Time_1'
                            # 'MedB_time',
                            # 'YatomNumber'
                            # 'MOT_VCO'
                            # 'F0.5pump_voltage'
                            'EvapExp_FinalV',
                            'EvapTime_Exp',
                            # 'EvapTau_Exp'
                            # 'L1_mount',
                            # 'L5_mount'
                            # 'ProbeEvapTime'
                          ]
    showTimestamp = False
    textY = 1
    textVA = 'bottom'

    # filterLists = [['RF_FRQ_MHz>228.26']]

    if intermediatePlot:
        ImageAnalysisCode.plotImgAndFitResult(OD[cam]/runParams[cam].expmntParams.cross_section, 
                                              fits[cam][0], bgs=fits[cam][1], 
                                              dx=runParams[cam].dx_micron, 
                                              imgs2=OD[cam],
                                              
                                              filterLists=filterLists,
                                               plotRate=plotRate, plotPWindow=plotPWindow,
                                                variablesToDisplay = variablesToDisplay,
                                               showTimestamp=showTimestamp,
                                              variableLog=results[cam], 
                                              # logTime=varLog[cam].index,
                                              uniformscale=uniformscale,
                                              fontSizeRate=1.2,
                                              textLocationY=0.1, rcParams=rcParams,
                                              figSizeRate=1, 
                                              sharey='col'
                                             )


#%% GENERAL 2D SCAN FIGURE

filterLists = [['TOF==0']]
A = ImageAnalysisCode.DataFilter(results['zyla'], filterLists=filterLists)

scanVar1 = 'RF_pulsetime_us'
scanVar2 = 'RF_FRQ_MHz'


dependentVar = 'Ywidth'
ImageAnalysisCode.Plot_2Dscan_Errbars(A, scanVar1, scanVar2, dependentVar)
plt.tight_layout()

dependentVar = 'Density_cm3'
ImageAnalysisCode.Plot_2Dscan_Errbars(A, scanVar1, scanVar2, dependentVar)
plt.tight_layout()

dependentVar = 'YatomNumber'
ImageAnalysisCode.Plot_2Dscan_Errbars(A, scanVar1, scanVar2, dependentVar)
plt.tight_layout()



# B = ImageAnalysisCode.DataFilter(results['chameleon'], filterLists=filterLists)

# dependentVar = 'Ywidth'
# ImageAnalysisCode.Plot_2Dscan_Errbars(B, scanVar1, scanVar2, dependentVar)
# plt.tight_layout()

# dependentVar = 'Density_cm3'
# ImageAnalysisCode.Plot_2Dscan_Errbars(B, scanVar1, scanVar2, dependentVar)
# plt.tight_layout()

# dependentVar = 'YatomNumber'
# ImageAnalysisCode.Plot_2Dscan_Errbars(B, scanVar1, scanVar2, dependentVar)
# plt.tight_layout()


# %% THERMOMETRY

# filterLists = [['LowServo1>0.6'], ['LowServo1==0.6','TOF<1.5'], ['LowServo1==0.5', 'TOF<0.9']]
# filterLists = []
# fltedData = ImageAnalysisCode.DataFilter(results['zyla'], filterLists=filterLists)

# var1 = 'ProbeEvapTime'
# var2 = 'EvapExp_FinalV'

# fitYVar = 'Ywidth'

# df1 = ImageAnalysisCode.multiVariableThermometry_v2(
#                                             # results['zyla'],
#                                             fltedData,
#                                             var1, 
#                                             var2, 
#                                             fitXVar='TOF',
#                                             fitYVar=fitYVar,
#                                             do_plot=1, add_Text=1)

# df1 = df1.reset_index()


# # Temperature plot
# plt.figure(figsize=(5,4))
# for val2, group in df1.groupby(var2):
#     plt.errorbar(group[var1], group['T (K)']*1e6, yerr=group['T error (K)']*1e6,
#                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
# plt.xlabel(var1)
# plt.ylabel('T ($\mu$K)')
# plt.legend()
# plt.tight_layout()
# plt.grid(True, alpha=0.3)



# # PSD plot
# fig, ax = plt.subplots(1,2,figsize=(8,4))
# for val2, group in df1.groupby(var2):
#     ax[0].errorbar(group[var1], group['PSD'], yerr=group['PSD error'],
#                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
    
#     ax[1].errorbar(group['AtomNum'], group['PSD'], yerr=group['PSD error'],
#                  marker='o', label=f'{var2}={val2:.2f}', capsize=3)
    
#     lnPSD = np.log(group['PSD'])
#     lnN = np.log(group['AtomNum'])
    
    
# ax[0].set_xlabel(var1)
# ax[0].set_ylabel('PSD')
# ax[0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
# ax[0].legend()
# ax[0].grid(True, alpha=0.3)

# ax[1].set_xlabel('AtomNum')
# ax[1].set_ylabel('PSD')
# ax[1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
# ax[1].grid(True, alpha=0.3)
# ax[1].set_xscale('log')
# ax[1].set_yscale('log')

# plt.tight_layout()



# plt.figure(figsize=(5,4))
# plt.plot(df1[var1], df1['T (K)']*1e6, '-o')
# plt.xlabel(var1); plt.ylabel('T (uK)'); plt.tight_layout()
# plt.title('T measured using '+ fitYVar)
# plt.tight_layout()


# %% LIFETIME MEASUREMENT

# filterLists = [['wait>800']]
# fltedData = ImageAnalysisCode.DataFilter(results['zyla'], filterLists=filterLists)


# sortVar = 'ODT_Position'

# tau = []; tau_err = []; indep_var = []

# for val, group in fltedData.groupby(sortVar):
#     popt, perr = ImageAnalysisCode.fit_exponential_v2(
#         group,
#         # results['zyla'],
#         timeVar='wait', atomNumVar='YatomNumber', offset=None, doPlot=1)
    
#     tau.append(popt[1])
#     tau_err.append(perr[1])
#     indep_var.append(val)
    
# tau = np.array(tau); tau_err = np.array(tau_err)
    
# plt.figure(figsize=(5,4)) 
# plt.errorbar(indep_var, tau/1000, yerr=tau_err/1000, fmt='-o', capsize=3)
# plt.xlabel(sortVar)
# plt.ylabel('$\\tau$ (s)')
# plt.tight_layout()


#%%

_, _ = ImageAnalysisCode.FitRabiOscillation(results['zyla'])


#%% Save results dataframe?
# cam_save = 'chameleon'
# cam_save = 'zyla'

# ImageAnalysisCode.saveResultsDF(results[cam_save], dayfolder, camera=cam_save)
