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
    
    'For averaging 5 runs_HF evap to 1.38 V over 6 s_field 826 G'
    # 'For averaging 5 runs_HF evap to 1.38 V over 6 s_field 829 G'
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

dx=params.dx_micron

CD_test = OD_avg_stack['zyla'] / params.expmntParams.cross_section



import mpmath
from scipy.optimize import curve_fit

def polylog_real(s, z):
    '''Evaluates real part of Li_s(z) for a scalar z <= 0 via mpmath.'''
    return float(np.real(mpmath.fp.polylog(s, float(z))))


def li2_neg_exp(u):
    '''
    Vectorized evaluation of Li_2(-exp(u)) with float64 precision
    for all real u (numpy array).
    '''
    u_arr = np.asarray(u, dtype=np.float64)
    scalar = u_arr.ndim == 0
    u_flat = np.atleast_1d(u_arr).ravel()
    out = np.empty_like(u_flat)

    # |u| <= 1.2: Taylor series around u = 0
    m_mid = np.abs(u_flat) <= 1.2
    if np.any(m_mid):
        um = u_flat[m_mid]
        u2 = um * um
        odd = um * (
            -np.log(2)
            + u2 * (
                -1 / 24
                + u2 * (
                    1 / 960
                    + u2 * (
                        -1 / 20160
                        + u2 * (
                            17 / 5806080
                            + u2 * (
                                -31 / 159667200
                                + u2 * (
                                    691 / 49816166400
                                    + u2 * (-5461 / 5230697472000)
                                )
                            )
                        )
                    )
                )
            )
        )
        out[m_mid] = -(np.pi ** 2) / 12 - 0.25 * u2 + odd

    # u < -1.2: alternating power series via Horner's method
    m_neg = u_flat < -1.2
    if np.any(m_neg):
        z = -np.exp(np.maximum(u_flat[m_neg], -700))
        s = np.zeros_like(z)
        for k in range(28, 0, -1):
            s = z * (s + 1 / (k * k))
        out[m_neg] = s

    # u > 1.2: exact reflection Li_2(-e^u) = -pi^2/6 - u^2/2 - Li_2(-e^-u)
    m_pos = u_flat > 1.2
    if np.any(m_pos):
        up = u_flat[m_pos]
        z = -np.exp(-up)
        s = np.zeros_like(z)
        for k in range(28, 0, -1):
            s = z * (s + 1 / (k * k))
        out[m_pos] = -(np.pi ** 2) / 6 - 0.5 * (up * up) - s

    res = out.reshape(u_arr.shape)
    return float(res) if scalar else res


def f_fermi(q):
    '''
    Ketterle & Zwierlein (2008), Eq. (63):
        f(e^q) = (1 + e^q) / e^q * ln(1 + e^q)
    '''
    q_arr = np.asarray(q, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        pos = (1 + np.exp(-q_arr)) * np.logaddexp(0, q_arr)
        z = np.exp(q_arr)
        neg_mid = (1 + z) * np.log1p(z) / z
        neg_low = 1 + 0.5 * z

    res = np.where(q_arr >= 0, pos, np.where(q_arr < -35, neg_low, neg_mid))
    return float(res) if res.ndim == 0 else res


def fermi_2d_density(xy, n_2D0, q, R_x, R_y, x0, y0, C):
    '''
    2D Fermi gas column density profile (Ketterle & Zwierlein 2008, Eq. 65).
      xy    : tuple of flattened coordinate arrays (x, y)
      n_2D0 : peak 2D column density above baseline C
      q     : beta * mu = mu / (k_B * T)
      R_x   : characteristic cloud radius along x
      R_y   : characteristic cloud radius along y
      x0, y0: cloud center coordinates
      C     : baseline offset
    '''
    x, y = xy
    fq = f_fermi(q)
    u = q - (((x - x0) ** 2) / (R_x ** 2) + ((y - y0) ** 2) / (R_y ** 2)) * fq
    return n_2D0 * (li2_neg_exp(u) / li2_neg_exp(q)) + C


def _estimate_1d_center_and_radius(coords, marginal, d_step):
    '''Estimates peak center and half-maximum radius from a 1D marginal profile.'''
    bg = np.nanpercentile(marginal, 10)
    prof = marginal - bg
    peak = np.nanmax(prof)
    center = coords[int(np.nanargmax(prof))]
    above_half = coords[prof > 0.5 * peak]
    if len(above_half) > 1:
        radius = max(0.5 * (above_half[-1] - above_half[0]), d_step)
    else:
        radius = 0.25 * (coords[-1] - coords[0])
    return center, radius


def Polylog_DensityFit2D(CD_2D, dx=1, dy=None, doPlot=False):
    '''
    Fits Ketterle & Zwierlein Eq. (65) directly to a 2D column density image.
    Handles NaN pixels automatically.
    '''
    if dy is None:
        dy = dx

    CD_2D = np.asarray(CD_2D, dtype=np.float64)
    ny, nx = CD_2D.shape
    x_1d = np.arange(nx, dtype=np.float64) * dx
    y_1d = np.arange(ny, dtype=np.float64) * dy
    X, Y = np.meshgrid(x_1d, y_1d, indexing='xy')

    # Initial guesses from 1D marginals (robust against single-pixel noise spikes)
    C_guess = float(np.nanpercentile(CD_2D, 5))
    n_2D0_guess = max(float(np.nanpercentile(CD_2D, 99.5)) - C_guess, 1e-12)
    q_guess = 0

    x0_guess, Rx_guess = _estimate_1d_center_and_radius(
        x_1d, np.nanmean(CD_2D, axis=0), dx
    )
    y0_guess, Ry_guess = _estimate_1d_center_and_radius(
        y_1d, np.nanmean(CD_2D, axis=1), dy
    )

    p0 = [n_2D0_guess, q_guess, Rx_guess, Ry_guess, x0_guess, y0_guess, C_guess]
    bounds = (
        [0, -15, 1e-9, 1e-9, -np.inf, -np.inf, -np.inf],
        [np.inf, 50, np.inf, np.inf, np.inf, np.inf, np.inf],
    )

    valid = np.isfinite(CD_2D)
    xy_fit = (X[valid], Y[valid])
    z_fit = CD_2D[valid]

    try:
        popt, pcov = curve_fit(
            fermi_2d_density, xy_fit, z_fit, p0=p0, bounds=bounds, maxfev=10000
        )

        if doPlot:
            fit_2d = fermi_2d_density((X, Y), *popt)
            resid = CD_2D - fit_2d
            vmin, vmax = np.nanpercentile(CD_2D, [1, 99.5])

            fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
            im0 = axes[0].imshow(CD_2D, origin='lower', vmin=0, vmax=vmax)
            axes[0].set_title('2D Column Density')
            plt.colorbar(im0, ax=axes[0], fraction=0.046)

            im1 = axes[1].imshow(fit_2d, origin='lower', vmin=0, vmax=vmax)
            axes[1].set_title(f'Eq. (65) Fit (q = {popt[1]:.2f})')
            plt.colorbar(im1, ax=axes[1], fraction=0.046)

            rmax = np.nanpercentile(np.abs(resid), 99)
            im2 = axes[2].imshow(
                resid, origin='lower', cmap='RdBu_r', vmin=-rmax, vmax=rmax
            )
            axes[2].set_title('Residual')
            plt.colorbar(im2, ax=axes[2], fraction=0.046)

            plt.tight_layout()

        return popt, pcov

    except Exception as e:
        print(f'Warning: 2D fit failed to converge ({e}). Skipping image...')
        popt = np.full(len(p0), np.nan)
        pcov = np.full((len(p0), len(p0)), np.nan)
        return popt, pcov


def _axis_temperature(R, fq, m, kB, t_tof=None, omega=None):
    '''Computes absolute temperature T along one axis from fitted radius R.'''
    if t_tof is not None and omega is not None:
        return m * (omega ** 2) * (R ** 2) / (2 * kB * (1 + (omega * t_tof) ** 2) * fq)
    if t_tof is not None:
        return m * (R ** 2) / (2 * kB * (t_tof ** 2) * fq)
    if omega is not None:
        return m * (omega ** 2) * (R ** 2) / (2 * kB * fq)
    return np.nan


def ExtractParams_PolylogFit2D(
    popt, pcov, t_tof=None, omega_x=None, omega_y=None, m=9.9883414e-27
):
    '''
    Extracts T/T_F (no trap frequency needed) and optional absolute temperatures
    from a 2D Eq. (65) fit. Returns a 1-row pandas DataFrame.
    '''
    kB = 1.380649e-23
    cols = [
        'T_over_TF', 'T_over_TF_err',
        'q', 'q_err',
        'R_x', 'R_x_err',
        'R_y', 'R_y_err',
        'x0', 'y0',
        'n_2D0', 'C',
        'T_x', 'T_y', 'T', 'mu',
    ]
    n_2D0, q, R_x, R_y, x0, y0, C = popt

    if np.isnan(q):
        return pd.DataFrame([{col: np.nan for col in cols}])

    perr = np.sqrt(np.diag(pcov))
    q_err = perr[1]
    R_x_err = perr[2]
    R_y_err = perr[3]

    # Eq. (67): T / T_F = (-6 * Li_3(-e^q))^(-1/3)
    z = -np.exp(q)
    li3 = polylog_real(3, z)
    li2 = polylog_real(2, z)

    T_over_TF = (-6 * li3) ** (-1 / 3)
    T_over_TF_err = (1 / 3) * T_over_TF * abs(li2 / li3) * q_err

    # Optional axis and combined absolute temperatures (requires dx, dy in meters)
    fq = f_fermi(q)
    T_x = _axis_temperature(R_x, fq, m, kB, t_tof=t_tof, omega=omega_x)
    T_y = _axis_temperature(R_y, fq, m, kB, t_tof=t_tof, omega=omega_y)

    finite_Ts = [val for val in (T_x, T_y) if not np.isnan(val)]
    T = float(np.mean(finite_Ts)) if finite_Ts else np.nan
    mu = kB * T * q if not np.isnan(T) else np.nan

    return pd.DataFrame([{
        'T_over_TF': T_over_TF,
        'T_over_TF_err': T_over_TF_err,
        'q': q,
        'q_err': q_err,
        'R_x': R_x,
        'R_x_err': R_x_err,
        'R_y': R_y,
        'R_y_err': R_y_err,
        'x0': x0,
        'y0': y0,
        'n_2D0': n_2D0,
        'C': C,
        'T_x': T_x,
        'T_y': T_y,
        'T': T,
        'mu': mu,
    }])


def FitColumnDensity2D_Polylog(
    ColumnDensity_list,
    dx=1,
    dy=None,
    tof_list=None,
    omega_x=None,
    omega_y=None,
    m=9.9883414e-27,
    doPlot=False,
):
    '''
    Fits 2D Eq. (65) polylog profiles across a stack of 2D column densities
    and returns a single pandas DataFrame with one row per experiment run.
    '''
    n_runs = len(ColumnDensity_list)
    if n_runs == 0:
        return pd.DataFrame()

    if tof_list is None:
        tofs = [None] * n_runs
    elif np.ndim(tof_list) == 0:
        tofs = [float(tof_list)] * n_runs
    else:
        if len(tof_list) != n_runs:
            raise ValueError(
                f'Length of tof_list ({len(tof_list)}) must match '
                f'number of runs ({n_runs}).'
            )
        tofs = list(tof_list)

    results = []

    for j in range(n_runs):
        CD = ColumnDensity_list[j]
        t_tof = tofs[j]
        t_tof_val = None if (t_tof is None or pd.isna(t_tof)) else float(t_tof)

        # Avoid dividing by t_tof=0 when trap frequencies are not supplied
        t_tof_eff = (
            None
            if (t_tof_val == 0 and omega_x is None and omega_y is None)
            else t_tof_val
        )

        popt, pcov = Polylog_DensityFit2D(CD, dx=dx, dy=dy, doPlot=doPlot)
        row = ExtractParams_PolylogFit2D(
            popt, pcov, t_tof=t_tof_eff, omega_x=omega_x, omega_y=omega_y, m=m
        )
        row.insert(0, 't_tof', np.nan if t_tof_val is None else t_tof_val)
        row.insert(0, 'run', j)
        results.append(row)

    return pd.concat(results, ignore_index=True)

#%%
tofs_sec = results_avg['zyla']['TOF'] * 1e-3

df = FitColumnDensity2D_Polylog(CD_test, dx=dx, tof_list=tofs_sec, doPlot=True)