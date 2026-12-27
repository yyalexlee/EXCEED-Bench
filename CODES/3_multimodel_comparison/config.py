"""
config.py - user settings for multimodel_comparison.py

Edit only this file, then run from the repository root:
    python CODES/3_multimodel_comparison/multimodel_comparison.py
(or call run_comparison_pipeline() from a notebook)

One run does every variable in RUN_VARIABLES (each in its own process); the default is ['sst'].
LEAD TIME: the provided OBS and model files are week 3 (W3) only, so your model must be converted to week 3 (see step 2).

Layout: 1) options you change most  2) data paths  3) evaluation settings
        4) region-mask details      5) baseline-period analysis  6) derived values (rarely touched)
"""

import os

def _repo_path(p):
    """Resolve a relative path against the repository root (the folder that holds CODES/, DATA/, OUTPUTS/), so the
    scripts work from any working directory. Absolute paths are kept."""
    if p is None or os.path.isabs(str(p)):
        return p
    if '__file__' in globals():
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    else:   # cell-by-cell runs without __file__: search upward from the working directory for CODES/
        root = os.getcwd()
        while not os.path.isdir(os.path.join(root, 'CODES')) and os.path.dirname(root) != root:
            root = os.path.dirname(root)
    return os.path.normpath(os.path.join(root, p))


# =========================================================
# 1. MAIN OPTIONS  (the ones you usually change)
# =========================================================
# ---- Edit these first -----------------------------------------------------------------------
RUN_VARIABLES = ['sst']   # variables processed by one run: 'sst' | 'prec' | 'maxt2m' (add the others only if their OBS / MODELS files are downloaded)
AI_MODEL_LABEL = 'AI'     # model name given in step 2 (file name prefix, shown in figures); or run with --model NAME
AI_MODEL_NC_PATH = ''     # blank -> f'{CONVERTED_DIR}{AI_MODEL_LABEL}_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc' (output of CODES/2_model_conversion); or --nc FILE
TARGET_YEAR = 2025        # drives file paths, week dates, figure titles

# IMPORTANT: the benchmark data (OBS, ECMWF, ECCC, HMC, KMA) contain the WEEK-3 lead ONLY (days 15-21 after initialization).
# Your model must be converted to week 3 as well; no other lead week can be compared. Do not change LEAD_WEEK.
LEAD_WEEK = 3
if LEAD_WEEK != 3:
    import warnings
    warnings.warn('LEAD_WEEK != 3: the provided OBS and dynamical-model files are week-3 only, so no files will be found.')

# Per variable: True = target AI model + dynamical models.  False = dynamical models only (no AI file is read).
USE_AI_MODEL_BY_VAR = {'sst': True, 'prec': False, 'maxt2m': False}

# ---- Internal (do not edit) -----------------------------------------------------------------
# TARGET_VAR is the variable of THIS process. The all-variable driver sets MMC_TARGET_VAR for each child process;
# when you run by hand it is the first entry of RUN_VARIABLES.
TARGET_VAR = os.environ.get('MMC_TARGET_VAR') or RUN_VARIABLES[0]
USE_AI_MODEL = USE_AI_MODEL_BY_VAR.get(TARGET_VAR, False)

# ---- Other options --------------------------------------------------------------------------
MODELS = ['ECMWF', 'ECCC', 'HMC', 'KMA']   # dynamical models to compare; a model with no file is skipped
PERCENTILE = 90           # extreme threshold: 90 / 95 (upper tail, value > P) or 5 / 10 (lower tail, value < P; not for prec)

# Evaluation-region mask (e.g. the EEZ cells used for AI training): True/False, or per variable.
# A variable not listed = False. Details in section 4.
USE_EVAL_MASK = {'sst': False, 'prec': False, 'maxt2m': False}   # set True once the mask file below exists
EVAL_MASK_FILE = _repo_path('DATA/MASK/eval_mask_0.5deg.npy')

SAVE_DIR = _repo_path(f'OUTPUTS/comparison_{TARGET_YEAR}') + os.sep
MAKE_PPTX = False         # True -> also build .pptx slides (needs python-pptx)
RUN_GROUP_REPORT = False   # True -> also make the separate THU-only folder (figures + PDF/PPTX). False = only the ALL folder (a single weekday group still gets its own folder)

# Single-point / single-week example figures
POINT_LAT, POINT_LON = 36.0, 130.5     # nearest grid point of the final domain is used
# per-variable example point (overrides the line above): sst keeps 36.0N/130.5E, maxt2m/prec use 36.0N/127.5E
POINT_LAT_LON_BY_VAR = {'sst': (36.0, 130.5), 'maxt2m': (36.0, 127.5), 'prec': (36.0, 127.5)}
if TARGET_VAR in POINT_LAT_LON_BY_VAR:
    POINT_LAT, POINT_LON = POINT_LAT_LON_BY_VAR[TARGET_VAR]
POINT_I, POINT_J = None, None          # legacy: grid-index override of the point (None = use lat/lon above)
WEEK_IDX = 30                          # 0-based week for the week panel
EXAMPLE_WEEK_DATE = '2025-08-28'        # example week = week whose start date is nearest to this date (overrides WEEK_IDX). None = use WEEK_IDX
EXTRA_WEEK_DATES = ['2025-06-05']      # extra week panels (nearest start date); [] = none

# =========================================================
# 2. DATA PATHS
# =========================================================
OBS_DIR = _repo_path('DATA/OBS') + os.sep       # OBS evaluation files
MODEL_DIR = _repo_path('DATA/MODELS') + os.sep  # dynamical models (downloaded), {MODEL}_{var}_W{lead}_{year}_EA.nc
CONVERTED_DIR = _repo_path('OUTPUTS/converted') + os.sep  # your model, written by CODES/2_model_conversion

# OBS file per init-weekday group; a missing one just skips that group.
OBS_NC_PATH_BY_INIT_DAY = {
    'THU': f'{OBS_DIR}OBS_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA_THU.nc',
    'MON': f'{OBS_DIR}OBS_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA_MON.nc',
}
# Main OBS per variable: the rebuilt OBS files OBS_{var}_{Thu|Mon}_{year}_EA_b{period}.nc, or the files above.
#   'auto'      = follow the AI model: its baseline period is read from the climatology_source attribute of its file, and the
#                 b-file of that period is the main OBS (no exact match -> the nearest period, with a warning).
#                 Without an AI model, or if the file has no period: the CLIM_PERIOD_BY_VAR[var]['OBS'] b-file, else the first found.
#   '1993-2016' = pin that period's b-file (a different AI baseline only triggers a warning)
#   None        = the original files above (SST: they keep more coastal cells)
# A variable not listed = 'auto'. If no b-file exists, the original files above are used.
MAIN_OBS_BASELINE_PERIOD_BY_VAR = {}      # e.g. {'sst': '1993-2016'} to pin one variable
MAIN_OBS_BASELINE_PERIOD = MAIN_OBS_BASELINE_PERIOD_BY_VAR.get(TARGET_VAR, 'auto')

# =========================================================
# 3. EVALUATION SETTINGS
# =========================================================
# Probabilistic / neighbourhood scores
FSS_N = 3                          # neighbourhood window (n x n cells) for the summary table / radar
FSS_MODE = 'prob'                  # 'prob' = fraction of members with dep90>0; 'mean' = ensemble-mean binary field

# ---- CRPSS / grid-average options ------------------------------------------------------------
BSS_FAIR = True            # True = fair BS (Ferro 2007 / Weigel 2007: -p(1-p)/(M-1) ensemble-size correction), False = standard BS
CRPS_FAIR = True            # True = fair CRPS (Ferro 2014, ensemble-size adjusted: 1/(M(M-1))), False = standard CRPS (1/M^2)
# CRPSS reference forecast per variable:
#   'empirical' = climatological empirical sample (OBS file variable CLIM_SAMPLE_VAR) -> fair CRPS of the sample
#   'gaussian'  = N(0, clim_std) analytic reference (previous behavior)
# If 'empirical' is requested but the OBS file has no sample variable, it falls back to 'gaussian' with a warning.
CRPSS_REF_BY_VAR = {'sst': 'gaussian', 'maxt2m': 'gaussian', 'prec': 'empirical'}
CLIM_SAMPLE_VAR = 'clim_sample'         # OBS variable: climatological sample for each target week, dims (time, <sample>, lat, lon)
CLIM_QUANTILE_VAR = 'clim_q'          # used when CLIM_SAMPLE_VAR is absent: climatological quantiles (e.g. 50) as a compact stand-in; raw/anomaly detected automatically
CLIM_SAMPLE_IS_ANOMALY = True           # True: sample is already anomaly (value - clm); False: raw weekly value (clm is subtracted)
# prec minimal rules: weekly accumulation is mm/week; negative values are clipped to 0; NO trace thresholding.
PREC_CLIP_NEGATIVE = True
# Area weighting of every spatially averaged metric (cos(lat) weights): pooled/weekly metrics, grid-mean of skill maps, dispersion, FSS
LAT_WEIGHTED = True
FSS_CURVE_N_LIST = [1, 3, 5, 7]    # window sizes in the 'FSS vs neighbourhood size' plot
GRID_RES_DEG = 1.5                 # grid spacing (deg); also used for FSS-curve axis labels and mask mapping

# Domain & period
DOMAIN = None                      # rectangular crop, e.g. {'lat': (30, 45), 'lon': (120, 135)}; None = common domain
WEEK_START = f'{TARGET_YEAR}-01-02'
WEEK_FREQ = '7D'
N_WEEKS = 52
DATE_SELECT_TOLERANCE_DAYS = 3     # allowed offset (days) from the target weekday

# Init weekday per model (each weekday group is scored against its own OBS, then pooled).
MODEL_INIT_DAY = {'AI': 'THU', 'ECMWF': 'THU', 'ECCC': 'THU', 'HMC': 'THU', 'KMA': 'MON'}
WEEK_START_BY_INIT_DAY = {'THU': f'{TARGET_YEAR}-01-02', 'MON': f'{TARGET_YEAR}-01-06'}
CROSS_GROUP_MATCH_TOLERANCE_DAYS = 4   # to put THU-group and MON-group weeks side by side

# =========================================================
# 4. EVALUATION-REGION MASK DETAILS  (used when USE_EVAL_MASK is on)
# =========================================================
# Cells outside the mask become NaN for ALL systems (AI, OBS, models) before any metric or figure.
# File: .nc (2-D mask variable + lat/lon), .npz (keys 'mask','lat','lon') or .npy (needs coordinates below).
EVAL_MASK_VAR = None               # variable name in a .nc file; None = first 2-D variable
EVAL_MASK_COORD_FILE = _repo_path('DATA/MASK/mask_grid.nc')
                                   # .npy only: netCDF whose lat/lon define the mask grid (same shape)
EVAL_MASK_NPY_GRID = None          # .npy only, instead of the line above: {'lat': (first, last), 'lon': (first, last)}
EVAL_MASK_MIN_FRACTION = 0.5       # a grid cell is inside if >= this fraction of mask cells in it are inside
EVAL_MASK_COASTAL_MIN_FRACTION = 0.1   # same for coastal cells (touching land); 0.1 = one 0.5-deg cell of nine; None = off
EVAL_MASK_CROP_TO_BBOX = True      # crop maps to the mask's bounding box (no gray margins)
EVAL_MASK_LABEL = 'EEZ mask'       # text on the report title slide

# =========================================================
# 5. BASELINE-PERIOD ANALYSIS & OBS CHECKS  (optional extras)
# =========================================================
# Sensitivity: re-evaluate all models against OBS rebuilt with each baseline period in CLIM_PERIOD_BY_VAR
# (files {OBS_DIR}OBS_{var}_{Thu|Mon}_{year}_EA_b{period}.nc). Missing files are skipped with a warning.
RUN_BASELINE_SENSITIVITY = True
BASELINE_SENS_LAST_PERIOD = '1991–2020'    # period drawn right-most; the others follow centre year
BASELINE_SENS_DIAGNOSTICS = False          # extra b-file vs main-OBS diagnostics in the log
OBS_BASELINE_PATH_TEMPLATE = f'{OBS_DIR}OBS_{TARGET_VAR}_{{day}}_{TARGET_YEAR}_EA_b{{period}}.nc'
BASELINE_OBS_SHIFT_WEEKS = 0               # label shift k (weeks) for the b-files; 0 = as is (use the k printed by the diagnostics)

# Diagnostic maps main OBS vs b-file for the weeks nearest to these dates -> <ALL>/obs_baseline_check/ (not in reports)
RUN_OBS_BASELINE_CHECK = True
OBS_CHECK_DATES = ['2025-02-13', '2025-08-14']

# =========================================================
# 5-B. TREND ANALYSIS  (reads `trend` / `trend_p` stored in each model / OBS file)
# =========================================================
# trend = Theil–Sen slope per TREND_PER years (time, lat, lon); trend_p = Mann–Kendall two-sided p-value (same shape).
# A file without the trend variable (e.g. ECCC) is left blank in the figures. Non-significant cells are faded;
# averages (point-domain mean, all-week mean) use significant values only.
RUN_TREND = True
TREND_VAR, TREND_P_VAR = 'trend', 'trend_p'   # variable names inside the nc files
TREND_DOMAIN_SHOW_P1090 = False   # Trend-vs-Week domain figure: True also draws a faint 10-90% band outside the IQR
TREND_PER = 10                    # years that the slope refers to (label only)
TREND_P_THRESHOLD = 0.05          # significant if p < this
TREND_WEEK_DATE = None           # start date of the trend-map week, e.g. '2025-08-07'. None = same week as the example week panel (WEEK_IDX)
TREND_FADE_ALPHA = 0.30           # opacity of non-significant cells on maps
TREND_STIPPLE_FRAC = 0.5          # all-week map: dots where significant in >= this fraction of weeks
TREND_STIPPLE_COLOR = '#808080'    # dot colour on the all-week map (gray with a thin white edge shows on both dark and pale cells)
TREND_FILE_OVERRIDE = {}          # optional {label: path} when trend is stored in separate files; 'OBS' value may contain {day} (Thu/Mon)

# =========================================================
# 6. DERIVED VALUES  (usually no need to touch)
# =========================================================
VAR_LABELS = {'sst': 'SST', 'prec': 'Precipitation', 'maxt2m': 'maxT2m'}   # used in figure titles and file names
VAR_LABEL = VAR_LABELS.get(TARGET_VAR, TARGET_VAR.upper())
LEAD_WEEK_LABEL = f'LW{LEAD_WEEK}'   # used in figure titles and output file names

# Units shown on axes, and whether model clim/thr90 are Kelvin and converted to deg C (temperature variables only).
VAR_UNITS = {'sst': '°C', 'maxt2m': '°C', 'prec': 'mm/week'}   # prec: change if your files use another unit (e.g. 'mm/day')
VAR_UNIT = VAR_UNITS.get(TARGET_VAR, '')
CONVERT_KELVIN = TARGET_VAR in ('sst', 'maxt2m')

# How the weekly values were made — one line on the PDF/PPTX title page (omit a variable to hide the line).
VAR_PROCESSING = {
    'sst': 'Weekly mean of daily-mean SST',
    'maxt2m': 'Weekly mean of daily maximum 2-m temperature',
    'prec': 'Weekly accumulated precipitation (daily accumulation x 7, missing-aware)',
}

# Observation product behind the OBS files, per variable (shown on the report title slide).
OBS_REF_BY_VAR = {'sst': 'OISST', 'maxt2m': 'ERA5', 'prec': 'MSWEP'}
OBS_REF = OBS_REF_BY_VAR.get(TARGET_VAR, 'UNKNOWN')

# Climatology / P90 baseline period (title slide, baseline table).
# CLIM_PERIOD_DEFAULT applies to every variable: OBS and AI share one baseline (1991–2020: maxt2m, prec); each dynamical model uses its hindcast period.
# The entry of a variable in CLIM_PERIOD_BY_VAR overrides it (sst: 1993–2016). These OBS/AI periods are used when the AI model is not followed.
# With an AI model and MAIN_OBS_BASELINE_PERIOD 'auto', the OBS and AI entries are replaced by the periods actually used.
# CLIM_PERIOD_BY_VAR[var] overrides it and also drives the baseline-sensitivity analysis (needs >= 2 periods with b-files).
CLIM_PERIOD_DEFAULT = {'OBS': '1991–2020', 'AI': '1991–2020', 'KMA': '1993–2016',
                       'ECCC': '2001–2020', 'ECMWF': '2005–2024', 'HMC': '1991–2020'}
CLIM_PERIOD_BY_VAR = {
    'sst': {'OBS': '1993–2016', 'AI': '1993–2016', 'KMA': '1993–2016', 'ECCC': '2001–2020',
            'ECMWF': '2005–2024', 'HMC': '1991–2020'},
}

# PNG save resolution: only figures where resolution matters (maps) use PNG_DPI_HIGH; tables/timeseries/heatmaps etc. use PNG_DPI_LOW
# to keep the PDF small. Keys are lowercase substrings of the file name.
PNG_DPI_HIGH = 220
PNG_DPI_LOW = 130
# PDF report size limit (MB): pages are built at 220 dpi and rebuilt at lower dpi (190 ... 80) only if the PDF is larger.
# 15 MB keeps 220 dpi for a typical report; a smaller limit gives blurrier figures (5 MB -> about 80-100 dpi).
PDF_MAX_MB = 15
