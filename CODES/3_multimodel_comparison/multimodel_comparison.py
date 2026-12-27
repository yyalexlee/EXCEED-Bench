"""Weekly ensemble forecast evaluation of an AI model against dynamical models (ECMWF / ECCC / HMC / KMA) for one target year.

Per model: ano_ens, dep90_ens (N_WEEKS, n_ens, ny, nx); clim_mean, thr90 (N_WEEKS, ny, nx).
OBS: ano / dep90 (N_WEEKS, ny, nx), clim_std, optionally clim_sample / clim_q and ext_* statistics.
The CRPSS reference distribution is always built from the OBS climatology. All settings come from config.py;
models must be on the same grid before comparison.

Scope: weekly values and anomalies only (the dynamical models have no daily values). Step-1 labels built
from daily exceedances or events (TARGET='event', 'exceedance' with rule='days') and monthly labels cannot
be compared here; predictions of them can be verified against observations only.
"""

# %% Imports
import os
import hashlib
import warnings
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import sys
import matplotlib
# Step 3 only writes files. Outside Jupyter/IPython use the file-only Agg backend: a GUI backend (e.g. TkAgg in a
# terminal with X forwarding) can resize or rescale a figure between its layout and savefig, which misplaced the titles.
if 'IPython' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker
import matplotlib.colors as mcolors
import seaborn as sns
import cartopy.crs as ccrs
import properscoring as ps
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import uniform_filter

# All-NaN samples (land points, weeks without data) are expected: their numpy / shapely warnings are not shown.
warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
warnings.filterwarnings('ignore', message='invalid value encountered in create_collection', category=RuntimeWarning)

# Settings live in config.py (imported below); this file holds the execution logic.
# config is re-imported on every load so notebook sessions do not keep a stale cached module.
import importlib
import sys
# Cell-by-cell runs (VS Code "# %%" cells, notebooks) start in the repository root, where config.py is not importable.
_HERE = os.path.dirname(os.path.abspath(globals()['__file__'])) if '__file__' in globals() else os.path.join('CODES', '3_multimodel_comparison')
if os.path.isdir(_HERE) and _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Command-line options override config.py. Read only when run as a script ('python multimodel_comparison.py ...');
# notebook / cell-by-cell runs have no __file__ (their argv belongs to the kernel) and use config.py alone.
_CLI = None
if __name__ == '__main__' and '__file__' in globals():
    import argparse
    _ap = argparse.ArgumentParser(
        description='Compare your converted model (CODES/2_model_conversion) with the dynamical models. '
                    'Options override config.py; without options config.py is used.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='examples:\n'
               '  python multimodel_comparison.py --model MYMODEL             # OUTPUTS/converted/MYMODEL_sst_W3_2025_EA.nc\n'
               '  python multimodel_comparison.py --model MYMODEL --var prec  # another variable\n'
               '  python multimodel_comparison.py --nc path/to/MY_sst_W3_2025_EA.nc\n'
               '  python multimodel_comparison.py --no-ai                   # dynamical models only')
    _ap.add_argument('--model', metavar='NAME',
                     help='model name given in step 2; the file {NAME}_{var}_W3_{year}_EA.nc in OUTPUTS/converted is used')
    _ap.add_argument('--nc', metavar='FILE', help='converted model file to use (overrides the path built from --model)')
    _ap.add_argument('--var', choices=['sst', 'prec', 'maxt2m'], help='variable to evaluate (default: config.RUN_VARIABLES)')
    _ap.add_argument('--no-ai', action='store_true', help='compare the dynamical models only')
    _CLI = _ap.parse_args()
    if _CLI.no_ai and (_CLI.model or _CLI.nc):
        _ap.error('--no-ai cannot be combined with --model / --nc')
    if _CLI.var:
        os.environ['MMC_TARGET_VAR'] = _CLI.var   # read by config.py (TARGET_VAR) below
import config as _config_module
importlib.reload(_config_module)
from config import *

# Older config.py files define a single DATA_DIR for OBS and models.
if 'OBS_DIR' not in globals():
    OBS_DIR = DATA_DIR
if 'MODEL_DIR' not in globals():
    MODEL_DIR = DATA_DIR
if 'CONVERTED_DIR' not in globals():
    CONVERTED_DIR = MODEL_DIR

# Temperature variables only (sst, maxt2m): model clim/thr90 are converted K -> degC.
VAR_UNIT = globals().get('VAR_UNIT', {'sst': '°C', 'maxt2m': '°C', 'prec': 'mm'}.get(TARGET_VAR, ''))
_CONVERT_K = globals().get('CONVERT_KELVIN', TARGET_VAR in ('sst', 'maxt2m'))

# Extreme threshold: upper tail (P90, P95: value above the threshold) or lower tail (P5, P10: value below it).
# For the lower tail the departure read from the files ({var}_e = value - thr) is sign-flipped at loading
# (dep = thr - value), so everywhere below an event is dep > 0 and the intensity is the positive distance beyond
# the threshold, for both tails.
PERCENTILE = int(round(float(PERCENTILE)))
if PERCENTILE not in (5, 10, 90, 95):
    raise ValueError(f"config.PERCENTILE must be 5, 10, 90 or 95 (got {PERCENTILE})")
LOWER_TAIL = PERCENTILE < 50
if LOWER_TAIL and TARGET_VAR == 'prec':
    raise ValueError("config.PERCENTILE 5 / 10 is not used for prec: dry weeks have a zero threshold, so 'below P5/P10' "
                     "is ill-defined; use 90 or 95 for precipitation")
PTAG = f'P{PERCENTILE}'                                   # 'P90' | 'P10'
EVT = f"{'<' if LOWER_TAIL else '>'}{PTAG}"               # event label: '>P90' | '<P10'
EVENT_RATE_EXPECTED = (PERCENTILE if LOWER_TAIL else 100 - PERCENTILE) / 100.0   # climatological event rate
DEP_DESC = f'departure below {PTAG} ({PTAG} − value)' if LOWER_TAIL else f'departure from {PTAG}'
DEP_SHORT = f'Departure below\n{PTAG}' if LOWER_TAIL else f'Departure from\n{PTAG}'


def _tail_dep(dep):
    """Departure in event orientation: value - thr (upper tail) or thr - value (lower tail); > 0 = event."""
    return -dep if LOWER_TAIL else dep

# Defaults for keys missing from older config.py files.
if 'EXTRA_WEEK_DATES' not in globals():
    EXTRA_WEEK_DATES = []
if 'EXAMPLE_WEEK_DATE' not in globals():
    EXAMPLE_WEEK_DATE = None

if 'LEAD_WEEK' not in globals():
    LEAD_WEEK = 3
if 'LEAD_WEEK_LABEL' not in globals():
    LEAD_WEEK_LABEL = f'LW{LEAD_WEEK}'

if 'OBS_REF_BY_VAR' not in globals():
    OBS_REF_BY_VAR = {'sst': 'OISST', 'maxt2m': 'ERA5', 'prec': 'MSWEP'}
if 'OBS_REF' not in globals():
    OBS_REF = OBS_REF_BY_VAR.get(TARGET_VAR, 'UNKNOWN')

# Default baseline periods (OBS/AI 1991-2020 plus each model's hindcast period); config.CLIM_PERIOD_BY_VAR overrides (sst: 1993-2016).
if 'CLIM_PERIOD_DEFAULT' not in globals():
    CLIM_PERIOD_DEFAULT = {'OBS': '1991–2020', 'AI': '1991–2020', 'KMA': '1993–2016',
                           'ECCC': '2001–2020', 'ECMWF': '2005–2024', 'HMC': '1991–2020'}


# OBS/AI baseline used when the AI model is not followed: sst 1993-2016, every other variable 1991-2020.
# Applied on top of CLIM_PERIOD_DEFAULT; an entry in config.CLIM_PERIOD_BY_VAR[var] still overrides it.
_NO_AI_OBS_PERIOD_BY_VAR = {'sst': '1993\u20132016'}
_NO_AI_OBS_PERIOD_DEFAULT = '1991\u20132020'


def _clim_period_table():
    table = dict(CLIM_PERIOD_DEFAULT)
    _p = _NO_AI_OBS_PERIOD_BY_VAR.get(TARGET_VAR, _NO_AI_OBS_PERIOD_DEFAULT)
    table['OBS'] = table['AI'] = _p
    table.update(globals().get('CLIM_PERIOD_BY_VAR', {}).get(TARGET_VAR, {}))
    return table


# Weekly-data generation text per variable (shown on the cover; override via config.VAR_PROCESSING).
if 'VAR_PROCESSING' not in globals():
    VAR_PROCESSING = {
        'sst': 'Weekly mean of daily-mean SST',
        'maxt2m': 'Weekly mean of daily maximum 2-m temperature',
        'prec': 'Weekly accumulated precipitation (daily accumulation x 7, missing-aware)',
    }


def var_processing_text():
    txt = VAR_PROCESSING.get(TARGET_VAR) if isinstance(VAR_PROCESSING, dict) else str(VAR_PROCESSING)
    return f'Weekly processing: {txt}' if txt else None

def metric_list_text():
    """One-line list of the evaluation metrics (display names) for the cover."""
    return 'Metrics: ' + ', '.join(METRIC_DISPLAY_NAMES.get(m, m) for m in METRIC_LIST)


def _metric_method_lines():
    """Split metric_method_text() into two cover lines: (1) fCRPSS, (2) fBSS; latitude-weighted."""
    full = metric_method_text()
    if not full:
        return []
    parts = [x.strip() for x in full[len('Scores: '):].split(';')]
    if len(parts) <= 1:
        return [full]
    # the second line starts at 'reference p = ...'
    head = '; '.join(parts[:-1]) if len(parts) > 2 else parts[0]
    tail = parts[-1]
    first = 'Scores: ' + head
    if 'reference p' in first:
        i = first.index(', reference p')
        return [first[:i], first[i + 2:] + '; ' + tail]
    return [first, tail]


def cover_title_text(ai_model):
    """Cover title (two lines); 'AI and' is dropped when no AI model is given."""
    has_ai = bool(getattr(ai_model, 'label', ''))
    return ('Comprehensive Evaluation of Climate Extremes',
            'Across AI and Dynamical Climate Models' if has_ai else 'Across Dynamical Climate Models')


def cover_subtitle_text(ai_model, models_label):
    """Cover subtitle: '{AI} vs {models} | lead | variable | year' (models only without an AI model)."""
    _ai = getattr(ai_model, 'label', '') or ''
    # models_label may contain the AI name; drop it to avoid 'AI vs AI ...'.
    dyn = ' · '.join(m.strip() for m in str(models_label).split(',')
                     if m.strip() and m.strip() != _ai and m.strip().split('(')[0].strip() != _ai)
    head = f'{ai_model.label} vs {dyn}' if getattr(ai_model, 'label', '') else dyn
    return f'{head}   |   {LEAD_WEEK}-week lead   |   {VAR_LABEL}   |   {TARGET_YEAR}'


def metric_method_text():
    """One-line summary of the probabilistic-score method (fair correction / CRPSS reference / latitude weights)."""
    parts = []
    if CRPS_FAIR:
        if _REF_STATE.get('empirical_active'):
            ref = 'empirical climatological quantiles' if _REF_STATE.get('source') == globals().get('CLIM_QUANTILE_VAR', 'clim_q') else 'empirical climatological sample'
        elif _crpss_ref_mode() == 'empirical':
            ref = 'Gaussian N(0, clim. std) [fallback: no clim_sample/clim_q in OBS file]'
        else:
            ref = 'Gaussian N(0, clim. std)'
        parts.append(f'fCRPSS: fair CRPS, reference = {ref}')
    if BSS_FAIR:
        parts.append(f'fBSS: fair Brier score (ensemble-size corrected), reference p = {EVENT_RATE_EXPECTED:g}')
    if LAT_WEIGHTED:
        parts.append('cos(lat)-weighted spatial means')
    return ('Scores: ' + '; '.join(parts)) if parts else None


# FSS defaults (compatible with older config.py files).
if 'FSS_N' not in globals():
    FSS_N = 3
if 'FSS_CURVE_N_LIST' not in globals():
    FSS_CURVE_N_LIST = [1, 3, 5, 7]
# FSS_MODE: 'prob' (default) = fraction of members with dep90 > 0; 'mean' = ensemble-mean binary field.
if 'FSS_MODE' not in globals():
    FSS_MODE = 'prob'
# CRPS / grid-mean option defaults (overridden by config.py).
if 'CRPS_FAIR' not in globals():
    CRPS_FAIR = True
if 'BSS_FAIR' not in globals():
    BSS_FAIR = True
if 'CRPSS_REF_BY_VAR' not in globals():
    CRPSS_REF_BY_VAR = {'sst': 'gaussian', 'maxt2m': 'gaussian', 'prec': 'empirical'}
if 'CLIM_SAMPLE_VAR' not in globals():
    CLIM_SAMPLE_VAR = 'clim_sample'
if 'CLIM_SAMPLE_IS_ANOMALY' not in globals():
    CLIM_SAMPLE_IS_ANOMALY = True
if 'PREC_CLIP_NEGATIVE' not in globals():
    PREC_CLIP_NEGATIVE = True
if 'LAT_WEIGHTED' not in globals():
    LAT_WEIGHTED = True
if 'GRID_RES_DEG' not in globals():
    GRID_RES_DEG = 1.5   # grid spacing (deg); the FSS curve x axis also shows n x GRID_RES_DEG

# Global seaborn theme.
# Arial lacks some symbols used in labels (★, ◇); matplotlib takes them from the next font. Only installed fonts are
# listed: a missing Arial (common on Linux servers) would otherwise print a findfont warning for every text.
from matplotlib import font_manager as _font_manager
_INSTALLED_FONTS = {f.name for f in _font_manager.fontManager.ttflist}
_FONT_FAMILY = [f for f in ('Arial', 'DejaVu Sans') if f in _INSTALLED_FONTS] or ['DejaVu Sans']
sns.set_theme(style='whitegrid', context='talk', font_scale=0.72,
              rc={'axes.edgecolor': '#4d4d4d', 'grid.alpha': 0.35, 'figure.facecolor': 'white',
                  'font.family': _FONT_FAMILY})

# %% 0. Model colors (shared by all figures)
# =========================================================
# 0. Model colors (shared by all figures)
# =========================================================
model_colors = sns.color_palette('dark', 5).as_hex()
obs_color = '#000000'

_SNS_MODEL_PALETTE = model_colors
MODEL_COLORS = {
    'AI':      _SNS_MODEL_PALETTE[0],
    'ECMWF':   _SNS_MODEL_PALETTE[1],
    'ECCC':    _SNS_MODEL_PALETTE[2],
    'HMC':     _SNS_MODEL_PALETTE[3],
    'KMA':     _SNS_MODEL_PALETTE[4],
    'OBS':     obs_color,
}

# Fallback colors for model names missing from MODEL_COLORS (e.g. a custom AI label).
_FALLBACK_COLOR_CYCLE = sns.color_palette('husl', 8).as_hex()

# Seaborn colormaps for pcolormesh maps (skill maps, week panels).
SNS_DIVERGING_CMAP = cm.RdBu_r  # anomaly maps (week panel)
SNS_DIVERGING_CMAP2 = sns.diverging_palette(140, 20, s=100, l=45, as_cmap=True)  # P90 departure (week panel): green-orange
if TARGET_VAR == 'prec':   # precipitation: positive = wet, so reverse the direction (anomaly: wet = blue, P90 departure: wet = green)
    SNS_DIVERGING_CMAP = SNS_DIVERGING_CMAP.reversed()
    SNS_DIVERGING_CMAP2 = SNS_DIVERGING_CMAP2.reversed()
SNS_SEQUENTIAL_CMAP = sns.color_palette('rocket_r', as_cmap=True)     # sequential (lower is better, e.g. RMSE)
SNS_PROB_CMAP = sns.color_palette('rocket_r', as_cmap=True)           # probability 0-1
# Precipitation-specific colors (avoids the 'warm = hot' reading of the temperature palettes).
SNS_STATS_CMAP = (sns.color_palette('mako_r', as_cmap=True) if TARGET_VAR == 'prec' else SNS_SEQUENTIAL_CMAP)
# Colormap for ACC / CRPSS skill maps and weekly heatmaps.
SNS_CMAP_ACC_CRPSS = sns.diverging_palette(20, 220, s=85, l=40, as_cmap=True)
# Colormap for BSS / CSI skill maps and weekly heatmaps.
SNS_CMAP_BSS_CSI = sns.diverging_palette(300, 145, s=65, l=42, as_cmap=True)


def get_model_color(name):
    if name in MODEL_COLORS:
        return MODEL_COLORS[name]
    # Models of another initialization-day group get a '(DAY)' suffix, e.g. 'KMA(MON)'.
    base = name.split('(')[0].strip()
    if base in MODEL_COLORS:
        return MODEL_COLORS[base]
    digest = int(hashlib.md5(name.encode()).hexdigest(), 16)
    return _FALLBACK_COLOR_CYCLE[digest % len(_FALLBACK_COLOR_CYCLE)]


# AI lines are thicker, with larger markers and a higher z-order, so they stay visible.
def _model_lw(name, base=1.8, bold_add=0.9):
    base_name = name.split('(')[0].strip()
    return base + bold_add if base_name == 'AI' else base


def _model_ms(name, base=3, bold_add=1.5):
    base_name = name.split('(')[0].strip()
    return base + bold_add if base_name == 'AI' else base


def _model_zorder(name, base=2):
    base_name = name.split('(')[0].strip()
    return base + 2 if base_name == 'AI' else base

# Models excluded from the ensemble comparison, per variable.
EXCLUDE_MODELS_BY_VAR = {
    'sst': ['HMC'],
}


# Output file-name prefix: {year}_{var}_{lead week}_{AI model}_
_FNAME_CTX = {'ai_label': None}


def _sanitize_fname_part(s):
    """Replace awkward file-name characters (spaces, slashes, brackets) by '_' and collapse repeats."""
    s = str(s)
    for ch in ' /\\():':
        s = s.replace(ch, '_')
    while '__' in s:
        s = s.replace('__', '_')
    return s.strip('_')


def _fname_prefix():
    """File-name prefix '{year}_{var}_{lead week}_{AI model}_' put in front of every output."""
    ai_label = _FNAME_CTX.get('ai_label') or 'DYN'   # 'DYN' when no AI model is compared
    return (f'{TARGET_YEAR}_{_sanitize_fname_part(VAR_LABEL)}_{_sanitize_fname_part(LEAD_WEEK_LABEL)}_'
            f'{_sanitize_fname_part(ai_label)}_')


def _input_model_note(ai_label, outlined=False, sep='   |   '):
    """'Input model: "X"' title note; empty when there is no AI model."""
    if not ai_label:
        return ''
    return f'{sep}Input model: "{ai_label}"' + (' (outlined)' if outlined else '')


def _pfx(filename):
    """Prefix a file name with _fname_prefix() (used by every savefig and report lookup)."""
    return f'{_fname_prefix()}{filename}'


def _pfx_manifest(entries):
    """Prefix the file names in the [(file, caption), ...] list of build_report_manifest*."""
    return [(_pfx(fn), caption) for fn, caption in entries]


def _pfx_layout(entries):
    """Prefix the 'files' of the page dicts returned by build_report_layout*."""
    out = []
    for item in entries:
        item = dict(item)
        item['files'] = [_pfx(fn) for fn in item['files']]
        out.append(item)
    return out


# %% 1. Configuration and data loading
# =========================================================
# 1. Configuration and data loading
# Settings come from config.py. To add a model: add its path to MODEL_NC_PATHS
# and a loading profile to MODEL_PROFILES.
# =========================================================

# Only a few inputs change between runs (AI model label and path, variable, year);
# all dynamical models use fixed profiles.
FIXED_DYNAMICAL_MODEL_PATHS = {
    'ECMWF': f'{MODEL_DIR}ECMWF_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc',
    'ECCC':  f'{MODEL_DIR}ECCC_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc',
    'KMA':   f'{MODEL_DIR}KMA_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc',
    'HMC':   f'{MODEL_DIR}HMC_{TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc',
}
# OBS files are selected per initialization day via config.OBS_NC_PATH_BY_INIT_DAY (THU / MON).
LAT_NAME, LON_NAME = 'lat', 'lon'  # coordinate names in the netCDF files

# --- Per-model loading profiles ---
# mode='precomputed': {ano_var}/{dep90_var} already in the file (all current models)
# mode='raw_only'    : only raw_var; ano/dep90 are computed from clm/thr90 (kept for new models)
# clm_has_time       : True if clm/thr90 are (time, lat, lon), False for a fixed (lat, lon) field
# convert_kelvin     : clm/thr90 stored in K are converted to degC (anomalies are unaffected)
# date_select        : only for files holding a longer daily series; selects the target 52 weeks first (ECMWF)
_PRECOMPUTED_TEMPLATE = {
    'mode': 'precomputed', 'ano_var': f'{TARGET_VAR}_a', 'dep90_var': f'{TARGET_VAR}_e',
    'raw_var': None, 'clm_var': 'clm', 'thr90_var': 'thr90', 'clm_has_time': True,
    'convert_kelvin': False, 'date_select': None,
    # percentile_dim / target_percentile: for files whose thr/dep90 carry a percentile axis (5/10/90/95), pick target_percentile.
    'percentile_dim': None, 'target_percentile': 90,
}
# The four dynamical models (ECMWF/ECCC/HMC/KMA) share one file structure: {MODEL}_{var}_W{lead}_{year}_EA.nc with
# {var}, {var}_a, {var}_e (percentile axis), thr (percentile axis) and clm; time = first day of the target week.
# One common profile is used and config.PERCENTILE selects the percentile.
_DYNAMICAL_PROFILE = {
    **_PRECOMPUTED_TEMPLATE, 'convert_kelvin': _CONVERT_K,
    'thr90_var': 'thr', 'percentile_dim': 'percentile', 'target_percentile': PERCENTILE,
}
# Profiles of the dynamical models are fixed.
FIXED_DYNAMICAL_MODEL_PROFILES = {name: dict(_DYNAMICAL_PROFILE) for name in ('ECMWF', 'ECCC', 'HMC', 'KMA')}

# Dynamical models not listed in config.MODELS are excluded even if their files exist.
FIXED_DYNAMICAL_MODEL_PATHS = {k: v for k, v in FIXED_DYNAMICAL_MODEL_PATHS.items() if k in MODELS}
FIXED_DYNAMICAL_MODEL_PROFILES = {k: v for k, v in FIXED_DYNAMICAL_MODEL_PROFILES.items() if k in MODELS}

OBS_VARNAMES = {'ano_ens': f'{TARGET_VAR}_a', 'dep90_ens': f'{TARGET_VAR}_e',
                'clim_mean': 'clm', 'thr90': 'thr90'}


# %% 1-B. Variable input (the AI model)
# =========================================================
# 1-B. Variable input (the AI model)
# =========================================================
@dataclass
class AIModelInput:
    """Description of the AI model to compare (label, file path, initialization day)."""
    label: str = 'AI'
    nc_path: str = ''
    profile: dict = field(default_factory=lambda: dict(_PRECOMPUTED_TEMPLATE))

    @property
    def enabled(self):
        """False when label is None/'': only the dynamical models are compared."""
        return bool(self.label)

    def __post_init__(self):
        if self.enabled and not self.nc_path:
            self.nc_path = converted_model_path(self.label)   # default: the step-2 file named after the label


def converted_model_path(name, var=None):
    """Path of a model converted by step 2 under the name `name` (file naming rule of convert_model.py)."""
    return f'{CONVERTED_DIR}{name}_{var or TARGET_VAR}_W{LEAD_WEEK}_{TARGET_YEAR}_EA.nc'


def available_converted_models(var=None):
    """Model names that have a converted file for this variable in CONVERTED_DIR (sorted)."""
    import glob, re
    pat = re.compile(rf'^(.+)_{re.escape(var or TARGET_VAR)}_W{LEAD_WEEK}_{TARGET_YEAR}_EA(?:_MON)?\.nc$')
    names = {m.group(1) for f in glob.glob(os.path.join(CONVERTED_DIR, '*.nc'))
             if (m := pat.match(os.path.basename(f)))}
    return sorted(names)


def validate_ai_model_input(ai_model):
    """Input validation shown before running."""
    errors = []
    if not ai_model.enabled:   # no AI model: nothing to validate
        return errors
    if not ai_model.label:
        errors.append("AI model label must not be empty.")
    if not ai_model.nc_path:
        errors.append("AI model netCDF file path must not be empty.")
    elif not os.path.exists(ai_model.nc_path):
        found = available_converted_models()
        hint = (f"converted models for '{TARGET_VAR}' in {CONVERTED_DIR}: {', '.join(found)} "
                f"(run with --model NAME)" if found else
                f"no converted model for '{TARGET_VAR}' in {CONVERTED_DIR}; run CODES/2_model_conversion first, "
                f"or use --no-ai to compare the dynamical models only")
        errors.append(f"AI model file not found: {ai_model.nc_path}\n  {hint}")
    return errors


def build_model_registry(ai_model):
    """Combine the fixed dynamical-model registry with one optional AI model input."""
    model_paths, model_profiles = {}, {}
    if ai_model.enabled:   # without an AI model only the dynamical models are registered
        model_paths[ai_model.label] = ai_model.nc_path
        model_profiles[ai_model.label] = ai_model.profile
    model_paths.update(FIXED_DYNAMICAL_MODEL_PATHS)
    model_profiles.update(FIXED_DYNAMICAL_MODEL_PROFILES)
    return model_paths, model_profiles


# Models can start on different weekdays (config.MODEL_INIT_DAY, e.g. KMA on Monday) and are grouped accordingly.
def group_models_by_init_day(model_names):
    """Group model names by initialization day (config.MODEL_INIT_DAY)."""
    groups = {}
    for name in model_names:
        day = MODEL_INIT_DAY.get(name, 'THU')
        groups.setdefault(day, []).append(name)
    return groups


def nearest_index_map(ref_times, other_times, tolerance_days=CROSS_GROUP_MATCH_TOLERANCE_DAYS):
    """For each reference time, the index of the nearest time in other_times (cross-group matching)."""
    other_arr = pd.DatetimeIndex(other_times)
    tol = pd.Timedelta(days=tolerance_days)
    idx_map = np.full(len(ref_times), -1, dtype=int)
    for i, t in enumerate(ref_times):
        diffs = np.abs(other_arr - t)
        j = int(np.argmin(diffs.values))
        if diffs[j] <= tol:
            idx_map[i] = j
    return idx_map


def _nearest_common_week_index(common_weeks, date_str):
    """Index of the common week starting nearest a given date (extra week panels)."""
    target = pd.Timestamp(date_str)
    diffs = np.abs(pd.DatetimeIndex(common_weeks) - target)
    return int(np.argmin(diffs.values))


def _remap_point_series(remap_idx, arr, i, j, is_ens=False):
    """Remap an array of another day group onto the reference group's time axis (nearest start date)."""
    n_ref = len(remap_idx)
    if is_ens:
        n_ens = arr.shape[1]
        out = np.full((n_ref, n_ens), np.nan, dtype=np.float32)
        for p, idx in enumerate(remap_idx):
            if idx >= 0:
                out[p] = arr[idx, :, i, j]
        return out
    out = np.full(n_ref, np.nan, dtype=np.float32)
    for p, idx in enumerate(remap_idx):
        if idx >= 0:
            out[p] = arr[idx, i, j]
    return out


def _nearest_scalar_index(target_val, arr):
    """Index of the nearest value on another group's own lat/lon axis."""
    return int(np.argmin(np.abs(np.asarray(arr) - target_val)))


def _label_from_path(path):
    """Model name from a step-2 file name ({NAME}_{var}_W..); the file stem if it does not follow the rule."""
    import re
    base = os.path.basename(path)
    m = re.match(rf'^(.+)_{re.escape(TARGET_VAR)}_W\d+_', base)
    return m.group(1) if m else os.path.splitext(base)[0]


# Model to compare: command-line options first, then config.AI_MODEL_LABEL / AI_MODEL_NC_PATH / USE_AI_MODEL_BY_VAR.
if _CLI is not None and _CLI.no_ai:
    DEFAULT_AI_MODEL = AIModelInput(label=None)
elif _CLI is not None and (_CLI.model or _CLI.nc):
    DEFAULT_AI_MODEL = AIModelInput(label=_CLI.model or _label_from_path(_CLI.nc),
                                    nc_path=os.path.abspath(_CLI.nc) if _CLI.nc else '')
else:
    DEFAULT_AI_MODEL = (AIModelInput(label=AI_MODEL_LABEL, nc_path=AI_MODEL_NC_PATH)
                        if globals().get('USE_AI_MODEL', True) else AIModelInput(label=None))
NO_AI_MODEL = AIModelInput(label=None)


def _approx_clim_std(clim_mean, thr90):
    """Approximate clim_std when absent from the file: normal assumption, P = mean + z(P) * std (z(90) = 1.2816)."""
    from scipy.stats import norm
    return np.maximum((thr90 - clim_mean) / norm.ppf(PERCENTILE / 100.0), 1e-3)


def _clip_negative_precip(ano, dep90, clm):
    """Precipitation floor: weekly totals cannot be negative, so raw = ano + clm < 0 is set to 0."""
    if not (TARGET_VAR == 'prec' and globals().get('PREC_CLIP_NEGATIVE', True)):
        return ano, dep90
    c = clm if ano.ndim == clm.ndim else clm[:, np.newaxis]
    lo = -c
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        new_ano = np.where(np.isfinite(ano), np.maximum(ano, lo), ano)
    shift = np.where(np.isfinite(ano), new_ano - ano, 0.0)
    n_neg = int(np.sum(shift > 0))
    if n_neg:
        print(f"  [info] prec: clipped {n_neg} negative weekly totals to 0")
    return new_ano.astype(ano.dtype), (dep90 + shift).astype(dep90.dtype)


def _check_prec_units(clm, label=''):
    """Check precipitation units (mm/week expected); warn if the mean climatology is below 1 (m or mm/day?)."""
    if TARGET_VAR != 'prec':
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = float(np.nanmean(clm)) if np.isfinite(clm).any() else np.nan
    if np.isfinite(m) and m < 1.0:
        print(f"  [warn] [{label}] prec climatological mean {m:.3g}: check that units are mm/week (looks like m or mm/day).")


def load_model_data(nc_path, profile, target_lat=None):
    """Open one model netCDF and return the four variables and the actual time coordinate."""
    with xr.open_dataset(nc_path) as ds:
        # A standard model file (STANDARD FORMAT v1) has the dynamical-model structure ('thr' + percentile axis, K).
        # If the profile expects the old 'thr90' but the file has 'thr', read it with the dynamical-model rule.
        if (profile.get('mode') == 'precomputed' and profile.get('thr90_var') not in ds.data_vars
                and 'thr' in ds.data_vars):
            print(f"  [info] [{os.path.basename(nc_path)}] reading as standard model file (thr + percentile axis).")
            profile = {**profile, 'thr90_var': 'thr', 'percentile_dim': 'percentile',
                       'target_percentile': PERCENTILE, 'convert_kelvin': _CONVERT_K}
        # date_select is set only for longer daily series (e.g. ECMWF): pick the target 52 weeks first; the rest of the logic is shared.
        date_select = profile.get('date_select')
        if date_select is not None:
            target_weeks = pd.date_range(start=date_select['start'], periods=date_select['n_weeks'],
                                          freq=date_select.get('freq', '7D'))
            tol = pd.Timedelta(days=date_select.get('tolerance_days', 3))
            n_before = ds.sizes['time']
            ds = ds.sel(time=target_weeks, method='nearest', tolerance=tol)
            print(f"  [{os.path.basename(nc_path)}] daily {n_before} -> {ds.sizes['time']} Thursday-based weeks")

        n_weeks = ds.sizes['time']

        # thr / {var}_e of HMC/KMA carry a percentile axis (5/10/90/95); take target_percentile when profile['percentile_dim'] is set.
        percentile_dim = profile.get('percentile_dim')
        target_pct = profile.get('target_percentile', 90)

        def _select_pct(da):
            if percentile_dim and percentile_dim in da.dims:
                have = [int(round(float(v))) for v in da[percentile_dim].values]
                if int(target_pct) not in have:
                    raise ValueError(f"{os.path.basename(nc_path)}: '{da.name}' has percentiles {have}, not P{target_pct} "
                                     f"(config.PERCENTILE). Convert the model with thresholds that include P{target_pct} "
                                     f"(e.g. the OBS baseline file in step 2), or choose a PERCENTILE it has.")
                return da.sel({percentile_dim: target_pct})
            if int(target_pct) != 90:
                raise ValueError(f"{os.path.basename(nc_path)}: '{da.name}' has no percentile axis (P90 only), "
                                 f"but config.PERCENTILE = {target_pct}")
            return da

        clm = ds[profile['clm_var']].values.astype(np.float32)
        thr90 = _select_pct(ds[profile['thr90_var']]).values.astype(np.float32)
        if not profile.get('clm_has_time', True):
            clm = np.broadcast_to(clm, (n_weeks,) + clm.shape).copy()
            thr90 = np.broadcast_to(thr90, (n_weeks,) + thr90.shape).copy()

        if profile['mode'] == 'precomputed':
            ano_ens = ds[profile['ano_var']].values.astype(np.float32)
            dep90_ens = _select_pct(ds[profile['dep90_var']]).values.astype(np.float32)
        elif profile['mode'] == 'raw_only':
            raw_ens = ds[profile['raw_var']].values.astype(np.float32)  # (time, number, lat, lon)
            ano_ens = raw_ens - clm[:, np.newaxis, :, :]
            thr_anom = thr90 - clm
            dep90_ens = ano_ens - thr_anom[:, np.newaxis, :, :]
        else:
            raise ValueError(f"Unknown profile mode: {profile['mode']!r} ({nc_path})")

        _check_prec_units(clm, os.path.basename(nc_path))
        ano_ens, dep90_ens = _clip_negative_precip(ano_ens, dep90_ens, clm)
        dep90_ens = _tail_dep(dep90_ens)

        if profile.get('convert_kelvin', False):
            clm = clm - 273.15
            thr90 = thr90 - 273.15

        file_lat = ds[LAT_NAME].values if LAT_NAME in ds.coords else None
        file_lon = ds[LON_NAME].values if LON_NAME in ds.coords else None
        if target_lat is not None and file_lat is not None:
            # Compare only the increasing/decreasing direction of lat (values differ slightly between models; lengths may differ before cropping).
            if len(file_lat) >= 2 and len(target_lat) >= 2:
                file_increasing = file_lat[-1] > file_lat[0]
                target_increasing = target_lat[-1] > target_lat[0]
                if file_increasing != target_increasing:
                    print(f"  [{os.path.basename(nc_path)}] lat direction differs from the target; flipping.")
                    clm = clm[:, ::-1, :]
                    thr90 = thr90[:, ::-1, :]
                    ano_ens = ano_ens[:, :, ::-1, :]
                    dep90_ens = dep90_ens[:, :, ::-1, :]
                    file_lat = file_lat[::-1]  # flip coordinates together with the data

        time = pd.DatetimeIndex(ds['time'].values)
    return {'ano_ens': ano_ens, 'dep90_ens': dep90_ens, 'clim_mean': clm, 'thr90': thr90,
            'time': time, 'lat': file_lat, 'lon': file_lon}


_REF_STATE = {'empirical_active': False}   # whether an empirical climatological sample was loaded as CRPSS reference (cover text)


def _crpss_ref_mode():
    """CRPSS reference mode for TARGET_VAR: 'empirical' | 'gaussian'."""
    return str(CRPSS_REF_BY_VAR.get(TARGET_VAR, 'gaussian')).lower()


def _read_clim_sample(ds, clim_mean):
    """Read the empirical climatological distribution of the OBS file as (time, K, lat, lon) anomalies (clim_sample, else clim_q)."""
    if _crpss_ref_mode() != 'empirical':
        return None
    q_name = globals().get('CLIM_QUANTILE_VAR', 'clim_q')
    name = next((n for n in (CLIM_SAMPLE_VAR, q_name) if n and n in ds.data_vars), None)
    if name is None:
        print(f"[warn] CRPSS reference 'empirical' requested but the OBS file has no '{CLIM_SAMPLE_VAR}'/'{q_name}' variable; "
              f"falling back to the Gaussian N(0, clim_std) reference.")
        return None
    da = ds[name]
    tname = TIME_NAME if 'TIME_NAME' in globals() else 'time'
    other = [d for d in da.dims if d not in (tname, LAT_NAME, LON_NAME)]
    if len(other) != 1:
        print(f"[warn] cannot identify a single sample axis in '{name}' dims {da.dims}; using the Gaussian reference.")
        return None
    arr = da.transpose(tname, other[0], LAT_NAME, LON_NAME).values.astype(np.float32)
    if name == CLIM_SAMPLE_VAR:
        is_anom = bool(CLIM_SAMPLE_IS_ANOMALY)
    else:   # clim_q: raw vs anomaly decided from the distance of the K-mean to clm
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            mk = np.nanmean(arr, axis=1)
            d_raw = np.nanmean(np.abs(mk - clim_mean))      # raw: K-mean ~ clm
            d_anom = np.nanmean(np.abs(mk))                  # anomaly: K-mean ~ 0
        is_anom = bool(d_anom < d_raw)
        print(f"  [info] '{name}' value kind: {'anomaly' if is_anom else 'raw'} (|K-mean - clm|={d_raw:.3g}, |K-mean|={d_anom:.3g})")
    if not is_anom:
        raw = arr
        if TARGET_VAR == 'prec' and globals().get('PREC_CLIP_NEGATIVE', True):
            raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), raw)
        arr = raw - clim_mean[:, np.newaxis]
    elif TARGET_VAR == 'prec' and globals().get('PREC_CLIP_NEGATIVE', True):
        arr = np.where(np.isfinite(arr), np.maximum(arr, -clim_mean[:, np.newaxis]), arr)
    _REF_STATE['empirical_active'] = True
    _REF_STATE['source'] = name
    print(f"  [info] loaded empirical climatological {'quantiles' if name == q_name else 'sample'}: '{name}' {tuple(arr.shape)} ({arr.shape[1]} per week)")
    return arr.astype(np.float32)


# Extreme statistics versus climatology in the OBS file (the slide is skipped if absent).
_OBS_EXT_2D = ['ext_count_clm', 'ext_count_std', 'ext_maxint_clm', 'ext_meanint_clm', 'ext_year_frac',
               'ext_count', 'ext_maxint', 'ext_meanint']
_OBS_EXT_YR = ['ext_count_yr', 'ext_maxint_yr', 'ext_meanint_yr']


_EXT_WARNED = set()


def _read_obs_ext(ds):
    """Read the ext_* variables (extreme statistics versus climatology) of the OBS file for PERCENTILE."""
    found = [k for k in _OBS_EXT_2D + _OBS_EXT_YR if k in ds.data_vars]
    _src = str(ds.encoding.get('source', id(ds)))
    if not found:
        if _src not in _EXT_WARNED:
            _EXT_WARNED.add(_src)
            print(f"  [info] OBS file has no ext_* variables: {os.path.basename(_src)} (file variables: {list(ds.data_vars)[:12]}...)")
        return {}
    miss = [k for k in ['ext_count', 'ext_count_clm', 'ext_maxint', 'ext_maxint_clm', 'ext_meanint', 'ext_meanint_clm']
            if k not in ds.data_vars]
    if miss:
        print(f"  [warn] missing OBS ext_* variables: {miss}; plotting the available ones.")
    out = {}
    pdim = 'percentile'

    def _pick(da):
        if pdim in da.dims:
            da = da.sel({pdim: PERCENTILE}, method='nearest')
        return da

    for k in _OBS_EXT_2D:
        if k in ds.data_vars:
            out[k] = _pick(ds[k]).transpose(LAT_NAME, LON_NAME).values.astype(np.float32)[np.newaxis]
    for k in _OBS_EXT_YR:
        if k in ds.data_vars:
            da = _pick(ds[k])
            ydim = [d for d in da.dims if d not in (LAT_NAME, LON_NAME)][0]
            out[k] = da.transpose(ydim, LAT_NAME, LON_NAME).values.astype(np.float32)
    return out


def _obs_ext_keys(obs_data):
    return [k for k in _OBS_EXT_2D + _OBS_EXT_YR if obs_data.get(k) is not None]


def _obs_plain_keys(obs_data):
    return ['ano', 'dep90', 'clim_mean', 'clim_std', 'thr90'] + _obs_ext_keys(obs_data)


def _obs_ens_keys(obs_data):
    """Extra obs_data keys cropped, sorted and masked as (time, K, lat, lon)."""
    return ['clim_sample'] if obs_data.get('clim_sample') is not None else []


def load_obs_data(nc_path, varnames=None):
    """Open the OBS netCDF: five variables plus time/lat/lon; ano/dep90 have no ensemble axis."""
    varnames = varnames or OBS_VARNAMES
    with xr.open_dataset(nc_path) as ds:
        data = {key: ds[var].values.astype(np.float32) for key, var in varnames.items()}
        ano, dep90 = data['ano_ens'], data['dep90_ens']
        if ano.ndim == 4:
            ano = np.nanmean(ano, axis=1)
            dep90 = np.nanmean(dep90, axis=1)
        if 'clim_std' in ds.data_vars:
            clim_std = ds['clim_std'].values.astype(np.float32)
        else:
            print(f"[warn] '{nc_path}' has no clim_std; approximating it from the {PTAG} threshold.")
            clim_std = _approx_clim_std(data['clim_mean'], data['thr90'])
        time = pd.DatetimeIndex(ds['time'].values)
        lat = ds[LAT_NAME].values if LAT_NAME in ds.coords else None
        lon = ds[LON_NAME].values if LON_NAME in ds.coords else None
        clim_sample = _read_clim_sample(ds, data['clim_mean'])
        ext_vars = _read_obs_ext(ds)
    _check_prec_units(data['clim_mean'], 'OBS')
    ano, dep90 = _clip_negative_precip(ano, dep90, data['clim_mean'])
    dep90 = _tail_dep(dep90)
    return {'ano': ano, 'dep90': dep90, 'clim_mean': data['clim_mean'],
            'clim_std': clim_std, 'thr90': data['thr90'], 'time': time, 'lat': lat, 'lon': lon,
            'clim_sample': clim_sample, **ext_vars}


def load_lat_lon(nc_path, lat_name=LAT_NAME, lon_name=LON_NAME):
    """Coordinates for maps (read once from the OBS file; models share the grid)."""
    with xr.open_dataset(nc_path) as ds:
        return ds[lat_name].values, ds[lon_name].values


def load_available_models(model_paths, model_profiles, target_lat=None, target_var=None,
                           exclude_by_var=None):
    """Load every registered model whose file exists and that is not excluded for this variable."""
    exclude_by_var = exclude_by_var or {}
    excluded_models = set(exclude_by_var.get(target_var, [])) if target_var else set()

    models_data = {}
    for name, path in model_paths.items():
        # Models excluded for this variable are skipped regardless of file existence.
        if name in excluded_models:
            print(f"[skip] [{name}] '{target_var}' is excluded from the ensemble comparison for this model "
                  f"(methodological reason, e.g. no coupled ocean model).")
            continue
        if not os.path.exists(path):
            print(f"[warn] [{name}] data file not found; excluded from this comparison: {path}")
            continue
        if name not in model_profiles:
            raise KeyError(f"[{name}] no loading profile in MODEL_PROFILES; please add one.")
        models_data[name] = load_model_data(path, model_profiles[name], target_lat=target_lat)
        print(f"[ok] [{name}] loaded ({model_profiles[name]['mode']} mode): {path}")
    if not models_data:
        raise ValueError("[error] No model data available; check the MODEL_NC_PATHS paths.")
    return models_data


def crop_to_common_domain(models_data, obs_data, atol_deg=1e-2):
    """Crop models and OBS to a common lat/lon domain (grids of equal size can start at different coordinates)."""
    def _round(a):
        return np.round(a, 2) if a is not None else None

    all_lats = [_round(obs_data['lat'])] + [_round(d['lat']) for d in models_data.values()]
    all_lons = [_round(obs_data['lon'])] + [_round(d['lon']) for d in models_data.values()]
    if any(a is None for a in all_lats) or any(a is None for a in all_lons):
        print("[warn] Some data have no lat/lon coordinates; skipping the common-domain crop.")
        return models_data, obs_data, obs_data['lat'], obs_data['lon']

    common_lat = all_lats[0]
    for a in all_lats[1:]:
        common_lat = np.intersect1d(common_lat, a)
    common_lon = all_lons[0]
    for a in all_lons[1:]:
        common_lon = np.intersect1d(common_lon, a)
    common_lat, common_lon = np.sort(common_lat), np.sort(common_lon)

    if len(common_lat) == 0 or len(common_lon) == 0:
        raise ValueError("[error] No lat/lon coordinates are shared by all models and OBS; "
                          "the lat/lon definitions do not overlap. Check the lat/lon values of each file.")

    n_before = (len(obs_data['lat']), len(obs_data['lon']))
    print(f"common domain: lat {len(common_lat)}, lon {len(common_lon)} "
          f"({common_lat[0]:.2f}~{common_lat[-1]:.2f}N, {common_lon[0]:.2f}~{common_lon[-1]:.2f}E) "
          f"(reduced from {n_before[0]}x{n_before[1]})")

    # Select by explicit indices in common_lat/common_lon order so data arrays match the ascending coordinates
    # (a boolean mask kept the file order and flipped the maps).
    def _order_index(file_vals_rounded, common_vals):
        pos = {float(v): k for k, v in enumerate(file_vals_rounded)}
        return np.array([pos[float(v)] for v in common_vals], dtype=int)

    def _crop_inplace(d, ens_keys, plain_keys):
        lat_idx = _order_index(_round(d['lat']), common_lat)
        lon_idx = _order_index(_round(d['lon']), common_lon)
        for key in plain_keys:  # (time, lat, lon)
            d[key] = d[key][:, lat_idx][:, :, lon_idx]
        for key in ens_keys:    # (time, ens, lat, lon)
            d[key] = d[key][:, :, lat_idx][:, :, :, lon_idx]
        d['lat'] = d['lat'][lat_idx]
        d['lon'] = d['lon'][lon_idx]

    for name, d in models_data.items():
        n_b = (len(d['lat']), len(d['lon']))
        _crop_inplace(d, ens_keys=['ano_ens', 'dep90_ens'], plain_keys=['clim_mean', 'thr90'])
        if n_b != (len(d['lat']), len(d['lon'])):
            print(f"  [{name}] {n_b[0]}x{n_b[1]} -> {len(d['lat'])}x{len(d['lon'])}")

    _crop_inplace(obs_data, ens_keys=_obs_ens_keys(obs_data), plain_keys=_obs_plain_keys(obs_data))

    return models_data, obs_data, common_lat, common_lon


def crop_to_config_domain(models_data, obs_data, lat, lon, domain):
    """Crop to config.DOMAIN = {'lat': (min, max), 'lon': (min, max)}."""
    lat_min, lat_max = domain['lat']
    lon_min, lon_max = domain['lon']
    lat_idx = (lat >= lat_min) & (lat <= lat_max)
    lon_idx = (lon >= lon_min) & (lon <= lon_max)
    if not lat_idx.any() or not lon_idx.any():
        raise ValueError(
            f"[error] No grid points of config.DOMAIN={domain} lie inside the common domain; "
            f"the common domain spans (lat {lat.min():.2f}~{lat.max():.2f}, "
            f"lon {lon.min():.2f}~{lon.max():.2f}); check whether DOMAIN falls outside it."
        )

    def _crop(d, ens_keys, plain_keys):
        for key in plain_keys:  # (time, lat, lon)
            d[key] = d[key][:, lat_idx][:, :, lon_idx]
        for key in ens_keys:    # (time, ens, lat, lon)
            d[key] = d[key][:, :, lat_idx][:, :, :, lon_idx]
        d['lat'] = d['lat'][lat_idx]
        d['lon'] = d['lon'][lon_idx]

    for name, d in models_data.items():
        _crop(d, ens_keys=['ano_ens', 'dep90_ens'], plain_keys=['clim_mean', 'thr90'])
    _crop(obs_data, ens_keys=_obs_ens_keys(obs_data), plain_keys=_obs_plain_keys(obs_data))

    lat, lon = lat[lat_idx], lon[lon_idx]
    print(f"config.DOMAIN applied: lat {len(lat)}, lon {len(lon)} "
          f"({lat[0]:.2f}~{lat[-1]:.2f}N, {lon[0]:.2f}~{lon[-1]:.2f}E)")
    return models_data, obs_data, lat, lon


# crop_to_common_domain works within a day group; OBS files of different groups can still differ in extent,
# so the group domains are intersected once more.
def compute_global_common_grid(lat_lon_by_day):
    """Intersect the per-group domains (lat_lon_by_day: {day: (lat, lon)}) into one global common grid."""
    def _round(a):
        return np.round(a, 2)
    lats = [_round(ll[0]) for ll in lat_lon_by_day.values()]
    lons = [_round(ll[1]) for ll in lat_lon_by_day.values()]
    common_lat = lats[0]
    for a in lats[1:]:
        common_lat = np.intersect1d(common_lat, a)
    common_lon = lons[0]
    for a in lons[1:]:
        common_lon = np.intersect1d(common_lon, a)
    if len(common_lat) == 0 or len(common_lon) == 0:
        raise ValueError("[error] No lat/lon overlap between the day groups (THU/MON); "
                          "the lat/lon definitions of the group OBS/model files do not overlap.")
    return np.sort(common_lat), np.sort(common_lon)


def crop_to_given_domain(models_data, obs_data, lat, lon, target_lat, target_lon):
    """Crop a group's (already cropped) lat/lon to the given cross-group domain."""
    def _round(a):
        return np.round(a, 2)

    if len(lat) == len(target_lat) and len(lon) == len(target_lon) and \
            np.allclose(_round(lat), target_lat) and np.allclose(_round(lon), target_lon):
        return models_data, obs_data, lat, lon

    def _order_index(file_vals_rounded, target_vals):
        pos = {float(v): k for k, v in enumerate(file_vals_rounded)}
        return np.array([pos[float(v)] for v in target_vals], dtype=int)

    lat_idx = _order_index(_round(lat), target_lat)
    lon_idx = _order_index(_round(lon), target_lon)

    def _crop_inplace(d, ens_keys, plain_keys):
        for key in plain_keys:
            d[key] = d[key][:, lat_idx][:, :, lon_idx]
        for key in ens_keys:
            d[key] = d[key][:, :, lat_idx][:, :, :, lon_idx]
        d['lat'] = d['lat'][lat_idx]
        d['lon'] = d['lon'][lon_idx]

    for d in models_data.values():
        _crop_inplace(d, ens_keys=['ano_ens', 'dep90_ens'], plain_keys=['clim_mean', 'thr90'])
    _crop_inplace(obs_data, ens_keys=_obs_ens_keys(obs_data), plain_keys=_obs_plain_keys(obs_data))

    return models_data, obs_data, target_lat, target_lon


def check_grid_consistency(models_data, obs_data, lat, lon):
    """Check right after loading that all models and OBS share the same (ny, nx) grid."""
    ref_shape = (len(lat), len(lon))
    problems = []
    if obs_data['ano'].shape[-2:] != ref_shape:
        problems.append(f"OBS: {obs_data['ano'].shape[-2:]}")
    for name, d in models_data.items():
        shape = d['ano_ens'].shape[-2:]
        if shape != ref_shape:
            problems.append(f"{name}: {shape}")
    if problems:
        raise ValueError(
            f"[error] Grid sizes differ: reference (lat/lon lengths) = {ref_shape}, "
            f"but these use another grid: {', '.join(problems)}. "
            f"Regrid everything to the same grid before comparing "
            f"(see the target grid used when the inputs were generated)."
        )
    print(f"[ok] grids match: all models + OBS = {ref_shape}")


def _common_period(models_data, obs_data):
    """Weeks present in OBS and in every model (sorted DatetimeIndex; empty if none). Does not modify the data."""
    all_times = [d['time'] for d in models_data.values()] + [obs_data['time']]
    common = all_times[0]
    for t in all_times[1:]:
        common = common.intersection(t)
    return common.sort_values()


def align_to_common_period(models_data, obs_data):
    """Align models and OBS to their common weeks (file start/end can differ by a week or two)."""
    common = _common_period(models_data, obs_data)
    if len(common) == 0:
        raise ValueError("[error] No week is shared by models and OBS; "
                          "check the time coordinate (week start date) of each netCDF.")
    print(f"common period: {len(common)} weeks ({common[0].date()} ~ {common[-1].date()})")

    for name, d in models_data.items():
        n_before = len(d['time'])
        keep = d['time'].isin(common)
        for key in ['ano_ens', 'dep90_ens', 'clim_mean', 'thr90']:
            d[key] = d[key][keep]
        d['time'] = d['time'][keep]
        n_after = int(keep.sum())
        if n_after != n_before:
            print(f"  [warn] {name}: {n_before} -> {n_after} weeks ({n_before - n_after} outside the common period dropped)")

    n_before_obs = len(obs_data['time'])
    keep_obs = obs_data['time'].isin(common)
    for key in ['ano', 'dep90', 'clim_mean', 'clim_std', 'thr90'] + _obs_ens_keys(obs_data):
        obs_data[key] = obs_data[key][keep_obs]
    obs_data['time'] = obs_data['time'][keep_obs]
    n_after_obs = int(keep_obs.sum())
    if n_after_obs != n_before_obs:
        print(f"  [warn] OBS: {n_before_obs} -> {n_after_obs} weeks ({n_before_obs - n_after_obs} outside the common period dropped)")

    return models_data, obs_data, common


# Only models with a true land-sea pattern count: AI/OBS are interpolated over land by the regridding.
EXTERNAL_MODEL_NAMES = ['ECMWF', 'ECCC', 'HMC', 'KMA']


def compute_common_land_mask(models_data):
    """Build one common ocean mask (land-sea definitions differ between models)."""
    external_present = [nm for nm in models_data if nm in EXTERNAL_MODEL_NAMES]
    if not external_present:
        print("[warn] No external model with a true land-sea pattern was loaded, "
              "so no common mask can be built; treating all grid points as valid.")
        any_shape = next(iter(models_data.values()))['clim_mean'].shape[1:]
        return np.ones(any_shape, dtype=bool)

    mask = None
    for name in external_present:
        valid = np.isfinite(models_data[name]['clim_mean']).all(axis=0)  # ocean only if valid at all times
        mask = valid if mask is None else (mask & valid)
    print(f"common land-sea mask from the intersection of {external_present}, "
          f"valid (ocean) points {int(mask.sum())}/{mask.size}")
    return mask


def apply_common_mask(models_data, obs_data, ocean_mask):
    """Set everything outside ocean_mask (True = ocean) to NaN in all models and OBS."""
    land = ~ocean_mask
    for d in models_data.values():
        d['clim_mean'][:, land] = np.nan
        d['thr90'][:, land] = np.nan
        d['ano_ens'][:, :, land] = np.nan
        d['dep90_ens'][:, :, land] = np.nan
    obs_data['clim_mean'][:, land] = np.nan
    obs_data['thr90'][:, land] = np.nan
    obs_data['clim_std'][:, land] = np.nan
    if obs_data.get('clim_sample') is not None:
        obs_data['clim_sample'][:, :, land] = np.nan
    for _k in _obs_ext_keys(obs_data):
        obs_data[_k][..., land] = np.nan
    obs_data['ano'][:, land] = np.nan
    obs_data['dep90'][:, land] = np.nan


# Common evaluation weeks: a week with no valid value anywhere in the domain in ANY dataset (e.g. a model
# that has no forecast for that start date) is removed from ALL models and OBS, in every day group, so that
# every model is scored on the same weeks. Without this, metrics drop the missing samples per model and a
# model with missing weeks would be scored on a shorter period than the others.
def find_empty_weeks(models_data, obs_data, within=None):
    """{dataset name: DatetimeIndex} of week starts with no finite value in the whole domain.

    within: only weeks in this DatetimeIndex are checked (pass the common period, so that empty weeks
    outside it, which are dropped anyway, do not remove weeks of other groups).
    """
    out = {}
    series = [(nm, d['time'], d['ano_ens'], d['dep90_ens']) for nm, d in models_data.items()]
    series.append(('OBS', obs_data['time'], obs_data['ano'], obs_data['dep90']))
    for nm, t, ano, dep in series:
        t = pd.DatetimeIndex(t)
        n = len(t)
        has = (np.isfinite(np.asarray(ano)).reshape(n, -1).any(axis=1)
               & np.isfinite(np.asarray(dep)).reshape(n, -1).any(axis=1))
        empty = t[~has]
        if within is not None:
            empty = empty[empty.isin(within)]
        if len(empty):
            out[nm] = empty
    return out


def exclude_weeks(models_data, obs_data, common_weeks, exclude_dates, label=''):
    """Set the weeks matching exclude_dates to NaN in all models and OBS; store obs_data['eval_week'].

    A week matches when it starts on an excluded date or is the nearest week within
    CROSS_GROUP_MATCH_TOLERANCE_DAYS (the rule used to pair THU- and MON-group weeks).
    Returns the boolean evaluation-week array (True = scored).
    """
    common_weeks = pd.DatetimeIndex(common_weeks)
    eval_week = np.ones(len(common_weeks), dtype=bool)
    if exclude_dates is not None and len(exclude_dates):
        idx = nearest_index_map(pd.DatetimeIndex(exclude_dates), common_weeks)
        eval_week[idx[idx >= 0]] = False
    obs_data['eval_week'] = eval_week
    drop = ~eval_week
    if drop.any():
        for d in models_data.values():
            d['ano_ens'][drop] = np.nan
            d['dep90_ens'][drop] = np.nan
        obs_data['ano'][drop] = np.nan
        obs_data['dep90'][drop] = np.nan
        dates = ', '.join(str(t.date()) for t in common_weeks[drop])
        print(f"  [{label}] common evaluation weeks: {int(eval_week.sum())}/{len(eval_week)} "
              f"(excluded for all models and OBS: {dates})")
    return eval_week


def _n_eval_weeks(obs_data):
    """Number of scored weeks (common period minus excluded weeks)."""
    ew = obs_data.get('eval_week')
    return int(np.sum(ew)) if ew is not None else int(obs_data['ano'].shape[0])


# %% 2. Metric functions (take 1D sample arrays regardless of axis)
# =========================================================
# 2. Metric functions (take 1D sample arrays regardless of axis)
# =========================================================
def uncentered_acc(obs, fcst, weights=None):
    """Uncentered anomaly correlation (same definition as evaluation.sample.py)."""
    obs, fcst = np.asarray(obs).ravel(), np.asarray(fcst).ravel()
    valid = np.isfinite(obs) & np.isfinite(fcst)
    obs, fcst = obs[valid], fcst[valid]
    w = np.ones_like(obs) if weights is None else np.asarray(weights).ravel()[valid]
    num = np.sum(w * obs * fcst)
    den = np.sqrt(np.sum(w * obs ** 2)) * np.sqrt(np.sum(w * fcst ** 2))
    return num / den if den > 0 else np.nan


def calc_rmse(obs, fcst, weights=None):
    obs, fcst = np.asarray(obs).ravel(), np.asarray(fcst).ravel()
    valid = np.isfinite(obs) & np.isfinite(fcst)
    obs, fcst = obs[valid], fcst[valid]
    if len(obs) == 0:
        return np.nan
    if weights is None:
        return np.sqrt(np.mean((obs - fcst) ** 2))
    w = np.asarray(weights).ravel()[valid]
    if not np.nansum(w) > 0:
        return np.nan
    return np.sqrt(np.average((obs - fcst) ** 2, weights=w))


def calc_csi(obs_evt, fcst_evt, weights=None):
    """Critical Success Index = hits / (hits + misses + false alarms); optional sample weights."""
    obs_evt = np.asarray(obs_evt).ravel().astype(bool)
    fcst_evt = np.asarray(fcst_evt).ravel().astype(bool)
    w = np.ones(obs_evt.shape, dtype=float) if weights is None else np.asarray(weights, dtype=float).ravel()
    hits = np.sum(w * (obs_evt & fcst_evt))
    misses = np.sum(w * (obs_evt & ~fcst_evt))
    false_alarms = np.sum(w * (~obs_evt & fcst_evt))
    denom = hits + misses + false_alarms
    return hits / denom if denom > 0 else np.nan


def calc_bss(obs_evt, prob_fcst, p_ref=None, weights=None, n_members=None, fair=None):
    """Brier skill score against the climatological event probability p_ref (default EVENT_RATE_EXPECTED:
    0.10 for P90 / P10, 0.05 for P95 / P5)."""
    p_ref = EVENT_RATE_EXPECTED if p_ref is None else p_ref
    fair = BSS_FAIR if fair is None else fair
    obs_evt = np.asarray(obs_evt).ravel().astype(float)
    prob_fcst = np.asarray(prob_fcst).ravel()
    valid = np.isfinite(obs_evt) & np.isfinite(prob_fcst)
    use_fair = bool(fair) and n_members is not None
    if use_fair:
        m_all = np.asarray(n_members, dtype=float).ravel()
        valid = valid & (m_all >= 2)
    w = None if weights is None else np.asarray(weights, dtype=float).ravel()[valid]
    m_v = m_all[valid] if use_fair else None
    obs_evt, prob_fcst = obs_evt[valid], prob_fcst[valid]
    if len(obs_evt) == 0:
        return np.nan
    bs_i = (prob_fcst - obs_evt) ** 2
    if use_fair:
        bs_i = bs_i - prob_fcst * (1 - prob_fcst) / (m_v - 1)
    bs = np.average(bs_i, weights=w)
    bs_ref = np.average((p_ref - obs_evt) ** 2, weights=w)
    return 1 - (bs / bs_ref) if bs_ref != 0 else np.nan


def crps_ensemble_fair(obs, ens, fair=True):
    """Fair ensemble CRPS per sample; ens is (n, M) and the number of finite members may differ per row."""
    obs = np.asarray(obs, dtype=float)
    ens = np.asarray(ens, dtype=float)
    x = np.sort(ens, axis=1)                              # NaN sorts last
    fin = np.isfinite(x)
    M = fin.sum(axis=1).astype(float)
    k = np.arange(1, x.shape[1] + 1, dtype=float)[None, :]
    xz = np.where(fin, x, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        term1 = np.sum(np.where(fin, np.abs(xz - obs[:, None]), 0.0), axis=1) / M
        spread = np.sum(np.where(fin, (2 * k - M[:, None] - 1) * xz, 0.0), axis=1)
        denom = M * (M - 1) if fair else M ** 2
        out = term1 - spread / denom
    out = np.where((M >= (2 if fair else 1)) & np.isfinite(obs), out, np.nan)
    return out


def calc_crpss(obs, fcst_ens, ref_std, ref_mean=0.0, ref_sample=None, weights=None, fair=None):
    """CRPSS = 1 - mean(CRPS_ens) / mean(CRPS_ref)."""
    fair = CRPS_FAIR if fair is None else fair
    obs = np.asarray(obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        crps_fcst = crps_ensemble_fair(obs, fcst_ens, fair=fair)
        if ref_sample is not None:
            crps_ref = crps_ensemble_fair(obs, ref_sample, fair=fair)
        else:
            crps_ref = ps.crps_gaussian(obs, mu=ref_mean, sig=np.asarray(ref_std))
    valid = np.isfinite(crps_fcst) & np.isfinite(crps_ref)
    if valid.sum() == 0:
        return np.nan
    w = None if weights is None else np.asarray(weights, dtype=float).ravel()[valid]
    c_f = np.average(crps_fcst[valid], weights=w)
    c_r = np.average(crps_ref[valid], weights=w)
    return 1 - (c_f / c_r) if c_r != 0 else np.nan


def compute_all_metrics(obs_ano, fcst_ano_ens, obs_dep90, fcst_dep90_ens, ref_std,
                         weights=None, p_ref=None, ref_sample=None):
    """All metrics for 1D sample arrays (obs_ano, obs_dep90, ref_std: (n_samples,))."""
    obs_ano = np.asarray(obs_ano)
    obs_dep90 = np.asarray(obs_dep90)
    fcst_ano_mean = np.nanmean(fcst_ano_ens, axis=1)
    acc = uncentered_acc(obs_ano, fcst_ano_mean, weights)
    rmse = calc_rmse(obs_ano, fcst_ano_mean, weights)

    # Samples where obs_dep90 or the ensemble mean is missing (e.g. land) are excluded from event decisions.
    fcst_dep90_mean = np.nanmean(fcst_dep90_ens, axis=1)
    valid_evt = np.isfinite(obs_dep90) & np.isfinite(fcst_dep90_mean)
    if valid_evt.any():
        obs_evt = obs_dep90[valid_evt] > 0
        fcst_evt = fcst_dep90_mean[valid_evt] > 0
        w_evt = None if weights is None else np.asarray(weights, dtype=float).ravel()[valid_evt]
        csi = calc_csi(obs_evt, fcst_evt, weights=w_evt)

        # Members that are missing in an otherwise valid sample are dropped from the probability.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            evt_ens = np.where(np.isfinite(fcst_dep90_ens), fcst_dep90_ens > 0, np.nan)
            prob = np.nanmean(evt_ens, axis=1)[valid_evt]
            n_mem = np.sum(np.isfinite(evt_ens), axis=1)[valid_evt]     # finite members per sample, M (fair BS)
        bss = calc_bss(obs_evt, prob, p_ref=p_ref, weights=w_evt, n_members=n_mem)
    else:
        csi, bss = np.nan, np.nan

    crpss = calc_crpss(obs_ano, fcst_ano_ens, ref_std, ref_sample=ref_sample, weights=weights)

    return {'ACC': acc, 'RMSE': rmse, 'CSI': csi, 'BSS': bss, 'CRPSS': crpss}


# %% FSS (Fractions Skill Score): neighborhood-based spatial verification.
# =========================================================
# FSS (Fractions Skill Score): neighborhood-based spatial verification.
# Event = dep90 > 0. OBS is a binary field; the model is the fraction of members with dep90 > 0 (FSS_MODE='prob')
# or the ensemble-mean binary field ('mean').
# FSS = 1 - sum((Pf - Po)^2) / (sum(Pf^2) + sum(Po^2)) over n x n neighborhoods; missing points are excluded.
# =========================================================
def _neighborhood_fraction(evt, valid, n):
    """Neighborhood event fraction: n x n mean over the last two (spatial) axes."""
    size = [1] * (evt.ndim - 2) + [int(n), int(n)]
    num = uniform_filter(np.where(valid, evt, 0.0).astype(float), size=size, mode='constant', cval=0.0)
    cnt = uniform_filter(valid.astype(float), size=size, mode='constant', cval=0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = num / cnt
    return np.where(cnt > 0, frac, np.nan)


def _fss_terms(obs_dep90, fcst_dep90_ens, n, mask=None, mode=None, cell_w=None):
    """FSS numerator (Pf - Po)^2 and denominator Pf^2 + Po^2 terms, (n_weeks, ny, nx)."""
    mode = FSS_MODE if mode is None else mode
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fm = np.nanmean(fcst_dep90_ens, axis=1)
        if mode == 'prob':
            # Missing members are excluded from the probability (as for BSS).
            evt_ens = np.where(np.isfinite(fcst_dep90_ens), fcst_dep90_ens > 0, np.nan)
            f_field = np.nanmean(evt_ens, axis=1)
        else:
            f_field = (fm > 0).astype(float)
    valid = np.isfinite(obs_dep90) & np.isfinite(fm)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)[None, :, :]
    po = _neighborhood_fraction((obs_dep90 > 0), valid, n)
    pf = _neighborhood_fraction(f_field, valid, n)
    ok = valid & np.isfinite(po) & np.isfinite(pf)
    num = np.where(ok, (pf - po) ** 2, np.nan)
    den = np.where(ok, pf ** 2 + po ** 2, np.nan)
    if cell_w is not None:   # cos(lat) weights multiply the summed center-grid terms
        num, den = num * cell_w[None, :, :], den * cell_w[None, :, :]
    return num, den


def _fss_from_terms(num, den, axis=None):
    sn, sd = np.nansum(num, axis=axis), np.nansum(den, axis=axis)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(sd > 0, 1.0 - sn / sd, np.nan)


_FSS_CACHE = {}   # (obs dep90 id, model dep90_ens id, n) -> (result, obs array, model array); arrays are kept to prevent id reuse


def compute_fss_summary(models_data, obs_data, n=None, mask=None, mode=None):
    """Per-model FSS(n): 'pooled' (all weeks x grids at once) and 'weekly' (domain FSS per week)."""
    n = FSS_N if n is None else n
    mode = FSS_MODE if mode is None else mode
    out = {}
    for nm, d in models_data.items():
        key = (id(obs_data['dep90']), id(d['dep90_ens']), int(n), mode,
               None if mask is None else np.asarray(mask, dtype=bool).tobytes())
        if key not in _FSS_CACHE:   # computed once even if called repeatedly in grid/week loops
            num, den = _fss_terms(obs_data['dep90'], d['dep90_ens'], n, mask, mode, _cell_weights(obs_data))
            res = {'pooled': float(_fss_from_terms(num, den)),
                   'weekly': _fss_from_terms(num, den, axis=(1, 2)),
                   'grid': _fss_from_terms(num, den, axis=0)}
            _FSS_CACHE[key] = (res, obs_data['dep90'], d['dep90_ens'])
        out[nm] = _FSS_CACHE[key][0]
    return out


def compute_fss_curve(models_data, obs_data, n_list=None, mask=None, mode=None):
    """Pooled FSS curve over the neighborhood sizes in n_list: {model: array}."""
    n_list = list(FSS_CURVE_N_LIST if n_list is None else n_list)
    curves = {}
    for nm, d in models_data.items():
        vals = []
        for n in n_list:
            num, den = _fss_terms(obs_data['dep90'], d['dep90_ens'], n, mask, mode, _cell_weights(obs_data))
            vals.append(float(_fss_from_terms(num, den)))
        curves[nm] = np.array(vals)
    return curves


def compute_obs_event_base_rate(obs_data, mask=None):
    """Observed event (dep90 > 0) base rate f0, used for the FSS 'useful' reference 0.5 + f0 / 2."""
    dep = obs_data['dep90']
    valid = np.isfinite(dep)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)[None, :, :]
    cw = _cell_weights(obs_data)
    if cw is None:
        return float(np.sum((dep > 0) & valid) / max(valid.sum(), 1))
    w = np.broadcast_to(cw[None, :, :], dep.shape)
    return float(np.sum(w * ((dep > 0) & valid)) / max(np.sum(w * valid), 1e-12))


# %% Common grid: summary metrics use only grid points valid in OBS and all models fo
# =========================================================
# Common grid: summary metrics use only grid points valid in OBS and all models for all weeks;
# maps keep each model's own grid.
# =========================================================
def compute_common_mask(models_data, obs_data):
    """Boolean (ny, nx) grid finite in OBS and in all models (ensemble-mean ano/dep90) for all evaluation weeks.

    Weeks excluded by exclude_weeks (obs_data['eval_week'] False) are NaN everywhere and are skipped here.
    """
    ew = obs_data.get('eval_week')
    w = slice(None) if ew is None else np.asarray(ew, dtype=bool)
    ok = np.all(np.isfinite(obs_data['ano'][w]), axis=0) & np.all(np.isfinite(obs_data['dep90'][w]), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for d in models_data.values():
            ok &= np.all(np.isfinite(np.nanmean(d['ano_ens'][w], axis=1)), axis=0)
            ok &= np.all(np.isfinite(np.nanmean(d['dep90_ens'][w], axis=1)), axis=0)
    if not ok.any():
        print("  [warn] No common grid points; computing without a mask (each model's own valid grid).")
        # Diagnostic: per dataset, number of grid points finite in all weeks and per week.
        def _diag(label, a):
            a = np.asarray(a)
            fin = np.isfinite(a)                                   # (weeks, ny, nx)
            per_week = fin.reshape(fin.shape[0], -1).sum(axis=1)
            n_all = int(np.all(fin, axis=0).sum())
            bad = np.where(per_week < per_week.max())[0]
            print(f"     - {label:10s} grid points valid in all weeks {n_all} | per-week valid min/max = {per_week.min()}/{per_week.max()}"
                  + (f" | week indices with fewer valid points (first 10): {bad[:10].tolist()}" if len(bad) else ""))
        _diag('OBS ano', obs_data['ano'][w]); _diag('OBS dep90', obs_data['dep90'][w])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for nm, d in models_data.items():
                _diag(f'{nm} ano', np.nanmean(d['ano_ens'][w], axis=1))
                _diag(f'{nm} dep90', np.nanmean(d['dep90_ens'][w], axis=1))
        return None
    return ok


def _mask_to_grid(mask, src_lat, src_lon, dst_lat, dst_lon):
    """Move a boolean source-grid mask to the destination grid (unchanged for equal shapes, else nearest)."""
    if mask is None:
        return None
    if mask.shape == (len(dst_lat), len(dst_lon)):
        return mask
    ii = np.abs(np.asarray(src_lat)[None, :] - np.asarray(dst_lat)[:, None]).argmin(axis=1)
    jj = np.abs(np.asarray(src_lon)[None, :] - np.asarray(dst_lon)[:, None]).argmin(axis=1)
    return mask[np.ix_(ii, jj)]


METRIC_LIST = ['RMSE', 'ACC', 'CRPSS', 'BSS', 'FSS', 'CSI']
HIGHER_IS_BETTER = {'ACC': True, 'RMSE': False, 'CSI': True, 'BSS': True, 'CRPSS': True, 'FSS': True}
# Display names for figure labels (BSS/CSI state the event: value exceeds P90).
METRIC_DISPLAY_NAMES = {'ACC': 'ACC', 'RMSE': 'RMSE', 'CSI': f'CSI({EVT})',
                        'BSS': ('fBSS' if BSS_FAIR else 'BSS') + f'({EVT})',
                        'CRPSS': 'fCRPSS' if CRPS_FAIR else 'CRPSS',
                        'FSS': f'FSS({EVT}, {FSS_N * GRID_RES_DEG:g}°)'}
# FSS label: event (>P90) and neighborhood size (side = n x grid spacing).
FSS_LABEL = METRIC_DISPLAY_NAMES['FSS']
_SHORT = {'CRPSS': METRIC_DISPLAY_NAMES['CRPSS'], 'BSS': METRIC_DISPLAY_NAMES['BSS'].split('(')[0]}   # short names for ranking labels


def _cell_weights(obs_data):
    """(ny, nx) cos(lat) area weights normalized to mean 1 (None if LAT_WEIGHTED is False)."""
    if not LAT_WEIGHTED or obs_data.get('lat') is None:
        return None
    lat = np.asarray(obs_data['lat'], dtype=float)
    w = np.cos(np.deg2rad(lat))
    w = w / np.mean(w)
    nx = np.asarray(obs_data['ano']).shape[-1]
    return np.repeat(w[:, None], nx, axis=1)


def _ref_sample_cells(obs_data, sel_t, mask):
    """Draw (n_cells, K) climatological samples from obs_data['clim_sample'] for the selected weeks and mask."""
    cs = obs_data.get('clim_sample')
    if cs is None or _crpss_ref_mode() != 'empirical':
        return None
    cs = cs[sel_t]                                         # (K,ny,nx) or (T,K,ny,nx)
    if cs.ndim == 3:
        return cs[..., mask].T if mask is not None else cs.reshape(cs.shape[0], -1).T
    T, K = cs.shape[:2]
    if mask is not None:
        return cs[..., mask].transpose(0, 2, 1).reshape(-1, K)
    return cs.transpose(0, 2, 3, 1).reshape(-1, K)


def compute_point_metrics(models_data, obs_data, i, j):
    """Metrics at one grid point (i, j) using all weeks as samples."""
    obs_ano = obs_data['ano'][:, i, j]
    obs_dep90 = obs_data['dep90'][:, i, j]
    ref_std = obs_data['clim_std'][:, i, j]
    cs = obs_data.get('clim_sample')
    ref_sample = cs[:, :, i, j] if (cs is not None and _crpss_ref_mode() == 'empirical') else None
    results = {}
    for name, d in models_data.items():
        fcst_ano_ens = d['ano_ens'][:, :, i, j]
        fcst_dep90_ens = d['dep90_ens'][:, :, i, j]
        results[name] = compute_all_metrics(obs_ano, fcst_ano_ens, obs_dep90, fcst_dep90_ens, ref_std,
                                            ref_sample=ref_sample)
    # FSS needs the n x n neighborhood summed over all weeks (not computable per grid point alone).
    fss = compute_fss_summary(models_data, obs_data)
    for name in results:
        results[name]['FSS'] = float(fss[name]['grid'][i, j])
    return results


def compute_skill_maps(models_data, obs_data):
    """Skill maps: compute_point_metrics at every grid point."""
    ny, nx = obs_data['ano'].shape[1:]
    skill_maps = {m: {name: np.full((ny, nx), np.nan) for name in models_data} for m in METRIC_LIST}
    for i in range(ny):
        for j in range(nx):
            pt = compute_point_metrics(models_data, obs_data, i, j)
            for name, vals in pt.items():
                for m in METRIC_LIST:
                    skill_maps[m][name][i, j] = vals[m]
    return skill_maps


def compute_week_spatial_metrics(models_data, obs_data, week_idx, mask=None):
    """Metrics for one week using all grid points of the domain as samples."""
    obs_ano = obs_data['ano'][week_idx][..., mask] if mask is not None else obs_data['ano'][week_idx].ravel()
    obs_dep90 = obs_data['dep90'][week_idx][..., mask] if mask is not None else obs_data['dep90'][week_idx].ravel()
    ref_std = obs_data['clim_std'][week_idx][..., mask] if mask is not None else obs_data['clim_std'][week_idx].ravel()
    cw = _cell_weights(obs_data)
    w = None if cw is None else (cw[mask] if mask is not None else cw.ravel())
    ref_sample = _ref_sample_cells(obs_data, week_idx, mask)
    results = {}
    for name, d in models_data.items():
        ens = d['ano_ens'][week_idx]         # (n_ens, ny, nx)
        n_ens = ens.shape[0]
        dep_ens = d['dep90_ens'][week_idx]
        if mask is not None:
            fcst_ano_ens = ens[..., mask].T                  # (n_cells, n_ens)
            fcst_dep90_ens = dep_ens[..., mask].T
        else:
            fcst_ano_ens = ens.reshape(n_ens, -1).T          # (ny*nx, n_ens)
            fcst_dep90_ens = dep_ens.reshape(n_ens, -1).T
        results[name] = compute_all_metrics(obs_ano, fcst_ano_ens, obs_dep90, fcst_dep90_ens, ref_std,
                                            weights=w, ref_sample=ref_sample)
    # FSS from the domain-wide field of this one week.
    fss = compute_fss_summary(models_data, obs_data, mask=mask)
    for name in results:
        results[name]['FSS'] = float(fss[name]['weekly'][week_idx])
    return results


def compute_pooled_domain_metrics(models_data, obs_data, mask=None):
    """Pooled metrics: all weeks x all grid points as one sample set (not a mean of weekly values)."""
    if mask is not None:
        obs_ano = obs_data['ano'][:, mask].ravel()
        obs_dep90 = obs_data['dep90'][:, mask].ravel()
        ref_std = obs_data['clim_std'][:, mask].ravel()
    else:
        obs_ano = obs_data['ano'].ravel()
        obs_dep90 = obs_data['dep90'].ravel()
        ref_std = obs_data['clim_std'].ravel()
    cw = _cell_weights(obs_data)
    n_w = obs_data['ano'].shape[0]
    if cw is None:
        w = None
    else:
        w = np.tile(cw[mask] if mask is not None else cw.ravel(), n_w)   # matches (weeks, cells) order
    ref_sample = _ref_sample_cells(obs_data, slice(None), mask)
    results = {}
    for name, d in models_data.items():
        n_weeks, n_ens, ny, nx = d['ano_ens'].shape
        if mask is not None:
            fcst_ano_ens = d['ano_ens'][..., mask].transpose(0, 2, 1).reshape(-1, n_ens)
            fcst_dep90_ens = d['dep90_ens'][..., mask].transpose(0, 2, 1).reshape(-1, n_ens)
        else:
            fcst_ano_ens = d['ano_ens'].transpose(0, 2, 3, 1).reshape(-1, n_ens)
            fcst_dep90_ens = d['dep90_ens'].transpose(0, 2, 3, 1).reshape(-1, n_ens)
        results[name] = compute_all_metrics(obs_ano, fcst_ano_ens, obs_dep90, fcst_dep90_ens, ref_std,
                                            weights=w, ref_sample=ref_sample)
    fss = compute_fss_summary(models_data, obs_data, mask=mask)
    for name in results:
        results[name]['FSS'] = fss[name]['pooled']
    return results


def _rank_histogram(ens, obs, w2=None):
    """Rank histogram on n_ens + 1 bins, counting only the finite members of each sample.

    ens (T, n_ens, a, b), obs (T, a, b), w2 (a, b) weights or None. A sample with n valid members has n + 1 equally
    likely ranks; each rank covers [r, r+1)/(n+1) of the unit interval and its weight is spread over the n_ens + 1
    bins in proportion to the overlap, so weeks with fewer members (e.g. missing members stored as NaN) are neither
    piled into the bins of the low ranks nor lost. Samples with a missing observation or no valid member are skipped."""
    n_ens = ens.shape[1]
    nb = n_ens + 1
    valid = np.isfinite(ens)
    nv = valid.sum(axis=1)                                            # (T, a, b)
    below = np.sum(valid & (ens < obs[:, np.newaxis]), axis=1)        # (T, a, b)
    ok = np.isfinite(obs) & (nv > 0)
    w = np.ones(obs.shape) if w2 is None else np.broadcast_to(w2[None, :, :], obs.shape)
    freq = np.zeros(nb)
    edges_b = np.arange(nb + 1) / nb
    for n in np.unique(nv[ok]):
        sel = ok & (nv == n)
        counts = np.bincount(below[sel].astype(int), weights=w[sel], minlength=n + 1)[:n + 1]
        if n == n_ens:
            freq += counts
            continue
        edges_r = np.arange(n + 2) / (n + 1)
        overlap = np.clip(np.minimum(edges_r[1:, None], edges_b[None, 1:])
                          - np.maximum(edges_r[:-1, None], edges_b[None, :-1]), 0, None) * (n + 1)   # (n+1, nb)
        freq += counts @ overlap
    total = freq.sum()
    return freq / total if total > 0 else np.full(nb, np.nan)


def compute_dispersion_stats(models_data, obs_data, rmse, mask=None):
    """Per-model rank histogram, 52-week spread / RMSE series and SSR (optional mask)."""
    stats = {}
    obs = obs_data['ano']  # (52, ny, nx)
    cw = _cell_weights(obs_data)
    for name, d in models_data.items():
        ens = d['ano_ens']  # (52, n_ens, ny, nx)
        n_ens = ens.shape[1]
        if mask is not None:
            ens = ens[..., mask][..., None]      # (52, n_ens, n_cells, 1)
            obs_m = obs[:, mask][..., None]      # (52, n_cells, 1)
            w2 = None if cw is None else cw[mask][:, None]          # (n_cells, 1)
        else:
            obs_m = obs
            w2 = cw                                                  # (ny, nx) or None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            freq = _rank_histogram(ens, obs_m, w2)
            rmse_t = rmse[name]
            var_t = np.nanvar(ens, axis=1, ddof=1)                   # (52, a, b)
            if w2 is None:
                spread_t = np.sqrt(np.nanmean(var_t, axis=(1, 2)))
            else:
                ww = np.where(np.isfinite(var_t), w2[None, :, :], 0.0)
                spread_t = np.sqrt(np.nansum(np.nan_to_num(var_t) * ww, axis=(1, 2)) / np.maximum(ww.sum(axis=(1, 2)), 1e-12))
        ssr = np.nanmean(spread_t) / np.nanmean(rmse_t)
        stats[name] = {'rank_freq': freq, 'n_ens': n_ens, 'rmse_t': rmse_t, 'spread_t': spread_t, 'ssr': ssr}
    return stats


# %% 3. Shared plotting utilities
# =========================================================
# 3. Shared plotting utilities
# =========================================================
def _cmap_with_land_gray(cmap_obj):
    """Copy of a colormap that draws NaN (land / outside the mask) in gray."""
    cmap2 = cmap_obj.copy()
    cmap2.set_bad('lightgray')
    return cmap2


def _format_date_axis(ax, dates, interval_weeks=4, fmt='%Y-%m-%d'):
    """Format an integer-index x axis with date ticks every interval_weeks (default 4 weeks)."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    tick_idx = np.arange(0, n, interval_weeks)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([dates[k].strftime(fmt) for k in tick_idx], rotation=30, ha='right')
    ax.set_xlabel('Date')


def _model_offsets(names, spacing=0.3):
    """{model: x offset} dictionary shared by the ranking panels."""
    n = len(names)
    step = spacing / max(n, 1)
    return {nm: (k - (n - 1) / 2) * step for k, nm in enumerate(names)}


# Outliers: when a few models/weeks lie far from the rest, break the axis instead of stretching it.
def _outlier_break_bounds(values, gap_ratio=2.5):
    """Axis-break bounds from the gaps between sorted values (a gap much larger than the next one marks outliers)."""
    v = sorted({float(x) for x in values if np.isfinite(x)})
    if len(v) < 3:
        return None
    gaps = [v[i + 1] - v[i] for i in range(len(v) - 1)]
    max_gap = max(gaps)
    idx = gaps.index(max_gap)
    rest = sorted(g for k, g in enumerate(gaps) if k != idx)
    second = rest[-1] if rest else 0.0
    if max_gap <= 0 or max_gap < gap_ratio * max(second, 1e-9):
        return None
    left, right = v[:idx + 1], v[idx + 1:]
    minority_side = 'low' if len(left) <= len(right) else 'high'
    minority = left if minority_side == 'low' else right
    if len(minority) > len(v) / 2:
        return None
    main_vals, out_vals = (right, left) if minority_side == 'low' else (left, right)
    return (min(main_vals), max(main_vals), min(out_vals), max(out_vals), minority_side)


def _metric_tick_label(m, arrow=True):
    """Split a metric display name into two lines around the parenthesis."""
    name = METRIC_DISPLAY_NAMES.get(m, m)
    arr = ('↑' if HIGHER_IS_BETTER.get(m, True) else '↓') if arrow else ''
    if '(' in name:
        head, tail = name.split('(', 1)
        return f'{head}{arr}\n({tail}'
    return f'{name}{arr}'


def _draw_break_scatter(fig, outer_cell, points, y_ticks, y_ticklabels, xlabel_text,
                         despine_kwargs, tick_top=False, extra_xtick_kwargs=None,
                         break_frac=0.22, gap_ratio=2.5):
    """points: [(y, v, color, label), ...]. Draw a broken x axis when a few values are outliers."""
    vals = [p[1] for p in points]
    extra_xtick_kwargs = extra_xtick_kwargs or {}

    def _plot_point(ax, y, v, c, lb):
        ax.scatter(v, y, s=110, color=c, edgecolor='k', zorder=3)
        ax.annotate(lb, (v, y), fontsize=7, ha='left', va='center',
                    xytext=(5, 0), textcoords='offset points')

    def _finish(ax):
        ax.set_yticks(y_ticks)
        ax.grid(axis='x', ls='--', alpha=0.3)
        ax.tick_params(axis='x', labelsize=9, **extra_xtick_kwargs)
        if tick_top:
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position('top')
        sns.despine(ax=ax, **despine_kwargs)

    brk = _outlier_break_bounds(vals, gap_ratio=gap_ratio)
    if brk is None:
        ax = fig.add_subplot(outer_cell)
        for y, v, c, lb in points:
            _plot_point(ax, y, v, c, lb)
        if vals:
            vmin, vmax = min(vals), max(vals)
            span = vmax - vmin
            pad = span * 0.18 if span > 0 else max(abs(vmax), 0.1) * 0.18
            ax.set_xlim(vmin - pad, vmax + pad)
        ax.set_xlabel(xlabel_text, fontsize=12, fontweight='bold')
        _finish(ax)
        ax.set_yticklabels(y_ticklabels, fontsize=13, fontweight='bold')
        return [ax]

    main_lo, main_hi, out_lo, out_hi, side = brk
    main_pad = (main_hi - main_lo) * 0.18 or max(abs(main_hi), 0.1) * 0.18
    out_pad = (out_hi - out_lo) * 0.25 or max(abs(out_hi), 0.1) * 0.25
    main_lim = (main_lo - main_pad, main_hi + main_pad)
    out_lim = (out_lo - out_pad, out_hi + out_pad)

    # side='low': outlier axis on the left; side='high': on the right.
    if side == 'low':
        gs2 = outer_cell.subgridspec(1, 2, wspace=0.06, width_ratios=[break_frac, 1 - break_frac])
        ax_out, ax_main = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
        left_ax, right_ax = ax_out, ax_main
    else:
        gs2 = outer_cell.subgridspec(1, 2, wspace=0.06, width_ratios=[1 - break_frac, break_frac])
        ax_main, ax_out = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
        left_ax, right_ax = ax_main, ax_out

    for y, v, c, lb in points:
        tgt = ax_main if (main_lim[0] <= v <= main_lim[1]) else ax_out
        _plot_point(tgt, y, v, c, lb)

    ax_main.set_xlim(*main_lim)
    ax_out.set_xlim(*out_lim)
    for ax in (ax_main, ax_out):
        _finish(ax)
    left_ax.set_yticklabels(y_ticklabels, fontsize=13, fontweight='bold')
    right_ax.set_yticklabels([])
    right_ax.tick_params(axis='y', left=False)
    ax_main.set_xlabel(xlabel_text, fontsize=12, fontweight='bold')

    # Hide inner spines and mark the break with diagonals.
    left_ax.spines['right'].set_visible(False)
    right_ax.spines['left'].set_visible(False)
    d = 0.4
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=9, linestyle='none',
                  color='k', mec='k', mew=1, clip_on=False)
    left_ax.plot([1], [0], transform=left_ax.transAxes, **kwargs)
    left_ax.plot([1], [1], transform=left_ax.transAxes, **kwargs)
    right_ax.plot([0], [0], transform=right_ax.transAxes, **kwargs)
    right_ax.plot([0], [1], transform=right_ax.transAxes, **kwargs)
    return [ax_main, ax_out]


def _draw_break_timeseries(fig, outer_cell, x, series_list, ylabel_text, gap_ratio=3.0,
                            axhline_zero=False, break_frac=0.22):
    """series_list: [(y_vals, color, lw, marker, ms, label, zorder), ...]. Draw series with a broken y axis for outliers."""
    def _unpack(item):
        if len(item) == 9:
            x_vals, y_vals, c, lw, ls, marker, ms, label, zorder = item
        else:
            y_vals, c, lw, marker, ms, label, zorder = item
            x_vals, ls = x, '-'
        return x_vals, y_vals, c, lw, ls, marker, ms, label, zorder

    all_vals = [v for item in series_list for v in _unpack(item)[1] if np.isfinite(v)]

    def _plot_all(ax):
        for item in series_list:
            x_vals, y_vals, c, lw, ls, marker, ms, label, zorder = _unpack(item)
            ax.plot(x_vals, y_vals, color=c, lw=lw, ls=ls, marker=marker, ms=ms, label=label, zorder=zorder)

    brk = _outlier_break_bounds(all_vals, gap_ratio=gap_ratio)
    if brk is None:
        ax = fig.add_subplot(outer_cell)
        _plot_all(ax)
        ylabel_text = ylabel_text.replace('(', '\n(', 1) if '(' in ylabel_text and '\n' not in ylabel_text else ylabel_text
        ax.set_ylabel(ylabel_text, fontweight='bold', fontsize=18 if '\n' not in ylabel_text else 14)
        if axhline_zero:
            ax.axhline(0, color='gray', lw=1, ls='-.', alpha=0.6)
        ax.grid(True, ls='--', alpha=0.4)
        sns.despine(ax=ax)
        return [ax], ax

    main_lo, main_hi, out_lo, out_hi, side = brk
    main_pad = (main_hi - main_lo) * 0.15 or max(abs(main_hi), 0.1) * 0.15
    out_pad = (out_hi - out_lo) * 0.3 or max(abs(out_hi), 0.1) * 0.3
    main_lim = (main_lo - main_pad, main_hi + main_pad)
    out_lim = (out_lo - out_pad, out_hi + out_pad)

    # side='high': outlier axis on top; side='low': below.
    if side == 'high':
        gs2 = outer_cell.subgridspec(2, 1, hspace=0.08, height_ratios=[break_frac, 1 - break_frac])
        ax_out, ax_main = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
        top_ax, bot_ax = ax_out, ax_main
    else:
        gs2 = outer_cell.subgridspec(2, 1, hspace=0.08, height_ratios=[1 - break_frac, break_frac])
        ax_main, ax_out = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
        top_ax, bot_ax = ax_main, ax_out

    _plot_all(ax_main)
    _plot_all(ax_out)
    ax_main.set_ylim(*main_lim)
    ax_out.set_ylim(*out_lim)
    if axhline_zero:
        for lim, ax in ((main_lim, ax_main), (out_lim, ax_out)):
            if lim[0] <= 0 <= lim[1]:
                ax.axhline(0, color='gray', lw=1, ls='-.', alpha=0.6)
    for ax in (ax_main, ax_out):
        ax.grid(True, ls='--', alpha=0.4)

    ylabel_text = ylabel_text.replace('(', '\n(', 1) if '(' in ylabel_text and '\n' not in ylabel_text else ylabel_text
    top_ax.set_ylabel(ylabel_text, fontweight='bold', fontsize=18 if '\n' not in ylabel_text else 14)
    top_ax.set_xticklabels([])
    top_ax.tick_params(axis='x', bottom=False, labelbottom=False)
    sns.despine(ax=top_ax, bottom=True)
    sns.despine(ax=bot_ax, top=True)

    # Mark the break with two diagonal lines (standard broken-axis pattern).
    d = 0.5
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12, linestyle='none',
                  color='k', mec='k', mew=1, clip_on=False)
    top_ax.plot([0, 1], [0, 0], transform=top_ax.transAxes, **kwargs)
    bot_ax.plot([0, 1], [1, 1], transform=bot_ax.transAxes, **kwargs)

    return [top_ax, bot_ax], bot_ax


def _draw_ranking_panel(fig, outer_cell, metric_dict, metric_names, colors):
    names = list(metric_dict.keys())
    ax = fig.add_subplot(outer_cell)

    offsets = _model_offsets(names)
    metric_step = 1.7

    all_vals = []  # collected to set the y range
    for k, m in enumerate(metric_names):
        x0 = k * metric_step
        for nm in names:
            v = metric_dict[nm][m]
            if not np.isfinite(v):
                continue
            xp = x0 + offsets[nm]
            ax.scatter(xp, v, s=100, color=colors.get(nm, 'gray'), edgecolor='k', zorder=3)
            ax.annotate(nm, (xp, v), fontsize=6, ha='center', va='bottom',
                        xytext=(0, 3), textcoords='offset points')
            all_vals.append(v)

    ax.axhline(0, color='gray', lw=0.8, alpha=0.4)
    n = len(metric_names)
    ax.set_xlim(-0.7, (n - 1) * metric_step + 0.7)
    ax.set_xticks([k * metric_step for k in range(n)])
    ax.set_xticklabels(
        [f"{METRIC_DISPLAY_NAMES.get(m, m)}{'↑' if HIGHER_IS_BETTER.get(m, True) else '↓'}" for m in metric_names],
        fontsize=12, fontweight='bold', rotation=30, ha='right')
    ax.grid(axis='y', ls='--', alpha=0.4)
    ax.tick_params(axis='y', labelsize=9)
    sns.despine(ax=ax)  # remove top/right spines

    # y axis fitted to the data range (no forced zero).
    if all_vals:
        vmin, vmax = min(all_vals), max(all_vals)
        span = vmax - vmin
        pad = span * 0.15 if span > 0 else max(abs(vmax), 0.1) * 0.15
        ax.set_ylim(vmin - pad, vmax + pad)


def _draw_ranking_panel_twin_y(fig, outer_cell, metric_dict, metric_names, colors, left_metric='RMSE',
                                horizontal=False):
    """Ranking panel like _draw_ranking_panel, with a twin y axis per metric group."""
    names = list(metric_dict.keys())
    offsets = _model_offsets(names)
    metric_step = 1.7
    n = len(metric_names)

    if not horizontal:
        ax_l = fig.add_subplot(outer_cell)
        ax_r = ax_l.twinx()
        vals_l, vals_r = [], []  # per-axis value ranges for the y limits

        def _scatter_one(ax, x0, m, bucket):
            for nm in names:
                v = metric_dict[nm][m]
                if not np.isfinite(v):
                    continue
                xp = x0 + offsets[nm]
                ax.scatter(xp, v, s=100, color=colors.get(nm, 'gray'), edgecolor='k', zorder=3)
                ax.annotate(nm, (xp, v), fontsize=6, ha='center', va='bottom',
                            xytext=(0, 3), textcoords='offset points')
                bucket.append(v)

        for k, m in enumerate(metric_names):
            x0 = k * metric_step
            if m == left_metric:
                _scatter_one(ax_l, x0, m, vals_l)
            else:
                _scatter_one(ax_r, x0, m, vals_r)

        ax_r.axhline(0, color='gray', lw=0.8, alpha=0.4)
        ax_l.set_xlim(-0.7, (n - 1) * metric_step + 0.7)
        ax_l.set_xticks([k * metric_step for k in range(n)])
        ax_l.set_xticklabels(
            [f"{METRIC_DISPLAY_NAMES.get(m, m)}{'↑' if HIGHER_IS_BETTER.get(m, True) else '↓'}" for m in metric_names],
            fontsize=12, fontweight='bold', rotation=30, ha='right')
        ax_l.set_ylabel(left_metric, fontsize=12, fontweight='bold')
        ax_r.set_ylabel('/'.join(m for m in metric_names if m != left_metric), fontsize=12, fontweight='bold')
        ax_l.grid(axis='y', ls='--', alpha=0.3)
        ax_l.tick_params(axis='y', labelsize=9)
        ax_r.tick_params(axis='y', labelsize=9)
        # Twin axes: the left axis hides top/right spines; the right axis keeps its own.
        sns.despine(ax=ax_l)
        sns.despine(ax=ax_r, right=False, left=True)

        for ax, vals in ((ax_l, vals_l), (ax_r, vals_r)):
            if vals:
                vmin, vmax = min(vals), max(vals)
                span = vmax - vmin
                pad = span * 0.15 if span > 0 else max(abs(vmax), 0.1) * 0.15
                ax.set_ylim(vmin - pad, vmax + pad)
        return

    # --- horizontal=True: transposed layout ---
    ax_b = fig.add_subplot(outer_cell)
    ax_t = ax_b.twiny()

    def _scatter_one_h(ax, y0, m):
        for nm in names:
            v = metric_dict[nm][m]
            if not np.isfinite(v):
                continue
            yp = y0 + offsets[nm]
            ax.scatter(v, yp, s=110, color=colors.get(nm, 'gray'), edgecolor='k', zorder=3)
            ax.annotate(nm, (v, yp), fontsize=7, ha='left', va='center',
                        xytext=(5, 0), textcoords='offset points')

    for k, m in enumerate(metric_names):
        y0 = k * metric_step
        _scatter_one_h(ax_b if m == left_metric else ax_t, y0, m)

    ax_t.axvline(0, color='gray', lw=0.8, alpha=0.4)
    ax_b.set_ylim(-0.7, (n - 1) * metric_step + 0.7)
    ax_b.set_yticks([k * metric_step for k in range(n)])
    ax_b.set_yticklabels(
        [f"{METRIC_DISPLAY_NAMES.get(m, m)}{'↑' if HIGHER_IS_BETTER.get(m, True) else '↓'}" for m in metric_names],
        fontsize=13, fontweight='bold')
    ax_b.set_xlabel(left_metric, fontsize=12, fontweight='bold')
    ax_t.set_xlabel('/'.join(m for m in metric_names if m != left_metric), fontsize=12, fontweight='bold')
    ax_b.grid(axis='x', ls='--', alpha=0.3)
    ax_b.tick_params(axis='x', labelsize=9)
    ax_t.tick_params(axis='x', labelsize=9)
    sns.despine(ax=ax_b)
    sns.despine(ax=ax_t, top=False, bottom=True)


# Ranking scatter below the week panel: five metrics with different scales share one panel through group offsets.
def _draw_ranking_panel_split_horizontal(fig, outer_cell, metric_dict, colors,
                                          top_metrics=('CRPSS', 'BSS', 'FSS', 'CSI'),
                                          bottom_metrics=('RMSE', 'ACC'),
                                          offset_spacing=0.9):
    names = list(metric_dict.keys())
    offsets = _model_offsets(names, spacing=offset_spacing)
    metric_step = 1.7

    gs_inner = outer_cell.subgridspec(2, 1, hspace=0,
                                       height_ratios=[len(top_metrics), len(bottom_metrics)])

    def _metric_yticklabels(metric_names):
        return [f"{METRIC_DISPLAY_NAMES.get(m, m)}{chr(0x2191) if HIGHER_IS_BETTER.get(m, True) else chr(0x2193)}"
                for m in metric_names]

    def _collect_points(metric_names):
        pts = []
        for k, m in enumerate(metric_names):
            y0 = k * metric_step
            for nm in names:
                v = metric_dict[nm][m]
                if np.isfinite(v):
                    pts.append((y0 + offsets[nm], v, colors.get(nm, 'gray'), nm))
        return pts

    # --- top panel: top_metrics, 1\uac1c\uc758 \uacf5\uc720 \ucd95 (\ud544\uc694\ud558\uba74 break) ---
    # \ud2b9\uc815 \ubaa8\ub378 \uac12\ub9cc \ub098\uba38\uc9c0\uc640 \ub3d9\ub5a8\uc5b4\uc838(outlier) \uc788\uc73c\uba74 \ucd95\uc744 \ub458\ub85c \ucabc\uac1c\uc11c(_draw_break_scatter)
    # \ub098\uba38\uc9c0 \ubaa8\ub378\ub4e4\uc758 \uc131\ub2a5 \ucc28\uac00 \ubb49\uac1c\uc9c0\uc9c0 \uc54a\uace0 \ubcf4\uc774\uac8c \ud55c\ub2e4.
    n_top = len(top_metrics)
    axes_top = _draw_break_scatter(
        fig, gs_inner[0], _collect_points(top_metrics),
        [k * metric_step for k in range(n_top)], _metric_yticklabels(top_metrics),
        '/'.join(top_metrics),
        despine_kwargs=dict(top=False, bottom=True, right=False),
        tick_top=True, extra_xtick_kwargs=dict(bottom=False, labelbottom=False))
    for ax in axes_top:
        ax.axvline(0, color='gray', lw=0.8, alpha=0.4, zorder=0)
        ax.set_ylim(-0.7, (n_top - 1) * metric_step + 0.7)

    # --- bottom panel: RMSE/ACC\uac00 \uac19\uc740 x\ucd95(1\uac1c, \ud544\uc694\ud558\uba74 break) \ud558\ub098\ub97c \uacf5\uc720 ---
    n_bot = len(bottom_metrics)
    axes_bot = _draw_break_scatter(
        fig, gs_inner[1], _collect_points(bottom_metrics),
        [k * metric_step for k in range(n_bot)], _metric_yticklabels(bottom_metrics),
        '/'.join(bottom_metrics),
        despine_kwargs=dict(top=False, right=False))
    for ax in axes_bot:
        ax.axvline(0, color='gray', lw=0.8, alpha=0.4, zorder=0)
        ax.set_ylim(-0.7, (n_bot - 1) * metric_step + 0.7)


# Vertical ranking scatter for the right column: metric on x, value on y.
def _draw_ranking_panel_vertical_split(fig, outer_cell, metric_dict, colors,
                                        top_metrics=('CRPSS', 'BSS', 'FSS', 'CSI'),
                                        bottom_metrics=('RMSE', 'ACC'), offset_step=0.16):
    from matplotlib.lines import Line2D
    names = list(metric_dict.keys())
    offsets = _model_offsets(names, spacing=offset_step * len(names))
    metric_step = 2.1
    gs_inner = outer_cell.subgridspec(2, 1, hspace=0.38, height_ratios=[1.0, 1.0])

    ax = fig.add_subplot(gs_inner[1])   # RMSE/ACC on top, CRPSS group below
    n_top = len(top_metrics)
    vals = [metric_dict[nm][m] for m in top_metrics for nm in names if np.isfinite(metric_dict[nm][m])]
    ylim = None
    brk = _outlier_break_bounds(vals) if vals else None
    if brk is not None:
        main_lo, main_hi = brk[0], brk[1]
        pad = (main_hi - main_lo) * 0.18 or max(abs(main_hi), 0.1) * 0.18
        ylim = (main_lo - pad, main_hi + pad)
    elif vals:
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.15 if hi > lo else max(abs(hi), 0.1) * 0.15
        ylim = (lo - pad, hi + pad)
    for k, m in enumerate(top_metrics):
        for nm in names:
            v = metric_dict[nm][m]
            if not np.isfinite(v):
                continue
            xp = k * metric_step + offsets[nm]
            c = colors.get(nm, 'gray')
            if ylim is not None and v > ylim[1]:
                ax.scatter(xp, ylim[1], s=60, marker='^', color=c, edgecolor='k', zorder=4, clip_on=False)
                ax.annotate(f'{v:.2f}', (xp, ylim[1]), fontsize=7, ha='center', va='bottom',
                            xytext=(0, 5), textcoords='offset points')
            elif ylim is not None and v < ylim[0]:
                ax.scatter(xp, ylim[0], s=60, marker='v', color=c, edgecolor='k', zorder=4, clip_on=False)
                ax.annotate(f'{v:.2f}', (xp, ylim[0]), fontsize=7, ha='center', va='top',
                            xytext=(0, -5), textcoords='offset points')
            else:
                ax.scatter(xp, v, s=55, color=c, edgecolor='k', zorder=3)
    ax.axhline(0, color='gray', lw=0.8, alpha=0.4, zorder=0)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(-0.9, (n_top - 1) * metric_step + 0.9)
    ax.set_xticks([k * metric_step for k in range(n_top)])
    ax.set_xticklabels([_metric_tick_label(m) for m in top_metrics], fontsize=11, fontweight='bold')
    ax.grid(axis='y', ls='--', alpha=0.4)
    ax.tick_params(axis='y', labelsize=9)
    sns.despine(ax=ax)
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', markerfacecolor=colors.get(nm, 'gray'),
                              markeredgecolor='k', ms=8, label=nm) for nm in names],
              fontsize=8, loc='best', framealpha=0.8)

    _draw_ranking_panel_twin_y(fig, gs_inner[0], metric_dict, list(bottom_metrics), colors,
                                left_metric='RMSE', horizontal=False)


# %% 4-A. Grid point: climatology / anomaly / dep90 series + ranking panel
# =========================================================
# 4-A. Grid point: climatology / anomaly / dep90 series + ranking panel
# =========================================================
def _is_ai_label(name):
    """True if the label is the AI model label (or AI with a day suffix such as 'AI(THU)')."""
    base = str(name).split('(')[0].strip()
    return base == 'AI' or (_FNAME_CTX.get('ai_label') is not None and base == _FNAME_CTX['ai_label'])


def plot_point_climatology(models_data, obs_data, i, j, lat, lon, save_dir):
    n_weeks = obs_data['clim_mean'].shape[0]
    x = np.arange(n_weeks)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(x, obs_data['clim_mean'][:, i, j], color=MODEL_COLORS['OBS'], lw=2.5, label='OBS mean', zorder=100)
    ax.plot(x, obs_data['thr90'][:, i, j], color=MODEL_COLORS['OBS'], lw=1.5, ls='--', label=f'OBS {PTAG}', zorder=100)
    for name, d in models_data.items():
        if _is_ai_label(name):   # AI uses the same climatology/P90 as OBS: not drawn
            continue
        c = get_model_color(name)
        ax.plot(x, d['clim_mean'][:, i, j], color=c, lw=_model_lw(name), label=f'{name} mean',
                zorder=_model_zorder(name))
        ax.plot(x, d['thr90'][:, i, j], color=c, lw=1.2, ls='--', label=f'{name} {PTAG}')
    _format_date_axis(ax, obs_data['time'], fmt='%m-%d')   # climatology is year-independent: no year
    ax.set_ylabel(f'{VAR_LABEL} ({VAR_UNIT})')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Climatology & {PTAG} threshold — {lat[i]:.2f}°N, {lon[j]:.2f}°E', fontweight='bold', fontsize=18)
    ax.legend(ncol=2, fontsize=10, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, _pfx(f'pointA_{i}_{j}_climatology.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_point_anomaly(models_data, obs_data, i, j, lat, lon, save_dir):
    n_weeks = obs_data['ano'].shape[0]
    x = np.arange(n_weeks)
    obs_ano = obs_data['ano'][:, i, j]

    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 0.7], wspace=0.15)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, obs_ano, color=MODEL_COLORS['OBS'], lw=2.5, marker='*', ms=8, label='OBS', zorder=5)
    for name, d in models_data.items():
        c = get_model_color(name)
        ens = d['ano_ens'][:, :, i, j]  # (n_weeks, n_ens)
        mean_ = np.nanmean(ens, axis=1)
        lo, hi = np.nanmin(ens, axis=1), np.nanmax(ens, axis=1)
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(x, mean_, color=c, lw=_model_lw(name), marker='o', ms=_model_ms(name),
                label=name, zorder=_model_zorder(name))
    ax.axhline(0, color='gray', lw=1, alpha=0.6)
    _format_date_axis(ax, obs_data['time'])
    ax.set_ylabel(f'{VAR_LABEL} anomaly ({VAR_UNIT})')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Anomaly Timeseries — {lat[i]:.2f}°N, {lon[j]:.2f}°E', fontweight='bold', fontsize=18)
    ax.legend(ncol=2, fontsize=11, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)

    pt = compute_point_metrics(models_data, obs_data, i, j)
    _draw_ranking_panel_twin_y(fig, gs[0, 1], pt, ['RMSE', 'ACC'], MODEL_COLORS, left_metric='RMSE')

    plt.savefig(os.path.join(save_dir, _pfx(f'pointA_{i}_{j}_anomaly_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return pt


def plot_point_dep90(models_data, obs_data, i, j, lat, lon, save_dir):
    n_weeks = obs_data['dep90'].shape[0]
    x = np.arange(n_weeks)
    obs_dep90 = obs_data['dep90'][:, i, j]

    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.], wspace=0.1)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, obs_dep90, color=MODEL_COLORS['OBS'], lw=2.5, marker='*', ms=8, label='OBS', zorder=5)
    for name, d in models_data.items():
        c = get_model_color(name)
        ens = d['dep90_ens'][:, :, i, j]
        mean_ = np.nanmean(ens, axis=1)
        lo, hi = np.nanmin(ens, axis=1), np.nanmax(ens, axis=1)
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(x, mean_, color=c, lw=_model_lw(name), marker='o', ms=_model_ms(name),
                label=name, zorder=_model_zorder(name))
    ax.axhline(0, color='gray', lw=1, alpha=0.6, label=f'{PTAG} reference')
    _format_date_axis(ax, obs_data['time'])
    ax.set_ylabel(f'{VAR_LABEL} {DEP_DESC} ({VAR_UNIT})')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {DEP_DESC}  — {lat[i]:.2f}°N, {lon[j]:.2f}°E', fontweight='bold', fontsize=18)
    ax.legend(ncol=2, fontsize=11, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)

    pt = compute_point_metrics(models_data, obs_data, i, j)
    _draw_ranking_panel(fig, gs[0, 1], pt, ['BSS', 'FSS', 'CSI', 'CRPSS'], MODEL_COLORS)

    plt.savefig(os.path.join(save_dir, _pfx(f'pointA_{i}_{j}_dep90_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return pt


# %% 4-B. Domain-wide skill maps (metric x model)
# =========================================================
# 4-B. Domain-wide skill maps (metric x model)
# =========================================================
def _suptitle_above_panels(fig, text, pad_in=0.12, **kw):
    """Place the suptitle directly above the measured panel (titles included)."""
    kw.pop('y', None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tops = []
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text():
                tops.append(inv.transform((0, t.get_window_extent(renderer).y1))[1])
        tops.append(inv.transform((0, ax.get_tightbbox(renderer).y1))[1])
    y = (max(tops) if tops else 1.0) + pad_in / fig.get_figheight()
    # Keep the measured panel positions: a later layout run (savefig after a resize or dpi change) would move the
    # panels up under the title.
    try:
        fig.set_layout_engine('none')           # matplotlib >= 3.6
    except AttributeError:
        fig.set_constrained_layout(False)       # matplotlib 3.5
    return fig.suptitle(text, y=y, va='bottom', **kw)


# Baseline subtitle of the main evaluation: small text right below the suptitle of the evaluation PNGs.
_BASELINE_SUBTITLED = set()
_SUBTITLE_SKIP = ('baseline', 'dashboard', 'check', 'eval_mask', 'extreme_week', 'trend_')   # skipped for baseline / check / annual-extreme figures


def baseline_subtitle_text():
    per = _clim_period_for('OBS', None)
    if per in (None, '', 'n/a'):
        return None
    return f'Default evaluation: observation climatology / P{PERCENTILE} baseline {per}'


def _apply_baseline_subtitle(fig):
    """Add a small subtitle below the suptitle (works with any layout engine)."""
    try:
        sup, txt = getattr(fig, '_suptitle', None), baseline_subtitle_text()
        if sup is None or not sup.get_text() or not txt or getattr(fig, '_mmc_subtitle', False):
            return False
        from matplotlib.text import Annotation
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        h0 = inv.transform((0, sup.get_window_extent(r).height))[1] - inv.transform((0, 0))[1]
        sup.set_text(sup.get_text() + '\n ')                    # blank line for the subtitle
        h1 = inv.transform((0, sup.get_window_extent(r).height))[1] - inv.transform((0, 0))[1]
        if sup.get_va() == 'top' and not getattr(sup, '_autopos', True):   # manual y with top anchor: grows downward, so shift up
            sup.set_y(sup.get_position()[1] + (h1 - h0))
        ann = Annotation(txt, xy=(0.5, 0.0), xycoords=sup, xytext=(0, 2), textcoords='offset points',
                         ha='center', va='bottom', fontsize=12, color='dimgray', annotation_clip=False)
        fig.add_artist(ann)
        fig._mmc_subtitle = True
        try:
            _eng = fig.get_layout_engine()
            managed = _eng is not None and 'Constrained' in type(_eng).__name__
        except AttributeError:                      # older matplotlib
            managed = bool(fig.get_constrained_layout())
        if not managed:     # not constrained layout: raise the title if the subtitle overlaps the top panel
            sup._autopos = False
            fig.canvas.draw()
            tops = [ax.get_tightbbox(r).y1 for ax in fig.axes if ax.get_visible() and ax.get_tightbbox(r) is not None]
            if tops:
                need = max(tops) + 4 * fig.dpi / 72.0 - ann.get_window_extent(r).y0   # 4 pt margin
                if need > 0:
                    sup.set_y(sup.get_position()[1] + inv.transform((0, need))[1] - inv.transform((0, 0))[1])
        return True
    except Exception:
        return False


import matplotlib.figure as _mfig
_orig_fig_savefig = _mfig.Figure.savefig


# PNG dpi policy: maps (where resolution matters) use PNG_DPI_HIGH; tables, time series and heatmaps use PNG_DPI_LOW
# from the start to keep the PDF small.
PNG_DPI_HIGH = globals().get('PNG_DPI_HIGH', 220)
PNG_DPI_LOW = globals().get('PNG_DPI_LOW', 130)
PNG_HIGH_RES_KEYS = globals().get('PNG_HIGH_RES_KEYS', (
    'skill_map_', '_panel.png', 'extreme_week_', 'obs_extreme_vs_climatology', 'trend_map_'))
PNG_LOW_RES_KEYS = globals().get('PNG_LOW_RES_KEYS', (
    'performance_comparison_table', 'baseline_event_rate_table', 'radar_pooled', 'weekly_metrics_', 'rank_histogram',
    'spread_vs_rmse', 'fss_vs_neighborhood', 'ranking_summary', 'baseline_sensitivity', 'pointa_', 'trend_point',
    'trend_domain'))


def _png_dpi_for(base):
    """File name (lowercase) -> PNG dpi by policy, or None."""
    if any(k in base for k in PNG_HIGH_RES_KEYS):
        return PNG_DPI_HIGH
    if any(k in base for k in PNG_LOW_RES_KEYS):
        return PNG_DPI_LOW
    return None


def _savefig_with_baseline_subtitle(self, fname, *args, **kwargs):
    try:
        if isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith('.png'):
            _d = _png_dpi_for(os.path.basename(str(fname)).lower())
            if _d is not None:
                kwargs['dpi'] = _d
    except Exception:
        pass
    try:
        if isinstance(fname, (str, os.PathLike)):
            base = os.path.basename(str(fname))
            low = base.lower()
            if low.endswith('.png') and not any(k in low for k in _SUBTITLE_SKIP):
                if _apply_baseline_subtitle(self):
                    _BASELINE_SUBTITLED.add(base)
    except Exception:
        pass
    return _orig_fig_savefig(self, fname, *args, **kwargs)


_mfig.Figure.savefig = _savefig_with_baseline_subtitle


def slide_baseline_subtitle(title, filenames):
    """Subtitle under slide titles (PDF/PPTX); skipped for figures that already carry it or deal with the baseline."""
    txt = baseline_subtitle_text()
    if not txt or 'Baseline-Period Sensitivity' in str(title) or 'Example: Point' in str(title) or 'Baseline Period &' in str(title):
        return None
    names = [os.path.basename(f) for f in filenames]
    if any('extreme_week' in n.lower() or 'trend_' in n.lower() for n in names):   # no subtitle on annual-extreme / trend slides
        return None
    return None if names and all(n in _BASELINE_SUBTITLED for n in names) else txt


def _skill_map_scale(m, finite):
    """Color scale of one skill map (metric m) from the range where values exist."""
    finite = np.asarray(finite)
    if finite.size == 0:
        return _cmap_with_land_gray(SNS_CMAP_ACC_CRPSS), mcolors.Normalize(-1, 1), 'neither'
    if m == 'RMSE':
        # Use the 1-99 percentile range regardless of units (a fixed upper bound fits neither degC nor mm/week).
        lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
        vmin, vmax = float(np.nanpercentile(finite, 1)), float(np.nanpercentile(finite, 99))
        if vmax - vmin < 1e-9:
            vmin, vmax = lo, hi
            if vmax - vmin < 1e-9:
                vmin, vmax = vmin - 1e-3, vmax + 1e-3
        ext_lo, ext_hi = vmin > lo + 1e-12, vmax < hi - 1e-12
        extend = {(False, False): 'neither', (True, False): 'min', (False, True): 'max', (True, True): 'both'}[(ext_lo, ext_hi)]
        return (_cmap_with_land_gray(SNS_SEQUENTIAL_CMAP), mcolors.Normalize(vmin, vmax), extend)
    base = SNS_CMAP_BSS_CSI if m in ('BSS', 'FSS', 'CSI') else SNS_CMAP_ACC_CRPSS
    lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    p_lo, p_hi = (float(np.nanpercentile(finite, 1)), float(np.nanpercentile(finite, 99)))
    ext_lo, ext_hi = p_lo > lo + 1e-12, p_hi < hi - 1e-12
    extend = {(False, False): 'neither', (True, False): 'min', (False, True): 'max', (True, True): 'both'}[(ext_lo, ext_hi)]
    vmin, vmax = p_lo, p_hi
    if vmax - vmin < 1e-9:
        vmin, vmax = vmin - 1e-3, vmax + 1e-3
    if vmin >= 0:                      # no negatives -> positive half only
        half = mcolors.ListedColormap(base(np.linspace(0.5, 1.0, 256)))
        return _cmap_with_land_gray(half), mcolors.Normalize(vmin, vmax), extend
    if vmax <= 0:                      # all negative -> negative half only
        half = mcolors.ListedColormap(base(np.linspace(0.0, 0.5, 256)))
        return _cmap_with_land_gray(half), mcolors.Normalize(vmin, vmax), extend
    return _cmap_with_land_gray(base), mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax), extend


def _map_title_with_mean(nm, arr, mask=None, lat=None):
    """Skill-map panel title: 'model (common-grid mean)'."""
    v = _masked_map_mean(arr, mask, lat)
    return f'{nm}  ({v:.3f})' if np.isfinite(v) else nm


def plot_skill_maps(skill_maps, lat, lon, n_weeks, save_dir, title_suffix='', mask=None):
    # title_suffix lets the combined (ALL) skill maps reuse this function.
    model_names = list(next(iter(skill_maps.values())).keys())
    for m in METRIC_LIST:
        n_models = len(model_names)
        fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 5),
                                  subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
        axes = np.atleast_1d(axes)
        all_vals = np.concatenate([skill_maps[m][nm].ravel() for nm in model_names])
        finite = all_vals[np.isfinite(all_vals)]
        cmap, norm, extend = _skill_map_scale(m, finite)
        im = None
        for ax, nm in zip(axes, model_names):
            im = ax.pcolormesh(lon, lat, skill_maps[m][nm], cmap=cmap, norm=norm,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.set_title(_map_title_with_mean(nm, skill_maps[m][nm], mask, lat), fontweight='bold',
                         color=get_model_color(nm), fontsize=17)
        # One long horizontal colorbar below all panels (shared vmin/vmax/cmap).
        cbar = fig.colorbar(im, ax=axes.tolist(), orientation='horizontal', fraction=0.06, pad=0.03,
                            aspect=45, extend=extend)
        cbar.set_label('(panel title value = mean over common grid)', fontsize=11)
        _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {METRIC_DISPLAY_NAMES.get(m, m)} Skill Map ({n_weeks}-week common sample){title_suffix}',
                     fontsize=22, fontweight='bold', y=1.06)
        plt.savefig(os.path.join(save_dir, _pfx(f'skill_map_{m}.png')), dpi=220, bbox_inches='tight')
        plt.close(fig)


SKILL_MAP_GROUPS = globals().get('SKILL_MAP_GROUPS', [
    ('deterministic', 'Deterministic', ['RMSE', 'ACC', 'CSI']),
    ('probabilistic', 'Probabilistic', ['CRPSS', 'BSS', 'FSS']),
])


def plot_skill_map_groups(columns, save_dir, n_weeks=None, title_suffix=''):
    """One figure per metric group: rows = metrics (label left, colorbar right), columns = models (name on top),
    common-grid mean in each panel. Same colors and values as the single-metric skill maps; used by the report slides.
    columns: [(name, lat, lon, {metric: 2-D map}, mask or None), ...]"""
    n = len(columns)
    if n == 0:
        return
    for key, label, metrics in SKILL_MAP_GROUPS:
        metrics = [m for m in metrics if all(m in col[3] for col in columns)]
        if not metrics:
            continue
        nr = len(metrics)
        fig, axes = plt.subplots(nr, n, figsize=(3.3 * n + 1.4, 3.15 * nr + 0.4),
                                 subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True, squeeze=False)
        pads = dict(w_pad=0.02, h_pad=0.03, wspace=0.01, hspace=0.02)
        if hasattr(fig, 'get_layout_engine') and fig.get_layout_engine() is not None:
            fig.get_layout_engine().set(**pads)
        else:                                                  # matplotlib < 3.6
            fig.set_constrained_layout_pads(**pads)
        for r, m in enumerate(metrics):
            vals = np.concatenate([np.asarray(col[3][m]).ravel() for col in columns])
            cmap, norm, extend = _skill_map_scale(m, vals[np.isfinite(vals)])
            im = None
            for c, (nm, lat, lon, maps, mask) in enumerate(columns):
                ax = axes[r, c]
                im = ax.pcolormesh(lon, lat, maps[m], cmap=cmap, norm=norm,
                                   shading='auto', transform=ccrs.PlateCarree())
                ax.coastlines(linewidth=0.7)
                v = _masked_map_mean(maps[m], mask, lat)
                if np.isfinite(v):
                    ax.text(0.03, 0.97, f'{v:.3f}', transform=ax.transAxes, ha='left', va='top', fontsize=14,
                            fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
                if r == 0:
                    ax.set_title(nm, fontweight='bold', color=get_model_color(nm), fontsize=18)
            arrow = '↑' if HIGHER_IS_BETTER.get(m, True) else '↓'
            axes[r, 0].text(-0.06, 0.5, f'{METRIC_DISPLAY_NAMES.get(m, m)} {arrow}', transform=axes[r, 0].transAxes,
                            rotation=90, ha='right', va='center', fontsize=17, fontweight='bold')
            cb = fig.colorbar(im, ax=axes[r, :].tolist(), orientation='vertical', fraction=0.025, pad=0.01,
                              aspect=14, extend=extend)
            cb.ax.tick_params(labelsize=12)
        sample = f'{n_weeks}-week common sample; ' if n_weeks else ''
        _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {label} Skill Maps '
                                    f'({sample}number = mean over common grid){title_suffix}',
                               fontsize=20, fontweight='bold')
        plt.savefig(os.path.join(save_dir, _pfx(f'skill_map_group_{key}.png')), dpi=220, bbox_inches='tight')
        plt.close(fig)


# %% 4-B-2. Annual extreme-week frequency / intensity maps (OBS vs models)
# =========================================================
# 4-B-2. Annual extreme-week frequency / intensity maps (OBS vs models)
# frequency: number of weeks with dep90 > 0; mean / max intensity: mean / max dep90 over the exceeding weeks
# (NaN where a grid point never exceeds).
# =========================================================
def _extreme_week_stats(dep90_3d):
    """Per-grid extreme-week statistics from dep90_3d (n_weeks, ny, nx; departure from P90, > 0 = exceedance)."""
    dep90_3d = np.asarray(dep90_3d)
    finite = np.isfinite(dep90_3d)
    any_finite = finite.any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        is_evt = np.where(finite, (dep90_3d > 0).astype(float), np.nan)
        frequency = np.where(any_finite, np.nansum(is_evt, axis=0), np.nan)

        evt_vals = np.where(finite & (dep90_3d > 0), dep90_3d, np.nan)
        has_evt = np.isfinite(evt_vals).any(axis=0)
        mean_intensity = np.where(has_evt, np.nanmean(evt_vals, axis=0), np.nan)
        max_intensity = np.where(has_evt, np.nanmax(evt_vals, axis=0), np.nan)
    return frequency, mean_intensity, max_intensity


def _extreme_week_stats_members(dep90_ens):
    """Like _extreme_week_stats, treating each ensemble member as an independent forecast and averaging over members."""
    ens = np.asarray(dep90_ens)
    finite = np.isfinite(ens)                                   # (w, e, y, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        any_finite = finite.any(axis=(0, 1))
        evt = finite & (ens > 0)
        freq_m = evt.sum(axis=0).astype(float)                  # (e, y, x) exceeding weeks per member
        valid_m = finite.any(axis=0)                            # (e, y, x)
        frequency = np.where(any_finite, np.nanmean(np.where(valid_m, freq_m, np.nan), axis=0), np.nan)
        vals = np.where(evt, ens, np.nan)
        mean_m = np.where(evt.any(axis=0), np.nanmean(vals, axis=0), np.nan)    # (e, y, x)
        max_m = np.where(evt.any(axis=0), np.nanmax(vals, axis=0), np.nan)
        has = np.isfinite(mean_m).any(axis=0)
        mean_intensity = np.where(has, np.nanmean(mean_m, axis=0), np.nan)
        max_intensity = np.where(has, np.nanmean(max_m, axis=0), np.nan)
    return frequency, mean_intensity, max_intensity


def _extreme_basis_tag(basis):
    return 'all ensembles' if basis == 'member' else 'ensemble mean'


def _extreme_fname(basis, key):
    """File name (no extension) of the annual extreme-statistics figure; the member basis gets extreme_week_member_*."""
    base = {'frequency': 'extreme_week_frequency', 'mean_intensity': 'extreme_week_mean_intensity',
            'max_intensity': 'extreme_week_max_intensity'}[key]
    if basis == 'member':
        base = base.replace('extreme_week_', 'extreme_week_member_')
    return f'{base}_p{PERCENTILE}'


def compute_extreme_week_maps(models_data, obs_data, basis='mean'):
    """Per-grid annual extreme-week frequency / mean intensity / max intensity for OBS and each model."""
    n_weeks = _n_eval_weeks(obs_data)
    freq_obs, mean_obs, max_obs = _extreme_week_stats(obs_data['dep90'])
    extreme_maps = {'frequency': {'OBS': freq_obs},
                     'mean_intensity': {'OBS': mean_obs},
                     'max_intensity': {'OBS': max_obs}}
    for nm, d in models_data.items():
        if basis == 'member':
            freq, mean_i, max_i = _extreme_week_stats_members(d['dep90_ens'])
        else:
            dep90_ens_mean = np.nanmean(d['dep90_ens'], axis=1)  # (n_weeks, ny, nx)
            freq, mean_i, max_i = _extreme_week_stats(dep90_ens_mean)
        extreme_maps['frequency'][nm] = freq
        extreme_maps['mean_intensity'][nm] = mean_i
        extreme_maps['max_intensity'][nm] = max_i
    return extreme_maps, n_weeks


def plot_extreme_week_maps(models_data, obs_data, lat, lon, save_dir, title_suffix=''):
    """Plot both the ensemble-mean basis and the member basis; returns the ensemble-mean results."""
    out = None
    for basis in ('member', 'mean'):
        r = _plot_extreme_week_maps_basis(models_data, obs_data, lat, lon, save_dir, title_suffix, basis)
        out = r if basis == 'mean' else out
    return out


def _plot_extreme_week_maps_basis(models_data, obs_data, lat, lon, save_dir, title_suffix='', basis='mean'):
    """Draw compute_extreme_week_maps results as three map figures (OBS + models)."""
    extreme_maps, n_weeks = compute_extreme_week_maps(models_data, obs_data, basis=basis)
    panel_names = ['OBS'] + list(models_data.keys())
    n_panels = len(panel_names)
    tag = _extreme_basis_tag(basis)

    # File names carry the extreme threshold (e.g. P90).
    specs = [
        ('frequency', _extreme_fname(basis, 'frequency'),
         f'Annual Extreme Week Frequency ({tag}, {EVT}, out of {n_weeks} weeks)', '{x:.0f}' if basis != 'member' else None),
        ('mean_intensity', _extreme_fname(basis, 'mean_intensity'),
         f'Annual Mean Extreme-Week Intensity ({tag}, distance beyond {PTAG})', None),
        ('max_intensity', _extreme_fname(basis, 'max_intensity'),
         f'Annual Max Extreme-Week Intensity ({tag}, distance beyond {PTAG})', None),
    ]
    cmap = _cmap_with_land_gray(SNS_STATS_CMAP)  # plain sequential scale (0 to max); mako_r for prec

    for key, fname, title, cbar_fmt in specs:
        vals_by_panel = extreme_maps[key]
        all_vals = np.concatenate([vals_by_panel[nm].ravel() for nm in panel_names])
        finite = all_vals[np.isfinite(all_vals)]
        vmin = 0.0
        vmax = np.nanmax(finite) if finite.size else 1.0

        fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 5),
                                  subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
        axes = np.atleast_1d(axes)
        im = None
        for ax, nm in zip(axes, panel_names):
            im = ax.pcolormesh(lon, lat, vals_by_panel[nm], cmap=cmap, vmin=vmin, vmax=vmax,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.set_title(nm, fontweight='bold', color=get_model_color(nm), fontsize=18)
        cbar = fig.colorbar(im, ax=axes.tolist(), orientation='horizontal', fraction=0.06, pad=0.03, aspect=45)
        if cbar_fmt:
            cbar.ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter(cbar_fmt))
        _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {title}{title_suffix}',
                     fontsize=20, fontweight='bold', y=1.06)
        plt.savefig(os.path.join(save_dir, _pfx(f'{fname}.png')), dpi=220, bbox_inches='tight')
        plt.close(fig)

    return extreme_maps, n_weeks


def plot_obs_extreme_vs_climatology(obs_data, lat, lon, save_dir, title_suffix=''):
    try:
        return _plot_obs_extreme_vs_climatology(obs_data, lat, lon, save_dir, title_suffix)
    except Exception as e:
        import traceback
        print(f"  [error] error while drawing OBS extreme vs climatology: {type(e).__name__}: {e}")
        traceback.print_exc()
        plt.close('all')
        return None


def _plot_obs_extreme_vs_climatology(obs_data, lat, lon, save_dir, title_suffix=''):
    """3x3 figure comparing the target year's extreme-week statistics (frequency, mean, max intensity) with the OBS climatology."""
    rows = [
        ('Frequency', 'ext_count', 'ext_count_clm', 'ext_count_yr', 'weeks', '{:.1f}'),
        ('Mean intensity', 'ext_meanint', 'ext_meanint_clm', 'ext_meanint_yr', VAR_UNIT, '{:.2f}'),
        ('Max intensity', 'ext_maxint', 'ext_maxint_clm', 'ext_maxint_yr', VAR_UNIT, '{:.2f}'),
    ]
    rows = [rw for rw in rows if obs_data.get(rw[1]) is not None and obs_data.get(rw[2]) is not None]
    if not rows:
        print(f"  [info] OBS data have no extreme statistics versus climatology (ext_*); skipping 'OBS extreme vs climatology'. "
              f"(obs_data keys: {sorted(k for k in obs_data if k.startswith('ext_'))})")
        return None
    print(f"  [ok] drawing OBS extreme vs climatology ({len(rows)} rows: {[rw[0] for rw in rows]}, saving to {save_dir})")
    seq = _cmap_with_land_gray(SNS_STATS_CMAP)
    div = _cmap_with_land_gray(SNS_DIVERGING_CMAP)
    n_yr = obs_data['ext_count_yr'].shape[0] if obs_data.get('ext_count_yr') is not None else None
    fig, axes = plt.subplots(len(rows), 3, figsize=(15.5, 4.5 * len(rows)), subplot_kw={'projection': ccrs.PlateCarree()},
                              constrained_layout=True, squeeze=False)
    LON, LAT = np.meshgrid(lon, lat)
    for r, (rname, k_cur, k_clm, k_yr, unit, fmt) in enumerate(rows):
        cur = np.asarray(obs_data[k_cur])[0]
        clm = np.asarray(obs_data[k_clm])[0]
        diff = cur - clm
        yr = obs_data.get(k_yr)
        finite = np.concatenate([cur[np.isfinite(cur)], clm[np.isfinite(clm)]])
        vmax = float(np.nanmax(finite)) if finite.size else 1.0
        dmax = float(np.nanpercentile(np.abs(diff[np.isfinite(diff)]), 98)) if np.isfinite(diff).any() else 1.0
        dmax = dmax if dmax > 0 else 1.0
        m_cur, m_clm = _masked_map_mean(cur, None, lat), _masked_map_mean(clm, None, lat)
        stat = f'Δ {m_cur - m_clm:+.2f}'
        if yr is not None and yr.shape[0] > 1:
            ymean = np.array([_masked_map_mean(yr[i], None, lat) for i in range(yr.shape[0])])
            sd = np.nanstd(ymean, ddof=1)
            z = (m_cur - np.nanmean(ymean)) / sd if sd > 0 else np.nan
            pct = 100.0 * np.mean(ymean <= m_cur)
            stat += f'  |  z {z:+.1f}  |  pct {pct:.0f}%'
        ims = []
        for c, (arr, cm, vlo, vhi) in enumerate([(clm, seq, 0.0, vmax), (cur, seq, 0.0, vmax), (diff, div, -dmax, dmax)]):
            ax = axes[r, c]
            im = ax.pcolormesh(lon, lat, arr, cmap=cm, vmin=vlo, vmax=vhi, shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            ims.append(im)
            mean_txt = {0: m_clm, 1: m_cur}.get(c)
            txt = (f'mean {fmt.format(mean_txt)} {unit}' if mean_txt is not None else stat)
            ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=11, va='top',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85), zorder=6)
            if c == 0:
                ax.text(-0.12, 0.5, rname, transform=ax.transAxes, rotation=90, va='center', ha='center',
                        fontweight='bold', fontsize=17)
        if yr is not None and yr.shape[0] > 1:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                lo, hi = np.nanpercentile(yr, 10, axis=0), np.nanpercentile(yr, 90, axis=0)
            out = np.isfinite(cur) & np.isfinite(lo) & ((cur > hi) | (cur < lo))
            axes[r, 2].scatter(LON[out], LAT[out], s=7, c='k', marker='.', transform=ccrs.PlateCarree(), zorder=5)
        fig.colorbar(ims[0], ax=[axes[r, 0], axes[r, 1]], orientation='horizontal', fraction=0.07, pad=0.04, aspect=40,
                     label=unit)
        fig.colorbar(ims[2], ax=axes[r, 2], orientation='horizontal', fraction=0.07, pad=0.04, aspect=20, label=unit)
    clm_lab = f'Climatology ({n_yr}-yr mean)' if n_yr else 'Climatology'
    for c, t in enumerate([clm_lab, f'{TARGET_YEAR}', f'Departure ({TARGET_YEAR} − climatology)']):
        axes[0, c].set_title(t, fontweight='bold', fontsize=17)
    _suptitle_above_panels(fig, f'[{VAR_LABEL} {LEAD_WEEK_LABEL}] OBS Extreme Weeks ({EVT}) vs Climatology — '
                                f'dots: outside 10–90% of baseline years{title_suffix}',
                           fontsize=19, fontweight='bold', y=1.04)
    out_path = os.path.join(save_dir, _pfx(f'obs_extreme_vs_climatology_p{PERCENTILE}.png'))
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f"  [ok] saved: {out_path}")
    return out_path


# %% 4-C. Week N x M panel (loaded models + OBS) with ranking panel
# =========================================================
# 4-C. Week N x M panel (loaded models + OBS) with ranking panel
# =========================================================
def _safe_event_prob(arr):
    """Probability of exceeding P90 (0-1) from (n_ens, ny, nx) ensembles or (ny, nx) single values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        evt = np.where(np.isfinite(arr), arr > 0, np.nan)
        return np.nanmean(evt, axis=0) if evt.ndim == 3 else evt


def plot_week_panel(models_data, obs_data, week_idx, lat, lon, save_dir, out_name=None, mask=None):
    # out_name: lets config.EXTRA_WEEK_DATES panels use their own file name.
    names = ['OBS'] + list(models_data.keys())  # OBS leftmost
    n_cols = len(names)

    ano_maps = {nm: np.nanmean(models_data[nm]['ano_ens'][week_idx], axis=0) for nm in models_data}
    ano_maps['OBS'] = obs_data['ano'][week_idx]
    dep_maps = {nm: np.nanmean(models_data[nm]['dep90_ens'][week_idx], axis=0) for nm in models_data}
    dep_maps['OBS'] = obs_data['dep90'][week_idx]
    # The OBS row (P > P90 / event) shares the model colormap (YlOrRd, 0-1); one colorbar per row.
    prob_maps = {nm: _safe_event_prob(models_data[nm]['dep90_ens'][week_idx]) for nm in models_data}
    prob_maps['OBS'] = _safe_event_prob(obs_data['dep90'][week_idx])

    vmax_ano = np.nanmax([np.nanmax(np.abs(v)) for v in ano_maps.values()]) or 1.0
    vmax_dep = np.nanmax([np.nanmax(np.abs(v)) for v in dep_maps.values()]) or 1.0

    # The row-2 colorbar is placed so that it does not overlap the ranking panel (row 4, twiny top axis).
    fig = plt.figure(figsize=(2.5 * n_cols + 1.0 + 5.2, 10.6))
    gs = fig.add_gridspec(3, n_cols + 2, height_ratios=[1, 1, 1],
                          width_ratios=[1.0] * n_cols + [0.35, 2.1], wspace=0.01, hspace=0.15)

    row_labels = ['Anomaly\n(ens. mean)', f'{DEP_SHORT} (ens. mean)', f'P({EVT}) /\nOBS event']
    row_axes = [[], [], []]
    row_ims = [None, None, None]
    cmap_ano = _cmap_with_land_gray(SNS_DIVERGING_CMAP)
    cmap_dep = _cmap_with_land_gray(SNS_DIVERGING_CMAP2)
    # prec only: row 3 (model probability + OBS event) uses mako_r; other variables use SNS_PROB_CMAP.
    cmap_prob = _cmap_with_land_gray(sns.color_palette('mako_r', as_cmap=True) if TARGET_VAR == 'prec' else SNS_PROB_CMAP)

    for col, nm in enumerate(names):
        title_color = get_model_color(nm)

        ax0 = fig.add_subplot(gs[0, col], projection=ccrs.PlateCarree())
        im0 = ax0.pcolormesh(lon, lat, ano_maps[nm], cmap=cmap_ano, vmin=-vmax_ano, vmax=vmax_ano,
                              shading='auto', transform=ccrs.PlateCarree())
        ax0.coastlines()
        ax0.set_title(nm, fontweight='bold', color=title_color, fontsize=18)
        row_axes[0].append(ax0); row_ims[0] = im0

        ax1 = fig.add_subplot(gs[1, col], projection=ccrs.PlateCarree())
        im1 = ax1.pcolormesh(lon, lat, dep_maps[nm], cmap=cmap_dep, vmin=-vmax_dep, vmax=vmax_dep,
                              shading='auto', transform=ccrs.PlateCarree())
        ax1.coastlines()
        row_axes[1].append(ax1); row_ims[1] = im1

        ax2 = fig.add_subplot(gs[2, col], projection=ccrs.PlateCarree())
        im2 = ax2.pcolormesh(lon, lat, prob_maps[nm], cmap=cmap_prob, vmin=0, vmax=1,
                              shading='auto', transform=ccrs.PlateCarree())
        ax2.coastlines()
        row_axes[2].append(ax2); row_ims[2] = im2

        if col == 0:
            for row, ax in enumerate([ax0, ax1, ax2]):
                ax.text(-0.1, 0.5, row_labels[row], transform=ax.transAxes,
                        rotation=90, va='center', ha='center', fontweight='bold', fontsize=15)

    # One horizontal colorbar per row, shared by all columns.
    for row in range(3):
        fig.colorbar(row_ims[row], ax=row_axes[row], orientation='horizontal',
                     fraction=0.05, pad=0.05, aspect=40)

    # The ranking panel is about three panels wide.
    rank_width = min(n_cols, max(3, n_cols // 2))
    wk_metrics = compute_week_spatial_metrics(models_data, obs_data, week_idx, mask=mask)
    _draw_ranking_panel_vertical_split(fig, gs[:, n_cols + 1], wk_metrics, MODEL_COLORS)

    # Keep the title short: 'Model Comparison -' and 'the week beginning ...' on separate lines.
    week_date = obs_data['time'][week_idx]
    _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Model Comparison\n'
                 f'the week beginning on {week_date.strftime("%Y-%m-%d")}',
                 fontsize=20, fontweight='bold', y=.97)
    out_name = out_name or f'week{week_idx + 1:02d}_panel.png'
    plt.savefig(os.path.join(save_dir, _pfx(out_name)), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return wk_metrics


def compute_all_weekly_metrics(models_data, obs_data, mask=None):
    """Precompute the five weekly metrics for all common weeks and models."""
    n_weeks = obs_data['ano'].shape[0]
    weekly = {m: {nm: np.full(n_weeks, np.nan) for nm in models_data} for m in METRIC_LIST}
    for w in range(n_weeks):
        wk = compute_week_spatial_metrics(models_data, obs_data, w, mask=mask)
        for nm, vals in wk.items():
            for m in METRIC_LIST:
                weekly[m][nm][w] = vals[m]
    return weekly


# %% 4-D. Weekly metric time series (spatially pooled) + pooled ranking
# =========================================================
# 4-D. Weekly metric time series (spatially pooled) + pooled ranking
# =========================================================
def _draw_small_scatter_col(fig, cell, names, values, offsets, title, colors=None):
    """Draw one narrow scatter column (Pooled, Weekly Mean, ...) beside a metrics time-series figure."""
    colors = colors or {}
    ax = fig.add_subplot(cell)
    for nm in names:
        v = values.get(nm, np.nan)
        if np.isfinite(v):
            # Small x offset per model so that similar values do not overlap.
            ax.scatter(offsets.get(nm, 0.0), v, s=80, color=colors.get(nm, get_model_color(nm)),
                       edgecolor='k', zorder=3)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([0])
    ax.set_xticklabels([''])  # tick at the center (0) with empty label; the title replaces it
    ax.set_title(title, fontsize=9)
    ax.grid(axis='y', ls='--', alpha=0.4)
    sns.despine(ax=ax)
    return ax


def plot_weekly_metrics_timeseries(weekly, models_data, obs_data, save_dir, mask=None):
    n_weeks = obs_data['ano'].shape[0]
    pooled = compute_pooled_domain_metrics(models_data, obs_data, mask=mask)
    # 'Pooled' (recomputed on all weeks x grid points) and 'Weekly Mean' columns.
    weekly_mean = {nm: {m: np.nanmean(weekly[m][nm]) for m in METRIC_LIST} for nm in models_data}
    col_offsets = _model_offsets(list(models_data.keys()), spacing=0.5)  # for the narrow right scatter column (wider spacing)

    x = np.arange(n_weeks)
    fig = plt.figure(figsize=(14.8, 2.8 * len(METRIC_LIST)))
    gs = fig.add_gridspec(len(METRIC_LIST), 3, width_ratios=[5, 0.3, 0.3], hspace=0.12, wspace=0.12)
    for row, m in enumerate(METRIC_LIST):
        # A single outlying week value gets its own broken axis.
        series_list = [(weekly[m][nm], get_model_color(nm), _model_lw(nm), 'o', _model_ms(nm),
                         nm, _model_zorder(nm)) for nm in models_data]
        axes_row, ax_bottom = _draw_break_timeseries(
            fig, gs[row, 0], x, series_list, METRIC_DISPLAY_NAMES.get(m, m),
            axhline_zero=(m in ('BSS', 'CRPSS')))
        if row == 0:
            axes_row[0].legend(ncol=2, fontsize=10, loc='best')
        if row == len(METRIC_LIST) - 1:
            _format_date_axis(ax_bottom, obs_data['time'])
        else:
            ax_bottom.set_xticks(np.arange(0, n_weeks, 4))
            ax_bottom.set_xticklabels([])

        _draw_small_scatter_col(fig, gs[row, 1], list(models_data.keys()),
                                 {nm: weekly_mean[nm][m] for nm in models_data}, col_offsets, 'W. Mean')
        _draw_small_scatter_col(fig, gs[row, 2], list(models_data.keys()),
                                 {nm: pooled[nm][m] for nm in models_data}, col_offsets, 'Pooled')

    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Domain-pooled Skill Metrics ({_n_eval_weeks(obs_data)}-week common sample)', fontsize=22, fontweight='bold', y=0.93)
    plt.savefig(os.path.join(save_dir, _pfx('weekly_metrics_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return pooled


# %% 4-D-2. Weekly metric heatmaps (metric rows, week x model)
# =========================================================
# 4-D-2. Weekly metric heatmaps (metric rows, week x model)
# =========================================================
def plot_weekly_metrics_heatmap(weekly, model_names, obs_data, save_dir, out_name=None, title_suffix=''):
    """Heatmap per metric: model x week matrix of the weekly 1D series."""
    n_weeks = obs_data['ano'].shape[0]
    n_models = len(model_names)

    fig, axes = plt.subplots(len(METRIC_LIST), 1, figsize=(13, 2. * len(METRIC_LIST)),
                              sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    for row, m in enumerate(METRIC_LIST):
        ax = axes[row]
        mat = np.array([weekly[m][nm] for nm in model_names])  # (n_models, n_weeks)
        finite = mat[np.isfinite(mat)]
        if m == 'RMSE':
            cmap = _cmap_with_land_gray(SNS_SEQUENTIAL_CMAP)
            vmin, vmax = 0, (np.nanmax(finite) if finite.size else 1.0)
        else:
            vmax = np.nanmax(np.abs(finite)) if finite.size else 1.0
            cmap_obj = SNS_CMAP_BSS_CSI if m in ('BSS', 'FSS', 'CSI') else SNS_CMAP_ACC_CRPSS
            cmap = _cmap_with_land_gray(cmap_obj)
            vmin, vmax = -vmax, vmax

        # shading='nearest' with integer coordinates centers cells on integer indices, matching the date ticks;
        # thin white cell edges give the heatmap look.
        im = ax.pcolormesh(np.arange(n_weeks), np.arange(n_models), mat,
                            cmap=cmap, vmin=vmin, vmax=vmax, shading='nearest',
                            edgecolors='white', linewidth=0.6)
        ax.set_yticks(np.arange(n_models))
        ax.set_yticklabels(model_names, fontsize=13, fontweight='bold')
        for tick, nm in zip(ax.get_yticklabels(), model_names):
            tick.set_color(get_model_color(nm))
        _lbl = _metric_tick_label(m, arrow=False)
        ax.set_ylabel(_lbl, fontweight='bold', fontsize=18 if '\n' not in _lbl else 14)
        cbar = fig.colorbar(im, ax=ax, fraction=0.2, pad=0.01)
        cbar.ax.tick_params(labelsize=8)

    _format_date_axis(axes[-1], obs_data['time'])
    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Weekly Skill Heatmap (model × week){title_suffix}',
                 fontsize=22, fontweight='bold')
    plt.savefig(os.path.join(save_dir, _pfx(out_name or 'weekly_metrics_heatmap.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


# %% 4-D-3. Pooled metrics: radar charts
# =========================================================
# 4-D-3. Pooled metrics: radar charts
# =========================================================
RADAR_INNER_HOLE_FRAC = 0.4


def _masked_map_mean(arr, mask=None, lat=None):
    """Spatial mean of a (ny, nx) map, restricted to the common mask if given."""
    a = np.asarray(arr, dtype=float)
    w = None
    if lat is not None and LAT_WEIGHTED and len(lat) == a.shape[0]:
        w = np.repeat(np.cos(np.deg2rad(np.asarray(lat, dtype=float)))[:, None], a.shape[1], axis=1)
    if mask is not None and mask.shape == a.shape:
        a = a[mask]
        w = None if w is None else w[mask]
    ok = np.isfinite(a)
    if not ok.any():
        return np.nan
    if w is None:
        return float(np.nanmean(a))
    return float(np.sum(a[ok] * w[ok]) / np.sum(w[ok]))


def _grid_mean_metrics(skill_maps, model_names, mask=None, lat=None):
    """Grid-averaged skill maps per model."""
    return {nm: {m: _masked_map_mean(skill_maps[m][nm], mask, lat) for m in METRIC_LIST} for nm in model_names}


def _weekly_mean_metrics(weekly, model_names):
    """Simple per-model mean of the weekly metrics."""
    return {nm: {m: float(np.nanmean(weekly[m][nm])) for m in METRIC_LIST} for nm in model_names}


def _merge_mean_across_groups(group_results, key):
    """Merge res[key] (weekly or skill maps) of the day-group results."""
    out = {}
    for res in group_results.values():
        src = res[key]
        model_names = list(src[METRIC_LIST[0]].keys())
        for nm in model_names:
            gmask = res.get('mask') if key == 'skill_maps' else None   # common-grid mean
            out[nm] = {m: (_masked_map_mean(src[m][nm], gmask, res.get('lat')) if key == 'skill_maps'
                           else float(np.nanmean(src[m][nm]))) for m in METRIC_LIST}
    return out


def _draw_radar_subplot(ax, metric_dict, model_names, title, show_legend=False):
    """Draw one radar chart on the given polar axes."""
    metrics = METRIC_LIST  # ['RMSE', 'ACC', 'CRPSS', 'BSS', 'FSS', 'CSI']
    n_metrics = len(metrics)

    norm = {nm: [] for nm in model_names}
    for m in metrics:
        vals = np.array([metric_dict.get(nm, {}).get(m, np.nan) for nm in model_names], dtype=float)
        if not HIGHER_IS_BETTER[m]:  # RMSE: lower is better -> flip the sign so that higher is better
            vals = -vals
        finite = vals[np.isfinite(vals)]
        if finite.size == 0 or np.nanmax(finite) == np.nanmin(finite):
            scaled = np.full_like(vals, 0.5)  # all values equal (or NaN): cannot rank, fix at the center
        else:
            vmin, vmax = np.nanmin(finite), np.nanmax(finite)
            scaled = (vals - vmin) / (vmax - vmin)
        for nm, v in zip(model_names, scaled):
            norm[nm].append(float(v) if np.isfinite(v) else np.nan)

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # repeat the first angle to close the polygon

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    labels = [f"{METRIC_DISPLAY_NAMES.get(m, m)}{'↑' if HIGHER_IS_BETTER.get(m, True) else '↓'}"
              for m in metrics]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', pad=16)   # six-axis radar: keep labels clear of the circle
    # ylim bottom is negative (-RADAR_INNER_HOLE_FRAC) so that the worst model (normalized 0) still forms a visible polygon.
    ax.set_ylim(-RADAR_INNER_HOLE_FRAC, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0\n(worst)', '0.25', '0.5', '0.75', '1.0\n(best)'], fontsize=7, color='gray')
    ax.grid(True, ls='--', alpha=0.4)
    # Darken the 0-value ring: the lowest-performance baseline.
    ax.plot(angles, [0.0] * len(angles), color='dimgray', lw=1.0, ls=':', alpha=0.6, zorder=1)

    for nm in model_names:
        vals = norm[nm] + norm[nm][:1]
        c = get_model_color(nm)
        ax.plot(angles, vals, color=c, lw=2.0, marker='o', ms=4, label=nm)
        ax.fill(angles, vals, color=c, alpha=0.15)

    # The best model on each axis (normalized 1.0) gets a large marker drawn on top.
    for k, ang in enumerate(angles[:-1]):
        col_vals = {nm: norm[nm][k] for nm in model_names if np.isfinite(norm[nm][k])}
        if not col_vals:
            continue
        top = max(col_vals.values())
        if top < 1.0 - 1e-9 or len(col_vals) < 2:   # axes that cannot be ranked (all equal etc.) are not marked
            continue
        for nm, v in col_vals.items():
            if np.isclose(v, top):
                ax.scatter([ang], [v], s=260, color=get_model_color(nm), edgecolor='k',
                           linewidth=1.6, zorder=100)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=24)
    if show_legend:
        ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.15), fontsize=10)


def plot_radar_pooled_metrics(pooled, weekly_mean, grid_mean, save_dir):
    """Three radar charts (1x3) comparing model skill under three normalization criteria."""
    model_names = list(pooled.keys())
    fig = plt.figure(figsize=(21, 8))
    columns = [('Pooled', pooled), ('Weekly Mean', weekly_mean), ('Grid Mean', grid_mean)]
    for col, (title, metric_dict) in enumerate(columns):
        ax = fig.add_subplot(1, 3, col + 1, projection='polar')
        _draw_radar_subplot(ax, metric_dict, model_names, title, show_legend=(col == 0))

    fig.suptitle(
        f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Skill Metrics — Radar Comparison by Aggregation\n'
        f'(per-column, per-metric min-max normalized among {len(model_names)} models; outer edge = better)',
        fontsize=15, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, _pfx('radar_pooled_metrics.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


# %% FSS versus neighborhood size
# =========================================================
# FSS versus neighborhood size
# =========================================================
def plot_fss_vs_neighborhood(curves, n_list, save_dir, f0=None, curves_det=None):
    """curves: {model: pooled FSS array}. FSS versus neighborhood size (location tolerance)."""
    n_list = list(n_list)
    fig, ax = plt.subplots(figsize=(11, 6))
    for nm, vals in curves.items():
        ax.plot(n_list, vals, color=get_model_color(nm), lw=_model_lw(nm, base=2.2), marker='o',
                ms=_model_ms(nm), label=nm, zorder=_model_zorder(nm))
    # Ensemble-mean (deterministic) FSS as dotted lines of the same color for comparison.
    if curves_det and FSS_MODE == 'prob':
        for nm, vals in curves_det.items():
            ax.plot(n_list, vals, color=get_model_color(nm), lw=1.4, ls=':', alpha=0.9, zorder=_model_zorder(nm))
        ax.plot([], [], color='gray', lw=2.2, marker='o', label='solid: probabilistic FSS (member fraction)')
        ax.plot([], [], color='gray', lw=1.4, ls=':', label='dotted: ens-mean FSS (deterministic)')
    if FSS_N in n_list:
        ax.axvline(FSS_N, color='gray', ls='--', lw=1.2, alpha=0.8)
        ax.text(FSS_N, 0.02, f' {FSS_N}x{FSS_N} = {FSS_N * GRID_RES_DEG:g}° (table/radar)', transform=ax.get_xaxis_transform(),
                va='bottom', ha='left', fontsize=11, color='dimgray')
    ax.set_xticks(n_list)
    ax.set_xticklabels([f'{n}x{n}\n({n * GRID_RES_DEG:g}°)' for n in n_list])
    ax.set_xlabel(f'Neighborhood size (grid cells n x n, 1 cell = {GRID_RES_DEG:g}°)')
    ax.set_ylabel('FSS (pooled)')
    if f0 is not None and np.isfinite(f0):
        f_useful = 0.5 + f0 / 2.0
        ax.axhline(f_useful, color='crimson', ls='-.', lw=1.6, alpha=0.85, zorder=1)
        ax.text(n_list[-1], f_useful, f'FSS_useful = 0.5 + f0/2 = {f_useful:.2f} (f0 = {f0:.2f})  ',
                ha='right', va='bottom', fontsize=11, color='crimson')
    ax.set_ylim(0, 1.0)
    ax.grid(True, ls='--', alpha=0.4)
    ax.legend(ncol=2, fontsize=11, loc='best')
    sns.despine(ax=ax)
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] FSS vs Neighborhood Size ({EVT})',
                 fontsize=18, fontweight='bold')
    plt.savefig(os.path.join(save_dir, _pfx(f'fss_vs_neighborhood_p{PERCENTILE}.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


# %% 4-E. Ensemble distribution: rank histogram / spread vs RMSE + SSR
# =========================================================
# 4-E. Ensemble distribution: rank histogram / spread vs RMSE + SSR
# =========================================================
def plot_dispersion_analysis(models_data, obs_data, weekly, save_dir, mask=None):
    rmse = weekly['RMSE']
    disp = compute_dispersion_stats(models_data, obs_data, rmse, mask=mask)
    n_weeks = obs_data['ano'].shape[0]
    x = np.arange(n_weeks)
    names = list(models_data.keys())

    # Rank histogram (one panel per model): no single main time series to attach a ranking scatter to.
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 4), sharey=True)
    # plt.subplots returns a single Axes, not an array, when len(names) == 1.
    axes = np.atleast_1d(axes)
    for ax, nm in zip(axes, names):
        freq = disp[nm]['rank_freq']
        xr_ = np.linspace(0, 100, len(freq))
        ax.plot(xr_, freq, color=get_model_color(nm), lw=2, drawstyle='steps-mid')
        ax.axhline(1.0 / len(freq), color=get_model_color(nm), ls='--', alpha=0.5)
        ax.set_title(nm, color=get_model_color(nm), fontweight='bold',fontsize=17)
        ax.set_xlabel('Rank (%)')
        ax.grid(True, ls=':', alpha=0.5)
        sns.despine(ax=ax)
    axes[0].set_ylabel('Relative Frequency')
    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] — Rank Histogram (Flat is better)', fontsize=22, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, _pfx('rank_histogram.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Spread vs RMSE series and SSR ranking in a narrow right-hand panel.
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 0.5], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    for nm in names:
        c = get_model_color(nm)
        ax.plot(x, disp[nm]['rmse_t'], color=c, lw=_model_lw(nm, base=2), label=f'{nm} RMSE',
                zorder=_model_zorder(nm))
        # Only the AI spread line is thick.
        ax.plot(x, disp[nm]['spread_t'], color=c, lw=_model_lw(nm, base=1.3), ls='--', label=f'{nm} Spread',
                zorder=_model_zorder(nm))
    _format_date_axis(ax, obs_data['time'])
    ax.set_ylabel(f'{VAR_LABEL} anomaly ({VAR_UNIT})')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Ensemble Spread vs RMSE', fontweight='bold', fontsize=20)
    ax.legend(ncol=2, fontsize=10, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)

    ssr_dict = {nm: {'SSR': disp[nm]['ssr']} for nm in names}
    _draw_ranking_panel(fig, gs[0, 1], ssr_dict, ['SSR'], MODEL_COLORS)

    plt.savefig(os.path.join(save_dir, _pfx('spread_vs_rmse_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return disp


# %% 6. Output stage: performance table, dashboard, PDF / slide report
# =========================================================
# 6. Output stage: performance table, dashboard, PDF / slide report
# These functions reuse the saved PNGs (no recomputation); report text is English.
# =========================================================
def plot_performance_comparison_table(pooled, save_dir, ai_label='AI'):
    """Performance comparison table from the pooled metrics (52 weeks x all grids)."""
    model_names = list(pooled.keys())
    metrics = METRIC_LIST

    cell_text = [[f'{pooled[nm][m]:.3f}' if np.isfinite(pooled[nm][m]) else 'N/A' for m in metrics]
                 for nm in model_names]

    best_mask = []  # (n_metrics, n_models), transposed below
    for m in metrics:
        vals = np.array([pooled[nm][m] for nm in model_names], dtype=float)
        finite = np.isfinite(vals)
        if not finite.any():
            best_mask.append([False] * len(model_names))
            continue
        target = np.nanmax(vals) if HIGHER_IS_BETTER[m] else np.nanmin(vals)
        best_mask.append([bool(finite[k] and np.isclose(vals[k], target)) for k in range(len(model_names))])
    best_mask = np.array(best_mask).T  # (n_models, n_metrics)

    # The second best value is shaded too (ties with the best count as best only).
    second_mask = []
    for m in metrics:
        vals = np.array([pooled[nm][m] for nm in model_names], dtype=float)
        finite = np.isfinite(vals)
        uniq = np.unique(np.round(vals[finite], 10))
        if uniq.size < 2:
            second_mask.append([False] * len(model_names))
            continue
        target2 = uniq[-2] if HIGHER_IS_BETTER[m] else uniq[1]
        second_mask.append([bool(finite[k] and np.isclose(vals[k], target2)) for k in range(len(model_names))])
    second_mask = np.array(second_mask).T

    col_labels = [f"{METRIC_DISPLAY_NAMES.get(m, m)}\n({'higher better' if HIGHER_IS_BETTER[m] else 'lower better'})"
                  for m in metrics]

    # This table opens the report, so cell and font sizes are enlarged.
    fig, ax = plt.subplots(figsize=(3.4 * len(metrics) + 1.5, 1. * len(model_names) + 2.))
    ax.axis('off')
    table = ax.table(cellText=cell_text, rowLabels=model_names, colLabels=col_labels,
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(20)
    table.scale(1, 3.)

    # Colors come from the seaborn palette (header and cells).
    _hdr_color = sns.color_palette('Greys', 10)[7]
    _best_color = sns.color_palette('Greens', 10)[2]
    _stripe_color = sns.color_palette('Greys', 10)[0]
    _second_color = sns.color_palette('YlOrBr', 10)[1]   # second-place shade
    for (row, col), cell in table.get_celld().items():
        if row == 0:  # header row
            cell.set_text_props(fontweight='bold', color='white', fontsize=22)
            cell.set_facecolor(_hdr_color)
            cell.set_height(0.2)
        elif col == -1:  # row label = model name
            cell.set_text_props(fontweight='bold', color='white', fontsize=22)
            cell.set_facecolor(get_model_color(model_names[row - 1]))
        else:
            if best_mask[row - 1, col]:
                cell.set_text_props(fontweight='bold')
                cell.set_facecolor(_best_color)  # best-in-metric highlight
            elif second_mask[row - 1, col]:
                cell.set_text_props(fontweight='semibold')
                cell.set_facecolor(_second_color)  # second place
            else:
                cell.set_facecolor(_stripe_color if row % 2 == 0 else 'white')
        cell.set_edgecolor('white')  # thin white cell edges

    ax.set_title(
        f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Performance Comparison Table (Pooled Skill Metrics)\n'
        f'Green = 1st, yellow = 2nd per metric (common grid){_input_model_note(ai_label)}',
        fontsize=24, fontweight='bold', pad=12)
    plt.tight_layout()
    out_path = os.path.join(save_dir, _pfx('performance_comparison_table.png'))
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Performance comparison table saved: {out_path}")
    return out_path


# %% Overall ranking: Borda points per metric (N-1 ... 0, ties averaged), summed per 
# =========================================================
# Overall ranking: Borda points per metric (N-1 ... 0, ties averaged), summed per metric group.
# Two views: deterministic vs probabilistic; mean accuracy vs probabilistic skill vs extreme events.
# Scores are shown as % of the group maximum.
# =========================================================
RANKING_VIEWS = {
    'type': {
        'title': 'Deterministic vs Probabilistic',
        'file': 'ranking_summary_type.png',
        'overall': True,    # add an Overall panel summing all six metrics (light box)
        'groups': [('Deterministic\n(RMSE, ACC, CSI)', ['RMSE', 'ACC', 'CSI']),
                   (f"Probabilistic\n({_SHORT['CRPSS']}, {_SHORT['BSS']}, FSS)", ['CRPSS', 'BSS', 'FSS'])],
    },
    'attribute': {
        'title': 'Mean accuracy / Ensemble skill / Extreme event',
        'file': 'ranking_summary_attribute.png',
        'overall': False,
        'groups': [('Mean accuracy\n(RMSE, ACC)', ['RMSE', 'ACC']),
                   (f"Ensemble skill\n({_SHORT['CRPSS']}, {_SHORT['BSS']})", ['CRPSS', 'BSS']),
                   ('Extreme event\n(FSS, CSI)', ['FSS', 'CSI'])],
    },
}


def _borda_points(vals, higher_is_better, n_models):
    """Borda points per model for one metric (best = n_models - 1, worst = 0, ties averaged)."""
    from scipy.stats import rankdata
    vals = np.asarray(vals, dtype=float)
    finite = np.isfinite(vals)
    pts = np.zeros(len(vals))
    if finite.sum() == 0:
        return pts
    key = np.round(vals[finite], 10)
    ranks = rankdata(-key if higher_is_better else key, method='average')   # 1 = best
    pts[finite] = n_models - ranks
    return pts


def compute_ranking_scores(pooled, view_key):
    """pooled: {model: {metric: value}} -> Borda scores per column group (+ Overall)."""
    names = list(pooled.keys())
    n = len(names)
    groups = list(RANKING_VIEWS[view_key]['groups'])
    columns = groups + ([('Overall\n(all 6 metrics)', list(METRIC_LIST))] if RANKING_VIEWS[view_key].get('overall') else [])
    metric_pts = {m: _borda_points([pooled[nm].get(m, np.nan) for nm in names], HIGHER_IS_BETTER[m], n)
                  for m in METRIC_LIST}
    score = np.array([[sum(metric_pts[m][k] for m in ms) for _, ms in columns] for k in range(n)])
    mx = np.array([len(ms) * (n - 1) for _, ms in columns], dtype=float)
    pct = score / np.where(mx > 0, mx, np.nan)
    rank = np.zeros_like(score, dtype=int)
    for c in range(score.shape[1]):
        col = np.round(score[:, c], 8)
        rank[:, c] = [1 + int((col > col[k]).sum()) for k in range(n)]
    return {'names': names, 'columns': columns, 'score': score, 'max': mx, 'pct': pct, 'rank': rank}


def plot_ranking_summary(pooled, save_dir, ai_label='AI'):
    """One ranking figure per view in RANKING_VIEWS."""
    import csv
    outs = []
    for view_key, view in RANKING_VIEWS.items():
        res = compute_ranking_scores(pooled, view_key)
        names, columns = res['names'], res['columns']
        n_cols = len(columns)
        fig, axes = plt.subplots(1, n_cols, figsize=(5.6 * n_cols, 0.55 * len(names) + 3.6), sharex=True)
        axes = np.atleast_1d(axes)
        for c, ax in enumerate(axes):
            order = np.argsort(-res['pct'][:, c], kind='stable')[::-1]   # barh draws bottom-up, so reverse
            for y, k in enumerate(order):
                nm = names[k]
                is_ai = (nm == ai_label)
                ax.barh(y, res['pct'][k, c] * 100, color=get_model_color(nm), height=0.7,
                        edgecolor='black' if is_ai else 'none', linewidth=2.6 if is_ai else 0)
                ax.text(res['pct'][k, c] * 100 + 1.5, y,
                        f"#{res['rank'][k, c]} · {res['score'][k, c]:g}/{res['max'][c]:g}",
                        va='center', ha='left', fontsize=15, fontweight='bold' if is_ai else 'normal')
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([names[k] for k in order], fontsize=17)
            for lbl, k in zip(ax.get_yticklabels(), order):
                lbl.set_color(get_model_color(names[k]))
                lbl.set_fontweight('bold')
            ax.set_xlim(0, 135)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis='x', labelsize=13)
            ax.set_xlabel('Score (% of max)', fontsize=14)
            ax.set_title(columns[c][0], fontsize=18, fontweight='bold')
            ax.grid(True, axis='x', ls='--', alpha=0.35)
            sns.despine(ax=ax)
        fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Model Ranking — {view["title"]}\n'
                     f'Borda points per metric (1st = N-1 … last = 0, ties averaged), summed per group'
                     f'{_input_model_note(ai_label, outlined=True)}',
                     fontsize=17, fontweight='bold', y=1.02)
        plt.tight_layout()
        if view.get('overall'):
            # Light box around the final (Overall) panel, including titles, ticks and labels.
            from matplotlib.patches import FancyBboxPatch
            fig.canvas.draw()
            bb = axes[-1].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            padx, pady = 0.008, 0.02
            fig.add_artist(FancyBboxPatch((bb.x0 - padx, bb.y0 - pady), bb.width + 2 * padx, bb.height + 2 * pady,
                                           boxstyle='round,pad=0,rounding_size=0.01', transform=fig.transFigure,
                                           fill=False, edgecolor='0.8', linewidth=0.8, zorder=0))
        out_path = os.path.join(save_dir, _pfx(view['file']))
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        outs.append(out_path)
        with open(out_path.replace('.png', '.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['model'] + [f"{lbl.splitlines()[0]}_{k}" for lbl, _ in columns for k in ('score', 'max', 'rank')])
            for k, nm in enumerate(names):
                w.writerow([nm] + [v for c in range(n_cols)
                                   for v in (res['score'][k, c], res['max'][c], res['rank'][k, c])])
        print(f"Model ranking summary ({view_key}) saved: {out_path}")
    return outs


# %% Baseline periods and per-model P90 exceedance frequency
# =========================================================
# Baseline periods and per-model P90 exceedance frequency
# Models use different climatology/P90 baseline periods (config.CLIM_PERIOD_BY_VAR); this table lists them
# next to the exceedance rates.
# =========================================================
def _clim_period_for(name, ai_label):
    """Baseline period string of a model ('OBS' / 'AI') from config.CLIM_PERIOD_BY_VAR."""
    table = _clim_period_table()
    import re
    name = re.sub(r'\s*\([A-Za-z]{3}\)\s*$', '', str(name))   # 'KMA(MON)' -> 'KMA' (drop the day suffix)
    key = 'AI' if (ai_label and name == ai_label) else name
    return table.get(key, 'n/a')


def _period_center_year(period):
    """'1993-2016' -> 2004.5 (NaN if parsing fails)."""
    import re
    yrs = [int(y) for y in re.findall(r'(\d{4})', str(period))]
    return float(np.mean(yrs[:2])) if len(yrs) >= 2 else float('nan')


def baseline_period_text(names, ai_label):
    """Cover line: 'Climatology / P90 baseline: OBS & AI 1993-2016 | ECCC 2001-2020 | ...'."""
    items = [('OBS', _clim_period_for('OBS', ai_label))]
    if ai_label:
        items.append((ai_label, _clim_period_for(ai_label, ai_label)))
    items += [(nm, _clim_period_for(nm, ai_label)) for nm in names if nm != ai_label]
    by_period = {}
    for nm, per in items:
        by_period.setdefault(per, [])
        if nm not in by_period[per]:
            by_period[per].append(nm)
    return f'Climatology / {PTAG} baseline: ' + '  |  '.join(f"{' & '.join(v)} {k}" for k, v in by_period.items())


def compute_baseline_event_rows(groups, ai_label):
    """groups: [(day, models_data, obs_data, mask), ...] (reference group first). Returns table rows (dicts)."""
    rows = []
    multi = len(groups) > 1
    for gi, (day, md, od, mask) in enumerate(groups):
        suffix = f'({day})' if (multi and gi > 0) else ''
        dep = od['dep90']
        base_valid = np.isfinite(dep)
        if mask is not None:
            base_valid = base_valid & np.asarray(mask, dtype=bool)[None, :, :]
        rows.append({'label': f'OBS{suffix}', 'name': 'OBS', 'kind': 'obs',
                     'baseline': _clim_period_for('OBS', ai_label), 'n_members': None,
                     'rate_mean': float(np.mean(dep[base_valid] > 0)) if base_valid.any() else np.nan,
                     'rate_member': np.nan})
        for nm, d in md.items():
            ens = d['dep90_ens']
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                fm = np.nanmean(ens, axis=1)
                evt = np.where(np.isfinite(ens), ens > 0, np.nan)
                fprob = np.nanmean(evt, axis=1)
            valid = base_valid & np.isfinite(fm)
            rows.append({'label': f'{nm}{suffix}', 'name': nm, 'kind': 'model',
                         'baseline': _clim_period_for(nm, ai_label), 'n_members': int(ens.shape[1]),
                         'rate_mean': float(np.mean(fm[valid] > 0)) if valid.any() else np.nan,
                         'rate_member': float(np.mean(fprob[valid])) if valid.any() else np.nan})
    for r in rows:
        r['center'] = _period_center_year(r['baseline'])
    return rows


def plot_baseline_event_table(groups, save_dir, ai_label='AI'):
    """Table of baseline periods and P90 exceedance rates (image + CSV)."""
    import csv
    rows = compute_baseline_event_rows(groups, ai_label)
    exp_rate = EVENT_RATE_EXPECTED
    fmt = lambda v, f: (f.format(v) if np.isfinite(v) else '–')
    col_labels = [f'Climatology / {PTAG}\nbaseline', 'Center\nyear', 'Ensemble\nmembers',
                  f'{EVT} event rate\n(ensemble mean)', f'{EVT} event rate\n(all ensembles)',
                  'Δ vs OBS\n(all ensembles, pp)']
    obs_rate = {}
    for r in rows:
        if r['kind'] == 'obs':
            cur_obs = r['rate_mean']
        r['obs_ref'] = cur_obs
    cell_text = []
    for r in rows:
        delta = (r['rate_member'] - r['obs_ref']) * 100 if r['kind'] == 'model' else np.nan
        cell_text.append([r['baseline'], fmt(r['center'], '{:.1f}'),
                          '–' if r['n_members'] is None else str(r['n_members']),
                          fmt(r['rate_mean'] * 100, '{:.1f}%'), fmt(r['rate_member'] * 100, '{:.1f}%'),
                          fmt(delta, '{:+.1f}')])
    # The table fills the axes (bbox); the figure height follows the table so that no blank space remains.
    fig, ax = plt.subplots(figsize=(3.3 * len(col_labels) + 1.5, 0.62 * (len(rows) + 1.6) + 0.15))
    ax.axis('off')
    table = ax.table(cellText=cell_text, rowLabels=[r['label'] for r in rows], colLabels=col_labels,
                     bbox=[0, 0, 1, 1], cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(18)
    hdr = sns.color_palette('Greys', 10)[7]
    stripe = sns.color_palette('Greys', 10)[0]
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if row == 0:
            cell.set_text_props(fontweight='bold', color='white', fontsize=17)
            cell.set_facecolor(hdr)
            cell.set_height(0.2)
        elif col == -1:
            rr = rows[row - 1]
            cell.set_text_props(fontweight='bold', color='white', fontsize=19)
            cell.set_facecolor('dimgray' if rr['kind'] == 'obs' else get_model_color(rr['name']))
        else:
            cell.set_facecolor(stripe if row % 2 == 0 else 'white')
            if rows[row - 1]['kind'] == 'obs':
                cell.set_text_props(fontweight='bold')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Climatology/P{PERCENTILE} Baseline & '
                 f'{EVT} Event Frequency\n'
                 f'Event = value {EVT[0]} each system\'s own {PTAG} (common grid, all weeks); '
                 f'a matched baseline would give ≈ {exp_rate * 100:.0f}% in a typical year'
                 f'{_input_model_note(ai_label)}',
                 fontsize=19, fontweight='bold', pad=8)
    plt.tight_layout()
    out_path = os.path.join(save_dir, _pfx('baseline_event_rate_table.png'))
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    with open(out_path.replace('.png', '.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['label', 'baseline', 'center_year', 'n_members', 'rate_ens_mean', 'rate_member_mean'])
        for r in rows:
            w.writerow([r['label'], r['baseline'], r['center'], r['n_members'], r['rate_mean'], r['rate_member']])
    print(f"Baseline-period / event-frequency table saved: {out_path}")
    return out_path


# %% Baseline-period sensitivity: re-evaluate the models against OBS rebuilt with oth
# =========================================================
# Baseline-period sensitivity: re-evaluate the models against OBS rebuilt with other baseline periods
# (config.OBS_BASELINE_PATH_TEMPLATE). default: OBS of the default baseline; matched: OBS built with each
# model's own baseline.
# =========================================================
def _period_ascii(period):
    return str(period).replace('–', '-').replace('—', '-')


def _own_period_for(name, ai_label):
    import re
    nm = re.sub(r'\s*\([A-Za-z]{3}\)\s*$', '', str(name))
    return _clim_period_for(nm, ai_label)


def _load_obs_flexible(path):
    """Load an OBS file of another baseline period (thr90 or percentile axis, as for HMC/KMA)."""
    def _pick(da):
        if 'percentile' in da.dims:
            da = da.sel(percentile=PERCENTILE, method='nearest')
        if 'number' in da.dims:
            da = da.mean('number')
        return da.values.astype(np.float32)

    with xr.open_dataset(path) as ds:
        thr_name = 'thr90' if 'thr90' in ds.data_vars else ('thr' if 'thr' in ds.data_vars else None)
        need = [f'{TARGET_VAR}_a', f'{TARGET_VAR}_e', 'clm', thr_name]
        missing = [v for v in need if v is None or v not in ds.data_vars]
        if missing:
            raise KeyError(f"missing variables {missing} (file variables: {list(ds.data_vars)})")
        ano, dep90 = _pick(ds[f'{TARGET_VAR}_a']), _pick(ds[f'{TARGET_VAR}_e'])
        clm, thr90 = _pick(ds['clm']), _pick(ds[thr_name])
        if _CONVERT_K and np.nanmean(clm) > 200:   # (temperature only) stored in K -> degC, matching the default OBS file
            clm, thr90 = clm - 273.15, thr90 - 273.15
        if 'clim_std' in ds.data_vars:
            clim_std = _pick(ds['clim_std'])
        else:
            print(f"[info] '{os.path.basename(path)}' has no clim_std; approximating it from the {PTAG} threshold.")
            clim_std = _approx_clim_std(clm, thr90)
        time = pd.DatetimeIndex(ds['time'].values)
        lat, lon = ds[LAT_NAME].values, ds[LON_NAME].values
        # The main OBS may be read by this loader (MAIN_OBS_BASELINE_PERIOD), so the empirical climatological sample
        # and ext_* statistics are read here too.
        clim_sample = _read_clim_sample(ds, clm)
        ext_vars = _read_obs_ext(ds)
    _check_prec_units(clm, os.path.basename(path))
    ano, dep90 = _clip_negative_precip(ano, dep90, clm)
    dep90 = _tail_dep(dep90)
    return {'ano': ano, 'dep90': dep90, 'clim_mean': clm, 'clim_std': clim_std, 'thr90': thr90,
            'time': time, 'lat': lat, 'lon': lon, 'clim_sample': clim_sample, **ext_vars}


def _load_alt_obs_for_group(res, day, period):
    """Load and align the OBS file of baseline `period` to the grid/weeks of a group result."""
    tmpl = globals().get('OBS_BASELINE_PATH_TEMPLATE',
                         f'{OBS_DIR}OBS_{TARGET_VAR}_{{day}}_{TARGET_YEAR}_EA_b{{period}}.nc')
    path = tmpl.format(day=str(day).title(), period=_period_ascii(period))
    if not os.path.exists(path):
        print(f"  [warn] [{day}] OBS file for baseline period {period} not found; skipped: {path}")
        return None
    try:
        alt = _load_obs_flexible(path)
    except Exception as e:   # e.g. variable-name mismatch
        print(f"  [warn] [{day}] failed to load {os.path.basename(path)} ({type(e).__name__}: {e}); skipped.")
        return None
    base = res['obs_data']
    r2 = lambda a: np.round(np.asarray(a, dtype=float), 2)
    try:
        pos_lat = {float(v): k for k, v in enumerate(r2(alt['lat']))}
        pos_lon = {float(v): k for k, v in enumerate(r2(alt['lon']))}
        li = np.array([pos_lat[float(v)] for v in r2(res['lat'])])
        lj = np.array([pos_lon[float(v)] for v in r2(res['lon'])])
    except (KeyError, TypeError):
        print(f"  [warn] [{day}] lat/lon of {os.path.basename(path)} do not cover the evaluation domain; skipped.")
        return None
    # If the b-file time labels are k weeks off from the main analysis, config.BASELINE_OBS_SHIFT_WEEKS (= k) corrects them.
    shift_w = int(globals().get('BASELINE_OBS_SHIFT_WEEKS', 0))
    ti = nearest_index_map(base['time'], alt['time'] - pd.Timedelta(weeks=shift_w), tolerance_days=3)
    if (ti < 0).any():
        print(f"  [warn] [{day}] {os.path.basename(path)} lacks {int((ti < 0).sum())} evaluation weeks; skipped.")
        return None
    out = {'time': base['time'], 'lat': res['lat'], 'lon': res['lon']}
    invalid = ~np.isfinite(base['ano'])   # points already missing in the main analysis (common land mask) stay missing
    for key in ['ano', 'dep90', 'clim_mean', 'clim_std', 'thr90']:
        arr = alt[key][ti][:, li][:, :, lj]
        out[key] = np.where(invalid, np.nan, arr).astype(np.float32)
    return out


def _diagnose_obs_vs_bfile(day, res, alt, per):
    """[Diagnostic] Compare the default-period b-file with the main OBS: field differences, time shift k, lat direction, event mismatch."""
    # Diagnostic: are the default-period file and the main OBS equal? Large differences mean different construction.
    base = res['obs_data']
    msk = np.asarray(res.get('mask'), dtype=bool) if res.get('mask') is not None else None
    for key in ['ano', 'dep90', 'clim_mean', 'thr90']:
        a, b = alt[key], base[key]
        ok_ = np.isfinite(a) & np.isfinite(b)
        if msk is not None:
            ok_ = ok_ & msk[None, :, :]
        if ok_.any():
            print(f"     [{day}] {key:9s} main OBS vs {per} file: mean abs diff {np.mean(np.abs(a[ok_] - b[ok_])):.4f}, "
                  f"max abs diff {np.max(np.abs(a[ok_] - b[ok_])):.4f}, corr {(np.corrcoef(a[ok_], b[ok_])[0, 1] if np.std(a[ok_]) > 0 and np.std(b[ok_]) > 0 else float('nan')):.4f}")
    # Time-axis check: with the same baseline period, a large clim_mean difference means the week reference dates differ.
    try:
        Tn = alt['clim_mean'].shape[0]
        res_k = []
        for k in range(-4, 5):
            if k >= 0:
                xa, xb, ya, yb = alt['clim_mean'][k:], base['clim_mean'][:Tn - k], alt['ano'][k:], base['ano'][:Tn - k]
            else:
                xa, xb, ya, yb = alt['clim_mean'][:Tn + k], base['clim_mean'][-k:], alt['ano'][:Tn + k], base['ano'][-k:]
            o_ = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(ya) & np.isfinite(yb)
            if msk is not None:
                o_ = o_ & msk[None, :, :]
            if o_.sum() > 2:
                res_k.append((k, float(np.mean(np.abs(xa[o_] - xb[o_]))), float(np.corrcoef(ya[o_], yb[o_])[0, 1])))
        if res_k:
            best = min(res_k, key=lambda r: r[1])
            print(f"     [{day}] clim_mean mean abs diff by week shift k: "
                  + ', '.join(f'k={r[0]:+d}:{r[1]:.2f}' for r in res_k))
            print(f"     [{day}] best shift k={best[0]:+d} wk (clim_mean mean abs diff {best[1]:.3f}, ano corr {best[2]:.3f}). "
                  f"If k != 0 the time labels of the two files are defined differently: b-file(t+k) ~ main OBS(t), so for k > 0 "
                  f"the main OBS label is k weeks earlier than the b-file (e.g. main = init-date label, b-file = valid week start).")
        # Model clim_mean follows each hindcast's own time labels; check which OBS file labels it matches.
        for nm_, md_ in res['models_data'].items():
            mc = md_['clim_mean']
            if mc.shape[0] != Tn:
                continue
            def _scan(obs_clm):
                out_ = []
                for k in range(-4, 5):
                    xa = obs_clm[k:] if k >= 0 else obs_clm[:Tn + k]
                    xb = mc[:Tn - k] if k >= 0 else mc[-k:]
                    o2 = np.isfinite(xa) & np.isfinite(xb)
                    if msk is not None:
                        o2 = o2 & msk[None, :, :]
                    if o2.sum() > 2:
                        xa2 = xa - np.nanmean(xa, axis=0, keepdims=True)
                        xb2 = xb - np.nanmean(xb, axis=0, keepdims=True)
                        out_.append((k, float(np.mean(np.abs(xa2[o2] - xb2[o2])))))
                return out_
            sb, sa = _scan(base['clim_mean']), _scan(alt['clim_mean'])
            if sb and sa:
                kb, ka = min(sb, key=lambda r: r[1]), min(sa, key=lambda r: r[1])
                print(f"     [{day}] {nm_:8s} best shift against the model clim seasonal cycle: main OBS k={kb[0]:+d} wk ({kb[1]:.2f}), "
                      f"{per} b-file k={ka[0]:+d} wk ({ka[1]:.2f})  (k=0: labels match)")
    except Exception:
        pass
    # lat direction: data were already reordered by lat value for the evaluation domain, so direction differences are harmless.
    try:
        def _corr(x, y):
            o = np.isfinite(x) & np.isfinite(y)
            if msk is not None:
                o = o & msk[None, :, :]
            return float(np.corrcoef(x[o], y[o])[0, 1]) if o.sum() > 2 and np.std(x[o]) > 0 and np.std(y[o]) > 0 else float('nan')
        c_norm, c_flip = _corr(alt['ano'], base['ano']), _corr(alt['ano'][:, ::-1, :], base['ano'])
        if np.isfinite(c_flip) and np.isfinite(c_norm) and c_flip > c_norm + 0.1:
            print(f"     [warn] [{day}] ano of the {per} file matches the main analysis better with lat flipped"
                  f"(corr {c_norm:.3f} -> {c_flip:.3f}); the lat coordinate and data order of this file may disagree.")
    except Exception:
        pass
    ev_a, ev_b = (alt['dep90'] > 0), (base['dep90'] > 0)
    okv = np.isfinite(alt['dep90']) & np.isfinite(base['dep90'])
    if msk is not None:
        okv = okv & msk[None, :, :]
    if okv.any():
        print(f"     [{day}] {EVT} event mismatch rate: {np.mean(ev_a[okv] != ev_b[okv]) * 100:.2f}% "
              f"(event rate main {np.mean(ev_b[okv]) * 100:.1f}% / {per} file {np.mean(ev_a[okv]) * 100:.1f}%)")


def _sort_baseline_periods(periods):
    """Sort baseline periods by center year, with BASELINE_SENS_LAST_PERIOD last."""
    last = globals().get('BASELINE_SENS_LAST_PERIOD')
    last_a = _period_ascii(last) if last else None
    return sorted(periods, key=lambda p: ((_period_ascii(p) == last_a), _period_center_year(p)))


def _select_weeks(d, idx, n):
    """Copy of d with arrays / DatetimeIndex along the time axis restricted to the weeks idx."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.ndim >= 3 and v.shape[0] == n:
            out[k] = v[idx]
        elif isinstance(v, pd.DatetimeIndex) and len(v) == n:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def compute_baseline_sensitivity(group_results, ai_label):   # groups are per weekday (THU models use THU OBS, KMA uses MON OBS)
    """Returns {'periods': [...], 'pooled': {period: {model: {metric: value}}}} with the same model keys as combined_pooled."""
    cfg = _clim_period_table()   # default period table even without per-variable settings
    periods = _sort_baseline_periods({v for v in cfg.values() if v and v != 'n/a'})
    default_per = _clim_period_for('OBS', ai_label)
    use_main_for_default = not (globals().get('MAIN_OBS_BASELINE_PERIOD'))   # if the main OBS is already a b-file, use it as is
    diag = bool(globals().get('BASELINE_SENS_DIAGNOSTICS', False))
    alts = {}   # {period: {day: obs dict}}
    for per in periods:
        d = {}
        for day, res in group_results.items():
            if per == default_per and use_main_for_default:
                d[day] = res['obs_data']
                if diag:
                    ab = _load_alt_obs_for_group(res, day, per)
                    if ab is not None:
                        _diagnose_obs_vs_bfile(day, res, ab, per)
                continue
            alt = _load_alt_obs_for_group(res, day, per)
            if alt is None:
                d = None
                break
            d[day] = alt
        if d is not None:
            alts[per] = d
        else:
            print(f"  [warn] baseline period {per}: no usable OBS file; excluded from the sensitivity evaluation.")
    # Common sample across periods: (1) drop weeks where the OBS of any baseline period has fewer than half valid points;
    # (2) use points valid in all periods in the remaining weeks.
    masks, week_sel = {}, {}
    for day, res in group_results.items():
        T = res['obs_data']['ano'].shape[0]
        m0 = np.asarray(res['mask'], dtype=bool) if res.get('mask') is not None else np.ones(res['obs_data']['ano'].shape[1:], bool)
        n0 = max(int(m0.sum()), 1)
        valid_t = np.ones((T, int(m0.sum())), bool) if m0.any() else np.ones((T, 0), bool)
        for per, d in alts.items():
            valid_t &= np.isfinite(d[day]['ano'][:, m0]) & np.isfinite(d[day]['dep90'][:, m0])
        frac_t = valid_t.sum(axis=1) / n0                       # valid-point fraction per week
        keep = frac_t >= 0.5
        if not keep.any():
            keep = frac_t >= frac_t.max()                         # if all are bad, keep the best weeks
        times = pd.DatetimeIndex(res['obs_data']['time'])
        if not keep.all():
            print(f"     [warn] [{day}] dropping {int((~keep).sum())} weeks with mostly missing baseline-period OBS from all periods: "
                  f"{[str(t.date()) for t in times[~keep]][:8]}{' ...' if (~keep).sum() > 8 else ''}")
        m = m0.copy()
        for per, d in alts.items():
            m &= np.isfinite(d[day]['ano'][keep]).all(axis=0) & np.isfinite(d[day]['dep90'][keep]).all(axis=0)
        masks[day], week_sel[day] = m, keep
        print(f"     [info] [{day}] sensitivity sample: weeks {int(keep.sum())}/{T}, grid points {int(m.sum())}/{int(m0.sum())}")
        if m.sum() == 0:
            print(f"     [error] [{day}] no usable grid points: sensitivity metrics of this group become NaN. Check missing values in the baseline-period OBS files.")
    pooled = {}
    for per in periods:
        if per not in alts:
            continue
        merged = {}
        for day, res in group_results.items():
            keep, T = week_sel[day], res['obs_data']['ano'].shape[0]
            if keep.all():
                md, od = res['models_data'], alts[per][day]
            else:
                idx = np.where(keep)[0]
                md = {nm: _select_weeks(v, idx, T) for nm, v in res['models_data'].items()}
                od = _select_weeks(alts[per][day], idx, T)
            merged.update(compute_pooled_domain_metrics(md, od, mask=masks[day]))
        pooled[per] = merged
        for _nm, _mv in merged.items():
            if not any(np.isfinite(_mv[_m]) for _m in METRIC_LIST):
                print(f"  [warn] baseline period {per}: all metrics of {_nm} are NaN (check sample size or OBS gaps).")
        src = 'main OBS' if (per == default_per and use_main_for_default) else 'baseline-period file'
        print(f"  [ok] re-evaluated {len(merged)} models with the {per} OBS ({src})")
    return {'periods': [p for p in periods if p in pooled], 'pooled': pooled}


def plot_obs_baseline_check(group_results, save_dir, ai_label='AI', dates=None):
    """[Diagnostic] Maps of the main OBS vs the default-period b-file OBS for given weeks."""
    dates = dates if dates is not None else globals().get('OBS_CHECK_DATES', ['2025-02-13', '2025-08-14'])
    if isinstance(dates, str):
        dates = [dates]
    per = _clim_period_for('OBS', ai_label)
    if per in (None, '', 'n/a'):   # no baseline-period information / per-period OBS files for this variable
        return []
    _mp = globals().get('MAIN_OBS_BASELINE_PERIOD')
    if _mp and (str(_mp).lower() == 'auto' or _period_ascii(_mp) == _period_ascii(per)):
        print("  [info] main OBS is already a b-file; skipping the OBS check figures.")
        return []
    out_dir = os.path.join(save_dir, 'obs_baseline_check')
    os.makedirs(out_dir, exist_ok=True)
    shift_w = int(globals().get('BASELINE_OBS_SHIFT_WEEKS', 0))
    fields = [('clim_mean', f'clim_mean ({VAR_UNIT})', 'viridis'), ('thr90', f'P{PERCENTILE} threshold ({VAR_UNIT})', 'viridis'),
              ('sst', f'{VAR_LABEL} = ano + clim ({VAR_UNIT})', 'viridis'),
              ('ano', f'anomaly ({VAR_UNIT})', 'RdBu_r'), ('dep90', f'{DEP_DESC} ({VAR_UNIT})', 'RdBu_r')]
    def _get(d, key, t=None):
        arr = (d['ano'] + d['clim_mean']) if key == 'sst' else d[key]
        return np.array(arr if t is None else arr[t], dtype=float)
    saved = []
    for day, res in group_results.items():
        alt = _load_alt_obs_for_group(res, day, per)
        if alt is None:
            continue
        base, times = res['obs_data'], pd.DatetimeIndex(res['obs_data']['time'])
        lat, lon = np.asarray(res['lat']), np.asarray(res['lon'])
        msk = np.asarray(res['mask'], dtype=bool) if res.get('mask') is not None else np.ones((len(lat), len(lon)), bool)
        # Region where clim_mean is practically the same in all weeks.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            maxdiff = np.nanmax(np.abs(alt['clim_mean'] - base['clim_mean']), axis=0)
        valid = np.isfinite(maxdiff) & msk
        same = valid & (maxdiff < 0.01)
        if valid.any():
            print(f"  [{day}] of {int(valid.sum())} masked grid points, {int(same.sum())} have identical clim_mean in all weeks (<0.01 degC) "
                  f"({same.sum() / valid.sum() * 100:.1f}%); {int((valid & ~same).sum())} differ (max {np.nanmax(np.where(valid, maxdiff, np.nan)):.2f}°C)")
        def _outline(ax):
            if msk.any() and (~msk).any():
                ax.contour(lon, lat, msk.astype(float), levels=[0.5], colors='k', linewidths=0.8, linestyles='--', transform=ccrs.PlateCarree())
            if same.any() and (valid & ~same).any():
                ax.contour(lon, lat, same.astype(float), levels=[0.5], colors='lime', linewidths=1.4, transform=ccrs.PlateCarree())
        for d in dates:
            t = int(np.argmin(np.abs((times - pd.Timestamp(d)).total_seconds().values)))
            fig, axes = plt.subplots(len(fields), 3, figsize=(15, 3.6 * len(fields)),
                                      subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
            for r, (key, lab, cmap_name) in enumerate(fields):
                a, b = _get(base, key, t), _get(alt, key, t)
                a, b = np.where(msk, a, np.nan), np.where(msk, b, np.nan)
                diff = b - a
                fin = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
                if cmap_name == 'RdBu_r':
                    v = max(float(np.nanpercentile(np.abs(fin), 99)), 1e-6) if fin.size else 1.0
                    vmin, vmax = -v, v
                else:
                    vmin, vmax = (float(fin.min()), float(fin.max())) if fin.size else (0, 1)
                dfin = diff[np.isfinite(diff)]
                dv = max(float(np.nanpercentile(np.abs(dfin), 99)), 1e-6) if dfin.size else 1.0
                cmp_ = plt.get_cmap(cmap_name).copy(); cmp_.set_bad('0.85')
                cd = plt.get_cmap('PuOr_r').copy(); cd.set_bad('0.85')
                im0 = axes[r, 0].pcolormesh(lon, lat, a, cmap=cmp_, vmin=vmin, vmax=vmax, shading='auto', transform=ccrs.PlateCarree())
                axes[r, 1].pcolormesh(lon, lat, b, cmap=cmp_, vmin=vmin, vmax=vmax, shading='auto', transform=ccrs.PlateCarree())
                im2 = axes[r, 2].pcolormesh(lon, lat, diff, cmap=cd, vmin=-dv, vmax=dv, shading='auto', transform=ccrs.PlateCarree())
                for c in range(3):
                    axes[r, c].coastlines()
                    _outline(axes[r, c])
                mad = float(np.nanmean(np.abs(dfin))) if dfin.size else float('nan')
                axes[r, 0].set_title(f'{lab}\nmain OBS (mean {np.nanmean(a):.2f})', fontsize=12)
                axes[r, 1].set_title(f'{lab}\nb{_period_ascii(per)} file (mean {np.nanmean(b):.2f})', fontsize=12)
                axes[r, 2].set_title(f'difference (b file − main)\nmean |diff| {mad:.2f}, mean {np.nanmean(diff):+.2f}', fontsize=12)
                fig.colorbar(im0, ax=axes[r, :2].tolist(), orientation='vertical', fraction=0.025, pad=0.02)
                fig.colorbar(im2, ax=axes[r, 2], orientation='vertical', fraction=0.05, pad=0.02)
            tl = pd.Timestamp(times[t]).strftime('%Y-%m-%d')
            _suptitle_above_panels(fig, f'[OBS check · {day} group] week label {tl} (idx {t}) — main OBS vs {per} baseline file'
                                        f'{f" (b-file shift k={shift_w:+d}w applied)" if shift_w else ""}\n'
                                        f'black dashed = evaluation mask, lime = clim_mean identical in all weeks (<0.01°C)',
                                   fontsize=17, fontweight='bold')
            path = os.path.join(out_dir, _pfx(f'obs_baseline_check_{day}_{tl}.png'))
            fig.savefig(path, dpi=130, bbox_inches='tight')
            plt.close(fig)
            saved.append(path)
            print(f"  OBS check figure saved: {path}")

        # --- 52-week series: grid point with the largest difference vs a point inside the same region ---
        pts = []
        if valid.any():
            i1, j1 = np.unravel_index(np.nanargmax(np.where(valid, maxdiff, -np.inf)), maxdiff.shape)
            pts.append((int(i1), int(j1), 'max-difference point'))
        if same.any():
            plat, plon = float(globals().get('POINT_LAT', np.nanmean(lat))), float(globals().get('POINT_LON', np.nanmean(lon)))
            ii, jj = np.where(same)
            k = int(np.argmin((lat[ii] - plat) ** 2 + (lon[jj] - plon) ** 2))
            pts.append((int(ii[k]), int(jj[k]), 'identical-region point'))
        if pts:
            fig, axs = plt.subplots(len(pts), 3, figsize=(16, 3.6 * len(pts)), constrained_layout=True, squeeze=False)
            for r, (i, j, nm) in enumerate(pts):
                for c, (key, lab) in enumerate([('clim_mean', 'clim_mean'), ('thr90', f'P{PERCENTILE} threshold'), ('sst', 'SST = ano + clim')]):
                    ax = axs[r, c]
                    ax.plot(times, _get(base, key)[:, i, j], 'o-', ms=3, label='main OBS', color='tab:blue')
                    ax.plot(times, _get(alt, key)[:, i, j], 's--', ms=3, label=f'b{_period_ascii(per)} file', color='tab:orange')
                    ax.set_title(f'{nm} ({lat[i]:.1f}N, {lon[j]:.1f}E)\n{lab}', fontsize=12)
                    ax.grid(alpha=0.3)
                    ax.tick_params(axis='x', rotation=30)
                    if r == 0 and c == 0:
                        ax.legend()
            fig.suptitle(f'[OBS check · {day} group] 52-week series — main OBS vs {per} baseline file', fontsize=16, fontweight='bold')
            path = os.path.join(out_dir, _pfx(f'obs_baseline_check_{day}_timeseries.png'))
            fig.savefig(path, dpi=130, bbox_inches='tight')
            plt.close(fig)
            saved.append(path)
            print(f"  OBS check time series saved: {path}")
    return saved


def plot_baseline_sensitivity(group_results, default_pooled, save_dir, ai_label='AI'):
    """Run the sensitivity evaluation and save two figures + CSV; returns the saved paths ([] if none)."""
    import csv
    print("[baseline sensitivity] re-evaluating per OBS baseline period...")
    sens = compute_baseline_sensitivity(group_results, ai_label)
    periods, P = sens['periods'], sens['pooled']
    if len(periods) < 2:
        print("  [warn] fewer than two usable baseline-period OBS files; skipping the sensitivity evaluation.")
        return []
    names = list(default_pooled.keys())
    default_period = _clim_period_for('OBS', ai_label)
    main_pooled = default_pooled
    if default_period in P:
        # The sensitivity baseline (default) is the default-period OBS rebuilt in the same way, not the main OBS file.
        default_pooled = P[default_period]
    if default_period in P:   # sanity check against the default OBS result (alignment / mask)
        diffs = [abs(P[default_period][n][m] - main_pooled[n][m]) for n in names for m in METRIC_LIST
                 if np.isfinite(P[default_period][n][m]) and np.isfinite(main_pooled[n][m])]
        print(f"  default period ({default_period}) re-evaluation vs main pooled metrics, max difference: "
              f"{max(diffs) if diffs else float('nan'):.2e} (about 0 only for the same grid sample as the main OBS)")

    # --- Figure 1: metric x OBS baseline period x model ---
    xs = np.arange(len(periods))
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    for ax, m in zip(axes.ravel(), METRIC_LIST):
        for nm in names:
            ys = [P[per][nm][m] if nm in P[per] else np.nan for per in periods]
            ax.plot(xs, ys, color=get_model_color(nm), lw=_model_lw(nm, base=2.2), marker='o', ms=7,
                    label=nm, zorder=_model_zorder(nm))
            own = _own_period_for(nm, ai_label)
            if own in periods:   # OBS matching the model's own baseline period = starred
                k = periods.index(own)
                ax.scatter([k], [ys[k]], marker='*', s=330, color=get_model_color(nm), edgecolor='black',
                           linewidth=1.0, zorder=100)
        if default_period in periods:
            ax.axvline(periods.index(default_period), color='gray', ls='--', lw=1.0, alpha=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{p}\n(c={_period_center_year(p):.1f})' for p in periods], fontsize=12)
        ax.set_title(f"{METRIC_DISPLAY_NAMES.get(m, m)} ({'↑' if HIGHER_IS_BETTER[m] else '↓'} better)",
                     fontsize=16, fontweight='bold')
        ax.grid(True, ls='--', alpha=0.4)
        sns.despine(ax=ax)
    axes[0, 0].legend(fontsize=12, loc='best')
    fig.supxlabel(f'Observation baseline period for climatology / {PTAG}  (c = center year;  ★ = the model\'s own baseline;  '
                  f'dashed = default {default_period} used in the main results)', fontsize=13)
    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Sensitivity of Pooled Skill Metrics to the '
                 f'Observation Baseline Period', fontsize=20, fontweight='bold')
    plt.tight_layout()
    out1 = os.path.join(save_dir, _pfx('baseline_sensitivity_metrics.png'))
    plt.savefig(out1, dpi=200, bbox_inches='tight')
    plt.close(fig)

    # --- Figure 2: rank change default vs matched ---
    matched = {}
    for nm in names:
        own = _own_period_for(nm, ai_label)
        src = P.get(own, {}).get(nm)
        matched[nm] = src if src is not None else default_pooled[nm]
    col_defs = []   # (column label, default result, matched result)
    for view_key in ('type', 'attribute'):
        rd = compute_ranking_scores(default_pooled, view_key)
        rm = compute_ranking_scores(matched, view_key)
        for c, (lbl, _) in enumerate(rd['columns']):
            if view_key == 'attribute' and lbl.startswith('Overall'):
                continue
            col_defs.append((lbl, rd['rank'][:, c], rm['rank'][:, c], rd['score'][:, c], rm['score'][:, c]))
    # Column order: [by metric type] Deterministic, Probabilistic | [by attribute] Mean accuracy, Ensemble skill, Extreme event | Overall (last)
    order = [0, 1, 3, 4, 5, 2]
    cell_text, changed = [], []
    for k in range(len(names)):
        row, crow = [], []
        for ci in order:
            lbl, r0, r1, s0, s1 = col_defs[ci]
            row.append(f'#{r0[k]} → #{r1[k]}' if r0[k] != r1[k] else f'#{r0[k]}  (=)')
            crow.append(r0[k] != r1[k])
        cell_text.append(row)
        changed.append(crow)
    fig, ax = plt.subplots(figsize=(3.3 * len(order) + 2.0, 0.62 * (len(names) + 1.8) + 0.55))
    ax.axis('off')
    tab = ax.table(cellText=cell_text, rowLabels=names, colLabels=[col_defs[i][0] for i in order],
                   bbox=[0, 0, 1, 1], cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(18)
    hdr = sns.color_palette('Greys', 10)[7]
    chg = sns.color_palette('YlOrBr', 10)[2]
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        if row == 0:
            cell.set_text_props(fontweight='bold', color='white', fontsize=16)
            cell.set_facecolor(hdr)
            cell.set_height(0.2)
        elif col == -1:
            cell.set_text_props(fontweight='bold', color='white', fontsize=19)
            cell.set_facecolor(get_model_color(names[row - 1]))
        else:
            if changed[row - 1][col]:
                cell.set_facecolor(chg)
                cell.set_text_props(fontweight='bold')
            else:
                cell.set_facecolor('white' if row % 2 else sns.color_palette('Greys', 10)[0])
    own_txt = ', '.join(f'{n}: {_own_period_for(n, ai_label)}' for n in names)
    # Banner above the table states the view so that group names do not clash between the two views.
    fig.canvas.draw()
    celld = tab.get_celld()
    y_top = celld[(0, 0)].get_y() + celld[(0, 0)].get_height()
    for c0, c1, txt, col in [(0, 1, 'By metric type', '0.35'), (2, 4, 'By attribute', '0.35'), (5, 5, 'All metrics', '0.55')]:
        x0 = celld[(0, c0)].get_x()
        x1 = celld[(0, c1)].get_x() + celld[(0, c1)].get_width()
        ax.plot([x0 + 0.004, x1 - 0.004], [y_top + 0.035] * 2, color=col, lw=2.0, transform=ax.transAxes, clip_on=False)
        ax.text((x0 + x1) / 2, y_top + 0.05, txt, ha='center', va='bottom', fontsize=16, fontweight='bold',
                color=col, transform=ax.transAxes, clip_on=False)
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Rank Change: default obs baseline ({default_period}) '
                 f'→ model-matched obs baseline\n'
                 f'Shaded = rank changed   |   matched baselines — {own_txt}',
                 fontsize=17, fontweight='bold', pad=44)
    plt.tight_layout()
    out2 = os.path.join(save_dir, _pfx('baseline_sensitivity_ranking.png'))
    plt.savefig(out2, dpi=200, bbox_inches='tight')
    plt.close(fig)

    with open(out1.replace('_metrics.png', '.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['obs_baseline', 'model', 'own_baseline'] + METRIC_LIST)
        for per in periods:
            for nm in names:
                if nm in P[per]:
                    w.writerow([per, nm, _own_period_for(nm, ai_label)] + [P[per][nm][m] for m in METRIC_LIST])
    print(f"Baseline sensitivity figures saved: {out1}, {out2}")
    return [out1, out2]


# %% 4-F. Trend: Theil-Sen slope (per decade) + Mann-Kendall p-value
# =========================================================
# 4-F. Trend: Theil-Sen slope (per decade) + Mann-Kendall p-value
# trend / trend_p are read from each file (names: config TREND_VAR / TREND_P_VAR; significance: TREND_P_THRESHOLD;
# week: TREND_WEEK_DATE). Non-significant values are faded (maps) or open markers (lines); means use significant
# values only. Files without trend data are left blank.
# =========================================================
def _trend_cfg():
    g = globals()
    return {'var': g.get('TREND_VAR', 'trend'), 'pvar': g.get('TREND_P_VAR', 'trend_p'),
            'alpha': float(g.get('TREND_P_THRESHOLD', 0.05)), 'date': g.get('TREND_WEEK_DATE'),
            'fade': float(g.get('TREND_FADE_ALPHA', 0.30)), 'stip': float(g.get('TREND_STIPPLE_FRAC', 0.5)),
            'per': g.get('TREND_PER', 10)}


# Reference week start date set by run_trend_analysis (read by the report layout for slide titles).
_TREND_STATE = {'target': None}


def _trend_unit_label():
    c = _trend_cfg()
    return f'{VAR_UNIT}/{c["per"]} yr' if VAR_UNIT else f'per {c["per"]} yr'


def _load_trend_file(path, lat, lon):
    """Read trend / trend_p of path onto the final evaluation grid (coordinates matched to 2 decimals)."""
    cfg = _trend_cfg()
    if not path or not os.path.exists(path):
        return None, 'file not found'
    try:
        with xr.open_dataset(path) as ds:
            if cfg['var'] not in ds.data_vars:
                return None, f"no '{cfg['var']}' variable"

            def _get(name):
                da = ds[name]
                for dim in list(da.dims):
                    if dim in ('time', LAT_NAME, LON_NAME):
                        continue
                    if dim == 'number':
                        da = da.mean(dim, skipna=True)
                    else:
                        print(f"  [warn] [{os.path.basename(path)}] unexpected axis '{dim}' in {name}; using the first value only.")
                        da = da.isel({dim: 0})
                if 'time' not in da.dims:
                    raise ValueError(f"{name} has no time axis")
                return da.transpose('time', LAT_NAME, LON_NAME).values.astype(np.float32), \
                    np.round(ds[LAT_NAME].values.astype(float), 2), np.round(ds[LON_NAME].values.astype(float), 2)

            tr, flat, flon = _get(cfg['var'])
            pv = None
            if cfg['pvar'] in ds.data_vars:
                pv = _get(cfg['pvar'])[0]
            time = pd.DatetimeIndex(ds['time'].values)
    except Exception as e:
        return None, f'{type(e).__name__}: {e}'

    ii = np.array([int(np.argmin(np.abs(flat - v))) if np.abs(flat - v).min() < 0.011 else -1 for v in np.round(np.asarray(lat, float), 2)])
    jj = np.array([int(np.argmin(np.abs(flon - v))) if np.abs(flon - v).min() < 0.011 else -1 for v in np.round(np.asarray(lon, float), 2)])

    def _regrid(a):
        out = np.full((a.shape[0], len(ii), len(jj)), np.nan, dtype=np.float32)
        okr, okc = np.where(ii >= 0)[0], np.where(jj >= 0)[0]
        out[:, okr[:, None], okc[None, :]] = a[:, ii[okr]][:, :, jj[okc]]
        return out

    return {'trend': _regrid(tr), 'trend_p': (_regrid(pv) if pv is not None else None), 'time': time}, None


def _matched_obs_period(label):
    """Baseline period of a model's clim/P90 (day suffix removed), paired with the OBS trend of that period."""
    import re
    nm = re.sub(r'\s*\([A-Za-z]{3}\)\s*$', '', str(label))
    return _clim_period_table().get(nm)


def collect_trend_pairs(day, models_data, lat, lon, mask, trend_src, suffix='', weeks=None):
    """Per-model pairs (model trend, OBS trend built with the model's baseline) for one day group."""
    trend_src = trend_src or {}
    override = globals().get('TREND_FILE_OVERRIDE', {}) or {}
    lat, lon = np.asarray(lat), np.asarray(lon)
    main_period = _clim_period_table().get('OBS')
    tmpl = globals().get('OBS_BASELINE_PATH_TEMPLATE')

    def _entry(label, color, data, why, src_name):
        e = {'label': label, 'color': color, 'lat': lat, 'lon': lon, 'trend': None, 'trend_p': None,
             'time': None, 'reason': why}
        if data is not None and weeks is not None:
            keep = data['time'].isin(pd.DatetimeIndex(weeks))
            if not keep.any():
                data, why = None, 'no week matches the evaluation weeks'
            elif not keep.all():
                print(f"  [warn] [{label}] using {int(keep.sum())} of {len(keep)} trend weeks that are common evaluation weeks "
                      f"(dropped: {', '.join(str(t.date()) for t in data['time'][~keep][:4])}{' …' if (~keep).sum() > 4 else ''})")
                data = {'trend': data['trend'][keep], 'trend_p': (None if data['trend_p'] is None else data['trend_p'][keep]),
                        'time': data['time'][keep]}
        if data is not None:
            tr, pv = data['trend'].copy(), (None if data['trend_p'] is None else data['trend_p'].copy())
            if mask is not None and mask.shape == tr.shape[-2:]:
                tr[:, ~mask] = np.nan
                if pv is not None:
                    pv[:, ~mask] = np.nan
            e.update(trend=tr, trend_p=pv, time=data['time'])
            print(f"  [{label}] trend loaded: {os.path.basename(str(src_name))} - {tr.shape[0]} weeks, valid points in week 1: {int(np.isfinite(tr[0]).sum())}"
                  + ('' if pv is not None else f"  [warn] '{_trend_cfg()['pvar']}' missing -> shown without significance"))
        else:
            e['reason'] = why
            print(f"  [info] [{label}] no trend ({why}); left blank.")
        return e

    obs_cache = {}

    def _obs_for(period):
        if period in obs_cache:
            return obs_cache[period]
        label = f'OBS {period}' if period else 'OBS'
        cands = []
        if 'OBS' in override:
            cands.append(override['OBS'].format(day=str(day).title(), period=_period_ascii(period or '')))
        if tmpl and period:
            cands.append(tmpl.format(day=str(day).title(), period=_period_ascii(period)))
        if period == main_period and trend_src.get('obs_path'):
            cands.append(trend_src['obs_path'])
        data, src, why = None, None, f'no OBS trend file for baseline {period}'
        for c in cands:
            data, why = _load_trend_file(c, lat, lon)
            if data is not None:
                src = c
                break
        e = _entry(label + suffix, '#000000', data, why, src)
        obs_cache[period] = e
        return e

    pairs = []
    mpaths = trend_src.get('model_paths', {})
    for name in models_data:
        if _is_ai_label(name):   # AI has no hindcast, hence no trend: excluded from trend figures
            continue
        path = override.get(name, mpaths.get(name))
        data, why = _load_trend_file(path, lat, lon)
        m = _entry(name + suffix, get_model_color(name), data, why, path)
        pairs.append({'label': name + suffix, 'model': m, 'obs': _obs_for(_matched_obs_period(name))})
    return pairs


def _trend_sig(e):
    """Boolean significance mask (time, ny, nx); without p, all finite values count as significant."""
    tr = e['trend']
    if e['trend_p'] is None:
        return np.isfinite(tr)
    return np.isfinite(tr) & np.isfinite(e['trend_p']) & (e['trend_p'] < _trend_cfg()['alpha'])


def _trend_week_index(e, target):
    """(index, day difference) of the week whose start is nearest the target; (None, None) beyond the matching tolerance."""
    if target is None:
        return None, None
    d = (pd.DatetimeIndex(e['time']) - pd.Timestamp(target)).days.values
    k = int(np.argmin(np.abs(d)))
    tol = int(globals().get('CROSS_GROUP_MATCH_TOLERANCE_DAYS', 4))
    return (k, int(d[k])) if abs(d[k]) <= tol else (None, None)


def _trend_sig_domain_stats(e):
    """Weekly domain mean over significant grid points and their share (%), both (time,)."""
    tr, sg = e['trend'], _trend_sig(e)
    n_valid = np.isfinite(tr).sum(axis=(1, 2))
    n_sig = sg.sum(axis=(1, 2))
    tot = np.where(sg, tr, 0.0).sum(axis=(1, 2))
    mean = np.where(n_sig > 0, tot / np.maximum(n_sig, 1), np.nan)
    frac = np.where(n_valid > 0, 100.0 * n_sig / np.maximum(n_valid, 1), np.nan)
    return mean, frac


def _trend_allweeks_fields(e):
    """All-week mean maps: main = mean of significant values, faded = plain mean at points never significant."""
    tr, sg = e['trend'], _trend_sig(e)
    n_sig = sg.sum(axis=0)
    n_fin = np.isfinite(tr).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        main = np.where(n_sig > 0, np.where(sg, tr, 0.0).sum(axis=0) / np.maximum(n_sig, 1), np.nan)
        plain = np.where(n_fin > 0, np.where(np.isfinite(tr), tr, 0.0).sum(axis=0) / np.maximum(n_fin, 1), np.nan)
        frac = np.where(n_fin > 0, n_sig / np.maximum(n_fin, 1), np.nan)
    faded = np.where(n_sig == 0, plain, np.nan)
    return main, faded, frac


def _trend_entry_ij(e, plat, plon):
    return _nearest_scalar_index(plat, e['lat']), _nearest_scalar_index(plon, e['lon'])


def _trend_rc():
    # Large fonts so the figure stays readable when shrunk onto a slide.
    return plt.rc_context({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 12,
                           'ytick.labelsize': 12, 'legend.fontsize': 12})


def _trend_grid_shape(n):
    cols = 1 if n == 1 else 2
    return int(np.ceil(n / cols)), cols


def _draw_trend_series(ax, e, plat, plon, ls='-'):
    """Trend line at point (plat, plon): filled markers significant, open markers not; returns (lat, lon)."""
    c = e['color']
    i, j = _trend_entry_ij(e, plat, plon)
    x, y, sg = e['time'], e['trend'][:, i, j], _trend_sig(e)[:, i, j]
    ax.plot(x, y, color=c, ls=ls, lw=1.6, alpha=0.6)
    ax.plot(x[sg], y[sg], 'o', color=c, ms=5)
    ns_ = np.isfinite(y) & ~sg
    ax.plot(x[ns_], y[ns_], 'o', mfc='white', mec=c, mew=1.2, ms=5, alpha=0.8)
    return float(e['lat'][i]), float(e['lon'][j])


def _trend_month_axis(ax):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))


def plot_trend_point_timeseries(pairs, plat, plon, save_dir, target=None):
    """Weekly trend at a point: one panel per model with its baseline-matched OBS."""
    from matplotlib.lines import Line2D
    cfg = _trend_cfg()
    nr, nc = _trend_grid_shape(len(pairs))
    with _trend_rc():
        fig, axes = plt.subplots(nr, nc, figsize=(6.4 * nc, 4.4 * nr), squeeze=False, sharey=True)
        shown = None
        for k, pr in enumerate(pairs):
            ax = axes[k // nc][k % nc]
            for e in (pr['obs'], pr['model']):
                if e['trend'] is not None:
                    shown = _draw_trend_series(ax, e, plat, plon)
            ax.plot([], [], color='#000000', lw=1.6, label=pr['obs']['label'])
            ax.plot([], [], color=pr['model']['color'], lw=1.6, label=pr['model']['label'] + ('' if pr['model']['trend'] is not None else ' (no data)'))
            if target is not None:
                ax.axvline(pd.Timestamp(target), color='gray', ls=':', lw=1.2)
            ax.axhline(0, color='gray', lw=1, alpha=0.6)
            _trend_month_axis(ax)
            ax.grid(True, ls='--', alpha=0.4)
            ax.legend(loc='best', frameon=False)
            sns.despine(ax=ax)
            if k % nc == 0:
                ax.set_ylabel(f'trend ({_trend_unit_label()})')
        for k in range(len(pairs), nr * nc):
            axes[k // nc][k % nc].axis('off')
        h = [Line2D([], [], marker='o', ls='', color='k', label=f'p < {cfg["alpha"]:g}'),
             Line2D([], [], marker='o', ls='', mfc='white', mec='k', label=f'p ≥ {cfg["alpha"]:g}')]
        fig.legend(handles=h, loc='lower center', ncol=2, frameon=False)
        where = f' — {shown[0]:.2f}°N, {shown[1]:.2f}°E' if shown else ''
        fig.suptitle(f'[{VAR_LABEL} {LEAD_WEEK_LABEL}] Trend vs Week at a Point{where}', fontweight='bold', fontsize=17)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        out = os.path.join(save_dir, _pfx('trend_point_timeseries.png'))
        plt.savefig(out, dpi=220, bbox_inches='tight')
        plt.close(fig)
    return out


def _wquantiles(vals, w, qs):
    """Weighted quantiles (cumulative-weight interpolation); vals / w 1D finite, qs in 0-1."""
    o = np.argsort(vals)
    v, ww = vals[o], w[o]
    cw = (np.cumsum(ww) - 0.5 * ww) / ww.sum()
    return np.interp(qs, cw, v)


def _trend_domain_dist(e, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    """Weighted distribution of domain trends per week (all weeks, regardless of significance)."""
    tr = e['trend']
    nt, ny, nx = tr.shape
    lat = e.get('lat')
    w2 = np.ones((ny, nx))
    if LAT_WEIGHTED and lat is not None and len(lat) == ny:
        w2 = np.repeat(np.cos(np.deg2rad(np.asarray(lat, dtype=float)))[:, None], nx, axis=1)
    out = np.full((nt, len(qs)), np.nan)
    for t in range(nt):
        f = np.isfinite(tr[t])
        if f.any():
            out[t] = _wquantiles(tr[t][f].astype(float), w2[f], qs)
    return out


def plot_trend_domain_mean_timeseries(pairs, save_dir):
    """Domain-mean trend series (significant grid points) per model with the matched OBS; the strip below shows the significant share (%)."""
    cfg = _trend_cfg()
    nr, nc = _trend_grid_shape(len(pairs))
    with _trend_rc():
        fig = plt.figure(figsize=(6.4 * nc, 4.8 * nr))
        outer = fig.add_gridspec(nr, nc, hspace=0.38, wspace=0.22)
        for k, pr in enumerate(pairs):
            sub = outer[k // nc, k % nc].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
            ax, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            for e_i, e in enumerate((pr['obs'], pr['model'])):
                if e['trend'] is None:
                    continue
                mean, frac = _trend_sig_domain_stats(e)
                dist = _trend_domain_dist(e)                       # (time, 5): P10, P25, P50, P75, P90
                if globals().get('TREND_DOMAIN_SHOW_P1090', False):
                    ax.fill_between(e['time'], dist[:, 0], dist[:, 4], color=e['color'], alpha=0.10, lw=0)
                ax.fill_between(e['time'], dist[:, 1], dist[:, 3], color=e['color'], alpha=0.22, lw=0)
                ax.plot(e['time'], dist[:, 2], color=e['color'], lw=1.8, label=e['label'])
                ok = np.isfinite(mean)                              # only weeks with significant points get a marker
                # Significant-grid mean markers: diamond for OBS, circle for models.
                if e_i == 0:   # OBS: bold + (distinct from the model circles)
                    ax.plot(np.asarray(e['time'])[ok], mean[ok], ls='none', marker='+', ms=7.5, mew=2.2, color=e['color'])
                else:
                    ax.plot(np.asarray(e['time'])[ok], mean[ok], ls='none', marker='o', ms=4.8,
                            mfc=e['color'], mec='white', mew=0.6, color=e['color'])
                ax2.plot(e['time'], frac, color=e['color'], lw=1.4)
            if pr['model']['trend'] is None:
                ax.plot([], [], color=pr['model']['color'], label=pr['model']['label'] + ' (no data)')
            ax.axhline(0, color='gray', lw=1, alpha=0.6)
            ax.set_title(pr['label'], fontweight='bold', color=pr['model']['color'])
            ax.legend(loc='best', frameon=False)
            ax.tick_params(labelbottom=False)
            ax2.set_ylim(0, 100)
            _trend_month_axis(ax2)
            if k % nc == 0:
                ax.set_ylabel(f'trend ({_trend_unit_label()})')
                ax2.set_ylabel('sig. (%)')
            for a in (ax, ax2):
                a.grid(True, ls='--', alpha=0.4)
                sns.despine(ax=a)
        fig.suptitle(f'[{VAR_LABEL} {LEAD_WEEK_LABEL}] Domain Trend vs Week — median & IQR of all cells,\ndots = mean of significant cells (p < {cfg["alpha"]:g}; + OBS, ● model)',
                     fontweight='bold', fontsize=17, y=0.995)
        out = os.path.join(save_dir, _pfx('trend_domain_mean_timeseries.png'))
        plt.savefig(out, dpi=220, bbox_inches='tight')
        plt.close(fig)
    return out


def _trend_pair_map_figure(pairs, panel_fn, title, fname, cbar_label, save_dir, blank_text=None):
    """Map figure: columns = models, top row = OBS of the model's baseline, bottom row = model; panel_fn(e) -> dict."""
    cfg = _trend_cfg()
    blank_text = blank_text if blank_text is not None else {}
    grid = [[(pr['model'], panel_fn(pr['model']) if pr['model']['trend'] is not None else None) for pr in pairs],
            [(pr['obs'], panel_fn(pr['obs']) if pr['obs']['trend'] is not None else None) for pr in pairs]]
    vals = [np.abs(p[k]).ravel() for row in grid for _, p in row if p for k in ('main', 'faded') if p.get(k) is not None]
    vals = np.concatenate(vals) if vals else np.array([])
    vals = vals[np.isfinite(vals)]
    vmax = float(np.nanpercentile(vals, 98)) if vals.size else 1.0
    vmax = vmax if vmax > 0 else 1.0
    cmap = SNS_DIVERGING_CMAP.copy()
    cmap.set_bad((0, 0, 0, 0))
    gray = mcolors.ListedColormap(['lightgray'])
    gray.set_bad((0, 0, 0, 0))

    n = len(pairs)
    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 7.8), subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
    axes = np.asarray(axes).reshape(2, n)
    im = None
    for r in range(2):
        for c in range(n):
            ax = axes[r, c]
            e, p = grid[r][c]
            lat, lon = np.asarray(e['lat'], float), np.asarray(e['lon'], float)
            dlat, dlon = abs(lat[1] - lat[0]) / 2, abs(lon[1] - lon[0]) / 2
            ax.set_extent([lon.min() - dlon, lon.max() + dlon, lat.min() - dlat, lat.max() + dlat], crs=ccrs.PlateCarree())
            ax.coastlines()
            if p is None:
                ax.text(0.5, 0.5, blank_text.get(e['label'], 'no trend data'), transform=ax.transAxes, ha='center',
                        va='center', fontsize=12, color='gray')
                ax.set_title(e['label'], fontweight='bold', color=e['color'], fontsize=15)
                continue
            main, faded = p['main'], p['faded']
            valid = np.isfinite(main) | (np.isfinite(faded) if faded is not None else False)
            kw = dict(shading='auto', transform=ccrs.PlateCarree())
            ax.pcolormesh(lon, lat, np.where(valid, np.nan, 0.0), cmap=gray, vmin=0, vmax=1, **kw)
            if faded is not None:
                ax.pcolormesh(lon, lat, faded, cmap=cmap, vmin=-vmax, vmax=vmax, alpha=cfg['fade'], **kw)
            im2 = ax.pcolormesh(lon, lat, main, cmap=cmap, vmin=-vmax, vmax=vmax, **kw)
            im = im if im is not None else im2
            if p.get('stip') is not None and p['stip'].any():
                LON, LAT = np.meshgrid(lon, lat)
                ax.plot(LON[p['stip']], LAT[p['stip']], 'o', color=globals().get('TREND_STIPPLE_COLOR', '#808080'), mec='white', mew=0.4,
                        ms=3.2, transform=ccrs.PlateCarree())
            ax.set_title(f"{e['label']}\n{p['sub']}", fontweight='bold', color=e['color'], fontsize=14)
    if im is None:
        plt.close(fig)
        return None
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation='horizontal', fraction=0.045, pad=0.03, aspect=45, extend='both')
    cbar.set_label(cbar_label, fontsize=13)
    _suptitle_above_panels(fig, f'[{VAR_LABEL} {LEAD_WEEK_LABEL}] {title}', fontsize=20, fontweight='bold')
    out = os.path.join(save_dir, _pfx(fname))
    plt.savefig(out, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return out


def plot_trend_map_week(pairs, save_dir, target):
    """Trend map of the reference week (start date target; nearest week for other day groups)."""
    cfg = _trend_cfg()
    blank = {}

    def _panel(e):
        w, off = _trend_week_index(e, target)
        if w is None:
            blank[e['label']] = f'no week within ±{globals().get("CROSS_GROUP_MATCH_TOLERANCE_DAYS", 4)} d'
            return None
        tr, sg = e['trend'][w], _trend_sig(e)[w]
        n_fin = int(np.isfinite(tr).sum())
        pct = 100.0 * int(sg.sum()) / n_fin if n_fin else float('nan')
        off_txt = '' if off == 0 else f' ({off:+d}d)'
        return {'main': np.where(sg, tr, np.nan), 'faded': np.where(~sg & np.isfinite(tr), tr, np.nan),
                'sub': f"{e['time'][w]:%m-%d}{off_txt} · sig. {pct:.0f}%"}

    return _trend_pair_map_figure(
        pairs, _panel, f'Trend Map — the week beginning {pd.Timestamp(target):%m-%d}', 'trend_map_week.png',
        f'{VAR_LABEL} trend ({_trend_unit_label()})  —  faded: p ≥ {cfg["alpha"]:g}', save_dir, blank_text=blank)


def plot_trend_map_allweeks(pairs, save_dir):
    """All-week mean trend map (significant values only; points never significant show the faded mean)."""
    cfg = _trend_cfg()

    def _panel(e):
        main, faded, frac = _trend_allweeks_fields(e)
        stip = np.isfinite(frac) & (frac >= cfg['stip'])
        n_fin = int(np.isfinite(frac).sum())
        pct = 100.0 * float(np.nanmean(frac)) if n_fin else float('nan')
        return {'main': main, 'faded': faded, 'stip': stip, 'sub': f"{e['trend'].shape[0]} wks · sig. wks {pct:.0f}%"}

    return _trend_pair_map_figure(
        pairs, _panel, 'All-Week Mean Trend (significant weeks only)', 'trend_map_allweeks_sigmean.png',
        f'{VAR_LABEL} trend ({_trend_unit_label()})  —  faded: never significant; '
        f'dots: significant in ≥ {cfg["stip"] * 100:.0f}% of weeks', save_dir)


def run_trend_analysis(pairs, save_dir, plat, plon, target_date=None):
    """Save the four trend figures (point series, domain-mean series, reference-week map, all-week map); skipped without data."""
    if not globals().get('RUN_TREND', True):
        return []
    ents = [e for pr in pairs for e in (pr['model'], pr['obs']) if e['trend'] is not None]
    if not ents:
        print("[info] no data with a trend variable; skipping the trend analysis.")
        return []
    cfg_date = _trend_cfg()['date']
    target = pd.Timestamp(cfg_date) if cfg_date else (pd.Timestamp(target_date) if target_date is not None else None)
    if target is None:
        target = ents[0]['time'][min(30, len(ents[0]['time']) - 1)]
    _TREND_STATE['target'] = target
    print(f"  trend map reference week start: {target.date()}" + (" (config.TREND_WEEK_DATE)" if cfg_date else " (same date as the example week)"))
    outs = []
    for fn in (lambda: plot_trend_point_timeseries(pairs, plat, plon, save_dir, target),
               lambda: plot_trend_domain_mean_timeseries(pairs, save_dir),
               lambda: plot_trend_map_week(pairs, save_dir, target),
               lambda: plot_trend_map_allweeks(pairs, save_dir)):
        try:
            outs.append(fn())
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"[warn] error in a trend figure; skipped: {type(ex).__name__}: {ex}")
    outs = [o for o in outs if o]
    print(f"Trend figures saved ({len(outs)}): {save_dir}")
    return outs


def run_trend_all_groups(group_results, main_day, save_dir, point_i, point_j):
    """Trend figures for the combined (ALL) folder, all day groups in one figure."""
    ref = group_results[main_day]
    plat, plon = float(ref['lat'][point_i]), float(ref['lon'][point_j])
    pairs = []
    for day in sorted(group_results, key=lambda d: (d != main_day, d)):
        res = group_results[day]
        pairs += collect_trend_pairs(day, res['models_data'], res['lat'], res['lon'], res.get('mask'),
                                     res.get('trend_src'), suffix=('' if day == main_day else f'({day})'),
                                     weeks=res['common_weeks'])
    return run_trend_analysis(pairs, save_dir, plat, plon, target_date=ref['common_weeks'][ref['week_idx']])


def build_report_manifest(point_i, point_j, week_idx, include_examples=True):
    """PNG file names produced in this run with English captions for the dashboard / report."""
    core = [
        ('performance_comparison_table.png', ''),
        # ('performance_comparison_table.png', 'Performance Comparison Table (Pooled Metrics)'),
        ('radar_pooled_metrics.png', 'Skill Metrics — Radar Comparison'),
        ('ranking_summary_type.png', 'Model Ranking — Deterministic vs Probabilistic'),
        ('ranking_summary_attribute.png', 'Model Ranking — Mean accuracy / Ensemble skill / Extreme event'),
        ('baseline_event_rate_table.png', f'Climatology/{PTAG} Baseline & {EVT} Event Frequency'),
        ('weekly_metrics_timeseries.png', 'Weekly Skill Metrics — Timeseries'),
        ('weekly_metrics_heatmap.png', 'Weekly Skill Metrics — Heatmap'),
        ('skill_map_RMSE.png', 'Skill Map — RMSE'),
        ('skill_map_ACC.png', 'Skill Map — ACC'),
        ('skill_map_CRPSS.png', f"Skill Map — {METRIC_DISPLAY_NAMES['CRPSS']}"),
        ('skill_map_BSS.png', f"Skill Map — {METRIC_DISPLAY_NAMES['BSS']}"),
        ('skill_map_FSS.png', f'Skill Map — {FSS_LABEL}'),
        ('skill_map_CSI.png', f'Skill Map — CSI ({EVT})'),
        ('spread_vs_rmse_timeseries.png', 'Ensemble Spread vs RMSE'),
        ('rank_histogram.png', 'Rank Histogram'),
        (f'extreme_week_member_frequency_p{PERCENTILE}.png', f'Annual Extreme Week Frequency (all ensembles, {EVT})'),
        (f'extreme_week_member_mean_intensity_p{PERCENTILE}.png', f'Annual Mean Extreme-Week Intensity (all ensembles, {EVT})'),
        (f'extreme_week_member_max_intensity_p{PERCENTILE}.png', f'Annual Max Extreme-Week Intensity (all ensembles, {EVT})'),
        (f'extreme_week_frequency_p{PERCENTILE}.png', f'Annual Extreme Week Frequency (ensemble mean, {EVT})'),
        (f'extreme_week_mean_intensity_p{PERCENTILE}.png', f'Annual Mean Extreme-Week Intensity (ensemble mean, {EVT})'),
        (f'extreme_week_max_intensity_p{PERCENTILE}.png', f'Annual Max Extreme-Week Intensity (ensemble mean, {EVT})'),
    ]
    if not include_examples:
        return _pfx_manifest(core)
    # Four figures for a specific grid point or week, always last.
    single_case_examples = [
        (f'week{week_idx + 1:02d}_panel.png', f'Example — Week {week_idx + 1} Multi-Model Panel'),
        (f'pointA_{point_i}_{point_j}_climatology.png', f'Example — Point Climatology & {PTAG} Threshold'),
        (f'pointA_{point_i}_{point_j}_anomaly_timeseries.png', 'Example — Point Anomaly Timeseries'),
        (f'pointA_{point_i}_{point_j}_dep90_timeseries.png', f'Example — Point {DEP_DESC[0].upper() + DEP_DESC[1:]}'),
    ]
    return _pfx_manifest(core + single_case_examples)


def _core_ens_last(core, examples=None):
    """Order the slides in two parts (A: climate context, B: forecast performance)."""
    a_prefix = ('A · ',)
    part_a = [sl for sl in core if str(sl.get('title', '')).startswith(a_prefix)]
    # Order: 'all ensembles' extreme statistics, then 'ensemble mean' extreme statistics.
    part_b = [sl for sl in core if sl not in part_a]
    sec_a = {'title': 'Part A — Climate Context of the Target Year',
             'note': 'How extreme was the year (OBS vs climatology), and how well do the models reproduce the extreme-week '
                     'statistics and long-term trends?',
             'files': [], 'style': 'section'}
    sec_b = {'title': 'Part B — Forecast Performance',
             'note': 'How skillful are the weekly forecasts? Scores, skill maps, weekly variability, ensemble diagnostics and case studies.',
             'files': [], 'style': 'section'}
    return [sec_a] + part_a + _trend_layout_slides() + [sec_b] + part_b + list(examples or [])


def _trend_layout_slides():
    """Two trend slides: all-week mean map and point / domain-mean series (the reference-week map is saved as PNG only)."""
    if not globals().get('RUN_TREND', True):
        return []
    a = float(globals().get('TREND_P_THRESHOLD', 0.05))
    per = globals().get('TREND_PER', 10)
    return [
        {'title': 'A · Trend Map: All-Week Mean',
         'note': f'Slope per {per} yr, mean of significant weeks · faded: never significant · dots: significant in most weeks · top: model, bottom: OBS',
         'files': ['trend_map_allweeks_sigmean.png'], 'style': 'grid'},
        {'title': 'A · Trend vs Week: Point & Domain',
         'note': f'Per {per} yr · filled: p < {a:g} · domain: median & IQR of all cells, dots = mean of significant cells · model vs OBS of its baseline period',
         'files': ['trend_point_timeseries.png', 'trend_domain_mean_timeseries.png'], 'style': 'grid'},
    ]


def build_report_layout(point_i, point_j, week_idx, point_lat=None, point_lon=None, include_examples=True):
    """Page-by-page layout of the PDF/PPTX report: dicts with 'title', 'files', 'style' and optional 'note'."""
    core = [
        {'title': f'A · Baseline Period & {EVT} Event Rate',
         'files': ['baseline_event_rate_table.png'],
         'style': 'grid'},
        {'title': 'A · OBS Extreme Weeks vs Climatology',
         'files': [f'obs_extreme_vs_climatology_p{PERCENTILE}.png'], 'style': 'grid'},
        {'title': 'A · Extreme Weeks: Frequency & Intensity (All Ensembles)',
         'files': [f'extreme_week_member_frequency_p{PERCENTILE}.png', f'extreme_week_member_mean_intensity_p{PERCENTILE}.png',
                   f'extreme_week_member_max_intensity_p{PERCENTILE}.png'],
         'style': 'top_bottom_same_width'},
        {'title': 'B · Performance Summary: Table & Radar',
         'files': ['performance_comparison_table.png', 'radar_pooled_metrics.png'],
         'style': 'top_one_bottom_one_big'},
        {'title': 'B · Model Ranking (Borda Score)',
         'files': ['ranking_summary_type.png', 'ranking_summary_attribute.png'],
         'style': 'top_bottom_equal'},
        {'title': 'B · Weekly Skill: Timeseries & Heatmap',
         'files': ['weekly_metrics_timeseries.png', 'weekly_metrics_heatmap.png'], 'style': 'grid'},
        {'title': 'B · Skill Maps: Deterministic (RMSE, ACC, CSI)', 'files': ['skill_map_group_deterministic.png'], 'style': 'grid'},
        {'title': f"B · Skill Maps: Probabilistic ({METRIC_DISPLAY_NAMES['CRPSS']}, {METRIC_DISPLAY_NAMES['BSS']}, {FSS_LABEL})",
         'files': ['skill_map_group_probabilistic.png'], 'style': 'grid'},
        {'title': 'B · Ensemble Reliability: Spread vs RMSE & Rank Histogram',
         'files': ['spread_vs_rmse_timeseries.png', 'rank_histogram.png'], 'style': 'top_bottom_same_width'},
        {'title': 'B · FSS vs Neighborhood Size',
         'files': [f'fss_vs_neighborhood_p{PERCENTILE}.png'], 'style': 'center_scaled'},
    ]
    if not include_examples:
        return _pfx_layout(_core_ens_last(core))
    loc_str = f' ({point_lat:.2f}°N, {point_lon:.2f}°E)' if point_lat is not None and point_lon is not None else ''
    examples = [
        {'title': f'B · Example: Week {week_idx + 1} Multi-Model Panel',
         'files': [f'week{week_idx + 1:02d}_panel.png'], 'style': 'grid'},
        {'title': f'B · Example: Point Timeseries{loc_str}',
         'files': [f'pointA_{point_i}_{point_j}_climatology.png',
                   f'pointA_{point_i}_{point_j}_anomaly_timeseries.png',
                   f'pointA_{point_i}_{point_j}_dep90_timeseries.png'],
         'style': 'left_one_right_two'},
    ]
    return _pfx_layout(_core_ens_last(core, examples))


def build_report_manifest_all(point_i, point_j, week_idx, include_examples=True):
    """Manifest (file names + captions) for the combined (ALL) dashboard / report."""
    core = [
        ('performance_comparison_table.png', ''),
        ('radar_pooled_metrics.png', 'Skill Metrics — Radar Comparison'),
        ('ranking_summary_type.png', 'Model Ranking — Deterministic vs Probabilistic'),
        ('ranking_summary_attribute.png', 'Model Ranking — Mean accuracy / Ensemble skill / Extreme event'),
        ('baseline_event_rate_table.png', f'Climatology/{PTAG} Baseline & {EVT} Event Frequency'),
        ('baseline_sensitivity_metrics.png', 'Baseline-Period Sensitivity — Metrics'),
        ('baseline_sensitivity_ranking.png', 'Baseline-Period Sensitivity — Rank Change'),
        ('weekly_metrics_timeseries.png', 'Weekly Skill Metrics — Timeseries'),
        ('weekly_metrics_heatmap.png', 'Weekly Skill Metrics — Heatmap'),
        ('skill_map_RMSE.png', 'B · Skill Map: RMSE'),
        ('skill_map_ACC.png', 'B · Skill Map: ACC'),
        ('skill_map_CRPSS.png', f"B · Skill Map: {METRIC_DISPLAY_NAMES['CRPSS']}"),
        ('skill_map_BSS.png', f"B · Skill Map: {METRIC_DISPLAY_NAMES['BSS']}"),
        ('skill_map_FSS.png', f'B · Skill Map: {FSS_LABEL}'),
        ('skill_map_CSI.png', 'B · Skill Map: CSI'),
        ('spread_vs_rmse_timeseries.png', 'B · Ensemble Spread vs RMSE'),
        ('rank_histogram.png', 'B · Rank Histogram'),
        (f'extreme_week_member_frequency_p{PERCENTILE}.png', f'Annual Extreme Week Frequency (all ensembles, {EVT})'),
        (f'extreme_week_member_mean_intensity_p{PERCENTILE}.png', f'Annual Mean Extreme-Week Intensity (all ensembles, {EVT})'),
        (f'extreme_week_member_max_intensity_p{PERCENTILE}.png', f'Annual Max Extreme-Week Intensity (all ensembles, {EVT})'),
        (f'extreme_week_frequency_p{PERCENTILE}.png', f'Annual Extreme Week Frequency (ensemble mean, {EVT})'),
        (f'extreme_week_mean_intensity_p{PERCENTILE}.png', f'Annual Mean Extreme-Week Intensity (ensemble mean, {EVT})'),
        (f'extreme_week_max_intensity_p{PERCENTILE}.png', f'Annual Max Extreme-Week Intensity (ensemble mean, {EVT})'),
    ]
    if not include_examples:
        return _pfx_manifest(core)
    single_case_examples = [
        (f'week{week_idx + 1:02d}_panel.png', f'B · Example: Week {week_idx + 1} Multi-Model Panel'),
        (f'pointA_{point_i}_{point_j}_climatology.png',
         f'Example — Point Climatology & {PTAG} Threshold'),
        (f'pointA_{point_i}_{point_j}_anomaly_timeseries.png',
         'Example — Point Anomaly Timeseries'),
        (f'pointA_{point_i}_{point_j}_dep90_timeseries.png',
         f'Example — Point {DEP_DESC[0].upper() + DEP_DESC[1:]}'),
    ]
    return _pfx_manifest(core + single_case_examples)


def build_report_layout_all(point_i, point_j, week_idx, point_lat=None, point_lon=None, include_examples=True):
    """Page layout for the combined (ALL) PDF/PPTX report (same format as build_report_layout)."""
    core = [
        {'title': f'A · Baseline Period & {EVT} Event Rate',
         'files': ['baseline_event_rate_table.png'],
         'style': 'grid'},
        {'title': 'A · OBS Extreme Weeks vs Climatology',
         'files': [f'obs_extreme_vs_climatology_p{PERCENTILE}.png'], 'style': 'grid'},
        {'title': 'A · Extreme Weeks: Frequency & Intensity (All Ensembles)',
         'files': [f'extreme_week_member_frequency_p{PERCENTILE}.png', f'extreme_week_member_mean_intensity_p{PERCENTILE}.png',
                   f'extreme_week_member_max_intensity_p{PERCENTILE}.png'],
         'style': 'top_bottom_same_width'},
        {'title': 'B · Performance Summary: Table & Radar',
         'files': ['performance_comparison_table.png', 'radar_pooled_metrics.png'],
         'style': 'top_one_bottom_one_big'},
        {'title': 'B · Model Ranking (Borda Score)',
         'files': ['ranking_summary_type.png', 'ranking_summary_attribute.png'],
         'style': 'top_bottom_equal'},
        {'title': 'B · Baseline-Period Sensitivity',
         'files': ['baseline_sensitivity_metrics.png', 'baseline_sensitivity_ranking.png'],
         'style': 'top_bottom_equal'},
        {'title': 'B · Weekly Skill: Timeseries & Heatmap',
         'files': ['weekly_metrics_timeseries.png', 'weekly_metrics_heatmap.png'], 'style': 'grid'},
        {'title': 'B · Skill Maps: Deterministic (RMSE, ACC, CSI)', 'files': ['skill_map_group_deterministic.png'], 'style': 'grid'},
        {'title': f"B · Skill Maps: Probabilistic ({METRIC_DISPLAY_NAMES['CRPSS']}, {METRIC_DISPLAY_NAMES['BSS']}, {FSS_LABEL})",
         'files': ['skill_map_group_probabilistic.png'], 'style': 'grid'},
        {'title': 'B · Ensemble Reliability: Spread vs RMSE & Rank Histogram',
         'files': ['spread_vs_rmse_timeseries.png', 'rank_histogram.png'], 'style': 'top_bottom_same_width'},
        {'title': 'B · FSS vs Neighborhood Size',
         'files': [f'fss_vs_neighborhood_p{PERCENTILE}.png'], 'style': 'center_scaled'},
    ]
    if not include_examples:
        return _pfx_layout(_core_ens_last(core))
    loc_str = f' ({point_lat:.2f}°N, {point_lon:.2f}°E)' if point_lat is not None and point_lon is not None else ''
    examples = [
        {'title': f'B · Example: Week {week_idx + 1} Multi-Model Panel',
         'files': [f'week{week_idx + 1:02d}_panel.png'], 'style': 'grid'},
        {'title': f'B · Example: Point Timeseries{loc_str}',
         'files': [f'pointA_{point_i}_{point_j}_climatology.png',
                   f'pointA_{point_i}_{point_j}_anomaly_timeseries.png',
                   f'pointA_{point_i}_{point_j}_dep90_timeseries.png'],
         'style': 'left_one_right_two'},
    ]
    return _pfx_layout(_core_ens_last(core, examples))


def _output_tag():
    """Tag for report / dashboard file names: target year + variable."""
    return f'{TARGET_YEAR}_{VAR_LABEL}'


def _dashboard_row_groups():
    """DASHBOARD_ROW_GROUPS: [(file list, number of columns), ...]."""
    return [
        ([_pfx('performance_comparison_table.png'), _pfx('radar_pooled_metrics.png')], 2),
        ([_pfx('ranking_summary_type.png'), _pfx('ranking_summary_attribute.png')], 2),
        ([_pfx('baseline_event_rate_table.png')], 1),
        ([_pfx('weekly_metrics_timeseries.png'), _pfx('weekly_metrics_heatmap.png')], 2),
        ([_pfx('skill_map_RMSE.png'), _pfx('skill_map_ACC.png'), _pfx('skill_map_CRPSS.png'),
          _pfx('skill_map_BSS.png'), _pfx('skill_map_FSS.png'), _pfx('skill_map_CSI.png')], 3),
        ([_pfx('rank_histogram.png'), _pfx('spread_vs_rmse_timeseries.png')], 2),
        ([_pfx(f'extreme_week_member_frequency_p{PERCENTILE}.png'),
          _pfx(f'extreme_week_member_mean_intensity_p{PERCENTILE}.png'),
          _pfx(f'extreme_week_member_max_intensity_p{PERCENTILE}.png')], 3),
    ]


def _dashboard_row_groups_all():
    """Row groups of the combined dashboard (same content as _dashboard_row_groups)."""
    return [
        ([_pfx('performance_comparison_table.png'), _pfx('radar_pooled_metrics.png')], 2),
        ([_pfx('ranking_summary_type.png'), _pfx('ranking_summary_attribute.png')], 2),
        ([_pfx('baseline_event_rate_table.png')], 1),
        ([_pfx('weekly_metrics_timeseries.png'), _pfx('weekly_metrics_heatmap.png')], 2),
        ([_pfx('skill_map_RMSE.png'), _pfx('skill_map_ACC.png'), _pfx('skill_map_CRPSS.png'),
          _pfx('skill_map_BSS.png'), _pfx('skill_map_FSS.png'), _pfx('skill_map_CSI.png')], 3),
        ([_pfx('rank_histogram.png'), _pfx('spread_vs_rmse_timeseries.png')], 2),
        ([_pfx(f'extreme_week_member_frequency_p{PERCENTILE}.png'),
          _pfx(f'extreme_week_member_mean_intensity_p{PERCENTILE}.png'),
          _pfx(f'extreme_week_member_max_intensity_p{PERCENTILE}.png')], 3),
    ]


def create_summary_dashboard(save_dir, manifest, ai_model, out_name=None, row_groups=None):
    """Collect the existing PNGs of the manifest into one dashboard image (no recomputation)."""
    out_name = out_name or 'summary_dashboard.png'
    row_groups = row_groups if row_groups is not None else _dashboard_row_groups()
    available = {fn: title for fn, title in manifest if os.path.exists(os.path.join(save_dir, fn))}
    if not available:
        print("[warn] No figures found to build the summary dashboard.")
        return None

    # Keep only existing files per group; skip groups without any.
    groups = []
    for fns, n_cols in row_groups:
        items = [(fn, available[fn]) for fn in fns if fn in available]
        if items:
            groups.append((items, n_cols))
    if not groups:
        print("[warn] No figures found to build the summary dashboard.")
        return None

    from PIL import Image

    def _img_aspect(fn):  # aspect ratio w/h
        with Image.open(os.path.join(save_dir, fn)) as im:
            w, h = im.size
        return w / h

    BASE_COL_WIDTH_IN = 6.2  # base width of one column (in)
    HEIGHT_UNIT_IN = 2.6     # height (in) for height_ratio 1.0

    def _row_height_ratio(fns, col_width_in):
        needed_in = max(col_width_in / _img_aspect(fn) for fn in fns)
        return needed_in / HEIGHT_UNIT_IN

    fig_n_cols = max(n_cols for _, n_cols in groups)

    group_specs = []  # (items, n_cols, n_rows, row_height_ratios)
    for items, n_cols in groups:
        n_rows = int(np.ceil(len(items) / n_cols))
        col_width_in = BASE_COL_WIDTH_IN * fig_n_cols / n_cols
        row_ratios = [
            _row_height_ratio([fn for fn, _ in items[r * n_cols:(r + 1) * n_cols]], col_width_in)
            for r in range(n_rows)
        ]
        group_specs.append((items, n_cols, n_rows, row_ratios))

    group_height_ratios = [sum(spec[3]) for spec in group_specs]
    SPACER_HEIGHT_RATIO = 0.45
    n_groups = len(group_specs)
    outer_height_ratios = []
    for gi, hr in enumerate(group_height_ratios):
        outer_height_ratios.append(hr)
        if gi != n_groups - 1:
            outer_height_ratios.append(SPACER_HEIGHT_RATIO)

    fig = plt.figure(figsize=(BASE_COL_WIDTH_IN * fig_n_cols, HEIGHT_UNIT_IN * sum(outer_height_ratios)))
    outer = fig.add_gridspec(len(outer_height_ratios), 1, height_ratios=outer_height_ratios,
                              top=0.93, bottom=0.02, left=0.02, right=0.98, hspace=0.0)

    TITLE_COLOR = 'maroon'
    ITEM_TITLE_FONTSIZE = 11 * 1.5

    content_row_idx = list(range(0, len(outer_height_ratios), 2))  # 0, 2, 4, ... (spacer rows are odd)
    for gi, (items, n_cols, n_rows, row_ratios) in enumerate(group_specs):
        row_idx = content_row_idx[gi]
        sub_gs = outer[row_idx, 0].subgridspec(n_rows, n_cols, height_ratios=row_ratios, hspace=0.40, wspace=0.04)
        for k, (fn, title) in enumerate(items):
            ax = fig.add_subplot(sub_gs[k // n_cols, k % n_cols])
            ax.imshow(plt.imread(os.path.join(save_dir, fn)), aspect='equal')
            ax.axis('off')
            ax.set_title(title, fontsize=ITEM_TITLE_FONTSIZE, fontweight='bold', color=TITLE_COLOR)

    top, bottom = 0.93, 0.02
    total_h = sum(outer_height_ratios)
    y = top
    row_spans = []  # (row_top, row_bottom) for every outer row, content and spacer
    for hr in outer_height_ratios:
        y_next = y - (hr / total_h) * (top - bottom)
        row_spans.append((y, y_next))
        y = y_next
    spacer_row_idx = list(range(1, len(outer_height_ratios), 2))
    for ri in spacer_row_idx:
        y_top, y_bottom = row_spans[ri]
        y_mid = (y_top + y_bottom) / 2
        fig.add_artist(plt.Line2D([0.02, 0.98], [y_mid, y_mid], transform=fig.transFigure,
                                   color='#c0c0c0', linewidth=1.3))

    fig.suptitle(
        f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Model Performance Comparison Summary{_input_model_note(ai_model.label, sep=" — My model: ").replace("Input model: ", "")}',
        fontsize=30, fontweight='bold', y=0.985)
    out_path = os.path.join(save_dir, _pfx(out_name))
    plt.savefig(out_path, dpi=220, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"Summary dashboard saved: {out_path}")
    return out_path


PDF_TITLE_STYLE = dict(x=0.012, y=0.985, ha='left', va='top', fontsize=24, fontweight='heavy', color='maroon')
PDF_TITLE_MIN_FONTSIZE = 16       # a long title is shrunk to fit one line, down to this size
PDF_SUB_FONTSIZE, PDF_SUB_MIN_FONTSIZE = 12.5, 9.5   # slide subtitle (note / baseline line): one line if possible
PDF_HEADER_GAP = 0.012            # gap (page fraction) between the header text and the figures
REPORT_COL_GAP = 0.03
PDF_PAGE_SIZE = (13.333, 7.5)
PDF_PAGE_DPI = 220
PDF_MAX_BYTES = int(globals().get('PDF_MAX_MB', 15) * 1024 * 1024)   # config.PDF_MAX_MB; lower dpi only above this size
PDF_DPI_FALLBACKS = (190, 165, 145, 125, 110, 95, 80)


TOP_BOTTOM_BIG_HEIGHT_RATIOS = (0.38, 0.62)


_PDF_IMG_SCALE = {'v': 1.0}   # set by _build(dpi) to dpi / PDF_PAGE_DPI (1.0 = original resolution)


def _pdf_imread(path):
    """Read a PNG; downsample the array itself when the fallback dpi is used to meet the size limit."""
    arr = plt.imread(path)
    if arr.ndim == 3 and arr.shape[2] == 4:   # drop the alpha channel: same look, smaller PDF
        arr = arr[..., :3]
    k = _PDF_IMG_SCALE['v']
    if k < 0.999:
        from PIL import Image
        im = Image.fromarray((arr * 255).astype('uint8') if arr.dtype != 'uint8' else arr)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        import numpy as _np
        arr = _np.asarray(im)
    return arr


CENTER_SCALED_RATIO = globals().get('CENTER_SCALED_RATIO', 0.6)   # 'center_scaled' style: ratio to the full-fit size


def _fit_one_line(fig, txt, max_frac, min_size):
    """Shrink a text artist until it fits within max_frac of the page width (one line). Returns True if it fits."""
    r = fig.canvas.get_renderer()
    W = fig.get_figwidth() * fig.dpi
    while txt.get_window_extent(r).width > max_frac * W and txt.get_fontsize() > min_size:
        txt.set_fontsize(txt.get_fontsize() - 0.5)
    return txt.get_window_extent(r).width <= max_frac * W


def _pdf_header(fig, title, sub=None):
    """Slide title (+ optional subtitle) at the top-left, each on one line when possible.
    Returns the page fraction where the figures may start (just below the header)."""
    import textwrap
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not hasattr(fig.canvas, 'get_renderer'):
        FigureCanvasAgg(fig)
    x, w = PDF_TITLE_STYLE['x'], 1 - 2 * PDF_TITLE_STYLE['x']
    t = fig.text(**{k: v for k, v in PDF_TITLE_STYLE.items()}, s=title)
    _fit_one_line(fig, t, w, PDF_TITLE_MIN_FONTSIZE)
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y = inv.transform((0, t.get_window_extent(r).y0))[1]
    if sub:
        st = fig.text(x, y - 0.006, sub, ha='left', va='top', fontsize=PDF_SUB_FONTSIZE, color='dimgray')
        if not _fit_one_line(fig, st, w, PDF_SUB_MIN_FONTSIZE):   # still too long at the smallest size: wrap
            st.set_text(textwrap.fill(sub, width=int(len(sub) * w * fig.get_figwidth() * fig.dpi
                                                     / st.get_window_extent(r).width)))
        y = inv.transform((0, st.get_window_extent(r).y0))[1]
    return y - PDF_HEADER_GAP


def _pdf_render_page(fig, existing_paths, style, top=0.82):
    """Place 1-3 images on one PDF page figure according to style, below the page fraction `top`."""
    if style == 'left_one_right_two' and len(existing_paths) == 3:
        gs = fig.add_gridspec(2, 2, wspace=REPORT_COL_GAP, hspace=REPORT_COL_GAP)
        ax_left = fig.add_subplot(gs[:, 0])
        ax_left.imshow(_pdf_imread(existing_paths[0]))
        ax_left.axis('off')
        ax_top_right = fig.add_subplot(gs[0, 1])
        ax_top_right.imshow(_pdf_imread(existing_paths[1]))
        ax_top_right.axis('off')
        ax_bot_right = fig.add_subplot(gs[1, 1])
        ax_bot_right.imshow(_pdf_imread(existing_paths[2]))
        ax_bot_right.axis('off')
    elif style == 'center_scaled' and len(existing_paths) >= 1:
        # Draw one figure at CENTER_SCALED_RATIO (default 3/5) of the full size, centered in the figure area.
        arr = _pdf_imread(existing_paths[0])
        pw, ph = PDF_PAGE_SIZE
        avail_w, avail_h = 0.96 * pw, (top - 0.02) * ph
        asp = arr.shape[1] / arr.shape[0]
        W = min(avail_w, avail_h * asp) * CENTER_SCALED_RATIO
        H = W / asp
        ax_c = fig.add_axes([(1 - W / pw) / 2, 0.02 + ((top - 0.02) - H / ph) / 2, W / pw, H / ph])
        ax_c.imshow(arr)
        ax_c.axis('off')
    elif style == 'top_bottom_same_width' and len(existing_paths) >= 2:
        arrs = [_pdf_imread(pth) for pth in existing_paths]
        asp = [a.shape[1] / a.shape[0] for a in arrs]
        pw, ph = PDF_PAGE_SIZE
        avail_w, avail_h, gap = 0.96 * pw, (top - 0.02) * ph, 0.10
        W = min(avail_w, (avail_h - gap * (len(arrs) - 1)) / sum(1 / a for a in asp))
        hs = [W / a for a in asp]
        y_top = top - ((avail_h - gap * (len(arrs) - 1) - sum(hs)) / 2) / ph      # vertical centering
        for k, (arr, h) in enumerate(zip(arrs, hs)):
            ax_k = fig.add_axes([(1 - W / pw) / 2, y_top - h / ph, W / pw, h / ph])
            ax_k.imshow(arr)
            ax_k.axis('off')
            y_top -= (h + gap) / ph
    elif style in ('top_one_bottom_one_big', 'top_bottom_equal') and len(existing_paths) == 2:
        ratios = (0.5, 0.5) if style == 'top_bottom_equal' else TOP_BOTTOM_BIG_HEIGHT_RATIOS
        gs = fig.add_gridspec(2, 1, height_ratios=list(ratios), hspace=REPORT_COL_GAP)
        ax_top = fig.add_subplot(gs[0, 0])
        ax_top.imshow(_pdf_imread(existing_paths[0]))
        ax_top.axis('off')
        ax_bottom = fig.add_subplot(gs[1, 0])
        ax_bottom.imshow(_pdf_imread(existing_paths[1]))
        ax_bottom.axis('off')
    else:
        gs = fig.add_gridspec(1, len(existing_paths), wspace=REPORT_COL_GAP)
        for k, p in enumerate(existing_paths):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(_pdf_imread(p))
            ax.axis('off')


def create_pdf_report(save_dir, layout, ai_model, n_weeks, out_name=None, models_label=None):
    """Build the PDF: cover page + one page per layout entry; tries 220 dpi first, then lower dpi to stay below PDF_MAX_BYTES."""
    out_name = out_name or 'performance_comparison_report.pdf'
    out_path = os.path.join(save_dir, _pfx(out_name))
    models_label = models_label or ", ".join(FIXED_DYNAMICAL_MODEL_PATHS.keys())
    def _build(dpi):
        _PDF_IMG_SCALE['v'] = dpi / PDF_PAGE_DPI
        with PdfPages(out_path) as pdf:
            fig = plt.figure(figsize=PDF_PAGE_SIZE, dpi=dpi)  # same 16:9 size as the PPTX slides
            _t1, _t2 = cover_title_text(ai_model)
            fig.text(0.5, 0.735, _t1 + '\n' + _t2, ha='center', va='center', fontsize=26, fontweight='bold',
                     linespacing=1.3)
            fig.text(0.5, 0.60, cover_subtitle_text(ai_model, models_label), ha='center', fontsize=16)
            fig.text(0.5, 0.54, f'Spatial resolution: {GRID_RES_DEG:g}°   |   Common weeks: {n_weeks}', ha='center', fontsize=14)
            fig.text(0.5, 0.49, f'OBS reference (official ground truth): {OBS_REF}', ha='center', fontsize=14)
            _y = 0.49 - 0.045    # gap between the black body block and the gray details
            for _line in (var_processing_text(),
                          baseline_period_text([m.strip() for m in models_label.split(',')], ai_model.label),
                          eval_region_text(),
                          metric_list_text(),
                          *_metric_method_lines()):
                if _line:
                    _y -= 0.034    # tight gray line spacing so it does not hit the 'Generated' line
                    fig.text(0.5, _y, _line, ha='center', fontsize=10.5, color='dimgray')
            fig.text(0.5, 0.06, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}',
                     ha='center', fontsize=10, color='gray')
            pdf.savefig(fig, dpi=dpi)
            plt.close(fig)

            for group in layout:
                title, filenames, style = group['title'], group['files'], group.get('style', 'grid')
                if style == 'section':   # section slide: title + description, no figure
                    import textwrap
                    fig = plt.figure(figsize=PDF_PAGE_SIZE, dpi=dpi)
                    fig.text(0.5, 0.56, title, ha='center', va='center', fontsize=34, fontweight='heavy', color='maroon')
                    fig.text(0.5, 0.44, textwrap.fill(group.get('note', ''), width=90), ha='center', va='top',
                             fontsize=16, color='dimgray')
                    pdf.savefig(fig, dpi=dpi)
                    plt.close(fig)
                    continue
                existing = [os.path.join(save_dir, fn) for fn in filenames
                            if os.path.exists(os.path.join(save_dir, fn))]
                if not existing:
                    continue  # skip the page when the group has no figure
                fig = plt.figure(figsize=PDF_PAGE_SIZE, dpi=dpi)  # same 16:9 size as the PPTX slides
                top = _pdf_header(fig, title, group.get('note') or slide_baseline_subtitle(title, existing))
                plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=top)
                _pdf_render_page(fig, existing, style, top=top)
                pdf.savefig(fig, dpi=dpi)
                plt.close(fig)

    used_dpi = PDF_PAGE_DPI
    _build(used_dpi)
    for next_dpi in PDF_DPI_FALLBACKS:
        if os.path.getsize(out_path) <= PDF_MAX_BYTES:
            break
        used_dpi = next_dpi
        _build(used_dpi)
    size_mb = os.path.getsize(out_path) / 1024 / 1024
    note = '' if used_dpi == PDF_PAGE_DPI else f' (lowered to {used_dpi} dpi to meet the size limit)'
    print(f"   PDF size: {size_mb:.2f} MB{note}")
    print(f"PDF report saved: {out_path}")
    return out_path


PPTX_FONT = globals().get('PPTX_FONT', 'Calibri')


def _pptx_apply_font(prs, font_name):
    """Set the font of the whole PPTX: the theme (major / minor latin) and every text run."""
    import re
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    try:
        part = prs.slide_master.part.part_related_by(RT.THEME)
        xml = part.blob.decode('utf-8')
        xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*(")', r'\g<1>' + font_name + r'\g<2>', xml)
        part._blob = xml.encode('utf-8')
    except Exception as e:
        print(f"  [warn] PPTX theme font change failed (only run fonts set): {e}")
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, 'has_text_frame', False) and shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    para.font.name = font_name
                    for run in para.runs:
                        run.font.name = font_name


def _pptx_fit_picture(slide, path, box_left, box_top, box_width, box_height):
    """Fit a picture inside the box while keeping its aspect ratio."""
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(box_width / iw, box_height / ih)
    w, h = int(iw * scale), int(ih * scale)
    left = int(box_left + (box_width - w) / 2)
    top = int(box_top + (box_height - h) / 2)
    return slide.shapes.add_picture(path, left, top, width=w, height=h)


def create_pptx_report(save_dir, layout, ai_model, n_weeks, out_name=None, models_label=None):
    """Build the PowerPoint file, one slide per layout page."""
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
    except ImportError:
        print("[warn] python-pptx is not installed; skipping the slide (.pptx) report. "
              "Install with: pip install python-pptx")
        return None

    out_name = out_name or 'performance_comparison_report.pptx'
    models_label = models_label or ", ".join(FIXED_DYNAMICAL_MODEL_PATHS.keys())
    TITLE_FONT_SIZE = Pt(28)
    TITLE_COLOR = RGBColor(0x80, 0x00, 0x00)  # maroon

    out_path = os.path.join(save_dir, _pfx(out_name))
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)  # 16:9 widescreen
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank)
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(4.8))
    tf = tb.text_frame
    _t1, _t2 = cover_title_text(ai_model)
    tf.text = _t1 + '\v' + _t2    # \v = line break inside the paragraph
    tf.paragraphs[0].font.size, tf.paragraphs[0].font.bold = Pt(32), True
    for line in (cover_subtitle_text(ai_model, models_label),
                 f'Spatial resolution: {GRID_RES_DEG:g}°   |   Common weeks: {n_weeks}',
                 f'OBS reference (official ground truth): {OBS_REF}',
                 var_processing_text(),
                 baseline_period_text([m.strip() for m in models_label.split(',')], ai_model.label),
                 eval_region_text(),
                 metric_list_text(),
                 *_metric_method_lines(),
                 f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}'):
        if not line:
            continue
        p = tf.add_paragraph()
        _n_par = len(tf.paragraphs) - 1          # paragraphs 0-3 after the title are main info, later ones small gray details
        _detail = _n_par >= 4            # subtitle, resolution/weeks, OBS (3 lines) in black 16 pt; the rest small gray
        p.text, p.font.size = line, Pt(13 if _detail else 16)
        if _detail:
            p.line_spacing = 0.9
            p.space_before = Pt(14 if _n_par == 4 else 0)   # gap between black and gray blocks
            p.space_after = Pt(0)
            p.font.color.rgb = RGBColor(0x69, 0x69, 0x69)

    TITLE_TOP, TITLE_HEIGHT = Inches(0.1), Inches(0.7)
    PIC_TOP = Inches(0.98)   # room for title + subtitle (15 pt)
    SIDE_MARGIN, COL_GAP, ROW_GAP, BOTTOM_MARGIN = Inches(0.15), Inches(0.1), Inches(0.1), Inches(0.1)
    pic_box_height = prs.slide_height - PIC_TOP - BOTTOM_MARGIN

    for group in layout:
        title, filenames, style = group['title'], group['files'], group.get('style', 'grid')
        if style == 'section':   # section slide: title + description, no figure
            slide = prs.slides.add_slide(blank)
            tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.6), prs.slide_width - Inches(1.6), Inches(1.2))
            tb.text_frame.word_wrap = True
            tb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            tp = tb.text_frame.paragraphs[0]
            tp.text, tp.alignment = title, PP_ALIGN.CENTER
            tp.font.size, tp.font.bold, tp.font.color.rgb = Pt(40), True, TITLE_COLOR
            nb = slide.shapes.add_textbox(Inches(1.5), Inches(4.0), prs.slide_width - Inches(3.0), Inches(1.5))
            nb.text_frame.word_wrap = True
            npar = nb.text_frame.paragraphs[0]
            npar.text, npar.alignment = group.get('note', ''), PP_ALIGN.CENTER
            npar.font.size, npar.font.color.rgb = Pt(18), RGBColor(0x59, 0x59, 0x59)
            continue
        existing = [fn for fn in filenames if os.path.exists(os.path.join(save_dir, fn))]
        if not existing:
            continue  # skip the slide when the group has no figure

        slide = prs.slides.add_slide(blank)
        tb = slide.shapes.add_textbox(Inches(0.4), TITLE_TOP, Inches(12.5), TITLE_HEIGHT)
        tf2 = tb.text_frame
        tf2.word_wrap = True
        tf2.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
        tf2.vertical_anchor = MSO_ANCHOR.TOP
        tf2.text = title
        p0 = tf2.paragraphs[0]
        p0.alignment = PP_ALIGN.LEFT  # top-left alignment
        p0.font.size = TITLE_FONT_SIZE  # fontsize=28
        p0.font.bold = True  # heaviest weight available in python-pptx
        p0.font.color.rgb = TITLE_COLOR  # maroon
        _sub = group.get('note') or slide_baseline_subtitle(title, existing)
        if _sub:
            sb = slide.shapes.add_textbox(Inches(0.4), Inches(0.5), Inches(12.5), Inches(0.45))
            sb.text_frame.word_wrap = True
            sp = sb.text_frame.paragraphs[0]
            sp.text, sp.font.size = _sub, Pt(15 if not group.get('note') else 13)
            sp.font.color.rgb = RGBColor(0x59, 0x59, 0x59)

        if style == 'left_one_right_two' and len(existing) == 3:
            half_w = (prs.slide_width - 2 * SIDE_MARGIN - COL_GAP) / 2
            half_h = (pic_box_height - ROW_GAP) / 2
            right_left = SIDE_MARGIN + half_w + COL_GAP
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[0]),
                               SIDE_MARGIN, PIC_TOP, half_w, pic_box_height)
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[1]),
                               right_left, PIC_TOP, half_w, half_h)
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[2]),
                               right_left, PIC_TOP + half_h + ROW_GAP, half_w, half_h)
        elif style == 'top_bottom_same_width' and len(existing) >= 2:
            from PIL import Image
            sizes = []
            for fn in existing:
                with Image.open(os.path.join(save_dir, fn)) as im_:
                    sizes.append(im_.size)
            full_w = prs.slide_width - 2 * SIDE_MARGIN
            avail_h = pic_box_height - ROW_GAP * (len(sizes) - 1)
            W = min(full_w, avail_h / sum(h_ / w_ for (w_, h_) in sizes))
            hs = [W * h_ / w_ for (w_, h_) in sizes]
            y = PIC_TOP + (avail_h - sum(hs)) / 2
            for fn, h in zip(existing, hs):
                slide.shapes.add_picture(os.path.join(save_dir, fn), int(SIDE_MARGIN + (full_w - W) / 2), int(y),
                                         width=int(W), height=int(h))
                y += h + ROW_GAP
        elif style == 'center_scaled' and len(existing) >= 1:
            bw, bh = (prs.slide_width - 2 * SIDE_MARGIN) * CENTER_SCALED_RATIO, pic_box_height * CENTER_SCALED_RATIO
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[0]),
                               (prs.slide_width - bw) / 2, PIC_TOP + (pic_box_height - bh) / 2, bw, bh)
        elif style in ('top_one_bottom_one_big', 'top_bottom_equal') and len(existing) == 2:
            top_ratio, bottom_ratio = (0.5, 0.5) if style == 'top_bottom_equal' else TOP_BOTTOM_BIG_HEIGHT_RATIOS
            full_w = prs.slide_width - 2 * SIDE_MARGIN
            top_h = (pic_box_height - ROW_GAP) * top_ratio
            bottom_h = (pic_box_height - ROW_GAP) * bottom_ratio
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[0]),
                               SIDE_MARGIN, PIC_TOP, full_w, top_h)
            _pptx_fit_picture(slide, os.path.join(save_dir, existing[1]),
                               SIDE_MARGIN, PIC_TOP + top_h + ROW_GAP, full_w, bottom_h)
        else:
            n = len(existing)
            pic_box_width = (prs.slide_width - 2 * SIDE_MARGIN - (n - 1) * COL_GAP) / n
            for k, fn in enumerate(existing):
                col_left = SIDE_MARGIN + k * (pic_box_width + COL_GAP)
                _pptx_fit_picture(slide, os.path.join(save_dir, fn), col_left, PIC_TOP,
                                   pic_box_width, pic_box_height)

    _pptx_apply_font(prs, PPTX_FONT)
    prs.save(out_path)
    print(f"Slide (PPTX) report saved: {out_path}")
    return out_path


# %% 6-B. Combined comparison: all models in one figure
# =========================================================
# 6-B. Combined comparison: all models in one figure
# Other day groups are remapped to the nearest start date of the reference group and labelled with a '(DAY)'
# suffix, e.g. 'KMA(MON)'.
# =========================================================
def plot_combined_weekly_timeseries(weekly_all, pooled_all, ref_model_names, extra_model_names,
                                     obs_data_ref, save_dir, extra_offset_weeks=None):
    """Combined (ALL) version of the weekly metric time series; ref_model_names (reference group) use integer weeks."""
    n_weeks = len(next(iter(weekly_all[METRIC_LIST[0]].values())))
    x_ref = np.arange(n_weeks)
    extra_offset_weeks = extra_offset_weeks or {}
    all_names = list(ref_model_names) + list(extra_model_names)
    col_offsets = _model_offsets(all_names, spacing=0.5)
    weekly_mean_all = {nm: {m: np.nanmean(weekly_all[m][nm]) for m in METRIC_LIST} for nm in all_names}

    fig = plt.figure(figsize=(14.8, 2.8 * len(METRIC_LIST)))
    gs = fig.add_gridspec(len(METRIC_LIST), 3, width_ratios=[5, 0.3, 0.3], hspace=0.12, wspace=0.12, top=0.90)
    for row, m in enumerate(METRIC_LIST):
        series_list = [
            (x_ref, weekly_all[m][nm], get_model_color(nm), _model_lw(nm), '-', 'o',
             _model_ms(nm), nm, _model_zorder(nm))
            for nm in ref_model_names
        ] + [
            (x_ref + extra_offset_weeks.get(nm, 0.15), weekly_all[m][nm], get_model_color(nm),
             _model_lw(nm, base=1.6), '--', 'D', _model_ms(nm, base=4), nm, _model_zorder(nm))
            for nm in extra_model_names
        ]
        axes_row, ax_bottom = _draw_break_timeseries(
            fig, gs[row, 0], x_ref, series_list, METRIC_DISPLAY_NAMES.get(m, m),
            axhline_zero=(m in ('BSS', 'CRPSS')))
        if row == 0:
            axes_row[0].legend(ncol=2, fontsize=9, loc='best')
        if row == len(METRIC_LIST) - 1:
            _format_date_axis(ax_bottom, obs_data_ref['time'])
        else:
            ax_bottom.set_xticks(np.arange(0, n_weeks, 4))
            ax_bottom.set_xticklabels([])

        _draw_small_scatter_col(fig, gs[row, 1], all_names,
                                 {nm: weekly_mean_all[nm][m] for nm in all_names}, col_offsets, 'W. Mean')
        _draw_small_scatter_col(fig, gs[row, 2], all_names,
                                 {nm: pooled_all[nm][m] for nm in all_names}, col_offsets, 'Pooled')

    note = (f'\n(dashed/◇ = {", ".join(extra_model_names)}, matched to nearest start date)'
            if extra_model_names else '')
    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Weekly Skill Metrics{note}',
                 fontsize=18, fontweight='bold', y=0.975)
    plt.savefig(os.path.join(save_dir, _pfx('weekly_metrics_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_combined_skill_maps(main_skill_maps, main_lat, main_lon, save_dir, extra_entries=None,
                              title_suffix='', main_mask=None):
    """Combined (ALL) version of the skill maps; extra_entries add the models of other day groups."""
    extra_entries = extra_entries or []
    main_names = list(next(iter(main_skill_maps.values())).keys())
    n_cols = len(main_names) + len(extra_entries)
    for m in METRIC_LIST:
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5),
                                  subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
        axes = np.atleast_1d(axes)
        all_vals = np.concatenate(
            [main_skill_maps[m][nm].ravel() for nm in main_names] +
            [e[3][m].ravel() for e in extra_entries]
        )
        finite = all_vals[np.isfinite(all_vals)]
        cmap, norm, extend = _skill_map_scale(m, finite)
        im = None
        for ax, nm in zip(axes[:len(main_names)], main_names):
            im = ax.pcolormesh(main_lon, main_lat, main_skill_maps[m][nm], cmap=cmap, norm=norm,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.set_title(_map_title_with_mean(nm, main_skill_maps[m][nm], main_mask, main_lat), fontweight='bold',
                         color=get_model_color(nm), fontsize=17)
        for ax, (label, lat_e, lon_e, maps_e, *_rest) in zip(axes[len(main_names):], extra_entries):
            im = ax.pcolormesh(lon_e, lat_e, maps_e[m], cmap=cmap, norm=norm,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.set_title(_map_title_with_mean(label, maps_e[m], _rest[0] if _rest else None, lat_e), fontweight='bold',
                         color=get_model_color(label), fontsize=17)
        cbar = fig.colorbar(im, ax=axes.tolist(), orientation='horizontal', fraction=0.06, pad=0.03,
                            aspect=45, extend=extend)
        cbar.set_label('(panel title value = mean over common grid)', fontsize=11)
        _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {METRIC_DISPLAY_NAMES.get(m, m)} Skill Map{title_suffix}', fontsize=22,
                     fontweight='bold', y=1.06)
        plt.savefig(os.path.join(save_dir, _pfx(f'skill_map_{m}.png')), dpi=220, bbox_inches='tight')
        plt.close(fig)


def plot_combined_extreme_week_maps(main_models_data, main_obs_data, main_lat, main_lon, save_dir,
                                     extra_entries=None, title_suffix=''):
    """Draw both the member-basis and the ensemble-mean-basis sets."""
    for basis in ('member', 'mean'):
        _plot_combined_extreme_week_maps_basis(main_models_data, main_obs_data, main_lat, main_lon, save_dir,
                                               extra_entries, title_suffix, basis)


def _plot_combined_extreme_week_maps_basis(main_models_data, main_obs_data, main_lat, main_lon, save_dir,
                                            extra_entries=None, title_suffix='', basis='mean'):
    """Combined version of the annual extreme-week maps (see plot_extreme_week_maps)."""
    extra_entries = extra_entries or []
    extreme_maps, main_n_weeks = compute_extreme_week_maps(main_models_data, main_obs_data, basis=basis)
    main_names = ['OBS'] + list(main_models_data.keys())
    # extra_entries stats are {'mean': {...}, 'member': {...}}; use the current basis only.
    extra_entries = [(lb, la, lo, st[basis], nw) for (lb, la, lo, st, nw) in extra_entries]
    tag = _extreme_basis_tag(basis)
    n_panels = len(main_names) + len(extra_entries)
    cmap = _cmap_with_land_gray(SNS_STATS_CMAP)

    specs = [
        ('frequency', _extreme_fname(basis, 'frequency'),
         f'Annual Extreme Week Frequency ({tag}, {EVT}){title_suffix}', '{x:.0f}' if basis != 'member' else None),
        ('mean_intensity', _extreme_fname(basis, 'mean_intensity'),
         f'Annual Mean Extreme-Week Intensity ({tag}, distance beyond {PTAG}){title_suffix}', None),
        ('max_intensity', _extreme_fname(basis, 'max_intensity'),
         f'Annual Max Extreme-Week Intensity ({tag}, distance beyond {PTAG}){title_suffix}', None),
    ]

    for key, fname, title, cbar_fmt in specs:
        all_vals = np.concatenate(
            [extreme_maps[key][nm].ravel() for nm in main_names] +
            [e[3][key].ravel() for e in extra_entries]
        )
        finite = all_vals[np.isfinite(all_vals)]
        vmin = 0.0
        vmax = np.nanmax(finite) if finite.size else 1.0

        fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 5),
                                  subplot_kw={'projection': ccrs.PlateCarree()}, constrained_layout=True)
        axes = np.atleast_1d(axes)
        im = None
        for ax, nm in zip(axes[:len(main_names)], main_names):
            im = ax.pcolormesh(main_lon, main_lat, extreme_maps[key][nm], cmap=cmap, vmin=vmin, vmax=vmax,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            panel_title = f'{nm}\n(n={main_n_weeks})' if key == 'frequency' else nm
            ax.set_title(panel_title, fontweight='bold', color=get_model_color(nm), fontsize=18)
        for ax, (label, lat_e, lon_e, maps_e, n_weeks_e) in zip(axes[len(main_names):], extra_entries):
            im = ax.pcolormesh(lon_e, lat_e, maps_e[key], cmap=cmap, vmin=vmin, vmax=vmax,
                                shading='auto', transform=ccrs.PlateCarree())
            ax.coastlines()
            panel_title = f'{label}\n(n={n_weeks_e})' if key == 'frequency' else label
            ax.set_title(panel_title, fontweight='bold', color=get_model_color(label), fontsize=18)
        cbar = fig.colorbar(im, ax=axes.tolist(), orientation='horizontal', fraction=0.06, pad=0.03, aspect=45)
        if cbar_fmt:
            cbar.ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter(cbar_fmt))
        _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {title}', fontsize=20, fontweight='bold', y=1.08)
        plt.savefig(os.path.join(save_dir, _pfx(f'{fname}.png')), dpi=220, bbox_inches='tight')
        plt.close(fig)


def plot_combined_point_climatology(models_data, obs_data, i, j, lat, lon, extra_points, save_dir,
                                     extra_note=None):
    """Combined version of the grid-point climatology / P90 time series (other day groups + their OBS)."""
    n_weeks = obs_data['clim_mean'].shape[0]
    x = np.arange(n_weeks)
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.plot(x, obs_data['clim_mean'][:, i, j], color=MODEL_COLORS['OBS'], lw=2.5, label='OBS mean', zorder=100)
    ax.plot(x, obs_data['thr90'][:, i, j], color=MODEL_COLORS['OBS'], lw=1.5, ls='--', label=f'OBS {PTAG}', zorder=100)
    for name, d in models_data.items():
        if _is_ai_label(name):   # AI shares the OBS climatology/P90: excluded
            continue
        c = get_model_color(name)
        ax.plot(x, d['clim_mean'][:, i, j], color=c, lw=_model_lw(name), label=f'{name} mean',
                zorder=_model_zorder(name))
        ax.plot(x, d['thr90'][:, i, j], color=c, lw=1.2, ls='--', label=f'{name} {PTAG}')
    for ep in extra_points:
        c, oc = get_model_color(ep['label']), get_model_color(ep['obs_label'])
        x_extra = x + ep.get('x_offset_weeks', 0.15)
        ax.plot(x_extra, ep['obs_clm'], color=oc, lw=2.0, ls=':', marker='*', ms=6,
                label=f"{ep['obs_label']} mean", zorder=99)
        ax.plot(x_extra, ep['obs_thr90'], color=oc, lw=1.2, ls=':', label=f"{ep['obs_label']} {PTAG}", zorder=99)
        ax.plot(x_extra, ep['clm'], color=c, lw=_model_lw(ep['label'], base=1.6), ls='--', marker='D',
                ms=_model_ms(ep['label'], base=4), label=f"{ep['label']} mean", zorder=_model_zorder(ep['label']))
        ax.plot(x_extra, ep['thr90'], color=c, lw=1.0, ls=':', label=f"{ep['label']} {PTAG}")
    _format_date_axis(ax, obs_data['time'], fmt='%m-%d')   # climatology is year-independent: no year
    ax.set_ylabel(f'{VAR_LABEL} ({VAR_UNIT})')
    title = (f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Climatology & {PTAG} — {lat[i]:.2f}°N, {lon[j]:.2f}°E')
    if extra_note:
        title += f'\n{extra_note}'
    ax.set_title(title, fontweight='bold', fontsize=16)
    ax.legend(ncol=2, fontsize=9, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, _pfx(f'pointA_{i}_{j}_climatology.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)


def _plot_combined_point_ens(models_data, obs_data, i, j, lat, lon, extra_points, kind, save_dir,
                              extra_note=None):
    """Combined version of plot_point_anomaly / plot_point_dep90, selected by kind ('ano' | 'dep90')."""
    field = 'ano' if kind == 'ano' else 'dep90'
    ens_field = f'{field}_ens'
    n_weeks = obs_data[field].shape[0]
    x = np.arange(n_weeks)
    obs_val = obs_data[field][:, i, j]

    fig = plt.figure(figsize=(17, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.0], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, obs_val, color=MODEL_COLORS['OBS'], lw=2.5, marker='*', ms=8, label='OBS', zorder=5)
    for name, d in models_data.items():
        c = get_model_color(name)
        ens = d[ens_field][:, :, i, j]
        mean_ = np.nanmean(ens, axis=1)
        lo, hi = np.nanmin(ens, axis=1), np.nanmax(ens, axis=1)
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(x, mean_, color=c, lw=_model_lw(name), marker='o', ms=_model_ms(name),
                label=name, zorder=_model_zorder(name))

    extra_pt_metrics = {}
    for ep in extra_points:
        c, oc = get_model_color(ep['label']), get_model_color(ep['obs_label'])
        x_extra = x + ep.get('x_offset_weeks', 0.15)
        ens_e = ep[ens_field]
        mean_e = np.nanmean(ens_e, axis=1)
        lo_e, hi_e = np.nanmin(ens_e, axis=1), np.nanmax(ens_e, axis=1)
        ax.fill_between(x_extra, lo_e, hi_e, color=c, alpha=0.10, lw=0)
        ax.plot(x_extra, mean_e, color=c, lw=_model_lw(ep['label'], base=1.6), ls='--', marker='D',
                ms=_model_ms(ep['label'], base=4), label=ep['label'], zorder=_model_zorder(ep['label']))
        ax.plot(x_extra, ep[f'obs_{field}'], color=oc, lw=2.0, ls=':', marker='*', ms=6,
                label=ep['obs_label'], zorder=5)
        if 'metrics' in ep:
            extra_pt_metrics[ep['label']] = ep['metrics']

    ax.axhline(0, color='gray', lw=1, alpha=0.6)
    _format_date_axis(ax, obs_data['time'])
    if kind == 'ano':
        ax.set_ylabel(f'{VAR_LABEL} anomaly ({VAR_UNIT})')
        title_kind = 'Anomaly Timeseries'
    else:
        ax.set_ylabel(f'{VAR_LABEL} {DEP_DESC} ({VAR_UNIT})')
        title_kind = DEP_DESC
    title = (f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] {title_kind} — {lat[i]:.2f}°N, {lon[j]:.2f}°E')
    if extra_note:
        title += f'\n{extra_note}'
    ax.set_title(title, fontweight='bold', fontsize=16)
    ax.legend(ncol=2, fontsize=9, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)

    pt = compute_point_metrics(models_data, obs_data, i, j)
    pt_all = {**pt, **extra_pt_metrics}
    colors_map = {nm: get_model_color(nm) for nm in pt_all}
    if kind == 'ano':
        _draw_ranking_panel_twin_y(fig, gs[0, 1], pt_all, ['RMSE', 'ACC'], colors_map, left_metric='RMSE')
        out_name = f'pointA_{i}_{j}_anomaly_timeseries.png'
    else:
        _draw_ranking_panel(fig, gs[0, 1], pt_all, ['BSS', 'FSS', 'CSI', 'CRPSS'], colors_map)
        out_name = f'pointA_{i}_{j}_dep90_timeseries.png'

    plt.savefig(os.path.join(save_dir, _pfx(out_name)), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return pt_all


def plot_combined_point_anomaly(models_data, obs_data, i, j, lat, lon, extra_points, save_dir,
                                 extra_note=None):
    return _plot_combined_point_ens(models_data, obs_data, i, j, lat, lon, extra_points, 'ano', save_dir,
                                     extra_note=extra_note)


def plot_combined_point_dep90(models_data, obs_data, i, j, lat, lon, extra_points, save_dir,
                               extra_note=None):
    return _plot_combined_point_ens(models_data, obs_data, i, j, lat, lon, extra_points, 'dep90', save_dir,
                                     extra_note=extra_note)


def _draw_week_panel_column(fig, gs, col, nm, lat, lon, ano_map, dep_map, prob_map,
                             cmap_ano, cmap_dep, cmap_prob, vmax_ano, vmax_dep,
                             row_axes, row_ims, row_labels, is_first):
    """Draw one column (a model or OBS) of plot_combined_week_panel."""
    title_color = get_model_color(nm)
    ax0 = fig.add_subplot(gs[0, col], projection=ccrs.PlateCarree())
    im0 = ax0.pcolormesh(lon, lat, ano_map, cmap=cmap_ano, vmin=-vmax_ano, vmax=vmax_ano,
                          shading='auto', transform=ccrs.PlateCarree())
    ax0.coastlines()
    ax0.set_title(nm, fontweight='bold', color=title_color, fontsize=15)
    row_axes[0].append(ax0); row_ims[0] = im0

    ax1 = fig.add_subplot(gs[1, col], projection=ccrs.PlateCarree())
    im1 = ax1.pcolormesh(lon, lat, dep_map, cmap=cmap_dep, vmin=-vmax_dep, vmax=vmax_dep,
                          shading='auto', transform=ccrs.PlateCarree())
    ax1.coastlines()
    row_axes[1].append(ax1); row_ims[1] = im1

    ax2 = fig.add_subplot(gs[2, col], projection=ccrs.PlateCarree())
    im2 = ax2.pcolormesh(lon, lat, prob_map, cmap=cmap_prob, vmin=0, vmax=1,
                          shading='auto', transform=ccrs.PlateCarree())
    ax2.coastlines()
    row_axes[2].append(ax2); row_ims[2] = im2

    if is_first:
        for row, ax in enumerate([ax0, ax1, ax2]):
            ax.text(-0.12, 0.5, row_labels[row], transform=ax.transAxes, rotation=90,
                    va='center', ha='center', fontweight='bold', fontsize=13)


def plot_combined_week_panel(models_data, obs_data, week_idx, lat, lon, extra_panels, save_dir, out_name=None,
                              mask=None):
    """Combined version of the week N x M panel, with a small gap right of the reference-group panels."""
    names = ['OBS'] + list(models_data.keys())
    n_main = len(names)
    extra_names = []
    for ep in extra_panels:
        extra_names += [ep['model_label'], ep['obs_label']]
    has_extra = bool(extra_names)
    n_cols = n_main + (1 if has_extra else 0) + len(extra_names)

    ano_maps = {nm: np.nanmean(models_data[nm]['ano_ens'][week_idx], axis=0) for nm in models_data}
    ano_maps['OBS'] = obs_data['ano'][week_idx]
    dep_maps = {nm: np.nanmean(models_data[nm]['dep90_ens'][week_idx], axis=0) for nm in models_data}
    dep_maps['OBS'] = obs_data['dep90'][week_idx]
    prob_maps = {nm: _safe_event_prob(models_data[nm]['dep90_ens'][week_idx]) for nm in models_data}
    prob_maps['OBS'] = _safe_event_prob(obs_data['dep90'][week_idx])

    extra_ano, extra_dep, extra_prob, extra_latlon, extra_wk_metrics = {}, {}, {}, {}, {}
    for ep in extra_panels:
        mname, oname = ep['model_label'], ep['obs_label']
        md, od, widx = ep['models_data'], ep['obs_data'], ep['week_idx']
        base_model = list(md.keys())[0]
        extra_ano[mname] = np.nanmean(md[base_model]['ano_ens'][widx], axis=0)
        extra_ano[oname] = od['ano'][widx]
        extra_dep[mname] = np.nanmean(md[base_model]['dep90_ens'][widx], axis=0)
        extra_dep[oname] = od['dep90'][widx]
        extra_prob[mname] = _safe_event_prob(md[base_model]['dep90_ens'][widx])
        extra_prob[oname] = _safe_event_prob(od['dep90'][widx])
        extra_latlon[mname] = extra_latlon[oname] = (ep['lat'], ep['lon'])
        wk = compute_week_spatial_metrics(md, od, widx, mask=ep.get('mask'))
        extra_wk_metrics[mname] = wk[base_model]

    all_ano_vals = list(ano_maps.values()) + list(extra_ano.values())
    all_dep_vals = list(dep_maps.values()) + list(extra_dep.values())
    vmax_ano = np.nanmax([np.nanmax(np.abs(v)) for v in all_ano_vals]) or 1.0
    vmax_dep = np.nanmax([np.nanmax(np.abs(v)) for v in all_dep_vals]) or 1.0

    width_ratios = [1.0] * n_main + ([0.4] if has_extra else []) + [1.0] * len(extra_names)
    fig = plt.figure(figsize=(2.4 * (n_main + len(extra_names)) + 1.5 + 5.2, 10.6))
    gs = fig.add_gridspec(3, n_cols + 2, height_ratios=[1, 1, 1],
                           width_ratios=list(width_ratios) + [0.45, 2.1], wspace=0.05, hspace=0.15)

    row_labels = ['Anomaly\n(ens. mean)', f'{DEP_SHORT} (ens. mean)', f'P({EVT}) /\nOBS event']
    row_axes, row_ims = [[], [], []], [None, None, None]
    cmap_ano = _cmap_with_land_gray(SNS_DIVERGING_CMAP)
    cmap_dep = _cmap_with_land_gray(SNS_DIVERGING_CMAP2)
    # prec only: the P(>P90)/OBS event row uses mako_r (as in plot_week_panel).
    cmap_prob = _cmap_with_land_gray(sns.color_palette('mako_r', as_cmap=True) if TARGET_VAR == 'prec' else SNS_PROB_CMAP)

    col = 0
    for nm in names:
        _draw_week_panel_column(fig, gs, col, nm, lat, lon, ano_maps[nm], dep_maps[nm], prob_maps[nm],
                                 cmap_ano, cmap_dep, cmap_prob, vmax_ano, vmax_dep,
                                 row_axes, row_ims, row_labels, is_first=(col == 0))
        col += 1
    if has_extra:
        col += 1  # empty gap column: no axes, just white space
    for nm in extra_names:
        lat_e, lon_e = extra_latlon[nm]
        _draw_week_panel_column(fig, gs, col, nm, lat_e, lon_e, extra_ano[nm], extra_dep[nm], extra_prob[nm],
                                 cmap_ano, cmap_dep, cmap_prob, vmax_ano, vmax_dep,
                                 row_axes, row_ims, row_labels, is_first=False)
        col += 1

    for row in range(3):
        fig.colorbar(row_ims[row], ax=row_axes[row], orientation='horizontal',
                     fraction=0.05, pad=0.05, aspect=40)

    rank_width = min(n_cols, max(3, n_main // 2))
    wk_metrics = compute_week_spatial_metrics(models_data, obs_data, week_idx, mask=mask)
    wk_metrics_all = {**wk_metrics, **extra_wk_metrics}
    _draw_ranking_panel_vertical_split(fig, gs[:, n_cols + 1], wk_metrics_all,
                                        {nm: get_model_color(nm) for nm in wk_metrics_all})

    week_date = obs_data['time'][week_idx]
    extra_note = ''
    if extra_panels:
        parts = [f"{ep['model_label']} week beginning "
                 f"{ep['models_data'][list(ep['models_data'].keys())[0]]['time'][ep['week_idx']].strftime('%Y-%m-%d')}"
                 for ep in extra_panels]
        extra_note = '\n' + ', '.join(parts) + ' (nearest match)'
    _suptitle_above_panels(fig, f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Model Comparison — the week beginning on '
                 f'{week_date.strftime("%Y-%m-%d")}{extra_note}', fontsize=16, fontweight='bold', y=.97)
    out_name = out_name or f'week{week_idx + 1:02d}_panel.png'
    plt.savefig(os.path.join(save_dir, _pfx(out_name)), dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_combined_dispersion_analysis(models_data, obs_data, weekly, extra_dispersion, save_dir, mask=None):
    """Combined version of plot_dispersion_analysis (rank histogram + spread vs RMSE)."""
    rmse = weekly['RMSE']
    disp = compute_dispersion_stats(models_data, obs_data, rmse, mask=mask)
    all_names = list(disp.keys()) + list(extra_dispersion.keys())
    n_weeks = obs_data['ano'].shape[0]
    x = np.arange(n_weeks)

    # --- Rank histogram (reference group + extra-group models in one row) ---
    fig, axes = plt.subplots(1, len(all_names), figsize=(3.4 * len(all_names), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, nm in zip(axes, all_names):
        d_nm = disp[nm] if nm in disp else extra_dispersion[nm]
        freq = d_nm['rank_freq']
        xr_ = np.linspace(0, 100, len(freq))
        ax.plot(xr_, freq, color=get_model_color(nm), lw=2, drawstyle='steps-mid')
        ax.axhline(1.0 / len(freq), color=get_model_color(nm), ls='--', alpha=0.5)
        ax.set_title(nm, color=get_model_color(nm), fontweight='bold', fontsize=17)
        ax.set_xlabel('Rank (%)')
        ax.grid(True, ls=':', alpha=0.5)
        sns.despine(ax=ax)
    axes[0].set_ylabel('Relative Frequency')
    note = f' (other init-day group: {", ".join(extra_dispersion.keys())})' if extra_dispersion else ''
    fig.suptitle(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] — Rank Histogram (Flat is better){note}',
                 fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, _pfx('rank_histogram.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)

    # --- Spread vs RMSE series + SSR ranking ---
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 0.5], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    for nm in disp:
        c = get_model_color(nm)
        ax.plot(x, disp[nm]['rmse_t'], color=c, lw=_model_lw(nm, base=2), label=f'{nm} RMSE',
                zorder=_model_zorder(nm))
        ax.plot(x, disp[nm]['spread_t'], color=c, lw=_model_lw(nm, base=1.3), ls='--', label=f'{nm} Spread',
                zorder=_model_zorder(nm))
    for nm, ed in extra_dispersion.items():
        c = get_model_color(nm)
        x_extra = x + ed.get('x_offset_weeks', 0.15)
        ax.plot(x_extra, ed['rmse_t'], color=c, lw=_model_lw(nm), marker='D', ms=_model_ms(nm),
                label=f'{nm} RMSE', zorder=_model_zorder(nm))
        ax.plot(x_extra, ed['spread_t'], color=c, lw=_model_lw(nm, base=1.1), ls=':', label=f'{nm} Spread',
                zorder=_model_zorder(nm))
    _format_date_axis(ax, obs_data['time'])
    ax.set_ylabel(f'{VAR_LABEL} anomaly ({VAR_UNIT})')
    ax.set_title(f'[{TARGET_YEAR} {VAR_LABEL} {LEAD_WEEK_LABEL}] Ensemble Spread vs RMSE{note}',
                 fontweight='bold', fontsize=18)
    ax.legend(ncol=2, fontsize=9, loc='best')
    ax.grid(True, ls='--', alpha=0.4)
    sns.despine(ax=ax)

    ssr_dict = {nm: {'SSR': disp[nm]['ssr']} for nm in disp}
    ssr_dict.update({nm: {'SSR': ed['ssr']} for nm, ed in extra_dispersion.items()})
    _draw_ranking_panel(fig, gs[0, 1], ssr_dict, ['SSR'], {nm: get_model_color(nm) for nm in ssr_dict})

    plt.savefig(os.path.join(save_dir, _pfx('spread_vs_rmse_timeseries.png')), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return disp


def _build_combined_week_panel_for_index(group_results, ref_day, ref_week_idx, point_i, point_j,
                                          save_dir, out_name=None):
    """Reuse plot_combined_week_panel for an arbitrary ref_week_idx."""
    ref = group_results[ref_day]
    ref_lat, ref_lon = ref['lat'], ref['lon']
    ref_models_data, ref_obs_data = ref['models_data'], ref['obs_data']
    ref_week_date = ref['common_weeks'][ref_week_idx]

    extra_week_panels = []
    for day, res in group_results.items():
        if day == ref_day:
            continue
        other_weeks = res['common_weeks']
        match = nearest_index_map([ref_week_date], other_weeks)
        other_week_idx = int(match[0]) if match[0] >= 0 else min(ref_week_idx, len(other_weeks) - 1)
        for name, d in res['models_data'].items():
            extra_week_panels.append({
                'model_label': f'{name}({day})', 'obs_label': f'OBS({day})',
                'models_data': {name: d}, 'obs_data': res['obs_data'],
                'week_idx': other_week_idx, 'lat': res['lat'], 'lon': res['lon'], 'mask': res.get('mask'),
            })

    plot_combined_week_panel(ref_models_data, ref_obs_data, ref_week_idx, ref_lat, ref_lon,
                              extra_week_panels, save_dir, out_name=out_name, mask=ref.get('mask'))


def build_overall_all_models_outputs(group_results, ai_model, point_i, point_j, save_dir):
    """Produce all outputs of the combined (ALL) comparison."""
    if len(group_results) < 2:
        print("[info] only one day group; skipping the combined (ALL) figures.")
        return None

    ref_day = max(group_results, key=lambda d: len(group_results[d]['names']))
    other_days = [d for d in group_results if d != ref_day]
    ref = group_results[ref_day]
    ref_lat, ref_lon = ref['lat'], ref['lon']
    ref_models_data, ref_obs_data = ref['models_data'], ref['obs_data']
    ref_weeks = ref['common_weeks']
    ref_week_idx = ref['week_idx']

    print(f"\n[ALL] reference group: {ref_day} ({', '.join(ref['names'])})  |  "
          f"other groups: {', '.join(other_days)} (remapped to the nearest start date)")

    extra_weekly_series, extra_pooled = {}, {}
    extra_skillmap_entries, extra_points, extra_week_panels = [], [], []
    extra_extreme_entries = []  # for the combined extreme-week frequency/intensity
    extra_dispersion = {}  # for the combined rank histogram / spread-vs-RMSE
    extra_offset_weeks = {}  # per-model date offsets (weeks) for plot_combined_weekly_timeseries

    for day in other_days:
        res = group_results[day]
        other_lat, other_lon = res['lat'], res['lon']
        other_models_data, other_obs_data = res['models_data'], res['obs_data']
        other_weeks = res['common_weeks']
        remap_idx = nearest_index_map(ref_weeks, other_weeks)
        n_matched = int((remap_idx >= 0).sum())
        print(f"  [{day}] {n_matched}/{len(ref_weeks)} weeks matched the reference ({ref_day}) group "
              f"within {CROSS_GROUP_MATCH_TOLERANCE_DAYS} days.")
        n_preview = min(6, len(ref_weeks))
        preview = ', '.join(
            f"{ref_weeks[p].date()}→{other_weeks[remap_idx[p]].date() if remap_idx[p] >= 0 else 'NaN'}"
            for p in range(n_preview)
        )
        print(f"     date matching {ref_day}->{day} (first {n_preview} weeks): {preview}")

        offset_weeks = np.array([
            (other_weeks[idx] - ref_weeks[p]).total_seconds() / 604800.0 if idx >= 0 else np.nan
            for p, idx in enumerate(remap_idx)
        ])

        other_i = _nearest_scalar_index(ref_lat[point_i], other_lat)
        other_j = _nearest_scalar_index(ref_lon[point_j], other_lon)

        other_disp_all = compute_dispersion_stats(other_models_data, other_obs_data, res['weekly']['RMSE'],
                                                  mask=res.get('mask'))

        for name, d in other_models_data.items():
            label = f'{name}({day})'
            obs_label = f'OBS({day})'

            extra_weekly_series[label] = {
                m: np.array([res['weekly'][m][name][idx] if idx >= 0 else np.nan for idx in remap_idx])
                for m in METRIC_LIST
            }
            extra_offset_weeks[label] = offset_weeks
            extra_pooled[label] = res['pooled'][name]
            extra_skillmap_entries.append(
                (label, other_lat, other_lon, {m: res['skill_maps'][m][name] for m in METRIC_LIST}, res.get('mask'))
            )

            other_dep90_ens_mean = np.nanmean(d['dep90_ens'], axis=1)
            freq_e, mean_e, max_e = _extreme_week_stats(other_dep90_ens_mean)
            freq_m, mean_m, max_m = _extreme_week_stats_members(d['dep90_ens'])
            extra_extreme_entries.append(
                (label, other_lat, other_lon,
                 {'mean': {'frequency': freq_e, 'mean_intensity': mean_e, 'max_intensity': max_e},
                  'member': {'frequency': freq_m, 'mean_intensity': mean_m, 'max_intensity': max_m}},
                 len(other_weeks))
            )

            metrics_pt = compute_point_metrics(other_models_data, other_obs_data, other_i, other_j)
            extra_points.append({
                'label': label, 'obs_label': obs_label,
                'clm': _remap_point_series(remap_idx, d['clim_mean'], other_i, other_j),
                'thr90': _remap_point_series(remap_idx, d['thr90'], other_i, other_j),
                'obs_clm': _remap_point_series(remap_idx, other_obs_data['clim_mean'], other_i, other_j),
                'obs_thr90': _remap_point_series(remap_idx, other_obs_data['thr90'], other_i, other_j),
                'ano_ens': _remap_point_series(remap_idx, d['ano_ens'], other_i, other_j, is_ens=True),
                'obs_ano': _remap_point_series(remap_idx, other_obs_data['ano'], other_i, other_j),
                'dep90_ens': _remap_point_series(remap_idx, d['dep90_ens'], other_i, other_j, is_ens=True),
                'obs_dep90': _remap_point_series(remap_idx, other_obs_data['dep90'], other_i, other_j),
                'metrics': metrics_pt[name],
                'x_offset_weeks': offset_weeks,
            })

            extra_week_panels.append({
                'model_label': label, 'obs_label': obs_label,
                'models_data': {name: d}, 'obs_data': other_obs_data,
                'week_idx': res['week_idx'], 'lat': other_lat, 'lon': other_lon, 'mask': res.get('mask'),
            })

            od = other_disp_all[name]
            extra_dispersion[label] = {
                'rank_freq': od['rank_freq'], 'n_ens': od['n_ens'], 'ssr': od['ssr'],
                'rmse_t': np.array([od['rmse_t'][idx] if idx >= 0 else np.nan for idx in remap_idx]),
                'spread_t': np.array([od['spread_t'][idx] if idx >= 0 else np.nan for idx in remap_idx]),
                'x_offset_weeks': offset_weeks,
            }

        freq_o, mean_o, max_o = _extreme_week_stats(other_obs_data['dep90'])
        _obs_stats = {'frequency': freq_o, 'mean_intensity': mean_o, 'max_intensity': max_o}
        extra_extreme_entries.append(
            (f'OBS({day})', other_lat, other_lon, {'mean': _obs_stats, 'member': _obs_stats}, len(other_weeks))
        )

    all_model_names = list(ref_models_data.keys()) + list(extra_weekly_series.keys())
    weekly_all = {m: {**{nm: ref['weekly'][m][nm] for nm in ref_models_data},
                       **{nm: extra_weekly_series[nm][m] for nm in extra_weekly_series}}
                  for m in METRIC_LIST}
    pooled_all = {**ref['pooled'], **extra_pooled}

    print("[ALL] performance line plot (weekly time series)...")
    plot_combined_weekly_timeseries(weekly_all, pooled_all, list(ref_models_data.keys()),
                                     list(extra_weekly_series.keys()), ref_obs_data, save_dir,
                                     extra_offset_weeks=extra_offset_weeks)

    print("[ALL] performance heatmap...")
    plot_weekly_metrics_heatmap(weekly_all, all_model_names, ref_obs_data, save_dir,
                                 out_name='weekly_metrics_heatmap.png',
                                 title_suffix='\n(nearest-date matched)')

    print("[ALL] performance maps (skill maps)...")
    plot_combined_skill_maps(ref['skill_maps'], ref_lat, ref_lon, save_dir,
                              extra_entries=extra_skillmap_entries, main_mask=ref.get('mask'))
    plot_skill_map_groups(
        [(nm, ref_lat, ref_lon, {m: ref['skill_maps'][m][nm] for m in ref['skill_maps']}, ref.get('mask'))
         for nm in next(iter(ref['skill_maps'].values()))]
        + [(e[0], e[1], e[2], e[3], e[4] if len(e) > 4 else None) for e in (extra_skillmap_entries or [])],
        save_dir)

    print("[ALL] FSS vs neighborhood size...")
    fss_curves_all = dict(ref['fss_curve'])
    for day in other_days:
        for name, vals in group_results[day]['fss_curve'].items():
            fss_curves_all[f'{name}({day})'] = vals
    fss_curves_det_all = dict(ref.get('fss_curve_det', {}))
    for day in group_results:
        if day == ref_day:
            continue
        for name, vals in group_results[day].get('fss_curve_det', {}).items():
            fss_curves_det_all[f'{name}({day})'] = vals
    plot_fss_vs_neighborhood(fss_curves_all, FSS_CURVE_N_LIST, save_dir, f0=ref.get('fss_f0'),
                              curves_det=fss_curves_det_all)

    print("[ALL] Annual extreme week frequency/intensity maps (OBS vs models)...")
    plot_combined_extreme_week_maps(ref_models_data, ref_obs_data, ref_lat, ref_lon, save_dir,
                                     extra_entries=extra_extreme_entries)
    plot_obs_extreme_vs_climatology(ref_obs_data, ref_lat, ref_lon, save_dir)

    print("[ALL] grid-point time series...")
    plot_combined_point_climatology(ref_models_data, ref_obs_data, point_i, point_j, ref_lat, ref_lon,
                                     extra_points, save_dir)
    plot_combined_point_anomaly(ref_models_data, ref_obs_data, point_i, point_j, ref_lat, ref_lon,
                                 extra_points, save_dir)
    plot_combined_point_dep90(ref_models_data, ref_obs_data, point_i, point_j, ref_lat, ref_lon,
                               extra_points, save_dir)

    print("[ALL] week panel for a specific date...")
    plot_combined_week_panel(ref_models_data, ref_obs_data, ref_week_idx, ref_lat, ref_lon,
                              extra_week_panels, save_dir, mask=ref.get('mask'))

    for date_str in EXTRA_WEEK_DATES:
        extra_ref_idx = _nearest_common_week_index(ref_weeks, date_str)
        print(f"[ALL] week nearest '{date_str}' (week {extra_ref_idx + 1}, "
              f"{ref_weeks[extra_ref_idx].date()}) panel...")
        _build_combined_week_panel_for_index(group_results, ref_day, extra_ref_idx, point_i, point_j,
                                              save_dir, out_name=f'week_{date_str}_panel.png')

    print("[ALL] Ensemble dispersion (rank histogram + spread vs RMSE)...")
    plot_combined_dispersion_analysis(ref_models_data, ref_obs_data, ref['weekly'], extra_dispersion, save_dir,
                                       mask=ref.get('mask'))

    print(f"[ok] [ALL] figures saved: {save_dir}")
    return {'weekly_all': weekly_all, 'pooled_all': pooled_all, 'save_dir': save_dir}


# %% 7. Pipeline entry point
# =========================================================
# 7. Pipeline entry point
# Evaluation-region mask and main OBS selection.
# =========================================================
_EVAL_MASK_CACHE = {}


def _active_eval_mask_file():
    """Path of the evaluation-region mask file when config.USE_EVAL_MASK is on for this variable."""
    use = globals().get('USE_EVAL_MASK', True)
    if isinstance(use, dict):
        use = use.get(TARGET_VAR, False)
    return globals().get('EVAL_MASK_FILE') if use else None


def _read_eval_mask_file(path, var=None):
    """Read config.EVAL_MASK_FILE (.nc or .npz[mask, lat, lon]) -> (inside bool lat x lon, lat, lon 0-360)."""
    key = (path, var)
    if key in _EVAL_MASK_CACHE:
        return _EVAL_MASK_CACHE[key]
    if str(path).lower().endswith('.npy'):
        m = np.load(path)
        while m.ndim > 2:
            m = m[0]
        grid = globals().get('EVAL_MASK_NPY_GRID')
        cfile = globals().get('EVAL_MASK_COORD_FILE')
        if not grid and cfile:   # read coordinates from a netCDF on the same grid (e.g. a training input file)
            with xr.open_dataset(cfile) as cds:
                latn = next((n for n in (LAT_NAME, 'lat', 'latitude') if n in cds.coords or n in cds.variables), None)
                lonn = next((n for n in (LON_NAME, 'lon', 'longitude') if n in cds.coords or n in cds.variables), None)
                if latn is None or lonn is None:
                    raise ValueError(f"[error] lat/lon coordinates not found in EVAL_MASK_COORD_FILE: {cfile}")
                la, lo = cds[latn].values.astype(float), cds[lonn].values.astype(float)
            if (len(la), len(lo)) != tuple(m.shape):
                raise ValueError(f"[error] mask shape {m.shape} differs from the EVAL_MASK_COORD_FILE grid {(len(la), len(lo))}.")
            grid = {'lat': (la[0], la[-1]), 'lon': (lo[0], lo[-1])}
            if not (np.allclose(np.diff(la), (la[-1] - la[0]) / (len(la) - 1)) and np.allclose(np.diff(lo), (lo[-1] - lo[0]) / (len(lo) - 1))):
                print("[warn] coordinates are not evenly spaced; assuming even spacing from the first/last values.")
        if not grid:
            raise ValueError(f"[error] {os.path.basename(path)} is a .npy (shape {m.shape}) without coordinates; set config.EVAL_MASK_NPY_GRID = "
                             f"{{'lat': (first-row lat, last-row lat), 'lon': (first-col lon, last-col lon)}}.")
        la = np.linspace(grid['lat'][0], grid['lat'][1], m.shape[0])   # (also for coordinates read from the coordinate file)
        lo = np.linspace(grid['lon'][0], grid['lon'][1], m.shape[1])
        print(f"[info] evaluation mask (.npy) shape {m.shape}, lat {la[0]:.2f}→{la[-1]:.2f} (spacing {abs(la[1]-la[0]):.3f} deg), "
              f"lon {lo[0]:.2f}→{lo[-1]:.2f} (spacing {abs(lo[1]-lo[0]):.3f} deg)")
    elif str(path).lower().endswith('.npz'):
        z = np.load(path)
        m, la, lo = np.asarray(z['mask']), np.asarray(z['lat'], float), np.asarray(z['lon'], float)
    else:
        with xr.open_dataset(path) as ds:
            if var is None:
                cands = [v for v in ds.data_vars if ds[v].ndim >= 2]
                if not cands:
                    raise ValueError(f"[error] no variable with 2 or more dimensions in the mask file: {path}")
                var = cands[0]
            da = ds[var]
            lat_names, lon_names = (LAT_NAME, 'lat', 'latitude', 'y'), (LON_NAME, 'lon', 'longitude', 'x')
            latn = next((n for n in lat_names if n in da.dims), None)
            lonn = next((n for n in lon_names if n in da.dims), None)
            if latn is None or lonn is None:
                raise ValueError(f"[error] cannot find lat/lon axes in dims {da.dims} of mask variable '{var}'.")
            for d in [d for d in da.dims if d not in (latn, lonn)]:   # extra axes such as time: first value only
                da = da.isel({d: 0})
            da = da.transpose(latn, lonn)
            m, la, lo = da.values, ds[latn].values.astype(float), ds[lonn].values.astype(float)
    inside = np.isfinite(m.astype(float)) & (m.astype(float) != 0)
    out = (inside, la, np.mod(lo, 360.0))
    _EVAL_MASK_CACHE[key] = out
    return out


def eval_mask_fraction_on_grid(lat, lon):
    """Fraction (0-1) of each evaluation grid cell inside EVAL_MASK_FILE (the file grid may be finer)."""
    path = _active_eval_mask_file()
    if not os.path.exists(path):
        raise FileNotFoundError(f"[error] config.EVAL_MASK_FILE not found: {path}")
    inside, la, lo = _read_eval_mask_file(path, globals().get('EVAL_MASK_VAR'))
    lat, lon = np.asarray(lat, float), np.mod(np.asarray(lon, float), 360.0)
    hy = abs(float(np.median(np.diff(np.sort(lat))))) / 2 if len(lat) > 1 else GRID_RES_DEG / 2
    hx = abs(float(np.median(np.diff(np.sort(lon))))) / 2 if len(lon) > 1 else GRID_RES_DEG / 2
    eps = 1e-6
    frac = np.zeros((len(lat), len(lon)), dtype=float)
    for i, y in enumerate(lat):
        sy = np.where((la >= y - hy - eps) & (la < y + hy - eps))[0]
        if sy.size == 0:
            sy = np.array([int(np.argmin(np.abs(la - y)))])
        for j, x in enumerate(lon):
            dxs = (lo - x + 180.0) % 360.0 - 180.0   # signed longitude difference (wrap-around)
            sx = np.where((dxs >= -hx - eps) & (dxs < hx - eps))[0]
            if sx.size == 0:
                sx = np.array([int(np.argmin(np.abs(dxs)))])
            frac[i, j] = inside[np.ix_(sy, sx)].mean()
    return frac


def eval_mask_on_grid(lat, lon, ocean_mask=None):
    """Map the EVAL_MASK_FILE mask onto the evaluation grid; None when EVAL_MASK_FILE is None (no region limit)."""
    if not _active_eval_mask_file():
        return None
    frac = eval_mask_fraction_on_grid(lat, lon)
    out = frac >= float(globals().get('EVAL_MASK_MIN_FRACTION', 0.5))
    cmin = globals().get('EVAL_MASK_COASTAL_MIN_FRACTION')
    if ocean_mask is not None and cmin is not None:
        from scipy.ndimage import binary_dilation
        ocean = np.asarray(ocean_mask, dtype=bool)
        coastal = ocean & binary_dilation(~ocean, structure=np.ones((3, 3), bool))
        out = out | (coastal & (frac >= float(cmin)) & (frac > 0))
    return out


def eval_region_text():
    """Evaluation-region text for the report title slide."""
    path = _active_eval_mask_file()
    if path:
        return f"Evaluation region: {globals().get('EVAL_MASK_LABEL', 'region mask')} ({os.path.basename(str(path))})"
    return 'Evaluation region: full common domain (grid cells valid in all models)'


def plot_eval_mask_check(lat, lon, tag=''):
    """[Check] Overlay the original mask grid (gray) and the mask on the evaluation grid (blue) on the coastline."""
    path = _active_eval_mask_file()
    if not path:
        return None
    inside, la, lo = _read_eval_mask_file(path, globals().get('EVAL_MASK_VAR'))
    ev = eval_mask_on_grid(lat, lon)
    fig, ax = plt.subplots(figsize=(8, 7), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.pcolormesh(lo, la, np.where(inside, 1.0, np.nan), cmap='Greys', vmin=0, vmax=2, shading='auto', transform=ccrs.PlateCarree())
    dy, dx = abs(float(np.median(np.diff(np.sort(lat))))), abs(float(np.median(np.diff(np.sort(lon)))))
    ye, xe = np.sort(lat) , np.sort(lon)
    ev_s = ev[np.argsort(lat)][:, np.argsort(lon)]
    ax.pcolormesh(np.append(xe - dx / 2, xe[-1] + dx / 2), np.append(ye - dy / 2, ye[-1] + dy / 2),
                  np.where(ev_s, 1.0, np.nan), cmap='Blues', vmin=0, vmax=2, alpha=0.45, shading='flat', transform=ccrs.PlateCarree())
    ax.coastlines()
    ax.gridlines(draw_labels=True, linewidth=0.3)
    ax.set_title(f'Evaluation mask check{tag}: gray = mask file cells ({inside.sum()}), blue = evaluation cells inside ({int(ev.sum())})', fontsize=11)
    os.makedirs(SAVE_DIR, exist_ok=True)
    out = os.path.join(SAVE_DIR, _pfx('eval_mask_check.png'))
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"evaluation mask check figure saved: {out}")
    return out


def crop_to_eval_mask_bbox(models_data, obs_data, lat, lon):
    """Crop all data to the smallest lat/lon box containing the inside of EVAL_MASK_FILE (removes map margins)."""
    if not _active_eval_mask_file() or not globals().get('EVAL_MASK_CROP_TO_BBOX', True):
        return models_data, obs_data, lat, lon
    inside = eval_mask_fraction_on_grid(lat, lon) > 0   # include cells that overlap at all so coastal cells are kept
    if not inside.any():
        raise ValueError("[error] The evaluation mask (EVAL_MASK_FILE) has no grid point inside the common domain; "
                         "check the lat/lon range and the longitude convention (0-360) of the mask file.")
    ii, jj = np.where(inside.any(axis=1))[0], np.where(inside.any(axis=0))[0]
    dom = {'lat': (float(np.min(lat[ii])), float(np.max(lat[ii]))), 'lon': (float(np.min(lon[jj])), float(np.max(lon[jj])))}
    print(f"cropping to the bounding box of the evaluation mask: lat {dom['lat']}, lon {dom['lon']}")
    return crop_to_config_domain(models_data, obs_data, lat, lon, dom)


def _attach_obs_ext_fallback(obs_data, obs_path, day):
    """If the main OBS file lacks ext_*, take them from another OBS candidate of the same variable / start date (same grid shape)."""
    import glob as _glob
    if _obs_ext_keys(obs_data):
        print(f"  [ok] [{day}] OBS ext_* variables found: {os.path.basename(str(obs_path))}")
        return obs_data
    cands = []
    _d = OBS_NC_PATH_BY_INIT_DAY.get(day)
    if _d:
        cands.append(_d)
    _t = globals().get('OBS_BASELINE_PATH_TEMPLATE')
    if _t:
        try:
            cands += sorted(_glob.glob(_t.format(day=day, period='*')))
        except Exception:
            pass
    cands += sorted(_glob.glob(os.path.join(OBS_DIR, f'OBS_{TARGET_VAR}_{day}_*.nc')))
    seen = {os.path.abspath(str(obs_path))}
    ref_shape = np.asarray(obs_data['ano']).shape[-2:] if obs_data.get('ano') is not None else None
    for c in cands:
        ac = os.path.abspath(str(c))
        if ac in seen or not os.path.exists(ac):
            continue
        seen.add(ac)
        try:
            with xr.open_dataset(ac) as ds:
                ext = _read_obs_ext(ds)
            ext = {k: v for k, v in ext.items()}
            if ext and (ref_shape is None or all(v.shape[-2:] == ref_shape for v in ext.values())):
                obs_data.update(ext)
                print(f"  [ok] [{day}] main OBS file has no ext_*; taken from another file: {os.path.basename(ac)} ({list(ext)})")
                return obs_data
        except Exception as e:
            print(f"  [warn] [{day}] failed to read ext_* candidate {os.path.basename(ac)}: {e}")
    print(f"  [info] [{day}] no OBS candidate file has ext_* variables; 'OBS vs climatology' is skipped. "
          f"(check: ncdump -h <OBS file> | grep ext_ ; files checked: {[os.path.basename(str(obs_path))] + [os.path.basename(c) for c in cands]})")
    return obs_data


def _resolve_main_obs(day):
    """Choose the main OBS file and loader (config.MAIN_OBS_BASELINE_PERIOD selects the baseline-period file)."""
    per = globals().get('MAIN_OBS_BASELINE_PERIOD')
    if per:
        tmpl = globals().get('OBS_BASELINE_PATH_TEMPLATE', f'{OBS_DIR}OBS_{TARGET_VAR}_{{day}}_{TARGET_YEAR}_EA_b{{period}}.nc')
        dtitle = str(day).title()
        if str(per).lower() == 'auto':
            import glob
            cands = sorted(glob.glob(tmpl.format(day=dtitle, period='*')))
            pref = _clim_period_table().get('OBS')
            path = None
            if pref:
                pp = tmpl.format(day=dtitle, period=_period_ascii(pref))
                path = pp if pp in cands else None
            if path is None and cands:
                path = cands[0]
                if len(cands) > 1:
                    print(f"[info] [{day}] several baseline-period OBS files; using {os.path.basename(path)}. Candidates: "
                          + ', '.join(os.path.basename(c) for c in cands) + " (pin one via config.MAIN_OBS_BASELINE_PERIOD_BY_VAR)")
            if path is None:
                path = tmpl.format(day=dtitle, period='*')
        else:
            path = tmpl.format(day=dtitle, period=_period_ascii(per))
        if os.path.exists(path):
            print(f"[info] [{day}] main OBS: {os.path.basename(path)}")
            return path, _load_obs_flexible
        print(f"[warn] [{day}] no file for MAIN_OBS_BASELINE_PERIOD={per}; falling back to the existing OBS file: {path}")
    return OBS_NC_PATH_BY_INIT_DAY.get(day), load_obs_data


def _load_group_data(day, names, model_paths, model_profiles):
    """Load the data of one day group ('THU' | 'MON') and crop to the common domain within that group."""
    obs_path, obs_loader = _resolve_main_obs(day)
    if not obs_path or not os.path.exists(obs_path):
        print(f"[warn] [{day} group] OBS file not found; skipping this group ({', '.join(names)}): {obs_path}")
        return None

    sub_paths = {n: model_paths[n] for n in names}
    sub_profiles = {n: model_profiles[n] for n in names}

    print(f"[{day}] Loading data...  |  OBS: {os.path.basename(obs_path)}")
    lat, lon = load_lat_lon(obs_path)
    models_data = load_available_models(sub_paths, sub_profiles, target_lat=lat,
                                         target_var=TARGET_VAR, exclude_by_var=EXCLUDE_MODELS_BY_VAR)
    if not models_data:
        print(f"[warn] [{day} group] no loadable model file; skipping this group.")
        return None
    obs_data = obs_loader(obs_path)
    obs_data = _attach_obs_ext_fallback(obs_data, obs_path, day)

    print(f"[{day}] Checking common domain (lat/lon) and cropping (within the group)...")
    models_data, obs_data, lat, lon = crop_to_common_domain(models_data, obs_data)

    if DOMAIN is not None:
        print(f"[{day}] Applying config.DOMAIN restriction...")
        models_data, obs_data, lat, lon = crop_to_config_domain(models_data, obs_data, lat, lon, DOMAIN)

    if _active_eval_mask_file() and not globals().get('_EVAL_MASK_PLOTTED'):
        globals()['_EVAL_MASK_PLOTTED'] = True
        try:
            plot_eval_mask_check(lat, lon, tag=f' ({day} grid)')
        except Exception as e:
            print(f"[warn] mask check figure failed (ignored): {type(e).__name__}: {e}")
    models_data, obs_data, lat, lon = crop_to_eval_mask_bbox(models_data, obs_data, lat, lon)

    print(f"[{day}] Checking grid consistency...")
    check_grid_consistency(models_data, obs_data, lat, lon)

    return {'day': day, 'names': names, 'models_data': models_data, 'obs_data': obs_data,
            'lat': lat, 'lon': lon, 'trend_src': {'obs_path': obs_path, 'model_paths': sub_paths}}


def _finish_group_pipeline(day, names, models_data, obs_data, lat, lon, ai_model,
                            save_dir, point_i, point_j, week_idx, make_pptx, ref_week_date=None,
                            full_output=True, trend_src=None, exclude_dates=None):
    """Second half of the group pipeline: time alignment, mask, week selection, metrics (+ figures / report when full_output).

    exclude_dates: week starts (from any day group) to drop from the evaluation of every model; see exclude_weeks.
    """
    print(f"\n===== [{day} group] models: {', '.join(names)}  |  "
          f"{'full report' if full_output else 'computation for the combined (_ALL) comparison only'} =====")

    print(f"[{day}] Checking common period (within this group only: identical start weekday)...")
    models_data, obs_data, common_weeks = align_to_common_period(models_data, obs_data)

    print(f"[{day}] Computing and applying common land-sea mask...")
    ocean_mask = compute_common_land_mask(models_data)
    region_mask = eval_mask_on_grid(lat, lon, ocean_mask=ocean_mask)
    if region_mask is not None:
        n_before = int(ocean_mask.sum())
        n_strict = int((ocean_mask & eval_mask_on_grid(lat, lon)).sum())
        ocean_mask = ocean_mask & region_mask
        print(f"[{day}] evaluation mask applied ({os.path.basename(str(_active_eval_mask_file()))}): valid points {n_before} -> {int(ocean_mask.sum())} "
              f"({n_strict} strict + {int(ocean_mask.sum()) - n_strict} coastal cells added)")
        if not ocean_mask.any():
            raise ValueError("[error] The evaluation mask and the ocean grid do not intersect; check the mask file.")
    apply_common_mask(models_data, obs_data, ocean_mask)
    exclude_weeks(models_data, obs_data, common_weeks, exclude_dates, label=day)

    if ref_week_date is not None:
        match = nearest_index_map([ref_week_date], common_weeks)
        if match[0] >= 0:
            group_week_idx = int(match[0])
            print(f"  [{day}] nearest start date to the reference date ({ref_week_date.date()}) of the other group: "
                  f"{common_weeks[group_week_idx].date()} chosen as this group's week panel.")
        else:
            group_week_idx = min(week_idx, len(common_weeks) - 1)
            print(f"  [warn] [{day}] no week within the tolerance"
                  f"({CROSS_GROUP_MATCH_TOLERANCE_DAYS} d) of the reference date ({ref_week_date.date()}); using week_idx={group_week_idx}"
                  f"({common_weeks[group_week_idx].date()}) instead.")
    elif globals().get('EXAMPLE_WEEK_DATE'):
        # config.EXAMPLE_WEEK_DATE (e.g. '2025-09-01') replaces WEEK_IDX by the week starting nearest that date.
        group_week_idx = _nearest_common_week_index(common_weeks, EXAMPLE_WEEK_DATE)
        print(f"  [{day}] EXAMPLE_WEEK_DATE={EXAMPLE_WEEK_DATE} -> nearest start date {common_weeks[group_week_idx].date()} "
              f"(week {group_week_idx + 1}) chosen as the example week.")
    else:
        group_week_idx = min(week_idx, len(common_weeks) - 1)
        if group_week_idx != week_idx:
            print(f"  [warn] [{day}] week_idx={week_idx} exceeds the number of weeks of this group ({len(common_weeks)}); "
                  f"adjusted to {group_week_idx}.")

    print(f"[{day}] Computing skill maps + weekly metrics...")
    skill_maps = compute_skill_maps(models_data, obs_data)
    # Summary metrics (pooled/weekly/grid mean) use the common grid only; maps keep individual grids.
    common_mask = compute_common_mask(models_data, obs_data)
    weekly = compute_all_weekly_metrics(models_data, obs_data, mask=common_mask)
    fss_curve = compute_fss_curve(models_data, obs_data, mask=common_mask)   # {model: pooled FSS vs n} (FSS_MODE)
    fss_curve_det = compute_fss_curve(models_data, obs_data, mask=common_mask, mode='mean')   # extra: ensemble-mean (deterministic) version
    fss_f0 = compute_obs_event_base_rate(obs_data, common_mask)   # for the FSS 'useful' reference line

    if not full_output:
        # No per-group folders/figures/reports here: only what the combined (ALL) comparison needs is kept.
        pooled = compute_pooled_domain_metrics(models_data, obs_data, mask=common_mask)
        print(f"[ok] [{day} group] computation for the combined (_ALL) comparison done (no per-group folder/report).")
        return {
            'day': day, 'names': names, 'save_dir': None,
            'lat': lat, 'lon': lon, 'models_data': models_data, 'obs_data': obs_data,
            'common_weeks': common_weeks, 'week_idx': group_week_idx,
            'weekly': weekly, 'pooled': pooled, 'skill_maps': skill_maps, 'fss_curve': fss_curve, 'fss_curve_det': fss_curve_det,
            'mask': common_mask, 'fss_f0': fss_f0, 'trend_src': trend_src,
            'dashboard_png': None, 'pdf_report': None, 'pptx_report': None,
        }

    group_save_dir = os.path.join(save_dir, day)
    os.makedirs(group_save_dir, exist_ok=True)

    print(f"[{day}][Section A] Point timeseries + ranking (this group's own start dates)...")
    plot_point_climatology(models_data, obs_data, point_i, point_j, lat, lon, group_save_dir)
    plot_point_anomaly(models_data, obs_data, point_i, point_j, lat, lon, group_save_dir)
    plot_point_dep90(models_data, obs_data, point_i, point_j, lat, lon, group_save_dir)

    print(f"[{day}][Section B] Domain-wide skill maps...")
    plot_skill_maps(skill_maps, lat, lon, _n_eval_weeks(obs_data), group_save_dir, mask=common_mask)
    plot_skill_map_groups([(nm, lat, lon, {m: skill_maps[m][nm] for m in skill_maps}, common_mask)
                           for nm in next(iter(skill_maps.values()))], group_save_dir, n_weeks=_n_eval_weeks(obs_data))

    print(f"[{day}][Section B-2] Annual extreme week frequency/intensity maps (OBS vs models)...")
    plot_extreme_week_maps(models_data, obs_data, lat, lon, group_save_dir)
    plot_obs_extreme_vs_climatology(obs_data, lat, lon, group_save_dir)

    print(f"[{day}][Section C] Week {group_week_idx + 1} panel (nearest start date)...")
    plot_week_panel(models_data, obs_data, group_week_idx, lat, lon, group_save_dir, mask=common_mask)
    # Weeks starting at config.EXTRA_WEEK_DATES are handled like the default WEEK_IDX.
    for date_str in EXTRA_WEEK_DATES:
        extra_idx = _nearest_common_week_index(common_weeks, date_str)
        print(f"[{day}][Section C-extra] week nearest '{date_str}' (week {extra_idx + 1}, "
              f"{common_weeks[extra_idx].date()}) panel...")
        plot_week_panel(models_data, obs_data, extra_idx, lat, lon, group_save_dir,
                         out_name=f'week_{date_str}_panel.png', mask=common_mask)

    print(f"[{day}][Section D] Weekly metrics timeseries + heatmap + pooled ranking + radar...")
    pooled = plot_weekly_metrics_timeseries(weekly, models_data, obs_data, group_save_dir, mask=common_mask)
    plot_weekly_metrics_heatmap(weekly, list(models_data.keys()), obs_data, group_save_dir)
    weekly_mean_g = _weekly_mean_metrics(weekly, models_data.keys())
    grid_mean_g = _grid_mean_metrics(skill_maps, models_data.keys(), mask=common_mask, lat=lat)
    plot_radar_pooled_metrics(pooled, weekly_mean_g, grid_mean_g, group_save_dir)

    print(f"[{day}][Section E] Ensemble dispersion analysis...")
    plot_dispersion_analysis(models_data, obs_data, weekly, group_save_dir, mask=common_mask)
    plot_fss_vs_neighborhood(fss_curve, FSS_CURVE_N_LIST, group_save_dir, f0=fss_f0, curves_det=fss_curve_det)

    if globals().get('RUN_TREND', True):
        print(f"[{day}][Section F] Trend (Theil–Sen /10yr, Mann–Kendall p) point/domain-mean/map figures...")
        try:
            run_trend_analysis(collect_trend_pairs(day, models_data, lat, lon, common_mask, trend_src, weeks=common_weeks),
                               group_save_dir, float(lat[point_i]), float(lon[point_j]),
                               target_date=common_weeks[group_week_idx])
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[warn] [{day}] error in the trend analysis; skipped: {type(e).__name__}: {e}")

    print(f"[{day}][Section 6] Performance table + summary dashboard + report export...")
    plot_performance_comparison_table(pooled, group_save_dir, ai_label=ai_model.label)
    plot_ranking_summary(pooled, group_save_dir, ai_label=ai_model.label)
    plot_baseline_event_table([(day, models_data, obs_data, common_mask)], group_save_dir, ai_label=ai_model.label)
    manifest_core = build_report_manifest(point_i, point_j, group_week_idx, include_examples=False)
    report_layout = build_report_layout(point_i, point_j, group_week_idx,
                                         point_lat=float(lat[point_i]), point_lon=float(lon[point_j]),
                                         include_examples=True)
    models_label = ', '.join(names)
    dashboard_path = create_summary_dashboard(group_save_dir, manifest_core, ai_model)
    pdf_path = create_pdf_report(group_save_dir, report_layout, ai_model, _n_eval_weeks(obs_data),
                                  models_label=models_label)
    pptx_path = (create_pptx_report(group_save_dir, report_layout, ai_model, _n_eval_weeks(obs_data),
                                     models_label=models_label) if make_pptx else None)

    print(f"[ok] [{day} group] figures/report saved: {group_save_dir}")
    return {
        'day': day, 'names': names, 'save_dir': group_save_dir,
        'lat': lat, 'lon': lon, 'models_data': models_data, 'obs_data': obs_data,
        'common_weeks': common_weeks, 'week_idx': group_week_idx,
        'weekly': weekly, 'pooled': pooled, 'skill_maps': skill_maps, 'fss_curve': fss_curve, 'fss_curve_det': fss_curve_det,
        'mask': common_mask, 'fss_f0': fss_f0, 'trend_src': trend_src,
        'dashboard_png': dashboard_path, 'pdf_report': pdf_path, 'pptx_report': pptx_path,
    }


def _apply_global_common_mask(group_results):
    """Common grid for the combined comparison across day groups."""
    if len(group_results) < 2:
        return None
    ref_day = max(group_results, key=lambda d: len(group_results[d]['names']))
    ref = group_results[ref_day]
    gmask = np.ones((len(ref['lat']), len(ref['lon'])), dtype=bool)
    for res in group_results.values():
        m = _mask_to_grid(res.get('mask'), res['lat'], res['lon'], ref['lat'], ref['lon'])
        if m is not None:
            gmask &= m
    if not gmask.any():
        print("  [warn] no grid points common to all groups; using the per-group grids for the metrics.")
        return None
    print(f"[ALL] recomputing summary metrics (pooled/weekly/grid) on the cross-group common grid {int(gmask.sum())}/{gmask.size}...")
    for day, res in group_results.items():
        mg = _mask_to_grid(gmask, ref['lat'], ref['lon'], res['lat'], res['lon'])
        res['mask'] = mg
        res['weekly'] = compute_all_weekly_metrics(res['models_data'], res['obs_data'], mask=mg)
        res['pooled'] = compute_pooled_domain_metrics(res['models_data'], res['obs_data'], mask=mg)
        res['fss_curve'] = compute_fss_curve(res['models_data'], res['obs_data'], mask=mg)
        res['fss_curve_det'] = compute_fss_curve(res['models_data'], res['obs_data'], mask=mg, mode='mean')
        res['fss_f0'] = compute_obs_event_base_rate(res['obs_data'], mg)
    return gmask


def audit_week_alignment(group_results, main_day):
    """Date-alignment audit: within a group all model / OBS times equal the common weeks; across groups the nearest start date is used."""
    print("\n[date alignment audit]")
    for day, res in group_results.items():
        cw = pd.DatetimeIndex(res['common_weeks'])
        wd = sorted({t.day_name()[:3] for t in cw})
        bad = [nm for nm, d in res['models_data'].items() if not pd.DatetimeIndex(d['time']).equals(cw)]
        if not pd.DatetimeIndex(res['obs_data']['time']).equals(cw):
            bad.append('OBS')
        print(f"  • [{day}] {len(cw)} evaluation weeks ({cw[0].date()} ~ {cw[-1].date()}), start weekday {'/'.join(wd)}, "
              f"example week (idx {res['week_idx']}) = {cw[res['week_idx']].date()}  |  "
              + ("all model/OBS dates match within the group [ok]" if not bad else f"[warn] data whose dates differ from the common weeks: {bad}"))
        gaps = np.diff(cw.values).astype('timedelta64[D]').astype(int)
        if (gaps != 7).any():
            miss = [f"{cw[k].date()}→{cw[k + 1].date()}" for k in np.where(gaps != 7)[0][:5]]
            print(f"    [warn] {int((gaps != 7).sum())} gaps other than 7 days (weeks missing from the common weeks): {', '.join(miss)}")
    if len(group_results) > 1:
        ref = group_results[main_day]
        rw = pd.DatetimeIndex(ref['common_weeks'])
        for day, res in group_results.items():
            if day == main_day:
                continue
            ow = pd.DatetimeIndex(res['common_weeks'])
            idx = nearest_index_map(rw, ow)
            ok = idx >= 0
            off = np.array([(ow[idx[k]] - rw[k]).days for k in np.where(ok)[0]])
            used = set(idx[ok].tolist())
            print(f"  • [{main_day}→{day}] matched {int(ok.sum())}/{len(rw)} weeks, start-date difference {off.min():+d}~{off.max():+d} d "
                  f"(mean {off.mean():+.1f}), {int((~ok).sum())} weeks only in {main_day}, {len(ow) - len(used)} only in {day}")
        print("  [info] Groups with different weekdays cannot start on the same date, so the nearest start date is used. Summary metrics (pooled/skill map) in the ALL folder are "
              "computed by each group on all its own evaluation weeks (group OBS); only week-wise figures (week panel / series / trend maps) are date-matched.")


# %% Baseline period of the AI model: the main OBS follows it
# =========================================================
# Baseline period of the AI model: the main OBS follows it
# =========================================================
_USER_MAIN_OBS_PERIOD = globals().get('MAIN_OBS_BASELINE_PERIOD', 'auto')
_USER_CLIM_PERIOD_BY_VAR = {k: dict(v) for k, v in globals().get('CLIM_PERIOD_BY_VAR', {}).items()}


def _ai_baseline_period_from_file(nc_path):
    """Baseline period 'YYYY-YYYY' of a converted AI file, read from its climatology_source attribute (None if absent)."""
    import re
    try:
        with xr.open_dataset(nc_path) as ds:
            src = str(ds.attrs.get('climatology_source', ''))
    except Exception:
        return None
    m = re.search(r'_b(\d{4})-(\d{4})', os.path.basename(src))
    return f'{m.group(1)}\u2013{m.group(2)}' if m else None


def _available_obs_baseline_periods():
    """Baseline periods that have a rebuilt OBS file OBS_{var}_{Thu|Mon}_{year}_EA_b{period}.nc in OBS_DIR."""
    import glob
    import re
    tmpl = globals().get('OBS_BASELINE_PATH_TEMPLATE',
                         f'{OBS_DIR}OBS_{TARGET_VAR}_{{day}}_{TARGET_YEAR}_EA_b{{period}}.nc')
    found = set()
    for day in ('Thu', 'Mon'):
        for path in glob.glob(tmpl.format(day=day, period='*')):
            m = re.search(r'_b(\d{4})-(\d{4})\.nc$', path)
            if m:
                found.add(f'{m.group(1)}\u2013{m.group(2)}')
    return sorted(found)


def _apply_ai_baseline(ai_model):
    """With an AI model and MAIN_OBS_BASELINE_PERIOD 'auto', follow the AI baseline period.

    AI period = climatology_source of its file; main OBS = the b-file of the same period, else the nearest one (warning).
    A period pinned in config.MAIN_OBS_BASELINE_PERIOD_BY_VAR, or no AI model, leaves the settings as configured.
    """
    globals()['MAIN_OBS_BASELINE_PERIOD'] = _USER_MAIN_OBS_PERIOD   # repeated runs in one session start from the config
    globals()['CLIM_PERIOD_BY_VAR'] = {k: dict(v) for k, v in _USER_CLIM_PERIOD_BY_VAR.items()}
    if not ai_model.enabled:
        return
    ai_per = _ai_baseline_period_from_file(ai_model.nc_path)
    pinned = _USER_MAIN_OBS_PERIOD
    if pinned is not None and str(pinned).lower() != 'auto':
        if ai_per and _period_ascii(ai_per) != _period_ascii(pinned):
            print(f"[warn] main OBS baseline is pinned to {pinned} but the AI model baseline is {ai_per}; "
                  f"set MAIN_OBS_BASELINE_PERIOD_BY_VAR['{TARGET_VAR}'] = 'auto' to follow the AI model.")
        return
    if pinned is None:
        return   # original OBS files requested explicitly
    if ai_per is None:
        print(f"[info] no baseline period in the climatology_source of {os.path.basename(ai_model.nc_path)}; "
              f"keeping AI {_clim_period_table().get('AI')} from CLIM_PERIOD settings")
        return
    per_var = dict(globals()['CLIM_PERIOD_BY_VAR'].get(TARGET_VAR, {}))
    per_var['AI'] = ai_per
    avail = _available_obs_baseline_periods()
    obs_per = None
    if ai_per in avail:
        obs_per = ai_per
    elif avail:
        c = _period_center_year(ai_per)
        obs_per = min(avail, key=lambda p: abs(_period_center_year(p) - c))
        print(f"[warn] no OBS baseline file for the AI baseline {ai_per}; using the nearest period {obs_per} "
              f"(available: {', '.join(avail)})")
    else:
        print(f"[warn] no OBS baseline-period files (OBS_..._b*.nc) found; the original OBS files are used and "
              f"OBS stays {_clim_period_table().get('OBS')}")
    if obs_per:
        per_var['OBS'] = obs_per
        globals()['MAIN_OBS_BASELINE_PERIOD'] = _period_ascii(obs_per)
        print(f"[info] AI baseline {ai_per} (climatology_source); main OBS baseline {obs_per}")
    globals()['CLIM_PERIOD_BY_VAR'][TARGET_VAR] = per_var


def run_comparison_pipeline(ai_model=None, save_dir=None, point_i=None, point_j=None, week_idx=None,
                             make_pptx=None, point_lat=None, point_lon=None):
    """Run the whole pipeline: figures (sections A-E) and the performance table / dashboard / report (section 6)."""
    print(f"settings: FSS_N={FSS_N}, FSS_CURVE_N_LIST={list(FSS_CURVE_N_LIST)}, GRID_RES_DEG={GRID_RES_DEG}")
    print(f"OBS reference (official ground truth of the benchmark) for {TARGET_VAR}: {OBS_REF}")
    ai_model = ai_model or DEFAULT_AI_MODEL
    errors = validate_ai_model_input(ai_model)
    if errors:
        raise ValueError("[error] Invalid AI model input:\n- " + "\n- ".join(errors))
    _apply_ai_baseline(ai_model)

    # File-name prefix of this run ({variable}_{AI model}_), applied to every output.
    _FNAME_CTX['ai_label'] = ai_model.label if ai_model.enabled else None
    if not ai_model.enabled:
        print('[info] no AI model: comparing dynamical models only: ' + ', '.join(MODELS))

    save_dir = save_dir if save_dir is not None else SAVE_DIR
    # The example grid point is given as real lat/lon (POINT_LAT / POINT_LON), not as an index.
    _cfg_i, _cfg_j = globals().get('POINT_I'), globals().get('POINT_J')
    if point_i is None and point_j is None and point_lat is None and point_lon is None:
        if _cfg_i is not None and _cfg_j is not None:
            point_i, point_j = _cfg_i, _cfg_j
    point_lat = point_lat if point_lat is not None else globals().get('POINT_LAT', 36.0)
    point_lon = point_lon if point_lon is not None else globals().get('POINT_LON', 130.5)
    week_idx = week_idx if week_idx is not None else WEEK_IDX
    make_pptx = make_pptx if make_pptx is not None else MAKE_PPTX
    os.makedirs(save_dir, exist_ok=True)

    model_paths, model_profiles = build_model_registry(ai_model)
    groups = group_models_by_init_day(list(model_paths.keys()))
    main_day = sorted(groups, key=lambda d: (-len(groups[d]), d != 'THU', d))[0]

    # Stage 1: load all day groups and crop to the common domain within each group.
    loaded = {}
    for day, names in groups.items():
        data = _load_group_data(day, names, model_paths, model_profiles)
        if data is not None:
            loaded[day] = data

    if not loaded:
        raise ValueError("[error] No initialization-day group has a loadable model/OBS combination; "
                          "check MODELS / OBS_NC_PATH_BY_INIT_DAY in config.py.")

    # Stage 1.5: with two or more day groups, intersect lat/lon domains across groups.
    if len(loaded) > 1:
        lat_lon_by_day = {d: (v['lat'], v['lon']) for d, v in loaded.items()}
        global_lat, global_lon = compute_global_common_grid(lat_lon_by_day)
        print(f"\n[domain match] common domain of {len(loaded)} day groups ({'+'.join(loaded)}): "
              f"lat {len(global_lat)}, lon {len(global_lon)} "
              f"({global_lat[0]:.2f}~{global_lat[-1]:.2f}N, {global_lon[0]:.2f}~{global_lon[-1]:.2f}E)")
        for day, data in loaded.items():
            before = (len(data['lat']), len(data['lon']))
            md, od, g_lat, g_lon = crop_to_given_domain(data['models_data'], data['obs_data'],
                                                          data['lat'], data['lon'], global_lat, global_lon)
            data['models_data'], data['obs_data'], data['lat'], data['lon'] = md, od, g_lat, g_lon
            after = (len(g_lat), len(g_lon))
            if before != after:
                print(f"  [{day}] cropped to the cross-group domain {before[0]}x{before[1]} -> "
                      f"{after[0]}x{after[1]}")

    # Convert the example point (lat/lon) to indices of the final evaluation domain after the cross-group crop.
    if point_i is None or point_j is None:
        _ref_lat, _ref_lon = loaded[main_day]['lat'], loaded[main_day]['lon']
        point_i = _nearest_scalar_index(point_lat, _ref_lat)
        point_j = _nearest_scalar_index(point_lon, _ref_lon)
        _got_lat, _got_lon = float(_ref_lat[point_i]), float(_ref_lon[point_j])
        print(f"example grid point: requested {point_lat:g}N, {point_lon:g}E -> selected {_got_lat:g}N, {_got_lon:g}E "
              f"(index i={point_i}, j={point_j})")
        if abs(_got_lat - point_lat) > 0.76 or abs(_got_lon - point_lon) > 0.76:
            print(f"[warn] requested lat/lon is more than 0.75 deg from the evaluation grid "
                  f"(domain lat {float(np.min(_ref_lat)):g}~{float(np.max(_ref_lat)):g}N, "
                  f"lon {float(np.min(_ref_lon)):g}~{float(np.max(_ref_lon)):g}E) ; check POINT_LAT / POINT_LON.")

    # Stage 2: time alignment -> mask -> week_idx -> metrics (+ figures/report when full_output).
    ordered_days = sorted(loaded, key=lambda d: (d != main_day, d))

    # Weeks with no data at all in some dataset are removed from every model and group (common evaluation weeks).
    exclude_dates = []
    for day in ordered_days:
        within = _common_period(loaded[day]['models_data'], loaded[day]['obs_data'])
        for nm, dates in find_empty_weeks(loaded[day]['models_data'], loaded[day]['obs_data'], within=within).items():
            print(f"[warn] [{day}] {nm}: no data in {len(dates)} week(s) "
                  f"({', '.join(str(t.date()) for t in dates)}); these weeks are excluded for all models.")
            exclude_dates.extend(dates)
    exclude_dates = pd.DatetimeIndex(sorted(set(exclude_dates)))

    group_results = {}
    ref_week_date = None
    for day in ordered_days:
        data = loaded[day]
        res = _finish_group_pipeline(day, groups[day], data['models_data'], data['obs_data'],
                                      data['lat'], data['lon'], ai_model,
                                      save_dir, point_i, point_j, week_idx, make_pptx,
                                      ref_week_date=ref_week_date,
                                      full_output=(day == main_day and (globals().get('RUN_GROUP_REPORT', False) or len(loaded) == 1)),
                                      trend_src=data.get('trend_src'), exclude_dates=exclude_dates)
        if res is None:
            continue
        group_results[day] = res
        if ref_week_date is None:
            ref_week_date = res['common_weeks'][res['week_idx']]

    if not group_results:
        raise ValueError("[error] No initialization-day group got through the preparation steps (time alignment etc.).")

    # Cross-group outputs go to their own folder (ALL).
    all_save_dir = os.path.join(save_dir, 'ALL')
    os.makedirs(all_save_dir, exist_ok=True)
    audit_week_alignment(group_results, main_day)
    _apply_global_common_mask(group_results)

    # Combined: merge per-group pooled metrics by model name into all_save_dir.
    combined_pooled = {}
    for res in group_results.values():
        combined_pooled.update(res['pooled'])
    print(f"\n[ALL] combining {len(group_results)} day groups ({'+'.join(group_results)}): "
          f"performance table / radar; models: {', '.join(combined_pooled.keys())}")
    plot_performance_comparison_table(combined_pooled, all_save_dir, ai_label=ai_model.label)
    plot_ranking_summary(combined_pooled, all_save_dir, ai_label=ai_model.label)
    _ordered_groups = sorted(group_results.values(), key=lambda r: (r['day'] != main_day, r['day']))
    plot_baseline_event_table([(r['day'], r['models_data'], r['obs_data'], r.get('mask')) for r in _ordered_groups],
                              all_save_dir, ai_label=ai_model.label)
    if globals().get('RUN_OBS_BASELINE_CHECK', True):   # check maps (not in the dashboard / PDF)
        try:
            plot_obs_baseline_check(group_results, all_save_dir, ai_label=ai_model.label)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[warn] error in the OBS baseline check figure; skipped: {type(e).__name__}: {e}")
    if globals().get('RUN_BASELINE_SENSITIVITY', True):
        try:
            plot_baseline_sensitivity(group_results, combined_pooled, all_save_dir, ai_label=ai_model.label)
        except Exception as e:   # sensitivity is an extra analysis; the pipeline continues on failure
            print(f"[warn] error in the baseline sensitivity evaluation; skipped: {type(e).__name__}: {e}")
    combined_weekly_mean = _merge_mean_across_groups(group_results, 'weekly')
    combined_grid_mean = _merge_mean_across_groups(group_results, 'skill_maps')
    plot_radar_pooled_metrics(combined_pooled, combined_weekly_mean, combined_grid_mean, all_save_dir)

    # The combined comparison also draws all models in one graphic, without splitting by day group.
    all_models_combined = build_overall_all_models_outputs(group_results, ai_model, point_i, point_j, all_save_dir)

    dashboard_path_all = pdf_path_all = pptx_path_all = None
    if all_models_combined is not None:
        if globals().get('RUN_TREND', True):
            print(f"\n[ALL] Trend figures ({all_save_dir})...")
            try:
                run_trend_all_groups(group_results, main_day, all_save_dir, point_i, point_j)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"[warn] [ALL] error in the trend analysis; skipped: {type(e).__name__}: {e}")
        print(f"\n[ALL] Summary dashboard + PDF/PPTX report export ({all_save_dir})...")
        ref_res = group_results[main_day]
        all_model_names = list(all_models_combined['pooled_all'].keys())
        manifest_all = build_report_manifest_all(point_i, point_j, ref_res['week_idx'], include_examples=False)
        layout_all = build_report_layout_all(point_i, point_j, ref_res['week_idx'],
                                              point_lat=float(ref_res['lat'][point_i]),
                                              point_lon=float(ref_res['lon'][point_j]),
                                              include_examples=True)
        models_label_all = ', '.join(all_model_names)
        dashboard_path_all = create_summary_dashboard(
            all_save_dir, manifest_all, ai_model, row_groups=_dashboard_row_groups_all())
        pdf_path_all = create_pdf_report(
            all_save_dir, layout_all, ai_model, _n_eval_weeks(ref_res['obs_data']), models_label=models_label_all)
        pptx_path_all = (create_pptx_report(
            all_save_dir, layout_all, ai_model, _n_eval_weeks(ref_res['obs_data']), models_label=models_label_all)
            if make_pptx else None)

    saved_group_dirs = [res['save_dir'] for res in group_results.values() if res['save_dir']]
    dirs_note = ('/, '.join(saved_group_dirs) + ' group reports, ') if saved_group_dirs else ''
    print(f"\n[ok] {dirs_note}Combined performance table / radar and ALL figures are saved to "
          f"{all_save_dir}.")
    return {
        'save_dir': save_dir,
        'all_save_dir': all_save_dir,
        'ai_model': ai_model,
        'groups': group_results,
        'combined_pooled_metrics': combined_pooled,
        'all_models_combined': all_models_combined,
        'models_compared': list(combined_pooled.keys()),
        'dashboard_png_all': dashboard_path_all,
        'pdf_report_all': pdf_path_all,
        'pptx_report_all': pptx_path_all,
    }


def run_all_variables(variables=None):
    """Run each variable of config.RUN_VARIABLES in a separate process (config is re-read per variable)."""
    import subprocess, sys
    variables = list(variables or globals().get('RUN_VARIABLES') or [TARGET_VAR])
    script = os.path.abspath(globals().get('__file__', 'multimodel_comparison.py'))
    status = {}
    # Command-line options (--model / --no-ai) are passed on to every variable's process.
    cli_args = []
    if _CLI is not None and _CLI.no_ai:
        cli_args = ['--no-ai']
    elif _CLI is not None and _CLI.model:
        cli_args = ['--model', _CLI.model]
    for v in variables:
        if cli_args:
            use_ai = cli_args[0] == '--model'
        else:
            use_ai = globals().get('USE_AI_MODEL_BY_VAR', {}).get(v, False)
        print(f"\n{'#' * 70}\n# [{variables.index(v) + 1}/{len(variables)}] variable = {v}   (AI model: {'ON' if use_ai else 'OFF'})\n{'#' * 70}", flush=True)
        rc = subprocess.run([sys.executable, script] + cli_args, env={**os.environ, 'MMC_TARGET_VAR': v}).returncode
        status[v] = rc
    print("\n" + "=" * 70)
    for v, rc in status.items():
        print(f"  {'[ok]' if rc == 0 else '[error]'} {v}" + ('' if rc == 0 else f"  (exit code {rc}; see the log above)"))
    return status


# %% Run
if __name__ == "__main__":
    # With more than one variable in config.RUN_VARIABLES (and not yet in single-variable mode), run all.
    if not os.environ.get('MMC_TARGET_VAR') and len(globals().get('RUN_VARIABLES', [TARGET_VAR])) > 1:
        if _CLI is not None and _CLI.nc:
            sys.exit('[error] --nc names one file, so it needs one variable: add --var, or use --model NAME.')
        sys.exit(1 if any(run_all_variables().values()) else 0)
    if DEFAULT_AI_MODEL.enabled:
        print(f"model to compare: {DEFAULT_AI_MODEL.label}  ({DEFAULT_AI_MODEL.nc_path})")
    else:
        print("model to compare: none (dynamical models only)")
    # All run-time values live in config.py (variable, models, percentile, domain, period, ...).
    result = run_comparison_pipeline(ai_model=DEFAULT_AI_MODEL)
    for day, res in result['groups'].items():
        if res['dashboard_png']:
            print(f"   - [{day}] Summary dashboard : {res['dashboard_png']}")
        if res['pdf_report']:
            print(f"   - [{day}] PDF report        : {res['pdf_report']}")
        if res['pptx_report']:
            print(f"   - [{day}] Slide report      : {res['pptx_report']}")
    print(f"   - Overall comparison (all models pooled) : {result['all_save_dir']}/ "
          f"(performance_comparison_table / radar_pooled_metrics)")
    if result['dashboard_png_all']:
        print(f"   - [ALL] Summary dashboard : {result['dashboard_png_all']}")
    if result['pdf_report_all']:
        print(f"   - [ALL] PDF report        : {result['pdf_report_all']}")
    if result['pptx_report_all']:
        print(f"   - [ALL] Slide report      : {result['pptx_report_all']}")