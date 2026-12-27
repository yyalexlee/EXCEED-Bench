#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_labels.py - Build weekly / monthly training labels (netCDF) from reanalysis data
and the extreme-event metrics produced by the detection step.

Inputs (IN_DIR)
  Daily.{VAR}.{SRC}.{syr}-{eyr}.{GRID}.nc
      {var}      daily field                          sst | maxt2m (daily maximum 2-m temperature) | tp
      clim       daily climatology
      thresh{p}  daily p-th percentile threshold      sst/maxt2m: 5 10 90 95, tp: 90 95
  {HD}.EventMetric.{SRC}.{syr}-{eyr}.{GRID}.{rolling7d|monthly}.nc     HD: sst=MHW, maxt2m=AHT, tp=HR
      Ev{metric}{p}_D{d}G{g}   metric: Days | ImF | IntMx | Onset | DurMx
      rolling7d: value at day t covers t..t+6;  monthly: calendar month (time = first day)
  clim / thresh baseline is set by the detection step (1991-2020; GLORYS 1993-2020).

CONFIG (top to bottom)
  VAR / SOURCE / GRID / DOMAIN   variable, reference dataset, grid, spatial subset
  TIME_SCALE / PERIOD            weekly (week_start Mon|Tue|..|Sun: 7-day steps; 'daily': 1-day steps, every date) | monthly
  TARGET                         total | anomaly | exceedance | event
  REFERENCE                      doy : climatology/threshold from the Daily file
                                 woy : recomputed from period values per calendar week/month
                                 all : one value over the whole reference period
  PERCENTILE                     90 | 95 (upper), 10 | 5 (lower)
  EXCEED / EVENT                 doy-exceedance rule; event criterion (D5G2, D3G5, D1G3, D3G3) and metric
  LABEL                          binary | value
  POST                           none | standardize | minmax | gaussian (coefficients fitted on fit_years only)

Event metrics (per grid point, period W = week w..w+6 or calendar month)
  EvDays  event days in W        EvImF   sum of max(value - threshold, 0)
  EvIntMx maximum exceedance     EvOnset events starting in W
  EvDurMx longest total duration of events overlapping W
  binary label = EvDays > 0.  For lower percentiles EvImF / EvIntMx are negative.

Output: {OUT_DIR}/LABEL_{var}_{SRC}_{grid}_{tag}_{y0}-{y1}_{Mon|Thu|..|daily|monthly}.nc
  label (time, lat, lon)   mask (lat, lon)   woy_index (time)
  ref_*  reference statistics      post_*  post-processing coefficients (for inversion)
  global attribute label_config (JSON) reproduces the label

Official reference (ground truth of the benchmark)
  sst: OISST, maxt2m: ERA5, tp: MSWEP - the observations the step-3 multimodel comparison scores against.
  Other sources (sst: GLORYS, tp: ERA5) are alternatives for training labels; a model trained on them is
  still scored against the official reference in step 3.

Multimodel comparison (step 3)
  The dynamical models give only week-3 weekly values / anomalies (no daily values). Only weekly
  'total' / 'anomaly' labels (week_start Mon | Thu) can be compared with them; 'event' labels,
  'exceedance' with rule='days', and monthly or daily-stride labels can be verified against
  observations only.
"""

# %% Imports
import glob
import json
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings('ignore')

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

# %% CONFIG
# =========================================================
# CONFIG
# =========================================================
CONFIG = dict(
    # --- data ---
    VAR='sst',                      # 1  sst | maxt2m | tp
    SOURCE='oisst',                 # 2  official (step-3 reference): sst oisst, maxt2m era5, tp mswep
                                                            #    alternatives: sst glorys, tp era5 (scored against the official one in step 3)
    GRID='EA0.5',                   # 3  EA1.5 | EA0.5
    DOMAIN=dict(lat=(21.0, 48.0), lon=(114.0, 141.0),       #    subset window; maximum domain: lat 21-48N, lon 114-141E (EA grids)
                            mask_file=None, mask_var=None),              #    optional same-grid mask (1/True = use)
    TIME_SCALE='weekly',            # 4  weekly | monthly
    PERIOD=dict(years=(1993, 2025), week_start='Mon'),      #    label years; week_start: Mon|Tue|...|Sun = one value per week, 'daily' = a 7-day value starting every day (weekly only)
    # --- label content ---
    TARGET='anomaly',               # 5  total | anomaly | exceedance | event
                                                            #    step 3 (multimodel) compares weekly total / anomaly only;
                                                            #    event and exceedance-days labels: verification against OBS only
    REFERENCE=dict(mode='woy', years=(1993, 2016)),         # 6  doy | woy | all; years are used by woy and all only
                                                            #    (doy takes the fixed climatology of the extreme files)
    # --- options for TARGET = 'exceedance' / 'event' only (ignored for total / anomaly) ---
    PERCENTILE=90,                  # 7  90 | 95 | 10 | 5
    EXCEED=dict(rule='days', min_days=1),                   #    exceedance only; doy rule: mean | days
    EVENT=dict(criterion='D5G2', metric='EvDays'),          #    event only; criterion D5G2 ... (D = minimum event days, G = merged if gap <= G days)
                                                            #    metric (value label), per grid point and period:
                                                            #      EvDays   number of event days in the period
                                                            #      EvImF    summed exceedance over the event days (cumulative intensity)
                                                            #      EvIntMx  maximum exceedance in the period (peak intensity)
                                                            #      EvOnset  number of events that start in the period
                                                            #      EvDurMx  longest total duration of the events overlapping the period
    # --- value and rescaling ---
    LABEL='value',                  # 8  binary | value (total / anomaly are always value)
    POST=dict(method='standardize', ref='woy', fit_years=(1993, 2016)),  # 9  none | standardize | minmax | gaussian
                                                            #    standardize  (y - mean) / std            z-score per grid point
                                                            #    minmax       (y - min) / (max - min)     scaled to 0-1
                                                            #    gaussian     rank -> standard normal score (empirical CDF)
                                                            #    coefficients are fitted on fit_years only; ref: woy = per calendar week, all = one set
    # --- paths ---
    IN_DIR='./DATA/EXTREMES',
    OUT_DIR='./OUTPUTS/labels',         # 10
)

HD = {'sst': 'MHW', 'maxt2m': 'AHT', 'tp': 'HR'}
SOURCES = {'sst': ['oisst', 'glorys'], 'maxt2m': ['era5'], 'tp': ['era5', 'mswep']}
OFFICIAL_SOURCE = {'sst': 'oisst', 'maxt2m': 'era5', 'tp': 'mswep'}   # benchmark ground truth (OBS files of step 3)
FILE_TAG = {'sst': 'SST', 'maxt2m': 'MAXT2M', 'tp': 'TP'}                 # Daily.{TAG}.{SRC}...
VAR_ALIASES = {'maxt2m': ('maxt2m', 'mx2t', 'tmax', 'tasmax', 't2m')}   # data-variable names accepted in the Daily file
# week-start anchors = first such weekday of January 2025 (Mon 01-06 and Thu 01-02 are the anchors of the OBS / model weekly files)
WEEK_ANCHOR = {'Mon': '2025-01-06', 'Tue': '2025-01-07', 'Wed': '2025-01-01', 'Thu': '2025-01-02',
               'Fri': '2025-01-03', 'Sat': '2025-01-04', 'Sun': '2025-01-05',
               'daily': '2025-01-01'}                       # 'daily' = a 7-day value for EVERY day (stride 1 day)
MIN_DAYS_WEEK = 4                                          # weekly value needs at least this many valid days
MIN_FRAC_MONTH = 0.8                                       # monthly value needs this fraction of valid days
CAL_POOL = {'weekly': 2, 'monthly': 0}                     # woy sampling: extra calendar steps on each side (daily stride: 14 steps = +/-2 weeks)
UNITS = {'sst': 'file units (OISST degC / GLORYS degC)', 'maxt2m': 'K (file units)',
         'tp': {'weekly': 'mm/week', 'monthly': 'mm/month'}}


# %% Input files
# =========================================================
# Input files
# =========================================================
def find_file(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f'Input file not found: {pattern}')
    if len(hits) > 1:
        print(f"  [warn] several files match; using the last: {[os.path.basename(h) for h in hits]}")
    return hits[-1]


def check_choice(cfg):
    v, s = cfg['VAR'], cfg['SOURCE'].lower()
    if v not in SOURCES:
        hint = " (the 2-m temperature variable is 'maxt2m', the daily maximum)" if v == 't2m' else ''
        raise ValueError(f"VAR must be one of {list(SOURCES)}; got {v!r}{hint}")
    if s not in SOURCES[v]:
        raise ValueError(f"SOURCE for {v} must be one of {SOURCES[v]}")
    ws = cfg['PERIOD'].get('week_start', 'Mon')
    ws = {'all': 'daily', 'everyday': 'daily', '1d': 'daily'}.get(str(ws).lower(), str(ws).capitalize()[:3] if str(ws).lower() != 'daily' else 'daily')
    if cfg.get('TIME_SCALE', 'weekly') == 'weekly' and ws not in WEEK_ANCHOR:
        raise ValueError(f"PERIOD week_start must be one of {list(WEEK_ANCHOR)} (got {cfg['PERIOD']['week_start']!r})")
    cfg['PERIOD']['week_start'] = ws
    if cfg['TARGET'] not in ('total', 'anomaly', 'exceedance', 'event'):
        raise ValueError('TARGET: total | anomaly | exceedance | event')
    if cfg['TARGET'] in ('total', 'anomaly'):
        cfg['LABEL'] = 'value'
    return v, s


def open_vars(path, names, t0, t1):
    """Read only the needed variables and period (latitude ascending)."""
    with xr.open_dataset(path) as ds:
        miss = [n for n in names if n not in ds]
        if miss:
            have = [k for k in ds.data_vars]
            raise KeyError(f"{os.path.basename(path)}: missing {miss}; available {have}")
        out = ds[names].sel(time=slice(t0, t1)).load()
    return out.sortby('lat')


# %% Period values
# =========================================================
# Period values
# =========================================================
def week_starts(week_start, y0, y1):
    """Week start dates that begin within y0-01-01 .. y1-12-31: 7-day steps from the weekday anchor, or every day ('daily')."""
    anchor, step = pd.Timestamp(WEEK_ANCHOR[week_start]), step_days(week_start)
    k0 = int(np.ceil((pd.Timestamp(f'{y0}-01-01') - anchor).days / step))
    k1 = int(np.floor((pd.Timestamp(f'{y1}-12-31') - anchor).days / step))
    return anchor + pd.to_timedelta(step * np.arange(k0, k1 + 1), unit='D')


def step_days(week_start):
    return 1 if week_start == 'daily' else 7


def weekly(da, weeks, how='mean'):
    """Daily -> weekly (w..w+6) mean/sum/max, requiring at least MIN_DAYS_WEEK valid days."""
    t = pd.DatetimeIndex(da['time'].values)
    da = da.reindex(time=pd.date_range(t.min(), t.max(), freq='D'))      # fill gaps so windows do not shift
    r = da.rolling(time=7, min_periods=MIN_DAYS_WEEK)
    r = {'mean': r.mean, 'sum': r.sum, 'max': r.max}[how]()
    return r.reindex(time=weeks + pd.Timedelta(days=6)).values            # window end = w+6


def monthly(da, months, how='mean'):
    """Daily -> calendar-month mean/sum/max, requiring MIN_FRAC_MONTH of valid days."""
    r = da.resample(time='MS')
    v = r.mean() if how == 'mean' else (r.max() if how == 'max' else r.sum(min_count=1))
    n = da.notnull().resample(time='MS').sum()
    full = xr.DataArray(pd.DatetimeIndex(n['time'].values).days_in_month.values * MIN_FRAC_MONTH,
                        dims='time', coords={'time': n['time']})
    v = v.where(n >= full)
    return v.reindex(time=months).values


def period_values(da, times, how, scale):
    return weekly(da, times, how) if scale == 'weekly' else monthly(da, times, how)


def calendar_index(dates, cal_starts):
    """Map each date to the nearest calendar week index (wraps across the year end)."""
    d = np.asarray(pd.DatetimeIndex(dates).dayofyear)[:, None]
    c = np.asarray(cal_starts.dayofyear)[None, :]
    return (np.abs(((d - c + 182) % 365) - 182)).argmin(axis=1)


# %% Reference statistics (woy | all)
# =========================================================
# Reference statistics (woy | all)
# =========================================================
def weekly_reference(xw, years, idx, n_woy, cfg, pool=2):
    """-> dict(clm, sd, thr), each (n, lat, lon); woy pools +/-pool calendar steps over the reference years."""
    r0, r1 = cfg['REFERENCE']['years']
    inref = (years >= r0) & (years <= r1)
    mode, pct = cfg['REFERENCE']['mode'], cfg['PERCENTILE']
    n = n_woy if mode == 'woy' else 1
    out = {k: np.full((n,) + xw.shape[1:], np.nan) for k in ('clm', 'sd', 'thr')}
    for g in range(n):
        near = (np.abs(((idx - g + n // 2) % n) - n // 2) <= pool) if mode == 'woy' else np.ones(len(idx), bool)
        s = xw[near & inref]
        out['clm'][g], out['sd'][g] = np.nanmean(s, 0), np.nanstd(s, 0)
        out['thr'][g] = np.nanpercentile(s, pct, axis=0)
    return out


# %% Labels
# =========================================================
# Labels
# =========================================================
def label_from_values(x, clm, thr, cfg):
    """x, clm, thr: (time, lat, lon) on the period axis."""
    t = cfg['TARGET']
    if t == 'total':
        return x
    if t == 'anomaly':
        return x - clm
    upper = cfg['PERCENTILE'] >= 50
    if cfg['LABEL'] == 'binary':
        exc = (x > thr) if upper else (x < thr)
        return np.where(np.isfinite(x) & np.isfinite(thr), exc.astype('float32'), np.nan)
    return x - thr                    # value label: exceedance is positive (upper) / negative (lower)


def doy_exceed_days(ds, var, pct, times, scale):
    """Number of days per period on which the daily value passes the daily threshold."""
    x, thr = ds[var], ds[f'thresh{pct}']
    e = (x > thr) if pct >= 50 else (x < thr)
    e = e.where(np.isfinite(x) & np.isfinite(thr)).astype('float32')
    return period_values(e, times, 'sum', scale)


def event_label(path_ev, times, cfg, t0, t1, valid, scale):
    """EventMetric -> period value (weekly: rolling7d at w; monthly: month value); binary = EvDays > 0."""
    ev, pct = cfg['EVENT'], cfg['PERCENTILE']
    metric = 'EvDays' if cfg['LABEL'] == 'binary' else ev['metric']
    if metric not in ('EvDays', 'EvImF', 'EvIntMx', 'EvOnset', 'EvDurMx'):
        raise ValueError('EVENT.metric: EvDays | EvImF | EvIntMx | EvOnset | EvDurMx')
    name = f"{metric}{pct}_{ev['criterion']}"
    dsr = open_vars(path_ev, [name], t0, t1)
    if scale == 'monthly':                                        # align to the first day of month
        dsr['time'] = pd.DatetimeIndex(dsr['time'].values).to_period('M').to_timestamp()
    v = dsr[name].reindex(time=times).values.astype('float64')
    v[:, ~valid] = np.nan
    if cfg['LABEL'] == 'binary':
        v = np.where(np.isfinite(v), (v > 0).astype('float32'), np.nan)
    return v, name


# %% Post-processing
# =========================================================
# Post-processing
# =========================================================
def norm_ppf(p):
    """Standard normal quantile (Acklam approximation, no scipy)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = np.isfinite(p) & ~lo & ~hi
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    for m, sgn in ((lo & np.isfinite(p), 1), (hi & np.isfinite(p), -1)):
        q = np.sqrt(-2 * np.log(p[m] if sgn == 1 else 1 - p[m]))
        out[m] = sgn * (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    return out


def postprocess(y, idx, n_woy, years, cfg, pool=2):
    """
    Post-processing; coefficients are fitted on POST.fit_years only (no leakage into validation/test).
        ref='woy': per calendar step (weekly +/-2 weeks, monthly same month); ref='all': one set
        standardize: (y - mean) / std     minmax: (y - min) / (max - min)
        gaussian   : empirical CDF -> standard normal score (ties take the mid-rank)
    """
    p = cfg['POST']
    if p['method'] == 'none' or cfg['LABEL'] == 'binary':
        return y, {}
    fit = (years >= p['fit_years'][0]) & (years <= p['fit_years'][1])
    if p['ref'] == 'woy':
        groups, gid, n = range(n_woy), idx, n_woy
    else:
        groups, gid, n = [0], np.zeros(len(y), int), 1
    a = np.full((n,) + y.shape[1:], np.nan)
    b = np.full_like(a, np.nan)
    out = np.full_like(y, np.nan)
    for g in groups:
        sel = gid == g
        if not sel.any():
            continue
        near = (np.abs(((gid - g + n // 2) % n) - n // 2) <= pool) if p['ref'] == 'woy' else np.ones(len(y), bool)
        fy = y[near & fit]
        if p['method'] == 'standardize':
            a[g], b[g] = np.nanmean(fy, 0), np.nanstd(fy, 0)
            out[sel] = (y[sel] - a[g]) / np.where(b[g] > 0, b[g], np.nan)
        elif p['method'] == 'minmax':
            a[g], b[g] = np.nanmin(fy, 0), np.nanmax(fy, 0)
            out[sel] = (y[sel] - a[g]) / np.where(b[g] > a[g], b[g] - a[g], np.nan)
        else:                                               # gaussian
            ys, cdf = y[sel], np.full(y[sel].shape, np.nan)
            for i in range(y.shape[1]):
                for j in range(y.shape[2]):
                    s = np.sort(fy[:, i, j][np.isfinite(fy[:, i, j])])
                    if s.size < 5:
                        continue
                    lo = np.searchsorted(s, ys[:, i, j], side='left')
                    hi = np.searchsorted(s, ys[:, i, j], side='right')
                    cdf[:, i, j] = ((lo + hi) / 2 + 0.5) / (s.size + 1)
            cdf[~np.isfinite(ys)] = np.nan
            out[sel] = norm_ppf(cdf)
    names = {'standardize': ('mean', 'std'), 'minmax': ('min', 'max')}.get(p['method'])
    return out, ({} if names is None else {f'post_{names[0]}': a, f'post_{names[1]}': b})


# %% Run
# =========================================================
# Run
# =========================================================
def print_settings(cfg):
    """Print the settings of this run (only the options that apply to the chosen TARGET)."""
    tgt, mode = cfg['TARGET'], cfg['REFERENCE']['mode']
    dom, per, post = cfg['DOMAIN'], cfg['PERIOD'], cfg['POST']
    off = OFFICIAL_SOURCE.get(cfg['VAR'])
    kind = 'official reference' if str(cfg['SOURCE']).lower() == off else f'alternative; official reference: {str(off).upper()}'
    rows = [('VAR / SOURCE / GRID', f"{cfg['VAR']} / {cfg['SOURCE']} ({kind}) / {cfg['GRID']}"),
            ('DOMAIN', f"lat {dom['lat']}, lon {dom['lon']}" + (f", mask {dom['mask_file']}" if dom.get('mask_file') else '')),
            ('TIME_SCALE', cfg.get('TIME_SCALE', 'weekly') + (f", week_start {per['week_start']}" if cfg.get('TIME_SCALE', 'weekly') == 'weekly' else '')),
            ('PERIOD (label years)', f"{per['years'][0]}-{per['years'][1]}"),
            ('TARGET', tgt)]
    if tgt in ('anomaly', 'exceedance'):
        rows.append(('REFERENCE', mode + (f" ({cfg['REFERENCE']['years'][0]}-{cfg['REFERENCE']['years'][1]})" if mode != 'doy'
                                          else ' (fixed climatology / threshold of the extreme files)')))
    if tgt in ('exceedance', 'event'):
        rows.append(('PERCENTILE', f"P{cfg['PERCENTILE']}"))
    if tgt == 'exceedance':
        rows.append(('EXCEED', ', '.join(f'{k}={v}' for k, v in cfg['EXCEED'].items())))
    if tgt == 'event':
        rows.append(('EVENT', f"criterion {cfg['EVENT']['criterion']}" + ('' if cfg['LABEL'] == 'binary' else f", metric {cfg['EVENT']['metric']}")))
    rows.append(('LABEL', cfg['LABEL']))
    if cfg['LABEL'] != 'binary':
        rows.append(('POST', 'none' if post['method'] == 'none' else f"{post['method']} (ref {post['ref']}, fit years {post['fit_years'][0]}-{post['fit_years'][1]})"))
    rows += [('IN_DIR', cfg['IN_DIR']), ('OUT_DIR', cfg['OUT_DIR'])]
    print('[label] settings')
    for k, v in rows:
        print(f'  {k:22s} {v}')


def main(cfg=CONFIG):
    cfg = dict(cfg)   # relative IN_DIR / OUT_DIR / mask_file are resolved against the repository root
    cfg['IN_DIR'], cfg['OUT_DIR'] = _repo_path(cfg['IN_DIR']), _repo_path(cfg['OUT_DIR'])
    cfg['DOMAIN'] = dict(cfg['DOMAIN'], mask_file=_repo_path(cfg['DOMAIN'].get('mask_file')))
    var, src = check_choice(cfg)
    print_settings(cfg)
    grid, tgt, mode, pct = cfg['GRID'], cfg['TARGET'], cfg['REFERENCE']['mode'], cfg['PERCENTILE']
    scale = cfg.get('TIME_SCALE', 'weekly')
    if scale not in ('weekly', 'monthly'):
        raise ValueError('TIME_SCALE: weekly | monthly')
    pool = CAL_POOL[scale] * (7 if scale == 'weekly' and cfg['PERIOD']['week_start'] == 'daily' else 1)
    unit_word = {'weekly': 'week', 'monthly': 'month'}[scale]
    y0, y1 = cfg['PERIOD']['years']
    need_wk_ref = tgt in ('anomaly', 'exceedance') and mode in ('woy', 'all')
    yrs = [y0, y1, *cfg['POST']['fit_years']] + (list(cfg['REFERENCE']['years']) if need_wk_ref else [])
    a0, a1 = min(yrs), max(yrs)
    t0, t1 = f'{a0}-01-01', f'{a1 + 1}-01-10'                     # last week may extend into the next year
    print(f"[label] {var} ({src}, {grid}) {scale} {tgt} | labels {y0}-{y1}, reference {mode}")
    step3_ok = (scale == 'weekly' and tgt in ('total', 'anomaly')
                and cfg['PERIOD']['week_start'] in ('Mon', 'Thu'))
    if not step3_ok:
        print("  [note] the dynamical models in step 3 provide only week-3 weekly values / anomalies "
              "(week start Mon or Thu); a model trained on this label can be verified against observations only, "
              "not in the step-3 multimodel comparison")
    if src != OFFICIAL_SOURCE[var]:
        print(f"  [note] {src.upper()} is an alternative source for {var}; the benchmark's official reference (ground truth "
              f"of the step-3 comparison) is {OFFICIAL_SOURCE[var].upper()}, so a model trained on these labels is still "
              f"scored against {OFFICIAL_SOURCE[var].upper()}")

    # 1-3. inputs
    pat = f"{cfg['IN_DIR']}/Daily.{FILE_TAG[var]}.{src.upper()}.*.{grid}.nc"
    if var == 'maxt2m' and not glob.glob(pat) and glob.glob(f"{cfg['IN_DIR']}/Daily.T2M.{src.upper()}.*.{grid}.nc"):
        raise FileNotFoundError(f"Input file not found: {pat}\n  Only Daily.T2M (daily MEAN 2-m temperature, older data) is present. "
                                "AHT labels use the daily MAXIMUM; download the current EXTREMES archives (Daily.MAXT2M).")
    f_day = find_file(pat)
    with xr.open_dataset(f_day) as _h:                          # data-variable name in the file (e.g. maxt2m, mx2t)
        dvar = next((n for n in VAR_ALIASES.get(var, (var,)) if n in _h.data_vars), var)
    names = [dvar]
    if tgt == 'anomaly' and mode == 'doy':
        names.append('clim')
    if tgt == 'exceedance':
        names.append(f'thresh{pct}')
    ds = open_vars(f_day, names, t0, t1)
    if dvar != var:
        ds = ds.rename({dvar: var})
    tt = pd.DatetimeIndex(ds['time'].values)
    if tt.min() > pd.Timestamp(f'{a0}-01-01') or tt.max() < pd.Timestamp(f'{a1}-12-31'):
        raise ValueError(f"{os.path.basename(f_day)} covers {tt.min().date()}~{tt.max().date()}, "
                                          f"not the required {a0}-{a1}")
    print(f"  input: {f_day}  {names}")
    files = [f_day]

    # 4. periods and calendar steps
    if scale == 'weekly':
        times_all = week_starts(cfg['PERIOD']['week_start'], a0, a1)
        times_all = times_all[times_all + pd.Timedelta(days=6) <= tt.max()]
        anchor = pd.Timestamp(WEEK_ANCHOR[cfg['PERIOD']['week_start']])
        cal_starts = pd.date_range(anchor, f'{anchor.year}-12-31', freq=f'{step_days(cfg["PERIOD"]["week_start"])}D')
        idx_all = calendar_index(times_all, cal_starts)
        cal_labels = cal_starts.strftime('%m-%d').values
    else:
        times_all = pd.date_range(f'{a0}-01-01', f'{a1}-12-01', freq='MS')
        idx_all = times_all.month.values - 1
        cal_labels = np.array([f'{m:02d}' for m in range(1, 13)])
    n_cal = len(cal_labels)
    how = 'sum' if var == 'tp' else 'mean'
    x_all = period_values(ds[var], times_all, how, scale)            # (time, lat, lon) period values
    lat, lon = ds['lat'].values, ds['lon'].values

    # 3. domain and mask
    dom = cfg['DOMAIN']
    iy = np.where((lat >= dom['lat'][0] - 1e-6) & (lat <= dom['lat'][1] + 1e-6))[0]
    ix = np.where((lon >= dom['lon'][0] - 1e-6) & (lon <= dom['lon'][1] + 1e-6))[0]
    valid = np.isfinite(ds[var].values).any(axis=0)
    if dom.get('mask_file'):
        with xr.open_dataset(dom['mask_file']) as m:
            mk = m[dom['mask_var']].sortby('lat').reindex(lat=lat, lon=lon, method='nearest', tolerance=1e-3).values
        valid &= np.nan_to_num(mk) > 0

    # 5-8. labels
    ref_out, info = {}, {}
    if tgt == 'event':                                               # EventMetric (D/G applied)
        suf = 'rolling7d' if scale == 'weekly' else 'monthly'
        f_ev = find_file(f"{cfg['IN_DIR']}/{HD[var]}.EventMetric.{src.upper()}.*.{grid}.{suf}.nc")
        files.append(f_ev)
        y_all, used = event_label(f_ev, times_all, cfg, t0, t1, valid, scale)
        info.update(event_variable=used, event_file=os.path.basename(f_ev))
        print(f"  event variable: {used}")
    elif tgt == 'total':
        y_all = x_all
    elif mode == 'doy':
        clm = thr = None
        if tgt == 'anomaly':
            clm = period_values(ds['clim'], times_all, how, scale)
            ref_out['clm'] = clm
        if tgt == 'exceedance':
            thr = period_values(ds[f'thresh{pct}'], times_all, how, scale)
            ref_out['thr'] = thr
        if tgt == 'exceedance' and cfg['EXCEED']['rule'] == 'days':
            nd = doy_exceed_days(ds, var, pct, times_all, scale)
            y_all = nd if cfg['LABEL'] == 'value' else \
                np.where(np.isfinite(nd), (nd >= cfg['EXCEED']['min_days']).astype('float32'), np.nan)
            info['exceed_rule'] = f"days >= {cfg['EXCEED']['min_days']}" if cfg['LABEL'] == 'binary' \
                else 'number of days above daily threshold'
        else:
            y_all = label_from_values(x_all, clm, thr, cfg)
            if tgt == 'exceedance':
                info['exceed_rule'] = f'{unit_word} mean (value - daily threshold) vs 0'
    else:                                                            # woy | all
        ref = weekly_reference(x_all, times_all.year.values, idx_all, n_cal, cfg, pool)
        ri = idx_all if mode == 'woy' else np.zeros(len(times_all), int)
        y_all = label_from_values(x_all, ref['clm'][ri], ref['thr'][ri], cfg)
        ref_out = {'clm': ref['clm'], 'sd': ref['sd']} if tgt == 'anomaly' else {'thr': ref['thr']}
    y_all = np.asarray(y_all, dtype='float64')
    y_all[:, ~valid] = np.nan

    # 9. post-processing (fitted over label + fit years; only label years are saved)
    y_all, post = postprocess(y_all, idx_all, n_cal, times_all.year.values, cfg, pool)

    # 10. save (label years only)
    keep = (times_all.year >= y0) & (times_all.year <= y1)
    times, y = times_all[keep], y_all[keep]
    sl = (slice(None), iy[:, None], ix[None, :])
    la, lo = lat[iy], lon[ix]
    ds_out = xr.Dataset({'label': (('time', 'lat', 'lon'), y[sl].astype('float32')),
                         'mask': (('lat', 'lon'), valid[np.ix_(iy, ix)].astype('int8'))},
                        coords={'time': times, 'lat': la, 'lon': lo})
    ds_out = ds_out.assign_coords(woy_index=('time', idx_all[keep].astype('int16')))
    for k, v in ref_out.items():
        if mode == 'doy':                                            # period-dependent values (time, lat, lon)
            ds_out[f'ref_{k}'] = (('time', 'lat', 'lon'), np.asarray(v)[keep][sl].astype('float32'))
        else:
            woy = cal_labels if v.shape[0] > 1 else ['all']
            ds_out[f'ref_{k}'] = xr.DataArray(v[sl].astype('float32'), dims=('woy', 'lat', 'lon'),
                                              coords={'woy': woy, 'lat': la, 'lon': lo})
    for k, v in post.items():
        pw = cal_labels if v.shape[0] > 1 else ['all']
        ds_out[k] = xr.DataArray(v[sl].astype('float32'), dims=('post_woy', 'lat', 'lon'),
                                 coords={'post_woy': pw, 'lat': la, 'lon': lo})

    u = UNITS[var][scale] if isinstance(UNITS[var], dict) else UNITS[var]
    sign = '>' if pct >= 50 else '<'
    if tgt == 'total':
        desc = f'{scale} {var} [{u}]'
    elif tgt == 'anomaly':
        desc = f'{scale} {var} minus climatology ({mode}) [{u}]'
    elif tgt == 'exceedance':
        desc = (f"1 if {scale} {var} {sign} P{pct} ({mode}) else 0" if cfg['LABEL'] == 'binary'
                else f"{scale} {var} minus P{pct} threshold ({mode}) [{u}]")
        if 'exceed_rule' in info:
            desc += f"; rule: {info['exceed_rule']}"
    else:
        what = f"{HD[var]} event day (P{pct}, {cfg['EVENT']['criterion']})"
        desc = (f"1 if any {what} in the {unit_word} else 0" if cfg['LABEL'] == 'binary'
                else f"{info['event_variable']} for the {unit_word}")
    if post or (cfg['POST']['method'] == 'gaussian' and cfg['LABEL'] != 'binary'):
        desc += f"; then {cfg['POST']['method']} ({cfg['POST']['ref']}, fit {cfg['POST']['fit_years']})"
    ds_out['label'].attrs = {'long_name': f'AI label: {desc}', 'source': src.upper(), 'grid': grid}
    ds_out['time'].attrs = {'long_name': ((f"first day of each 7-day window, every day (1-day spacing)" if cfg['PERIOD']['week_start'] == 'daily'
                                           else f"first day of week ({cfg['PERIOD']['week_start']}), 7-day spacing")
                                          if scale == 'weekly' else 'first day of month')}
    ds_out['woy_index'].attrs = {'long_name': f"calendar {unit_word} index of each time"
                                              + (' (0 = January)' if scale == 'monthly' else '')}
    ds_out.attrs = {'title': f'AI training label ({var}, {src.upper()}, {grid}, {scale})',
                    'time_scale': scale,
                    'period_definition': ('sst/maxt2m: 7-day mean (w..w+6); tp: 7-day total (mm/week)' if scale == 'weekly'
                                          else 'sst/maxt2m: calendar-month mean; tp: calendar-month total (mm/month)'),
                    'reference': {'doy': 'daily clim/thresh from Daily file (marineHeatWaves, detection script base period)',
                                  'woy': f"{scale} values, same calendar {unit_word}"
                                         + (' +/-2 weeks' if scale == 'weekly' else '') + f", {cfg['REFERENCE']['years']}",
                                  'all': f"{scale} values, all in {cfg['REFERENCE']['years']}"}[mode],
                    'benchmark_reference_source': OFFICIAL_SOURCE[var].upper(),
                    'source_role': 'official reference' if src == OFFICIAL_SOURCE[var] else 'alternative source',
                    'input_files': ', '.join(files),
                    'label_config': json.dumps(cfg, ensure_ascii=False),
                    'creation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    **{k: str(v) for k, v in info.items()}}

    if tgt == 'exceedance':
        tag = f"exceedance_P{pct}_{cfg['LABEL']}_{mode}" + \
              (f"-days{cfg['EXCEED']['min_days']}" if mode == 'doy' and cfg['EXCEED']['rule'] == 'days' else '')
    elif tgt == 'event':
        tag = f"event_P{pct}_{cfg['EVENT']['criterion']}_" + \
              ('binary' if cfg['LABEL'] == 'binary' else cfg['EVENT']['metric'])
    else:
        tag = f'{tgt}' + (f'_{mode}' if tgt == 'anomaly' else '')
    post_tag = '' if cfg['POST']['method'] == 'none' or cfg['LABEL'] == 'binary' else \
        f"_{cfg['POST']['method']}-{cfg['POST']['ref']}"
    time_tag = cfg['PERIOD']['week_start'] if scale == 'weekly' else 'monthly'
    os.makedirs(cfg['OUT_DIR'], exist_ok=True)
    out = f"{cfg['OUT_DIR']}/LABEL_{var}_{src.upper()}_{grid}_{tag}{post_tag}_{y0}-{y1}_{time_tag}.nc"
    if os.path.exists(out):
        os.remove(out)
    ds_out.to_netcdf(out, encoding={'label': {'zlib': True, 'complevel': 4}})
    v = ds_out['label'].values
    print(f"  saved -> {out} {dict(ds_out.sizes)}")
    print(f"  label: mean {np.nanmean(v):.3f}, min {np.nanmin(v):.3f}, max {np.nanmax(v):.3f}, "
                f"grid points {int(valid[np.ix_(iy, ix)].sum())}" +
                (f", positive fraction {np.nanmean(v):.3f}" if cfg['LABEL'] == 'binary' else ''))
    return out


# %% Run
if __name__ == '__main__':
    main()