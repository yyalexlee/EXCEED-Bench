#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
convert_model.py - Convert a model's 2025 weekly forecasts into the standard model file
used by the multimodel comparison, and validate that file.

LEAD TIME: week 3 only. The benchmark data (OBS, ECMWF, ECCC, HMC, KMA) contain the week-3 lead
(days 15-21 after initialization), so the model must be converted as a week-3 forecast: the target week
starts 14 days after initialization. No other lead week can be compared in step 3.

Usage
  python convert_model.py --model MYMODEL                    # prompts (answers are saved to JSON)
  python convert_model.py --model MYMODEL --config my.json   # re-run with saved answers, no prompts
  --model NAME   required for a conversion: the model name used in the output file name
                 {NAME}_{var}_W3_{YEAR}_EA.nc and in step 3 (--model NAME); it is not asked in the prompts
  python convert_model.py --validate FILE.nc   # validate only
  --day-suffix   append _MON to Mon-based model files (when one model is issued in both groups)

Input: any gridded file xarray can open - netCDF, GRIB (cfgrib), Zarr. Values are raw physical
values or anomalies ('value_kind'). Names, attributes and coordinate spacing are inspected first;
only uncertain items are asked, with the guess as default.

STANDARD FORMAT v1 (same structure as the ECMWF / ECCC / HMC / KMA files)
  file        {MODEL}_{var}_W3_{YEAR}_EA.nc      (..._EA_MON.nc with --day-suffix for Mon models)
  coords      time        first day of the target week; Mon models 2025-01-06.., Thu models 2025-01-02..,
                          7-day steps, 52 weeks
              number      ensemble member 0..M-1 (one member for deterministic forecasts)
              percentile  [5, 10, 90, 95]   (threshold axis; 90 is required)
              lat, lon    21-48N, 114-141E, 1.5 deg (19x19), ascending
  variables   {var}    (time, number, lat, lon)              forecast value
              {var}_a  (time, number, lat, lon)              anomaly = {var} - clm
              {var}_e  (time, percentile, number, lat, lon)  departure = {var} - thr  (>0: extreme)
              clm      (time, lat, lon)                      climatological mean
              thr      (time, percentile, lat, lon)          percentile threshold
              init_time (time)                               optional
  units       sst, maxt2m: K (7-day mean; maxt2m = 7-day mean of daily maximum)
              prec: mm/week (7-day total).  clm, thr share the units of {var}; prec is clipped at 0.
  climatology the model's own hindcast clm/thr if available; otherwise (e.g. AI models) the OBS
              baseline file OBS_{var}_{Mon|Thu}_{YEAR}_EA_b{period}.nc (default 1993-2016).
              clm/thr carried in the INPUT file (clim_from=input; same time/space structure as the data)
              get the same weekly aggregation, unit conversion, cropping and regridding as the data.
              A separate climatology file (clim_file) is read as is and must already be on the standard grid.
  attributes  spec_version, model, variable, week_start, value_kind, climatology_source,
              regrid_method, source_files

Steps: 1 file, 2 variable, 3 time structure, 4 time resolution, 5 time meaning, 6 week start,
7 units, 8 ensemble, 9 space (regrid), 10 SST land mask, 11a clm/thr of the input file (processed like the data),
11 standardize (clm/thr), 12 checks, 13 save + validate.
"""

# %% Imports
import argparse
import glob
import json
import os
import re
import sys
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

# %% Standard definitions
# =========================================================
# Standard definitions
# =========================================================
OUT_DIR = _repo_path('OUTPUTS/converted')
OBS_DIR = _repo_path('DATA/OBS')                         # OBS_{var}_{Mon|Thu}_2025_EA_b{period}.nc
OBS_BASE = '1993-2016'                            # OBS baseline period used for checks
YEAR = 2025
WEEK_STARTS = {'Mon': '2025-01-06', 'Thu': '2025-01-02'}
TARGET_LAT = np.round(np.arange(21.0, 48.0 + 1e-6, 1.5), 4)
TARGET_LON = np.round(np.arange(114.0, 141.0 + 1e-6, 1.5), 4)
MARGIN = 2.0                                      # margin (deg) when cropping before regridding
NEED_DAYS = 4                                     # weekly value needs >= 4 valid days of 7
CONS_MIN_FRAC = 0.5                               # conservative regrid: minimum covered area fraction
LEAD_W3 = (14, 20)                                # W3 = init + 14..20 days
PERCENTILES = [5, 10, 90, 95]                     # threshold axis of the standard file
SPEC_VERSION = '1'
CLIM_TIME_TOL = '3D'                              # tolerance between climatology time labels and target week starts

VAR_DEF = {
    'sst':    dict(units='K', long_name='Sea Surface Temperature', regrid='bilinear',
                   daily_agg='mean', weekly='7-day mean of daily mean', range=(268, 310)),
    'maxt2m': dict(units='K', long_name='Daily Maximum 2m Temperature', regrid='bilinear',
                   daily_agg='max', weekly='7-day mean of daily maximum', range=(200, 330)),
    'prec':   dict(units='mm/week', long_name='Total Precipitation', regrid='conservative',
                   daily_agg='sum', weekly='7-day accumulation (7-day mean x 7)', range=(0, 1500)),
}


# %% Prompt helper
# =========================================================
# Prompt helper
# =========================================================
class Asker:
    """Ask interactively or read from config; all answers are stored in self.cfg."""

    def __init__(self, cfg=None):
        self.cfg = dict(cfg or {})
        self.interactive = cfg is None
        self.auto = {}                                       # confirmed auto-inferences (used without asking)
        self.guess = {}                                      # uncertain guesses (defaults of the prompts)

    def __call__(self, key, prompt, default=None, choices=None, cast=str):
        if key in self.cfg:
            return self.cfg[key]
        if key in self.auto:
            self.cfg[key] = self.auto[key]
            print(f"  ✓ {prompt}: {self.auto[key]}  (auto)")
            return self.auto[key]
        default = self.guess.get(key, default)
        if not self.interactive:
            if default is None:
                sys.exit(f"'{key}' missing in config ({prompt})")
            self.cfg[key] = default
            return default
        opt = f" [{'/'.join(map(str, choices))}]" if choices else ''
        dft = f" (default {default})" if default is not None else ''
        while True:
            a = input(f"\n? {prompt}{opt}{dft}: ").strip()
            if not a and default is not None:
                a = default
            if a in ('', None):
                continue
            if choices and str(a) not in map(str, choices):
                print(f"  -> choose from {choices}")
                continue
            try:
                v = cast(a) if a != 'none' else None
            except ValueError:
                print("  -> invalid format")
                continue
            self.cfg[key] = v
            return v


def say(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# %% 1-2. File, variable
# =========================================================
# 1-2. File, variable
# =========================================================

# %% 0. Auto-inference from names, attributes and coordinate spacing
# =========================================================
# 0. Auto-inference from names, attributes and coordinate spacing
# =========================================================
NAME_HINT = {
    'sst':    ('sst', 'tos', 'sea_surface_temperature', 'ts', 'skint', 'water_temp', 'wtmp'),
    'maxt2m': ('tasmax', 'mx2t', 'mx2t6', 'tmax', 'maxt', 'maxt2m', 't2max', 'tmax2m', 'tx'),
    'prec':   ('pr', 'tp', 'prec', 'precip', 'precipitation', 'prcp', 'rain', 'apcp', 'tprate', 'rr'),
}
ENS_NAMES = ('number', 'member', 'members', 'ensemble', 'ens', 'realization', 'm', 'member_id', 'mem')
LEAD_NAMES = ('lead', 'leadtime', 'lead_time', 'step', 'l', 'forecast_period', 'fcst_period', 'week', 'lead_week')
LAT_NAMES = ('lat', 'latitude', 'y', 'nav_lat', 'lats')
LON_NAMES = ('lon', 'longitude', 'x', 'nav_lon', 'lons')
WD = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
CLM_NAMES = ('clm', 'clim', 'climatology', 'clim_mean', 'clm_mean')       # climatology carried in the input file
THR_NAMES = ('thr', 'thr90', 'thresh', 'threshold', 'thresholds', 'thr_p')  # percentile thresholds in the input file
PCT_NAMES = ('percentile', 'percentiles', 'quantile', 'quantiles', 'pct', 'q')


def _clim_names(ds):
    """(clm candidates, thr candidates) among the data variables of the input file."""
    low = {v.lower(): v for v in ds.data_vars}
    return [low[n] for n in CLM_NAMES if n in low], [low[n] for n in THR_NAMES if n in low]


def _step_days(v):
    """Coordinate spacing in days (datetime / timedelta / numeric); None if unknown."""
    v = np.asarray(v)
    if v.size < 2:
        return None
    if np.issubdtype(v.dtype, np.datetime64) or np.issubdtype(v.dtype, np.timedelta64):
        d = np.diff(v.astype('datetime64[ns]').astype('int64') if np.issubdtype(v.dtype, np.datetime64)
                    else v.astype('timedelta64[ns]').astype('int64'))
        return float(np.median(d)) / 86400e9
    return float(np.median(np.diff(v.astype(float))))


def infer(ask, ds, files):
    """Infer answers; show confident (auto) and uncertain (guess) items and re-ask only chosen ones."""
    sure, unsure = {}, {}
    why = {}

    def put(k, v, reason, ok=True):
        (sure if ok else unsure)[k] = v
        why[k] = reason

    cl, th = _clim_names(ds)
    names = [v for v in ds.data_vars if ds[v].ndim >= 2 and v not in cl + th]
    if cl and th:
        put('clim_from', 'input', f"input file has climatology '{cl[0]}' and thresholds '{th[0]}'", ok=False)
        put('clm_var', cl[0], 'climatology variable name', ok=len(cl) == 1)
        put('thr_var', th[0], 'threshold variable name', ok=len(th) == 1)
        txt = ' '.join(str(x) for x in (ds.attrs.get('climatology_source', ''), ds[cl[0]].attrs.get('long_name', ''),
                                        ds[cl[0]].attrs.get('climatology_period', '')))
        m = re.search(r'((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})', txt)
        if m:
            put('clim_period', f'{m.group(1)}-{m.group(2)}', f"years in the climatology attributes ('{m.group(0)}')", ok=False)
    if len(names) == 1:
        put('data_var', names[0], 'single gridded variable')
    else:
        hit = [n for n in names if any(n.lower() == h for hs in NAME_HINT.values() for h in hs)]
        if hit:
            put('data_var', hit[0], f'variable name ({names})', ok=len(hit) == 1)
        else:   # files with only an anomaly variable such as '{var}_a' -> suggest it and value_kind=anomaly
            allh = {h for hs in NAME_HINT.values() for h in hs}
            ano = [n for n in names for suf in ('_a', '_anom', '_anomaly')
                   if n.lower().endswith(suf) and n.lower()[:-len(suf)] in allh]
            if ano:
                put('data_var', ano[0], f"anomaly name pattern ({names})", ok=False)
                put('value_kind', 'anomaly', 'variable name looks like {var}_a', ok=False)
    dv = sure.get('data_var') or unsure.get('data_var')
    if dv is None:
        print("  (data variable undetermined; auto-inference skipped)")
        return
    da = ds[dv]
    a = da.attrs
    text = ' '.join(str(x).lower() for x in (dv, a.get('standard_name', ''), a.get('long_name', ''),
                                             a.get('GRIB_shortName', ''), a.get('short_name', '')))
    words = set(text.replace('-', ' ').replace('_', ' ').split()) | {dv.lower()}
    cand = [k for k, hs in NAME_HINT.items() if any(h in words or h == dv.lower() for h in hs)]
    if 'maximum' in text and 'temperature' in text:
        cand = ['maxt2m']
    if len(cand) == 1:
        put('var', cand[0], f"name/attribute '{dv}'")
    elif cand:
        put('var', cand[0], f'candidates {cand}', ok=False)
    var = sure.get('var') or unsure.get('var')

    dims = list(da.dims)
    low = {d.lower(): d for d in dims}
    ens = next((low[n] for n in ENS_NAMES if n in low), None)
    put('ens_dim', ens or 'none', 'dimension name' if ens else 'no ensemble dimension -> deterministic', ok=True)
    la = next((d for d in dims if d.lower() in LAT_NAMES or ds[d].attrs.get('standard_name') == 'latitude'
               or 'north' in str(ds[d].attrs.get('units', ''))), None)
    lo = next((d for d in dims if d.lower() in LON_NAMES or ds[d].attrs.get('standard_name') == 'longitude'
               or 'east' in str(ds[d].attrs.get('units', ''))), None)
    if la:
        put('lat_name', la, 'name/attribute')
    if lo:
        put('lon_name', lo, 'name/attribute')
    if la and lo:
        r = abs(_step_days(ds[la].values) or 0)
        same = abs(r - 1.5) < 1e-3 and np.isin(TARGET_LAT, np.round(ds[la].values.astype(float), 3)).all()
        put('regrid', 'none' if same else VAR_DEF.get(var, {}).get('regrid', 'bilinear'),
            f'source spacing {r:.3f} deg' + (' = target grid' if same else ''), ok=bool(var) or same)

    # time: datetime dimension = date / init date; timedelta or lead-named dimension = lead
    tdims = [d for d in dims if np.issubdtype(ds[d].dtype, np.datetime64)]
    ldims = [d for d in dims if d not in tdims and (np.issubdtype(ds[d].dtype, np.timedelta64)
                                                    or d.lower() in LEAD_NAMES)]
    if tdims and ldims:
        idim, ldim = tdims[0], ldims[0]
        put('time_mode', 'init_lead', f'date dimension {idim} + lead dimension {ldim}')
        put('init_dim', idim, 'datetime dimension')
        put('lead_dim', ldim, 'timedelta / lead name')
        lv = ds[ldim].values
        st = _step_days(lv)
        units = str(ds[ldim].attrs.get('units', '')).lower()
        if np.issubdtype(lv.dtype, np.timedelta64):
            put('lead_unit', 'timedelta', 'timedelta type')
            stepd = st
            first = float(pd.to_timedelta(lv[0]) / pd.Timedelta(days=1))
        else:
            u = 'hours' if 'hour' in units else ('days' if 'day' in units else None)
            if u:
                put('lead_unit', u, f"units '{units}'")
            stepd = (st / 24 if u == 'hours' else st) if st is not None else None
            first = float(lv[0]) / (24 if u == 'hours' else 1)
        res = None
        if stepd is not None:
            res = 'weekly' if abs(stepd - 7) < 0.5 else ('daily' if abs(stepd - 1) < 1e-3 else
                                                         ('subdaily' if stepd < 1 else None))
        if 'week' in ldim.lower() or 'week' in units:
            res = 'weekly'
        if res:
            put('time_res', res, f'lead spacing {stepd} d' if stepd else 'name')
        if res == 'weekly':
            idx = None
            if stepd is not None and abs(stepd - 7) < 0.5:   # lead labels the week start (14 d) or week end (21 d)
                vals = np.arange(len(lv)) * stepd + first
                for target in (14, 21, 17.5):
                    m = np.where(np.isclose(vals, target, atol=0.6))[0]
                    if m.size:
                        idx = int(m[0])
                        break
            put('w3_lead_index', 2 if idx is None else idx,
                f'lead value {lv[idx]}' if idx is not None else 'cannot tell from lead values -> usually 2 (third)', ok=idx is not None)
        elif res == 'daily':
            frac = (first % 1)
            if abs(frac - 0.5) < 1e-6:
                put('lead_offset', 0.0, 'lead 0.5, 1.5, ... (mid-day) -> floor')
            elif abs(first) < 1e-6:
                put('lead_offset', 0.0, 'lead starts at 0')
            elif abs(first - 1) < 1e-6:
                put('lead_offset', 1.0, 'lead starts at 1 -> assume 1 = init day (may label the interval end)', ok=False)
        inits = pd.DatetimeIndex(ds[idim].values)
        if len(inits):
            wd = WD[int((inits + pd.Timedelta(days=LEAD_W3[0])).dayofweek.to_series().mode()[0])]
            put('week_start', wd if wd in WEEK_STARTS else 'Thu', f'weekday of init + 14 d = {wd}',
                ok=wd in WEEK_STARTS)
    elif tdims:
        tdim = tdims[0]
        put('time_mode', 'valid', f'single date dimension {tdim} (no lead dimension)')
        put('time_dim', tdim, 'datetime dimension')
        st = _step_days(ds[tdim].values)
        res = None if st is None else ('weekly' if abs(st - 7) < 0.5 else
                                       ('daily' if abs(st - 1) < 1e-3 else ('subdaily' if st < 1 else None)))
        if res:
            put('time_res', res, f'date spacing {st:g} d')
        t = pd.DatetimeIndex(ds[tdim].values)
        if res == 'weekly' and len(t):
            wd = WD[int(t.dayofweek.to_series().mode()[0])]
            if wd in WEEK_STARTS:                           # Mon/Thu dates -> assume week start (Thu may be mid-week of a Mon week)
                put('week_stamp', 'start', f'date is a {wd} -> assume week start', ok=wd == 'Mon')
                put('week_start', wd, f'date weekday {wd}', ok=wd == 'Mon')
            elif wd in ('Sun', 'Wed'):
                put('week_stamp', 'end', f'date is a {wd} -> assume week end', ok=False)
                put('week_start', 'Mon' if wd == 'Sun' else 'Thu', f'week ending on {wd}', ok=False)
        if res == 'daily':
            put('valid_lead_days', 14, 'assume W3 daily data (init = week start - 14 d)', ok=False)
        # self-describing file: the window length and the meaning of the date are stated as attributes
        win = da.attrs.get('window_days', ds.attrs.get('window_days'))
        meaning = str(da.attrs.get('time_meaning', ds.attrs.get('time_meaning', ''))).lower()
        if win is not None and float(win) == 7:
            put('time_res', 'weekly', f"attribute window_days=7 (each value is already a 7-day mean; date spacing {st:g} d)"
                if st else 'attribute window_days=7')
            if meaning in ('start', 'end'):
                put('week_stamp', meaning, f'attribute time_meaning={meaning}')
            if st is not None and abs(st - 7) >= 0.5:    # dates every day: any weekday can start a week -> pick one, to be confirmed
                put('week_start', 'Thu', 'dates every day, weeks may start on any day -> Thu (change to Mon if needed)', ok=False)
            put('valid_lead_days', 14, 'assume W3 (init = week start - 14 d)', ok=False)

    # temporal aggregation / label (GRIB stepType etc.)
    stype = str(a.get('GRIB_stepType', a.get('cell_methods', ''))).lower()
    if (sure.get('time_res') or unsure.get('time_res')) == 'subdaily':
        agg = ('accum_diff' if 'accum' in stype else 'max' if 'max' in stype else
               'mean' if ('avg' in stype or 'mean' in stype) else
               {'sst': 'mean', 'maxt2m': 'max', 'prec': 'sum'}.get(var, 'mean'))
        put('subdaily_agg', agg, f"stepType/cell_methods '{stype}'" if stype else 'variable default', ok=bool(stype))
        put('subdaily_label_end', 'y' if stype and 'instant' not in stype else 'n',
            'interval value (accumulation/max/mean) -> time = interval end' if stype and 'instant' not in stype else 'assume instantaneous',
            ok=bool(stype))

    # Units
    u0 = str(a.get('units', '')).strip().lower().replace('**', '').replace(' ', '')
    if var in ('sst', 'maxt2m') and u0:
        if u0 in ('k', 'kelvin', 'kelvin_scale', 'degk'):
            put('units_in', 'K', f"units '{a.get('units')}'")
        elif 'c' in u0:
            put('units_in', 'degC', f"units '{a.get('units')}'")
    if var == 'prec' and u0:
        rate = any(s in u0 for s in ('s-1', '/s', 'd-1', '/d', '/day', 'day-1'))
        if u0.startswith('kgm-2s-1') or u0.startswith('kg/m2/s'):
            put('units_in', 'kg m-2 s-1', f"units '{a.get('units')}'")
        elif u0.startswith('mm'):
            put('units_in', 'mm', f"units '{a.get('units')}'")
        elif u0 == 'm' or u0.startswith('m/') or u0.startswith('md'):
            put('units_in', 'm', f"units '{a.get('units')}'")
        if 'week' in u0 or u0 in ('mm', 'm', 'kgm-2'):
            put('weekly_prec_is', 'total', f"units '{a.get('units')}' (period total)", ok='week' in u0)
        elif rate:
            put('weekly_prec_is', 'mean_rate', f"units '{a.get('units')}' (rate)")
    if 'anomal' in text:
        put('value_kind', 'anomaly', f"'anomaly' in name/attributes ({text.strip()[:40]})", ok=False)
    if var == 'sst':
        put('sst_mask', 'y', 'remove OBS SST land points (default)')

    # show table and confirm
    say("0. Auto-inference result")
    keys = list(sure) + list(unsure)
    for i, k in enumerate(keys, 1):
        v = sure.get(k, unsure.get(k))
        print(f"  {i:2d}. {'!' if k in unsure else 'ok'} {k:20s} = {str(v):14s}  ({why[k]})")
    print("  [ok] = used as is, [?] = uncertain (asked again later with the guess as default)")
    ask.auto.update(sure)
    ask.guess.update(unsure)
    if ask.interactive:
        a = input("\n? Numbers of [ok] items to ask again (comma-separated, Enter for none): ").strip()
        for tok in a.replace(' ', '').split(','):
            if tok.isdigit() and 1 <= int(tok) <= len(keys) and keys[int(tok) - 1] in ask.auto:
                k = keys[int(tok) - 1]
                ask.guess[k] = ask.auto.pop(k)


GRIB_EXT = ('.grib', '.grb', '.grb2', '.grib2')


def open_one(f):
    """Pick the engine by extension: GRIB -> cfgrib, .zarr -> zarr, otherwise netCDF/HDF5."""
    fl = f.lower().rstrip('/')
    if fl.endswith(GRIB_EXT):
        return xr.open_dataset(f, engine='cfgrib', backend_kwargs={'indexpath': ''})
    if fl.endswith('.zarr'):
        return xr.open_zarr(f)
    return xr.open_dataset(f)


def step_open(ask):
    say("1. File")
    pat = ask('files', "Input file path (glob allowed, e.g. ./AI/pred_2025*.nc, *.grib2, *.zarr)")
    files = sorted(glob.glob(os.path.expanduser(pat)))
    if not files:
        sys.exit(f"File not found: {pat}")
    print(f"  {len(files)} files: {os.path.basename(files[0])} ... {os.path.basename(files[-1])}")
    if len(files) == 1:
        ds = open_one(files[0])
    else:
        try:
            if files[0].lower().endswith(GRIB_EXT) or files[0].lower().rstrip('/').endswith('.zarr'):
                raise ValueError('GRIB/Zarr must be opened one by one')
            ds = xr.open_mfdataset(files, combine='by_coords')
        except Exception as e:                               # noqa (e.g. dask missing)
            print(f"  opening all files at once failed ({type(e).__name__}) -> reading one by one")
            ds = xr.combine_by_coords([open_one(f).load() for f in files])
    print(ds)
    infer(ask, ds, files)                                    # auto-inference -> confirmation
    ask.ds = ds                                              # kept for clm / thr carried in the same file
    cl, th = _clim_names(ds)
    names = [v for v in ds.data_vars if ds[v].ndim >= 2 and v not in cl + th]
    dv = ask('data_var', "Data variable to convert", default=names[0] if len(names) == 1 else None, choices=names)
    da = ds[dv]
    print(f"  {dv}: dims={dict(da.sizes)}, units={da.attrs.get('units')}, long_name={da.attrs.get('long_name')}")
    say("2. Variable")
    var = ask('var', "Which variable", choices=list(VAR_DEF))
    print(f"  Standard definition: {var} = {VAR_DEF[var]['weekly']} [{VAR_DEF[var]['units']}]")
    ask('value_kind', "Value kind: raw = physical value / anomaly = departure from climatology (clm of the climatology file)",
        default='raw', choices=['raw', 'anomaly'])
    if cl and th:
        print(f"  climatology in the input file: {cl} / thresholds: {th}")
        if 'clim_file' in ask.cfg and 'clim_from' not in ask.cfg:   # older saved answers: keep their climatology file
            ask.cfg['clim_from'] = 'file'
        src = ask('clim_from', "Climatology source: input = clm/thr of this file (same time/space structure as the data; "
                               "processed like the data) / file = a separate standard-grid file (e.g. the OBS b-file)",
                  default='input', choices=['input', 'file'])
        if src == 'input':
            all_vars = list(ds.data_vars)
            ask('clm_var', "Climatology (mean) variable", default=cl[0], choices=all_vars)
            ask('thr_var', "Percentile threshold variable", default=th[0], choices=all_vars)
    model = ask.cfg['model']                                 # from --model (required; never asked)
    print(f"  Model name: {model}  (--model) -> output file {model}_{var}_W3_{YEAR}_EA.nc")
    return da, var, model, str(da.attrs.get('units', '')).strip()


# %% 3-6. Time
# =========================================================
# 3-6. Time
# =========================================================
def to_daily(da, tdim, how, label_end):
    """Sub-daily -> daily. label_end: time stamps mark the interval end, so (t - 1 s) decides the day."""
    t = pd.DatetimeIndex(da[tdim].values)
    if how == 'accum_diff':                                  # accumulated since start -> interval value
        da = da.diff(tdim, label='upper').clip(min=0)
        t = pd.DatetimeIndex(da[tdim].values)
        how = 'sum'
    day = (t - pd.Timedelta(seconds=1)).floor('D') if label_end else t.floor('D')
    da = da.assign_coords(_day=(tdim, day))
    g = da.groupby('_day')
    da = {'mean': g.mean, 'max': g.max, 'sum': g.sum}[how](tdim)
    return da.rename(_day=tdim)


def weekly_from_daily(da, tdim, starts, factor):
    """Daily (tdim) -> 7-day mean x factor from each week start (needs NEED_DAYS valid days)."""
    t = pd.DatetimeIndex(da[tdim].values)
    full = pd.date_range(min(t.min(), starts.min()), max(t.max(), starts.max() + pd.Timedelta(days=6)), freq='D')
    da = da.reindex({tdim: full})
    wk = da.rolling({tdim: 7}, min_periods=NEED_DAYS).mean().shift({tdim: -6}) * factor
    return wk.reindex({tdim: starts})


def week_starts(ask):
    say("6. Week start day")
    print("  OBS files exist for Mon (compared with KMA) and Thu (compared with ECMWF/HMC/ECCC)")
    wd = ask('week_start', "Week start day of this model", default='Thu', choices=list(WEEK_STARTS))
    return wd, pd.date_range(WEEK_STARTS[wd], f'{YEAR}-12-31', freq='7D')


def step_time(ask, da, var):
    """-> weekly values (time, [ens], lat, lon), init_time (or None), week start day."""
    say("3. Time structure")
    dims = list(da.dims)
    print(f"  dimensions: {dims}")
    mode = ask('time_mode', "Time axis: valid = one date axis / init_lead = init-date axis + lead axis",
               choices=['valid', 'init_lead'])
    say("4. Time resolution")
    res = ask('time_res', "Data interval", choices=['weekly', 'daily', 'subdaily'])
    sub = None
    if res == 'subdaily':
        dft = {'sst': 'mean', 'maxt2m': 'max', 'prec': 'sum'}[var]
        sub = ask('subdaily_agg', "How to form daily values (accum_diff = accumulated since start)",
                  default=dft, choices=['mean', 'max', 'sum', 'accum_diff'])
        ask('subdaily_label_end', "Does the time stamp mark the interval end (e.g. 06 = 00-06)", default='y', choices=['y', 'n'])
    factor = 7.0 if var == 'prec' else 1.0                  # 7-day mean x 7 = 7-day total (prec)
    wd, starts = week_starts(ask)
    init_time = None

    if mode == 'valid':
        tdim = ask('time_dim', "Date dimension name", default='time' if 'time' in dims else None, choices=dims)
        if res == 'subdaily':
            da = to_daily(da, tdim, sub, ask.cfg['subdaily_label_end'] == 'y')
        elif res == 'daily':                                 # times such as 12:00 -> date
            da = da.assign_coords({tdim: pd.DatetimeIndex(da[tdim].values).floor('D')})
        if res == 'weekly':
            say("5. Meaning of the weekly date")
            stamp = ask('week_stamp', "Which part of the week does the date denote", default='start',
                        choices=['start', 'center', 'end'])
            shift = {'start': 0, 'center': -3, 'end': -6}[stamp]
            t = pd.DatetimeIndex(da[tdim].values).floor('D') + pd.Timedelta(days=shift)
            da = da.assign_coords({tdim: t})
            if var == 'prec':
                f = ask('weekly_prec_is', "Is the weekly precipitation a 7-day 'total' or a daily 'mean' rate",
                        default='total', choices=['total', 'mean_rate'])
                factor = 1.0 if f == 'total' else 7.0
            else:
                factor = 1.0
            miss = starts.difference(t)
            if len(miss) == len(starts):
                sys.exit(f"  no week start matches a {wd} date -> check the start day or date meaning")
            da = da.reindex({tdim: starts}) * factor
        else:
            da = weekly_from_daily(da, tdim, starts, factor)
        lead = ask('valid_lead_days', "Lead days of this data (init = week start - ? days; 14 = week 3, required for the comparison; none if unknown)",
                   default=14, cast=int)
        if lead is not None and lead != 14:
            print(f"  [warn] lead {lead} d is not week 3 (14 d): the file will be named W3, but the benchmark compares week-3 forecasts only")
        init_time = starts - pd.Timedelta(days=lead) if lead is not None else None
        da = da.rename({tdim: 'time'})

    else:                                                    # init_lead
        idim = ask('init_dim', "Init-date dimension name", choices=dims)
        ldim = ask('lead_dim', "Lead dimension name", choices=[d for d in dims if d != idim])
        lv = da[ldim].values
        print("  lead values (index: value): " + ', '.join(f'{i}: {v}' for i, v in enumerate(lv[:8])) +
              (f' ... {len(lv) - 1}: {lv[-1]}' if len(lv) > 8 else ''))
        say("5. Meaning of lead")
        if res == 'weekly':
            i3 = ask('w3_lead_index', "Index of the lead for W3 (init + 14..20 d; 0-based, usually 2)",
                     default=2, cast=int)
            da = da.isel({ldim: i3})
            print(f"  -> lead {lv[i3]} selected")
            if var == 'prec':
                f = ask('weekly_prec_is', "Is the weekly precipitation a 7-day 'total' or a daily 'mean' rate",
                        default='total', choices=['total', 'mean_rate'])
                da = da * (1.0 if f == 'total' else 7.0)
        else:
            unit = ask('lead_unit', "Lead unit (automatic for timedelta)", default='days',
                       choices=['days', 'hours', 'timedelta'])
            off = ask('lead_offset', "Offset to subtract so that init day = 0 (in lead units; days for timedelta) "
                                     "(e.g. 1 if the leads are 1,2,3..; 0 if 0.5,1.5..)", default=0.0, cast=float)
            if np.issubdtype(lv.dtype, np.timedelta64):
                ld = pd.to_timedelta(lv) - pd.Timedelta(days=off)
            else:
                ld = pd.to_timedelta(np.asarray(lv, dtype=float) - off, unit='h' if unit == 'hours' else 'D')
            if res == 'subdaily':
                lab_end = ask.cfg['subdaily_label_end'] == 'y'
                if sub == 'accum_diff':
                    da = da.diff(ldim, label='upper').clip(min=0)
                    ld = ld[1:]
                    sub = 'sum'
                day = ((ld - pd.Timedelta(seconds=1)) if lab_end else ld) // pd.Timedelta(days=1)
            else:
                day = np.floor(ld / pd.Timedelta(days=1)).astype(int)
            day = np.asarray(day)
            keep = (day >= LEAD_W3[0]) & (day <= LEAD_W3[1])
            x = da.isel({ldim: np.where(keep)[0]}).assign_coords(_d=(ldim, day[keep]))
            g = x.groupby('_d')
            x = {'mean': g.mean, 'max': g.max, 'sum': g.sum}[sub or 'mean'](ldim) if res == 'subdaily' else \
                x.swap_dims({ldim: '_d'})
            n = x.notnull().sum('_d')
            da = (x.mean('_d') * factor).where(n >= NEED_DAYS)
            print(f"  using W3 lead days {sorted(set(day[keep].tolist()))}")
        inits = pd.DatetimeIndex(da[idim].values).floor('D')
        valid = inits + pd.Timedelta(days=LEAD_W3[0])
        da = da.assign_coords({idim: valid}).rename({idim: 'time'})
        dup = pd.Index(valid).duplicated()
        if dup.any():
            print(f"  [warn] several inits for one target week -> using the first ({dup.sum()} dropped)")
            da = da.isel(time=np.where(~dup)[0])
            inits, valid = inits[~dup], valid[~dup]
        hit = starts.intersection(valid)
        print(f"  {len(hit)}/{len(starts)} target weeks match {wd} weeks")
        if not len(hit):
            sys.exit("  no matching weeks -> check week start day or lead settings")
        init_time = pd.DatetimeIndex(pd.Series(inits, index=valid).reindex(starts).values)
        da = da.reindex(time=starts)
    return da, init_time, wd


# %% 7. Units
# =========================================================
# 7. Units
# =========================================================
def step_units(ask, da, var, u0):
    say("7. Units")
    print(f"  source units attribute: '{u0}'  (standard after conversion: {VAR_DEF[var]['units']})")
    if var in ('sst', 'maxt2m'):
        if ask.cfg.get('value_kind') == 'anomaly':       # anomalies are identical in K and degC: no 273.15 offset
            print("  (temperature anomaly: K = degC, no unit conversion)")
            return da
        g = 'degC' if u0.lower() in ('c', 'degc', 'deg_c', 'celsius', '°c', 'degrees_celsius') else 'K'
        u = ask('units_in', "Source temperature unit", default=g, choices=['K', 'degC'])
        return da + 273.15 if u == 'degC' else da
    print("  (weekly totals are already formed, so choose the per-day unit here)")
    g = {'kg m-2 s-1': 'kg m-2 s-1', 'kg m**-2 s**-1': 'kg m-2 s-1', 'm': 'm'}.get(u0, 'mm')
    u = ask('units_in', "Precipitation unit (mm = mm/day or mm/week, m = m/day, kg m-2 s-1 = rate)",
            default=g, choices=['mm', 'm', 'kg m-2 s-1'])
    return da * {'mm': 1.0, 'm': 1000.0, 'kg m-2 s-1': 86400.0}[u]


# %% 8-9. Ensemble, space
# =========================================================
# 8-9. Ensemble, space
# =========================================================
def _edges(c):
    c = np.asarray(c, dtype=float)
    m = (c[1:] + c[:-1]) / 2
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], m, [c[-1] + (c[-1] - c[-2]) / 2]])


def _overlap(se, de):
    lo = np.maximum(de[:-1, None], se[None, :-1])
    hi = np.minimum(de[1:, None], se[None, 1:])
    return np.clip(hi - lo, 0, None)


def _linear_w(src, dst):
    W = np.zeros((len(dst), len(src)))
    for k, t in enumerate(dst):
        i = int(np.clip(np.searchsorted(src, t) - 1, 0, len(src) - 2))
        f = np.clip((t - src[i]) / (src[i + 1] - src[i]), 0, 1)
        W[k, i], W[k, i + 1] = 1 - f, f
    return W


def regrid_np(x, lat, lon, how):
    """x (..., lat, lon) ascending -> (..., 19, 19); missing-aware weighted average."""
    if how == 'conservative':
        Wy = _overlap(np.sin(np.deg2rad(_edges(lat).clip(-90, 90))),
                      np.sin(np.deg2rad(_edges(TARGET_LAT).clip(-90, 90))))
        Wx, mn = _overlap(_edges(lon), _edges(TARGET_LON)), CONS_MIN_FRAC
    else:
        Wy, Wx, mn = _linear_w(lat, TARGET_LAT), _linear_w(lon, TARGET_LON), 0.25
    m = np.isfinite(x)
    num = np.einsum('ij,...jk,lk->...il', Wy, np.where(m, x, 0.0), Wx)
    den = np.einsum('ij,...jk,lk->...il', Wy, m.astype(float), Wx)
    full = Wy.sum(1)[:, None] * Wx.sum(1)[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[(den / full) < mn] = np.nan
    return out


def step_space(ask, da, var):
    say("8. Ensemble")
    other = [d for d in da.dims if d != 'time']
    print(f"  non-time dimensions: {other}")
    ens = ask('ens_dim', "Ensemble dimension name (none if absent)", default='none',
              choices=[d for d in other] + ['none'])
    if ens in (None, 'none'):
        da = da.expand_dims(number=[0])
    elif ens != 'number':
        da = da.rename({ens: 'number'})
    say("9. Space")
    rest = [d for d in da.dims if d not in ('time', 'number')]
    print(f"  spatial dimension candidates: {rest}")
    la = ask('lat_name', "Latitude name", default=next((d for d in rest if 'lat' in d.lower() or d.lower() in ('y',)), None),
             choices=rest)
    lo = ask('lon_name', "Longitude name", default=next((d for d in rest if 'lon' in d.lower() or d.lower() in ('x',)), None),
             choices=[d for d in rest if d != la])
    extra = [d for d in rest if d not in (la, lo)]
    if extra:                                                # drop remaining length-1 dimensions (level etc.)
        bad = [d for d in extra if da.sizes[d] != 1]
        if bad:
            sys.exit(f"  unknown dimensions {bad} (length > 1) -> select one beforehand")
        da = da.isel({d: 0 for d in extra}, drop=True)
    da = da.rename({la: 'lat', lo: 'lon'})
    lon = np.asarray(da['lon'].values, dtype=float)
    if lon.min() < 0:                                        # -180~180 -> 0~360
        da = da.assign_coords(lon=np.where(lon < 0, lon + 360, lon))
    da = da.sortby('lat').sortby('lon')
    da = da.sel(lat=slice(TARGET_LAT[0] - MARGIN, TARGET_LAT[-1] + MARGIN),
                lon=slice(TARGET_LON[0] - MARGIN, TARGET_LON[-1] + MARGIN))
    sla, slo = da['lat'].values.astype(float), da['lon'].values.astype(float)
    dla = float(np.abs(np.diff(sla)).mean()) if sla.size > 1 else np.nan
    print(f"  source grid: lat {sla.min()}-{sla.max()} ({sla.size} points, ~{dla:.3f} deg), lon {slo.min()}–{slo.max()}")
    same = (np.isin(np.round(TARGET_LAT, 3), np.round(sla, 3)).all()
            and np.isin(np.round(TARGET_LON, 3), np.round(slo, 3)).all() and abs(dla - 1.5) < 1e-3)
    how = ask('regrid', "Regrid method", default='none' if same else VAR_DEF[var]['regrid'],
              choices=['none', 'bilinear', 'conservative'])
    da = da.transpose('time', 'number', 'lat', 'lon')
    if how == 'none':
        out = da.sel(lat=TARGET_LAT, lon=TARGET_LON, method='nearest', tolerance=1e-3).values
    else:
        out = regrid_np(da.values.astype(np.float64), sla, slo, how)
    return xr.DataArray(out.astype('float32'), dims=('time', 'number', 'lat', 'lon'),
                        coords={'time': da['time'].values, 'number': np.arange(da.sizes['number']),
                                'lat': TARGET_LAT, 'lon': TARGET_LON}), how


# %% 10-11. SST land mask, checks
# =========================================================
# 10-11. SST land mask, checks
# =========================================================
def obs_file(var, wd):
    return f'{OBS_DIR}/OBS_{var}_{wd}_{YEAR}_EA_b{OBS_BASE}.nc'


def step_mask(ask, da, var, wd):
    if var != 'sst':
        return da
    say("10. SST land")
    f = obs_file('sst', wd)
    if not os.path.exists(f):
        print(f"  OBS file not found ({f}) -> skipped")
        return da
    if ask('sst_mask', "Mask grid points without OBS SST (land)", default='y', choices=['y', 'n']) == 'y':
        with xr.open_dataset(f) as o:
            sea = np.isfinite(o['clm'].sortby('lat').values).any(axis=0)
        da = da.where(xr.DataArray(sea, dims=('lat', 'lon'), coords={'lat': da.lat, 'lon': da.lon}))
        print(f"  keeping {int(sea.sum())}/{sea.size} sea points")
    return da


# %% 11. Standardize: read clm/thr and build {var}, {var}_a, {var}_e, clm, thr
# =========================================================
# 11. Standardize: read clm/thr and build {var}, {var}_a, {var}_e, clm, thr
# =========================================================
def read_clim(path, var, starts):
    """Read clm (T,19,19) and thr (T,P,19,19) matched to the target weeks, plus the percentile list,
    from a climatology file (OBS b-file or the model's own). thr may be 'thr' or 'thr90'; without a percentile axis it is taken as [90]."""
    if not os.path.exists(path):
        sys.exit(f"  climatology file not found: {path}\n  -> check OBS_DIR/OBS_BASE or give the model's own climatology file (with clm, thr)")
    with xr.open_dataset(path) as ds:
        thr_name = 'thr' if 'thr' in ds.data_vars else ('thr90' if 'thr90' in ds.data_vars else None)
        if 'clm' not in ds.data_vars or thr_name is None:
            sys.exit(f"  {os.path.basename(path)} has no clm or thr(thr90) variable: {list(ds.data_vars)}")
        times = pd.DatetimeIndex(ds['time'].values)
        tol = pd.Timedelta(CLIM_TIME_TOL)
        idx = []
        for t in pd.DatetimeIndex(starts):
            d = np.abs((times - t).values.astype('timedelta64[s]').astype(float))
            j = int(np.argmin(d))
            if d[j] > tol.total_seconds():
                sys.exit(f"  climatology file has no time near {t.date()} (+/-{CLIM_TIME_TOL}) -> check week start day / file")
            idx.append(j)
        idx = np.array(idx)
        off = (times[idx] - pd.DatetimeIndex(starts)).days
        print(f"  climatology file: {os.path.basename(path)} - time label offset (days) min/max {off.min()}/{off.max()}"
              + ("" if (off == 0).all() else "   [warn] labels do not match exactly"))

        def grab(name):
            da = ds[name]
            if 'number' in da.dims:
                da = da.mean('number')
            da = da.isel(time=idx).sortby('lat').sortby('lon')
            ok = (da.sizes['lat'] == len(TARGET_LAT) and da.sizes['lon'] == len(TARGET_LON)
                  and np.allclose(da['lat'].values, TARGET_LAT, atol=1e-3) and np.allclose(da['lon'].values, TARGET_LON, atol=1e-3))
            if not ok:
                sys.exit(f"  grid of '{name}' differs from the standard grid (21-48N, 114-141E, 1.5 deg) -> check the file")
            return da
        clm_da, thr_da = grab('clm'), grab(thr_name)
        if 'percentile' in thr_da.dims:
            have = [int(round(v)) for v in thr_da['percentile'].values]
            use = [p for p in PERCENTILES if p in have]
            if 90 not in use:
                sys.exit(f"  thr percentile axis ({have}) has no 90")
            thr_da = thr_da.sel(percentile=[float(thr_da['percentile'].values[have.index(p)]) for p in use])
            thr = thr_da.transpose('time', 'percentile', 'lat', 'lon').values.astype('float32')
        else:
            use = [90]
            thr = thr_da.transpose('time', 'lat', 'lon').values.astype('float32')[:, None]
            print("  [warn] thr has no percentile axis; using [90] only (PERCENTILE=95 unavailable in the comparison)")
        clm = clm_da.transpose('time', 'lat', 'lon').values.astype('float32')
    if var in ('sst', 'maxt2m') and np.nanmean(clm) < 100:     # climatology stored in degC -> K (same unit as the model)
        print("  [info] climatology looks like degC; converting to K (+273.15)")
        clm, thr = clm + 273.15, thr + 273.15
    return clm, thr, use


def _replay(ask, x, var, u0, overrides):
    """Run the time / units / space / mask steps on x with the answers already given for the data (no prompts, no output).
    x has no ensemble dimension; returns (time, lat, lon) on the standard grid and weeks."""
    import contextlib
    import io
    rep = Asker(dict(ask.cfg, ens_dim='none', **overrides))
    rep.interactive = False
    with contextlib.redirect_stdout(io.StringIO()):
        x, _, wd = step_time(rep, x, var)
        x = step_units(rep, x, var, u0)
        x, _ = step_space(rep, x, var)
        x = step_mask(rep, x, var, wd)
    return x.isel(number=0).values.astype('float32')


def step_clim_input(ask, var):
    """clm / thr carried in the input file, with the same time and space structure as the data variable:
    weekly aggregation, unit conversion, cropping and regridding are applied exactly as for the data."""
    say("11a. Climatology from the input file (clm / thr processed like the data)")
    ds = ask.ds
    cvar, tvar = ask.cfg['clm_var'], ask.cfg['thr_var']
    ens = ask.cfg.get('ens_dim')

    def no_ens(x):                                           # one climatology for all members
        return x.mean(ens) if ens not in (None, 'none') and ens in x.dims else x
    c, t = no_ens(ds[cvar]), no_ens(ds[tvar])
    # units of clm/thr: physical values even when the data are anomalies
    u0 = str(c.attrs.get('units', '')).strip()
    if var in ('sst', 'maxt2m'):
        g = 'degC' if u0.lower() in ('c', 'degc', 'deg_c', 'celsius', '°c', 'degrees_celsius') else 'K'
        cu = ask('clim_units_in', f"Unit of {cvar} / {tvar}", default=g, choices=['K', 'degC'])
    else:
        cu = ask('clim_units_in', f"Unit of {cvar} / {tvar} (mm = mm/day or mm/week, m = m/day, kg m-2 s-1 = rate)",
                 default=ask.cfg.get('units_in', 'mm'), choices=['mm', 'm', 'kg m-2 s-1'])
    ov = dict(value_kind='raw', units_in=cu)
    clm = _replay(ask, c, var, u0, ov)
    # threshold percentile axis
    pdim = next((d for d in t.dims if d.lower() in PCT_NAMES), None)
    if pdim is None:
        pa = t.attrs.get('percentile')
        if pa is not None and int(round(float(pa) * (100 if float(pa) <= 1 else 1))) != 90:
            sys.exit(f"  {tvar} is the {pa}th percentile; the 90th is required (add it, or a percentile dimension)")
        pcts, thr = [90], _replay(ask, t, var, u0, ov)[:, None]
        print(f"  {tvar}: no percentile dimension; " + (f"attribute percentile={pa} -> P90 only" if pa is not None
              else "taken as the 90th percentile (no 'percentile' attribute)") + " (PERCENTILE=95 unavailable in step 3)")
    else:
        pv = np.asarray(t[pdim].values, dtype=float)
        pv = pv * 100 if np.nanmax(pv) <= 1 else pv          # quantiles 0-1 -> percent
        have = [int(round(v)) for v in pv]
        pcts = [p for p in PERCENTILES if p in have]
        if 90 not in pcts:
            sys.exit(f"  {tvar} percentile axis ({have}) has no 90")
        thr = np.stack([_replay(ask, t.isel({pdim: have.index(p)}, drop=True), var, u0, ov) for p in pcts], axis=1)
    how = ask.cfg.get('regrid', 'none')
    print(f"  {cvar} -> clm {clm.shape}, {tvar} -> thr {thr.shape} (percentiles {pcts}), regrid '{how}', units {cu} -> {VAR_DEF[var]['units']}")
    if how != 'none':
        print("  [note] regridded percentile thresholds are an approximation: the percentile of a regridded field is not "
              "the regridded percentile (largest for precipitation). Recompute thr from regridded hindcasts if exactness matters.")
    if (np.isfinite(thr).any() and np.nanmean(thr[:, pcts.index(90)] - clm) < 0):
        print("  [warn] P90 threshold is on average below clm -> check the variables, units or percentile axis")
    per = ask('clim_period', "Baseline (hindcast) period of this climatology, YYYY-YYYY (none if unknown; "
                             "step 3 uses it to pick the OBS baseline file)", default='none')
    return dict(clm=clm, thr=thr, pcts=pcts, period=per, vars=(cvar, tvar))


def step_standardize(ask, da, var, wd, clim=None):
    """da (time, number, lat, lon) on the standard grid/units -> dict of standard variables and the climatology source.
    clim: clm / thr already processed from the input file (step_clim_input); otherwise read from a climatology file."""
    say("11. Standardize (clm/thr from the " + ("input file" if clim else "climatology file") + ")")
    kind = ask('value_kind', "Value kind", default='raw', choices=['raw', 'anomaly'])
    starts = pd.DatetimeIndex(da['time'].values)
    if clim is not None:
        clm, thr, pcts = clim['clm'], clim['thr'], clim['pcts']
        tail = f" baseline_b{clim['period']}" if clim['period'] not in (None, 'none') else ''
        path = (f"{os.path.basename(str(ask.cfg['files']).rstrip('/'))}: {clim['vars'][0]}, {clim['vars'][1]} "
                f"(model input, processed like the data){tail}")
    else:
        path = ask('clim_file', "Climatology file (netCDF with clm, thr; the OBS b-file if the model has none)",
                   default=obs_file(var, wd))
        clm, thr, pcts = read_clim(path, var, starts)
    x = da.transpose('time', 'number', 'lat', 'lon').values.astype('float32')
    raw = x + clm[:, None] if kind == 'anomaly' else x
    if var == 'prec':                                    # precipitation is non-negative
        raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), raw).astype('float32')
    ano = (raw - clm[:, None]).astype('float32')
    dep = (raw[:, None] - thr[:, :, None]).astype('float32')   # (time, percentile, number, lat, lon)
    print(f"  built: {var} (from {kind}) / {var}_a / {var}_e(percentile {pcts}) / clm / thr")
    return dict(raw=raw, ano=ano, dep=dep, clm=clm, thr=thr, pcts=pcts, time=starts,
                number=da['number'].values, clim_path=path, kind=kind)


def step_check(da, var, wd):
    say("11. Checks")
    v = da.values
    ok = np.isfinite(v)
    lo, hi = VAR_DEF[var]['range']
    print(f"  values: mean {np.nanmean(v):.3f}, min {np.nanmin(v):.3f}, max {np.nanmax(v):.3f} {VAR_DEF[var]['units']} | "
          f"weeks with data {int(ok.reshape(v.shape[0], -1).any(1).sum())}/{v.shape[0]}, members {v.shape[1]}")
    bad = ok & ((v < lo) | (v > hi))
    if bad.any():
        print(f"  [warn] {bad.sum()} values ({bad.sum() / ok.sum() * 100:.1f}%) outside {lo}-{hi} -> check units/definition")
    f = obs_file(var, wd)
    if not os.path.exists(f):
        print(f"  OBS file not found ({f}) -> OBS comparison skipped")
        return
    with xr.open_dataset(f) as o:
        ob = o[var].sortby('lat').reindex(time=da.time).values      # (time, lat, lon)
    w = np.cos(np.deg2rad(TARGET_LAT))[:, None] * np.ones(len(TARGET_LON))[None, :]
    m = np.nanmean(v, axis=1)                                       # ensemble mean
    both = np.isfinite(m) & np.isfinite(ob)

    def amean(a):
        return np.array([np.nansum(np.where(b, a[i] * w, 0)) / np.nansum(np.where(b, w, 0)) if b.any() else np.nan
                         for i, b in enumerate(both)])
    am, ao = amean(m), amean(ob)
    k = np.isfinite(am) & np.isfinite(ao)
    print(f"  vs OBS (area mean, common grid): model {np.mean(am[k]):.3f}  OBS {np.mean(ao[k]):.3f}  "
          f"diff {np.mean(am[k] - ao[k]):+.3f}")
    print("  time-shift check (correlation with OBS when the model is shifted by k weeks, seasonal cycle included):")
    best = None
    for s in range(-2, 3):
        a = np.roll(am, s)
        kk = k & np.roll(k, s)
        if s > 0:
            kk[:s] = False
        elif s < 0:
            kk[s:] = False
        r = np.corrcoef(a[kk], ao[kk])[0, 1] if kk.sum() > 3 else np.nan
        best = (s, r) if best is None or (np.isfinite(r) and r > best[1]) else best
        print(f"    {s:+d} wk: r = {r:.3f}")
    if best[0] != 0:
        print(f"  [warn] correlation peaks at {best[0]:+d} wk -> check date meaning (week start/end) or lead settings")


# %% 12. Save
# =========================================================
# 12. Save
# =========================================================
def save(std, var, model, wd, init_time, how, cfg, day_suffix=False):
    say("13. Save")
    d = VAR_DEF[var]
    dims_tn = ('time', 'number', 'lat', 'lon')
    ds = xr.Dataset(
        {var: (dims_tn, std['raw']), f'{var}_a': (dims_tn, std['ano']),
         f'{var}_e': (('time', 'percentile', 'number', 'lat', 'lon'), std['dep']),
         'clm': (('time', 'lat', 'lon'), std['clm']), 'thr': (('time', 'percentile', 'lat', 'lon'), std['thr'])},
        coords={'time': std['time'], 'number': std['number'], 'percentile': np.array(std['pcts'], dtype='int32'),
                'lat': TARGET_LAT, 'lon': TARGET_LON})
    if init_time is not None:
        ds = ds.assign_coords(init_time=('time', pd.DatetimeIndex(init_time)))
        ds['init_time'].attrs = {'long_name': 'forecast initialization date'}
    u = d['units']
    ds[var].attrs = {'long_name': d['long_name'], 'units': u, 'description': f"{d['weekly']}, week starting on time ({wd}); W3"}
    ds[f'{var}_a'].attrs = {'long_name': f'{var} anomaly = {var} - clm', 'units': u}
    ds[f'{var}_e'].attrs = {'long_name': f'{var} departure from percentile threshold = {var} - thr (>0: extreme event)', 'units': u}
    ds['clm'].attrs = {'long_name': 'climatological mean', 'units': u}
    ds['thr'].attrs = {'long_name': 'climatological percentile thresholds', 'units': u}
    ds['time'].attrs = {'long_name': f'first day of target week ({wd})'}
    ds['number'].attrs = {'long_name': 'ensemble member (single member = deterministic)'}
    ds['percentile'].attrs = {'long_name': 'percentile of climatological distribution', 'units': '%'}
    ds['lat'].attrs = {'units': 'degrees_north'}
    ds['lon'].attrs = {'units': 'degrees_east'}
    ds.attrs = {'title': f'{model} {var} W3 weekly forecast {YEAR} (standard format v{SPEC_VERSION})',
                'spec_version': SPEC_VERSION, 'model': model, 'variable': var, 'week_start': wd,
                'value_kind': std['kind'], 'climatology_source': str(std['clim_path']),
                'region': 'East Asia [21N-48N, 114E-141E]', 'spatial_resolution': '1.5 x 1.5 degree',
                'regrid_method': how, 'source_files': cfg['files'],
                'conversion_answers': json.dumps(cfg, ensure_ascii=False),
                'creation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    os.makedirs(OUT_DIR, exist_ok=True)
    tail_day = f'_{wd.upper()}' if (day_suffix and wd == 'Mon') else ''
    out = f'{OUT_DIR}/{model}_{var}_W3_{YEAR}_EA{tail_day}.nc'
    if os.path.exists(out):
        os.remove(out)
    enc = {k: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} for k in (var, f'{var}_a', f'{var}_e', 'clm', 'thr')}
    ds.to_netcdf(out, encoding=enc)
    js = out[:-3] + '.config.json'
    with open(js, 'w') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"  saved -> {out} {dict(ds.sizes)}\n  answers saved -> {js}  (python {os.path.basename(__file__)} --config {js})")
    return out


# %% Validation (STANDARD FORMAT v1)
# =========================================================
# Validation (STANDARD FORMAT v1)
# =========================================================
def validate_standard_file(path, var=None, quiet=False):
    """Validate a standard model file -> (errors, warnings); errors must be empty for the comparison to read it."""
    import re
    err, warn = [], []

    def _fail(msg):                                          # file missing / unreadable: report it, do not stay silent
        if not quiet:
            say(f"Spec check: {os.path.basename(path)}")
            print(f"  [error] {msg}\n  FAIL: 1 violation(s) - fix before using in the comparison")
        return [msg], warn

    if not os.path.exists(path):
        return _fail(f"File not found: {path} (convert the model first: convert_model.py --model NAME)")
    try:
        ds = xr.open_dataset(path)
    except Exception as e:                                   # noqa
        return _fail(f"Cannot open as netCDF: {type(e).__name__}: {e}")
    with ds:
        if var is None:
            m = re.search(r'_(sst|maxt2m|prec)_W\d', os.path.basename(path))
            var = ds.attrs.get('variable') or (m.group(1) if m else None)
        if var not in VAR_DEF:
            return [f"Variable (sst/maxt2m/prec) unknown - give --var (found: {var})"], warn
        need = {var: {'time', 'number', 'lat', 'lon'}, f'{var}_a': {'time', 'number', 'lat', 'lon'},
                f'{var}_e': {'time', 'number', 'lat', 'lon'}, 'clm': {'time', 'lat', 'lon'}, 'thr': {'time', 'lat', 'lon'}}
        for k, dd in need.items():
            if k not in ds.data_vars:
                err.append(f"Missing required variable: {k}")
                continue
            have = set(ds[k].dims)
            extra_ok = {'percentile'} if k in (f'{var}_e', 'thr') else set()
            if not (dd <= have <= dd | extra_ok):
                err.append(f"Dimensions of {k} differ from the spec: {tuple(ds[k].dims)} (required: {sorted(dd)}" + (" + percentile)" if extra_ok else ")"))
        if err:
            return err, warn
        # grid
        lat, lon = ds['lat'].values.astype(float), ds['lon'].values.astype(float)
        if lat.shape != TARGET_LAT.shape or not np.allclose(lat, TARGET_LAT, atol=1e-3):
            err.append(f"lat differs from the standard grid (21-48N, 1.5 deg, 19 ascending): {lat[:3]}... ({lat.size})")
        if lon.shape != TARGET_LON.shape or not np.allclose(lon, TARGET_LON, atol=1e-3):
            err.append(f"lon differs from the standard grid (114-141E, 1.5 deg, 19 ascending): {lon[:3]}... ({lon.size})")
        # time
        t = pd.DatetimeIndex(ds['time'].values)
        wds = set(t.dayofweek)
        if len(wds) != 1 or next(iter(wds)) not in (0, 3):
            err.append(f"time weekdays are not a single Mon/Thu: {sorted(WD[i] for i in wds)}")
        else:
            wd = WD[next(iter(wds))]
            if t[0] != pd.Timestamp(WEEK_STARTS[wd]):
                warn.append(f"time start {t[0].date()} != specified start {WEEK_STARTS[wd]} ({wd})")
        if len(t) != 52:
            warn.append(f"number of weeks is not 52: {len(t)}")
        if len(t) > 1 and not (np.diff(t.values).astype('timedelta64[D]').astype(int) == 7).all():
            err.append("time spacing is not 7 days")
        # ensemble / percentile
        if ds.sizes['number'] < 1:
            err.append("number (ensemble) axis is empty")
        for k in (f'{var}_e', 'thr'):
            if 'percentile' not in ds[k].dims:
                warn.append(f"{k} has no percentile axis - only P90 usable (PERCENTILE=95 unavailable)")
        if 'percentile' in ds.coords:
            pv = [int(round(v)) for v in ds['percentile'].values]
            if 90 not in pv:
                err.append(f"percentile axis has no 90: {pv}")
            else:
                miss = [p for p in PERCENTILES if p not in pv]
                if miss:
                    warn.append(f"percentile axis {pv} lacks {miss}: step 3 cannot use PERCENTILE = "
                                f"{' / '.join(map(str, miss))} with this model (all four come with the OBS baseline file)")
        # values
        v = ds[var].values.astype(float)
        lo, hi = VAR_DEF[var]['range']
        ok = np.isfinite(v)
        if not ok.any():
            err.append(f"{var} is all NaN")
        else:
            bad = ok & ((v < lo) | (v > hi))
            if bad.any():
                warn.append(f"{var} has {bad.sum()} values ({bad.sum() / ok.sum() * 100:.1f}%) outside {lo}-{hi} - check units")
            if var == 'prec' and np.nanmin(v) < 0:
                err.append("precipitation has negative values")
            nan_wk = int((~ok.reshape(v.shape[0], -1).any(axis=1)).sum())
            if nan_wk:
                warn.append(f"{nan_wk} weeks are all NaN")
            clm = ds['clm'].values.astype(float)
            if var in ('sst', 'maxt2m') and abs(np.nanmean(clm) - np.nanmean(v)) > 5:
                warn.append(f"clm mean ({np.nanmean(clm):.1f}) and {var} mean ({np.nanmean(v):.1f}) differ strongly - K/degC mismatch?")
            # relations: a = var - clm, e = var - thr
            tol = 1e-4 * max(1.0, float(np.nanmax(np.abs(v))))   # float32 rounding level
            da_ = np.nanmax(np.abs(ds[f'{var}_a'].values.astype(float) - (v - clm[:, None])))
            if not np.isfinite(da_) or da_ > tol:
                err.append(f"{var}_a != {var} - clm (max diff {da_:.3g})")
            thr = ds['thr'].values.astype(float)
            e = ds[f'{var}_e']
            if 'percentile' in e.dims and 'percentile' in ds['thr'].dims:
                # DataArray arithmetic keeps the comparison independent of dimension order
                diff = np.nanmax(np.abs((e - (ds[var] - ds['thr'])).transpose(*e.dims).values.astype(float)))
            else:
                diff = np.nanmax(np.abs(e.values.astype(float) - (v - (thr if thr.ndim == 3 else thr[:, 0])[:, None])))
            if not np.isfinite(diff) or diff > tol:
                err.append(f"{var}_e != {var} - thr (max diff {diff:.3g})")
    if not quiet:
        say(f"Spec check: {os.path.basename(path)}")
        for w in warn:
            print(f"  [warn] {w}")
        for e_ in err:
            print(f"  [error] {e_}")
        print("  PASS: standard format" if not err else f"  FAIL: {len(err)} violation(s) - fix before using in the comparison")
    return err, warn


# =========================================================
def main():
    ap = argparse.ArgumentParser(
        description='Convert a model forecast to the standard model file (step 2), or validate one.',
        epilog='examples: python convert_model.py --model MYMODEL | '
               'python convert_model.py --model MYMODEL --config my.json | '
               'python convert_model.py --validate OUTPUTS/converted/MYMODEL_sst_W3_2025_EA.nc')
    ap.add_argument('--model', metavar='NAME',
                    help='model name (required for a conversion): output file {NAME}_{var}_W3_{year}_EA.nc; '
                         'use the same name in step 3 (--model NAME)')
    ap.add_argument('--config', help='run without prompts from previously saved answers (JSON)')
    ap.add_argument('--validate', metavar='FILE', help='validate only (no conversion)')
    ap.add_argument('--var', choices=list(VAR_DEF), help='variable for --validate when the file name does not tell')
    ap.add_argument('--day-suffix', action='store_true', help='append _MON to Mon-model file names')
    a = ap.parse_args()
    if a.validate:
        errs, _ = validate_standard_file(a.validate, a.var)
        sys.exit(1 if errs else 0)
    if not a.model:
        ap.error('--model NAME is required for a conversion (e.g. --model MYMODEL); '
                 'the name is used in the output file name and in step 3')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', a.model):
        ap.error(f"--model '{a.model}': use letters, digits, '_', '-', '.' only (it becomes part of a file name)")
    print("  NOTE: the benchmark data are WEEK-3 only (days 15-21 after initialization, week start = init + 14 d).\n"
          "        Convert your model as a week-3 forecast; other lead weeks cannot be compared in step 3.")
    cfg = json.load(open(a.config)) if a.config else None
    if cfg and cfg.get('model') not in (None, a.model):
        print(f"  NOTE: model '{cfg['model']}' in {os.path.basename(a.config)} is replaced by --model '{a.model}'")
    ask = Asker(cfg)
    ask.cfg['model'] = a.model                               # set before the prompts: the name is not asked
    da, var, model, u0 = step_open(ask)
    da, init_time, wd = step_time(ask, da, var)
    da = step_units(ask, da, var, u0)
    da, how = step_space(ask, da, var)
    da = step_mask(ask, da, var, wd)
    clim = step_clim_input(ask, var) if ask.cfg.get('clim_from') == 'input' else None
    std = step_standardize(ask, da, var, wd, clim)
    da_raw = xr.DataArray(std['raw'], dims=('time', 'number', 'lat', 'lon'),
                          coords={'time': std['time'], 'number': std['number'], 'lat': TARGET_LAT, 'lon': TARGET_LON})
    step_check(da_raw, var, wd)
    out = save(std, var, model, wd, init_time, how, ask.cfg, day_suffix=a.day_suffix)
    validate_standard_file(out, var)


# %% Run
if __name__ == '__main__':
    main()
