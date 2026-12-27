#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
check_convert_roundtrip.py - Check that a file converted by convert_model.py carries the same
values as the original file (converter self-test).

Usage
  python check_convert_roundtrip.py ORIG.nc CONVERTED.nc [--var sst] [--tol 1e-3]

Compared (original: {var}_a, {var}_e, clm, thr90 / converted: standard format)
  1) {var}_a        equal (points NaN-ed by the land mask are ignored)
  2) {var}_e (P90)  original {var}_e vs converted {var}_e[percentile=90]
  3) clm, thr90     converted (K) - 273.15 == original (degC); compared directly if the original is in K
  4) time, lat, lon identical
Prints the maximum absolute difference and the NaN-count differences; OK if within tolerance.
"""
import argparse
import sys

import numpy as np
import xarray as xr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('orig')
    ap.add_argument('converted')
    ap.add_argument('--var', default='sst')
    ap.add_argument('--tol', type=float, default=1e-3, help='maximum absolute difference allowed (default 1e-3)')
    a = ap.parse_args()
    v = a.var
    o, c = xr.open_dataset(a.orig), xr.open_dataset(a.converted)
    bad = 0

    def rep(name, x, y, tol=a.tol):
        nonlocal bad
        x, y = np.asarray(x, float), np.asarray(y, float)
        both = np.isfinite(x) & np.isfinite(y)
        only_o, only_c = int((np.isfinite(x) & ~np.isfinite(y)).sum()), int((~np.isfinite(x) & np.isfinite(y)).sum())
        d = float(np.max(np.abs(x[both] - y[both]))) if both.any() else float('nan')
        ok = both.any() and d <= tol
        bad += (not ok)
        print(f"  {'OK ' if ok else 'FAIL'} {name:12s} max diff {d:.3g}  (values only in original: {only_o} / only in converted: {only_c})")

    print(f"original:  {a.orig}\nconverted: {a.converted}")
    for k in ('time', 'lat', 'lon'):
        same = o[k].shape == c[k].shape and np.allclose(o[k].values.astype('float64') if k != 'time' else 0,
                                                       c[k].values.astype('float64') if k != 'time' else 0, atol=1e-3)
        if k == 'time':
            same = o[k].shape == c[k].shape and (o[k].values == c[k].values).all()
        bad += (not same)
        print(f"  {'OK ' if same else 'FAIL'} {k} identical")
    rep(f'{v}_a', o[f'{v}_a'].values, c[f'{v}_a'].transpose(*o[f'{v}_a'].dims).values)
    e_c = c[f'{v}_e'].sel(percentile=90).transpose(*o[f'{v}_e'].dims).values
    rep(f'{v}_e(P90)', o[f'{v}_e'].values, e_c)
    off = 273.15 if (np.nanmean(o['clm'].values) < 100 and np.nanmean(c['clm'].values) > 200) else 0.0
    if off:
        print(f"  (original clm/thr90 in degC, converted in K - subtracting {off} from the converted values)")
    rep('clm', o['clm'].values, c['clm'].values - off)
    thr_c = c['thr'].sel(percentile=90).values - off
    rep('thr90', o['thr90'].values, thr_c)
    if f'{v}' in c.data_vars:
        rep(f'{v}=a+clm', c[v].values - c['clm'].values[:, None], c[f'{v}_a'].values, tol=a.tol)
    print("\nResult:", "all OK" if not bad else f"{bad} item(s) differ - see FAIL above")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
