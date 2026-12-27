# 1 · Label generation

`make_labels.py` turns the daily reference data and detected extremes in `DATA/EXTREMES` into **training labels** for AI/ML models: one netCDF file per label definition, on the chosen grid, domain and period.

## Usage

Edit the `CONFIG` block at the top of the script, then run:

```bash
python CODES/1_label_generation/make_labels.py
```

The default `CONFIG` makes weekly (Mon) SST anomaly labels from OISST on the 0.5° grid, 1993–2025, with a 1993–2016 reference and standardization. This needs `EXTREMES_EA0.5_SST`. The default reference period matches the default OBS baseline of step 2 (1993–2016).

## Definitions

| Item | Description |
|---|---|
| **Extreme** | A day (or week) whose value exceeds the percentile threshold (`thr`) for the same time of year. Default: 90th percentile; 5th and 10th for the lower tail. |
| **Event** | Exceedance lasting at least D days, with gaps of up to G days bridged. Defaults: MHW D5G2, AHT D3G5, HR D1G3. |
| **Event metrics** | Per grid point and period *W*: `EvDays` event days in W; `EvImF` summed exceedance; `EvIntMx` maximum exceedance; `EvOnset` events starting in W; `EvDurMx` longest total duration of the events overlapping W. A binary event label is `EvDays > 0`. For lower percentiles, `EvImF` and `EvIntMx` are negative. |

## Input

Files in `IN_DIR` (default `./DATA/EXTREMES`), distributed with the dataset:

| File | Content |
|---|---|
| `Daily.{VAR}.{SRC}.{y0}-{y1}.{GRID}.nc` | `{var}` daily field; `clim` daily climatology; `thresh{p}` daily p-th percentile threshold (`sst`, `maxt2m`: 5, 10, 90, 95; `tp`: 90, 95) |
| `{HD}.EventMetric.{SRC}.{y0}-{y1}.{GRID}.{rolling7d\|monthly}.nc` | Event metrics `Ev{Days\|ImF\|IntMx\|Onset\|DurMx}{p}_D{d}G{g}` (only for `TARGET='event'`) |

File names use upper-case tags; `CONFIG` uses lower-case values.

| Field | In file names | In `CONFIG` |
|---|---|---|
| Variable | `SST`, `MAXT2M` (daily maximum 2-m temperature), `TP` | `sst`, `maxt2m`, `tp` |
| Source | `OISST`, `GLORYS` (`SST`); `ERA5` (`MAXT2M`, `TP`); `MSWEP` (`TP`) | `oisst`, `glorys`; `era5`; `mswep` |
| Grid | `EA1.5` (19 × 19), `EA0.5` (55 × 55) | same |
| Extreme (`HD`) | `MHW` (`sst`), `AHT` (`maxt2m`), `HR` (`tp`) | – |

### Official reference and alternatives

The benchmark's ground truth is one observation dataset per variable. These are the observations in the step-3 OBS files that every model is scored against, and the default `SOURCE` is the official one.

| `VAR` | Official reference (`SOURCE`) | Alternative |
|---|---|---|
| `sst` | `oisst` | `glorys` |
| `maxt2m` | `era5` | – |
| `tp` | `mswep` | `era5` |

Alternatives can be used for training labels or to test sensitivity to the observational dataset. A model trained on them is still scored against the official reference in step 3. The script prints the role of the chosen source, and the label file records it (`benchmark_reference_source`, `source_role`).

## Configuration

Options are applied top to bottom.

| Key | Values | Meaning |
|---|---|---|
| `VAR`, `SOURCE`, `GRID` | see Input | Variable, reference dataset, grid |
| `DOMAIN` | `lat`, `lon` ranges (maximum 21–48°N, 114–141°E); optional `mask_file` + `mask_var` | Spatial subset and optional same-grid mask (1 = use) |
| `TIME_SCALE` | `weekly` \| `monthly` | Weekly or calendar-month values |
| `PERIOD` | `years` (label years); `week_start` (`Mon` … `Sun`, or `daily`) | Weekly values use 7-day steps from the `week_start` weekday and cover days *w..w+6*. With `daily`, the stride is 1 day (a 7-day value for every date). |
| `TARGET` | `total`, `anomaly`, `exceedance`, `event` | What the label contains |
| `REFERENCE` | `mode` (`doy`, `woy`, `all`); `years` | Source of the climatology / threshold. `years` is used by `woy` and `all` only. |
| `PERCENTILE` | `90`, `95`, `10`, `5` | Upper or lower tail (`exceedance` and `event` only) |
| `EXCEED` | `rule` (`days` \| `mean`); `min_days` | `exceedance` with `REFERENCE` `doy` only |
| `EVENT` | `criterion`; `metric` | Event criterion (`D5G2`, `D3G5` for `sst`/`maxt2m`; `D1G3`, `D3G3` for `tp`) and metric (`EvDays`, `EvImF`, `EvIntMx`, `EvOnset`, `EvDurMx`) |
| `LABEL` | `binary`, `value` | Indicator or magnitude. `total` and `anomaly` are always `value`. |
| `POST` | `method` (`none`, `standardize`, `minmax`, `gaussian`); `ref` (`woy` \| `all`); `fit_years` | Rescaling. Coefficients are fitted on `fit_years` only, so validation and test years do not leak. Not applied to `binary` labels. |

The input file must cover all label, reference, and `fit_years` years; otherwise the script stops with an error. For `tp`, `PERCENTILE` 5 and 10 are not available with `REFERENCE` `doy` or `TARGET='event'`, because the files hold only the 90th and 95th. `woy` and `all` compute the threshold from the period values, so they have no such limit.

### `TARGET`

| `TARGET` | Label value |
|---|---|
| `total` | Period mean (sum for `tp`) |
| `anomaly` | Period value minus climatology |
| `exceedance` | Period value against the percentile threshold (see below) |
| `event` | Event metric from the extreme files, with duration (D) and gap (G) criteria applied |

Units: `sst` in the file's unit (°C), `maxt2m` in K, `tp` in mm/week or mm/month.

### `exceedance`

| `REFERENCE` | `EXCEED.rule` | `value` label | `binary` label |
|---|---|---|---|
| `doy` | `days` | Number of days in the period above (lower tail: below) the daily threshold | 1 if at least `min_days` such days |
| `doy` | `mean` | Period value minus the period-aggregated daily threshold | 1 if the value is above (lower tail: below) the threshold |
| `woy`, `all` | not used | Period value minus the threshold of the period values | 1 if the value is above (lower tail: below) the threshold |

### `REFERENCE`

| Value | Climatology / threshold |
|---|---|
| `doy` | Taken from the daily file, as stored in the extreme files |
| `woy` | Recomputed from the period values of each calendar week (weekly: reference week ±2 weeks; monthly: the same month) |
| `all` | One value over the whole reference period |

## Output

`{OUT_DIR}/LABEL_{var}_{SRC}_{grid}_{tag}[_{post}-{ref}]_{y0}-{y1}_{Mon|Thu|..|daily|monthly}.nc` (default `OUT_DIR = ./OUTPUTS/labels`; `{SRC}` upper case). An existing file is replaced on re-run.

| `TARGET` | `{tag}` |
|---|---|
| `total` | `total` |
| `anomaly` | `anomaly_{mode}` |
| `exceedance` | `exceedance_P{p}_{label}_{mode}`, plus `-days{n}` for `doy` with `rule='days'` |
| `event` | `event_P{p}_{criterion}_{binary\|metric}` |

| Variable | Dimensions | Present | Content |
|---|---|---|---|
| `label` | (time, lat, lon) | always | Label value, NaN where missing |
| `mask` | (lat, lon) | always | 1 = grid point used |
| `woy_index` | (time) | always | Calendar-week (0–51) or month (0–11) index |
| `ref_clm`, `ref_thr` | (woy, lat, lon); (time, lat, lon) for `doy` | anomaly / exceedance | Climatology, threshold used |
| `ref_sd` | (woy, lat, lon) | anomaly with `woy` / `all` | Reference-period standard deviation |
| `post_mean`, `post_std` / `post_min`, `post_max` | (post_woy, lat, lon) | `standardize` / `minmax` | Coefficients to invert the rescaling |

The global attribute `label_config` holds the full configuration as JSON, so a label can be regenerated exactly.

## Use in step 3

The dynamical models (ECMWF, ECCC, HMC, KMA) provide only week-3 weekly values and anomalies, without daily values. Event and exceedance-day labels need daily values, so they cannot be compared with the models; verify predictions of them against observations only. The script prints a note when your label cannot enter the comparison.

| Label (`TARGET`, `TIME_SCALE`) | Step 3 multimodel comparison |
|---|---|
| `total`, `anomaly`, weekly (`week_start` `Mon` or `Thu`) | Yes, after conversion in step 2 (undo `POST` scaling first) |
| `exceedance` with `rule='mean'` | Not directly; the closest model quantity is the weekly departure `{var}_e` |
| `exceedance` with `rule='days'`, `event` (all metrics) | No: verification against observations only |
| Any label with `TIME_SCALE='monthly'` or `week_start='daily'` | No: verification against observations only |

## Reference period

The climatology and thresholds in `DATA/EXTREMES` use a **fixed reference period** (1991–2020; GLORYS12V1 1993–2020). They cannot be regenerated with another period from this repository.

- `TARGET='event'` and `REFERENCE` `doy` always use that fixed period.
- `REFERENCE` `woy` / `all` recompute a reference from the weekly or monthly values of the years you choose. This is an approximation and is not identical to the daily-threshold definition of the extreme files.
- A model trained on labels of one reference period and evaluated against OBS / dynamical models of another is only approximately consistent. See [`DATA/README.md`](../../DATA/README.md#baseline-periods-and-limitations).

## Notes

- Weekly anchors (`Mon` 2025-01-06, `Thu` 2025-01-02) match the OBS and model weekly files of step 3, so labels and evaluation use identical weeks.
- With `daily`, consecutive samples overlap by 6 days and the calendar has 365 steps. The `woy` pooling then spans ±14 steps (the same ±2 weeks).
- Weekly values need at least 4 valid days out of 7; monthly values at least 80 % of the days. Sums (`tp`) are not scaled up for missing days.
- Binary labels are never rescaled.
