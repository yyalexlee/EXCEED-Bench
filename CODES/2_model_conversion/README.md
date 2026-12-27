# 2 · Model conversion

`convert_model.py` converts the 2025 weekly forecasts of **any** model into the **standard file** that step 3 reads, then validates it. The standard file has the same structure as the ECMWF / ECCC / HMC / KMA files.

## Requirements

- **Week 3 only:** days 15–21 after initialization (the target week starts 14 days after the initialization date). Other lead weeks cannot be compared in step 3. The converter warns if your lead is not 14 days.
- **Year 2025**, with weeks starting on **Thursday** (compared with ECMWF, ECCC, HMC) or **Monday** (compared with KMA).
- **Input:** netCDF, GRIB (needs `cfgrib`), or Zarr. Other formats (CSV, `.npy`) must first be saved as netCDF.

An example input is in `EXAMPLE_INPUT.zip` (unzip it into this folder).

## Usage

```bash
# interactive: infers settings from the file and asks only about uncertain items
python CODES/2_model_conversion/convert_model.py --model MYMODEL

# non-interactive: re-run with saved answers
python CODES/2_model_conversion/convert_model.py --model MYMODEL --config my.json

# validate a file only
python CODES/2_model_conversion/convert_model.py --validate FILE.nc
```

- **`--model NAME`** is required for a conversion. It sets the output file `OUTPUTS/converted/{NAME}_{var}_W3_2025_EA.nc`, and you pass the same name to step 3. Use letters, digits, `_`, `-` and `.` only.
- **One variable per run:** run the converter once each for `sst`, `maxt2m` and `prec`.
- **Validation** runs automatically after conversion. Use `--validate` for files made elsewhere.
- **Saved answers** are written to a `.config.json` next to the output. See [`input/convert_config.native_daily.json`](input/convert_config.native_daily.json).
- **`--day-suffix`** adds `_MON` to the file name of Monday-based models, for a model issued on both weekdays.

## What the converter asks

It reads variable names, attributes and coordinate spacing, shows what it inferred, and asks only about uncertain items (the guess is the default answer):

- variable, and whether values are raw or anomalies (`value_kind`)
- time layout: one date axis, or init date + lead
- time step: weekly, daily, or sub-daily (mean / max / sum / accumulation)
- what the weekly date means (week start, middle or end) and the start weekday
- units, ensemble dimension, coordinate names, regridding, and an optional SST land mask

## Standard format v1

| Item | Specification |
|---|---|
| File name | `{MODEL}_{var}_W3_{YEAR}_EA.nc` (`..._EA_MON.nc` with `--day-suffix`) |
| `time` | First day of the target week: Mon models 2025-01-06.., Thu models 2025-01-02..; 7-day steps, 52 weeks |
| `number` | Ensemble member 0..M-1 (one member if deterministic) |
| `percentile` | `[5, 10, 90, 95]` (90 required) |
| `lat`, `lon` | 21–48°N, 114–141°E, 1.5° (19 × 19), ascending |
| `{var}` | (time, number, lat, lon) forecast value |
| `{var}_a` | (time, number, lat, lon) anomaly = `{var}` − `clm` |
| `{var}_e` | (time, percentile, number, lat, lon) departure = `{var}` − `thr`; positive = extreme |
| `clm` | (time, lat, lon) climatological mean |
| `thr` | (time, percentile, lat, lon) percentile threshold |
| `init_time` | (time) optional |
| Units | `sst`, `maxt2m`: K (weekly mean; `maxt2m` = weekly mean of daily maximum). `prec`: mm/week (7-day total, ≥ 0). `clm` and `thr` use the same unit as `{var}`. |
| Attributes | `spec_version`, `model`, `variable`, `week_start`, `value_kind`, `climatology_source`, `regrid_method`, `source_files` |

## Climatology (`clm`, `thr`)

| Case | Where `clm` / `thr` come from |
|---|---|
| Model has its own climatology in the input file (`clim_from = input`) | The file's `clm` / `thr` variables (e.g. `clm`, `clim`, `thr`, `thresh`). They need the same time and space layout as the data, and may have a percentile axis. They get the same processing as the data (weekly aggregation, units, cropping, regridding, SST land mask); an ensemble dimension is averaged. |
| Model has its own climatology in a separate file (`clim_file`) | The file as is. It must already be on the standard grid, weekly, and in standard units. |
| No climatology (typical for AI models) | The OBS baseline file `OBS_{var}_{Mon\|Thu}_{YEAR}_EA_b{period}.nc` in `OBS_DIR` (default `./DATA/OBS`). Default period: **1993–2016**. |

Default folders: `OBS_DIR = ./DATA/OBS`, `OUT_DIR = ./OUTPUTS/converted`.

For climatology from the input file, the converter asks for its baseline period (`clim_period`, e.g. `1993-2016`) and stores it in `climatology_source`.

**Baseline mismatch.** Each dynamical model uses its own reforecast period, so an AI model's baseline cannot always match. The converter picks the OBS baseline file closest to your model's training period, so a perfect match is not guaranteed. Step 3 reads `climatology_source`, uses the OBS file of that period (or the nearest one, with a warning), and reports the effect of different baselines.

**Regridded thresholds are approximate.** The percentile of a regridded field differs from the regridded percentile, most for precipitation. If exact thresholds matter, compute `thr` from forecasts already on the 1.5° grid.

## Regridding and checks

**Regridding** (when the source grid is not 1.5°):
- `bilinear`: NaN where less than 25 % of the weight is valid.
- `conservative`: area-weighted; NaN where coverage is below 50 %.

**Checks** (run after conversion and by `--validate`): required variables and dimensions, grid and time axes, percentile axis, finite values, value ranges, non-negative precipitation, and the relations `{var}_a = {var} − clm` and `{var}_e = {var} − thr`.

## Use in step 3

Step 3 reads the converted file from `OUTPUTS/converted/` (`CONVERTED_DIR`). Use the same model name:

```bash
python CODES/3_multimodel_comparison/multimodel_comparison.py --model NAME
```

## Example: converting a non-standard file

`input/AI_input_sst_daily_0.5deg_2025.nc` (optional download, see [`input/`](input/README.md)) is typical model output that is not in the standard format: 0.5° grid, daily dates for the whole year, ensemble members, the anomaly `sst_a`, and its own `clm` and 90th-percentile `thr` (1993–2016). The converter keeps the weeks that start on the chosen weekday and regrids to 1.5°.

Two saved answer files show the two climatology options:

| | A: climatology from the input file | B: climatology from the OBS baseline file |
|---|---|---|
| Config | `convert_config.native_daily_inputclim.json` | `convert_config.native_daily.json` |
| `clm` / `thr` | The file's own, processed like `sst_a` | OBS `b1993-2016`; the file's `clm` / `thr` are ignored |
| Percentiles | P90 only (use `PERCENTILE = 90` in step 3) | P5, P10, P90, P95 |

```bash
# A
python CODES/2_model_conversion/convert_model.py --model AI --config CODES/2_model_conversion/input/convert_config.native_daily_inputclim.json

# B
python CODES/2_model_conversion/convert_model.py --model AI --config CODES/2_model_conversion/input/convert_config.native_daily.json

# validate the converted file
python CODES/2_model_conversion/convert_model.py --validate OUTPUTS/converted/AI_sst_W3_2025_EA.nc
```

Both configs use: weekly data, date = week start, start weekday `Thu`, value kind `anomaly`, `bilinear` regridding. Without `--config`, the interactive run proposes A because the file has `clm` and `thr`.

**Input with metadata.** If the data (or the file) has the attributes `window_days = 7` (each value is already a 7-day mean) and `time_meaning = start | end`, the converter reads the time step and date meaning from them, even if dates are one day apart. You then only confirm the start weekday (default `Thu`) and the lead. The example file has both attributes.

## Self-test

[`tests/check_convert_roundtrip.py`](tests/check_convert_roundtrip.py) compares a converted file with its original (`{var}_a`, `{var}_e` at P90, `clm`, `thr`, and the time / lat / lon axes), handling the K / °C offset:

```bash
python CODES/2_model_conversion/tests/check_convert_roundtrip.py ORIG.nc CONVERTED.nc --var sst --tol 1e-3
```
