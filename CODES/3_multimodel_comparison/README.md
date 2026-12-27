# 3 · Multimodel comparison

`multimodel_comparison.py` evaluates the weekly ensemble forecasts of one AI/ML model against ECMWF, ECCC, HMC and KMA for 2025. Without an AI model, the dynamical models are compared with each other. It writes maps, time series, rankings, and a PDF/PPTX report.

All settings are in [`config.py`](config.py); the script itself does not need editing.

## Requirements

- **Week 3 only.** The benchmark data (OBS, ECMWF, ECCC, HMC, KMA) contain only the week-3 lead (days 15–21 after initialization). Your model must be a week-3 forecast (see [step 2](../2_model_conversion/README.md)).
- **Weekly values only.** The dynamical models provide weekly values (mean, or total for `prec`), anomalies, and departures from weekly percentile thresholds, but no daily values. Only models trained on step-1 labels with `TARGET='total'` or `'anomaly'` (`TIME_SCALE='weekly'`, `week_start` `Mon` or `Thu`) can be compared. Event labels, exceedance-day labels, and monthly labels can only be verified against observations (the `EventMetric` files in `DATA/EXTREMES`). A model trained on such labels can still enter this comparison if it also predicts the week-3 weekly anomaly; only that output is scored.
- **Reference.** One observation dataset per variable: ERA5 (`maxt2m`), OISST (`sst`), MSWEP (`prec`). Step-1 labels may use alternative sources (GLORYS for `sst`, ERA5 for precipitation), but this comparison always scores against these references.
- **HMC is not scored for `sst`.** It has no coupled ocean model, so its SST is not an ocean forecast (`EXCLUDE_MODELS_BY_VAR` in `multimodel_comparison.py`). HMC is scored for `maxt2m` and `prec`.

## Usage

```bash
# <MODEL> is the model name given in step 2
python CODES/3_multimodel_comparison/multimodel_comparison.py --model <MODEL>
python CODES/3_multimodel_comparison/multimodel_comparison.py --model <MODEL> --var prec
python CODES/3_multimodel_comparison/multimodel_comparison.py --nc path/to/file.nc --var sst
python CODES/3_multimodel_comparison/multimodel_comparison.py --no-ai
python CODES/3_multimodel_comparison/multimodel_comparison.py        # uses config.py only
```

| Option | Meaning |
|---|---|
| `--model NAME` | Model name from step 2; reads `OUTPUTS/converted/{NAME}_{var}_W3_2025_EA.nc` and turns the AI model on for every variable run. If the file is missing, the error lists the converted models found. |
| `--nc FILE` | Converted file to use, e.g. one made with `--day-suffix` (`_MON`) or stored elsewhere. Requires one variable: add `--var` if `RUN_VARIABLES` has several. |
| `--var VAR` | `sst`, `prec` or `maxt2m`. Without it, every variable in `RUN_VARIABLES` is run, each in its own process. |
| `--no-ai` | Compare ECMWF, ECCC, HMC and KMA only. |

Options override `config.py`. The settings you edit most are at the top of `config.py`:

- `RUN_VARIABLES` (default `['sst']`; add `prec` / `maxt2m` only after downloading their OBS and MODELS files)
- `AI_MODEL_LABEL`, `AI_MODEL_NC_PATH` (blank = `OUTPUTS/converted/{AI_MODEL_LABEL}_{var}_W3_2025_EA.nc`), `TARGET_YEAR`
- `USE_AI_MODEL_BY_VAR` (default: `sst` True, `prec` and `maxt2m` False; ignored when `--model`, `--nc` or `--no-ai` is given)

Do not change `LEAD_WEEK` (3). From a notebook, call `run_comparison_pipeline()`; `config.py` is re-read on every run.

## Input

Defaults: `OBS_DIR = ./DATA/OBS`, `MODEL_DIR = ./DATA/MODELS`, `CONVERTED_DIR = ./OUTPUTS/converted`.

| File | Content |
|---|---|
| `{MODEL}_{var}_W3_{year}_EA.nc` | ECMWF, ECCC, HMC, KMA (in `MODEL_DIR`) and your model (in `CONVERTED_DIR`, from [step 2](../2_model_conversion/README.md)), all in standard format. A model with no file is skipped. |
| `OBS_{var}_W3_{year}_EA_{THU\|MON}.nc` | Observations per initialization-weekday group: `{var}_a`, `{var}_e`, `clm`, `thr90`, `clim_std`; optional `clim_sample` or `clim_q` (empirical climatology) and `ext_*` (extremes versus climatology) |
| `OBS_{var}_{Thu\|Mon}_{year}_EA_b{period}.nc` | Optional OBS rebuilt with another baseline period (main OBS choice, baseline sensitivity) |

Trend maps read the variables `trend` and `trend_p` from the model and OBS files. A file without them (e.g. ECCC, or a converted AI file) is left blank in the trend figures.

**Initialization-weekday groups.** `MODEL_INIT_DAY` sets each model's group: KMA on Monday, the others (including the AI model) on Thursday. A model whose weeks start on Monday must be listed as `'MON'`. Each group is scored against its own OBS file, then groups are combined by matching weeks to the nearest start date (within `CROSS_GROUP_MATCH_TOLERANCE_DAYS`). All models must be on the same grid.

## Baseline periods

The dynamical models use their own reforecast periods, while an AI model's baseline is set by its training period and the closest available OBS baseline file; the two do not match exactly. Scores that depend on the climatology (anomaly, ACC, CRPSS, BSS, extremes) are therefore comparable only up to this difference. The periods are shown on the report cover, and the baseline-sensitivity analysis shows the effect on metrics and rankings.

| System | Baseline period |
|---|---|
| OBS and AI (default) | 1991–2020 for `maxt2m` and `prec`; 1993–2016 for `sst` |
| KMA | 1993–2016 |
| ECCC | 2001–2020 |
| ECMWF | 2005–2024 |
| HMC | 1991–2020 |

With an AI model, the comparison follows that model's baseline: it is read from the `climatology_source` attribute of the converted file, and the OBS file of the same period becomes the main OBS. If no OBS file exists for that period, the nearest one is used and a warning is printed. To fix the period yourself, set `MAIN_OBS_BASELINE_PERIOD_BY_VAR` (e.g. `{'sst': '1993-2016'}`; `None` = the original OBS files). Without an AI model, or if the file carries no period, the periods above (`CLIM_PERIOD_DEFAULT`, `CLIM_PERIOD_BY_VAR`) apply. The periods actually used are printed in the log and shown on the report cover.

## Configuration

| Section of `config.py` | Main settings |
|---|---|
| 1 · Main options | `RUN_VARIABLES`, `TARGET_YEAR`, `LEAD_WEEK`, `USE_AI_MODEL_BY_VAR`, `MODELS`, `PERCENTILE`, `USE_EVAL_MASK`, `SAVE_DIR`, `MAKE_PPTX`, `RUN_GROUP_REPORT`, example point and week |
| 2 · Data paths | `OBS_DIR`, `MODEL_DIR`, `CONVERTED_DIR`, `OBS_NC_PATH_BY_INIT_DAY`, `MAIN_OBS_BASELINE_PERIOD_BY_VAR` |
| 3 · Evaluation | `FSS_N`, `FSS_MODE`, `BSS_FAIR`, `CRPS_FAIR`, `CRPSS_REF_BY_VAR`, `LAT_WEIGHTED`, `DOMAIN`, `N_WEEKS`, `MODEL_INIT_DAY` |
| 4 · Region mask | Optional evaluation mask (e.g. the cells used for training); cells outside become NaN for all systems. See [`DATA/README.md`](../../DATA/README.md#mask). |
| 5 · Baseline and trend | `RUN_BASELINE_SENSITIVITY` (needs at least two periods with OBS baseline files), `RUN_OBS_BASELINE_CHECK`, `RUN_TREND` |
| 6 · Derived | Labels, units, baseline periods per model, PNG resolution |

## Metrics

| Metric | Based on |
|---|---|
| RMSE, ACC | Ensemble-mean anomaly (ACC is uncentered) |
| CRPSS | Fair CRPS of the ensemble against a climatological reference: Gaussian N(0, `clim_std`) (default for `sst`, `maxt2m`) or the empirical OBS climatology `clim_sample` / `clim_q` (default for `prec`). Falls back to Gaussian, with a warning, if the OBS file has no sample. |
| BSS | Fair Brier score for the event "value beyond the percentile threshold", against the climatological event probability (0.10 for P90 / P10, 0.05 for P95 / P5) |
| CSI | Ensemble-mean event: hits / (hits + misses + false alarms) |
| FSS | Neighbourhood fractions skill score (`FSS_N = 3`); `prob` (default) uses the fraction of members beyond the threshold, `mean` the ensemble-mean event |

Also produced: rank histogram, spread versus RMSE, annual frequency and intensity maps of extreme weeks, trend maps and series, and baseline sensitivity.

**Upper and lower tail.** `PERCENTILE = 90` or `95` scores warm / wet extremes (value above the threshold). `5` or `10` scores cold extremes (value below it) for `sst` and `maxt2m` only, because dry weeks give precipitation a zero lower threshold. A converted AI file must contain the chosen percentile (the OBS baseline file in step 2 provides all four). For the lower tail, BSS, CSI, FSS, the extreme-week maps and the event-rate table count an event when the value falls below the threshold, and figure labels show `<P10` instead of `>P90`.

**Averaging.** Metrics are spatially averaged with cos(lat) weights (`LAT_WEIGHTED`). Summary metrics use the common grid valid in OBS and all models in all weeks, while maps keep each model's own grid. "Pooled" metrics treat all weeks and grid points as one sample. A common land–sea mask built from the dynamical models is applied to every system, because the AI model and OBS are interpolated over land by regridding. For `prec`, negative weekly totals are set to 0 and no trace threshold is applied.

## Evaluation weeks

A week with no data anywhere in the domain in any dataset is removed from every model and OBS, so all models are scored on the same weeks. In the other initialization-day group, the nearest week (within `CROSS_GROUP_MATCH_TOLERANCE_DAYS`) is removed as well. The log prints the result (`common evaluation weeks: 50/52 (excluded ...)`), and the week counts in figure titles and on the report cover are the scored weeks.

With the distributed data, ECCC has no data for 2025-01-02 and 2025-01-09 (all variables), and the MON OBS `maxt2m` file has none for 2025-12-29. So `sst` and `prec` are scored on 50 THU / 51 MON weeks, and `maxt2m` on 49 THU / 50 MON weeks.

## Output

Written to `SAVE_DIR` (default `./OUTPUTS/comparison_{year}`). File names start with `{year}_{VarLabel}_LW3_{AI model or DYN}_`, e.g. `2025_SST_LW3_AI_`.

| Item | Content |
|---|---|
| `ALL/` | Combined comparison of all models: PNG figures, `summary_dashboard.png`, `performance_comparison_report.pdf` (figures at 220 dpi, lowered only above `PDF_MAX_MB`, default 15 MB), optional `.pptx` (`MAKE_PPTX`), CSV tables |
| `ALL/obs_baseline_check/` | Diagnostic maps of the main OBS against the baseline-period OBS file (`RUN_OBS_BASELINE_CHECK`; not in the report) |
| `THU/`, `MON/` | Per-group folders; written only when `RUN_GROUP_REPORT = True` |

The report has two parts:
- **A · Climate context of the target year:** baseline periods and event rate, observed extremes against climatology, extreme statistics of the models, and trend.
- **B · Forecast performance:** performance table and radar, ranking, baseline sensitivity, weekly series and heatmap, skill maps, ensemble diagnostics, FSS against neighbourhood size, and point and week examples.
