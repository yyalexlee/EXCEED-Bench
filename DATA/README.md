# DATA

Downloaded input data for EXCEED-Bench. The code only reads from this folder; all results go to [`OUTPUTS/`](../OUTPUTS/README.md). Data files are not included in this repository; download them from Zenodo (see below).

```
DATA/
├── EXTREMES/   step 1: daily reference data and detected extremes
├── OBS/        steps 2 and 3: Observations for evaluation (step 3); default climatology, SST land mask, and checks for model conversion (step 2)
├── MODELS/     step 3: dynamical-model forecasts
└── MASK/       step 3 (optional): evaluation-region mask
```

## What to download

| I want to... | Archives |
|---|---|
| Convert and compare my model | `OBS`, `MODELS` |
| Compare dynamical models only | `OBS`, `MODELS` |
| Make labels, 1.5° grid | `EXTREMES_EA1.5` |
| Make labels, 0.5° grid | `EXTREMES_EA0.5_*` for your variable and source |

By default, `make_labels.py` creates SST labels from OISST on the 0.5° grid, which requires `EXTREMES_EA0.5_SST`. For other data, edit `CONFIG` at the top of the script.

## Download

Data are on Zenodo: [10.5281/zenodo.24461823](https://doi.org/10.5281/zenodo.24461823).

```bash
# from the repository root
REC=24461823              # Zenodo record of version 1
FILES="OBS MODELS"        # add other archives if needed

for f in $FILES; do
  wget -c "https://zenodo.org/records/$REC/files/$f.zip?download=1" -O DATA/$f.zip
done

md5sum DATA/*.zip         # compare with the table below (macOS: md5)

for f in $FILES; do
  unzip -q DATA/$f.zip -d DATA
done
```

You can also download from the Zenodo page in a browser, or with `zenodo_get` (`pip install zenodo-get`, then `zenodo_get 10.5281/zenodo.24461823 -o DATA/`). If the download is blocked on your network, download elsewhere and copy the files over. Files must sit directly in their folder (e.g. `DATA/OBS/OBS_sst_Thu_2025_EA_b1993-2016.nc`, not in `DATA/OBS/OBS/`).

`EXAMPLE_INPUT.zip` is the only archive that goes elsewhere: unzip it in `CODES/2_model_conversion/`.

## Folder contents

| Archive | Content | Size | MD5 |
|---|---|---|---|
| `OBS.zip` | Observation files for evaluation | 51.3 MB | `158f1827dc86dfc05a7807cd41e83334` |
| `MODELS.zip` | ECMWF, ECCC, HMC, KMA forecasts | 229.3 MB | `82681cf3deec757670afe62a357dcc9f` |
| `EXTREMES_EA1.5.zip` | 1.5° grid, all variables and sources | 689.6 MB | `2c93c57b4e451b9e84d02c839469ace8` |
| `EXTREMES_EA0.5_SST.zip` | 0.5° grid, `sst` (OISST, GLORYS12V1) | 1365.4 MB | `f4c4c343d24c4ad7dbb3e0a0fbae3a26` |
| `EXTREMES_EA0.5_MAXT2M.zip` | 0.5° grid, `maxt2m` (ERA5) | 1481.9 MB | `217e7a1958edcfe3db1aa2ac7312ef54` |
| `EXTREMES_EA0.5_TP_ERA5.zip` | 0.5° grid, `tp` (ERA5) | 1480.3 MB | `b2ecca5e91f4083465a52e667b37cd01` |
| `EXTREMES_EA0.5_TP_MSWEP.zip` | 0.5° grid, `tp` (MSWEP) | 787.3 MB | `b1a19b88dc4d346e7a901a6582bda922` |
| `MASK.zip` (optional) | Evaluation-region mask | 1.7 kB | `36425e897ec51e46e5530df91367eed8` |
| `EXAMPLE_INPUT.zip` (optional) | Example model file for step 2 | 39.8 MB | `3f21035f308506b0a3eefe7b500c1330` |
| `EXTREMES_EVENTS_EA1.5.zip` (optional) | Per-event tables (csv), 1.5° grid; not read by the code | 153.6 MB | `a49b1f1c8a5e4c5ea203c4168a223d8f` |
| `EXTREMES_EVENTS_EA0.5.zip` (optional) | Per-event tables (csv), 0.5° grid; not read by the code | 1275.0 MB | `35b586abfcf7f72c116cf29644ada707` |


### EXTREMES

> Input of [step 1](../CODES/1_label_generation/README.md), on the 1.5° (`EA1.5`, 19 × 19) and 0.5° (`EA0.5`, 55 × 55) grids.

| Extreme (`HD`) | Variable | Source and period | Event criteria |
|---|---|---|---|
| `MHW` | `sst` (degC) | **OISST** 1982–2025, GLORYS12V1 1993–2025 | `D5G2`, `D3G5` |
| `AHT` | `maxt2m` (K), daily maximum 2-m temperature | **ERA5** 1940–2025 | `D5G2`, `D3G5` |
| `HR` | `tp` (mm/day) | **MSWEP** 1980–2025, ERA5 1940–2025 | `D1G3`, `D3G3` |

**Bold** = ground truth used in step 3; the others are alternative sources for labels. Precipitation is `tp` here and `prec` in `OBS` and `MODELS`.

| File | Content |
|---|---|
| `Daily.{VAR}.{SRC}.{y0}-{y1}.{GRID}.nc` | Daily values, climatology `clim`, and percentile thresholds `thresh{p}` (`sst`, `maxt2m`: 5, 10, 90, 95; `tp`: 90, 95) |
| `{HD}.EventMetric.{SRC}.{y0}-{y1}.{GRID}.{rolling7d\|monthly}.nc` | Event metrics `Ev{Days\|ImF\|IntMx\|Onset\|DurMx}{p}_D{d}G{g}` per 7-day window (day t covers t to t+6) or calendar month; read when `TARGET='event'` |
| `{HD}.EventMetric.{SRC}.{y0}-{y1}.{GRID}.daily.nc` | Daily event flag `EvFlag{p}_D{d}G{g}` and duration of the ongoing event `EvDur{p}_D{d}G{g}`; not read by the code |
| `{HD}.Event.{SRC}.{y0}-{y1}.{GRID}.csv` | One row per event: start, peak and end dates, duration, intensities, category; from `EXTREMES_EVENTS_*`, not read by the code |

### OBS

> Input of steps 2 and 3.

| File | Content |
|---|---|
| `OBS_{var}_{Thu\|Mon}_{year}_EA_b{period}.nc` | Observations with climatology and thresholds for baseline `{period}`; also the default climatology source for converted AI models |

### MODELS

> Input of step 3, in the standard format. Your own converted model is written to `OUTPUTS/converted/` by [step 2](../CODES/2_model_conversion/README.md).

| File | Content |
|---|---|
| `{MODEL}_{var}_W3_{year}_EA.nc` | Week-3 forecasts for 2025. `MODEL`: `ECMWF`, `ECCC`, `HMC`, `KMA` (GloSea6); `var`: `sst`, `maxt2m`, `prec` |

`HMC_sst_W3_2025_EA.nc` is included but not scored, because HMC has no coupled ocean model.

#### Reforecast baselines

Each model's climatology (`clm`) and 5/10/90/95th percentile thresholds (`thr`) come from its own reforecasts.

| Model | Reforecast period |
|---|---|
| ECMWF | 2005–2024 |
| ECCC | 2001–2020 |
| HMC | 1991–2020 |
| KMA (GloSea6) | 1993–2016 |

### MASK

> Optional input of step 3: a 2-D evaluation mask (`.nc`, `.npz` or `.npy`). A `.npy` mask also needs a netCDF file that defines its grid. See section 4 of `config.py`.

## Baseline periods and limitations

- **Forecasts:** Only week 3 (days 15–21) is provided. Weeks start on Thursday (ECMWF, ECCC, HMC) or Monday (KMA).
- **Labels:** The reference period is fixed at 1991–2020 (GLORYS12V1: 1993–2020) and cannot be changed (see [step 1](../CODES/1_label_generation/README.md#reference-period)).
- **AI models:** Step 3 reads the model's baseline from `climatology_source` and uses the `OBS` file for that period, or the nearest one with a warning.
- **Manual setting:** To set a period per variable, or when no AI model is used, set `MAIN_OBS_BASELINE_PERIOD_BY_VAR` / `CLIM_PERIOD_BY_VAR` in `config.py`.
- **Comparison:** Baselines can differ between models (see [Reforecast baselines](#reforecast-baselines)), so scores are approximate in this respect. Step 3 shows the periods used and reports the baseline sensitivity.

## License and attribution

The data are released under **CC BY-NC 4.0** (non-commercial; attribution required).

- **Source licenses:** The record includes material derived from MSWEP (CC BY-NC 4.0). Dynamical-model forecasts from the S2S database (ECMWF, ECCC, KMA, HMCR) were originally released under CC BY 4.0.
- **Please acknowledge:** S2S and the data providers; ERA5, OISST and MSWEP as listed on the Zenodo record; and "Generated using E.U. Copernicus Marine Service Information" (GLORYS12V1, [doi:10.48670/moi-00021](https://doi.org/10.48670/moi-00021)).
- **Changes to the original data:** weekly averaging, regridding to 1.5°, subsetting, climatology/threshold computation, event detection, format conversion.
