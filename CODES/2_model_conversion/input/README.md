# input
Optional example input for step 2 (model conversion): a typical model output that is **not** yet in the standard format.

| File | Description |
|---|---|
| `AI_input_sst_daily_0.5deg_2025.nc` | (attributes `window_days=7`, `time_meaning=start`) forecast anomaly `sst_a` of an AI model: native 0.5° grid, one value per day of 2025 (each date holds the 7-day forecast that starts on it), 10 ensemble members; with the model's climatology `clm` and 90th-percentile threshold `thr` (1993-2016, degC) on the same grid and dates. From `EXAMPLE_INPUT.zip` on Zenodo (`cd CODES/2_model_conversion && unzip -o EXAMPLE_INPUT.zip`), not tracked by git |
| `convert_config.native_daily_inputclim.json` | saved answers for `convert_model.py --config`: weekly interval, date = start, week start Thu, anomaly, bilinear regrid, climatology `clm` / `thr` **from the input file** (processed like `sst_a`; P90 only) |
| `convert_config.native_daily.json` | the same, but climatology from the **OBS baseline file** `b1993-2016` (P5, P10, P90, P95) |

```bash
python CODES/2_model_conversion/convert_model.py --model AI --config CODES/2_model_conversion/input/convert_config.native_daily_inputclim.json
python CODES/2_model_conversion/convert_model.py --model AI --config CODES/2_model_conversion/input/convert_config.native_daily.json
```
Both need `DATA/OBS/OBS_sst_Thu_2025_EA_b1993-2016.nc` (SST land mask and checks; the second also takes `clm` / `thr` from it). See [step 2](../README.md#example-converting-a-non-standard-file).
