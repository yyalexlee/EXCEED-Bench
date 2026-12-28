# EXCEED-Bench
***EX***treme ***C***limate ***E***stimation & ***E***valuation ***D***ataset and ***Bench***mark over East Asia

- **Version:** 1.0

A benchmark for data-driven forecasting of weekly climate extremes over East Asia.
It provides ready-to-use datasets and tools to **train** (labels), **standardize** (model conversion), and **evaluate** (comparison with operational models) your own ML/AI model.

## What you get

| Resource | Contents |
|---|---|
| Data (Zenodo) | Reference observations, detected extremes, and week-3 forecasts from ECMWF, ECCC, HMC and KMA for 2025, all in a common format<br>DOI: [10.5281/zenodo.24461823](https://doi.org/10.5281/zenodo.24461823) (Version 1) |
| Code (this repo) | Label generation, model-output conversion, and multi-model verification with an automatic PDF/PPTX report |

## Targets

| Extreme | Variable | Reference (ground truth) |
|---|---|---|
| Anomalous High Temperature (AHT) | `maxt2m` | ERA5 |
| Heavy Rainfall (HR) | `prec` | MSWEP |
| Marine Heat Wave (MHW) | `sst` | OISST |

Domain: East Asia, 21–48°N, 114–141°E (1.5° grid, 19 × 19 points; 0.5° available for labels).

## Evaluation scope

- Lead time: **week 3 only** (days 15–21). Other lead weeks are not supported.
- Period: year 2025.
- Weekly values start on Thursday (ECMWF, ECCC, HMC) or Monday (KMA). Your model can use either.

## Choose your path

| I want to... | Run | Data needed |
|---|---|---|
| Compare my model's 2025 forecasts with dynamical models | Steps 2 → 3 | `OBS`, `MODELS` |
| Make training labels with the default settings (`sst`, OISST, 0.5°) | Step 1 | `EXTREMES_EA0.5_SST` |
| Make training labels with other settings (variable, threshold, event criterion, grid) | Step 1 | `EXTREMES_EA1.5` or `EXTREMES_EA0.5_*` |
| Compare dynamical models only | Step 3 | `OBS`, `MODELS` |

## Workflow

![EXCEED-Bench workflow](docs/figures/workflow.png)

| Step | Folder | Purpose |
|---|---|---|
| 1. Labels (for training only) | [`CODES/1_label_generation`](CODES/1_label_generation) | Build weekly/monthly training labels from reference data |
| 2. Convert | [`CODES/2_model_conversion`](CODES/2_model_conversion) | Convert your forecasts to the standard format and validate |
| 3. Compare | [`CODES/3_multimodel_comparison`](CODES/3_multimodel_comparison) | Score against dynamical models; write figures and report |

> [!NOTE]
> [`DATA`](DATA) holds downloaded inputs (read-only). [`OUTPUTS`](OUTPUTS) holds everything the code writes.<br>
> **Each folder's README documents its inputs, options, and outputs.**

## Quick start
```bash
conda env create -f environment.yml && conda activate exceed-bench

# 0. Download data from Zenodo into DATA/ (see DATA/README.md)

# 1. (For training only) Generate labels; edit CONFIG at the top of the script first
python CODES/1_label_generation/make_labels.py

# 2. Convert and validate your model's 2025 week-3 forecasts
python CODES/2_model_conversion/convert_model.py --model <MODEL>
python CODES/2_model_conversion/convert_model.py --validate OUTPUTS/converted/<MODEL>_<var>_W3_2025_EA.nc

# 3. Compare with the dynamical models
python CODES/3_multimodel_comparison/multimodel_comparison.py --model <MODEL>
```

A notebook version is in `notebooks/quickstart.ipynb`.

## Data

Hosted on **Zenodo** (v1: [10.5281/zenodo.24461823](https://doi.org/10.5281/zenodo.24461823)). Archive list, checksums, and download commands are in [`DATA/README.md`](DATA/README.md).

## Limitations

Labels follow the fixed reference period of the extreme files (1991–2020), while each dynamical model takes its climatology and thresholds from its own reforecasts. An AI model is matched to the closest available OBS baseline, not an identical one, so scores and rankings are approximate with respect to the reference period. See [`DATA/README.md`](DATA/README.md#baseline-periods-and-limitations).

## Related work

Extends [EastAsiaClimateExtremes](https://github.com/yyalexlee/EastAsiaClimateExtremes) (Kim, Lee & Chung, 2026, [arXiv:2609.08241](https://doi.org/10.48550/arXiv.2609.08241); [its data](https://doi.org/10.5281/zenodo.22139821)), which is not needed to run EXCEED-Bench.

## Citation and license
- **Data** (Zenodo): CC BY-NC 4.0, see [`DATA/README.md`](DATA/README.md) for the sources and the required attribution.
- **Code** (this repository): [MIT](LICENSE). The MIT license covers the code only; the data downloaded from Zenodo stay under CC BY-NC 4.0.
- **Citation**: Lee, Yun-Young, Miae Kim and Uran Chung, EXCEED-Bench: Extreme Climate Estimation & Evaluation Dataset and Benchmark over East Asia,
  version 1.0, Zenodo, https://doi.org/10.5281/zenodo.24461820, 2026. Please also acknowledge S2S and the original data providers.
  GitHub shows the same citation under "Cite this repository" ([`CITATION.cff`](CITATION.cff)).
