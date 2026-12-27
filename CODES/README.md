# CODES

Source code for the three EXCEED-Bench steps. Each folder has its own README with inputs, options, and outputs. For the overview and data download, see the [main README](../README.md) and [`DATA/README.md`](../DATA/README.md).

## Steps

| Step | Folder | Purpose | Reads | Writes |
|---|---|---|---|---|
| 1 (for training only) | [`1_label_generation`](1_label_generation/README.md) | Build weekly/monthly training labels | `DATA/EXTREMES` | `OUTPUTS/labels/LABEL_*.nc` |
| 2 | [`2_model_conversion`](2_model_conversion/README.md) | Convert your week-3 forecasts to the standard format and validate | your forecasts, `DATA/OBS` | `OUTPUTS/converted/<MODEL>_<var>_W3_<year>_EA.nc` |
| 3 | [`3_multimodel_comparison`](3_multimodel_comparison/README.md) | Score your model against the dynamical models; write figures and a PDF/PPTX report | `DATA/OBS`, `DATA/MODELS`, `OUTPUTS/converted` | `OUTPUTS/comparison_<year>/` |

Steps are independent: each step can be run on its own.

## Which steps to run

| I want to... | Run |
|---|---|
| Compare my model's 2025 forecasts with dynamical models | Steps 2 → 3 |
| Compare dynamical models only | Step 3 |
| Make training labels | Step 1 |

## Conventions

- `DATA/` is read-only. Every script writes to `OUTPUTS/`.
- Run scripts from the repository root. Default paths (`./DATA/...`, `./OUTPUTS/...`) are relative to the repository.
- Settings are in a `CONFIG` block at the top of each script, or in `config.py` for step 3.
- Scripts are plain Python, split into `# %%` cells for interactive use.
