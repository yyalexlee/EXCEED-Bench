# OUTPUTS

Everything the code writes; not tracked by git. Downloaded input data lives in [`DATA/`](../DATA/README.md).

```
OUTPUTS/
├── labels/                  step 1: LABEL_*.nc training labels
├── converted/               step 2: <MODEL>_<var>_W3_<year>_EA.nc, your model in standard format
└── comparison_{year}/       step 3
    └── ALL/                 figures (PNG), summary_dashboard.png, performance_comparison_report.pdf, optional .pptx, CSV tables
```
Per-weekday folders (`THU/`, `MON/`) appear inside `comparison_{year}/` only when `RUN_GROUP_REPORT = True`. Step 3 reads `converted/` together with `DATA/OBS` and `DATA/MODELS`.
