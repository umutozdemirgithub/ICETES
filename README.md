# ICETES Research Dashboard (v2.1)

ICETES is an end-to-end research dashboard for **hourly solar PV power forecasting** with:
- **Time-series aware** cross-validation (TimeSeriesSplit)
- Multi-model comparison: **LightGBM / XGBoost / HistGradientBoosting**
- Meta-heuristic hyperparameter optimization: **PSO / GA / ABC** (plus **None** baseline)
- Standard regression metrics: **MAE / RMSE / R²**
- Visual analytics (4+ plots) and fold-stability diagnostics
- Explainable AI: **SHAP** (summary, bar, decision plot, and a single-sample force plot)
- Exportable artifacts for papers (CSV, JSON, PNG figures)

## Quick start

```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

> **Windows note:** this project pins `numpy<2.0` to avoid binary-compatibility issues with some compiled wheels.

## Inputs
In the sidebar you can:
- Upload CSV/TXT/XLSX/MAT files
- Select delimiter (for CSV/TXT)
- Choose:
  - Target column(s) (Y)
  - Feature columns (X)
  - Optional datetime column (used for sorting + cyclical time features)

## Experiment settings
- CV folds (recommended: 3)
- TimeSeriesSplit toggle (recommended for temporal data)
- Optimizer iterations
- Seed
- Models and optimizers to evaluate
- SHAP background/sample size

## Outputs

After running an experiment, the app shows:


**best_params.json (schema):** each key is `MODEL__OPTIMIZER` and maps to a report object:
- `nested_cv`: bool
- `selected_params`: dict (final params used for reporting)
- `selected_outer_fold`: int (only if nested_cv)
- `params_per_outer_fold`: list[dict] (only if nested_cv)
### 📈 Visual Analytics (with supporting tables)
- Target time-series plot
- SSRD vs target scatter (if SSRD exists)
- Correlation heatmap (features + target)
- Runtime vs RMSE scatter
- A supporting table with descriptive statistics and top correlations

### 🧩 Fold Stability (with supporting tables)
- RMSE boxplot across folds (per method)
- Mean±Std RMSE bar chart
- Fold RMSE heatmap
- Optimizer convergence curves
- Supporting tables: per-fold metrics and stability summary CSV

### 🧠 Explainable AI (SHAP) (with supporting tables)
- SHAP summary plot
- SHAP bar plot
- SHAP decision plot
- SHAP force plot (single sample)
- Supporting table: `shap_importance.csv`

### Files written to disk
All artifacts are written to the output directory (default: `icetes_outputs/`):
- `metrics.csv`
- `best_params.json`
- `fold_stability_summary.csv`
- `shap_importance.csv` (if SHAP enabled)
- `figures/*.png` (visual analytics, fold stability, convergence, SHAP)

## Paper integration
Use `metrics.csv` for the main comparison table. Figures under `figures/` can be included directly in an IEEE LaTeX paper using `\includegraphics`.

## v4 Notes
- Time Axis selector now auto-detects datetime-like columns from CSV (string dates are parsed and become selectable).
- `--nested_cv` is supported (inner-loop tuning, outer-loop evaluation) for methodology-safe reporting.
- Metrics are standardized for the Streamlit UI: `MAE/RMSE/R2` columns are always present.

## UI Automation
- The app auto-detects CSV delimiter and datetime columns.
- Sidebar inputs for Delimiter / Time Axis / Datetime format are removed; the detected values are shown as an info message.

## Locked mode
- The Streamlit app enforces `TimeSeriesSplit` and `nested_cv` for leakage-safe time-series evaluation.

## Strict locked mode
- Requires a valid datetime Time Axis (the app will stop if none is detected).
- Automatically sorts the dataset by the detected time axis before running experiments.
- Enforces TimeSeriesSplit + nested CV for leakage-safe reporting.
