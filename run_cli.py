#!/usr/bin/env python3
"""ICETES CLI runner (final, API-consistent)

This CLI is intentionally thin: it delegates all core work to `icetes_engine.py`
and then exports a LaTeX table for convenient paper integration.

Outputs (under --out):
- metrics.csv
- metrics_ensemble_comparison.csv
- best_params.json
- fold_metrics.jsonl
- figures/ (time-series + diagnostics + fold stability + convergence)
- shap/<method_key>/figures/ (if SHAP is enabled and available)
- metrics_table.tex (IEEE-style table)

Example:
  python run_cli.py --data solar_dataset_final_04252025.csv --target POWER --date_col Date \
    --features TCWL TCIW SP HUM TCC U V TEMP SSRD STRD TSR TP \
    --models LightGBM XGBoost HistGB --optimizers None PSO GA ABC \
    --folds 3 --iters 15 --nested_cv --shap_rows 300 --out icetes_outputs
"""

import argparse
from pathlib import Path
import icetes_engine as eng


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV/XLSX/MAT dataset.")
    ap.add_argument("--target", required=True, help="Target column name (Y).")
    ap.add_argument("--features", nargs="+", required=True, help="Feature column names (X).")
    ap.add_argument("--date_col", default=None, help="Datetime column for time-series ordering (optional).")

    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--time_series_cv", action="store_true", default=True,
                    help="Use TimeSeriesSplit (default: True).")
    ap.add_argument("--no_time_series_cv", action="store_true", default=False,
                    help="Disable TimeSeriesSplit and use shuffled KFold instead.")
    ap.add_argument("--nested_cv", action="store_true", default=False)

    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--models", nargs="+", default=["LightGBM", "XGBoost", "HistGB"])
    ap.add_argument("--optimizers", nargs="+", default=["None", "PSO", "GA", "ABC"])

    ap.add_argument("--compute_shap", action="store_true", default=False)
    ap.add_argument("--shap_rows", type=int, default=300)

    ap.add_argument("--out", default="icetes_outputs")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = eng.run_experiment_from_path(
        data_path=args.data,
        target=args.target,
        features=args.features,
        date_col=args.date_col,
        folds=int(args.folds),
        time_series_cv=bool(args.time_series_cv) and (not bool(args.no_time_series_cv)),
        nested_cv=bool(args.nested_cv),
        iters=int(args.iters),
        seed=int(args.seed),
        models_selected=args.models,
        optimizers_selected=args.optimizers,
        with_shap=bool(args.compute_shap),
        shap_rows=int(args.shap_rows),
        out_dir=str(out_dir),
    )

    # Export IEEE-style LaTeX table
    tex_path = out_dir / "metrics_table.tex"
    eng.export_latex_table(res["metrics_df"], str(tex_path))

    print("Done. Outputs in:", out_dir.resolve())


if __name__ == "__main__":
    main()
