import os
import time
import math
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

# Optional model libs
try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

from sklearn.ensemble import HistGradientBoostingRegressor

# Optional SHAP
try:
    import shap  # noqa: F401
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False


# -----------------------------
# Param space primitives
# -----------------------------
@dataclass
class ParamSpec:
    kind: str  # "int", "float", "logfloat", "cat"
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[List[Any]] = None


def INT(low: int, high: int) -> ParamSpec:
    return ParamSpec(kind="int", low=float(low), high=float(high))


def FLOAT(low: float, high: float) -> ParamSpec:
    return ParamSpec(kind="float", low=float(low), high=float(high))


def LOGFLOAT(low: float, high: float) -> ParamSpec:
    return ParamSpec(kind="logfloat", low=float(low), high=float(high))


def CAT(choices: List[Any]) -> ParamSpec:
    return ParamSpec(kind="cat", choices=list(choices))


def sample_param(spec: ParamSpec, rng: np.random.Generator):
    if spec.kind == "int":
        return int(rng.integers(int(spec.low), int(spec.high) + 1))
    if spec.kind == "float":
        return float(rng.uniform(spec.low, spec.high))
    if spec.kind == "logfloat":
        lo, hi = math.log(spec.low), math.log(spec.high)
        return float(math.exp(rng.uniform(lo, hi)))
    if spec.kind == "cat":
        return spec.choices[int(rng.integers(0, len(spec.choices)))]
    raise ValueError(f"Unknown spec kind: {spec.kind}")


def clamp_param(spec: ParamSpec, val):
    if spec.kind == "int":
        return int(max(int(spec.low), min(int(spec.high), int(round(val)))))
    if spec.kind in ("float", "logfloat"):
        return float(max(spec.low, min(spec.high, float(val))))
    if spec.kind == "cat":
        if isinstance(val, (int, np.integer)) and 0 <= int(val) < len(spec.choices):
            return spec.choices[int(val)]
        return val if val in spec.choices else spec.choices[0]
    return val


def encode(space: Dict[str, ParamSpec], params: Dict[str, Any]) -> np.ndarray:
    vec = []
    for k, s in space.items():
        v = params[k]
        if s.kind == "cat":
            vec.append(float(s.choices.index(v)))
        else:
            vec.append(float(v))
    return np.array(vec, dtype=float)


def decode(space: Dict[str, ParamSpec], vec: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    i = 0
    for k, s in space.items():
        v = vec[i]
        if s.kind == "cat":
            idx = int(round(v))
            idx = max(0, min(len(s.choices) - 1, idx))
            out[k] = s.choices[idx]
        else:
            out[k] = clamp_param(s, v)
        i += 1
    return out


# -----------------------------
# Preprocess / estimator helpers
# -----------------------------
def make_preprocess(feature_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
    ])
    return ColumnTransformer(
        transformers=[("num", num_pipe, feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model, preprocess: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])


# -----------------------------
# Metrics / eval
# -----------------------------
def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def eval_cv(pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, cv) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows = []
    for fold, (tr, te) in enumerate(cv.split(X)):
        est = clone(pipeline)
        est.fit(X.iloc[tr], y[tr])
        pred = est.predict(X.iloc[te])
        rows.append({"fold": fold, **_metrics(y[te], pred)})
    df = pd.DataFrame(rows)
    mean = {"mae": float(df["mae"].mean()), "rmse": float(df["rmse"].mean()), "r2": float(df["r2"].mean())}
    return df, mean


def eval_cv_with_oof(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    cv,
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """Evaluate via CV and return (fold_metrics_df, mean_metrics, oof_predictions).

    Notes
    -----
    - For TimeSeriesSplit, the earliest samples may never appear in a test split.
      Those positions will remain NaN in the returned OOF vector.
    """
    rows: List[Dict[str, Any]] = []
    oof = np.full(shape=(len(X),), fill_value=np.nan, dtype=float)

    for fold, (tr, te) in enumerate(cv.split(X)):
        est = clone(pipeline)
        est.fit(X.iloc[tr], y[tr])
        pred = est.predict(X.iloc[te])
        oof[te] = pred
        rows.append({"fold": fold, **_metrics(y[te], pred)})

    df = pd.DataFrame(rows)
    mean = {"mae": float(df["mae"].mean()), "rmse": float(df["rmse"].mean()), "r2": float(df["r2"].mean())}
    return df, mean, oof


# -----------------------------
# Objective
# -----------------------------
class Objective:
    """Inner-loop objective: minimize RMSE on a CV iterator."""
    def __init__(self, base_pipeline: Pipeline, space: Dict[str, ParamSpec], X: pd.DataFrame, y: np.ndarray, cv):
        self.base_pipeline = base_pipeline
        self.space = space
        self.X = X
        self.y = y
        self.cv = cv
        self.cache: Dict[str, Tuple[float, Dict[str, float]]] = {}

    def evaluate(self, params: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        key = json.dumps(params, sort_keys=True, default=str)
        if key in self.cache:
            return self.cache[key]
        pipe = clone(self.base_pipeline)
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
        _, mean = eval_cv(pipe, self.X, self.y, self.cv)
        score = mean["rmse"]
        self.cache[key] = (score, mean)
        return score, mean


# -----------------------------
# Metaheuristics
# -----------------------------
@dataclass
class OptResult:
    best_params: Dict[str, Any]
    best_score: float
    history: List[float]
    runtime_s: float


class BaseOptimizer:
    def __init__(self, space: Dict[str, ParamSpec], seed: int = 42):
        self.space = space
        self.rng = np.random.default_rng(seed)

    def random_params(self) -> Dict[str, Any]:
        return {k: sample_param(s, self.rng) for k, s in self.space.items()}


class PSOOptimizer(BaseOptimizer):
    def run(self, obj: Objective, iters: int = 40, n_particles: int = 18, w: float = 0.6, c1: float = 1.3, c2: float = 1.3) -> OptResult:
        t0 = time.time()
        dim = len(self.space)

        parts, vels, pbest, pbest_s = [], [], [], []
        for _ in range(n_particles):
            p = self.random_params()
            x = encode(self.space, p)
            v = self.rng.normal(0, 1, size=dim)
            s, _ = obj.evaluate(p)
            parts.append(x); vels.append(v)
            pbest.append(x.copy()); pbest_s.append(s)

        gbest_idx = int(np.argmin(pbest_s))
        gbest = pbest[gbest_idx].copy()
        gbest_s = float(pbest_s[gbest_idx])
        hist = [gbest_s]

        for _it in range(iters):
            for i in range(n_particles):
                r1 = self.rng.random(dim); r2 = self.rng.random(dim)
                vels[i] = w * vels[i] + c1 * r1 * (pbest[i] - parts[i]) + c2 * r2 * (gbest - parts[i])
                parts[i] = parts[i] + vels[i]
                p = decode(self.space, parts[i])
                parts[i] = encode(self.space, p)
                s, _ = obj.evaluate(p)
                if s < pbest_s[i]:
                    pbest[i] = parts[i].copy()
                    pbest_s[i] = s
                    if s < gbest_s:
                        gbest_s = s
                        gbest = parts[i].copy()
            hist.append(gbest_s)

        best_params = decode(self.space, gbest)
        return OptResult(best_params=best_params, best_score=float(gbest_s), history=hist, runtime_s=time.time() - t0)


class GAOptimizer(BaseOptimizer):
    def run(self, obj: Objective, iters: int = 40, pop: int = 24, mut_rate: float = 0.2, elite: int = 2) -> OptResult:
        t0 = time.time()
        P = [self.random_params() for _ in range(pop)]
        scores = [obj.evaluate(p)[0] for p in P]
        best_idx = int(np.argmin(scores))
        best = P[best_idx].copy()
        best_s = float(scores[best_idx])
        hist = [best_s]
        keys = list(self.space.keys())

        def tournament():
            a, b = int(self.rng.integers(0, pop)), int(self.rng.integers(0, pop))
            return P[a] if scores[a] < scores[b] else P[b]

        for _it in range(iters):
            order = np.argsort(scores)
            newP = [P[i] for i in order[:elite]]
            while len(newP) < pop:
                p1, p2 = tournament(), tournament()
                child: Dict[str, Any] = {}
                for k in keys:
                    child[k] = p1[k] if self.rng.random() < 0.5 else p2[k]
                    if self.rng.random() < mut_rate:
                        child[k] = sample_param(self.space[k], self.rng)
                newP.append(child)
            P = newP
            scores = [obj.evaluate(p)[0] for p in P]
            best_idx = int(np.argmin(scores))
            if scores[best_idx] < best_s:
                best = P[best_idx].copy()
                best_s = float(scores[best_idx])
            hist.append(best_s)

        return OptResult(best_params=best, best_score=float(best_s), history=hist, runtime_s=time.time() - t0)


class ABCOptimizer(BaseOptimizer):
    def run(self, obj: Objective, iters: int = 40, pop: int = 20, limit: int = 10) -> OptResult:
        t0 = time.time()
        keys = list(self.space.keys())
        foods = [self.random_params() for _ in range(pop)]
        scores = [obj.evaluate(p)[0] for p in foods]
        trials = [0] * pop
        best_idx = int(np.argmin(scores))
        best = foods[best_idx].copy()
        best_s = float(scores[best_idx])
        hist = [best_s]

        def neighbor(i: int) -> Dict[str, Any]:
            j = int(self.rng.integers(0, pop))
            while j == i:
                j = int(self.rng.integers(0, pop))
            a = foods[i].copy()
            b = foods[j]
            k = keys[int(self.rng.integers(0, len(keys)))]
            a[k] = b[k] if self.rng.random() < 0.5 else sample_param(self.space[k], self.rng)
            return a

        for _it in range(iters):
            for i in range(pop):
                cand = neighbor(i)
                s, _ = obj.evaluate(cand)
                if s < scores[i]:
                    foods[i] = cand; scores[i] = s; trials[i] = 0
                else:
                    trials[i] += 1

            fit = np.array([1.0 / (1e-9 + s) for s in scores])
            prob = fit / fit.sum()
            for _ in range(pop):
                i = int(self.rng.choice(np.arange(pop), p=prob))
                cand = neighbor(i)
                s, _ = obj.evaluate(cand)
                if s < scores[i]:
                    foods[i] = cand; scores[i] = s; trials[i] = 0
                else:
                    trials[i] += 1

            for i in range(pop):
                if trials[i] >= limit:
                    foods[i] = self.random_params()
                    scores[i] = obj.evaluate(foods[i])[0]
                    trials[i] = 0

            best_idx = int(np.argmin(scores))
            if scores[best_idx] < best_s:
                best = foods[best_idx].copy()
                best_s = float(scores[best_idx])
            hist.append(best_s)

        return OptResult(best_params=best, best_score=float(best_s), history=hist, runtime_s=time.time() - t0)


# -----------------------------
# Time features (optional)
# -----------------------------
def ensure_cyclical_time_features(df: pd.DataFrame, date_col: Optional[str], datetime_format: Optional[str]) -> pd.DataFrame:
    needed = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    if all(c in df.columns for c in needed):
        return df
    if not date_col or date_col not in df.columns:
        return df
    dt = pd.to_datetime(df[date_col], errors="coerce", format=datetime_format if datetime_format else None)
    if dt.isna().all():
        return df

    out = df.copy()
    out["_dt"] = dt
    out = out.dropna(subset=["_dt"]).sort_values("_dt").reset_index(drop=True)

    hour = out["_dt"].dt.hour.astype(float)
    doy = out["_dt"].dt.dayofyear.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)
    return out


# -----------------------------
# SHAP helper
# -----------------------------
def compute_shap(best_pipe: Pipeline, X: pd.DataFrame, out_dir: str, max_rows: int = 800, 
                 seed: int = 42, subdir: str = "") -> List[str]:
    if not _HAS_SHAP:
        return []

    import matplotlib.pyplot as plt
    import shap

    # === SUBDIR DESTEĞİ EKLENDİ ===
    if subdir:
        shap_out_dir = os.path.join(out_dir, "shap", subdir)
    else:
        shap_out_dir = out_dir
    os.makedirs(shap_out_dir, exist_ok=True)

    fig_dir = os.path.join(shap_out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    # =================================

    rng = np.random.default_rng(seed)
    n = len(X)
    k = int(min(max_rows, n))
    idx = rng.choice(n, size=k, replace=False)
    Xs = X.iloc[idx].copy()

    pre = best_pipe.named_steps["preprocess"]
    model = best_pipe.named_steps["model"]
    Xt = pre.transform(Xs)

    try:
        feature_names = list(pre.get_feature_names_out())
    except Exception:
        feature_names = list(X.columns)

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(Xt)
        base_value = explainer.expected_value
    except Exception:
        explainer = shap.Explainer(model, Xt)
        exp = explainer(Xt)
        shap_values = exp.values
        base_value = exp.base_values

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values)
    base_value_arr = np.asarray(base_value)

    # Dosyalar artık doğru klasöre gidiyor
    np.savez_compressed(
        os.path.join(shap_out_dir, "shap_values.npz"),
        shap_values=shap_values,
        base_values=base_value_arr,
        data=Xt,
        feature_names=np.array(feature_names, dtype=object),
        sample_index=idx,
    )

    files: List[str] = []

    plt.figure()
    shap.summary_plot(shap_values, Xt, feature_names=feature_names, show=False)
    p = os.path.join(fig_dir, "shap_summary.png")
    plt.tight_layout()
    plt.savefig(p, dpi=250)
    plt.close()
    files.append(p)

    plt.figure()
    shap.summary_plot(shap_values, Xt, feature_names=feature_names, plot_type="bar", show=False)
    p = os.path.join(fig_dir, "shap_bar.png")
    plt.tight_layout()
    plt.savefig(p, dpi=250)
    plt.close()
    files.append(p)

    # decision ve force plotlar da aynı şekilde fig_dir'e gidiyor...
    try:
        m = min(25, shap_values.shape[0])
        order_idx = np.argsort(np.abs(shap_values).sum(axis=1))[-m:]
        plt.figure()
        shap.decision_plot(
            base_value_arr[0] if base_value_arr.ndim else float(base_value_arr),
            shap_values[order_idx],
            Xt[order_idx],
            feature_names=feature_names,
            show=False
        )
        p = os.path.join(fig_dir, "shap_decision.png")
        plt.tight_layout()
        plt.savefig(p, dpi=250)
        plt.close()
        files.append(p)
    except Exception:
        pass

    try:
        i0 = int(np.argmax(np.abs(shap_values).sum(axis=1)))
        plt.figure()
        # Determine a robust scalar base value for force plot
        _bv = base_value_arr
        if np.ndim(_bv) == 0:
            base_val = float(_bv)
        else:
            _flat = np.ravel(_bv)
            base_val = float(_flat[0]) if _flat.size else 0.0
        shap.force_plot(
            base_val,
            shap_values[i0],
            Xt[i0],
            feature_names=feature_names,
            matplotlib=True,
            show=False
        )
        p = os.path.join(fig_dir, "shap_force.png")
        plt.tight_layout()
        plt.savefig(p, dpi=250, bbox_inches="tight")
        plt.close()
        files.append(p)
    except Exception:
        pass

    # importance csv de doğru yere
    imp = np.mean(np.abs(shap_values), axis=0)
    pd.DataFrame({"feature": feature_names, "mean_abs_shap": imp}).sort_values("mean_abs_shap", ascending=False) \
        .to_csv(os.path.join(shap_out_dir, "shap_importance.csv"), index=False)

    return files

# -----------------------------
# Model + search spaces
# -----------------------------
def default_models(seed: int) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    if _HAS_LGBM:
        models["LightGBM"] = LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1)
    if _HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1
        )
    models["HistGB"] = HistGradientBoostingRegressor(random_state=seed)
    return models


def default_spaces(model_name: str) -> Dict[str, ParamSpec]:
    if model_name == "LightGBM":
        return {
            "n_estimators": INT(200, 1200),
            "learning_rate": LOGFLOAT(0.01, 0.2),
            "num_leaves": INT(31, 255),
            "subsample": FLOAT(0.7, 1.0),
            "colsample_bytree": FLOAT(0.7, 1.0),
            "reg_lambda": FLOAT(0.0, 5.0),
            "min_child_samples": INT(5, 80),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": INT(200, 1200),
            "learning_rate": LOGFLOAT(0.01, 0.2),
            "max_depth": INT(3, 12),
            "subsample": FLOAT(0.7, 1.0),
            "colsample_bytree": FLOAT(0.7, 1.0),
            "reg_lambda": FLOAT(0.0, 5.0),
            "min_child_weight": LOGFLOAT(0.5, 10.0),
        }
    if model_name == "HistGB":
        return {
            "learning_rate": LOGFLOAT(0.01, 0.2),
            "max_depth": INT(3, 12),
            "max_leaf_nodes": INT(15, 63),
            "min_samples_leaf": INT(5, 80),
        }
    return {}


# -----------------------------
# Paper utilities / CLI API
# -----------------------------
def export_latex_table(metrics_df: pd.DataFrame, out_path: str) -> str:
    cols = ["model", "optimizer", "MAE", "RMSE", "R2", "runtime_s"]
    df = metrics_df.copy()
    # tolerate lowercase sources
    for c in ["MAE", "RMSE", "R2"]:
        if c not in df.columns and c.lower() in df.columns:
            df[c] = df[c.lower()]
    df = df[cols].copy()
    df["runtime_s"] = df["runtime_s"].map(lambda x: f"{float(x):.2f}")
    for c in ["MAE", "RMSE", "R2"]:
        df[c] = df[c].map(lambda x: f"{float(x):.4f}")
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Model and optimizer comparison. Lower is better for MAE/RMSE.}")
    tex.append(r"\begin{tabular}{l l r r r r}")
    tex.append(r"\hline")
    tex.append(r"Model & Optimizer & MAE & RMSE & $R^2$ & Time (s) \\")
    tex.append(r"\hline")
    for _, r in df.iterrows():
        tex.append(f"{r['model']} & {r['optimizer']} & {r['MAE']} & {r['RMSE']} & {r['R2']} & {r['runtime_s']} \\\\")
    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    Path(out_path).write_text("\n".join(tex) + "\n", encoding="utf-8")
    return out_path


def make_all_standard_figures(res: Dict[str, Any]) -> List[str]:
    fig_dir = res.get("fig_dir")
    if not fig_dir or not os.path.isdir(fig_dir):
        return []
    return sorted([os.path.join(fig_dir, f) for f in os.listdir(fig_dir) if f.lower().endswith(".png")])


def make_shap_figures(res: Dict[str, Any]) -> List[str]:
    return make_all_standard_figures(res)


def run_experiment_from_path(
    data_path: str,
    target: str,
    features: Optional[List[str]] = None,
    date_col: Optional[str] = None,
    delimiter: str = ",",
    datetime_format: Optional[str] = None,
    folds: int = 3,
    seed: int = 42,
    iters: int = 40,
    models_selected: Optional[List[str]] = None,
    optimizers_selected: Optional[List[str]] = None,
    time_series_cv: bool = True,
    nested_cv: bool = False,
    with_shap: bool = False,
    shap_rows: int = 800,
    out_dir: str = "icetes_outputs",
) -> Dict[str, Any]:
    ext = os.path.splitext(data_path)[1].lower()
    if ext in (".csv", ".txt"):
        df = pd.read_csv(data_path, sep=delimiter, encoding="utf-8", on_bad_lines="skip")
    elif ext == ".xlsx":
        df = pd.read_excel(data_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")

    if features is None:
        features = [c for c in df.columns if c != target and c != date_col]

    if models_selected is None:
        models_selected = list(default_models(seed).keys())
    if optimizers_selected is None:
        optimizers_selected = ["None"]

    return run_experiment(
        df=df,
        feature_cols=features,
        target_cols=[target],
        date_column=date_col,
        datetime_format=datetime_format,
        folds=int(folds),
        seed=int(seed),
        iters=int(iters),
        models_selected=models_selected,
        optimizers_selected=optimizers_selected,
        time_series_cv=bool(time_series_cv),
        nested_cv=bool(nested_cv),
        with_shap=bool(with_shap),
        shap_rows=int(shap_rows),
        out_dir=str(out_dir),
    )


# -----------------------------
# Main experiment
# -----------------------------
def run_experiment(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    date_column: Optional[str],
    datetime_format: Optional[str],
    folds: int,
    seed: int,
    iters: int,
    models_selected: List[str],
    optimizers_selected: List[str],
    *,
    include_cyclical: bool = False,
    time_series_cv: bool = True,
    nested_cv: bool = False,
    with_shap: bool = True,
    shap_rows: int = 800,
    progress_cb=None,
    log_cb=None,
    out_dir: str = "icetes_outputs",
) -> Dict[str, Any]:
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    def prog(p: float, msg: Optional[str] = None):
        if progress_cb:
            progress_cb(p, msg)

    t_all = time.time()
    prog(0.02, "Preparing dataset…")
    df2 = ensure_cyclical_time_features(df, date_column, datetime_format) if include_cyclical else df.copy()

    if not target_cols:
        raise ValueError("At least one target must be selected.")

    y = df2[target_cols[0]].astype(float).to_numpy()
    X = df2[feature_cols].copy()

    preprocess = make_preprocess(feature_cols)

    if time_series_cv:
        outer_cv = TimeSeriesSplit(n_splits=folds)
    else:
        outer_cv = KFold(n_splits=folds, shuffle=True, random_state=seed)

    models = default_models(seed)
    models = {k: v for k, v in models.items() if k in models_selected}

    opt_map = {
        "None": None,
        "PSO": PSOOptimizer,
        "GA": GAOptimizer,
        "ABC": ABCOptimizer,
    }

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    fold_tables: Dict[str, pd.DataFrame] = {}
    predictions: Dict[str, List[float]] = {}  # method_key -> OOF predictions (NaNs possible)

    best_params: Dict[str, Dict[str, Any]] = {}
    histories: Dict[str, List[float]] = {}
    runtime_detail: Dict[str, float] = {}

    total_jobs = max(1, len(models) * len(optimizers_selected))
    done = 0

    def _inner_cv(n_train: int):
        # Adaptive inner CV: avoid failures on small training windows.
        # Use up to 3 splits (or folds), but ensure at least 2.
        n_splits = max(2, min(int(folds), 3))
        # If training window is too small, fall back to 2 splits.
        if n_train < (n_splits + 1) * 5:
            n_splits = 2
        if time_series_cv:
            return TimeSeriesSplit(n_splits=n_splits)
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def _run_optimizer(obj: Objective, space: Dict[str, ParamSpec], oname: str) -> OptResult:
        opt_cls = opt_map[oname]
        opt = opt_cls(space, seed=seed)
        if oname == "PSO":
            return opt.run(obj, iters=iters, n_particles=max(12, min(30, 2 * len(space) + 12)))
        if oname == "GA":
            return opt.run(obj, iters=iters, pop=max(16, min(40, 3 * len(space) + 12)))
        return opt.run(obj, iters=iters, pop=max(14, min(30, 2 * len(space) + 10)), limit=max(6, iters // 4))

    def _evaluate_one_fold(pipe: Pipeline, Xtr, ytr, Xte, yte) -> Dict[str, float]:
        est = clone(pipe)
        est.fit(Xtr, ytr)
        pred = est.predict(Xte)
        return _metrics(yte, pred)

    for mname, model in models.items():
        space = default_spaces(mname)
        base_pipe = make_pipeline(model, preprocess)

        for oname in optimizers_selected:
            done += 1
            prog(done / total_jobs, f"{mname} / {oname}…")
            log(f"▶ {mname} + {oname} (nested_cv={nested_cv})")

            t0 = time.time()

            if not nested_cv:
                obj = Objective(base_pipe, space, X, y, outer_cv)
                if oname == "None" or opt_map.get(oname) is None or len(space) == 0:
                    params: Dict[str, Any] = {}
                    hist = [obj.evaluate({})[1]["rmse"]]
                    best_pipe = clone(base_pipe)
                    best_pipe.fit(X, y)
                    fold_df, mean, oof_pred = eval_cv_with_oof(best_pipe, X, y, outer_cv)
                else:
                    res = _run_optimizer(obj, space, oname)
                    params = res.best_params
                    hist = res.history
                    best_pipe = clone(base_pipe)
                    best_pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
                    best_pipe.fit(X, y)
                    fold_df, mean, oof_pred = eval_cv_with_oof(best_pipe, X, y, outer_cv)
            else:
                outer_rows = []
                history_all = []
                chosen_params_per_fold: List[Dict[str, Any]] = []
                oof_pred = np.full(shape=(len(X),), fill_value=np.nan, dtype=float)
                for ofold, (tr, te) in enumerate(outer_cv.split(X)):
                    Xtr, ytr = X.iloc[tr], y[tr]
                    Xte, yte = X.iloc[te], y[te]
                    if oname == "None" or opt_map.get(oname) is None or len(space) == 0:
                        params_fold = {}
                        pipe_fold = clone(base_pipe)
                        est = clone(pipe_fold)
                        est.fit(Xtr, ytr)
                        pred = est.predict(Xte)
                        oof_pred[te] = pred
                        m = _metrics(yte, pred)
                        outer_rows.append({"fold": ofold, **m})
                        history_all.append(m["rmse"])
                        chosen_params_per_fold.append(params_fold)
                    else:
                        inner_cv = _inner_cv(len(tr))
                        obj_inner = Objective(base_pipe, space, Xtr, ytr, inner_cv)
                        res = _run_optimizer(obj_inner, space, oname)
                        params_fold = res.best_params
                        pipe_fold = clone(base_pipe)
                        pipe_fold.set_params(**{f"model__{k}": v for k, v in params_fold.items()})
                        est = clone(pipe_fold)
                        est.fit(Xtr, ytr)
                        pred = est.predict(Xte)
                        oof_pred[te] = pred
                        m = _metrics(yte, pred)
                        outer_rows.append({"fold": ofold, **m})
                        history_all.append(res.best_score)
                        chosen_params_per_fold.append(params_fold)

                fold_df = pd.DataFrame(outer_rows)
                mean = {"mae": float(fold_df["mae"].mean()), "rmse": float(fold_df["rmse"].mean()), "r2": float(fold_df["r2"].mean())}
                best_fold_idx = int(fold_df["rmse"].idxmin()) if len(fold_df) else 0
                params = chosen_params_per_fold[best_fold_idx] if chosen_params_per_fold else {}
                hist = history_all

            fold_df = fold_df.copy()
            fold_df.columns = [str(c).strip().lower() for c in fold_df.columns]

            rt = time.time() - t0
            key = f"{mname}__{oname}"
            fold_tables[key] = fold_df
            best_params[key] = params
            histories[key] = list(hist)
            runtime_detail[key] = float(rt)
            predictions[key] = [float(x) if (x == x) else float('nan') for x in oof_pred]

            rows.append({
                "model": mname,
                "optimizer": oname,
                "mae": float(mean["mae"]),
                "rmse": float(mean["rmse"]),
                "r2": float(mean["r2"]),
                "runtime_s": float(rt),
            })

    metrics_df = pd.DataFrame(rows).sort_values(["rmse", "mae"]).reset_index(drop=True)
    metrics_df["MAE"] = metrics_df["mae"]
    metrics_df["RMSE"] = metrics_df["rmse"]
    metrics_df["R2"] = metrics_df["r2"]

    metrics_df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    metrics_df.to_csv(os.path.join(out_dir, "metrics_ensemble_comparison.csv"), index=False)

    # Export out-of-fold predictions for downstream diagnostics / Streamlit fidelity plots
    try:
        pred_df = pd.DataFrame({"y_true": [float(v) for v in y]})
        for k, v in predictions.items():
            pred_df[k] = v
        pred_df.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    except Exception:
        pass

    with open(os.path.join(out_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, default=str)

    import matplotlib.pyplot as plt
    for key, hist in histories.items():
        plt.figure()
        plt.plot(hist)
        plt.xlabel("iteration")
        plt.ylabel("best RMSE")
        plt.title(f"Convergence: {key}")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"convergence_{key}.png"), dpi=200)
        plt.close()

    try:
        plt.figure()
        plt.plot(df2[date_column] if date_column and date_column in df2.columns else np.arange(len(y)), y, linewidth=0.8)
        plt.xlabel("time" if (date_column and date_column in df2.columns) else "index")
        plt.ylabel(target_cols[0])
        plt.title(f"{target_cols[0]} time series")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "timeseries_power.png"), dpi=200)
        plt.close()

        if "SSRD" in feature_cols and "SSRD" in df2.columns:
            plt.figure()
            plt.scatter(df2["SSRD"].to_numpy(), y, s=4, alpha=0.3)
            plt.xlabel("SSRD")
            plt.ylabel(target_cols[0])
            plt.title("SSRD vs target")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "ssrd_scatter.png"), dpi=200)
            plt.close()

        cols_for_corr = [c for c in feature_cols if c in df2.columns]
        if cols_for_corr:
            corr_df = df2[cols_for_corr + [target_cols[0]]].corr(numeric_only=True)
            plt.figure(figsize=(8, 6))
            plt.imshow(corr_df, aspect="auto")
            plt.xticks(range(len(corr_df.columns)), corr_df.columns, rotation=90)
            plt.yticks(range(len(corr_df.index)), corr_df.index)
            plt.colorbar()
            plt.title("Correlation heatmap")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "correlation_heatmap.png"), dpi=200)
            plt.close()

        if len(metrics_df) > 0:
            plt.figure()
            plt.scatter(metrics_df["runtime_s"], metrics_df["rmse"])
            for _, r in metrics_df.iterrows():
                plt.text(r["runtime_s"], r["rmse"], f"{r['model']}/{r['optimizer']}", fontsize=7)
            plt.xlabel("Runtime (s)")
            plt.ylabel("RMSE")
            plt.title("Runtime vs RMSE")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "rmse_runtime.png"), dpi=200)
            plt.close()

        if fold_tables:
            keys = list(fold_tables.keys())
            rmse_lists = [fold_tables[k]["rmse"].tolist() for k in keys]
            plt.figure(figsize=(max(8, len(keys) * 0.7), 4))
            plt.boxplot(rmse_lists, labels=keys, vert=True)
            plt.xticks(rotation=45, ha="right")
            plt.ylabel("RMSE")
            plt.title("Fold stability (RMSE distribution)")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "fold_stability_rmse_box.png"), dpi=200)
            plt.close()

            stab_rows = []
            for k in keys:
                d = fold_tables[k]
                stab_rows.append({
                    "method": k,
                    "rmse_mean": float(d["rmse"].mean()),
                    "rmse_std": float(d["rmse"].std(ddof=1) if len(d) > 1 else 0.0),
                    "mae_mean": float(d["mae"].mean()),
                    "r2_mean": float(d["r2"].mean()),
                })
            pd.DataFrame(stab_rows).sort_values("rmse_mean") \
                .to_csv(os.path.join(out_dir, "fold_stability_summary.csv"), index=False)
    except Exception as e:
        log(f"Visual analytics figure generation skipped: {e}")

    shap_files: List[str] = []
    shap_by_method: Dict[str, Dict[str, Any]] = {}

    # SHAP policy:
    # - When multiple models are selected, compute SHAP for the best (lowest RMSE) optimizer of EACH model.
    # - Outputs are stored under out_dir/shap/<model__optimizer>/... to avoid overwriting.
    if with_shap and _HAS_SHAP and len(metrics_df) > 0:
        try:
            best_rows = (
                metrics_df.sort_values("rmse")
                .groupby("model", as_index=False)
                .first()
            )

            for _, br in best_rows.iterrows():
                bm = br["model"]
                bo = br["optimizer"]
                method_key = f"{bm}__{bo}"
                log(f"🧠 SHAP (per-model best): {bm}/{bo}")

                model_best = default_models(seed).get(bm)
                if model_best is None:
                    continue

                preprocess_best = make_preprocess(feature_cols)
                pipe = make_pipeline(model_best, preprocess_best)

                params = best_params.get(method_key, {})
                if params:
                    pipe.set_params(**{f"model__{k}": v for k, v in params.items()})

                pipe.fit(X, y)
                files = compute_shap(pipe, X, out_dir=out_dir, max_rows=int(shap_rows), seed=seed, subdir=method_key)
                shap_by_method[method_key] = {
                    "model": bm,
                    "optimizer": bo,
                    "files": files,
                    "dir": os.path.join(out_dir, "shap", method_key),
                    "importance_csv": os.path.join(out_dir, "shap", method_key, "shap_importance.csv"),
                }
                shap_files.extend(files)
        except Exception as e:
            log(f"SHAP computation failed: {e}")


    prog(1.0, f"Done in {time.time() - t_all:.1f}s")
    return {
        "metrics_df": metrics_df,
        "fold_tables": fold_tables,
        "predictions": predictions,
        "y_true": [float(v) for v in y],
        "best_params": best_params,
        "histories": histories,
        "runtime_detail": runtime_detail,
        "out_dir": out_dir,
        "fig_dir": fig_dir,
        "shap_files": shap_files,
        "shap_by_method": shap_by_method,
        "has_shap": _HAS_SHAP,
        "has_lgbm": _HAS_LGBM,
        "has_xgb": _HAS_XGB,
        "time_axis_used": bool(date_column),
        "nested_cv_used": bool(nested_cv),
    }
