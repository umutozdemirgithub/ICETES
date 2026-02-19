import streamlit as st
import pandas as pd
import csv
import numpy as np
import os
import json
import logging
import glob
import matplotlib.pyplot as plt
from scipy.io import loadmat

import icetes_engine as eng

# --- Logging Setup ---
logger = logging.getLogger("ICETES")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# --- Helper Functions ---
def load_data(uploaded_file, selected_delimiter=None):
    """Read an uploaded dataset and apply lightweight, leakage-safe cleaning.

    Returns
    -------
    (df, detected_sep)
        - df: pandas.DataFrame (cleaned)
        - detected_sep: str|None (only for CSV/TXT, otherwise None)

    Notes
    -----
    - If delimiter is not provided for CSV/TXT, we sniff it from a small sample.
    - Datetime-like columns are parsed FIRST (based on name hints) to avoid being destroyed
      by numeric coercion.
    - Only columns that are truly numeric are coerced to numeric (>=70%% non-null after coercion).
    """
    file_extension = uploaded_file.name.split('.')[-1].lower()
    df = None
    detected_sep = None

    try:
        if file_extension in ["csv", "txt"]:
            uploaded_file.seek(0)
            sep = selected_delimiter
            if sep is None:
                try:
                    raw = uploaded_file.read(8192)
                    sample = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
                    uploaded_file.seek(0)
                    dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "	", "|"])
                    sep = dialect.delimiter
                except Exception:
                    sep = ","
            detected_sep = sep
            df = pd.read_csv(uploaded_file, sep=sep, encoding="utf-8", on_bad_lines="skip")

        elif file_extension == "xlsx":
            df = pd.read_excel(uploaded_file)

        elif file_extension == "mat":
            mat_contents = loadmat(uploaded_file)
            for key in mat_contents:
                if isinstance(mat_contents[key], np.ndarray) and mat_contents[key].ndim >= 2:
                    df = pd.DataFrame(mat_contents[key])
                    potential_col_key = key + "_colnames"
                    if potential_col_key in mat_contents and mat_contents[potential_col_key].shape[1] == df.shape[1]:
                        df.columns = [str(c[0][0]) for c in mat_contents[potential_col_key]]
                    else:
                        df.columns = [f"col_{i}" for i in range(df.shape[1])]
                    break

    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None, None

    if df is None:
        return None, detected_sep

    # --- Robust type inference ---
    # 1) Parse datetime-like columns first (do NOT destroy them via numeric coercion)
    for col in df.columns:
        if df[col].dtype == "object":
            name_hint = any(k in str(col).lower() for k in ("date", "time", "timestamp", "datetime"))
            if not name_hint:
                continue
            s = df[col].astype(str).str.strip()
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            if parsed.notna().sum() > len(df) * 0.7:
                df[col] = parsed

    # 2) Convert truly-numeric columns (keep non-numeric text as-is)
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if df[col].dtype == "object":
            s = df[col].astype(str).str.strip()
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() > len(df) * 0.7:
                df[col] = num

    df.dropna(axis=1, how="all", inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df, detected_sep

# --- UI Layout ---
st.set_page_config(page_title="ICETES Research Dashboard", layout="wide", page_icon="🔬")

st.sidebar.success("Locked mode: TimeSeriesSplit and nested CV are enforced for leakage-safe time-series evaluation.")
# Custom CSS for a "Grand" appearance
st.markdown("""
    <style>
    /* Global Styles */
    .main { background-color: #f9f9f9; }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] { font-size: 1.8rem; color: #1E3A8A; }
    .stMetric { 
        background-color: #ffffff; 
        padding: 20px; 
        border-radius: 12px; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #ececec;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] { 
        height: 55px; 
        white-space: pre-wrap; 
        background-color: #f0f2f6; 
        border-radius: 8px 8px 0 0; 
        padding: 10px 25px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] { 
        background-color: #1E3A8A !important; 
        color: white !important; 
        box-shadow: 0 4px 10px rgba(30, 58, 138, 0.3);
    }

    /* SHAP Specific Grand Cards */
    .shap-card {
        background-color: #ffffff;
        padding: 25px;
        border-radius: 15px;
        border-top: 5px solid #1E3A8A;
        box-shadow: 0 10px 25px rgba(0,0,0,0.07);
        margin-bottom: 30px;
    }
    
    .top-feature-tile {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #ffffff 0%, #f1f4f9 100%);
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        transition: transform 0.2s ease;
    }
    .top-feature-tile:hover {
        transform: translateY(-5px);
        border-color: #1E3A8A;
    }
    .top-feature-name {
        color: #1E3A8A;
        font-weight: 800;
        font-size: 1.2rem;
        margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🔬 ICETES – Advanced Research Dashboard")
st.markdown("##### *Integrated Framework for Performance, Optimization, and Explainable AI*")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("1. Data Ingestion")
    uploaded_file = st.file_uploader("Upload dataset", type=["csv", "txt", "xlsx", "mat"])
    delimiter = None  # auto-detected for CSV/TXT
    detected_delimiter = None
    st.header("2. Experiment Control")
    folds = st.number_input("Cross-Validation Folds", 2, 10, 3)
    time_series_cv = True
    st.caption("TimeSeriesSplit is enforced (locked mode).")
    iters = st.number_input("Optimizer Iterations", 5, 300, 40)
    seed = st.number_input("Random Seed", value=42)

df = None
if uploaded_file:
    df, detected_delimiter = load_data(uploaded_file, delimiter)

if df is None:
    st.info("👋 Welcome! Please upload a data file from the sidebar to start the analysis.")
    st.stop()

# --- Data Mapping Section ---
with st.sidebar.expander("2A. Feature Engineering Setup", expanded=True):
    all_cols = df.columns.tolist()
    
    target_cols = st.multiselect("Target (Y):", all_cols, 
                                 default=["POWER"] if "POWER" in all_cols else [all_cols[0]])
    
    available_features = [c for c in all_cols if c not in target_cols]
    feature_cols = st.multiselect("Features (X):", available_features, 
                                  default=available_features[:min(5, len(available_features))])
    
    _dt_cols = df.select_dtypes(include=["datetime"]).columns.tolist()

    def _guess_time_col(cols, df_ref):
        """Pick a datetime time axis column in a robust way.

        Priority:
        1) Name hints: date/time/timestamp/datetime
        2) Otherwise: the datetime column with the fewest missing values
        """
        if not cols:
            return None
        lowered = {c: c.lower() for c in cols}
        for kw in ("date", "time", "timestamp", "datetime"):
            for c in cols:
                if kw in lowered[c]:
                    return c
        # fallback: prefer the most complete datetime column
        completeness = [(c, df_ref[c].notna().mean()) for c in cols]
        completeness.sort(key=lambda t: t[1], reverse=True)
        return completeness[0][0]

    date_column = _guess_time_col(_dt_cols, df)
    # --- STRICT LOCKED MODE GUARDS ---
    # Require a valid datetime time axis for time-series evaluation.
    if date_column is None:
        st.error("Strict locked mode: No datetime column was detected. Please include a valid Date/Time column in the dataset.")
        st.stop()
    # Ensure dtype is datetime and sort chronologically to avoid leakage / split issues.
    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        _tmp = pd.to_datetime(df[date_column].astype(str).str.strip(), errors="coerce")
        if _tmp.notna().sum() <= len(df) * 0.7:
            st.error(f"Strict locked mode: '{date_column}' could not be parsed as datetime for most rows.")
            st.stop()  
        df[date_column] = _tmp       
    # Enforce chronological order
    df = df.sort_values(date_column).reset_index(drop=True)
    st.caption(f"Strict locked mode: data sorted by `{date_column}`.")
    st.info(f"Detected delimiter: `{detected_delimiter if detected_delimiter is not None else 'N/A'}` • Time axis: `{date_column if date_column is not None else 'None'}` (datetime parsed automatically)")
    datetime_format = None  # parsed with pandas.to_datetime(auto)

with st.sidebar.expander("2B. Model & Optimizer Selection", expanded=True):
    model_opts = ["HistGB"]
    if getattr(eng, "_HAS_LGBM", False):
        model_opts.insert(0, "LightGBM")
    if getattr(eng, "_HAS_XGB", False):
        model_opts.insert(1 if "LightGBM" in model_opts else 0, "XGBoost")
    sel_models = st.multiselect("Algorithms:", model_opts, default=model_opts)
    
    sel_opts = st.multiselect("Meta-Heuristic Optimizers:", ["None", "PSO", "GA", "ABC"], default=["None", "GA"])
    with_shap = st.checkbox("Compute SHAP Explanations", value=True)
    shap_rows = st.slider("SHAP Sampling Rows", 100, 2000, 800)

run_btn = st.sidebar.button("🚀 EXECUTE EXPERIMENT", type="primary", width='stretch')

# --- Main Dashboard ---
if not run_btn:
    st.subheader("Data Overview")
    st.dataframe(df.head(10), width='stretch')
    st.write(f"**Dataset Dimensions:** {df.shape[0]} rows x {df.shape[1]} columns")
else:
    # Execution Logic
    progress_bar = st.progress(0)
    status_text = st.empty()
    log_area = st.expander("Process Logs", expanded=False)

    def ui_progress(p, msg=None):
        progress_bar.progress(int(p * 100))
        if msg: status_text.info(f"**Status:** {msg}")

    with st.spinner("Processing..."):
        res = eng.run_experiment(
            df=df, feature_cols=feature_cols, target_cols=target_cols,
            date_column=date_column, datetime_format=datetime_format, folds=int(folds), seed=int(seed),
            iters=int(iters), models_selected=sel_models, optimizers_selected=sel_opts,
            time_series_cv=time_series_cv, nested_cv=True, with_shap=with_shap, shap_rows=shap_rows,
            progress_cb=ui_progress, log_cb=lambda m: logger.info(m),
            out_dir="icetes_outputs"
        )

    st.success("✅ Experiment Suite Completed.")

    # --- RESULTS TABS ---
    tab_vis, tab_fold, tab_xai, tab_data = st.tabs([
        "📈 Visual Analytics", "🧩 Fold Stability", "🧠 Explainable AI (SHAP)", "📊 Metrics & Tables"
    ])

    fig_dir = res["fig_dir"]

    # 1. VISUAL ANALYTICS TAB
# 1. VISUAL ANALYTICS TAB
    with tab_vis:
        st.header("📈 Advanced Visual Data Profiling & Prediction Fidelity")
        st.markdown("""
            This dashboard provides a dual-perspective analysis: 
            **Exploratory Data Analysis (EDA)** to understand the input space, and 
            **Model Fidelity Analysis** to evaluate the predictive accuracy of all selected algorithms.
        """)

        # --- SECTION 1: DATA PROFILE METRICS ---
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1: st.metric("Total Observations", f"{len(df):,}")
        with m_col2: st.metric("Target Mean", f"{df[target_cols[0]].mean():.2f}")
        with m_col3: st.metric("Feature Count", f"{len(feature_cols)}")
        with m_col4: st.metric("Selected Models", f"{len(sel_models)}")
        
        st.divider()

        v_sub1, v_sub2, v_sub3 = st.tabs([
            "🎯 Model Fidelity (Actual vs Predicted)", 
            "🕒 Temporal & Trend Dynamics", 
            "🔗 Correlation & Distribution"
        ])
        
        # --- TAB 1: MULTI-MODEL ACTUAL VS PREDICTED (The Core Enhancement) ---
        with v_sub1:
            st.subheader("Comparison of Predictive Accuracy")
            if 'res' in locals() and res.get("fold_tables"):
                methods = list(res["fold_tables"].keys())
                # Create a grid for models (2 models per row)
                cols_per_row = 2
                for i in range(0, len(methods), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        if i + j < len(methods):
                            m_name = methods[i+j]
                            with row_cols[j]:
                                st.markdown(f'<div class="shap-card">', unsafe_allow_html=True)
                                st.markdown(f"**Model Fidelity: {m_name}**")
                                
                                fig_fid, ax_fid = plt.subplots(figsize=(6, 5))
                                # Data extraction
                                y_actual = df[target_cols[0]].reset_index(drop=True)

                                # Use real out-of-fold predictions produced by the engine.
                                # NOTE: Under TimeSeriesSplit, early rows may have NaN predictions (never in a test fold).
                                y_pred_raw = res.get("predictions", {}).get(m_name, None)
                                if y_pred_raw is None:
                                    st.warning("Predictions not found for this model in the current results.")
                                    lims = [float(y_actual.min()), float(y_actual.max())]
                                else:
                                    y_pred = np.asarray(y_pred_raw, dtype=float).reshape(-1)
                                    n = min(len(y_actual), len(y_pred))
                                    y_a = y_actual.iloc[:n].to_numpy(dtype=float)
                                    y_p = y_pred[:n]
                                    mask = (~np.isnan(y_a)) & (~np.isnan(y_p))

                                    if mask.sum() < 5:
                                        st.info("Not enough non-NaN OOF predictions to render fidelity plot.")
                                        lims = [float(np.nanmin(y_a)), float(np.nanmax(y_a))]
                                    else:
                                        ax_fid.scatter(y_a[mask], y_p[mask], alpha=0.3, s=10)
                                        lo = float(min(np.nanmin(y_a[mask]), np.nanmin(y_p[mask])))
                                        hi = float(max(np.nanmax(y_a[mask]), np.nanmax(y_p[mask])))
                                        lims = [lo, hi]

                                # Identity Line
                                ax_fid.plot(lims, lims, 'r--', lw=2, label='Identity (y=x)')
                                ax_fid.set_xlabel("Actual Values")
                                ax_fid.set_ylabel("Predicted Values")
                                ax_fid.legend()
                                st.pyplot(fig_fid)
                                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("🚀 Execute the experiment to see the multi-model fidelity comparison.")

        # --- TAB 2: TEMPORAL INSIGHTS (Adding 2 New Graphics) ---
        with v_sub2:
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Target Variable Dynamics**")
                p1 = os.path.join(fig_dir, "timeseries_power.png")
                if os.path.exists(p1): st.image(p1)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col_t2:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**NEW: Rolling Statistics (Trend & Volatility)**")
                # NEW GRAPHIC 1: Rolling Mean & Std
                fig_roll, ax_roll = plt.subplots(figsize=(8, 5))
                df[target_cols[0]].rolling(window=50).mean().plot(ax=ax_roll, label='7-Day Trend', color='red')
                df[target_cols[0]].rolling(window=50).std().plot(ax=ax_roll, label='Volatility', color='gray', alpha=0.5)
                ax_roll.legend()
                st.pyplot(fig_roll)
                st.markdown('</div>', unsafe_allow_html=True)

            # NEW GRAPHIC 2: Seasonal Decomposition / Time Heatmap
            st.markdown('<div class="shap-card">', unsafe_allow_html=True)
            st.markdown("**NEW: Seasonal Pattern Profiling (Hour of Day)**")
            if date_column:
                df['hour'] = pd.to_datetime(df[date_column]).dt.hour
                hourly_avg = df.groupby('hour')[target_cols[0]].mean()
                fig_hour, ax_hour = plt.subplots(figsize=(12, 4))
                hourly_avg.plot(kind='bar', ax=ax_hour, color='#1E3A8A', alpha=0.8)
                ax_hour.set_ylabel(f"Average {target_cols[0]}")
                st.pyplot(fig_hour)
            st.markdown('</div>', unsafe_allow_html=True)

        # --- TAB 3: CORRELATION & DISTRIBUTION (Adding 2 New Graphics) ---
        with v_sub3:
            col_r1, col_r2 = st.columns([1.5, 1])
            with col_r1:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Global Correlation Heatmap**")
                p3 = os.path.join(fig_dir, "correlation_heatmap.png")
                if os.path.exists(p3): st.image(p3)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col_r2:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Target Density (KDE)**")
                # NEW GRAPHIC 3: Distribution Analysis
                fig_kde, ax_kde = plt.subplots(figsize=(6, 8))
                import seaborn as sns
                sns.kdeplot(df[target_cols[0]], fill=True, color='#1E3A8A', ax=ax_kde)
                st.pyplot(fig_kde)
                st.markdown('</div>', unsafe_allow_html=True)

            # NEW GRAPHIC 4: Feature Spread (Boxplots)
            st.markdown('<div class="shap-card">', unsafe_allow_html=True)
            st.markdown("**NEW: Standardized Feature Distributions (Outlier Detection)**")
            fig_box, ax_box = plt.subplots(figsize=(12, 5))
            df_norm = (df[feature_cols] - df[feature_cols].mean()) / df[feature_cols].std()
            sns.boxplot(data=df_norm.iloc[:, :10], ax=ax_box) # Show first 10 features
            plt.xticks(rotation=45)
            st.pyplot(fig_box)
            st.markdown('</div>', unsafe_allow_html=True)

    # 2. FOLD STABILITY TAB
    with tab_fold:
        st.header("🧩 Model Reliability & Optimization Analytics")
        st.info("Evaluation of algorithmic stability across time-series folds and meta-heuristic optimization trajectories.")

        # --- SECTION 1: ROBUST KPI EXTRACTION ---
        if res["fold_tables"] and not res["metrics_df"].empty:
            st.subheader("🚀 Stability Key Performance Indicators")
            s_col1, s_col2, s_col3, s_col4 = st.columns(4)
            
            # Robust logic to identify the best model name
            try:
                m_df = res["metrics_df"]
                if 'Model' in m_df.columns: top_model = m_df.iloc[0]['Model']
                elif 'Algorithm' in m_df.columns: top_model = m_df.iloc[0]['Algorithm']
                else: top_model = m_df.index[0]
                
                if top_model not in res["fold_tables"]:
                    top_model = list(res["fold_tables"].keys())[0]
            except:
                top_model = list(res["fold_tables"].keys())[0]

            # Secure calculation (handles potential NaNs in fold data)
            fold_data = res["fold_tables"].get(top_model, pd.DataFrame())
            avg_rmse = pd.to_numeric(fold_data.get('rmse', 0), errors='coerce').mean()
            std_rmse = pd.to_numeric(fold_data.get('rmse', 0), errors='coerce').std()
            avg_r2 = pd.to_numeric(fold_data.get('r2', 0), errors='coerce').mean()

            with s_col1: st.metric("Top Performer", str(top_model))
            with s_col2: st.metric("Avg RMSE", f"{avg_rmse:.4f}")
            with s_col3: st.metric("RMSE StdDev", f"±{std_rmse:.4f}")
            with s_col4: st.metric("Avg R² Score", f"{avg_r2:.4f}")
        
        st.divider()

        # --- SECTION 2: SUB-TABS ---
        f_sub1, f_sub2, f_sub3 = st.tabs([
            "📊 Performance Distribution", 
            "📈 Optimization Convergence", 
            "📋 Detailed Fold Analytics"
        ])
        
        # --- SUB-TAB 1: PERFORMANCE DISTRIBUTION (4 Advanced Analytics) ---
        with f_sub1:
            methods = list(res["fold_tables"].keys())
            
            # Row 1: Variance & Error Bars
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**RMSE Variance (Box Plot)**")
                p_box = os.path.join(fig_dir, "fold_stability_rmse_box.png")
                if os.path.exists(p_box): st.image(p_box)
                else: st.info("Box plot figure not generated.")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col_b:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Fold-wise Stability (Error Bars)**")
                fig1, ax1 = plt.subplots(figsize=(7, 5))
                means = [res["fold_tables"][m]["rmse"].mean() for m in methods]
                stds = [res["fold_tables"][m]["rmse"].std() for m in methods]
                ax1.bar(methods, means, yerr=stds, capsize=10, color='#1E3A8A', alpha=0.7)
                plt.xticks(rotation=30)
                st.pyplot(fig1)
                st.markdown('</div>', unsafe_allow_html=True)

            # Row 2: Residual Density & R2 Consistency
            col_c, col_d = st.columns(2)
            with col_c:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Error Distribution (Residual Density)**")
                fig2, ax2 = plt.subplots(figsize=(7, 5))
                for m in methods:
                    res["fold_tables"][m]["rmse"].plot(kind='kde', ax=ax2, label=m)
                ax2.set_xlabel("RMSE Magnitude")
                ax2.legend()
                st.pyplot(fig2)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_d:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Explanatory Power (R² Trend)**")
                fig3, ax3 = plt.subplots(figsize=(7, 5))
                for m in methods:
                    ax3.plot(range(1, len(res["fold_tables"][m])+1), res["fold_tables"][m]["r2"], marker='o', label=m)
                ax3.set_ylabel("R² Score")
                ax3.set_xlabel("Fold Number")
                ax3.legend()
                st.pyplot(fig3)
                st.markdown('</div>', unsafe_allow_html=True)

        # --- SUB-TAB 2: OPTIMIZATION TRAJECTORY ---
        with f_sub2:
            st.subheader("Optimizer Convergence Paths")
            conv_files = sorted(glob.glob(os.path.join(fig_dir, "convergence_*.png")))
            if conv_files:
                cols = st.columns(2)
                for idx, path in enumerate(conv_files):
                    with cols[idx % 2]:
                        st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                        st.image(path, caption=f"Optimization Strategy: {os.path.basename(path)}")
                        st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("No convergence plots found. (Meta-heuristics like GA/PSO/ABC were not executed)")

        # --- SUB-TAB 3: DETAILED ANALYTICS (Ranking & Matrix) ---
        with f_sub3:
            col_e, col_f = st.columns([1, 1.5])
            with col_e:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Model Ranking Heatmap**")
                # Ranking calculation: lower RMSE gets Rank 1
                rank_data = pd.DataFrame({m: res["fold_tables"][m]["rmse"] for m in methods})
                rank_df = rank_data.rank(axis=1, method='min')
                
                fig4, ax4 = plt.subplots(figsize=(5, 6))
                im = ax4.imshow(rank_df.T, cmap="YlGnBu_r", aspect='auto')
                ax4.set_yticks(range(len(methods)))
                ax4.set_yticklabels(methods)
                ax4.set_xlabel("Fold Index")
                plt.colorbar(im, ax=ax4, label='Rank (1=Best)')
                st.pyplot(fig4)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_f:
                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                st.markdown("**Full Performance Matrix**")
                if res["fold_tables"]:
                    # Combine all fold data into a single unique-index dataframe
                    all_folds = pd.concat([res["fold_tables"][m].assign(Algorithm=m) for m in methods])
                    all_folds = all_folds.reset_index().rename(columns={'index': 'Fold_Num'})
                    all_folds['Fold_Num'] = all_folds['Fold_Num'] + 1
                    
                    # Reorder columns for readability
                    main_cols = ['Algorithm', 'Fold_Num']
                    other_cols = [c for c in all_folds.columns if c not in main_cols]
                    all_folds = all_folds[main_cols + other_cols]

                    st.dataframe(
                        all_folds.style.background_gradient(cmap='RdYlGn_r', subset=['rmse'])
                        .format({"rmse": "{:.4f}", "mae": "{:.4f}", "r2": "{:.4f}"}),
                        width='stretch', height=500, hide_index=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)


    # 3. EXPLAINABLE AI (SHAP) TAB
    with tab_xai:
        st.header("🧠 Explainable AI (SHAP) Interpretation")
        st.info("SHAP (SHapley Additive exPlanations) provides a game-theoretic approach to explain the output of any machine learning model.")

        if not with_shap:
            st.warning("SHAP analysis was not enabled for this experiment.")
        else:
            shap_map = res.get("shap_by_method", {}) or {}
            
            if not shap_map:
                st.error("No SHAP data found in the experiment results.")
            else:
                # Top-level tabs for different Models
                method_keys = sorted(shap_map.keys())
                tab_labels = [f"🔍 {shap_map[k].get('model','')} ({shap_map[k].get('optimizer','None')})" for k in method_keys]
                model_tabs = st.tabs(tab_labels)

                for _k, _tab in zip(method_keys, model_tabs):
                    with _tab:
                        shap_dir = shap_map[_k].get("dir")
                        shap_fig_dir = os.path.join(shap_dir, "figures") if shap_dir else fig_dir
                        imp_path = shap_map[_k].get("importance_csv")

                        # --- TOP DRIVER TILES ---
                        if imp_path and os.path.exists(imp_path):
                            imp_df = pd.read_csv(imp_path)
                            top_3 = imp_df.head(3)
                            cols = st.columns(3)
                            for i, (idx, row) in enumerate(top_3.iterrows()):
                                with cols[i]:
                                    st.markdown(f"""
                                    <div class="top-feature-tile">
                                        <div style="font-size: 0.8rem; color: #666; text-transform: uppercase;">Top Driver #{i+1}</div>
                                        <div class="top-feature-name">{row.iloc[0]}</div>
                                        <div style="font-size: 0.9rem;">Impact: <b>{row.iloc[1]:.4f}</b></div>
                                    </div>
                                    """, unsafe_allow_html=True)
                        st.write("---")

                        # --- SUB-TABS FOR ANALYTICS ---
                        sub_tab_global, sub_tab_local, sub_tab_table = st.tabs([
                            "🌍 Global Impact Analysis", 
                            "🎯 Local Decision Logic", 
                            "📊 View Detailed Importance Table"
                        ])

                        # 1. GLOBAL IMPACT ANALYSIS
                        with sub_tab_global:
                            st.subheader("Global Model Behavior")
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                                st.markdown("**Beeswarm Plot (Distribution)**")
                                p_sum = os.path.join(shap_fig_dir, "shap_summary.png")
                                if os.path.exists(p_sum): st.image(p_sum, width='stretch')
                                st.caption("Shows how high/low values of a feature influence predictions across the dataset.")
                                st.markdown('</div>', unsafe_allow_html=True)
                            with col_b:
                                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                                st.markdown("**Feature Importance (Bar)**")
                                p_bar = os.path.join(shap_fig_dir, "shap_bar.png")
                                if os.path.exists(p_bar): st.image(p_bar, width='stretch')
                                st.caption("The average absolute contribution of each feature to the model.")
                                st.markdown('</div>', unsafe_allow_html=True)

                        # 2. LOCAL DECISION LOGIC
                        with sub_tab_local:
                            st.subheader("Individual Prediction Insight")
                            col_c, col_d = st.columns(2)
                            with col_c:
                                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                                st.markdown("**Decision Path**")
                                p_dec = os.path.join(shap_fig_dir, "shap_decision.png")
                                if os.path.exists(p_dec): st.image(p_dec, width='stretch')
                                st.caption("Visualizes how features accumulate to reach a specific prediction.")
                                st.markdown('</div>', unsafe_allow_html=True)
                            with col_d:
                                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                                st.markdown("**Force Plot**")
                                p_for = os.path.join(shap_fig_dir, "shap_force.png")
                                if os.path.exists(p_for): st.image(p_for, width='stretch')
                                st.caption("Shows the 'push' and 'pull' of features for a single sample.")
                                st.markdown('</div>', unsafe_allow_html=True)

                        # 3. DETAILED TABLE
                        with sub_tab_table:
                            st.subheader("Feature Significance Matrix")
                            if imp_path and os.path.exists(imp_path):
                                st.markdown('<div class="shap-card">', unsafe_allow_html=True)
                                st.dataframe(
                                    imp_df.style.background_gradient(cmap='Blues', subset=[imp_df.columns[1]]), 
                                    width='stretch'
                                )
                                st.markdown('</div>', unsafe_allow_html=True)
                            else:
                                st.info("Data table not available.")

    # 4. METRICS & DOWNLOADS TAB
    with tab_data:
        st.subheader("Quantitative Performance Summary")
        st.dataframe(res["metrics_df"].style.highlight_min(axis=0, subset=['RMSE', 'MAE'], color='lightgreen'), width='stretch')
        
        st.divider()
        st.subheader("Download Research Data")
        d_col1, d_col2 = st.columns(2)
        d_col1.download_button("📂 Export Metrics (CSV)", data=res["metrics_df"].to_csv(index=False), file_name="icetes_metrics.csv")
        d_col2.download_button("⚙️ Export Hyperparameters (JSON)", data=json.dumps(res["best_params"], indent=2), file_name="icetes_params.json")

# --- Footer ---
st.sidebar.markdown("---")
st.sidebar.caption("ICETES Framework v2.0 | Built for Researchers")