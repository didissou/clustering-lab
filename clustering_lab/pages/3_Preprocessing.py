from __future__ import annotations

import streamlit as st

from modules.preprocessing import preprocess_dataframe
from modules.ui import apply_studio_theme

apply_studio_theme("Data Preprocessing", "Preprocessing")

st.title("Data Preprocessing")
st.caption("Clean missing values, remove duplicates, encode categorical features, and scale numeric columns.")

raw_df = st.session_state.get("raw_df")
if raw_df is None:
    st.warning("Load a dataset first in Dataset Management.")
    st.stop()

gt_col = st.session_state.get("ground_truth_col")
candidate_cols = [c for c in raw_df.columns if c != gt_col]
default_selected = [
    c for c in candidate_cols if not c.lower().endswith("id")
] or candidate_cols

c1, c2 = st.columns([1, 1.4])

with c1:
    missing_strategy = st.selectbox(
        "Missing Value Handling",
        ["mean", "median", "mode", "drop"],
        format_func=lambda v: {
            "mean": "Impute Mean (Numeric) / Mode",
            "median": "Impute Median (Numeric) / Mode",
            "mode": "Impute Mode",
            "drop": "Drop Rows with Missing Values",
        }[v],
    )
    outlier_strategy = st.selectbox(
        "Outlier Handling (Valeurs aberrantes)",
        ["none", "iqr", "zscore"],
        format_func=lambda v: {
            "none": "Keep All Rows (No Outlier Removal)",
            "iqr": "Remove Outliers via IQR (1.5 × IQR)",
            "zscore": "Remove Outliers via Z-Score (|z| > 3.0)",
        }[v],
    )
    scaling_method = st.selectbox(
        "Feature Scaling",
        ["StandardScaler", "MinMaxScaler", "None"],
    )
    encode_categorical = st.checkbox("Encode Categorical Features", value=True)
    remove_duplicates = st.checkbox("Remove Duplicate Rows", value=True)

with c2:
    selected_features = st.multiselect(
        "Select Features for Clustering",
        options=candidate_cols,
        default=default_selected,
    )

if st.button("Apply Preprocessing Pipeline", type="primary"):
    try:
        res = preprocess_dataframe(
            raw_df,
            selected_features=selected_features,
            missing_strategy=missing_strategy,
            remove_duplicates=remove_duplicates,
            encode_categorical=encode_categorical,
            scaling_method=scaling_method,
            ground_truth_col=gt_col,
            outlier_strategy=outlier_strategy,
        )
        st.session_state["processed_df"] = res["processed_df"]
        st.session_state["scaled_matrix"] = res["scaled_matrix"]
        st.session_state["feature_names"] = res["feature_names"]
        st.session_state["ground_truth_array"] = res["ground_truth"]
        st.session_state["before_stats"] = res["before_stats"]
        st.session_state["after_stats"] = res["after_stats"]
        st.session_state["preprocessing_summary"] = res["summary"]
        st.session_state["algorithm_results"] = {}
        st.session_state["auto_k_data"] = None
        st.success(
            f"Preprocessing complete: {res['summary']['clean_rows']} rows × {len(res['feature_names'])} features ready "
            f"({res['summary']['outliers_removed']} outlier rows removed)."
        )
    except Exception as exc:
        st.error(f"Preprocessing error: {exc}")

if st.session_state.get("before_stats") is not None and st.session_state.get("after_stats") is not None:
    st.subheader("Before vs. After Dataset Statistics")
    b_col, a_col = st.columns(2)
    with b_col:
        st.markdown("**Before Preprocessing (Raw Numeric)**")
        st.dataframe(st.session_state["before_stats"], use_container_width=True)
    with a_col:
        st.markdown("**After Preprocessing (Scaled Input Matrix)**")
        st.dataframe(st.session_state["after_stats"], use_container_width=True)
