from __future__ import annotations

import streamlit as st

from modules.data_loader import (
    BUILTIN_DATASETS,
    inspect_dataframe,
    load_builtin_dataset,
    load_uploaded_file,
)
from modules.ui import apply_studio_theme

apply_studio_theme("Dataset Management", "Dataset")

st.title("Dataset Management")
st.caption("Upload CSV, Excel (XLSX), or ARFF files, or switch between predefined TP N°4 datasets.")

col_up, col_pre = st.columns([1.2, 1])

with col_up:
    uploaded = st.file_uploader(
        "Drag and drop your dataset file",
        type=["csv", "xlsx", "xls", "arff"],
    )
    if uploaded is not None:
        try:
            df, fname = load_uploaded_file(uploaded)
            st.session_state["raw_df"] = df
            st.session_state["dataset_name"] = fname
            st.session_state["ground_truth_col"] = None
            st.session_state["ground_truth_array"] = None
            st.session_state["algorithm_results"] = {}
            st.session_state["auto_k_data"] = None
            st.session_state["dbscan_opt_data"] = None
            st.session_state["supervised_split"] = None
            st.session_state["supervised_results"] = {}
            if isinstance(st.session_state.get("supervised_config"), dict):
                st.session_state["supervised_config"]["target_col"] = None
            st.success(f"Loaded {fname} ({len(df)} rows × {df.shape[1]} columns).")
        except Exception as exc:
            st.error(f"Failed to parse uploaded file: {exc}")

with col_pre:
    preset_choice = st.selectbox("Select Predefined Dataset", list(BUILTIN_DATASETS.keys()))
    if st.button("Load Predefined Dataset", type="primary", use_container_width=True):
        df, fname, target = load_builtin_dataset(preset_choice)
        st.session_state["raw_df"] = df
        st.session_state["dataset_name"] = fname
        st.session_state["ground_truth_col"] = target
        st.session_state["ground_truth_array"] = None
        st.session_state["algorithm_results"] = {}
        st.session_state["auto_k_data"] = None
        st.session_state["dbscan_opt_data"] = None
        st.session_state["supervised_split"] = None
        st.session_state["supervised_results"] = {}
        if isinstance(st.session_state.get("supervised_config"), dict):
            st.session_state["supervised_config"]["target_col"] = None
        st.success(f"Switched active dataset to {fname}.")

raw_df = st.session_state.get("raw_df")
if raw_df is None:
    st.info("Upload or load a dataset above to inspect schema and statistics.")
    st.stop()

info = inspect_dataframe(raw_df)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", f"{info['rows']:,}")
m2.metric("Columns", info["cols"])
m3.metric("Missing Values", info["missing_total"])
m4.metric("Duplicate Rows", info["duplicates"])

gt_options = ["None (Unsupervised — ARI/NMI = N/A)"] + list(raw_df.columns)
current_gt = st.session_state.get("ground_truth_col")
gt_idx = gt_options.index(current_gt) if current_gt in gt_options else 0
selected_gt = st.selectbox("Ground-Truth Label Column (Optional, for ARI & NMI)", gt_options, index=gt_idx)
st.session_state["ground_truth_col"] = None if selected_gt.startswith("None") else selected_gt

c_left, c_right = st.columns(2)
with c_left:
    st.subheader("Column Schema & Missing Counts")
    st.dataframe(info["schema_df"], use_container_width=True, hide_index=True)
with c_right:
    st.subheader("Descriptive Statistics (Numeric)")
    if not info["stats_df"].empty:
        st.dataframe(info["stats_df"], use_container_width=True)
    else:
        st.info("No numeric columns detected.")

st.subheader("Dataset Preview")
st.dataframe(raw_df.head(25), use_container_width=True)
