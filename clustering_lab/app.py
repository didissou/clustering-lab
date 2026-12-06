from __future__ import annotations

import streamlit as st

from modules.data_loader import load_builtin_dataset
from modules.preprocessing import preprocess_dataframe
from modules.supervised import get_default_target_column, prepare_supervised_split, run_all_supervised
from modules.ui import apply_studio_theme, render_kpi_card


def main() -> None:
    apply_studio_theme("Welcome", "Home")

    # Preload default dataset on first startup so every page works immediately
    if st.session_state["raw_df"] is None:
        df, fname, target = load_builtin_dataset("Absenteeism at Work")
        st.session_state["raw_df"] = df
        st.session_state["dataset_name"] = fname
        st.session_state["ground_truth_col"] = target
        default_feats = [
            c for c in df.columns if c not in ("EmployeeID", target)
        ]
        res = preprocess_dataframe(
            df,
            selected_features=default_feats,
            missing_strategy="mean",
            remove_duplicates=True,
            encode_categorical=True,
            scaling_method="StandardScaler",
            ground_truth_col=target,
        )
        st.session_state["processed_df"] = res["processed_df"]
        st.session_state["scaled_matrix"] = res["scaled_matrix"]
        st.session_state["feature_names"] = res["feature_names"]
        st.session_state["ground_truth_array"] = res["ground_truth"]
        st.session_state["before_stats"] = res["before_stats"]
        st.session_state["after_stats"] = res["after_stats"]
        st.session_state["preprocessing_summary"] = res["summary"]

        sup_target = get_default_target_column(df, target)
        st.session_state["supervised_config"] = {
            "target_col": sup_target,
            "test_ratio": 0.2,
            "cv_folds": 5,
            "task_override": "auto",
        }
        sup_split = prepare_supervised_split(
            df, target_col=sup_target, test_ratio=0.2, cv_folds=5, seed=st.session_state.get("random_seed", 42)
        )
        st.session_state["supervised_split"] = sup_split
        st.session_state["supervised_results"] = run_all_supervised(sup_split, seed=st.session_state.get("random_seed", 42))

    st.title("Clustering Lab — Advanced Data Mining Platform")
    st.markdown(
        "Welcome to **Clustering Lab** – Independent **Unsupervised Learning** (Clustering) and **Supervised Learning** (KNN, C4.5, CART). "
        "Built for **TP N°4 – FD1 – Data Mining** (Department: IA & SD · Section: 4 ING Software)."
    )

    df = st.session_state["raw_df"]
    results = st.session_state["algorithm_results"]
    sup_results = st.session_state.get("supervised_results", {})
    best_sil = max(
        [r["metrics"]["silhouette"] for r in results.values() if r["metrics"]["silhouette"] is not None],
        default=None,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Dataset Rows", f"{len(df):,}", st.session_state["dataset_name"] or "")
    with col2:
        render_kpi_card("Features", str(df.shape[1]), f"{len(st.session_state['feature_names'])} active")
    with col3:
        render_kpi_card("Unsupervised Models", f"{len(results)} / 8", "Clustering pipeline")
    with col4:
        render_kpi_card(
            "Best Silhouette Score",
            f"{best_sil:.4f}" if best_sil is not None else "N/A",
            f"Supervised ready: {len(sup_results)}/3",
        )

    st.markdown("### Studio Workflow")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("1. Dataset", use_container_width=True, type="secondary"):
            st.switch_page("pages/2_Dataset.py")
    with c2:
        if st.button("2. Preprocessing", use_container_width=True, type="secondary"):
            st.switch_page("pages/3_Preprocessing.py")
    with c3:
        if st.button("3. Unsupervised", use_container_width=True, type="primary"):
            st.switch_page("pages/4_Algorithms.py")
    with c4:
        if st.button("4. Supervised", use_container_width=True, type="primary"):
            st.switch_page("pages/8_Supervised_Learning.py")
    with c5:
        if st.button("5. Dashboard", use_container_width=True, type="secondary"):
            st.switch_page("pages/1_Dashboard.py")


if __name__ == "__main__":
    main()

