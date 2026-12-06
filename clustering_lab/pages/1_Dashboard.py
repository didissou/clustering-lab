from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.supervised import recommend_best_supervised
from modules.ui import apply_studio_theme, render_kpi_card
from modules.visualizations import plot_cluster_histogram, plot_pca_2d, plot_supervised_comparison

apply_studio_theme("Dashboard", "Dashboard")

st.title("Welcome to Clustering Lab – Explore, Analyze and Compare Algorithms.")
st.caption("TP N°4 – FD1 – Data Mining · Department IA & SD · 4 ING Software · Unsupervised & Supervised Learning Separated")

raw_df = st.session_state.get("raw_df")
if raw_df is None:
    st.warning("No dataset is currently loaded. Go to Dataset Management to load or upload data.")
    if st.button("Upload Dataset", type="primary"):
        st.switch_page("pages/2_Dataset.py")
    st.stop()

results = st.session_state.get("algorithm_results", {})
valid_sils = [
    (name, r["metrics"]["silhouette"])
    for name, r in results.items()
    if r["metrics"]["silhouette"] is not None
]
best_algo_name, best_sil = max(valid_sils, key=lambda item: item[1]) if valid_sils else ("None", None)

sup_results = st.session_state.get("supervised_results", {})
sup_split = st.session_state.get("supervised_split")
sup_rec = recommend_best_supervised(sup_results) if sup_results else None

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Dataset Rows", f"{len(raw_df):,}", st.session_state.get("dataset_name") or "")
with k2:
    render_kpi_card("Features", str(raw_df.shape[1]), f"{len(st.session_state.get('feature_names', []))} numeric")
with k3:
    render_kpi_card("Unsupervised Silhouette", f"{best_sil:.4f}" if best_sil is not None else "N/A", best_algo_name if best_sil is not None else "Run clustering")
with k4:
    if sup_rec:
        b = sup_rec["best"]
        if b["task_type"] == "classification":
            val_str = f"{(b.get('f1_score') or 0) * 100:.1f}%"
            sub_str = f"{b['short_label']} (Acc {(b.get('accuracy') or 0) * 100:.1f}%)"
        else:
            val_str = f"{b.get('r2_score', 0):.3f}" if b.get("r2_score") is not None else "N/A"
            sub_str = f"{b['short_label']} (R²)"
    else:
        val_str, sub_str = "N/A", "Run supervised"
    render_kpi_card("Best Supervised", val_str, sub_str)
with k5:
    render_kpi_card("Executed Runs", f"{len(results)} U · {len(sup_results)} S", "Strictly separated")

st.markdown("### Quick Actions")
q1, q2, q3, q4, q5 = st.columns(5)
with q1:
    if st.button("Upload Dataset", use_container_width=True):
        st.switch_page("pages/2_Dataset.py")
with q2:
    if st.button("Unsupervised Lab", type="primary", use_container_width=True):
        st.switch_page("pages/4_Algorithms.py")
with q3:
    if st.button("Supervised Lab", type="primary", use_container_width=True):
        st.switch_page("pages/8_Supervised_Learning.py")
with q4:
    if st.button("Compare Models", use_container_width=True):
        st.switch_page("pages/6_Comparison.py")
with q5:
    if st.button("Generate Report", use_container_width=True):
        st.switch_page("pages/7_Report.py")

st.markdown("---")
st.subheader("Category 1 · Unsupervised Learning Overview")
auto_k_data = st.session_state.get("auto_k_data")
if auto_k_data and auto_k_data.get("recommendation"):
    rec = auto_k_data["recommendation"]
    st.success(
        f"**★ Auto-Recommended Unsupervised Model:** **{rec['algorithm']}** "
        f"({'K = ' + str(rec['best_k']) if rec['is_k_based'] else str(rec['best_k']) + ' clusters'}) — "
        f"{rec['explanation']}"
    )

col_left, col_right = st.columns([1.3, 1])
with col_left:
    X = st.session_state.get("scaled_matrix")
    if X is not None and results:
        first_res = results.get(best_algo_name) or next(iter(results.values()))
        st.plotly_chart(
            plot_pca_2d(
                X,
                first_res["labels"],
                "Visualisation (projection ACP / PCA 2D)",
                centroids=first_res.get("centroids"),
            ),
            use_container_width=True,
        )
    else:
        num_cols = raw_df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_cols) >= 2:
            fig = px.scatter(raw_df, x=num_cols[0], y=num_cols[1], title=f"{num_cols[0]} vs {num_cols[1]}")
            fig.update_layout(paper_bgcolor="#151E30", plot_bgcolor="#0B1120", font=dict(color="#F1F5F9"))
            st.plotly_chart(fig, use_container_width=True)

with col_right:
    if results:
        perf_rows = [
            {
                "Algorithm": name,
                "Silhouette": r["metrics"]["silhouette"] if r["metrics"]["silhouette"] is not None else 0.0,
            }
            for name, r in results.items()
        ]
        fig_bar = px.bar(
            pd.DataFrame(perf_rows),
            x="Algorithm",
            y="Silhouette",
            color="Algorithm",
            title="Unsupervised Silhouette Score Comparison",
            color_discrete_sequence=["#8B5CF6", "#22D3EE", "#10B981", "#F59E0B", "#F472B6", "#60A5FA"],
        )
        fig_bar.update_layout(paper_bgcolor="#151E30", plot_bgcolor="#0B1120", font=dict(color="#F1F5F9"))
        st.plotly_chart(fig_bar, use_container_width=True)
        chosen = results.get(best_algo_name) or next(iter(results.values()))
        st.plotly_chart(plot_cluster_histogram(chosen["labels"]), use_container_width=True)
    else:
        st.info("Execute clustering algorithms on Unsupervised Algorithms page to see charts.")

st.markdown("---")
st.subheader("Category 2 · Supervised Learning Overview (KNN · C4.5 · CART)")
if sup_results and sup_split:
    st.info(
        f"**Target Variable:** `{sup_split['target_col']}` ({sup_split['task_type'].upper()}) · "
        f"**Split:** {sup_split['train_size']} train / {sup_split['test_size']} test ({int(round(sup_split['test_ratio']*100))}% test) · "
        f"**Best Model:** **{sup_rec['best']['name']}**"
    )
    st.plotly_chart(plot_supervised_comparison(sup_results, sup_split["task_type"]), use_container_width=True)
else:
    st.info("Train KNN, C4.5, and CART on the Supervised Learning page to inspect supervised KPIs.")

exp_c1, exp_c2 = st.columns(2)
with exp_c1:
    st.markdown("#### Recent Unsupervised Experiments")
    exps = st.session_state.get("experiments", [])
    if exps:
        st.dataframe(pd.DataFrame(exps), use_container_width=True, hide_index=True)
    else:
        st.info("No unsupervised runs recorded yet.")
with exp_c2:
    st.markdown("#### Recent Supervised Experiments")
    sup_exps = st.session_state.get("supervised_experiments", [])
    if sup_exps:
        st.dataframe(pd.DataFrame(sup_exps), use_container_width=True, hide_index=True)
    else:
        st.info("No supervised runs recorded yet.")

