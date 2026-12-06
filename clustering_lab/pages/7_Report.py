from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.algorithms import run_auto_k_search, run_dbscan, run_meanshift
from modules.report_generator import (
    export_metrics_csv,
    export_results_json,
    generate_pdf_report,
    render_comparison_and_distribution_bytes,
    render_metrics_vs_k_bytes,
    render_pca_report_figure_bytes,
    render_supervised_report_figure_bytes,
)
from modules.supervised import recommend_best_supervised
from modules.ui import apply_studio_theme

apply_studio_theme("Final Report", "Report")

st.title("Final Experiment Report — TP N°4 Data Mining")
st.caption("Department: IA & SD · Section: 4 ING Software · Dynamic Best Models (Algorithm + K) & Embedded PDF Visualizations")

raw_df = st.session_state.get("raw_df")
X = st.session_state.get("scaled_matrix")
y_true = st.session_state.get("ground_truth_array")
seed = st.session_state.get("random_seed", 42)
results = st.session_state.get("algorithm_results", {})
pre_summary = st.session_state.get("preprocessing_summary") or {}
auto_k_data = st.session_state.get("auto_k_data")
sup_split = st.session_state.get("supervised_split")
sup_results = st.session_state.get("supervised_results", {})

if raw_df is None or (not results and not auto_k_data):
    st.warning("Load a dataset, preprocess it, and run clustering algorithms before exporting the final report.")
    st.stop()

# Offer quick Auto-K generation right from Report page if not yet computed
if auto_k_data is None and X is not None:
    if st.button("✨ Compute Auto-K Summary (K = 2..10) & Best Model Charts for Report", type="secondary"):
        with st.spinner("Evaluating K = 2..10 across all K-compatible algorithms..."):
            cur_results = dict(results)
            if "DBSCAN" not in cur_results:
                cur_results["DBSCAN"] = run_dbscan(X, y_true=y_true)
                st.session_state["algorithm_results"]["DBSCAN"] = cur_results["DBSCAN"]
            if "Mean Shift" not in cur_results:
                cur_results["Mean Shift"] = run_meanshift(X, y_true=y_true)
                st.session_state["algorithm_results"]["Mean Shift"] = cur_results["Mean Shift"]
            st.session_state["auto_k_data"] = run_auto_k_search(
                X,
                k_min=2,
                k_max=10,
                seed=seed,
                y_true=y_true,
                existing_non_k=cur_results,
            )
        st.rerun()

valid_sils = [
    (name, r["metrics"]["silhouette"])
    for name, r in results.items()
    if r["metrics"]["silhouette"] is not None
]
best_algo, best_sil = max(valid_sils, key=lambda x: x[1]) if valid_sils else ("None", None)

if auto_k_data and auto_k_data.get("recommendation"):
    rec = auto_k_data["recommendation"]
    k_phrase = f"with K = {rec['best_k']}" if rec.get("is_k_based") else f"discovering {rec['best_k']} clusters"
    conclusion_text = (
        f"On {st.session_state.get('dataset_name')}, automatic K evaluation (K = 2..10) identified "
        f"{rec['algorithm']} {k_phrase} as the best performing model (Composite Score = {rec['composite_score']:.3f}). "
        f"{rec['explanation']}"
    )
else:
    conclusion_text = (
        f"On {st.session_state.get('dataset_name')}, {best_algo} achieved the highest Silhouette score "
        f"({best_sil:.4f})."
        if best_sil is not None
        else f"Executed {len(results)} clustering models on {st.session_state.get('dataset_name')}."
    )

# Visualization target model selector for Figure 1 & Figure 3
viz_options = list(results.keys())
if auto_k_data:
    for a in auto_k_data.get("best_results_by_algo", {}).keys():
        if a not in viz_options:
            viz_options.append(a)

default_viz_name = (
    auto_k_data["recommendation"]["algorithm"]
    if auto_k_data and auto_k_data["recommendation"]["algorithm"] in viz_options
    else (best_algo if best_algo in viz_options else (viz_options[0] if viz_options else None))
)

c_auth, c_viz = st.columns([1.4, 1])
student_name = c_auth.text_input("Author / Student Name", value="Amine K.")
selected_viz_algo = (
    c_viz.selectbox(
        "Active Visualization Model for PDF Figures",
        viz_options,
        index=viz_options.index(default_viz_name) if default_viz_name in viz_options else 0,
    )
    if viz_options
    else None
)

# Merge best_results_by_algo fallback if user ran Auto-K without applying all runs manually
effective_results = dict(results)
if auto_k_data:
    for algo_n, b_res in auto_k_data.get("best_results_by_algo", {}).items():
        if algo_n not in effective_results:
            effective_results[algo_n] = b_res

c1, c2, c3 = st.columns(3)
with c1:
    pdf_bytes = generate_pdf_report(
        dataset_name=str(st.session_state.get("dataset_name")),
        raw_rows=len(raw_df),
        raw_cols=raw_df.shape[1],
        preprocessing_summary=pre_summary,
        algorithm_results=effective_results,
        conclusion_text=conclusion_text,
        student_name=student_name,
        auto_k_data=auto_k_data,
        scaled_matrix=X,
        selected_viz_algo=selected_viz_algo,
        supervised_split=sup_split,
        supervised_results=sup_results or None,
    )
    st.download_button(
        "Download PDF Report (with Embedded Charts)",
        data=pdf_bytes,
        file_name="TP4_Clustering_Report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
with c2:
    st.download_button(
        "Export CSV Metrics",
        data=export_metrics_csv(effective_results),
        file_name="clustering_metrics.csv",
        mime="text/csv",
        use_container_width=True,
    )
with c3:
    st.download_button(
        "Download Results (JSON)",
        data=export_results_json(
            str(st.session_state.get("dataset_name")),
            pre_summary,
            effective_results,
            auto_k_data=auto_k_data,
            supervised_split=sup_split,
            supervised_results=sup_results or None,
        ),
        file_name="clustering_results.json",
        mime="application/json",
        use_container_width=True,
    )

st.markdown("### 1. Project & Dataset Information")
st.write(
    f"**Dataset:** `{st.session_state.get('dataset_name')}` ({len(raw_df)} rows × {raw_df.shape[1]} columns) · "
    f"**Ground Truth:** `{st.session_state.get('ground_truth_col') or 'None (Unsupervised)'}`"
)

st.markdown("### 2. Preprocessing Steps")
st.json(pre_summary)

if auto_k_data and auto_k_data.get("recommendation"):
    rec = auto_k_data["recommendation"]
    st.markdown("### 3. Dynamic Best Performing Models (Algorithm + Optimal K)")
    st.success(
        f"★ **Recommended Model:** **{rec['algorithm']}** "
        f"({'K = ' + str(rec['best_k']) if rec.get('is_k_based') else str(rec['best_k']) + ' clusters'}) · "
        f"Composite Score = `{rec['composite_score']:.3f}` — {rec['explanation']}"
    )
    st.dataframe(auto_k_data["summary_df"].drop(columns=["Is K-Based"]).fillna("N/A"), use_container_width=True, hide_index=True)

st.markdown("### 4. Evaluation Metrics Comparison Table")
rows = []
for name, res in effective_results.items():
    m = res["metrics"]
    rows.append(
        {
            "Algorithm": name,
            "Parameters": str(res["params"]),
            "Clusters": res["n_clusters"],
            "Noise": res["noise_count"],
            "Silhouette": m["silhouette"] if m["silhouette"] is not None else "N/A",
            "Davies-Bouldin": m["davies_bouldin"] if m["davies_bouldin"] is not None else "N/A",
            "Calinski-Harabasz": m["calinski_harabasz"] if m["calinski_harabasz"] is not None else "N/A",
            "ARI": m["ari"] if m["ari"] is not None else "N/A",
            "NMI": m["nmi"] if m["nmi"] is not None else "N/A",
            "Time (ms)": res["execution_time_ms"],
        }
    )
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("### 5. Embedded Report Visualizations Preview")
if X is not None and selected_viz_algo and selected_viz_algo in effective_results:
    viz_res = effective_results[selected_viz_algo]
    pca_png = render_pca_report_figure_bytes(
        X,
        viz_res["labels"],
        f"{selected_viz_algo} ({viz_res['n_clusters']} clusters)",
        centroids=viz_res.get("centroids"),
    )
    st.image(pca_png, caption=f"Figure 1: ACP / PCA 2D Projection — {selected_viz_algo}", use_container_width=True)

if auto_k_data is not None:
    k_png = render_metrics_vs_k_bytes(auto_k_data)
    st.image(k_png, caption="Figure 2: Validation Metrics Across K = 2..10", use_container_width=True)

if effective_results and selected_viz_algo and selected_viz_algo in effective_results:
    comp_png = render_comparison_and_distribution_bytes(
        effective_results,
        selected_viz_algo,
        effective_results[selected_viz_algo]["labels"],
    )
    st.image(comp_png, caption=f"Figure 3: Silhouette Comparison & Cluster Distribution ({selected_viz_algo})", use_container_width=True)

if sup_split and sup_results:
    st.markdown("### 6. Supervised Learning Summary (KNN · C4.5 · CART)")
    sup_rec = recommend_best_supervised(sup_results)
    st.success(
        f"★ **Best Supervised Model:** **{sup_rec['best']['name']}** (Target: `{sup_split['target_col']}`, "
        f"{sup_split['task_type']}) — {sup_rec['explanation']}"
    )
    sup_png = render_supervised_report_figure_bytes(sup_split, sup_results)
    st.image(sup_png, caption=f"Figure 4: Supervised Comparison & Best Model Diagnostics ({sup_rec['best']['short_label']})", use_container_width=True)

st.markdown("### 7. Interpretation & Final Conclusion")
st.write(conclusion_text)
