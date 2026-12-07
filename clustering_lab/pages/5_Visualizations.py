from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.algorithms import K_COMPATIBLE_ALGORITHMS, run_auto_k_search
from modules.ui import apply_studio_theme
from modules.visualizations import (
    plot_2d_clusters,
    plot_3d_clusters,
    plot_cluster_histogram,
    plot_confusion_matrix,
    plot_dendrogram_figure,
    plot_elbow_curve,
    plot_knn_k_curve,
    plot_metrics_vs_k,
    plot_pca_2d,
    plot_regression_fit,
    plot_roc_curves,
    plot_silhouette_profile,
    plot_supervised_comparison,
)

apply_studio_theme("Visualizations", "Visualizations")

st.title("Interactive Machine Learning Visualizations")
st.caption(
    "Switch cleanly between Unsupervised Visualizations (PCA 2D, K-Curves, Elbow, Silhouette, Dendrograms) "
    "and Supervised Visualizations (Confusion Matrix, ROC Curves, Classification/Regression Diagnostics)."
)

viz_category = st.radio(
    "Visualization Category",
    ["Unsupervised Visualizations", "Supervised Visualizations"],
    horizontal=True,
)

if viz_category == "Supervised Visualizations":
    sup_split = st.session_state.get("supervised_split")
    sup_results = st.session_state.get("supervised_results", {})
    if not sup_split or not sup_results:
        st.warning("Train Supervised models (KNN, C4.5, CART) on the Supervised Learning page first.")
        if st.button("Go to Supervised Learning", type="primary"):
            st.switch_page("pages/8_Supervised_Learning.py")
        st.stop()

    st.info(
        f"**Target Variable:** `{sup_split['target_col']}` · **Task:** `{sup_split['task_type'].upper()}` · "
        f"**Split:** {sup_split['train_size']} train / {sup_split['test_size']} test ({int(round(sup_split['test_ratio']*100))}% test)"
    )
    model_choice = st.selectbox("Inspect Model", list(sup_results.keys()), key="sup_viz_model")
    active_m = sup_results[model_choice]

    if sup_split["task_type"] == "classification":
        c_left, c_right = st.columns(2)
        with c_left:
            if active_m.get("confusion_matrix") is not None:
                st.plotly_chart(
                    plot_confusion_matrix(active_m["confusion_matrix"], sup_split["class_labels"], active_m["name"]),
                    use_container_width=True,
                )
        with c_right:
            st.plotly_chart(plot_roc_curves(sup_results), use_container_width=True)

        st.plotly_chart(plot_supervised_comparison(sup_results, "classification"), use_container_width=True)
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            if active_m.get("y_actual"):
                st.plotly_chart(
                    plot_regression_fit(active_m["y_actual"], active_m["y_pred"], active_m["name"], sup_split["target_col"]),
                    use_container_width=True,
                )
            else:
                st.info(active_m.get("note") or "C4.5 supports Classification only. Select CART or KNN.")
        with c_right:
            st.plotly_chart(plot_supervised_comparison(sup_results, "regression"), use_container_width=True)

    if active_m.get("feature_importances"):
        st.subheader(f"Decision Tree Feature Importances — {active_m['short_label']}")
        st.dataframe(pd.DataFrame(active_m["feature_importances"]), use_container_width=True, hide_index=True)

    knn_res = sup_results.get("KNN", {})
    if knn_res.get("k_search"):
        st.plotly_chart(
            plot_knn_k_curve(knn_res["k_search"], int(knn_res.get("selected_k", 5)), sup_split["task_type"]),
            use_container_width=True,
        )
    st.stop()

results = st.session_state.get("algorithm_results", {})
auto_k_data = st.session_state.get("auto_k_data")
processed_df = st.session_state.get("processed_df")
X = st.session_state.get("scaled_matrix")
feature_names = st.session_state.get("feature_names", [])

if (not results and not auto_k_data) or processed_df is None or X is None:
    st.warning("Preprocess your dataset and run at least one algorithm (or Auto-K Search) first.")
    st.stop()

available_algos = list(results.keys())
if auto_k_data:
    for a in auto_k_data.get("best_results_by_algo", {}).keys():
        if a not in available_algos:
            available_algos.append(a)

rec = auto_k_data["recommendation"] if auto_k_data else None
best_badge = (
    f"★ Recommended: {rec['algorithm']} "
    f"({'K=' + str(rec['best_k']) if rec['is_k_based'] else str(rec['best_k']) + ' clusters'})"
    if rec
    else None
)
if best_badge:
    st.info(f"**{best_badge}** — {rec['explanation']}")

c1, c2, c3, c4 = st.columns(4)
default_algo_idx = (
    available_algos.index(rec["algorithm"])
    if rec and rec["algorithm"] in available_algos
    else 0
)
algo_choice = c1.selectbox("Algorithm", available_algos, index=default_algo_idx)
x_col = c2.selectbox("X-Axis Feature", feature_names, index=0)
y_col = c3.selectbox("Y-Axis Feature", feature_names, index=min(1, len(feature_names) - 1))
viz_type = c4.selectbox(
    "Visualization Type",
    [
        "All Charts",
        "PCA Visualization",
        "Metrics vs K (2..10)",
        "2D Scatter & Centroids",
        "3D Scatter",
        "Elbow Method Curve",
        "Silhouette Analysis",
        "Hierarchical Dendrogram",
        "Cluster Distribution Histogram",
    ],
)

# Optional K selector when Auto-K results exist for this K-compatible algorithm
selected_k_override = None
if auto_k_data and algo_choice in K_COMPATIBLE_ALGORITHMS:
    summary_df = auto_k_data["summary_df"]
    algo_best_k = int(summary_df.loc[summary_df["Algorithm"] == algo_choice, "Best K"].iloc[0])
    k_opts = sorted({k for (a, k) in auto_k_data["results_by_algo_k"].keys() if a == algo_choice})
    if k_opts:
        default_k_idx = k_opts.index(algo_best_k) if algo_best_k in k_opts else 0
        selected_k_override = st.select_slider(
            f"Inspect K for {algo_choice} (Algorithm Best K = {algo_best_k})",
            options=k_opts,
            value=k_opts[default_k_idx],
        )

if selected_k_override is not None and auto_k_data:
    res = auto_k_data["results_by_algo_k"][(algo_choice, selected_k_override)]
    active_k_label = f"K={selected_k_override}"
else:
    res = results.get(algo_choice) or auto_k_data["best_results_by_algo"][algo_choice]
    active_k_label = f"{res['n_clusters']} clusters"

is_best_highlighted = bool(
    rec
    and rec["algorithm"] == algo_choice
    and (not rec["is_k_based"] or selected_k_override is None or selected_k_override == rec["best_k"])
)
title_suffix = " · ★ Best Recommended Model" if is_best_highlighted else ""

labels = res["labels"]
scaled_df = pd.DataFrame(X, columns=feature_names)
centroids_df = (
    pd.DataFrame(res["centroids"], columns=feature_names)
    if res.get("centroids") is not None
    else None
)

if viz_type in ("All Charts", "PCA Visualization"):
    st.plotly_chart(
        plot_pca_2d(
            X,
            labels,
            f"Visualisation (projection ACP / PCA 2D) — {algo_choice} ({active_k_label}){title_suffix}",
            centroids=res.get("centroids"),
        ),
        use_container_width=True,
    )

if viz_type in ("All Charts", "Metrics vs K (2..10)"):
    st.subheader("Metrics Evolution Across K = 2..10")
    if auto_k_data:
        sweep_df = auto_k_data["sweep_df"]
        summary_df = auto_k_data["summary_df"]
        b_algo = rec["algorithm"] if rec and rec["is_k_based"] else None
        b_k = rec["best_k"] if rec and rec["is_k_based"] else None
        t_sil, t_db, t_ch = st.tabs(
            ["Silhouette Score (↑)", "Davies-Bouldin Index (↓)", "Calinski-Harabasz Index (↑)"]
        )
        with t_sil:
            st.plotly_chart(
                plot_metrics_vs_k(sweep_df, "Silhouette", "Silhouette Score vs K (Higher is Better)", b_algo, b_k, summary_df),
                use_container_width=True,
            )
        with t_db:
            st.plotly_chart(
                plot_metrics_vs_k(sweep_df, "Davies-Bouldin", "Davies-Bouldin Index vs K (Lower is Better)", b_algo, b_k, summary_df),
                use_container_width=True,
            )
        with t_ch:
            st.plotly_chart(
                plot_metrics_vs_k(sweep_df, "Calinski-Harabasz", "Calinski-Harabasz Index vs K (Higher is Better)", b_algo, b_k, summary_df),
                use_container_width=True,
            )
    else:
        if st.button("✨ Run Auto-K Search (2..10) to Generate K-Curves", type="primary"):
            with st.spinner("Evaluating K = 2..10 across all K-compatible algorithms..."):
                st.session_state["auto_k_data"] = run_auto_k_search(
                    X,
                    k_min=2,
                    k_max=10,
                    seed=st.session_state.get("random_seed", 42),
                    y_true=st.session_state.get("ground_truth_array"),
                    existing_non_k=results,
                )
            st.rerun()

if viz_type in ("All Charts", "2D Scatter & Centroids"):
    st.plotly_chart(
        plot_2d_clusters(scaled_df, x_col, y_col, labels, centroids_df, f"{algo_choice} ({active_k_label}) — 2D Cluster Scatter{title_suffix}"),
        use_container_width=True,
    )

if viz_type in ("All Charts", "3D Scatter"):
    if len(feature_names) >= 3:
        z_col = st.selectbox("Z-Axis Feature", feature_names, index=min(2, len(feature_names) - 1))
        st.plotly_chart(
            plot_3d_clusters(scaled_df, x_col, y_col, z_col, labels, f"{algo_choice} ({active_k_label}) — 3D Cluster Scatter"),
            use_container_width=True,
        )
    else:
        st.info("3D scatter requires at least 3 features.")

if viz_type in ("All Charts", "Elbow Method Curve"):
    elbow_data = res.get("elbow")
    if elbow_data:
        st.plotly_chart(
            plot_elbow_curve(
                elbow_data,
                algo_name=algo_choice,
                active_k=res.get("n_clusters"),
                elbow_mode=res.get("elbow_mode", "wcss"),
                eps=res.get("elbow_eps") or res.get("params", {}).get("eps"),
                min_samples=int(res.get("elbow_min_samples") or res.get("params", {}).get("min_samples") or 5),
            ),
            use_container_width=True,
        )
    else:
        st.info(f"Elbow curve not available for {algo_choice}.")

if viz_type in ("All Charts", "Silhouette Analysis"):
    sil_fig = plot_silhouette_profile(X, labels)
    if sil_fig is not None:
        st.plotly_chart(sil_fig, use_container_width=True)
    else:
        st.info("Silhouette profile requires at least 2 valid non-noise clusters.")

if viz_type in ("All Charts", "Hierarchical Dendrogram"):
    linkage_method = res.get("params", {}).get("linkage") or results.get("AGNES", {}).get("params", {}).get("linkage", "average")
    metric_name = res.get("params", {}).get("metric", "euclidean")
    fig_dend = plot_dendrogram_figure(
        X,
        linkage_method=linkage_method,
        labels=labels,
        algo_name=algo_choice,
        n_clusters=max(1, int(res.get("n_clusters", 3))),
        metric=metric_name,
    )
    st.pyplot(fig_dend)

if viz_type in ("All Charts", "Cluster Distribution Histogram"):
    st.plotly_chart(plot_cluster_histogram(labels, algo_name=algo_choice), use_container_width=True)
