from __future__ import annotations

from datetime import datetime
import streamlit as st

from modules.algorithms import (
    optimize_dbscan,
    run_agnes,
    run_auto_k_search,
    run_dbscan,
    run_diana,
    run_gmm,
    run_hierarchical,
    run_kmeans,
    run_kmedoids,
    run_meanshift,
)
from modules.ui import apply_studio_theme

apply_studio_theme("Unsupervised Learning", "Algorithms")

st.title("Unsupervised Learning (Clustering Algorithms)")
st.caption(
    "Category 1 (Unsupervised Only): K-Means, K-Medoids, DBSCAN, AGNES, DIANA (+ Hierarchical, Mean Shift, GMM). "
    "Auto-detect Best K (2..10) for K-based models and optimize (eps, min_samples) directly for DBSCAN."
)

X = st.session_state.get("scaled_matrix")
if X is None:
    st.warning("Run Data Preprocessing before executing clustering algorithms.")
    st.stop()

y_true = st.session_state.get("ground_truth_array")
seed = st.session_state.get("random_seed", 42)


def _record_result(name: str, res: dict) -> None:
    st.session_state["algorithm_results"][name] = res
    st.session_state["experiments"].insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Dataset": st.session_state.get("dataset_name"),
            "Algorithm": name,
            "Clusters": res["n_clusters"],
            "Noise": res["noise_count"],
            "Silhouette": res["metrics"]["silhouette"] if res["metrics"]["silhouette"] is not None else "N/A",
            "Time (ms)": res["execution_time_ms"],
            "Status": res["status"],
        },
    )


# Batch, Auto-K & DBSCAN Optimizer Action Bar
bar_c1, bar_c2, bar_c3 = st.columns(3)
with bar_c1:
    run_all_clicked = st.button("▶ Run All Clustering Algorithms", type="primary", use_container_width=True)
with bar_c2:
    auto_k_clicked = st.button("✨ Auto-Detect Best K (2..10) & Best Model", type="secondary", use_container_width=True)
with bar_c3:
    opt_dbscan_clicked = st.button("🎯 Optimize DBSCAN (eps & min_samples)", type="secondary", use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("1. K-Means")
        st.caption("Centroid-based partitioning minimizing within-cluster sum of squares.")
        km_k = st.slider("Number of clusters (K)", 2, 10, 3, key="km_k")
        km_init = st.selectbox("Initialization method", ["k-means++", "random"], key="km_init")
        km_iter = st.number_input("Maximum iterations", 50, 1000, 300, step=50, key="km_iter")
        if st.button("Run K-Means", type="primary", use_container_width=True):
            try:
                res = run_kmeans(X, k=km_k, init_method=km_init, max_iter=km_iter, seed=seed, y_true=y_true)
                _record_result("K-Means", res)
                st.success(f"K-Means completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

with col2:
    with st.container(border=True):
        st.subheader("2. K-Medoids (PAM)")
        st.caption("Medoid-based partitioning robust to outliers using real sample representatives.")
        kmed_k = st.slider("Number of clusters (K)", 2, 10, 3, key="kmed_k")
        kmed_metric = st.selectbox("Distance metric", ["euclidean", "manhattan", "cosine"], key="kmed_metric")
        kmed_iter = st.number_input("Maximum iterations", 20, 500, 100, step=20, key="kmed_iter")
        if st.button("Run K-Medoids", type="primary", use_container_width=True):
            try:
                res = run_kmedoids(X, k=kmed_k, metric=kmed_metric, max_iter=kmed_iter, seed=seed, y_true=y_true)
                _record_result("K-Medoids", res)
                st.success(f"K-Medoids completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

col3, col4 = st.columns(2)

with col3:
    with st.container(border=True):
        st.subheader("3. Hierarchical Clustering")
        st.caption("Agglomerative bottom-up merging with linkage tree construction.")
        hc_k = st.slider("Number of clusters", 2, 10, 3, key="hc_k")
        hc_link = st.selectbox("Linkage method", ["ward", "complete", "average", "single"], key="hc_link")
        hc_metric = st.selectbox(
            "Distance metric",
            ["euclidean", "manhattan", "cosine"],
            disabled=(hc_link == "ward"),
            key="hc_metric",
        )
        if st.button("Run Hierarchical", type="primary", use_container_width=True):
            try:
                res = run_hierarchical(X, n_clusters=hc_k, linkage_method=hc_link, metric=hc_metric, y_true=y_true)
                _record_result("Hierarchical", res)
                st.success(f"Hierarchical completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

with col4:
    with st.container(border=True):
        st.subheader("4. AGNES (Agglomerative Nesting)")
        st.caption("Bottom-up hierarchical clustering (Kaufman & Rousseeuw) with Agglomerative Coefficient.")
        ag_k = st.slider("Number of clusters", 2, 10, 3, key="ag_k")
        ag_link = st.selectbox("Linkage method", ["average", "complete", "single", "ward"], key="ag_link")
        ag_metric = st.selectbox(
            "Distance metric",
            ["euclidean", "manhattan", "cosine"],
            disabled=(ag_link == "ward"),
            key="ag_metric",
        )
        if st.button("Run AGNES", type="primary", use_container_width=True):
            try:
                res = run_agnes(X, n_clusters=ag_k, linkage_method=ag_link, metric=ag_metric, y_true=y_true)
                _record_result("AGNES", res)
                st.success(
                    f"AGNES completed in {res['execution_time_ms']} ms "
                    f"({res['n_clusters']} clusters, AC={res['agglomerative_coeff']})."
                )
            except Exception as exc:
                st.error(str(exc))

col5, col6 = st.columns(2)

with col5:
    with st.container(border=True):
        st.subheader("5. DIANA (Divisive Analysis)")
        st.caption("Top-down divisive hierarchical splitting isolating high-dissimilarity splinter clusters.")
        di_k = st.slider("Number of clusters", 2, 10, 3, key="di_k")
        di_crit = st.selectbox("Split criterion", ["diameter", "dispersion"], key="di_crit")
        di_metric = st.selectbox("Distance metric", ["euclidean", "manhattan", "cosine"], key="di_metric")
        if st.button("Run DIANA", type="primary", use_container_width=True):
            try:
                res = run_diana(X, n_clusters=di_k, metric=di_metric, split_criterion=di_crit, y_true=y_true)
                _record_result("DIANA", res)
                st.success(f"DIANA completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

with col6:
    with st.container(border=True):
        st.subheader("6. DBSCAN")
        st.caption("Density-based spatial clustering detecting arbitrary shapes and outliers.")
        db_eps = st.slider("Epsilon (eps)", 0.1, 3.0, 0.6, step=0.05, key="db_eps")
        db_min = st.number_input("Minimum samples", 2, 50, 5, key="db_min")
        db_metric = st.selectbox("Distance metric", ["euclidean", "manhattan", "cosine"], key="db_metric")
        if st.button("Run DBSCAN", type="primary", use_container_width=True):
            try:
                res = run_dbscan(X, eps=db_eps, min_samples=db_min, metric=db_metric, y_true=y_true)
                _record_result("DBSCAN", res)
                st.success(
                    f"DBSCAN completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters, {res['noise_count']} noise points)."
                )
            except Exception as exc:
                st.error(str(exc))

col7, col8 = st.columns(2)

with col7:
    with st.container(border=True):
        st.subheader("7. Mean Shift")
        st.caption("Non-parametric mode-seeking algorithm using kernel density estimation.")
        ms_bw = st.slider("Bandwidth", 0.3, 3.5, 1.3, step=0.1, key="ms_bw")
        ms_bin = st.checkbox("Cluster bin seeding", value=True, key="ms_bin")
        if st.button("Run Mean Shift", type="primary", use_container_width=True):
            try:
                res = run_meanshift(X, bandwidth=ms_bw, bin_seeding=ms_bin, y_true=y_true)
                _record_result("Mean Shift", res)
                st.success(f"Mean Shift completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

with col8:
    with st.container(border=True):
        st.subheader("8. Gaussian Mixture Model (GMM)")
        st.caption("Probabilistic soft-clustering via Expectation-Maximization.")
        gmm_n = st.slider("Number of components", 2, 10, 3, key="gmm_n")
        gmm_cov = st.selectbox("Covariance type", ["full", "tied", "diag", "spherical"], key="gmm_cov")
        gmm_iter = st.number_input("Maximum iterations", 20, 500, 100, step=20, key="gmm_iter")
        if st.button("Run GMM", type="primary", use_container_width=True):
            try:
                res = run_gmm(X, n_components=gmm_n, covariance_type=gmm_cov, max_iter=gmm_iter, seed=seed, y_true=y_true)
                _record_result("GMM", res)
                st.success(f"GMM completed in {res['execution_time_ms']} ms ({res['n_clusters']} clusters).")
            except Exception as exc:
                st.error(str(exc))

if run_all_clicked:
    with st.spinner("Executing all 8 clustering algorithms..."):
        _record_result("K-Means", run_kmeans(X, k=km_k, init_method=km_init, max_iter=km_iter, seed=seed, y_true=y_true))
        _record_result("K-Medoids", run_kmedoids(X, k=kmed_k, metric=kmed_metric, max_iter=kmed_iter, seed=seed, y_true=y_true))
        _record_result("Hierarchical", run_hierarchical(X, n_clusters=hc_k, linkage_method=hc_link, metric=hc_metric, y_true=y_true))
        _record_result("AGNES", run_agnes(X, n_clusters=ag_k, linkage_method=ag_link, metric=ag_metric, y_true=y_true))
        _record_result("DIANA", run_diana(X, n_clusters=di_k, metric=di_metric, split_criterion=di_crit, y_true=y_true))
        _record_result("DBSCAN", run_dbscan(X, eps=db_eps, min_samples=db_min, metric=db_metric, y_true=y_true))
        _record_result("Mean Shift", run_meanshift(X, bandwidth=ms_bw, bin_seeding=ms_bin, y_true=y_true))
        _record_result("GMM", run_gmm(X, n_components=gmm_n, covariance_type=gmm_cov, max_iter=gmm_iter, seed=seed, y_true=y_true))
    st.success("All 8 clustering algorithms executed successfully.")
    st.rerun()

if auto_k_clicked:
    with st.spinner("Testing K = 2..10 across all K-compatible algorithms..."):
        # Ensure non-K models are also evaluated if not already in session
        cur_results = dict(st.session_state["algorithm_results"])
        if "DBSCAN" not in cur_results:
            cur_results["DBSCAN"] = run_dbscan(X, eps=db_eps, min_samples=db_min, metric=db_metric, y_true=y_true)
            _record_result("DBSCAN", cur_results["DBSCAN"])
        if "Mean Shift" not in cur_results:
            cur_results["Mean Shift"] = run_meanshift(X, bandwidth=ms_bw, bin_seeding=ms_bin, y_true=y_true)
            _record_result("Mean Shift", cur_results["Mean Shift"])

        overrides = {
            "K-Means": {"init_method": km_init, "max_iter": km_iter},
            "K-Medoids": {"metric": kmed_metric, "max_iter": kmed_iter},
            "Hierarchical": {"linkage_method": hc_link, "metric": hc_metric},
            "AGNES": {"linkage_method": ag_link, "metric": ag_metric},
            "DIANA": {"metric": di_metric, "split_criterion": di_crit},
            "GMM": {"covariance_type": gmm_cov, "max_iter": gmm_iter},
        }
        auto_k_data = run_auto_k_search(
            X,
            k_min=2,
            k_max=10,
            seed=seed,
            y_true=y_true,
            existing_non_k=cur_results,
            params_overrides=overrides,
        )
        st.session_state["auto_k_data"] = auto_k_data
    st.success("Auto-K Search (K = 2..10) completed! Optimal K detected for every algorithm.")
    st.rerun()

if opt_dbscan_clicked:
    with st.spinner("Optimizing DBSCAN eps and min_samples directly (without searching K)..."):
        db_opt = optimize_dbscan(X, metric=db_metric, y_true=y_true)
        st.session_state["dbscan_opt_data"] = db_opt
        _record_result("DBSCAN", db_opt["best_result"])
    st.success(
        f"DBSCAN optimized: eps={db_opt['best_eps']}, min_samples={db_opt['best_min_samples']} "
        f"({db_opt['best_result']['n_clusters']} clusters, {db_opt['best_result']['noise_count']} noise)."
    )
    st.rerun()

db_opt = st.session_state.get("dbscan_opt_data")
if db_opt:
    with st.container(border=True):
        st.subheader(
            f"DBSCAN Parameter Optimization — Optimal ε = {db_opt['best_eps']}, min_samples = {db_opt['best_min_samples']}"
        )
        be = db_opt["best_entry"]
        st.info(
            f"Clusters: **{be['Clusters']}** | Noise Points: **{be['Noise Points']}** | "
            f"Silhouette: **{be['Silhouette'] if be['Silhouette'] is not None else 'N/A'}** | "
            f"Davies-Bouldin: **{be['Davies-Bouldin'] if be['Davies-Bouldin'] is not None else 'N/A'}**"
        )
        with st.expander("View DBSCAN (eps × min_samples) Grid Sweep"):
            st.dataframe(db_opt["candidates_df"].fillna("N/A"), use_container_width=True, hide_index=True)

auto_k_data = st.session_state.get("auto_k_data")
if auto_k_data:
    rec = auto_k_data["recommendation"]
    with st.container(border=True):
        h_left, h_right = st.columns([2.2, 1])
        with h_left:
            st.subheader("Auto-K Search Results (K = 2..10)")
            st.success(
                f"★ **Recommended Model:** **{rec['algorithm']}** "
                f"({'K = ' + str(rec['best_k']) if rec['is_k_based'] else str(rec['best_k']) + ' clusters'}) — "
                f"{rec['explanation']}"
            )
        with h_right:
            if st.button("Apply Best K to All Algorithms", type="primary", use_container_width=True):
                for algo_name, best_res in auto_k_data["best_results_by_algo"].items():
                    _record_result(algo_name, best_res)
                st.success("Applied optimal K results to all K-compatible algorithms.")
                st.rerun()

        st.dataframe(auto_k_data["summary_df"].drop(columns=["Is K-Based"]).fillna("N/A"), use_container_width=True, hide_index=True)

if st.session_state["algorithm_results"]:
    st.subheader("Executed Algorithms Summary")
    for name, res in st.session_state["algorithm_results"].items():
        st.write(
            f"**{name}** — Status: {res['status']} | Clusters: {res['n_clusters']} | "
            f"Noise: {res['noise_count']} | Time: {res['execution_time_ms']} ms | "
            f"Silhouette: {res['metrics']['silhouette'] if res['metrics']['silhouette'] is not None else 'N/A'}"
        )
