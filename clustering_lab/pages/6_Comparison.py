from __future__ import annotations

from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.algorithms import (
    K_COMPATIBLE_ALGORITHMS,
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
from modules.visualizations import plot_metrics_vs_k

apply_studio_theme("Unsupervised Comparison", "Comparison")

st.title("Unsupervised Comparison Benchmark")
st.caption(
    "Category 1 (Unsupervised Only): Compare K-Means, K-Medoids, DBSCAN, AGNES, and DIANA strictly on internal clustering metrics "
    "(Silhouette ↑, Davies-Bouldin ↓, Calinski-Harabasz ↑, Noise Points, Runtime)."
)

CORE_UNSUPERVISED = ("K-Means", "K-Medoids", "DBSCAN", "AGNES", "DIANA")
include_extra = st.checkbox("Include Hierarchical, Mean Shift & GMM (+ Show All 8)", value=False)

X = st.session_state.get("scaled_matrix")
y_true = st.session_state.get("ground_truth_array")
seed = st.session_state.get("random_seed", 42)
results = st.session_state.get("algorithm_results", {})
auto_k_data = st.session_state.get("auto_k_data")
db_opt = st.session_state.get("dbscan_opt_data")

if X is None:
    st.warning("Load and preprocess a dataset first.")
    st.stop()

top_c1, top_c2, top_c3 = st.columns([1.8, 1, 1])
with top_c1:
    st.info(
        "**Unsupervised Scale:** Higher **Silhouette** ([-1, 1]) and **Calinski-Harabasz** indicate tighter separation; "
        "**lower Davies-Bouldin** indicates minimal cluster overlap. Supervised metrics are never mixed here."
    )
with top_c2:
    if st.button("✨ Auto-Detect Best K (2..10)", type="primary", use_container_width=True):
        with st.spinner("Evaluating K = 2..10 across K-compatible clustering algorithms..."):
            cur_results = dict(results)
            if "DBSCAN" not in cur_results:
                db_opt_run = optimize_dbscan(X, y_true=y_true)
                st.session_state["dbscan_opt_data"] = db_opt_run
                cur_results["DBSCAN"] = db_opt_run["best_result"]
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
with top_c3:
    if st.button("🎯 Optimize DBSCAN (eps, min)", type="secondary", use_container_width=True):
        with st.spinner("Sweeping DBSCAN eps × min_samples..."):
            db_opt_run = optimize_dbscan(X, y_true=y_true)
            st.session_state["dbscan_opt_data"] = db_opt_run
            st.session_state["algorithm_results"]["DBSCAN"] = db_opt_run["best_result"]
        st.rerun()

auto_k_data = st.session_state.get("auto_k_data")
if auto_k_data:
    rec = auto_k_data["recommendation"]
    sweep_df = auto_k_data["sweep_df"]
    summary_df = auto_k_data["summary_df"]

    with st.container(border=True):
        rc1, rc2 = st.columns([2.5, 1])
        with rc1:
            st.subheader(
                f"★ Auto-Recommended Best Model: {rec['algorithm']} "
                f"({'K = ' + str(rec['best_k']) if rec['is_k_based'] else str(rec['best_k']) + ' clusters'})"
            )
            st.write(rec["explanation"])
        with rc2:
            st.metric("Composite Score", f"{rec['composite_score']:.3f}")
            if st.button("Apply Best Model", type="primary", use_container_width=True):
                if rec.get("result") is not None:
                    st.session_state["algorithm_results"][rec["algorithm"]] = rec["result"]
                    st.session_state["manual_model_choice"] = {
                        "algorithm": rec["algorithm"],
                        "k": rec["best_k"],
                    }
                    st.success(f"Applied {rec['algorithm']} ({'K=' + str(rec['best_k']) if rec['is_k_based'] else 'active'}) to session results.")
                    st.rerun()

    st.subheader("Optimal K per Algorithm (Auto-Search K = 2..10)")
    st.dataframe(summary_df.drop(columns=["Is K-Based"]).fillna("N/A"), use_container_width=True, hide_index=True)

    st.subheader("Validation Metrics vs K (2..10)")
    b_algo = rec["algorithm"] if rec["is_k_based"] else None
    b_k = rec["best_k"] if rec["is_k_based"] else None
    t1, t2, t3 = st.tabs(["Silhouette Score (↑)", "Davies-Bouldin Index (↓)", "Calinski-Harabasz Index (↑)"])
    with t1:
        st.plotly_chart(
            plot_metrics_vs_k(sweep_df, "Silhouette", "Silhouette Score vs K (Best K & Best Algorithm Highlighted)", b_algo, b_k, summary_df),
            use_container_width=True,
        )
    with t2:
        st.plotly_chart(
            plot_metrics_vs_k(sweep_df, "Davies-Bouldin", "Davies-Bouldin Index vs K (Lower is Better)", b_algo, b_k, summary_df),
            use_container_width=True,
        )
    with t3:
        st.plotly_chart(
            plot_metrics_vs_k(sweep_df, "Calinski-Harabasz", "Calinski-Harabasz Index vs K (Higher is Better)", b_algo, b_k, summary_df),
            use_container_width=True,
        )

    with st.expander("Inspect Detailed Evaluation Across K = 2..10"):
        inspect_algo = st.selectbox("Select Algorithm to Inspect", list(K_COMPATIBLE_ALGORITHMS), key="inspect_k_algo")
        algo_k_table = sweep_df[sweep_df["Algorithm"] == inspect_algo].drop(columns=["Algorithm"]).fillna("N/A")
        st.dataframe(algo_k_table, use_container_width=True, hide_index=True)

# Manual Model & K Selection
with st.container(border=True):
    st.subheader("Manual Algorithm & K Selection")
    st.caption("Override or test any specific algorithm and K value manually, and apply it to Visualizations & Report.")
    all_algos = list(K_COMPATIBLE_ALGORITHMS) + ["DBSCAN", "Mean Shift"]
    m1, m2, m3 = st.columns([1.4, 1, 1])
    man_algo = m1.selectbox("Choose Algorithm", all_algos, key="man_algo")
    if man_algo in K_COMPATIBLE_ALGORITHMS:
        man_k = m2.slider("Select K", 2, 10, 3, key="man_k")
    else:
        man_k = None
        m2.info("Density-based (automatic cluster count)")

    with m3:
        st.write("")
        apply_manual = st.button("Run & Apply Manual Selection", type="secondary", use_container_width=True)

    if apply_manual:
        if auto_k_data and man_k is not None and (man_algo, man_k) in auto_k_data["results_by_algo_k"]:
            man_res = auto_k_data["results_by_algo_k"][(man_algo, man_k)]
        elif man_algo == "K-Means":
            man_res = run_kmeans(X, k=man_k, seed=seed, y_true=y_true)
        elif man_algo == "K-Medoids":
            man_res = run_kmedoids(X, k=man_k, seed=seed, y_true=y_true)
        elif man_algo == "Hierarchical":
            man_res = run_hierarchical(X, n_clusters=man_k, y_true=y_true)
        elif man_algo == "AGNES":
            man_res = run_agnes(X, n_clusters=man_k, y_true=y_true)
        elif man_algo == "DIANA":
            man_res = run_diana(X, n_clusters=man_k, y_true=y_true)
        elif man_algo == "GMM":
            man_res = run_gmm(X, n_components=man_k, seed=seed, y_true=y_true)
        elif man_algo == "DBSCAN":
            man_res = run_dbscan(X, y_true=y_true)
        else:
            man_res = run_meanshift(X, y_true=y_true)

        st.session_state["algorithm_results"][man_algo] = man_res
        st.session_state["manual_model_choice"] = {"algorithm": man_algo, "k": man_res["n_clusters"]}
        st.session_state["experiments"].insert(
            0,
            {
                "Timestamp": datetime.now().strftime("%H:%M:%S"),
                "Dataset": st.session_state.get("dataset_name"),
                "Algorithm": man_algo,
                "Clusters": man_res["n_clusters"],
                "Noise": man_res["noise_count"],
                "Silhouette": man_res["metrics"]["silhouette"] if man_res["metrics"]["silhouette"] is not None else "N/A",
                "Time (ms)": man_res["execution_time_ms"],
                "Status": "Manual Selection",
            },
        )
        st.success(
            f"Applied **{man_algo}** ({man_res['n_clusters']} clusters) — "
            f"Silhouette: {man_res['metrics']['silhouette'] if man_res['metrics']['silhouette'] is not None else 'N/A'}"
        )
        results = st.session_state["algorithm_results"]

if not results:
    st.warning("Execute clustering algorithms or run Auto-K Search above to view the full comparison matrix.")
    st.stop()

if db_opt:
    be = db_opt["best_entry"]
    st.info(
        f"**DBSCAN Optimal Tuning:** `eps = {db_opt['best_eps']}`, `min_samples = {db_opt['best_min_samples']}` → "
        f"**{be['Clusters']}** clusters, **{be['Noise Points']}** noise points, Silhouette = **{be['Silhouette']}**."
    )

visible_results = {
    k: v for k, v in results.items() if include_extra or k in CORE_UNSUPERVISED
}
rows = []
for name, res in visible_results.items():
    m = res["metrics"]
    rows.append(
        {
            "Algorithm": name,
            "Clusters": res["n_clusters"],
            "Noise Points": res["noise_count"],
            "Silhouette": m["silhouette"],
            "Davies-Bouldin": m["davies_bouldin"],
            "Calinski-Harabasz": m["calinski_harabasz"],
            "Execution Time (ms)": res["execution_time_ms"],
        }
    )

raw_df = pd.DataFrame(rows)
display_df = raw_df.fillna("N/A")
st.subheader("Executed Unsupervised Algorithms Comparison Table")
st.dataframe(display_df, use_container_width=True, hide_index=True)

# Best per unsupervised metric
best_col1, best_col2, best_col3 = st.columns(3)
valid_sil = raw_df.dropna(subset=["Silhouette"])
if not valid_sil.empty:
    best_sil_row = valid_sil.loc[valid_sil["Silhouette"].idxmax()]
    best_col1.metric("Best Silhouette ↑", best_sil_row["Algorithm"], f"{best_sil_row['Silhouette']:.4f}")
else:
    best_col1.metric("Best Silhouette ↑", "N/A", "Insufficient clusters")

valid_db = raw_df.dropna(subset=["Davies-Bouldin"])
if not valid_db.empty:
    best_db_row = valid_db.loc[valid_db["Davies-Bouldin"].idxmin()]
    best_col2.metric("Best Davies-Bouldin ↓", best_db_row["Algorithm"], f"{best_db_row['Davies-Bouldin']:.4f}")
else:
    best_col2.metric("Best Davies-Bouldin ↓", "N/A", "Insufficient clusters")

fastest_row = raw_df.loc[raw_df["Execution Time (ms)"].idxmin()]
best_col3.metric("Fastest Execution ↓", fastest_row["Algorithm"], f"{fastest_row['Execution Time (ms)']} ms")

bar_df = raw_df.dropna(subset=["Silhouette"])
if not bar_df.empty:
    fig_bar = px.bar(
        bar_df,
        x="Algorithm",
        y="Silhouette",
        color="Algorithm",
        title="Unsupervised Silhouette Score Comparison (Higher is Better)",
        color_discrete_sequence=["#8B5CF6", "#22D3EE", "#F59E0B", "#10B981", "#F472B6", "#60A5FA", "#A78BFA", "#34D399"],
    )
    fig_bar.update_layout(paper_bgcolor="#151E30", plot_bgcolor="#0B1120", font=dict(color="#F1F5F9"))
    st.plotly_chart(fig_bar, use_container_width=True)

if not valid_sil.empty:
    st.subheader("Unsupervised Performance Ranking")
    ranked = valid_sil.sort_values(by="Silhouette", ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1
    st.dataframe(ranked[["Algorithm", "Clusters", "Noise Points", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Execution Time (ms)"]], use_container_width=True)
    st.success(f"Recommended Active Unsupervised Model: **{ranked.iloc[0]['Algorithm']}** achieves the strongest internal clustering validation balance.")
