from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

CLUSTER_PALETTE = [
    "#8B5CF6",
    "#22D3EE",
    "#F59E0B",
    "#10B981",
    "#F472B6",
    "#60A5FA",
    "#A78BFA",
    "#34D399",
]


def _style_plotly(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        paper_bgcolor="#151E30",
        plot_bgcolor="#0B1120",
        font=dict(color="#F1F5F9", family="Inter, sans-serif"),
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plot_2d_clusters(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    labels: np.ndarray,
    centroids_df: Optional[pd.DataFrame] = None,
    title: str = "2D Cluster Scatter",
) -> go.Figure:
    plot_df = df.copy()
    plot_df["Cluster"] = ["Noise (-1)" if int(lbl) == -1 else f"Cluster {int(lbl)}" for lbl in labels]
    color_map = {"Noise (-1)": "#F43F5E"}
    for idx, cname in enumerate(sorted([c for c in plot_df["Cluster"].unique() if c != "Noise (-1)"])):
        color_map[cname] = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color="Cluster",
        color_discrete_map=color_map,
        opacity=0.88,
    )
    if centroids_df is not None and not centroids_df.empty and x_col in centroids_df.columns and y_col in centroids_df.columns:
        fig.add_trace(
            go.Scatter(
                x=centroids_df[x_col],
                y=centroids_df[y_col],
                mode="markers",
                name="Centroids",
                marker=dict(symbol="diamond", size=13, color="#FFFFFF", line=dict(width=2, color="#8B5CF6")),
            )
        )
    return _style_plotly(fig, title)


def plot_3d_clusters(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    z_col: str,
    labels: np.ndarray,
    title: str = "3D Cluster Scatter",
) -> go.Figure:
    plot_df = df.copy()
    plot_df["Cluster"] = ["Noise (-1)" if int(lbl) == -1 else f"Cluster {int(lbl)}" for lbl in labels]
    color_map = {"Noise (-1)": "#F43F5E"}
    for idx, cname in enumerate(sorted([c for c in plot_df["Cluster"].unique() if c != "Noise (-1)"])):
        color_map[cname] = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]

    fig = px.scatter_3d(
        plot_df,
        x=x_col,
        y=y_col,
        z=z_col,
        color="Cluster",
        color_discrete_map=color_map,
        opacity=0.85,
    )
    return _style_plotly(fig, title)


def plot_pca_2d(
    X: np.ndarray,
    labels: np.ndarray,
    title: str = "Visualisation (projection ACP 2D)",
    centroids: Optional[np.ndarray] = None,
) -> go.Figure:
    n_components = min(2, X.shape[1])
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(X)
    x_vals = coords[:, 0]
    y_vals = coords[:, 1] if n_components > 1 else np.zeros(len(coords))

    counts = pd.Series(labels).value_counts().to_dict()
    fig = go.Figure()

    unique_labels = sorted(np.unique(labels))
    for lbl in unique_labels:
        mask = labels == lbl
        if int(lbl) == -1:
            name = f"Noise ({counts.get(lbl, 0)})"
            color = "#F43F5E"
        else:
            name = f"Cluster {int(lbl)} ({counts.get(lbl, 0)})"
            color = CLUSTER_PALETTE[int(lbl) % len(CLUSTER_PALETTE)]

        fig.add_trace(
            go.Scatter(
                x=x_vals[mask],
                y=y_vals[mask],
                mode="markers",
                name=name,
                marker=dict(size=8, color=color, opacity=0.9),
            )
        )

    if centroids is not None and len(centroids) > 0:
        c_coords = pca.transform(centroids)
        cx = c_coords[:, 0]
        cy = c_coords[:, 1] if n_components > 1 else np.zeros(len(c_coords))
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode="markers",
                name="white = centroids",
                marker=dict(
                    symbol="circle",
                    size=15,
                    color="#FFFFFF",
                    line=dict(width=2.8, color="#0F172A"),
                ),
            )
        )

    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, title_text="")
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, title_text="")
    fig = _style_plotly(fig, title)
    fig.update_layout(
        annotations=[
            dict(
                text="PC2",
                xref="paper",
                yref="paper",
                x=0.01,
                y=0.99,
                showarrow=False,
                font=dict(color="#94A3B8", size=12),
            ),
            dict(
                text="PC1",
                xref="paper",
                yref="paper",
                x=0.99,
                y=0.02,
                showarrow=False,
                font=dict(color="#94A3B8", size=12),
            ),
        ],
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="left", x=0),
    )
    return fig


def plot_elbow_curve(
    elbow: Dict[int, float],
    algo_name: str = "K-Means",
    active_k: Optional[int] = None,
    elbow_mode: str = "wcss",
    eps: Optional[float] = None,
    min_samples: int = 5,
) -> go.Figure:
    ks = sorted(elbow.keys())
    vals = [elbow[k] for k in ks]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=ks,
                y=vals,
                mode="lines+markers",
                name="k-NN Distance" if elbow_mode == "kdist" else f"{algo_name} WCSS",
                line=dict(color="#8B5CF6", width=3),
                marker=dict(size=6 if elbow_mode == "kdist" else 8, color="#22D3EE"),
            )
        ]
    )
    if elbow_mode == "kdist":
        if eps is not None:
            fig.add_hline(
                y=float(eps),
                line_dash="dash",
                line_color="#22D3EE",
                annotation_text=f"Active ε = {float(eps):.2f}",
                annotation_font_color="#22D3EE",
            )
        fig.update_xaxes(title_text="Sorted Sample Rank")
        fig.update_yaxes(title_text=f"{min_samples}-NN Distance")
        return _style_plotly(fig, f"DBSCAN k-Distance Elbow Curve (min_samples={min_samples})")

    if active_k is not None and active_k in elbow:
        fig.add_trace(
            go.Scatter(
                x=[int(active_k)],
                y=[elbow[int(active_k)]],
                mode="markers+text",
                name=f"Active k={active_k}",
                text=[f"k={active_k}"],
                textposition="top right",
                textfont=dict(color="#22D3EE", size=11),
                marker=dict(size=14, color="#22D3EE", symbol="star", line=dict(width=1.5, color="#FFFFFF")),
            )
        )
    fig.update_xaxes(title_text="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title_text="Within-Cluster Inertia (WCSS)")
    return _style_plotly(fig, f"Elbow Method Curve — {algo_name}")


def plot_silhouette_profile(X: np.ndarray, labels: np.ndarray) -> Optional[go.Figure]:
    mask = labels != -1
    X_v = X[mask]
    lbl_v = labels[mask]
    unique_c = sorted(np.unique(lbl_v))
    if len(unique_c) < 2 or len(unique_c) >= len(X_v):
        return None

    sample_vals = silhouette_samples(X_v, lbl_v)
    avg_score = float(np.mean(sample_vals))
    fig = go.Figure()
    y_lower = 10
    for idx, c in enumerate(unique_c):
        c_vals = np.sort(sample_vals[lbl_v == c])
        size_c = len(c_vals)
        y_upper = y_lower + size_c
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([[0], c_vals, [0]]),
                y=np.concatenate([[y_lower], np.arange(y_lower, y_upper), [y_upper]]),
                fill="toself",
                fillcolor=color,
                line=dict(color=color, width=1),
                name=f"Cluster {c}",
            )
        )
        y_lower = y_upper + 10

    fig.add_vline(x=avg_score, line_dash="dash", line_color="#F43F5E")
    fig.update_xaxes(title_text="Silhouette Coefficient")
    fig.update_yaxes(title_text="Samples by Cluster", showticklabels=False)
    return _style_plotly(fig, f"Silhouette Analysis (Avg = {avg_score:.3f})")


def plot_cluster_histogram(labels: np.ndarray, algo_name: Optional[str] = None) -> go.Figure:
    s = pd.Series(["Noise (-1)" if int(l) == -1 else f"Cluster {int(l)}" for l in labels]).value_counts().sort_index()
    color_map = {"Noise (-1)": "#F43F5E"}
    c_idx = 0
    for cname in s.index:
        if cname != "Noise (-1)":
            color_map[cname] = CLUSTER_PALETTE[c_idx % len(CLUSTER_PALETTE)]
            c_idx += 1

    fig = px.bar(
        x=s.index,
        y=s.values,
        color=s.index,
        labels={"x": "Cluster", "y": "Sample Count"},
        color_discrete_map=color_map,
    )
    title = f"Cluster Distribution Histogram — {algo_name}" if algo_name else "Cluster Distribution Histogram"
    return _style_plotly(fig, title)


def plot_dendrogram_figure(
    X: np.ndarray,
    linkage_method: str = "average",
    labels: Optional[np.ndarray] = None,
    algo_name: str = "AGNES",
    n_clusters: int = 3,
    metric: str = "euclidean",
):
    n = len(X)
    max_leaves = 120
    if n > max_leaves:
        stride = max(1, n // max_leaves)
        idx_sample = np.arange(0, n, stride)[:max_leaves]
    else:
        idx_sample = np.arange(n)

    sample = X[idx_sample]
    sample_lbls = labels[idx_sample] if labels is not None else None
    dist_metric = "euclidean" if linkage_method == "ward" else ("cityblock" if metric == "manhattan" else metric)

    if sample_lbls is not None and algo_name != "AGNES" and len(np.unique(sample_lbls)) >= 2:
        dists = pdist(sample, metric=dist_metric)
        max_intra = 0.0
        k_idx = 0
        m = len(sample)
        for i in range(m):
            for j in range(i + 1, m):
                if sample_lbls[i] == sample_lbls[j] and sample_lbls[i] != -1 and dists[k_idx] > max_intra:
                    max_intra = float(dists[k_idx])
                k_idx += 1
        offset = max(max_intra * 1.15, float(np.mean(dists)) * 0.6, 0.25)
        k_idx = 0
        for i in range(m):
            for j in range(i + 1, m):
                if sample_lbls[i] != sample_lbls[j] or sample_lbls[i] == -1 or sample_lbls[j] == -1:
                    dists[k_idx] += offset
                k_idx += 1
        Z = linkage(dists, method=linkage_method)
    else:
        Z = linkage(sample, method=linkage_method, metric=dist_metric)

    target_c = max(1, int(n_clusters))
    heights = sorted(Z[:, 2].tolist())
    if target_c > 1 and len(heights) >= target_c:
        h_low = heights[-target_c]
        h_high = heights[-(target_c - 1)]
        cut_thresh = 0.5 * (h_low + h_high)
    else:
        cut_thresh = 0.7 * float(np.max(Z[:, 2]))

    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="#151E30")
    ax.set_facecolor("#0B1120")
    dendrogram(Z, truncate_mode="lastp", p=24, ax=ax, color_threshold=cut_thresh)
    ax.axhline(y=cut_thresh, color="#F43F5E", linestyle="--", linewidth=1.2, label=f"Cut (k={target_c})")
    ax.set_title(f"Hierarchical Dendrogram — {algo_name} ({target_c} clusters)", color="#F1F5F9", fontsize=12)
    ax.set_xlabel(f"Sample Index or Cluster Size ({algo_name})", color="#94A3B8")
    ax.set_ylabel("Linkage Distance", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#243047")
    plt.tight_layout()
    return fig


def plot_radar_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    metrics = ["Silhouette", "Calinski-Harabasz", "ARI", "NMI", "SpeedScore"]
    fig = go.Figure()
    for idx, row in comparison_df.iterrows():
        values = [float(row.get(m, 0.0) or 0.0) for m in metrics]
        values.append(values[0])
        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill="toself",
                name=str(row["Algorithm"]),
                line_color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
            )
        )
    fig.update_layout(
        polar=dict(
            bgcolor="#0B1120",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#243047"),
            angularaxis=dict(gridcolor="#243047"),
        )
    )
    return _style_plotly(fig, "Normalized Multi-Metric Radar Profile")


def plot_metrics_vs_k(
    sweep_df: pd.DataFrame,
    metric_col: str,
    title: str,
    best_algo: Optional[str] = None,
    best_k: Optional[int] = None,
    summary_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Plot a clustering validation metric across K = 2..10 for all K-compatible algorithms,
    highlighting per-algorithm Best K and the globally recommended (Best Algorithm, Best K)."""
    fig = go.Figure()
    algos = list(dict.fromkeys(sweep_df["Algorithm"].tolist()))

    best_k_map: Dict[str, int] = {}
    if summary_df is not None and not summary_df.empty:
        for _, r in summary_df.iterrows():
            best_k_map[str(r["Algorithm"])] = int(r["Best K"])

    for idx, algo in enumerate(algos):
        sub = sweep_df[sweep_df["Algorithm"] == algo].sort_values("K")
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub["K"],
                y=sub[metric_col],
                mode="lines+markers",
                name=algo,
                line=dict(color=color, width=2.5),
                marker=dict(size=7, color=color),
            )
        )

        # Highlight each algorithm's own Best K with a crisp ring marker
        algo_bk = best_k_map.get(algo)
        if algo_bk is not None:
            b_row = sub[sub["K"] == algo_bk]
            if not b_row.empty and pd.notna(b_row.iloc[0][metric_col]):
                fig.add_trace(
                    go.Scatter(
                        x=[algo_bk],
                        y=[b_row.iloc[0][metric_col]],
                        mode="markers",
                        name=f"{algo} Best K={algo_bk}",
                        showlegend=False,
                        marker=dict(
                            symbol="circle-open",
                            size=13,
                            color=color,
                            line=dict(width=2.5, color="#F8FAFC"),
                        ),
                    )
                )

    # Highlight the global recommended (Best Algorithm, Best K)
    if best_algo and best_k is not None:
        win_row = sweep_df[(sweep_df["Algorithm"] == best_algo) & (sweep_df["K"] == int(best_k))]
        if not win_row.empty and pd.notna(win_row.iloc[0][metric_col]):
            win_val = float(win_row.iloc[0][metric_col])
            fig.add_trace(
                go.Scatter(
                    x=[int(best_k)],
                    y=[win_val],
                    mode="markers+text",
                    name=f"Best: {best_algo} (K={best_k})",
                    text=[f"★ {best_algo} K={best_k}"],
                    textposition="top center",
                    textfont=dict(color="#FBBF24", size=11),
                    marker=dict(
                        symbol="star",
                        size=16,
                        color="#FBBF24",
                        line=dict(width=1.5, color="#0B1120"),
                    ),
                )
            )

    fig.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
    fig.update_yaxes(title_text=metric_col)
    return _style_plotly(fig, title)


def plot_confusion_matrix(cm: np.ndarray, class_labels: List[str], model_name: str) -> go.Figure:
    fig = px.imshow(
        cm,
        x=class_labels,
        y=class_labels,
        text_auto=True,
        color_continuous_scale="Purples",
        labels=dict(x="Predicted Class", y="Actual Class", color="Samples"),
    )
    return _style_plotly(fig, f"Confusion Matrix — {model_name}")


def plot_roc_curves(supervised_results: Dict[str, Dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color="#64748B", width=1.5, dash="dash"),
    )
    color_map = {"KNN": "#22D3EE", "C4.5": "#8B5CF6", "CART": "#10B981"}
    for name, res in supervised_results.items():
        curves = res.get("roc_curves") or []
        if not curves:
            continue
        c = curves[0]
        auc_v = res.get("roc_auc")
        lbl = f"{res['short_label']} (AUC={auc_v:.3f})" if auc_v is not None else res["short_label"]
        fig.add_trace(
            go.Scatter(
                x=c["fpr"],
                y=c["tpr"],
                mode="lines",
                name=lbl,
                line=dict(color=color_map.get(res["short_label"], "#8B5CF6"), width=2.8),
            )
        )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _style_plotly(fig, "ROC Curves Overlay (KNN vs C4.5 vs CART)")


def plot_supervised_comparison(supervised_results: Dict[str, Dict[str, Any]], task_type: str) -> go.Figure:
    rows = []
    if task_type == "classification":
        for res in supervised_results.values():
            for metric_name, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1_score")]:
                val = res.get(key)
                if val is not None:
                    rows.append({"Model": res["short_label"], "Metric": metric_name, "Score": round(val * 100, 2)})
        fig = px.bar(
            pd.DataFrame(rows),
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#22D3EE", "#8B5CF6", "#10B981", "#F59E0B"],
        )
        fig.update_yaxes(title_text="Score (%)", range=[0, 105])
        return _style_plotly(fig, "Classification Metrics Comparison (KNN vs C4.5 vs CART)")

    for res in supervised_results.values():
        if res.get("r2_score") is not None:
            rows.append({"Model": res["short_label"], "R² Score": res["r2_score"]})
    fig = px.bar(
        pd.DataFrame(rows),
        x="Model",
        y="R² Score",
        color="Model",
        color_discrete_sequence=["#10B981", "#22D3EE"],
    )
    return _style_plotly(fig, "Regression R² Score Comparison (CART vs KNN)")


def plot_regression_fit(y_actual: List[float], y_pred: List[float], model_name: str, target_col: str) -> go.Figure:
    fig = go.Figure()
    if y_actual and y_pred:
        lo = min(min(y_actual), min(y_pred))
        hi = max(max(y_actual), max(y_pred))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#F59E0B", dash="dash", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=y_actual,
                y=y_pred,
                mode="markers",
                name=model_name,
                marker=dict(size=8, color="#10B981", opacity=0.88),
            )
        )
    fig.update_xaxes(title_text=f"Actual {target_col}")
    fig.update_yaxes(title_text=f"Predicted {target_col}")
    return _style_plotly(fig, f"Predicted vs Actual — {model_name}")


def plot_knn_k_curve(k_search: List[Dict[str, Any]], best_k: int, task_type: str) -> go.Figure:
    fig = go.Figure()
    if k_search:
        ks = [c["k"] for c in k_search]
        scores = [c["cv_mean"] * 100.0 if task_type == "classification" else c["cv_mean"] for c in k_search]
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=scores,
                mode="lines+markers",
                name="CV Score",
                line=dict(color="#22D3EE", width=2.5),
                marker=dict(size=7, color="#22D3EE"),
            )
        )
        best_pt = next((c for c in k_search if c["k"] == best_k), None)
        if best_pt is not None:
            best_y = best_pt["cv_mean"] * 100.0 if task_type == "classification" else best_pt["cv_mean"]
            fig.add_trace(
                go.Scatter(
                    x=[best_k],
                    y=[best_y],
                    mode="markers+text",
                    name=f"Best K={best_k}",
                    text=[f"★ Best K={best_k}"],
                    textposition="top center",
                    marker=dict(size=13, color="#8B5CF6", symbol="star"),
                )
            )
    y_lbl = "CV Accuracy (%)" if task_type == "classification" else "CV R² Score"
    fig.update_xaxes(title_text="Neighbors (K)", dtick=1)
    fig.update_yaxes(title_text=y_lbl)
    return _style_plotly(fig, "KNN Automatic Best-K Selection (Cross-Validation)")


def plot_tree_depth_curve(
    depth_search: List[Dict[str, Any]],
    best_depth: int,
    model_label: str,
    task_type: str,
) -> go.Figure:
    fig = go.Figure()
    if depth_search:
        depths = [c["max_depth"] for c in depth_search]
        scores = [c["cv_mean"] * 100.0 if task_type == "classification" else c["cv_mean"] for c in depth_search]
        fig.add_trace(
            go.Scatter(
                x=depths,
                y=scores,
                mode="lines+markers",
                name="CV Score",
                line=dict(color="#10B981", width=2.5),
                marker=dict(size=7, color="#10B981"),
            )
        )
        best_pt = next((c for c in depth_search if c["max_depth"] == best_depth), None)
        if best_pt is not None:
            best_y = best_pt["cv_mean"] * 100.0 if task_type == "classification" else best_pt["cv_mean"]
            fig.add_trace(
                go.Scatter(
                    x=[best_depth],
                    y=[best_y],
                    mode="markers+text",
                    name=f"Best Depth={best_depth}",
                    text=[f"★ Best Depth={best_depth}"],
                    textposition="top center",
                    marker=dict(size=13, color="#8B5CF6", symbol="star"),
                )
            )
    y_lbl = "CV Accuracy (%)" if task_type == "classification" else "CV R² Score"
    fig.update_xaxes(title_text="Max Tree Depth", dtick=1)
    fig.update_yaxes(title_text=y_lbl)
    return _style_plotly(fig, f"{model_label} Automatic Best Max Tree Depth (Cross-Validation)")

