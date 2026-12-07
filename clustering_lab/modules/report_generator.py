from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.decomposition import PCA

REPORT_PALETTE = ["#8B5CF6", "#22D3EE", "#F59E0B", "#10B981", "#F472B6", "#60A5FA", "#A78BFA", "#34D399"]


def render_pca_report_figure_bytes(
    X: np.ndarray,
    labels: np.ndarray,
    model_label: str,
    centroids: Optional[np.ndarray] = None,
) -> bytes:
    """Render ACP / PCA 2D cluster projection as high-DPI PNG bytes for PDF embedding."""
    n_comp = min(2, X.shape[1])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(X)
    x_vals = coords[:, 0]
    y_vals = coords[:, 1] if n_comp > 1 else np.zeros(len(coords))
    var_pct = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_]

    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=180, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#E2E8F0")

    unique_labels = sorted(np.unique(labels))
    for lbl in unique_labels:
        mask = labels == lbl
        cnt = int(np.sum(mask))
        if int(lbl) == -1:
            ax.scatter(x_vals[mask], y_vals[mask], s=26, color="#F43F5E", alpha=0.88, label=f"Noise ({cnt})")
        else:
            color = REPORT_PALETTE[int(lbl) % len(REPORT_PALETTE)]
            ax.scatter(x_vals[mask], y_vals[mask], s=26, color=color, alpha=0.88, label=f"Cluster {int(lbl)} ({cnt})")

    if centroids is not None and len(centroids) > 0:
        c_coords = pca.transform(centroids)
        cx = c_coords[:, 0]
        cy = c_coords[:, 1] if n_comp > 1 else np.zeros(len(c_coords))
        ax.scatter(
            cx,
            cy,
            s=115,
            facecolor="#FFFFFF",
            edgecolor="#0F172A",
            linewidth=2.0,
            zorder=5,
            label="white = centroids",
        )

    ax.axhline(0, color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.01, 0.96, "PC2", transform=ax.transAxes, fontsize=9, fontweight="bold", color="#64748B", va="top")
    ax.text(0.99, 0.02, "PC1", transform=ax.transAxes, fontsize=9, fontweight="bold", color="#64748B", ha="right")

    total_var = sum(var_pct)
    ax.set_title(
        f"Visualisation (projection ACP / PCA 2D) — {model_label}\n"
        f"Variance retained: {total_var:.1f}% ({' + '.join(f'PC{i+1}: {v}%' for i, v in enumerate(var_pct))})",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=10,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=min(5, max(1, len(unique_labels) + (1 if centroids is not None else 0))),
        frameon=False,
        fontsize=8,
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def render_metrics_vs_k_bytes(auto_k_data: Dict[str, Any]) -> bytes:
    """Render Silhouette ↑ and Davies-Bouldin ↓ across K = 2..10 highlighting Best K & Best Model."""
    sweep_df: pd.DataFrame = auto_k_data["sweep_df"]
    summary_df: pd.DataFrame = auto_k_data["summary_df"]
    rec = auto_k_data["recommendation"]
    best_algo = rec["algorithm"] if rec.get("is_k_based") else None
    best_k = rec["best_k"] if rec.get("is_k_based") else None

    best_k_map = {str(r["Algorithm"]): int(r["Best K"]) for _, r in summary_df.iterrows()}
    algos = list(dict.fromkeys(sweep_df["Algorithm"].tolist()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=180, facecolor="#FFFFFF")
    panels = [
        (ax1, "Silhouette", "Silhouette Score vs K (Higher ↑ is Better)"),
        (ax2, "Davies-Bouldin", "Davies-Bouldin Index vs K (Lower ↓ is Better)"),
    ]

    for ax, metric_col, title in panels:
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
        for idx, algo in enumerate(algos):
            sub = sweep_df[sweep_df["Algorithm"] == algo].sort_values("K")
            color = REPORT_PALETTE[idx % len(REPORT_PALETTE)]
            lw = 2.4 if algo == best_algo else 1.5
            ax.plot(sub["K"], sub[metric_col], marker="o", markersize=4.5, linewidth=lw, color=color, label=f"{algo} (K*={best_k_map.get(algo, '?')})")

            algo_bk = best_k_map.get(algo)
            if algo_bk is not None:
                b_row = sub[sub["K"] == algo_bk]
                if not b_row.empty and pd.notna(b_row.iloc[0][metric_col]):
                    ax.scatter([algo_bk], [b_row.iloc[0][metric_col]], s=75, facecolors="none", edgecolors=color, linewidths=1.8, zorder=4)

        if best_algo and best_k is not None:
            w_row = sweep_df[(sweep_df["Algorithm"] == best_algo) & (sweep_df["K"] == int(best_k))]
            if not w_row.empty and pd.notna(w_row.iloc[0][metric_col]):
                wv = float(w_row.iloc[0][metric_col])
                ax.scatter([int(best_k)], [wv], marker="*", s=160, color="#F59E0B", edgecolor="#0F172A", linewidth=0.9, zorder=6)
                ax.annotate(
                    f"★ {best_algo} K={best_k}",
                    xy=(int(best_k), wv),
                    xytext=(5, 6),
                    textcoords="offset points",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#0F172A",
                )

        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Number of Clusters (K)", fontsize=8.5, color="#475569")
        ax.set_ylabel(metric_col, fontsize=8.5, color="#475569")
        ax.tick_params(colors="#475569", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#E2E8F0")

    handles, labels_leg = ax1.get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=min(6, max(1, len(algos))), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"Validation Metrics Evolution (K = 2..10) — Recommended: {rec['algorithm']}"
        + (f" (K = {rec['best_k']})" if rec.get("is_k_based") else f" ({rec['best_k']} clusters)"),
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def render_comparison_and_distribution_bytes(
    algorithm_results: Dict[str, Dict[str, Any]],
    highlight_name: str,
    highlight_labels: np.ndarray,
) -> bytes:
    """Render Silhouette bar comparison + Cluster distribution of the best/selected model."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=180, facecolor="#FFFFFF")

    # Left: Silhouette across executed algorithms
    names = list(algorithm_results.keys())
    sils = [
        float(algorithm_results[n]["metrics"]["silhouette"])
        if algorithm_results[n]["metrics"]["silhouette"] is not None
        else 0.0
        for n in names
    ]
    bar_colors = ["#8B5CF6" if n == highlight_name else REPORT_PALETTE[i % len(REPORT_PALETTE)] for i, n in enumerate(names)]
    y_pos = np.arange(len(names))
    ax1.set_facecolor("#F8FAFC")
    ax1.barh(y_pos, sils, color=bar_colors, height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8, color="#1E293B")
    ax1.invert_yaxis()
    ax1.set_xlabel("Silhouette Score", fontsize=8.5, color="#475569")
    ax1.set_title("Silhouette Score by Algorithm (Higher ↑)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.5, color="#CBD5E1")
    for idx, val in enumerate(sils):
        ax1.text(val + 0.01, idx, f"{val:.3f}", va="center", fontsize=7.5, color="#0F172A")
    for spine in ax1.spines.values():
        spine.set_color("#E2E8F0")

    # Right: Cluster distribution for winning/selected model
    counts = pd.Series(highlight_labels).value_counts().sort_index()
    c_labels = ["Noise (-1)" if int(c) == -1 else f"C{int(c)}" for c in counts.index]
    c_colors = ["#F43F5E" if int(c) == -1 else REPORT_PALETTE[int(c) % len(REPORT_PALETTE)] for c in counts.index]
    ax2.set_facecolor("#F8FAFC")
    bars = ax2.bar(c_labels, counts.values, color=c_colors, width=0.55)
    ax2.set_title(f"Cluster Distribution — {highlight_name}", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Samples", fontsize=8.5, color="#475569")
    ax2.tick_params(colors="#475569", labelsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1")
    for bar, cnt in zip(bars, counts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts.values) * 0.02, str(int(cnt)), ha="center", fontsize=8, color="#0F172A")
    for spine in ax2.spines.values():
        spine.set_color("#E2E8F0")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def render_supervised_report_figure_bytes(
    supervised_split: Dict[str, Any],
    supervised_results: Dict[str, Dict[str, Any]],
) -> bytes:
    """Render Supervised comparison bar chart + Best Model confusion matrix or regression fit."""
    from .supervised import recommend_best_supervised

    rec = recommend_best_supervised(supervised_results)
    best = rec["best"]
    task_type = supervised_split["task_type"]
    models = [supervised_results.get("KNN"), supervised_results.get("C4.5"), supervised_results.get("CART")]
    models = [m for m in models if m is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=180, facecolor="#FFFFFF")
    ax1.set_facecolor("#F8FAFC")
    ax2.set_facecolor("#F8FAFC")

    colors_map = {"KNN": "#22D3EE", "C4.5": "#8B5CF6", "CART": "#10B981"}
    names = [m["short_label"] for m in models]
    y_pos = np.arange(len(models))
    if task_type == "classification":
        f1s = [float(m.get("f1_score") or 0.0) * 100.0 for m in models]
        accs = [float(m.get("accuracy") or 0.0) * 100.0 for m in models]
        ax1.barh(y_pos - 0.16, accs, height=0.3, color=[colors_map.get(n, "#22D3EE") for n in names], label="Accuracy %")
        ax1.barh(y_pos + 0.16, f1s, height=0.3, color="#6366F1", label="Macro F1 %")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=8.5, color="#0F172A")
        ax1.set_xlim(0, 108)
        ax1.invert_yaxis()
        ax1.set_title("Supervised Accuracy & F1-Score (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax1.legend(frameon=False, fontsize=7.5)
        for i, v in enumerate(f1s):
            ax1.text(v + 1, i + 0.18, f"{v:.1f}%", fontsize=7.5, color="#0F172A")
    else:
        r2s = [float(m["r2_score"]) if m.get("r2_score") is not None else 0.0 for m in models]
        ax1.barh(y_pos, r2s, height=0.5, color=[colors_map.get(n, "#10B981") for n in names])
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=8.5, color="#0F172A")
        ax1.invert_yaxis()
        ax1.set_title("Regression R² Score (CART vs KNN)", fontsize=9.5, fontweight="bold", color="#0F172A")

    for spine in ax1.spines.values():
        spine.set_color("#E2E8F0")

    if task_type == "classification" and best.get("confusion_matrix") is not None:
        cm = np.asarray(best["confusion_matrix"])
        ax2.imshow(cm, cmap="Purples", aspect="auto")
        lbls = supervised_split["class_labels"]
        ax2.set_xticks(np.arange(len(lbls)))
        ax2.set_yticks(np.arange(len(lbls)))
        ax2.set_xticklabels([l[:8] for l in lbls], fontsize=7.5, color="#1E293B")
        ax2.set_yticklabels([l[:8] for l in lbls], fontsize=7.5, color="#1E293B")
        ax2.set_title(f"Confusion Matrix — ★ {best['short_label']}", fontsize=9.5, fontweight="bold", color="#0F172A")
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax2.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    color="#FFFFFF" if cm[i, j] > thresh else "#0F172A",
                    fontsize=8.5,
                    fontweight="bold",
                )
    else:
        ya = best.get("y_actual") or []
        yp = best.get("y_pred") or []
        if ya and yp:
            lo, hi = min(min(ya), min(yp)), max(max(ya), max(yp))
            ax2.plot([lo, hi], [lo, hi], "--", color="#F59E0B", linewidth=1.3)
            ax2.scatter(ya, yp, s=22, color="#10B981", alpha=0.85)
        ax2.set_title(f"Predicted vs Actual — ★ {best['short_label']}", fontsize=9.5, fontweight="bold", color="#0F172A")

    for spine in ax2.spines.values():
        spine.set_color("#E2E8F0")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(
    dataset_name: str,
    raw_rows: int,
    raw_cols: int,
    preprocessing_summary: Dict[str, Any],
    algorithm_results: Dict[str, Dict[str, Any]],
    conclusion_text: str,
    student_name: str = "",
    auto_k_data: Optional[Dict[str, Any]] = None,
    scaled_matrix: Optional[np.ndarray] = None,
    selected_viz_algo: Optional[str] = None,
    supervised_split: Optional[Dict[str, Any]] = None,
    supervised_results: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bytes:
    """Build a structured academic TP4 Data Mining PDF report using ReportLab with dynamic
    Unsupervised & Supervised summaries and embedded visualization images."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CLTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#0F172A"),
        fontSize=18,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "CLH2",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#4C1D95"),
        fontSize=13,
        spaceBefore=12,
        spaceAfter=6,
    )
    callout_style = ParagraphStyle(
        "CLCallout",
        parent=styles["BodyText"],
        backColor=colors.HexColor("#F5F3FF"),
        borderColor=colors.HexColor("#8B5CF6"),
        borderWidth=1,
        borderPadding=8,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    caption_style = ParagraphStyle(
        "CLCaption",
        parent=styles["Italic"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    body = styles["BodyText"]

    story: List[Any] = [
        Paragraph("Clustering Lab — TP N°4 Data Mining Report", title_style),
        Paragraph(
            f"<b>Module:</b> TP N°4 – FD1 – Data Mining &nbsp;|&nbsp; <b>Department:</b> IA &amp; SD &nbsp;|&nbsp; "
            f"<b>Section:</b> 4 ING Software"
            + (f" &nbsp;|&nbsp; <b>Author:</b> {student_name}" if student_name.strip() else ""),
            body,
        ),
        Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", body),
        Spacer(1, 10),
        Paragraph("1. Dataset Description", h2_style),
        Paragraph(
            f"Active dataset: <b>{dataset_name}</b> ({raw_rows} raw rows × {raw_cols} columns).",
            body,
        ),
        Paragraph("2. Preprocessing Pipeline", h2_style),
        Paragraph(
            f"Missing value strategy: <b>{preprocessing_summary.get('missing_strategy', 'N/A')}</b> "
            f"(missing cells before: {preprocessing_summary.get('missing_before', 0)}); "
            f"Outliers removed ({preprocessing_summary.get('outlier_strategy', 'none')}): "
            f"<b>{preprocessing_summary.get('outliers_removed', 0)}</b>; "
            f"Duplicates removed: <b>{preprocessing_summary.get('duplicates_removed', 0)}</b>; "
            f"Scaling: <b>{preprocessing_summary.get('scaling_method', 'N/A')}</b>; "
            f"Clean rows: <b>{preprocessing_summary.get('clean_rows', raw_rows)}</b>.",
            body,
        ),
    ]

    # 3. Dynamic Summary of Best Performing Models (Algorithm + K)
    story.append(Paragraph("3. Best Performing Models Summary (Algorithm + Optimal K)", h2_style))

    best_model_name = None
    best_model_res = None
    if auto_k_data and auto_k_data.get("recommendation"):
        rec = auto_k_data["recommendation"]
        k_txt = f"K = {rec['best_k']}" if rec.get("is_k_based") else f"{rec['best_k']} clusters"
        sil_s = f"{rec['silhouette']:.4f}" if rec.get("silhouette") is not None else "N/A"
        db_s = f"{rec['davies_bouldin']:.4f}" if rec.get("davies_bouldin") is not None else "N/A"
        ch_s = f"{rec['calinski_harabasz']:.1f}" if rec.get("calinski_harabasz") is not None else "N/A"
        story.append(
            Paragraph(
                f"<b>★ Auto-Recommended Best Model: {rec['algorithm']} ({k_txt})</b> — "
                f"Composite Score: <b>{rec['composite_score']:.3f}</b><br/>"
                f"Silhouette: {sil_s} &nbsp;|&nbsp; Davies-Bouldin: {db_s} &nbsp;|&nbsp; Calinski-Harabasz: {ch_s}<br/>"
                f"{rec['explanation']}",
                callout_style,
            )
        )
        story.append(Spacer(1, 8))

        summary_df: pd.DataFrame = auto_k_data["summary_df"].sort_values("Composite Score", ascending=False)
        ak_table = [["Algorithm", "Best K", "Silhouette ↑", "Davies-Bouldin ↓", "Calinski-H ↑", "Score ↑", "Time (ms)"]]
        win_row_idx = None
        for idx_r, (_, r) in enumerate(summary_df.iterrows(), start=1):
            algo_n = str(r["Algorithm"])
            if algo_n == rec["algorithm"]:
                win_row_idx = idx_r
            ak_table.append(
                [
                    f"★ {algo_n}" if algo_n == rec["algorithm"] else algo_n,
                    f"K = {int(r['Best K'])}",
                    f"{r['Silhouette']:.4f}" if pd.notna(r["Silhouette"]) else "N/A",
                    f"{r['Davies-Bouldin']:.4f}" if pd.notna(r["Davies-Bouldin"]) else "N/A",
                    f"{r['Calinski-Harabasz']:.1f}" if pd.notna(r["Calinski-Harabasz"]) else "N/A",
                    f"{r['Composite Score']:.3f}",
                    str(r["Time (ms)"]),
                ]
            )
        ak_tbl = Table(ak_table, repeatRows=1)
        ak_style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]
        if win_row_idx is not None:
            ak_style.append(("BACKGROUND", (0, win_row_idx), (-1, win_row_idx), colors.HexColor("#EDE9FE")))
            ak_style.append(("FONTNAME", (0, win_row_idx), (-1, win_row_idx), "Helvetica-Bold"))
        ak_tbl.setStyle(TableStyle(ak_style))
        story.append(ak_tbl)
        story.append(Spacer(1, 8))
        best_model_name = rec["algorithm"]
        best_model_res = rec.get("result")

    # 4. Executed Algorithms Table
    story.append(Paragraph("4. Executed Algorithms Parameters & Evaluation Metrics", h2_style))
    table_data = [["Algorithm", "Clusters", "Noise", "Silhouette", "Davies-Bouldin", "CH Index", "ARI", "NMI", "Time (ms)"]]
    for name, res in algorithm_results.items():
        m = res.get("metrics", {})
        fmt = lambda v: "N/A" if v is None else str(v)
        table_data.append(
            [
                name,
                str(res.get("n_clusters", "N/A")),
                str(res.get("noise_count", 0)),
                fmt(m.get("silhouette")),
                fmt(m.get("davies_bouldin")),
                fmt(m.get("calinski_harabasz")),
                fmt(m.get("ari")),
                fmt(m.get("nmi")),
                str(res.get("execution_time_ms", "N/A")),
            ]
        )

    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # 5. Embedded Visualization Images
    story.append(Paragraph("5. Embedded Clustering Visualizations", h2_style))
    avail_w = A4[0] - 72

    viz_name = selected_viz_algo or best_model_name
    viz_res = None
    if viz_name and viz_name in algorithm_results:
        viz_res = algorithm_results[viz_name]
    elif best_model_res is not None:
        viz_res = best_model_res
    elif algorithm_results:
        viz_name, viz_res = max(
            algorithm_results.items(),
            key=lambda kv: kv[1]["metrics"]["silhouette"] if kv[1]["metrics"]["silhouette"] is not None else -999.0,
        )

    if scaled_matrix is not None and viz_res is not None and viz_name is not None:
        pca_title = f"{viz_name} ({viz_res.get('n_clusters', '?')} clusters)"
        pca_png = render_pca_report_figure_bytes(
            scaled_matrix,
            viz_res["labels"],
            pca_title,
            centroids=viz_res.get("centroids"),
        )
        story.append(RLImage(io.BytesIO(pca_png), width=avail_w, height=avail_w * (4.1 / 8.6)))
        story.append(Paragraph(f"<b>Figure 1:</b> ACP / PCA 2D projection for {pca_title}.", caption_style))

    if auto_k_data is not None:
        k_png = render_metrics_vs_k_bytes(auto_k_data)
        story.append(RLImage(io.BytesIO(k_png), width=avail_w, height=avail_w * (3.8 / 8.8)))
        story.append(
            Paragraph(
                "<b>Figure 2:</b> Silhouette Score and Davies-Bouldin Index evolution across K = 2..10 highlighting Best K and Best Algorithm.",
                caption_style,
            )
        )

    if algorithm_results and viz_res is not None and viz_name is not None:
        comp_png = render_comparison_and_distribution_bytes(
            algorithm_results,
            viz_name,
            viz_res["labels"],
        )
        story.append(RLImage(io.BytesIO(comp_png), width=avail_w, height=avail_w * (3.6 / 8.8)))
        story.append(
            Paragraph(
                f"<b>Figure 3:</b> Algorithm Silhouette score comparison and cluster size distribution for {viz_name}.",
                caption_style,
            )
        )

    # 6. Independent Supervised Learning Evaluation (KNN, C4.5, CART)
    if supervised_split and supervised_results:
        from .supervised import recommend_best_supervised

        sup_rec = recommend_best_supervised(supervised_results)
        sup_best = sup_rec["best"]
        story.append(Paragraph("6. Supervised Learning Evaluation & Comparison (KNN · C4.5 · CART)", h2_style))
        story.append(
            Paragraph(
                f"<b>Target:</b> {supervised_split['target_col']} &nbsp;|&nbsp; "
                f"<b>Task:</b> {supervised_split['task_type'].upper()} &nbsp;|&nbsp; "
                f"<b>Split:</b> {supervised_split['train_size']} train / {supervised_split['test_size']} test "
                f"({int(round(supervised_split['test_ratio'] * 100))}% test) &nbsp;|&nbsp; "
                f"<b>CV:</b> {supervised_split['cv_folds']}-Fold",
                body,
            )
        )
        story.append(Spacer(1, 5))
        story.append(
            Paragraph(
                f"<b>★ Best Supervised Model: {sup_best['name']}</b><br/>{sup_rec['explanation']}",
                callout_style,
            )
        )
        story.append(Spacer(1, 8))

        if supervised_split["task_type"] == "classification":
            sup_tbl_rows = [["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV Mean", "Time (ms)"]]
            for r in sup_rec["ranked"]:
                sup_tbl_rows.append(
                    [
                        r["name"],
                        f"{r['accuracy']*100:.1f}%" if r.get("accuracy") is not None else "N/A",
                        f"{r['precision']*100:.1f}%" if r.get("precision") is not None else "N/A",
                        f"{r['recall']*100:.1f}%" if r.get("recall") is not None else "N/A",
                        f"{r['f1_score']*100:.1f}%" if r.get("f1_score") is not None else "N/A",
                        f"{r['roc_auc']:.3f}" if r.get("roc_auc") is not None else "N/A",
                        f"{r['cv_mean']*100:.1f}%" if r.get("cv_mean") is not None else "N/A",
                        str(r.get("runtime_ms", "N/A")),
                    ]
                )
        else:
            sup_tbl_rows = [["Model", "MAE", "MSE", "RMSE", "R² Score", "CV R²", "Time (ms)"]]
            for r in sup_rec["ranked"]:
                sup_tbl_rows.append(
                    [
                        r["name"],
                        f"{r['mae']:.3f}" if r.get("mae") is not None else "N/A (Cls)",
                        f"{r['mse']:.3f}" if r.get("mse") is not None else "N/A",
                        f"{r['rmse']:.3f}" if r.get("rmse") is not None else "N/A",
                        f"{r['r2_score']:.3f}" if r.get("r2_score") is not None else "N/A",
                        f"{r['cv_mean']:.3f}" if r.get("cv_mean") is not None else "N/A",
                        str(r.get("runtime_ms", "N/A")),
                    ]
                )
        sup_tbl = Table(sup_tbl_rows, repeatRows=1)
        sup_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ECFEFF")),
                ]
            )
        )
        story.append(sup_tbl)
        story.append(Spacer(1, 8))

        sup_png = render_supervised_report_figure_bytes(supervised_split, supervised_results)
        story.append(RLImage(io.BytesIO(sup_png), width=avail_w, height=avail_w * (3.6 / 8.8)))
        story.append(
            Paragraph(
                f"<b>Figure 4:</b> Supervised Learning Comparison (KNN, C4.5, CART) and Best Model Diagnostics ({sup_best['short_label']}).",
                caption_style,
            )
        )

    # 7. Final Analysis & Conclusion
    story.append(Paragraph("7. Final Analysis & Conclusion" if supervised_split else "6. Final Analysis & Conclusion", h2_style))
    story.append(Paragraph(conclusion_text, body))

    doc.build(story)
    return buffer.getvalue()


def export_metrics_csv(algorithm_results: Dict[str, Dict[str, Any]]) -> bytes:
    rows = []
    for name, res in algorithm_results.items():
        m = res.get("metrics", {})
        rows.append(
            {
                "Algorithm": name,
                "Parameters": json.dumps(res.get("params", {})),
                "Clusters": res.get("n_clusters"),
                "NoisePoints": res.get("noise_count", 0),
                "Silhouette": m.get("silhouette") if m.get("silhouette") is not None else "N/A",
                "DaviesBouldin": m.get("davies_bouldin") if m.get("davies_bouldin") is not None else "N/A",
                "CalinskiHarabasz": m.get("calinski_harabasz") if m.get("calinski_harabasz") is not None else "N/A",
                "ARI": m.get("ari") if m.get("ari") is not None else "N/A",
                "NMI": m.get("nmi") if m.get("nmi") is not None else "N/A",
                "ExecutionTimeMs": res.get("execution_time_ms"),
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def export_results_json(
    dataset_name: str,
    preprocessing_summary: Dict[str, Any],
    algorithm_results: Dict[str, Dict[str, Any]],
    auto_k_data: Optional[Dict[str, Any]] = None,
    supervised_split: Optional[Dict[str, Any]] = None,
    supervised_results: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bytes:
    serializable = {}
    for name, res in algorithm_results.items():
        serializable[name] = {
            "params": res.get("params"),
            "n_clusters": res.get("n_clusters"),
            "noise_count": res.get("noise_count"),
            "execution_time_ms": res.get("execution_time_ms"),
            "metrics": res.get("metrics"),
            "labels_preview": res.get("labels").tolist()[:50] if res.get("labels") is not None else [],
        }
    payload: Dict[str, Any] = {
        "dataset": dataset_name,
        "preprocessing": preprocessing_summary,
        "results": serializable,
    }
    if auto_k_data and auto_k_data.get("recommendation"):
        rec = auto_k_data["recommendation"]
        payload["auto_k_recommendation"] = {
            "algorithm": rec["algorithm"],
            "best_k": rec["best_k"],
            "is_k_based": rec["is_k_based"],
            "composite_score": rec["composite_score"],
            "silhouette": rec["silhouette"],
            "davies_bouldin": rec["davies_bouldin"],
            "calinski_harabasz": rec["calinski_harabasz"],
            "explanation": rec["explanation"],
        }
        payload["optimal_k_per_algorithm"] = auto_k_data["summary_df"].drop(columns=["Is K-Based"]).to_dict(orient="records")
    if supervised_split and supervised_results:
        payload["supervised_evaluation"] = {
            "target_column": supervised_split.get("target_col"),
            "task_type": supervised_split.get("task_type"),
            "test_ratio": supervised_split.get("test_ratio"),
            "cv_folds": supervised_split.get("cv_folds"),
            "models": {
                k: {
                    "name": v.get("name"),
                    "accuracy": v.get("accuracy"),
                    "precision": v.get("precision"),
                    "recall": v.get("recall"),
                    "f1_score": v.get("f1_score"),
                    "roc_auc": v.get("roc_auc"),
                    "mae": v.get("mae"),
                    "mse": v.get("mse"),
                    "rmse": v.get("rmse"),
                    "r2_score": v.get("r2_score"),
                    "cv_mean": v.get("cv_mean"),
                    "runtime_ms": v.get("runtime_ms"),
                }
                for k, v in supervised_results.items()
            },
        }
    return json.dumps(payload, indent=2).encode("utf-8")
