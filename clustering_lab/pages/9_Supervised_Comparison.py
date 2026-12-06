from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.supervised import recommend_best_supervised, run_all_supervised
from modules.ui import apply_studio_theme
from modules.visualizations import plot_confusion_matrix, plot_regression_fit, plot_roc_curves, plot_supervised_comparison

apply_studio_theme("Supervised Comparison", "Supervised Comparison")

st.title("Supervised Model Comparison (KNN vs C4.5 vs CART)")
st.caption(
    "Category 2 (Supervised Only): Side-by-side evaluation on the exact same train/test split and cross-validation folds. "
    "Unsupervised clustering metrics are never mixed here."
)

sup_split = st.session_state.get("supervised_split")
sup_results = st.session_state.get("supervised_results", {})

if not sup_split or not sup_results:
    st.warning("Configure your Target & Split on the Supervised Learning page first.")
    if st.button("Go to Supervised Learning", type="primary"):
        st.switch_page("pages/8_Supervised_Learning.py")
    st.stop()

if st.button("▶ Re-Run Fair Comparison on Shared Split", type="primary"):
    st.session_state["supervised_results"] = run_all_supervised(
        sup_split, seed=st.session_state.get("random_seed", 42)
    )
    st.rerun()

rec = recommend_best_supervised(sup_results)
best = rec["best"]
st.success(f"★ **Best Supervised Model:** **{best['name']}** — {rec['explanation']}")

task_type = sup_split["task_type"]
st.info(
    f"**Target Variable:** `{sup_split['target_col']}` · **Task:** `{task_type.upper()}` · "
    f"**Split:** {sup_split['train_size']} train / {sup_split['test_size']} test ({int(round(sup_split['test_ratio']*100))}% test) · "
    f"**CV:** {sup_split['cv_folds']}-Fold"
)

if task_type == "classification":
    rows = []
    for m in rec["ranked"]:
        rows.append(
            {
                "Model": f"★ {m['name']}" if m["id"] == best["id"] else m["name"],
                "Accuracy": f"{(m.get('accuracy') or 0)*100:.1f}%",
                "Precision": f"{(m.get('precision') or 0)*100:.1f}%",
                "Recall": f"{(m.get('recall') or 0)*100:.1f}%",
                "F1-Score": f"{(m.get('f1_score') or 0)*100:.1f}%",
                "ROC-AUC": f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A",
                "CV Mean": f"{(m.get('cv_mean') or 0)*100:.1f}%",
                "Runtime (ms)": m["runtime_ms"],
            }
        )
    st.subheader("Supervised Classification Comparison Matrix")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_supervised_comparison(sup_results, "classification"), use_container_width=True)
    with c_right:
        st.plotly_chart(plot_roc_curves(sup_results), use_container_width=True)

    st.subheader("Side-by-Side Confusion Matrices")
    cm_cols = st.columns(len(sup_results))
    for idx, (m_key, m_res) in enumerate(sup_results.items()):
        with cm_cols[idx]:
            if m_res.get("confusion_matrix") is not None:
                st.plotly_chart(
                    plot_confusion_matrix(m_res["confusion_matrix"], sup_split["class_labels"], m_res["short_label"]),
                    use_container_width=True,
                )
else:
    rows = []
    for m in rec["ranked"]:
        rows.append(
            {
                "Model": f"★ {m['name']}" if m["id"] == best["id"] else m["name"],
                "MAE ↓": f"{m['mae']:.4f}" if m.get("mae") is not None else "N/A (Cls only)",
                "MSE ↓": f"{m['mse']:.4f}" if m.get("mse") is not None else "N/A",
                "RMSE ↓": f"{m['rmse']:.4f}" if m.get("rmse") is not None else "N/A",
                "R² Score ↑": f"{m['r2_score']:.4f}" if m.get("r2_score") is not None else "N/A",
                "CV R²": f"{m['cv_mean']:.4f}" if m.get("cv_mean") is not None else "N/A",
                "Runtime (ms)": m["runtime_ms"],
            }
        )
    st.subheader("Supervised Regression Comparison Matrix")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_supervised_comparison(sup_results, "regression"), use_container_width=True)
    with c_right:
        if best.get("y_actual"):
            st.plotly_chart(
                plot_regression_fit(best["y_actual"], best["y_pred"], best["name"], sup_split["target_col"]),
                use_container_width=True,
            )
