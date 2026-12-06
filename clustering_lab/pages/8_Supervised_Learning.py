from __future__ import annotations

from datetime import datetime
import pandas as pd
import streamlit as st

from modules.supervised import (
    get_default_target_column,
    prepare_supervised_split,
    run_all_supervised,
    run_c45_supervised,
    run_cart_supervised,
    run_knn_supervised,
)
from modules.ui import apply_studio_theme
from modules.visualizations import (
    plot_confusion_matrix,
    plot_knn_k_curve,
    plot_regression_fit,
    plot_tree_depth_curve,
)

apply_studio_theme("Supervised Learning", "Supervised")

st.title("Supervised Learning (KNN · C4.5 · CART)")
st.caption(
    "Category 2 (Supervised Only): Select Target variable, shared Train/Test Split (20%, 25%, 30%), "
    "and Cross-Validation folds to train and evaluate KNN, Quinlan C4.5 (Gain Ratio), and CART."
)

raw_df = st.session_state.get("raw_df")
if raw_df is None:
    st.warning("Load a dataset in Dataset Management first.")
    st.stop()

seed = st.session_state.get("random_seed", 42)
target_candidates = [c for c in raw_df.columns if c.lower() not in ("employeeid", "carname", "id", "rowid")]
if not target_candidates:
    target_candidates = raw_df.columns.tolist()

cur_cfg = st.session_state.get("supervised_config") or {}
default_target = cur_cfg.get("target_col")
if not default_target or default_target not in target_candidates:
    default_target = get_default_target_column(raw_df, st.session_state.get("ground_truth_col"))

with st.container(border=True):
    st.subheader("Supervised Dataset Split & Cross-Validation Configuration")
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    target_col = c1.selectbox(
        "Target Variable (y)",
        target_candidates,
        index=target_candidates.index(default_target),
    )
    test_pct = c2.selectbox("Test Split Size", [20, 25, 30], index=[20, 25, 30].index(int(round(cur_cfg.get("test_ratio", 0.2) * 100))))
    cv_folds = c3.selectbox("Cross-Validation Folds", [3, 5, 10], index=[3, 5, 10].index(int(cur_cfg.get("cv_folds", 5))))
    task_override = c4.selectbox("Task Mode", ["auto", "classification", "regression"], index=["auto", "classification", "regression"].index(cur_cfg.get("task_override", "auto")))

    new_cfg = {
        "target_col": target_col,
        "test_ratio": test_pct / 100.0,
        "cv_folds": cv_folds,
        "task_override": task_override,
    }
    if st.session_state.get("supervised_split") is None or new_cfg != st.session_state.get("supervised_config"):
        st.session_state["supervised_config"] = new_cfg
        split = prepare_supervised_split(
            raw_df,
            target_col=target_col,
            test_ratio=new_cfg["test_ratio"],
            cv_folds=cv_folds,
            task_override=task_override,
            seed=seed,
        )
        st.session_state["supervised_split"] = split
        st.session_state["supervised_results"] = run_all_supervised(split, seed=seed)

split = st.session_state["supervised_split"]
st.info(
    f"**Active Shared Split:** Target = `{split['target_col']}` · Task = **{split['task_type'].upper()}** · "
    f"Train = **{split['train_size']}** rows / Test = **{split['test_size']}** rows ({test_pct}% test) · "
    f"CV = **{split['cv_folds']}-Fold**"
)

col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("1. K-Nearest Neighbors (KNN)")
        st.caption("Instance-based supervised classification & regression with automatic CV Best-K search.")
        knn_auto_k = st.checkbox("Auto-Select Best K (CV)", value=True, key="sup_knn_auto_k")
        cur_knn = st.session_state.get("supervised_results", {}).get("KNN", {})
        cur_best_k = int(cur_knn.get("selected_k", 5))
        knn_k = st.slider(
            "Neighbors (K)",
            1,
            21,
            min(21, max(1, cur_best_k)),
            disabled=knn_auto_k,
            key="sup_knn_k",
        )
        if knn_auto_k:
            st.caption(f"★ Active Auto Best K = **{cur_best_k}** ({split['cv_folds']}-Fold CV)")
        knn_metric = st.selectbox("Distance Metric", ["euclidean", "manhattan", "cosine"], key="sup_knn_metric")
        knn_weights = st.selectbox("Weighting", ["distance", "uniform"], key="sup_knn_weights")
        run_knn = st.button(
            "Auto-Select Best K & Evaluate KNN" if knn_auto_k else "Train & Evaluate KNN",
            type="primary",
            use_container_width=True,
        )

with col2:
    with st.container(border=True):
        st.subheader("2. C4.5 Decision Tree")
        st.caption("Quinlan C4.5 from scratch (Entropy, Information Gain & SplitInfo Gain Ratio).")
        c45_auto_depth = st.checkbox("Auto-Select Best Max Depth (CV)", value=True, key="sup_c45_auto_depth")
        cur_c45 = st.session_state.get("supervised_results", {}).get("C4.5", {})
        cur_c45_depth = int(cur_c45.get("selected_max_depth", 6))
        c45_depth = st.slider(
            "Max Tree Depth",
            2,
            12,
            min(12, max(2, cur_c45_depth)),
            disabled=c45_auto_depth,
            key="sup_c45_depth",
        )
        if c45_auto_depth:
            st.caption(f"★ Active Auto Best Depth = **{cur_c45_depth}** ({split['cv_folds']}-Fold CV)")
        c45_split = st.number_input("Min Samples Split", 2, 30, 4, key="sup_c45_split")
        c45_gr = st.number_input("Min Gain Ratio", 0.0, 0.2, 0.01, step=0.005, key="sup_c45_gr")
        run_c45 = st.button(
            "Auto-Select Depth & Evaluate C4.5" if c45_auto_depth else "Train & Evaluate C4.5",
            type="primary",
            use_container_width=True,
        )

with col3:
    with st.container(border=True):
        st.subheader("3. CART Decision Tree")
        st.caption("Binary Gini splitting for Classification or Squared-Error tree for Regression.")
        cart_auto_depth = st.checkbox("Auto-Select Best Max Depth (CV)", value=True, key="sup_cart_auto_depth")
        cur_cart = st.session_state.get("supervised_results", {}).get("CART", {})
        cur_cart_depth = int(cur_cart.get("selected_max_depth", 6))
        cart_depth = st.slider(
            "Max Tree Depth",
            2,
            14,
            min(14, max(2, cur_cart_depth)),
            disabled=cart_auto_depth,
            key="sup_cart_depth",
        )
        if cart_auto_depth:
            st.caption(f"★ Active Auto Best Depth = **{cur_cart_depth}** ({split['cv_folds']}-Fold CV)")
        cart_split = st.number_input("Min Samples Split", 2, 30, 4, key="sup_cart_split")
        cart_leaf = st.number_input("Min Samples Leaf", 1, 20, 2, key="sup_cart_leaf")
        run_cart = st.button(
            "Auto-Select Depth & Evaluate CART" if cart_auto_depth else "Train & Evaluate CART",
            type="primary",
            use_container_width=True,
        )

run_all_sup = st.button("▶ Train All Supervised Models (KNN, C4.5, CART) on Shared Split", type="primary", use_container_width=True)


def _record_sup(key: str, res: dict) -> None:
    st.session_state["supervised_results"][key] = res
    if res["task_type"] == "classification":
        m_lbl = "F1-Score"
        m_val = f"{(res.get('f1_score') or 0)*100:.1f}%"
    else:
        m_lbl = "R² Score"
        m_val = f"{res['r2_score']:.3f}" if res.get("r2_score") is not None else "N/A"
    st.session_state["supervised_experiments"].insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Dataset": st.session_state.get("dataset_name"),
            "Target": split["target_col"],
            "Model": res["name"],
            "Task": res["task_type"],
            m_lbl: m_val,
            "Time (ms)": res["runtime_ms"],
        },
    )


if run_knn:
    res = run_knn_supervised(
        split,
        k=knn_k,
        metric=knn_metric,
        weights=knn_weights,
        seed=seed,
        auto_k=knn_auto_k,
    )
    _record_sup("KNN", res)
    st.success(f"{res['name']} evaluated in {res['runtime_ms']} ms.")

if run_c45:
    res = run_c45_supervised(
        split,
        max_depth=c45_depth,
        min_samples_split=c45_split,
        min_gain_ratio=c45_gr,
        seed=seed,
        auto_depth=c45_auto_depth,
    )
    _record_sup("C4.5", res)
    st.success(f"{res['name']} evaluated in {res['runtime_ms']} ms.")

if run_cart:
    res = run_cart_supervised(
        split,
        max_depth=cart_depth,
        min_samples_split=cart_split,
        min_samples_leaf=cart_leaf,
        seed=seed,
        auto_depth=cart_auto_depth,
    )
    _record_sup("CART", res)
    st.success(f"{res['name']} evaluated in {res['runtime_ms']} ms.")

if run_all_sup:
    suite = run_all_supervised(
        split,
        params={
            "KNN": {"k": knn_k, "auto_k": knn_auto_k, "metric": knn_metric, "weights": knn_weights},
            "C4.5": {
                "max_depth": c45_depth,
                "auto_depth": c45_auto_depth,
                "min_samples_split": c45_split,
                "min_gain_ratio": c45_gr,
            },
            "CART": {
                "max_depth": cart_depth,
                "auto_depth": cart_auto_depth,
                "min_samples_split": cart_split,
                "min_samples_leaf": cart_leaf,
            },
        },
        seed=seed,
    )
    for k, v in suite.items():
        _record_sup(k, v)
    st.success("Trained KNN, C4.5, and CART on the shared holdout split.")

sup_results = st.session_state.get("supervised_results", {})
if sup_results:
    st.subheader("Inspect Model Evaluation & Predictions")
    sel_name = st.selectbox("Model Details", list(sup_results.keys()), key="sup_inspect")
    res = sup_results[sel_name]

    if res["task_type"] == "classification":
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{(res.get('accuracy') or 0)*100:.1f}%")
        m2.metric("Precision", f"{(res.get('precision') or 0)*100:.1f}%")
        m3.metric("Recall", f"{(res.get('recall') or 0)*100:.1f}%")
        m4.metric("F1-Score", f"{(res.get('f1_score') or 0)*100:.1f}%")
        m5.metric("ROC-AUC", f"{res['roc_auc']:.3f}" if res.get("roc_auc") is not None else "N/A")

        d_left, d_right = st.columns(2)
        with d_left:
            if res.get("confusion_matrix") is not None:
                st.plotly_chart(plot_confusion_matrix(res["confusion_matrix"], split["class_labels"], res["name"]), use_container_width=True)
        with d_right:
            if res.get("classification_report"):
                st.markdown("**Per-Class Classification Report**")
                st.dataframe(pd.DataFrame(res["classification_report"]), use_container_width=True, hide_index=True)
            if res.get("root_summary"):
                st.caption(res["root_summary"])
    else:
        if res.get("note"):
            st.warning(res["note"])
        else:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("MAE ↓", f"{res['mae']:.4f}")
            r2.metric("MSE ↓", f"{res['mse']:.4f}")
            r3.metric("RMSE ↓", f"{res['rmse']:.4f}")
            r4.metric("R² Score ↑", f"{res['r2_score']:.4f}")
            st.plotly_chart(plot_regression_fit(res["y_actual"], res["y_pred"], res["name"], split["target_col"]), use_container_width=True)

    if res.get("id") == "knn" and res.get("k_search"):
        st.plotly_chart(
            plot_knn_k_curve(res["k_search"], int(res.get("selected_k", 5)), res["task_type"]),
            use_container_width=True,
        )
    elif res.get("id") in ("c45", "cart") and res.get("depth_search"):
        st.plotly_chart(
            plot_tree_depth_curve(
                res["depth_search"],
                int(res.get("selected_max_depth", 6)),
                res["short_label"],
                res["task_type"],
            ),
            use_container_width=True,
        )
