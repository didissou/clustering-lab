from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def get_default_target_column(df: pd.DataFrame, ground_truth_col: Optional[str] = None) -> str:
    if ground_truth_col and ground_truth_col in df.columns:
        return ground_truth_col
    for cand in ("Species", "Origin", "RiskSegment", "target", "Target", "label", "class"):
        if cand in df.columns:
            return cand
    non_id = [c for c in df.columns if not c.lower().endswith("id")]
    return non_id[-1] if non_id else df.columns[-1]


def detect_task_type(series: pd.Series, override: str = "auto") -> str:
    if override in ("classification", "regression"):
        return override
    if pd.api.types.is_numeric_dtype(series):
        nunique = int(series.dropna().nunique())
        if nunique <= 12 and pd.api.types.is_integer_dtype(series):
            return "classification"
        return "regression" if nunique > 12 else "classification"
    return "classification"


def _clean_feature_frame(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    feat_cols = [
        c
        for c in df.columns
        if c != target_col and c.lower() not in ("employeeid", "carname", "id", "rowid")
    ]
    if not feat_cols:
        feat_cols = [c for c in df.columns if c != target_col]

    sub = df[feat_cols + [target_col]].dropna(subset=[target_col]).copy()
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(sub[c]):
            med = float(sub[c].median()) if not sub[c].dropna().empty else 0.0
            sub[c] = sub[c].fillna(med)
        else:
            mode = sub[c].mode(dropna=True)
            fill_val = str(mode.iloc[0]) if not mode.empty else "Unknown"
            sub[c] = sub[c].astype(str).fillna(fill_val)
    return sub[feat_cols], sub[target_col]


def prepare_supervised_split(
    df: pd.DataFrame,
    target_col: str,
    test_ratio: float = 0.2,
    cv_folds: int = 5,
    task_override: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    X_raw, y_raw = _clean_feature_frame(df, target_col)
    task_type = detect_task_type(y_raw, override=task_override)
    feature_names = X_raw.columns.tolist()
    numeric_cols = [c for c in feature_names if pd.api.types.is_numeric_dtype(X_raw[c])]
    cat_cols = [c for c in feature_names if c not in numeric_cols]

    class_labels: List[str] = []
    if task_type == "classification":
        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw.astype(str))
        class_labels = [str(c) for c in le.classes_]
        counts = pd.Series(y_enc).value_counts()
        stratify_arg = y_enc if int(counts.min()) >= 2 else None
    else:
        y_enc = pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        stratify_arg = None

    idx = np.arange(len(X_raw))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=float(test_ratio),
        random_state=int(seed),
        stratify=stratify_arg,
    )

    X_train_raw = X_raw.iloc[train_idx].reset_index(drop=True)
    X_test_raw = X_raw.iloc[test_idx].reset_index(drop=True)
    y_train = y_enc[train_idx]
    y_test = y_enc[test_idx]

    # Ordinal numeric matrix for CART (handles mixed numeric + categorical cleanly without leakage)
    X_train_num = X_train_raw.copy()
    X_test_num = X_test_raw.copy()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train_num[cat_cols] = enc.fit_transform(X_train_raw[cat_cols].astype(str))
        X_test_num[cat_cols] = enc.transform(X_test_raw[cat_cols].astype(str))

    X_train_mat = X_train_num.to_numpy(dtype=float)
    X_test_mat = X_test_num.to_numpy(dtype=float)

    # Fit StandardScaler strictly on train fold for KNN
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_mat)
    X_test_scaled = scaler.transform(X_test_mat)

    return {
        "target_col": target_col,
        "task_type": task_type,
        "test_ratio": float(test_ratio),
        "cv_folds": int(cv_folds),
        "feature_names": feature_names,
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "class_labels": class_labels,
        "train_size": int(len(X_train_raw)),
        "test_size": int(len(X_test_raw)),
        "X_raw": X_raw.reset_index(drop=True),
        "y_all": y_enc,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train_num": X_train_mat,
        "X_test_num": X_test_mat,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
    }


@dataclass
class _C45Node:
    is_leaf: bool
    pred_class: int
    class_probs: np.ndarray
    feature_idx: Optional[int] = None
    feature_name: Optional[str] = None
    is_numeric: bool = True
    threshold: Optional[float] = None
    left: Optional["_C45Node"] = None
    right: Optional["_C45Node"] = None
    children: Optional[Dict[str, "_C45Node"]] = None


class C45Classifier:
    """True Quinlan C4.5 Decision Tree implemented from scratch with Gain Ratio (IG / SplitInfo),
    supporting both numeric threshold splits and native categorical multi-way splits."""

    def __init__(self, max_depth: int = 6, min_samples_split: int = 4, min_gain_ratio: float = 0.01):
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_gain_ratio = float(min_gain_ratio)
        self.root_: Optional[_C45Node] = None
        self.n_classes_: int = 0
        self.feature_names_: List[str] = []
        self.is_numeric_: List[bool] = []
        self.feature_importances_: np.ndarray = np.array([])
        self.depth_: int = 0
        self.leaf_count_: int = 0

    @staticmethod
    def _entropy(y: np.ndarray) -> float:
        n = len(y)
        if n == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / n
        return float(-np.sum([p * math.log2(p) for p in probs if p > 0]))

    @staticmethod
    def _split_info(subset_sizes: List[int], total: int) -> float:
        si = 0.0
        for sz in subset_sizes:
            if sz > 0:
                p = sz / total
                si -= p * math.log2(p)
        return si

    def _class_probs(self, y: np.ndarray) -> np.ndarray:
        counts = np.bincount(y.astype(int), minlength=self.n_classes_).astype(float)
        # Laplace smoothing
        probs = (counts + 1.0) / (len(y) + max(1, self.n_classes_))
        return probs

    def _best_split(self, X_rows: np.ndarray, y: np.ndarray) -> Optional[Dict[str, Any]]:
        n = len(y)
        base_ent = self._entropy(y)
        candidates: List[Dict[str, Any]] = []

        for f_idx in range(X_rows.shape[1]):
            col = X_rows[:, f_idx]
            if self.is_numeric_[f_idx]:
                vals = col.astype(float)
                uniq = np.unique(vals)
                if len(uniq) < 2:
                    continue
                order = np.argsort(vals)
                s_vals = vals[order]
                s_y = y[order]

                best_ig = -1.0
                best_thresh = None
                best_gr = -1.0
                step = max(1, len(s_vals) // 48)
                for i in range(step, len(s_vals), step):
                    if s_vals[i] == s_vals[i - 1]:
                        continue
                    thresh = 0.5 * (float(s_vals[i - 1]) + float(s_vals[i]))
                    left_mask = vals <= thresh
                    n_l = int(np.sum(left_mask))
                    n_r = n - n_l
                    if n_l == 0 or n_r == 0:
                        continue
                    rem = (n_l / n) * self._entropy(y[left_mask]) + (n_r / n) * self._entropy(y[~left_mask])
                    ig = base_ent - rem
                    si = self._split_info([n_l, n_r], n)
                    gr = ig / si if si > 1e-12 else 0.0
                    if ig > best_ig:
                        best_ig = ig
                        best_gr = gr
                        best_thresh = thresh

                if best_thresh is not None and best_ig > 1e-12:
                    candidates.append(
                        {
                            "feature_idx": f_idx,
                            "is_numeric": True,
                            "threshold": best_thresh,
                            "ig": best_ig,
                            "gain_ratio": best_gr,
                        }
                    )
            else:
                str_col = col.astype(str)
                cats, inv = np.unique(str_col, return_inverse=True)
                if len(cats) < 2:
                    continue
                rem = 0.0
                sizes: List[int] = []
                for c_i in range(len(cats)):
                    mask = inv == c_i
                    sz = int(np.sum(mask))
                    sizes.append(sz)
                    rem += (sz / n) * self._entropy(y[mask])
                ig = base_ent - rem
                si = self._split_info(sizes, n)
                gr = ig / si if si > 1e-12 else 0.0
                if ig > 1e-12:
                    candidates.append(
                        {
                            "feature_idx": f_idx,
                            "is_numeric": False,
                            "cats": cats.tolist(),
                            "ig": ig,
                            "gain_ratio": gr,
                        }
                    )

        if not candidates:
            return None

        avg_ig = float(np.mean([c["ig"] for c in candidates]))
        above_avg = [c for c in candidates if c["ig"] >= avg_ig - 1e-12]
        pool = above_avg if above_avg else candidates
        best = max(pool, key=lambda c: c["gain_ratio"])
        if best["gain_ratio"] < self.min_gain_ratio:
            return None
        return best

    def _build(self, X_rows: np.ndarray, y: np.ndarray, depth: int, importances: np.ndarray) -> _C45Node:
        self.depth_ = max(self.depth_, depth)
        counts = np.bincount(y.astype(int), minlength=self.n_classes_)
        majority = int(np.argmax(counts))
        probs = self._class_probs(y)

        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) <= 1:
            self.leaf_count_ += 1
            return _C45Node(is_leaf=True, pred_class=majority, class_probs=probs)

        split = self._best_split(X_rows, y)
        if split is None:
            self.leaf_count_ += 1
            return _C45Node(is_leaf=True, pred_class=majority, class_probs=probs)

        f_idx = int(split["feature_idx"])
        importances[f_idx] += len(y) * float(split["ig"])

        if split["is_numeric"]:
            thresh = float(split["threshold"])
            left_mask = X_rows[:, f_idx].astype(float) <= thresh
            right_mask = ~left_mask
            if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                self.leaf_count_ += 1
                return _C45Node(is_leaf=True, pred_class=majority, class_probs=probs)
            left_node = self._build(X_rows[left_mask], y[left_mask], depth + 1, importances)
            right_node = self._build(X_rows[right_mask], y[right_mask], depth + 1, importances)
            return _C45Node(
                is_leaf=False,
                pred_class=majority,
                class_probs=probs,
                feature_idx=f_idx,
                feature_name=self.feature_names_[f_idx],
                is_numeric=True,
                threshold=thresh,
                left=left_node,
                right=right_node,
            )

        children: Dict[str, _C45Node] = {}
        str_col = X_rows[:, f_idx].astype(str)
        for cat_val in split["cats"]:
            mask = str_col == str(cat_val)
            if np.sum(mask) > 0:
                children[str(cat_val)] = self._build(X_rows[mask], y[mask], depth + 1, importances)
        return _C45Node(
            is_leaf=False,
            pred_class=majority,
            class_probs=probs,
            feature_idx=f_idx,
            feature_name=self.feature_names_[f_idx],
            is_numeric=False,
            children=children,
        )

    def fit(self, X_df: pd.DataFrame, y: np.ndarray, n_classes: Optional[int] = None) -> "C45Classifier":
        self.feature_names_ = X_df.columns.tolist()
        self.is_numeric_ = [bool(pd.api.types.is_numeric_dtype(X_df[c])) for c in self.feature_names_]
        self.n_classes_ = int(n_classes) if n_classes is not None else int(np.max(y) + 1)
        self.depth_ = 0
        self.leaf_count_ = 0
        importances = np.zeros(len(self.feature_names_), dtype=float)
        self.root_ = self._build(X_df.to_numpy(dtype=object), y.astype(int), 0, importances)
        total_imp = float(np.sum(importances))
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def _predict_row(self, row: np.ndarray) -> Tuple[int, np.ndarray]:
        node = self.root_
        while node is not None and not node.is_leaf:
            val = row[node.feature_idx]
            if node.is_numeric:
                node = node.left if float(val) <= float(node.threshold) else node.right
            else:
                nxt = (node.children or {}).get(str(val))
                if nxt is None:
                    return node.pred_class, node.class_probs
                node = nxt
        if node is None:
            return 0, np.ones(self.n_classes_) / max(1, self.n_classes_)
        return node.pred_class, node.class_probs

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        arr = X_df.to_numpy(dtype=object)
        return np.vstack([self._predict_row(arr[i])[1] for i in range(len(arr))])

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        arr = X_df.to_numpy(dtype=object)
        return np.array([self._predict_row(arr[i])[0] for i in range(len(arr))], dtype=int)

    def root_summary(self) -> str:
        if self.root_ is None or self.root_.is_leaf:
            return "Single Leaf Tree"
        if self.root_.is_numeric:
            return f"Root GainRatio split: {self.root_.feature_name} <= {self.root_.threshold:.3f}"
        return f"Root GainRatio multi-way split on {self.root_.feature_name}"


def _evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_labels: List[str],
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_labels))))
    rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_labels))),
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    report_rows = [
        {
            "Class": lbl,
            "Precision": round(float(rep[lbl]["precision"]), 4),
            "Recall": round(float(rep[lbl]["recall"]), 4),
            "F1-Score": round(float(rep[lbl]["f1-score"]), 4),
            "Support": int(rep[lbl]["support"]),
        }
        for lbl in class_labels
        if lbl in rep
    ]

    roc_auc: Optional[float] = None
    roc_curves: List[Dict[str, Any]] = []
    if y_proba is not None and len(np.unique(y_true)) >= 2:
        try:
            n_cls = len(class_labels)
            if n_cls == 2 and y_proba.shape[1] >= 2:
                fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1], pos_label=1)
                roc_auc = float(roc_auc_score(y_true, y_proba[:, 1]))
                roc_curves.append({"label": class_labels[1], "auc": roc_auc, "fpr": fpr.tolist(), "tpr": tpr.tolist()})
            elif n_cls > 2 and y_proba.shape[1] == n_cls:
                roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
                aucs: List[float] = []
                for ci, cname in enumerate(class_labels):
                    y_bin = (y_true == ci).astype(int)
                    if 0 < np.sum(y_bin) < len(y_bin):
                        fpr, tpr, _ = roc_curve(y_bin, y_proba[:, ci])
                        c_auc = float(roc_auc_score(y_bin, y_proba[:, ci]))
                        aucs.append(c_auc)
                        roc_curves.append({"label": cname, "auc": c_auc, "fpr": fpr.tolist(), "tpr": tpr.tolist()})
        except Exception:
            roc_auc = None

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report_rows,
        "roc_curves": roc_curves,
    }


def _evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(max(0.0, mse)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2_score": r2,
        "y_actual": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


def optimize_knn_best_k(
    split: Dict[str, Any],
    metric: str = "euclidean",
    weights: str = "distance",
    k_min: int = 1,
    k_max: int = 21,
    seed: int = 42,
) -> Dict[str, Any]:
    task_type = split["task_type"]
    cv_folds = int(split["cv_folds"])
    X_tr_num = split["X_train_num"]
    y_tr = split["y_train"]
    n = len(X_tr_num)

    if n < 4:
        return {"best_k": max(1, min(3, n)), "best_cv_mean": None, "best_cv_std": None, "candidates": []}

    if task_type == "classification":
        min_cls = int(pd.Series(y_tr).value_counts().min())
        n_splits = min(cv_folds, max(2, min_cls))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        fold_iter = list(splitter.split(X_tr_num, y_tr))
    else:
        n_splits = min(cv_folds, max(2, n))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        fold_iter = list(splitter.split(X_tr_num))

    min_fold_len = min(len(tr_i) for tr_i, _ in fold_iter)
    upper_k = max(k_min, min(k_max, min_fold_len))

    fold_scaled = []
    for tr_i, va_i in fold_iter:
        sc = StandardScaler()
        fold_scaled.append((sc.fit_transform(X_tr_num[tr_i]), y_tr[tr_i], sc.transform(X_tr_num[va_i]), y_tr[va_i]))

    candidates: List[Dict[str, Any]] = []
    for k_cand in range(k_min, upper_k + 1):
        scores = []
        for X_f_tr, y_f_tr, X_f_va, y_f_va in fold_scaled:
            if task_type == "classification":
                m_cv = KNeighborsClassifier(n_neighbors=k_cand, metric=metric, weights=weights)
                m_cv.fit(X_f_tr, y_f_tr)
                scores.append(accuracy_score(y_f_va, m_cv.predict(X_f_va)))
            else:
                m_cv = KNeighborsRegressor(n_neighbors=k_cand, metric=metric, weights=weights)
                m_cv.fit(X_f_tr, y_f_tr)
                scores.append(r2_score(y_f_va, m_cv.predict(X_f_va)))
        candidates.append(
            {
                "k": int(k_cand),
                "cv_mean": round(float(np.mean(scores)), 4),
                "cv_std": round(float(np.std(scores)), 4),
            }
        )

    best_cand = max(
        candidates,
        key=lambda c: (round(c["cv_mean"], 6), -c["cv_std"], 1 if c["k"] >= 3 else 0, -c["k"]),
    )
    return {
        "best_k": int(best_cand["k"]),
        "best_cv_mean": float(best_cand["cv_mean"]),
        "best_cv_std": float(best_cand["cv_std"]),
        "candidates": candidates,
    }


def run_knn_supervised(
    split: Dict[str, Any],
    k: int = 5,
    metric: str = "euclidean",
    weights: str = "distance",
    seed: int = 42,
    auto_k: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    task_type = split["task_type"]
    X_tr = split["X_train_scaled"]
    X_te = split["X_test_scaled"]
    y_tr = split["y_train"]
    y_te = split["y_test"]

    k_opt = optimize_knn_best_k(split, metric=metric, weights=weights, seed=seed)
    eff_k = k_opt["best_k"] if auto_k else min(int(k), max(1, len(X_tr) - 1))
    matched = next((c for c in k_opt["candidates"] if c["k"] == eff_k), None)
    cv_mean = matched["cv_mean"] if matched else k_opt["best_cv_mean"]
    cv_std = matched["cv_std"] if matched else k_opt["best_cv_std"]

    display_name = f"KNN (Auto K={eff_k})" if auto_k else f"KNN (K={eff_k})"
    params_summary = (
        f"auto_k -> best k={eff_k} ({split['cv_folds']}-Fold CV), metric={metric}, weights={weights}"
        if auto_k
        else f"k={eff_k}, metric={metric}, weights={weights}"
    )

    if task_type == "classification":
        model = KNeighborsClassifier(n_neighbors=eff_k, metric=metric, weights=weights)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)
        cls_metrics = _evaluate_classification(y_te, y_pred, y_proba, split["class_labels"])
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "id": "knn",
            "name": display_name,
            "short_label": "KNN",
            "task_type": task_type,
            "params_summary": params_summary,
            "runtime_ms": elapsed,
            "cv_mean": float(cv_mean or 0.0),
            "cv_std": float(cv_std or 0.0),
            "selected_k": int(eff_k),
            "auto_k": bool(auto_k),
            "k_search": k_opt["candidates"],
            **cls_metrics,
        }

    model = KNeighborsRegressor(n_neighbors=eff_k, metric=metric, weights=weights)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    reg_metrics = _evaluate_regression(y_te, y_pred)
    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "id": "knn",
        "name": display_name,
        "short_label": "KNN",
        "task_type": task_type,
        "params_summary": params_summary,
        "runtime_ms": elapsed,
        "cv_mean": float(cv_mean or 0.0),
        "cv_std": float(cv_std or 0.0),
        "selected_k": int(eff_k),
        "auto_k": bool(auto_k),
        "k_search": k_opt["candidates"],
        **reg_metrics,
    }


def optimize_tree_max_depth(
    split: Dict[str, Any],
    model_type: str = "cart",
    min_samples_split: int = 4,
    min_samples_leaf: int = 2,
    min_gain_ratio: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    task_type = split["task_type"]
    if model_type == "c45" and task_type != "classification":
        return {"best_depth": 6, "best_cv_mean": None, "best_cv_std": None, "candidates": []}

    cv_folds = int(split["cv_folds"])
    X_tr_raw = split["X_train_raw"]
    X_tr_num = split["X_train_num"]
    y_tr = split["y_train"]
    n = len(y_tr)

    if n < 6:
        return {"best_depth": 4, "best_cv_mean": None, "best_cv_std": None, "candidates": []}

    max_cv_rows = 450
    if n > max_cv_rows:
        strat = None
        if task_type == "classification":
            min_cls_all = int(pd.Series(y_tr).value_counts().min())
            if min_cls_all >= 2:
                strat = y_tr
        sub_idx, _ = train_test_split(
            np.arange(n),
            train_size=max_cv_rows,
            stratify=strat,
            random_state=int(seed),
        )
        X_sub_raw = X_tr_raw.iloc[sub_idx].reset_index(drop=True)
        X_sub_num = X_tr_num[sub_idx]
        y_sub = y_tr[sub_idx]
    else:
        X_sub_raw = X_tr_raw
        X_sub_num = X_tr_num
        y_sub = y_tr

    if task_type == "classification":
        min_cls = int(pd.Series(y_sub).value_counts().min())
        n_splits = min(cv_folds, max(2, min_cls))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        fold_iter = list(splitter.split(X_sub_num, y_sub))
    else:
        n_splits = min(cv_folds, max(2, len(y_sub)))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        fold_iter = list(splitter.split(X_sub_num))

    depth_range = range(2, 13) if model_type == "c45" else range(2, 15)
    n_cls = len(split["class_labels"])
    candidates: List[Dict[str, Any]] = []

    for d_cand in depth_range:
        scores = []
        for tr_i, va_i in fold_iter:
            if model_type == "c45":
                m_cv = C45Classifier(
                    max_depth=d_cand,
                    min_samples_split=min_samples_split,
                    min_gain_ratio=min_gain_ratio,
                )
                m_cv.fit(X_sub_raw.iloc[tr_i], y_sub[tr_i], n_classes=n_cls)
                scores.append(accuracy_score(y_sub[va_i], m_cv.predict(X_sub_raw.iloc[va_i])))
            elif task_type == "classification":
                m_cv = DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=int(d_cand),
                    min_samples_split=int(min_samples_split),
                    min_samples_leaf=int(min_samples_leaf),
                    random_state=int(seed),
                )
                m_cv.fit(X_sub_num[tr_i], y_sub[tr_i])
                scores.append(accuracy_score(y_sub[va_i], m_cv.predict(X_sub_num[va_i])))
            else:
                m_cv = DecisionTreeRegressor(
                    criterion="squared_error",
                    max_depth=int(d_cand),
                    min_samples_split=int(min_samples_split),
                    min_samples_leaf=int(min_samples_leaf),
                    random_state=int(seed),
                )
                m_cv.fit(X_sub_num[tr_i], y_sub[tr_i])
                scores.append(r2_score(y_sub[va_i], m_cv.predict(X_sub_num[va_i])))
        candidates.append(
            {
                "max_depth": int(d_cand),
                "cv_mean": round(float(np.mean(scores)), 4),
                "cv_std": round(float(np.std(scores)), 4),
            }
        )

    best_cand = max(
        candidates,
        key=lambda c: (round(c["cv_mean"], 5), -c["cv_std"], -c["max_depth"]),
    )
    return {
        "best_depth": int(best_cand["max_depth"]),
        "best_cv_mean": float(best_cand["cv_mean"]),
        "best_cv_std": float(best_cand["cv_std"]),
        "candidates": candidates,
    }


def run_c45_supervised(
    split: Dict[str, Any],
    max_depth: int = 6,
    min_samples_split: int = 4,
    min_gain_ratio: float = 0.01,
    seed: int = 42,
    auto_depth: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    task_type = split["task_type"]
    if task_type != "classification":
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "id": "c45",
            "name": "C4.5 Decision Tree (Gain Ratio)",
            "short_label": "C4.5",
            "task_type": task_type,
            "params_summary": f"max_depth={max_depth}, min_split={min_samples_split}",
            "runtime_ms": elapsed,
            "cv_mean": None,
            "cv_std": None,
            "selected_max_depth": int(max_depth),
            "auto_depth": bool(auto_depth),
            "depth_search": [],
            "mae": None,
            "mse": None,
            "rmse": None,
            "r2_score": None,
            "y_actual": [],
            "y_pred": [],
            "note": "C4.5 (Quinlan Gain Ratio) supports Classification targets only. Use CART or KNN for Regression.",
        }

    X_tr = split["X_train_raw"]
    X_te = split["X_test_raw"]
    y_tr = split["y_train"]
    y_te = split["y_test"]
    n_cls = len(split["class_labels"])

    depth_opt = optimize_tree_max_depth(
        split,
        model_type="c45",
        min_samples_split=min_samples_split,
        min_gain_ratio=min_gain_ratio,
        seed=seed,
    )
    eff_depth = int(depth_opt["best_depth"]) if auto_depth else int(max_depth)
    matched = next((c for c in depth_opt["candidates"] if c["max_depth"] == eff_depth), None)

    tree = C45Classifier(max_depth=eff_depth, min_samples_split=min_samples_split, min_gain_ratio=min_gain_ratio)
    tree.fit(X_tr, y_tr, n_classes=n_cls)
    y_pred = tree.predict(X_te)
    y_proba = tree.predict_proba(X_te)
    cls_metrics = _evaluate_classification(y_te, y_pred, y_proba, split["class_labels"])

    if matched is not None:
        cv_mean = float(matched["cv_mean"])
        cv_std = float(matched["cv_std"])
    else:
        cv = StratifiedKFold(n_splits=min(int(split["cv_folds"]), max(2, int(pd.Series(y_tr).value_counts().min()))), shuffle=True, random_state=int(seed))
        cv_scores = []
        for tr_i, va_i in cv.split(X_tr, y_tr):
            m_cv = C45Classifier(max_depth=eff_depth, min_samples_split=min_samples_split, min_gain_ratio=min_gain_ratio)
            m_cv.fit(X_tr.iloc[tr_i], y_tr[tr_i], n_classes=n_cls)
            cv_scores.append(accuracy_score(y_tr[va_i], m_cv.predict(X_tr.iloc[va_i])))
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

    display_name = f"C4.5 Decision Tree (Auto Depth={eff_depth})" if auto_depth else f"C4.5 Decision Tree (Depth={eff_depth})"
    params_summary = (
        f"auto_depth -> best max_depth={eff_depth} ({split['cv_folds']}-Fold CV), min_split={min_samples_split}, min_gr={min_gain_ratio}"
        if auto_depth
        else f"max_depth={eff_depth}, min_split={min_samples_split}, min_gr={min_gain_ratio}"
    )

    fi = [
        {"Feature": fname, "Importance": round(float(imp), 4)}
        for fname, imp in sorted(zip(split["feature_names"], tree.feature_importances_), key=lambda x: x[1], reverse=True)
    ]
    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "id": "c45",
        "name": display_name,
        "short_label": "C4.5",
        "task_type": task_type,
        "params_summary": params_summary,
        "runtime_ms": elapsed,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "selected_max_depth": int(eff_depth),
        "auto_depth": bool(auto_depth),
        "depth_search": depth_opt["candidates"],
        "tree_depth": tree.depth_,
        "leaf_count": tree.leaf_count_,
        "root_summary": tree.root_summary(),
        "feature_importances": fi,
        **cls_metrics,
    }


def run_cart_supervised(
    split: Dict[str, Any],
    max_depth: int = 6,
    min_samples_split: int = 4,
    min_samples_leaf: int = 2,
    seed: int = 42,
    auto_depth: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    task_type = split["task_type"]
    X_tr = split["X_train_num"]
    X_te = split["X_test_num"]
    y_tr = split["y_train"]
    y_te = split["y_test"]
    cv_folds = int(split["cv_folds"])

    depth_opt = optimize_tree_max_depth(
        split,
        model_type="cart",
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        seed=seed,
    )
    eff_depth = int(depth_opt["best_depth"]) if auto_depth else int(max_depth)
    matched = next((c for c in depth_opt["candidates"] if c["max_depth"] == eff_depth), None)

    if task_type == "classification":
        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=int(eff_depth),
            min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf),
            random_state=int(seed),
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)
        cls_metrics = _evaluate_classification(y_te, y_pred, y_proba, split["class_labels"])

        if matched is not None:
            cv_mean = float(matched["cv_mean"])
            cv_std = float(matched["cv_std"])
        else:
            cv = StratifiedKFold(n_splits=min(cv_folds, max(2, int(pd.Series(y_tr).value_counts().min()))), shuffle=True, random_state=int(seed))
            cv_scores = []
            for tr_i, va_i in cv.split(X_tr, y_tr):
                m_cv = DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=int(eff_depth),
                    min_samples_split=int(min_samples_split),
                    min_samples_leaf=int(min_samples_leaf),
                    random_state=int(seed),
                )
                m_cv.fit(X_tr[tr_i], y_tr[tr_i])
                cv_scores.append(accuracy_score(y_tr[va_i], m_cv.predict(X_tr[va_i])))
            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

        display_name = f"CART (Gini, Auto Depth={eff_depth})" if auto_depth else f"CART (Gini, Depth={eff_depth})"
        params_summary = (
            f"auto_depth -> best max_depth={eff_depth} ({cv_folds}-Fold CV), criterion=gini, min_leaf={min_samples_leaf}"
            if auto_depth
            else f"criterion=gini, max_depth={eff_depth}, min_leaf={min_samples_leaf}"
        )
        fi = [
            {"Feature": fname, "Importance": round(float(imp), 4)}
            for fname, imp in sorted(zip(split["feature_names"], model.feature_importances_), key=lambda x: x[1], reverse=True)
        ]
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "id": "cart",
            "name": display_name,
            "short_label": "CART",
            "task_type": task_type,
            "params_summary": params_summary,
            "runtime_ms": elapsed,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "selected_max_depth": int(eff_depth),
            "auto_depth": bool(auto_depth),
            "depth_search": depth_opt["candidates"],
            "tree_depth": int(model.get_depth()),
            "leaf_count": int(model.get_n_leaves()),
            "feature_importances": fi,
            **cls_metrics,
        }

    model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=int(eff_depth),
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        random_state=int(seed),
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    reg_metrics = _evaluate_regression(y_te, y_pred)

    if matched is not None:
        cv_mean = float(matched["cv_mean"])
        cv_std = float(matched["cv_std"])
    else:
        cv = KFold(n_splits=min(cv_folds, max(2, len(X_tr))), shuffle=True, random_state=int(seed))
        cv_scores = []
        for tr_i, va_i in cv.split(X_tr):
            m_cv = DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=int(eff_depth),
                min_samples_split=int(min_samples_split),
                min_samples_leaf=int(min_samples_leaf),
                random_state=int(seed),
            )
            m_cv.fit(X_tr[tr_i], y_tr[tr_i])
            cv_scores.append(r2_score(y_tr[va_i], m_cv.predict(X_tr[va_i])))
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

    display_name = f"CART (Regression, Auto Depth={eff_depth})" if auto_depth else f"CART (Regression, Depth={eff_depth})"
    params_summary = (
        f"auto_depth -> best max_depth={eff_depth} ({cv_folds}-Fold CV), criterion=squared_error, min_leaf={min_samples_leaf}"
        if auto_depth
        else f"criterion=squared_error, max_depth={eff_depth}, min_leaf={min_samples_leaf}"
    )
    fi = [
        {"Feature": fname, "Importance": round(float(imp), 4)}
        for fname, imp in sorted(zip(split["feature_names"], model.feature_importances_), key=lambda x: x[1], reverse=True)
    ]
    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "id": "cart",
        "name": display_name,
        "short_label": "CART",
        "task_type": task_type,
        "params_summary": params_summary,
        "runtime_ms": elapsed,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "selected_max_depth": int(eff_depth),
        "auto_depth": bool(auto_depth),
        "depth_search": depth_opt["candidates"],
        "tree_depth": int(model.get_depth()),
        "leaf_count": int(model.get_n_leaves()),
        "feature_importances": fi,
        **reg_metrics,
    }


def run_all_supervised(
    split: Dict[str, Any],
    params: Optional[Dict[str, Dict[str, Any]]] = None,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    cfg = params or {}
    knn_cfg = cfg.get("KNN", {})
    c45_cfg = cfg.get("C4.5", {})
    cart_cfg = cfg.get("CART", {})
    return {
        "KNN": run_knn_supervised(
            split,
            k=knn_cfg.get("k", 5),
            metric=knn_cfg.get("metric", "euclidean"),
            weights=knn_cfg.get("weights", "distance"),
            seed=seed,
            auto_k=knn_cfg.get("auto_k", True),
        ),
        "C4.5": run_c45_supervised(
            split,
            max_depth=c45_cfg.get("max_depth", 6),
            min_samples_split=c45_cfg.get("min_samples_split", 4),
            min_gain_ratio=c45_cfg.get("min_gain_ratio", 0.01),
            seed=seed,
            auto_depth=c45_cfg.get("auto_depth", True),
        ),
        "CART": run_cart_supervised(
            split,
            max_depth=cart_cfg.get("max_depth", 6),
            min_samples_split=cart_cfg.get("min_samples_split", 4),
            min_samples_leaf=cart_cfg.get("min_samples_leaf", 2),
            seed=seed,
            auto_depth=cart_cfg.get("auto_depth", True),
        ),
    }


def recommend_best_supervised(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items = list(results.values())
    task_type = items[0]["task_type"] if items else "classification"
    if task_type == "classification":
        ranked = sorted(
            items,
            key=lambda r: (r.get("f1_score") or -1.0, r.get("accuracy") or -1.0, r.get("cv_mean") or -1.0),
            reverse=True,
        )
        best = ranked[0]
        explanation = (
            f"{best['name']} achieved the highest test Macro F1-Score ({(best.get('f1_score') or 0)*100:.1f}%) "
            f"and Accuracy ({(best.get('accuracy') or 0)*100:.1f}%) with "
            f"{(best.get('cv_mean') or 0)*100:.1f}% cross-validation accuracy."
        )
    else:
        ranked = sorted(
            items,
            key=lambda r: (r.get("r2_score") if r.get("r2_score") is not None else -1e9),
            reverse=True,
        )
        best = ranked[0]
        explanation = (
            f"{best['name']} achieved the strongest regression fit on the shared holdout split "
            f"(R² = {best.get('r2_score', 0):.3f}, RMSE = {best.get('rmse', 0):.3f})."
        )
    return {"best": best, "ranked": ranked, "explanation": explanation}
