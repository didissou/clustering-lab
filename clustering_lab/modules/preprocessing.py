from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def preprocess_dataframe(
    df: pd.DataFrame,
    selected_features: List[str],
    missing_strategy: str = "mean",
    remove_duplicates: bool = True,
    encode_categorical: bool = True,
    scaling_method: str = "StandardScaler",
    ground_truth_col: Optional[str] = None,
    outlier_strategy: str = "none",
) -> Dict[str, object]:
    """
    Execute real data preprocessing before clustering:
      - Missing values (mean, median, mode, or drop)
      - Duplicate removal
      - Outlier removal (none, IQR 1.5x, or Z-Score |z|>3)
      - Categorical encoding (LabelEncoder / safe numeric conversion)
      - Feature scaling (StandardScaler, MinMaxScaler, or None)
    Returns clean DataFrame, numeric NumPy matrix, before/after descriptive stats, and optional ground-truth array.
    """
    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")
    if not selected_features:
        raise ValueError("Please select at least one feature for clustering.")

    work = df.copy()
    raw_numeric = work[selected_features].select_dtypes(include=["number"])
    before_stats = (
        raw_numeric.describe().T[["count", "mean", "std", "min", "max"]].round(4)
        if not raw_numeric.empty
        else pd.DataFrame()
    )

    duplicates_removed = 0
    if remove_duplicates:
        before_rows = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_rows - len(work)

    # Keep only selected features + optional ground truth column
    cols_to_keep = list(dict.fromkeys(selected_features + ([ground_truth_col] if ground_truth_col and ground_truth_col in work.columns else [])))
    work = work[cols_to_keep].copy()

    missing_before = int(work[selected_features].isna().sum().sum())
    rows_dropped = 0

    if missing_strategy == "drop":
        before_drop = len(work)
        work = work.dropna(subset=selected_features).reset_index(drop=True)
        rows_dropped = before_drop - len(work)
    else:
        for col in selected_features:
            if work[col].isna().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(work[col]):
                if missing_strategy == "median":
                    fill_val = work[col].median()
                elif missing_strategy == "mode":
                    modes = work[col].mode(dropna=True)
                    fill_val = modes.iloc[0] if not modes.empty else 0.0
                else:
                    fill_val = work[col].mean()
                work[col] = work[col].fillna(fill_val)
            else:
                modes = work[col].mode(dropna=True)
                fill_val = modes.iloc[0] if not modes.empty else "Unknown"
                work[col] = work[col].fillna(fill_val)

    if work.empty:
        raise ValueError("No rows remain after preprocessing.")

    outliers_removed = 0
    if outlier_strategy in ("iqr", "zscore") and len(work) >= 6:
        num_cols_pre = [c for c in selected_features if pd.api.types.is_numeric_dtype(work[c])]
        if num_cols_pre:
            keep_mask = np.ones(len(work), dtype=bool)
            for col in num_cols_pre:
                vals = work[col].astype(float)
                if outlier_strategy == "iqr":
                    q1 = float(vals.quantile(0.25))
                    q3 = float(vals.quantile(0.75))
                    iqr = q3 - q1
                    if iqr > 1e-12:
                        keep_mask &= (vals >= q1 - 1.5 * iqr) & (vals <= q3 + 1.5 * iqr)
                else:
                    mean = float(vals.mean())
                    std = float(vals.std(ddof=0))
                    if std > 1e-12:
                        keep_mask &= ((vals - mean).abs() / std) <= 3.0
            min_keep = max(4, min(8, len(work) // 10))
            if int(np.sum(keep_mask)) >= min_keep:
                outliers_removed = int(len(work) - int(np.sum(keep_mask)))
                work = work.loc[keep_mask].reset_index(drop=True)

    # Separate ground-truth labels cleanly if present
    y_true: Optional[np.ndarray] = None
    if ground_truth_col and ground_truth_col in work.columns:
        gt_series = work[ground_truth_col].fillna("Unknown").astype(str)
        if gt_series.nunique() >= 2:
            y_true = LabelEncoder().fit_transform(gt_series)

    # Handle categorical vs numeric features safely so non-numeric data never crashes clustering
    feature_df = work[selected_features].copy()
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in selected_features if c not in numeric_cols]

    if cat_cols:
        if encode_categorical:
            for col in cat_cols:
                le = LabelEncoder()
                feature_df[col] = le.fit_transform(feature_df[col].astype(str))
        else:
            feature_df = feature_df[numeric_cols].copy()

    if feature_df.empty or feature_df.shape[1] == 0:
        raise ValueError(
            "No numeric features remain. Enable categorical encoding or select at least one numeric column."
        )

    final_features = feature_df.columns.tolist()
    matrix = feature_df.to_numpy(dtype=float)

    if scaling_method == "StandardScaler":
        matrix = StandardScaler().fit_transform(matrix)
    elif scaling_method == "MinMaxScaler":
        matrix = MinMaxScaler().fit_transform(matrix)

    scaled_df = pd.DataFrame(matrix, columns=final_features)
    after_stats = scaled_df.describe().T[["count", "mean", "std", "min", "max"]].round(4)

    summary = {
        "raw_rows": len(df),
        "clean_rows": len(work),
        "missing_before": missing_before,
        "missing_strategy": missing_strategy,
        "rows_dropped": rows_dropped,
        "duplicates_removed": duplicates_removed,
        "outlier_strategy": outlier_strategy,
        "outliers_removed": outliers_removed,
        "encode_categorical": encode_categorical,
        "scaling_method": scaling_method,
        "features_used": final_features,
    }

    return {
        "processed_df": feature_df.reset_index(drop=True),
        "scaled_matrix": matrix,
        "feature_names": final_features,
        "ground_truth": y_true,
        "before_stats": before_stats,
        "after_stats": after_stats,
        "summary": summary,
    }
