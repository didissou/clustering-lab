from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute real clustering validation indices.
    - Excludes DBSCAN noise points (-1) from internal cluster metrics.
    - Returns None (rendered as N/A) whenever cluster configuration is invalid (< 2 clusters or >= n_samples).
    - Computes ARI and NMI ONLY when ground-truth labels y_true are available.
    """
    result: Dict[str, Optional[float]] = {
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "ari": None,
        "nmi": None,
    }

    if X is None or len(X) < 3 or labels is None or len(labels) != len(X):
        return result

    non_noise_mask = labels != -1
    X_valid = X[non_noise_mask]
    labels_valid = labels[non_noise_mask]
    unique_clusters = np.unique(labels_valid)

    if len(unique_clusters) >= 2 and len(unique_clusters) < len(X_valid):
        try:
            result["silhouette"] = round(float(silhouette_score(X_valid, labels_valid)), 4)
        except Exception:
            result["silhouette"] = None
        try:
            result["davies_bouldin"] = round(float(davies_bouldin_score(X_valid, labels_valid)), 4)
        except Exception:
            result["davies_bouldin"] = None
        try:
            result["calinski_harabasz"] = round(
                float(calinski_harabasz_score(X_valid, labels_valid)), 2
            )
        except Exception:
            result["calinski_harabasz"] = None

    if y_true is not None and len(y_true) == len(labels):
        try:
            result["ari"] = round(float(adjusted_rand_score(y_true, labels)), 4)
            result["nmi"] = round(float(normalized_mutual_info_score(y_true, labels)), 4)
        except Exception:
            result["ari"] = None
            result["nmi"] = None

    return result
