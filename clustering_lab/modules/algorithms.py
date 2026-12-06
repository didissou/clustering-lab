from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, MeanShift
from sklearn.mixture import GaussianMixture

from .metrics import compute_clustering_metrics

K_COMPATIBLE_ALGORITHMS: Tuple[str, ...] = (
    "K-Means",
    "K-Medoids",
    "Hierarchical",
    "AGNES",
    "DIANA",
    "GMM",
)


def compute_elbow_inertia(X: np.ndarray, k_max: int = 8, seed: int = 42) -> Dict[int, float]:
    """Compute real K-Means inertia values for k = 1..k_max."""
    max_k = min(k_max, max(1, len(X) - 1))
    inertias: Dict[int, float] = {}
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, init="k-means++", max_iter=200, random_state=seed, n_init="auto")
        km.fit(X)
        inertias[k] = float(km.inertia_)
    return inertias


def run_kmeans(
    X: np.ndarray,
    k: int = 3,
    init_method: str = "k-means++",
    max_iter: int = 300,
    seed: int = 42,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = KMeans(
        n_clusters=int(k),
        init=init_method,
        max_iter=int(max_iter),
        random_state=int(seed),
        n_init="auto",
    )
    labels = model.fit_predict(X)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "K-Means",
        "params": {"n_clusters": k, "init": init_method, "max_iter": max_iter},
        "labels": labels,
        "centroids": model.cluster_centers_,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "elbow": compute_elbow_inertia(X, k_max=8, seed=seed),
        "status": "Completed",
    }


def run_hierarchical(
    X: np.ndarray,
    n_clusters: int = 3,
    linkage_method: str = "ward",
    metric: str = "euclidean",
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    effective_metric = "euclidean" if linkage_method == "ward" else metric
    model = AgglomerativeClustering(
        n_clusters=int(n_clusters),
        linkage=linkage_method,
        metric=effective_metric,
    )
    labels = model.fit_predict(X)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "Hierarchical",
        "params": {
            "n_clusters": n_clusters,
            "linkage": linkage_method,
            "metric": effective_metric,
        },
        "labels": labels,
        "centroids": None,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_dbscan(
    X: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean",
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric=metric)
    labels = model.fit_predict(X)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    unique_valid = [c for c in np.unique(labels) if c != -1]
    noise_count = int(np.sum(labels == -1))
    return {
        "algorithm": "DBSCAN",
        "params": {"eps": eps, "min_samples": min_samples, "metric": metric},
        "labels": labels,
        "centroids": None,
        "n_clusters": len(unique_valid),
        "noise_count": noise_count,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_meanshift(
    X: np.ndarray,
    bandwidth: Optional[float] = 1.2,
    bin_seeding: bool = True,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bw = float(bandwidth) if bandwidth and bandwidth > 0 else None
    model = MeanShift(bandwidth=bw, bin_seeding=bool(bin_seeding))
    labels = model.fit_predict(X)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "Mean Shift",
        "params": {"bandwidth": bw, "bin_seeding": bin_seeding},
        "labels": labels,
        "centroids": model.cluster_centers_,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_gmm(
    X: np.ndarray,
    n_components: int = 3,
    covariance_type: str = "full",
    max_iter: int = 100,
    seed: int = 42,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = GaussianMixture(
        n_components=int(n_components),
        covariance_type=covariance_type,
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    labels = model.fit_predict(X)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "GMM",
        "params": {
            "n_components": n_components,
            "covariance_type": covariance_type,
            "max_iter": max_iter,
        },
        "labels": labels,
        "centroids": model.means_,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "bic": round(float(model.bic(X)), 2),
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_agnes(
    X: np.ndarray,
    n_clusters: int = 3,
    linkage_method: str = "average",
    metric: str = "euclidean",
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """AGNES (Agglomerative Nesting) bottom-up hierarchical clustering (Kaufman & Rousseeuw)."""
    t0 = time.perf_counter()
    effective_metric = "euclidean" if linkage_method == "ward" else metric
    model = AgglomerativeClustering(
        n_clusters=int(n_clusters),
        linkage=linkage_method,
        metric=effective_metric,
    )
    labels = model.fit_predict(X)

    # Compute Kaufman & Rousseeuw Agglomerative Coefficient
    n = len(X)
    sample_X = X[:300] if n > 300 else X
    if len(sample_X) >= 3:
        Z = scipy_linkage(sample_X, method=linkage_method, metric=effective_metric)
        max_h = float(np.max(Z[:, 2])) or 1.0
        first_heights = np.zeros(len(sample_X))
        for row in Z:
            left, right, height = int(row[0]), int(row[1]), float(row[2])
            if left < len(sample_X):
                first_heights[left] = height
            if right < len(sample_X):
                first_heights[right] = height
        agg_coeff = round(float(np.mean(np.clip(1.0 - first_heights / max_h, 0.0, 1.0))), 4)
    else:
        agg_coeff = 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "AGNES",
        "params": {
            "n_clusters": n_clusters,
            "linkage": linkage_method,
            "metric": effective_metric,
        },
        "labels": labels,
        "centroids": None,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "agglomerative_coeff": agg_coeff,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_diana(
    X: np.ndarray,
    n_clusters: int = 3,
    metric: str = "euclidean",
    split_criterion: str = "diameter",
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """DIANA (Divisive Analysis) top-down hierarchical clustering (Kaufman & Rousseeuw)."""
    t0 = time.perf_counter()
    n = len(X)
    target_k = min(max(2, int(n_clusters)), n)
    dist_metric = "cityblock" if metric == "manhattan" else metric

    max_exact = 250
    point_to_rep = None
    if n > max_exact:
        km = KMeans(n_clusters=200, init="k-means++", max_iter=30, random_state=42, n_init="auto")
        point_to_rep = km.fit_predict(X)
        X_work = km.cluster_centers_
    else:
        X_work = X

    m = len(X_work)
    dist_mat = squareform(pdist(X_work, metric=dist_metric))

    def _cluster_score(indices: np.ndarray) -> float:
        if len(indices) < 2:
            return -1.0
        sub = dist_mat[np.ix_(indices, indices)]
        if split_criterion == "dispersion":
            return float(np.sum(sub ** 2) / (2.0 * len(indices)))
        return float(np.max(sub))

    clusters = [np.arange(m)]
    while len(clusters) < target_k:
        scores = [_cluster_score(c) for c in clusters]
        best_idx = int(np.argmax(scores))
        if scores[best_idx] <= 0 or len(clusters[best_idx]) < 2:
            break

        target = clusters[best_idx]
        sub_d = dist_mat[np.ix_(target, target)]
        avg_dists = np.sum(sub_d, axis=1) / (len(target) - 1)
        seed_pos = int(np.argmax(avg_dists))

        splinter = [int(target[seed_pos])]
        remainder = [int(target[i]) for i in range(len(target)) if i != seed_pos]

        while len(remainder) > 1:
            rem_arr = np.array(remainder, dtype=int)
            spl_arr = np.array(splinter, dtype=int)
            d_rem = np.sum(dist_mat[np.ix_(rem_arr, rem_arr)], axis=1) / (len(rem_arr) - 1)
            d_spl = np.mean(dist_mat[np.ix_(rem_arr, spl_arr)], axis=1)
            diff = d_rem - d_spl
            move_pos = int(np.argmax(diff))
            if diff[move_pos] > 1e-9:
                splinter.append(remainder.pop(move_pos))
            else:
                break

        clusters[best_idx] = np.array(remainder, dtype=int)
        clusters.append(np.array(splinter, dtype=int))

    rep_labels = np.zeros(m, dtype=int)
    for cid, grp in enumerate(clusters):
        rep_labels[grp] = cid

    labels = rep_labels[point_to_rep] if point_to_rep is not None else rep_labels

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "DIANA",
        "params": {
            "n_clusters": n_clusters,
            "metric": metric,
            "split_criterion": split_criterion,
        },
        "labels": labels,
        "centroids": None,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def run_kmedoids(
    X: np.ndarray,
    k: int = 3,
    metric: str = "euclidean",
    max_iter: int = 100,
    seed: int = 42,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """K-Medoids (PAM Build + Cluster-Medoid Swap) clustering using real pairwise distances."""
    t0 = time.perf_counter()
    n = len(X)
    target_k = min(max(2, int(k)), n)
    dist_metric = "cityblock" if metric == "manhattan" else metric

    # PAM on representative subset when dataset is large, then assign all points to nearest medoid
    max_pam_n = 220
    rng = np.random.default_rng(int(seed))
    if n > max_pam_n:
        sample_idx = np.sort(rng.choice(n, size=max_pam_n, replace=False))
        X_sub = X[sample_idx]
    else:
        X_sub = X

    m = len(X_sub)
    d_mat = squareform(pdist(X_sub, metric=dist_metric))

    # PAM BUILD phase: greedy medoid initialization
    medoids_idx: List[int] = [int(np.argmin(np.sum(d_mat, axis=1)))]
    while len(medoids_idx) < target_k:
        d_to_cur = np.min(d_mat[:, medoids_idx], axis=1)
        gains = np.zeros(m, dtype=float)
        for cand in range(m):
            if cand in medoids_idx:
                gains[cand] = -1.0
                continue
            gains[cand] = float(np.sum(np.maximum(0.0, d_to_cur - d_mat[:, cand])))
        next_med = int(np.argmax(gains))
        if next_med in medoids_idx:
            remaining = [i for i in range(m) if i not in medoids_idx]
            if not remaining:
                break
            next_med = remaining[0]
        medoids_idx.append(next_med)

    # PAM Alternating / Cluster-Medoid Swap phase
    sub_labels = np.argmin(d_mat[:, medoids_idx], axis=1)
    for _ in range(int(max_iter)):
        changed = False
        new_medoids = list(medoids_idx)
        for c_i in range(len(medoids_idx)):
            members = np.where(sub_labels == c_i)[0]
            if len(members) == 0:
                continue
            intra_sums = np.sum(d_mat[np.ix_(members, members)], axis=1)
            best_local = int(members[int(np.argmin(intra_sums))])
            if best_local != new_medoids[c_i]:
                new_medoids[c_i] = best_local
                changed = True
        medoids_idx = new_medoids
        new_labels = np.argmin(d_mat[:, medoids_idx], axis=1)
        if not changed and np.array_equal(new_labels, sub_labels):
            break
        sub_labels = new_labels

    medoid_vectors = X_sub[medoids_idx]
    # Assign all samples in X to nearest medoid
    full_dists = cdist(X, medoid_vectors, metric=dist_metric)
    labels = np.argmin(full_dists, axis=1).astype(int)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics = compute_clustering_metrics(X, labels, y_true)
    return {
        "algorithm": "K-Medoids",
        "params": {
            "n_clusters": target_k,
            "metric": metric,
            "max_iter": max_iter,
        },
        "labels": labels,
        "centroids": medoid_vectors,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "execution_time_ms": elapsed_ms,
        "metrics": metrics,
        "status": "Completed",
    }


def _minmax_scores(values: List[Optional[float]], higher_is_better: bool = True) -> List[float]:
    valid = [v for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return [0.0 for _ in values]
    vmin, vmax = min(valid), max(valid)
    span = vmax - vmin
    out: List[float] = []
    for v in values:
        if v is None or not np.isfinite(v):
            out.append(0.0)
        elif span < 1e-12:
            out.append(1.0)
        else:
            norm = (v - vmin) / span
            out.append(float(norm if higher_is_better else 1.0 - norm))
    return out


def run_auto_k_search(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    seed: int = 42,
    y_true: Optional[np.ndarray] = None,
    existing_non_k: Optional[Dict[str, Dict[str, Any]]] = None,
    params_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate K = k_min..k_max across all K-compatible algorithms, select Best K per algorithm,
    and automatically recommend the globally best (Algorithm, K) combination."""
    overrides = params_overrides or {}
    max_k = min(int(k_max), max(2, len(X) - 1))
    k_values = list(range(int(k_min), max_k + 1))

    sweep_rows: List[Dict[str, Any]] = []
    results_by_algo_k: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for algo in K_COMPATIBLE_ALGORITHMS:
        cfg = overrides.get(algo, {})
        for k in k_values:
            if algo == "K-Means":
                res = run_kmeans(
                    X,
                    k=k,
                    init_method=cfg.get("init_method", "k-means++"),
                    max_iter=cfg.get("max_iter", 300),
                    seed=seed,
                    y_true=y_true,
                )
            elif algo == "K-Medoids":
                res = run_kmedoids(
                    X,
                    k=k,
                    metric=cfg.get("metric", "euclidean"),
                    max_iter=cfg.get("max_iter", 100),
                    seed=seed,
                    y_true=y_true,
                )
            elif algo == "Hierarchical":
                res = run_hierarchical(
                    X,
                    n_clusters=k,
                    linkage_method=cfg.get("linkage_method", "ward"),
                    metric=cfg.get("metric", "euclidean"),
                    y_true=y_true,
                )
            elif algo == "AGNES":
                res = run_agnes(
                    X,
                    n_clusters=k,
                    linkage_method=cfg.get("linkage_method", "average"),
                    metric=cfg.get("metric", "euclidean"),
                    y_true=y_true,
                )
            elif algo == "DIANA":
                res = run_diana(
                    X,
                    n_clusters=k,
                    metric=cfg.get("metric", "euclidean"),
                    split_criterion=cfg.get("split_criterion", "diameter"),
                    y_true=y_true,
                )
            else:  # GMM
                res = run_gmm(
                    X,
                    n_components=k,
                    covariance_type=cfg.get("covariance_type", "full"),
                    max_iter=cfg.get("max_iter", 100),
                    seed=seed,
                    y_true=y_true,
                )

            results_by_algo_k[(algo, k)] = res
            m = res["metrics"]
            sweep_rows.append(
                {
                    "Algorithm": algo,
                    "K": k,
                    "Clusters Found": res["n_clusters"],
                    "Silhouette": m["silhouette"],
                    "Davies-Bouldin": m["davies_bouldin"],
                    "Calinski-Harabasz": m["calinski_harabasz"],
                    "ARI": m["ari"],
                    "NMI": m["nmi"],
                    "Time (ms)": res["execution_time_ms"],
                }
            )

    sweep_df = pd.DataFrame(sweep_rows)

    # Determine Best K separately for each K-compatible algorithm
    summary_rows: List[Dict[str, Any]] = []
    best_results_by_algo: Dict[str, Dict[str, Any]] = {}
    sweep_scores = np.zeros(len(sweep_df), dtype=float)

    for algo in K_COMPATIBLE_ALGORITHMS:
        mask = sweep_df["Algorithm"] == algo
        idxs = sweep_df.index[mask].tolist()
        sub = sweep_df.loc[idxs]

        sil_norm = _minmax_scores(sub["Silhouette"].tolist(), higher_is_better=True)
        db_norm = _minmax_scores(sub["Davies-Bouldin"].tolist(), higher_is_better=False)
        ch_norm = _minmax_scores(sub["Calinski-Harabasz"].tolist(), higher_is_better=True)

        best_pos = 0
        best_score = -1.0
        for pos, row_idx in enumerate(idxs):
            sil_val = sub.loc[row_idx, "Silhouette"]
            if sil_val is None or pd.isna(sil_val):
                score = 0.0
            else:
                score = round(0.45 * sil_norm[pos] + 0.30 * db_norm[pos] + 0.25 * ch_norm[pos], 4)
            sweep_scores[row_idx] = score
            if score > best_score:
                best_score = score
                best_pos = pos

        winner_idx = idxs[best_pos]
        winner_row = sweep_df.loc[winner_idx]
        best_k = int(winner_row["K"])
        best_results_by_algo[algo] = results_by_algo_k[(algo, best_k)]

        summary_rows.append(
            {
                "Algorithm": algo,
                "Best K": best_k,
                "Silhouette": winner_row["Silhouette"],
                "Davies-Bouldin": winner_row["Davies-Bouldin"],
                "Calinski-Harabasz": winner_row["Calinski-Harabasz"],
                "Composite Score": round(best_score, 4),
                "Time (ms)": winner_row["Time (ms)"],
                "Is K-Based": True,
            }
        )

    sweep_df["Composite Score"] = sweep_scores

    # Include valid non-K algorithms (DBSCAN, Mean Shift) in global model comparison if available
    candidates = list(summary_rows)
    if existing_non_k:
        for non_k_name in ("DBSCAN", "Mean Shift"):
            res = existing_non_k.get(non_k_name)
            if res and res["metrics"]["silhouette"] is not None:
                m = res["metrics"]
                candidates.append(
                    {
                        "Algorithm": non_k_name,
                        "Best K": res["n_clusters"],
                        "Silhouette": m["silhouette"],
                        "Davies-Bouldin": m["davies_bouldin"],
                        "Calinski-Harabasz": m["calinski_harabasz"],
                        "Composite Score": 0.0,
                        "Time (ms)": res["execution_time_ms"],
                        "Is K-Based": False,
                    }
                )

    # Global normalization across all algorithm winners to select best (Algorithm, K)
    g_sil = _minmax_scores([c["Silhouette"] for c in candidates], higher_is_better=True)
    g_db = _minmax_scores([c["Davies-Bouldin"] for c in candidates], higher_is_better=False)
    g_ch = _minmax_scores([c["Calinski-Harabasz"] for c in candidates], higher_is_better=True)

    for idx, c in enumerate(candidates):
        if c["Silhouette"] is None or pd.isna(c["Silhouette"]):
            c["Global Score"] = 0.0
        else:
            c["Global Score"] = round(0.45 * g_sil[idx] + 0.30 * g_db[idx] + 0.25 * g_ch[idx], 4)

    ranked_candidates = sorted(candidates, key=lambda x: x["Global Score"], reverse=True)
    winner = ranked_candidates[0]
    runner_up = ranked_candidates[1] if len(ranked_candidates) > 1 else None

    sil_str = f"{winner['Silhouette']:.4f}" if winner["Silhouette"] is not None else "N/A"
    db_str = f"{winner['Davies-Bouldin']:.4f}" if winner["Davies-Bouldin"] is not None else "N/A"
    ch_str = f"{winner['Calinski-Harabasz']:.1f}" if winner["Calinski-Harabasz"] is not None else "N/A"

    k_phrase = f"with K = {winner['Best K']}" if winner["Is K-Based"] else f"discovering {winner['Best K']} clusters"
    runner_phrase = (
        f" It outperforms runner-up {runner_up['Algorithm']} "
        f"({'K=' + str(runner_up['Best K']) if runner_up['Is K-Based'] else str(runner_up['Best K']) + ' clusters'}, "
        f"score {runner_up['Global Score']:.3f})."
        if runner_up is not None
        else ""
    )
    explanation = (
        f"{winner['Algorithm']} {k_phrase} achieves the highest composite internal validation score "
        f"({winner['Global Score']:.3f}), combining strong cluster cohesion/separation "
        f"(Silhouette = {sil_str}), low inter-cluster overlap (Davies-Bouldin = {db_str}), "
        f"and high variance ratio (Calinski-Harabasz = {ch_str}).{runner_phrase}"
    )

    summary_df = pd.DataFrame(summary_rows)
    recommendation = {
        "algorithm": winner["Algorithm"],
        "best_k": int(winner["Best K"]),
        "is_k_based": bool(winner["Is K-Based"]),
        "silhouette": winner["Silhouette"],
        "davies_bouldin": winner["Davies-Bouldin"],
        "calinski_harabasz": winner["Calinski-Harabasz"],
        "composite_score": winner["Global Score"],
        "explanation": explanation,
        "result": (
            best_results_by_algo.get(winner["Algorithm"])
            if winner["Is K-Based"]
            else (existing_non_k or {}).get(winner["Algorithm"])
        ),
    }

    return {
        "sweep_df": sweep_df,
        "summary_df": summary_df,
        "recommendation": recommendation,
        "best_results_by_algo": best_results_by_algo,
        "results_by_algo_k": results_by_algo_k,
    }


def optimize_dbscan(
    X: np.ndarray,
    metric: str = "euclidean",
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Optimize DBSCAN eps and min_samples directly (instead of searching K) using internal metrics."""
    t0 = time.perf_counter()
    dist_metric = "cityblock" if metric == "manhattan" else metric
    sample_X = X[:220] if len(X) > 220 else X
    dists = pdist(sample_X, metric=dist_metric)
    positive = dists[dists > 1e-9]
    if len(positive) == 0:
        eps_candidates = [0.3, 0.5, 0.75, 1.0]
    else:
        percentiles = [3, 6, 10, 16, 24, 34, 46]
        raw_eps = [round(float(np.percentile(positive, p)), 3) for p in percentiles]
        eps_candidates = sorted({max(0.05, e) for e in raw_eps})

    min_samples_candidates = [3, 5, 8, 12]
    rows: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    best_result: Optional[Dict[str, Any]] = None
    best_score = -1e9

    for eps in eps_candidates:
        for min_s in min_samples_candidates:
            res = run_dbscan(X, eps=eps, min_samples=min_s, metric=metric, y_true=y_true)
            m = res["metrics"]
            sil = m["silhouette"]
            db = m["davies_bouldin"]
            ch = m["calinski_harabasz"]
            noise_ratio = res["noise_count"] / max(1, len(X))

            valid = res["n_clusters"] >= 2 and sil is not None and noise_ratio < 0.7
            if valid:
                sil_n = (float(sil) + 1.0) / 2.0
                db_n = 1.0 / (1.0 + float(db)) if db is not None else 0.5
                ch_n = min(1.0, float(ch) / 250.0) if ch is not None else 0.0
                score = round(0.50 * sil_n + 0.30 * db_n + 0.20 * ch_n - 0.25 * noise_ratio, 4)
            else:
                score = None

            row = {
                "eps": eps,
                "min_samples": min_s,
                "Clusters": res["n_clusters"],
                "Noise Points": res["noise_count"],
                "Noise Ratio": round(noise_ratio, 3),
                "Silhouette": sil,
                "Davies-Bouldin": db,
                "Calinski-Harabasz": ch,
                "Score": score,
            }
            rows.append(row)
            if score is not None and score > best_score:
                best_score = score
                best_entry = row
                best_result = res

    if best_entry is None or best_result is None:
        fallback_eps = eps_candidates[len(eps_candidates) // 2]
        best_result = run_dbscan(X, eps=fallback_eps, min_samples=5, metric=metric, y_true=y_true)
        best_entry = {
            "eps": fallback_eps,
            "min_samples": 5,
            "Clusters": best_result["n_clusters"],
            "Noise Points": best_result["noise_count"],
            "Noise Ratio": round(best_result["noise_count"] / max(1, len(X)), 3),
            "Silhouette": best_result["metrics"]["silhouette"],
            "Davies-Bouldin": best_result["metrics"]["davies_bouldin"],
            "Calinski-Harabasz": best_result["metrics"]["calinski_harabasz"],
            "Score": None,
        }

    candidates_df = pd.DataFrame(rows)
    return {
        "best_eps": float(best_entry["eps"]),
        "best_min_samples": int(best_entry["min_samples"]),
        "best_entry": best_entry,
        "best_result": best_result,
        "candidates_df": candidates_df,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }

