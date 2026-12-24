"""Pattern discovery among unknowns: UMAP + HDBSCAN on self-supervised embeddings.

A cluster of unknown detections that keeps re-appearing on different nights is a
*recurring suspect*: the strongest evidence for an undocumented species. A
cluster with weak biological-signal scores is labelled an *environmental artefact*.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA


def reduce(emb: np.ndarray, dims: int, seed: int = 0) -> np.ndarray:
    n = len(emb)
    if n <= dims + 1:
        return np.pad(emb[:, :dims], ((0, 0), (0, max(0, dims - emb.shape[1]))))
    try:
        if os.environ.get("FD_UMAP", "1") == "0":
            raise ImportError("UMAP disabled by FD_UMAP=0")
        import umap

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return umap.UMAP(n_components=dims, n_neighbors=int(min(15, n - 1)), min_dist=0.0 if dims > 2 else 0.15,
                             metric="cosine", random_state=seed).fit_transform(emb)
    except Exception:
        return PCA(n_components=min(dims, emb.shape[1]), random_state=seed).fit_transform(emb)


def discover(emb: np.ndarray, meta: pd.DataFrame, min_cluster_size: int = 3, prefix: str = "U",
             seed: int = 0) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Cluster unknown detections.

    meta needs columns: date, site, hour, bio_prob, novelty, verdict, top.
    Returns (cluster labels with -1 = unclustered, 2-D coordinates, cluster summary).
    """
    n = len(emb)
    if n < min_cluster_size:
        return np.full(n, -1), np.zeros((n, 2)), pd.DataFrame()
    Z = reduce(emb, 5, seed) if n > 12 else emb
    xy = reduce(emb, 2, seed)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=2).fit_predict(Z)
    rows = []
    for c in sorted(set(labels) - {-1}):
        m = meta[labels == c]
        nights = m["date"].nunique()
        sites = sorted(m["site"].dropna().unique())
        bio = float(m["bio_prob"].mean())
        hours = m["hour"].dropna().astype(int)
        nocturnal = float(((hours >= 19) | (hours < 6)).mean()) if len(hours) else 0.0
        new_frac = float((m["verdict"] == "New lead").mean()) if "verdict" in m else 1.0
        tops = m["top"].value_counts(normalize=True) if "top" in m else pd.Series(dtype=float)
        if bio < 0.45:
            kind = "Environmental artefact"
        elif new_frac >= 0.5 and nights >= 3:
            kind = "Recurring suspect"
        elif new_frac >= 0.5:
            kind = "Emerging pattern"
        elif len(tops) and tops.iloc[0] >= 0.6 and float(m["novelty"].mean()) < 1.0:
            kind = f"Hard examples of {tops.index[0]}"
        else:
            kind = "Unresolved group" if nights < 3 else "Recurring unresolved group"
        rows.append({
            "cluster_id": f"{prefix}{c + 1}", "label": int(c), "size": int(len(m)), "distinct_days": int(nights),
            "sites": ", ".join(sites), "mean_bio_prob": round(bio, 2), "mean_novelty": round(float(m["novelty"].mean()), 2),
            "nocturnal_share": round(nocturnal, 2), "first_seen": str(m["date"].min()), "last_seen": str(m["date"].max()),
            "kind": kind,
        })
    return labels, xy, pd.DataFrame(rows)
