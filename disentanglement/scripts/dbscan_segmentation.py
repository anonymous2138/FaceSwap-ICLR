#!/usr/bin/env python3

import argparse
import os
import sys
from typing import Dict, List, Tuple, Iterable, Any, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

import yaml


def add_dbscan_clusters(
    df: pd.DataFrame,
    n_neighbors: int,
    epsilon: float,
    cols: Tuple[str, str, str] = ("x", "y", "z"),
    metric: str = "euclidean",
    copy: bool = True,
) -> pd.DataFrame:
    """
    Add a 'cluster' column using DBSCAN. Outliers/noise are labeled -1.

    Parameters
    ----------
    df : pd.DataFrame
        Input data containing coordinate columns.
    n_neighbors : int
        DBSCAN min_samples.
    epsilon : float
        DBSCAN eps.
    cols : tuple[str, str, str]
        Coordinate column names.
    metric : str
        Distance metric for DBSCAN.
    copy : bool
        If True, operate on a copy.

    Returns
    -------
    pd.DataFrame
        DataFrame with a new 'cluster' column.
    """
    X = df.loc[:, cols].to_numpy()
    db = DBSCAN(eps=epsilon, min_samples=n_neighbors, metric=metric)
    labels = db.fit_predict(X)
    out = df.copy() if copy else df
    out["cluster"] = labels.astype(int)
    return out


def build_cluster_metadata(df_with_clusters: pd.DataFrame, index_col: str = "index") -> Dict[int, Dict[str, Any]]:
    """
    Build cluster metadata:
        { cluster_id: {"indices": [...], "count": int, "rank": int|-1 } }
    where rank=1 is the most frequent cluster, and -1 denotes noise.

    Parameters
    ----------
    df_with_clusters : pd.DataFrame
        DataFrame containing 'cluster' and an index mapping column.
    index_col : str
        Column name that maps rows to original indices.

    Returns
    -------
    dict
        Cluster metadata dictionary.
    """
    df = df_with_clusters

    counts = df["cluster"].value_counts()
    ranks = (
        counts[counts.index != -1]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    result: Dict[int, Dict[str, Any]] = {}
    for cl in df["cluster"].unique():
        idxs = df.loc[df["cluster"] == cl, index_col].tolist()
        result[int(cl)] = {
            "indices": idxs,
            "count": len(idxs),
            "rank": -1 if cl == -1 else int(ranks[cl]),
        }
    return result


def save_per_cluster_csvs(
    df_original: pd.DataFrame,
    cluster_meta: Dict[int, Dict[str, Any]],
    out_dir: str,
    base_name: str,
    skip_noise: bool = True,
    strict_index_check: bool = True,
) -> None:
    """
    Save one CSV per cluster based on metadata, sorted by rank (1,2,3...,-1).
    Also saves a remainder file for rows not included if any remain.
    """
    os.makedirs(out_dir, exist_ok=True)
    processed_idx = set()

    def sort_key(item):
        cl_id, meta = item
        return (meta["rank"] == -1, meta["rank"], -meta["count"])

    items = sorted(cluster_meta.items(), key=sort_key)
    for cl_id, meta in items:
        if skip_noise and cl_id == -1:
            continue

        indices = meta["indices"]
        idx = df_original.index.intersection(indices)

        if len(idx) == 0:
            msg = f"[WARN] Cluster {cl_id}: no matching indices found in the original DataFrame."
            if strict_index_check:
                raise ValueError(msg)
            else:
                print(msg)
                continue

        processed_idx.update(idx)
        sub = df_original.loc[idx].copy()

        fname = f"{base_name}_cluster_{cl_id}_rank_{meta['rank']}.csv"
        fpath = os.path.join(out_dir, fname)
        sub.to_csv(fpath, index=False)
        print(f"[OK] Saved: {fpath}  ({len(sub)} rows)")

    remaining_idx = sorted(set(df_original.index) - processed_idx)
    if remaining_idx:
        remainder = df_original.loc[remaining_idx].copy()
        remainder["cluster_id"] = -1
        remainder["cluster_rank"] = -1
        remainder["cluster_count"] = len(remaining_idx)
        fpath_rest = os.path.join(out_dir, f"{base_name}_cluster_-1_rank_-1.csv")
        remainder.to_csv(fpath_rest, index=False)
        print(f"[OK] Saved: {fpath_rest} ({len(remainder)} rows)")


def save_excluding_and_combined(
    df: pd.DataFrame,
    selected_idx: Iterable[int],
    out_dir: str,
    base_name: str,
    tag: str,
    drop_binding_col: bool = False,
    binding_col_name: str = "binding_0",
) -> Tuple[str, str]:
    """
    Save two CSVs:
      - excluding: rows not in selected_idx
      - combined : rows in selected_idx

    Filenames:
      {base_name}_excluding_{tag}_count_{N}.csv
      {base_name}_combined_{tag}_count_{M}.csv
    """
    os.makedirs(out_dir, exist_ok=True)

    selected_idx = sorted(set(selected_idx))
    remaining_idx = df.index.difference(selected_idx)

    remainder = df.loc[remaining_idx].copy()
    included = df.loc[selected_idx].copy()

    excl_fname = f"{base_name}_excluding_{tag}_count_{len(remainder)}.csv"
    excl_fpath = os.path.join(out_dir, excl_fname)

    comb_fname = f"{base_name}_combined_{tag}_count_{len(included)}.csv"
    comb_fpath = os.path.join(out_dir, comb_fname)

    for subdf, path in ((remainder, excl_fpath), (included, comb_fpath)):
        to_save = subdf.copy()
        if drop_binding_col and (binding_col_name in to_save.columns):
            to_save = to_save.drop(columns=[binding_col_name])
        to_save.to_csv(path, index=False)

    print(f"[OK] Saved: {excl_fpath} (remaining {len(remainder)} rows).")
    print(f"[OK] Saved: {comb_fpath} ({len(included)} rows).")
    if len(remainder) + len(included) != len(df):
        print("[WARN] The sum of excluding+combined rows does not equal the original DataFrame length. Check index consistency.")

    return excl_fpath, comb_fpath


def collect_indices_by_ranks(cluster_meta: Dict[int, Dict[str, Any]], ranks: Iterable[int]) -> List[int]:
    """
    Collect indices for clusters whose rank is in the provided set.
    """
    ranks_set = set(int(r) for r in ranks)
    collected: List[int] = []
    for cl_id, meta in cluster_meta.items():
        if meta.get("rank", -1) in ranks_set:
            collected.extend(meta.get("indices", []))
    return collected


def collect_indices_by_cluster_ids(cluster_meta: Dict[int, Dict[str, Any]], cluster_ids: Iterable[int]) -> List[int]:
    """
    Collect indices for the specified cluster IDs.
    """
    cl_set = set(int(c) for c in cluster_ids)
    collected: List[int] = []
    for cl_id, meta in cluster_meta.items():
        if int(cl_id) in cl_set:
            collected.extend(meta.get("indices", []))
    return collected


def run_from_config(cfg: dict) -> None:
    stage = cfg.get("stage", None)
    if stage != "dbscan_segmentation":
        raise ValueError("Expected 'stage: dbscan_segmentation' in the YAML config.")

    params = cfg.get("dbscan_segmentation", {})
    bottleneck_csv: str = params["bottleneck_csv"]
    original_csv: str = params["original_csv"]
    out_dir: str = params["output_dir"]

    channel_column: str = params.get("channel_column", "color")
    channel_id: int = params["channel_id"]

    epsilon: float = float(params["epsilon"])
    n_neighbors: int = int(params["n_neighbors"])
    coord_cols: Tuple[str, str, str] = tuple(params.get("coord_cols", ["x", "y", "z"]))
    metric: str = params.get("metric", "euclidean")

    keep_clusters: List[int] = list(params.get("keep_clusters", []))
    skip_noise: bool = bool(params.get("skip_noise", True))
    strict_index_check: bool = bool(params.get("strict_index_check", True))

    base_name: str = params.get("base_name", "output")

    combined_groups_by_ranks: List[List[int]] = list(params.get("combined_groups_by_ranks", []))
    combined_groups_by_clusters: List[List[int]] = list(params.get("combined_groups_by_clusters", []))

    drop_binding_col: bool = bool(params.get("drop_binding_col", False))
    binding_col_name: str = params.get("binding_col_name", "binding_0")

    seg_bottleneck = pd.read_csv(bottleneck_csv)
    if "index" not in seg_bottleneck.columns:
        seg_bottleneck["index"] = seg_bottleneck.index

    if channel_column not in seg_bottleneck.columns:
        raise KeyError(f"Channel column '{channel_column}' not found in {bottleneck_csv}")

    seg_filtered = seg_bottleneck[seg_bottleneck[channel_column] == channel_id]
    if seg_filtered.empty:
        raise ValueError(f"After filtering {channel_column}=={channel_id}, no rows remain in {bottleneck_csv}.")

    seg_db = add_dbscan_clusters(
        seg_filtered,
        n_neighbors=n_neighbors,
        epsilon=epsilon,
        cols=tuple(coord_cols),
        metric=metric,
        copy=True,
    )

    if keep_clusters:
        seg_db["cluster"] = np.where(
            seg_db["cluster"].isin(keep_clusters),
            seg_db["cluster"],
            -1
        )

    cluster_meta = build_cluster_metadata(seg_db, index_col="index")

    df_original = pd.read_csv(original_csv)

    save_per_cluster_csvs(
        df_original=df_original,
        cluster_meta=cluster_meta,
        out_dir=out_dir,
        base_name=base_name,
        skip_noise=skip_noise,
        strict_index_check=strict_index_check,
    )

    for ranks in combined_groups_by_ranks:
        idxs = collect_indices_by_ranks(cluster_meta, ranks)
        tag = f"ranks_{'-'.join(str(r) for r in sorted(set(int(r) for r in ranks)))}"
        save_excluding_and_combined(
            df=df_original,
            selected_idx=idxs,
            out_dir=out_dir,
            base_name=base_name,
            tag=tag,
            drop_binding_col=drop_binding_col,
            binding_col_name=binding_col_name,
        )

    for cl_group in combined_groups_by_clusters:
        idxs = collect_indices_by_cluster_ids(cluster_meta, cl_group)
        tag = f"clusters_{'-'.join(str(c) for c in sorted(set(int(c) for c in cl_group)))}"
        save_excluding_and_combined(
            df=df_original,
            selected_idx=idxs,
            out_dir=out_dir,
            base_name=base_name,
            tag=tag,
            drop_binding_col=drop_binding_col,
            binding_col_name=binding_col_name,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DBSCAN segmentation pipeline driven by a YAML config.")
    p.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Invalid YAML format (expected a mapping).")

    run_from_config(cfg)


if __name__ == "__main__":
    main()
