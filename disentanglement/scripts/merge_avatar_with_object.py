import os
import argparse
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd


REQ_FLOAT3 = ["x", "y", "z"]
REQ_ROT = [f"rot_{i}" for i in range(4)]
REQ_SCALE = [f"scale_{i}" for i in range(3)]
REQ_BIND = ["binding_0"]
REQ_OPAC = ["opacity"]

def find_sh_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("f_dc_") or c.startswith("f_rest_")]

def ensure_columns(df: pd.DataFrame):
    missing = []
    for cols in [REQ_FLOAT3, REQ_ROT, REQ_SCALE, REQ_BIND, REQ_OPAC]:
        for c in cols:
            if c not in df.columns: missing.append(c)
    if missing:
        raise ValueError(f"Lack of columns: {missing}")

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def logit(p: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def attenuate_opacity(arr: np.ndarray, alpha: float, mode: str) -> np.ndarray:

    if alpha >= 1.0:
        return arr.copy()
    if alpha <= 0.0: 
        return np.full_like(arr, -1e9 if mode=='logit' else 0.0)

    if mode == "logit":
        p = sigmoid(arr)
        p2 = p * alpha
        return logit(p2)
    elif mode == "prob":
        return arr * alpha
    else:
        raise ValueError("opacity_mode must be 'logit' or 'prob'")

def build_index_by_face(df: pd.DataFrame) -> Dict[int, np.ndarray]:
    bind = df["binding_0"].to_numpy(np.int64)
    idx_by_face: Dict[int, List[int]] = {}
    for i, f in enumerate(bind):
        idx_by_face.setdefault(int(f), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in idx_by_face.items()}

def chunked_cdist_mark(mask_ref: np.ndarray,
                       xyz_ref: np.ndarray,
                       xyz_query: np.ndarray,
                       radius: float,
                       chunk: int = 20000) -> np.ndarray:
    if xyz_query.shape[0] == 0 or xyz_ref.shape[0] == 0:
        return np.zeros_like(mask_ref, dtype=bool)

    out = np.zeros(xyz_ref.shape[0], dtype=bool)
    rad2 = radius * radius

    for start in range(0, xyz_query.shape[0], chunk):
        Q = xyz_query[start:start+chunk]  # (q,3)
        for rstart in range(0, xyz_ref.shape[0], chunk):
            R = xyz_ref[rstart:rstart+chunk]  # (r,3)
            d2 = ((R[None, :, :] - Q[:, None, :])**2).sum(axis=2)  # (q,r)
            hit = (d2 <= rad2).any(axis=0)  # (r,)
            if hit.any():
                out[rstart:rstart+chunk] |= hit

    return out & mask_ref


def strategy_raw_merge(df_avatar: pd.DataFrame, df_obj: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([df_avatar, df_obj], axis=0, ignore_index=True)

def strategy_replace_triangles(df_avatar: pd.DataFrame,
                               df_obj: pd.DataFrame,
                               cover_ratio: float = None,
                               min_obj_per_face: int = 10000) -> pd.DataFrame:
    idxA = build_index_by_face(df_avatar)
    idxB = build_index_by_face(df_obj)

    to_drop = np.zeros(len(df_avatar), dtype=bool)
    for f, obj_idx in idxB.items():
        a_idx = idxA.get(f, np.array([], dtype=np.int64))
        if a_idx.size == 0:
            continue
        if cover_ratio:
            cond = (obj_idx.size >= int(np.ceil(cover_ratio * a_idx.size))) or (obj_idx.size >= min_obj_per_face)
        else:
            cond = (False) or (obj_idx.size >= min_obj_per_face)

        if cond:
            to_drop[a_idx] = True

    keep_avatar = df_avatar.loc[~to_drop]
    return pd.concat([keep_avatar, df_obj], axis=0, ignore_index=True)

def strategy_overlap_with_opacity(df_avatar: pd.DataFrame,
                                  df_obj: pd.DataFrame,
                                  opacity_alpha: float = 0.4,
                                  opacity_mode: str = "logit",
                                  region: str = "triangle",
                                  radius: float = 0.01,
                                  chunk: int = 20000) -> pd.DataFrame:
    avatar = df_avatar.copy()
    obj = df_obj.copy()

    if region == "triangle":
        tri_obj = set(obj["binding_0"].to_numpy(np.int64).tolist())
        mask = avatar["binding_0"].isin(tri_obj).to_numpy()
    elif region == "radius":
        xyzA = avatar[["x","y","z"]].to_numpy(np.float64)
        xyzB = obj[["x","y","z"]].to_numpy(np.float64)
        mask_all = np.ones(len(avatar), dtype=bool)
        mask = chunked_cdist_mark(mask_all, xyzA, xyzB, radius=radius, chunk=chunk)
    else:
        raise ValueError("region must be 'triangle' or 'radius'")

    op = avatar["opacity"].to_numpy(np.float64)
    avatar.loc[mask, "opacity"] = attenuate_opacity(op[mask], opacity_alpha, opacity_mode)

    return pd.concat([avatar, obj], axis=0, ignore_index=True)

def strategy_replace_radius(df_avatar: pd.DataFrame,
                            df_obj: pd.DataFrame,
                            radius: float = 0.01,
                            chunk: int = 20000) -> pd.DataFrame:
    xyzA = df_avatar[["x","y","z"]].to_numpy(np.float64)
    xyzB = df_obj[["x","y","z"]].to_numpy(np.float64)
    mask_all = np.ones(len(df_avatar), dtype=bool)
    drop_mask = chunked_cdist_mark(mask_all, xyzA, xyzB, radius=radius, chunk=chunk)
    return pd.concat([df_avatar.loc[~drop_mask], df_obj], axis=0, ignore_index=True)

def strategy_attenuate_radius(df_avatar: pd.DataFrame,
                              df_obj: pd.DataFrame,
                              radius: float = 0.01,
                              opacity_alpha: float = 0.4,
                              opacity_mode: str = "logit",
                              chunk: int = 20000) -> pd.DataFrame:
    avatar = df_avatar.copy()
    xyzA = avatar[["x","y","z"]].to_numpy(np.float64)
    xyzB = df_obj[["x","y","z"]].to_numpy(np.float64)
    mask_all = np.ones(len(avatar), dtype=bool)
    att_mask = chunked_cdist_mark(mask_all, xyzA, xyzB, radius=radius, chunk=chunk)

    op = avatar["opacity"].to_numpy(np.float64)
    avatar.loc[att_mask, "opacity"] = attenuate_opacity(op[att_mask], opacity_alpha, opacity_mode)
    return pd.concat([avatar, df_obj], axis=0, ignore_index=True)


def harmonize_columns(dfA: pd.DataFrame, dfB: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    shA = set(find_sh_cols(dfA))
    shB = set(find_sh_cols(dfB))
    sh_all = sorted(list(shA | shB))

    def add_missing(df: pd.DataFrame, sh_all: List[str]) -> pd.DataFrame:
        for c in sh_all:
            if c not in df.columns:
                df[c] = 0.0
        return df

    dfA2 = add_missing(dfA.copy(), sh_all)
    dfB2 = add_missing(dfB.copy(), sh_all)

    ordered = (
        REQ_FLOAT3 +
        ["nx","ny","nz"] * (all(c in dfA2.columns for c in ["nx","ny","nz"]) or all(c in dfB2.columns for c in ["nx","ny","nz"])) +
        sh_all +
        REQ_OPAC +
        REQ_SCALE +
        REQ_ROT +
        REQ_BIND
    )
    ordered = [c for c in ordered if c in dfA2.columns]
    ordered = [c for c in ordered if c in dfB2.columns] 

    return dfA2[ordered], dfB2[ordered], ordered

def main():
    parser = argparse.ArgumentParser(description="Merge local Gaussian CSVs (with binding_0).")
    parser.add_argument("--avatar_csv", required=True, help="Path to the avatar CSV (local Gaussians).")
    parser.add_argument("--object_csv", required=True, help="Path to the object CSV (e.g., beard; local Gaussians).")
    parser.add_argument("--out_csv", required=True, help="Output CSV path.")
    parser.add_argument("--combine_strategy", required=True,
                        choices=["raw_merge", "replace_triangles", "overlap_with_opacity",
                                 "replace_radius", "attenuate_radius"])
    # common parameters
    parser.add_argument("--opacity_mode", default="logit", choices=["logit","prob"],
                        help="How to interpret the 'opacity' column (your CSVs from save_ply_globally use logits).")
    # replace_triangles
    parser.add_argument("--cover_ratio", type=float, default=None,
                        help="Coverage fraction (object vs avatar) required to replace a given triangle.")
    parser.add_argument("--min_obj_per_face", type=int, default=None,
                        help="Minimum number of object Gaussians in a triangle to replace it regardless of cover_ratio.")
    # overlap / radius
    parser.add_argument("--opacity_alpha", type=float, default=0.4,
                        help="Dimming factor for avatar opacity (0=dark, 1=no change).")
    parser.add_argument("--region", default="triangle", choices=["triangle","radius"],
                        help="For overlap: per-triangle or radius-based.")
    parser.add_argument("--radius", type=float, default=0.01,
                        help="Radius in meters for *radius* variants.")
    parser.add_argument("--chunk", type=int, default=20000,
                        help="Chunk size for distance computations.")
    args = parser.parse_args()

    dfA = pd.read_csv(args.avatar_csv)
    dfB = pd.read_csv(args.object_csv)

    # validations
    ensure_columns(dfA)

    ensure_columns(dfB)

    dfA, dfB, ordered_cols = harmonize_columns(dfA, dfB)

    if args.combine_strategy == "raw_merge":
        out = strategy_raw_merge(dfA, dfB)

    elif args.combine_strategy == "replace_triangles":
        out = strategy_replace_triangles(
            dfA, dfB,
            cover_ratio=args.cover_ratio,
            min_obj_per_face=args.min_obj_per_face
        )

    elif args.combine_strategy == "overlap_with_opacity":
        out = strategy_overlap_with_opacity(
            dfA, dfB,
            opacity_alpha=args.opacity_alpha,
            opacity_mode=args.opacity_mode,
            region=args.region,
            radius=args.radius,
            chunk=args.chunk
        )

    elif args.combine_strategy == "replace_radius":
        out = strategy_replace_radius(
            dfA, dfB,
            radius=args.radius,
            chunk=args.chunk
        )

    elif args.combine_strategy == "attenuate_radius":
        out = strategy_attenuate_radius(
            dfA, dfB,
            radius=args.radius,
            opacity_alpha=args.opacity_alpha,
            opacity_mode=args.opacity_mode,
            chunk=args.chunk
        )

    else:
        raise ValueError("Not known strategy")

    out_dir = os.path.dirname(args.out_csv)
    os.makedirs(out_dir, exist_ok=True)
    out = out[ordered_cols]
    out.to_csv(args.out_csv, index=False)

if __name__ == "__main__":
    main()
