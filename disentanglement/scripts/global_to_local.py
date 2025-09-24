#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import torch
import pandas as pd

from flame_model.flame import FlameHead
from roma import (
    rotmat_to_unitquat,
    quat_xyzw_to_wxyz,
    quat_wxyz_to_xyzw,
    quat_product,
)

def _length(x, eps=1e-20):
    return torch.sqrt(torch.clamp((x * x).sum(dim=-1), min=eps))

def _dot(a,b): return (a*b).sum(dim=-1)

def _safe_normalize(x, eps=1e-20):
    return x / _length(x, eps)[..., None]

def _quat_norm(q):
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-12)

def build_face_frames_from_npz(flame_head, npz_path, timestep=0,
                               dtype_out=torch.float64):
    dev_model = flame_head.v_template.device
    dtype_model = torch.float32  # FLAME oczekuje float32

    par = np.load(str(npz_path))

    shape       = torch.from_numpy(par['shape']).to(dev_model, dtype=dtype_model)
    expr        = torch.from_numpy(par['expr'][[timestep]]).to(dev_model, dtype=dtype_model)
    rotation    = torch.from_numpy(par['rotation'][[timestep]]).to(dev_model, dtype=dtype_model)
    neck_pose   = torch.from_numpy(par['neck_pose'][[timestep]]).to(dev_model, dtype=dtype_model)
    jaw_pose    = torch.from_numpy(par['jaw_pose'][[timestep]]).to(dev_model, dtype=dtype_model)
    eyes_pose   = torch.from_numpy(par['eyes_pose'][[timestep]]).to(dev_model, dtype=dtype_model)
    translation = torch.from_numpy(par['translation'][[timestep]]).to(dev_model, dtype=dtype_model)
    static_off  = torch.from_numpy(par['static_offset']).to(dev_model, dtype=dtype_model)

    if 'dynamic_offset' in par:
        dynamic_off = torch.from_numpy(par['dynamic_offset'][[timestep]]).to(dev_model, dtype=dtype_model)
    else:
        V = flame_head.v_template.shape[0]
        dynamic_off = torch.zeros((1, V, 3), device=dev_model, dtype=dtype_model)

    verts, verts_cano = flame_head(
        shape[None, ...],
        expr, rotation, neck_pose, jaw_pose, eyes_pose, translation,
        zero_centered_at_root_node=False,
        return_landmarks=False,
        return_verts_cano=True,
        static_offset=static_off,
        dynamic_offset=dynamic_off,
    )

    verts = verts.squeeze(0).to(dtype_out)
    faces = flame_head.faces.squeeze(0).to(torch.long)

    i0, i1, i2 = faces[:,0], faces[:,1], faces[:,2]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]

    a0 = _safe_normalize(v1 - v0)
    a1 = _safe_normalize(torch.cross(a0, v2 - v0, dim=-1))
    a2 = -_safe_normalize(torch.cross(a1, a0, dim=-1))  
    B  = torch.stack([a0, a1, a2], dim=-1)

    s0 = _length(v1 - v0)
    s1 = torch.abs((a2 * (v2 - v0)).sum(-1))
    scale = (s0 + s1) / 2

    q_face_w = quat_xyzw_to_wxyz(rotmat_to_unitquat(B))  # WXYZ
    center = torch.stack([v0, v1, v2], dim=1).mean(dim=1)

    return {
        "faces": faces,
        "center": center,
        "B": B,
        "scale": scale,
        "q_face_w": q_face_w
    }

def csv_global_to_local_with_npz(df_glob: pd.DataFrame, frames: dict, quat_order="wxyz", dtype=torch.float64):
    mu_g   = torch.from_numpy(df_glob[['x','y','z']].to_numpy(np.float64)).to(dtype)
    logs_g = torch.from_numpy(df_glob[['scale_0','scale_1','scale_2']].to_numpy(np.float64)).to(dtype)

    if quat_order.lower() == "wxyz":
        qg_w = torch.from_numpy(df_glob[['rot_0','rot_1','rot_2','rot_3']].to_numpy(np.float64)).to(dtype)
    elif quat_order.lower() == "xyzw":
        qg_w = quat_xyzw_to_wxyz(torch.from_numpy(df_glob[['rot_0','rot_1','rot_2','rot_3']].to_numpy(np.float64)).to(dtype))
    else:
        raise ValueError("quat_order musi być 'wxyz' albo 'xyzw'")
    qg_w = _quat_norm(qg_w)

    bind = torch.from_numpy(df_glob['binding_0'].to_numpy(np.int64)).long()
    F = frames["faces"].shape[0]
    if bind.min().item() < 0 or bind.max().item() >= F:
        raise ValueError(f"binding_0 poza zakresem: min={bind.min().item()}, max={bind.max().item()}, faces={F}")

    Bb   = frames["B"].index_select(0, bind)
    Cb   = frames["center"].index_select(0, bind)
    sf   = frames["scale"].index_select(0, bind)[...,None]
    logf = torch.log(sf)
    qb_w = frames["q_face_w"].index_select(0, bind)

    x_loc   = torch.linalg.solve(Bb, (mu_g - Cb)[...,None]).squeeze(-1) / sf
    logs_lo = logs_g - logf.expand_as(logs_g)

    qb_inv_w = torch.cat([qb_w[...,:1], -qb_w[...,1:]], dim=-1)
    ql_xyzw  = quat_product(quat_wxyz_to_xyzw(qb_inv_w), quat_wxyz_to_xyzw(qg_w))
    ql_wxyz  = quat_xyzw_to_wxyz(_quat_norm(ql_xyzw))

    out = df_glob.copy()
    out[['x','y','z']] = x_loc.numpy()
    out[['scale_0','scale_1','scale_2']] = logs_lo.numpy()
    out[['rot_0','rot_1','rot_2','rot_3']] = ql_wxyz.numpy()
    return out

def main():
    parser = argparse.ArgumentParser(
        description="Konwersja GS z globalnych do lokalnych z użyciem flame_param.npz"
    )
    parser.add_argument("--npz_file", required=True, help="Ścieżka do flame_param.npz")
    parser.add_argument("--global_csv", required=True, help="Ścieżka do pliku z globalnymi gaussami (CSV)")
    parser.add_argument("--local_csv", required=True, help="Ścieżka wyjściowa do zapisu lokalnych gaussów (CSV)")
    args = parser.parse_args()

    if not os.path.isfile(args.npz_file):
        raise('npz file not found')
    if not os.path.isfile(args.global_csv):
        raise('global csv file not found')

    os.makedirs(os.path.dirname(os.path.abspath(args.local_csv)) or ".", exist_ok=True)

    flame_head = FlameHead(shape_params=300, expr_params=100, add_teeth=True).eval()
    frames = build_face_frames_from_npz(flame_head, args.npz_file, timestep=0, dtype_out=torch.float64)

    df_global = pd.read_csv(args.global_csv)
    df_local = csv_global_to_local_with_npz(df_global, frames, quat_order="wxyz", dtype=torch.float64)
    df_local.to_csv(args.local_csv, index=False)


if __name__ == "__main__":
    main()
