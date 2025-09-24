#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
avatar_metrics_d3fr.py
----------------------
Compute ID, AED, APD for pairs of avatar images (original vs modified) using
a D3FR face reconstructor and (optionally) ArcFace for identity.

Requirements:
- Your repository must expose:
    from face_predict import get_d3fr_predictor, get_arcface_predictor
- D3FR predictor must accept a float tensor [N,H,W,3] in [0,1] (as in your snippet)
  and return a dict with at least:
    'exp':  [N, De]  (expression coefficients)
    'pose': [N, >=3] (first 3 dims are the global head rotation parameters)
  The first 3 dims of 'pose' are interpreted here as axis-angle (Rodrigues, radians).
  If your 'pose' is in a different convention, switch --pose_format accordingly.

Inputs:
- --orig_dir, --mod_dir: folders with SAME filenames (e.g., 20 frames each)
- --json_map: JSON mapping timestamp-> { 'file_path', 'expr': [[...]], 'rotation': [[x,y,z]], ...}
- --repo_root: path that contains 'face_predict.py' so we can import the predictors

Outputs:
- Prints a dict with means/std for: ID, AED (orig/mod and delta), APD_deg (orig/mod and delta).
- Optional CSV with per-frame metrics.

"""

import os, sys, json, math, argparse
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# -----------------------------
# JSON & image utils
# -----------------------------

def load_json(path: str) -> Dict:
    with open(path, 'r') as f:
        return json.load(f)

def read_image(path: str) -> Image.Image:
    return Image.open(path).convert('RGB')

def pil_to_nhwc(img: Image.Image, size: Optional[Tuple[int,int]] = None) -> torch.Tensor:
    """Return tensor [1,H,W,3] in [0,1] float32."""
    from torchvision import transforms
    T = []
    if size is not None: T.append(transforms.Resize(size))
    T.append(transforms.ToTensor())  # [3,H,W] in [0,1]
    t = transforms.Compose(T)(img)   # [3,H,W]
    t = t.permute(1,2,0).unsqueeze(0).contiguous()  # [1,H,W,3]
    return t

# -----------------------------
# Geometry helpers
# -----------------------------

def axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle to rotation matrix; r: [N,3] -> [N,3,3]."""
    theta = torch.norm(r, dim=-1, keepdim=True)                          # [N,1]
    axis = r / (theta + 1e-9)                                            # [N,3]
    half = 0.5 * theta                                                   # [N,1]
    a = torch.cos(half)                                                  # [N,1]
    s = torch.sin(half)                                                  # [N,1]

    x = axis[..., 0:1]; y = axis[..., 1:2]; z = axis[..., 2:3]           # [N,1] each
    b = x * s; c = y * s; d = z * s                                      # [N,1]

    # scalary -> [N]
    aa = (a * a).squeeze(-1); bb = (b * b).squeeze(-1)
    cc = (c * c).squeeze(-1); dd = (d * d).squeeze(-1)
    bc = (b * c).squeeze(-1); ad = (a * d).squeeze(-1)
    ac = (a * c).squeeze(-1); ab = (a * b).squeeze(-1)
    bd = (b * d).squeeze(-1); cd = (c * d).squeeze(-1)

    R = torch.empty(r.shape[:-1] + (3, 3), dtype=r.dtype, device=r.device)  # [N,3,3]

    R[..., 0, 0] = aa + bb - cc - dd
    R[..., 0, 1] = 2.0 * (bc + ad)
    R[..., 0, 2] = 2.0 * (bd - ac)

    R[..., 1, 0] = 2.0 * (bc - ad)
    R[..., 1, 1] = aa + cc - bb - dd
    R[..., 1, 2] = 2.0 * (cd + ab)

    R[..., 2, 0] = 2.0 * (bd + ac)
    R[..., 2, 1] = 2.0 * (cd - ab)
    R[..., 2, 2] = aa + dd - bb - cc

    return R


def geodesic_distance_deg(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """Return angle in degrees between rotations R1 and R2 (both [N,3,3])."""
    RtR = R1.transpose(-2,-1) @ R2
    tr = RtR[...,0,0]+RtR[...,1,1]+RtR[...,2,2]
    cos = torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0)
    ang = torch.acos(cos)  # radians
    return ang * (180.0 / math.pi)

# -----------------------------
# Mapping & pairing
# -----------------------------

def collect_pairs(orig_dir: str, mod_dir: str, jmap: Dict):
    orig_names = set(os.listdir(orig_dir))
    mod_names  = set(os.listdir(mod_dir))
    common = sorted(list(orig_names & mod_names))

    # Build map filename -> (expr, rotation)
    fname2gt = {}
    for k, rec in jmap.items():
        fp = os.path.basename(rec.get('file_path',''))
        expr = np.array(rec.get('expr')[0], dtype=np.float32) if 'expr' in rec else None
        rot  = np.array(rec.get('rotation')[0], dtype=np.float32) if 'rotation' in rec else None
        if fp:
            fname2gt[fp] = (expr, rot)
        # Also accept "timestamp_{k}.png"
        fname2gt[f"timestamp_{k}.png"] = (expr, rot)

    orig_paths, mod_paths, gt_expr, gt_rot = [], [], [], []
    for fn in common:
        if fn not in fname2gt: continue
        expr, rot = fname2gt[fn]
        if expr is None or rot is None: continue
        orig_paths.append(os.path.join(orig_dir, fn))
        mod_paths.append(os.path.join(mod_dir,  fn))
        gt_expr.append(expr)  # (De,)
        gt_rot.append(rot)    # (3,)
    return orig_paths, mod_paths, gt_expr, gt_rot


class D3FRWrapper:
    def __init__(self, device='cpu', repo_align=False):
        from face_predict import get_d3fr_predictor
        self.model = get_d3fr_predictor(device, align=repo_align)
        self.device = device

    @torch.no_grad()
    def predict_batch(self, nhwc_batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        nhwc_batch: [N,H,W,3] float in [0,1] on self.device
        Returns: dict with keys 'exp': [N,De], 'pose': [N,Dp>=3]
        """
        return self.model(nhwc_batch)



def _pil_to_nhwc01(img: Image.Image) -> torch.Tensor:
    """PIL -> torch float [1,H,W,3] w [0,1]."""
    t = transforms.ToTensor()(img).permute(1,2,0).unsqueeze(0).contiguous()
    return t

class RepoArcFace:
    def __init__(self, device='cpu', net='r50', align=True, repo_root=None):
        if repo_root:
            sys.path.insert(0, repo_root)
        from face_predict import get_arcface_predictor
        self.model = get_arcface_predictor(device, net, align=align)
        self.device = device

    @torch.no_grad()
    def embed_batch(self, nhwc_batch: torch.Tensor, lmk68: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            feat = self.model(nhwc_batch, lmk68)
        except TypeError:
            feat = self.model(nhwc_batch)
        if isinstance(feat, dict):
            feat = feat.get('feat', feat.get('emb', None))
            if feat is None:
                raise RuntimeError("ArcFace predictor return dict without 'feat'/'emb'.")
        feat = feat if isinstance(feat, torch.Tensor) else torch.as_tensor(feat)
        return F.normalize(feat, dim=-1)

@torch.no_grad()
def compute_ID(orig_imgs: List[Image.Image],
               mod_imgs:  List[Image.Image],
               device='cpu',
               repo_root: Optional[str] = None,
               id_align: bool = True,
               net: str = 'r50') -> Tuple[float, float, List[float]]:
    arcf = RepoArcFace(device=device, net=net, align=id_align, repo_root=repo_root)
    vals: List[float] = []

    for img_o, img_m in zip(orig_imgs, mod_imgs):
        t_o = _pil_to_nhwc01(img_o)   # [1,H,W,3] w [0,1]
        t_m = _pil_to_nhwc01(img_m)
        batch = torch.cat([t_o, t_m], dim=0).to(device)  

        feat = arcf.embed_batch(batch, lmk68=None)  # [2,C]
        sim = F.cosine_similarity(feat[0:1], feat[1:2]).item()   # [-1,1]
        vals.append(0.5*(sim+1.0))  # -> [0,1]

    arr = np.asarray(vals, dtype=np.float32)
    mean = float(arr.mean())
    std  = float(arr.std(ddof=1) if arr.size > 1 else 0.0)
    return mean, std, vals


@torch.no_grad()
def compute_AED_APD_with_D3FR(imgs: List[Image.Image],
                              gt_expr: List[np.ndarray],
                              gt_rot_axis: List[np.ndarray],
                              d3fr: D3FRWrapper,
                              pose_format: str = 'axis-angle') -> Dict[str, float]:
    # Batch
    nhwcs = [pil_to_nhwc(img) for img in imgs]
    batch = torch.cat(nhwcs, dim=0).to(d3fr.device)

    pred = d3fr.predict_batch(batch)
    exp_pred = pred['exp']      # [N, De]
    pose_pred = pred['pose']    # [N, Dp>=3]

    aed_rmse_vals, aed_mse_vals = [], []
    apd_deg_vals, apd_param_mse_vals = [], []

    for i in range(len(imgs)):
        pr_exp = exp_pred[i:i+1]  
        gt_exp = torch.as_tensor(gt_expr[i], dtype=pr_exp.dtype, device=pr_exp.device).view(1, -1)
        D = min(gt_exp.shape[1], pr_exp.shape[1])

        # AED: MSE i RMSE (GT-based)
        mse = F.mse_loss(pr_exp[:, :D], gt_exp[:, :D]).item()
        rmse = math.sqrt(mse)
        aed_mse_vals.append(mse)
        aed_rmse_vals.append(rmse)

        # APD:
        p_first3 = pose_pred[i:i+1, :3]  # [1,3]
        rot_gt   = torch.as_tensor(gt_rot_axis[i], dtype=p_first3.dtype, device=p_first3.device).view(1, 3)

        R_gt = axis_angle_to_matrix(rot_gt)
        if pose_format == 'axis-angle':
            R_pr = axis_angle_to_matrix(p_first3)
        elif pose_format == 'ypr':
            ypr = p_first3
            yaw, pitch, roll = ypr[:,0], ypr[:,1], ypr[:,2]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            cp, sp = torch.cos(pitch), torch.sin(pitch)
            cr, sr = torch.cos(roll), torch.sin(roll)
            Rz = torch.stack([
                torch.stack([cy, -sy, torch.zeros_like(cy)], dim=-1),
                torch.stack([sy,  cy, torch.zeros_like(cy)], dim=-1),
                torch.stack([torch.zeros_like(cy), torch.zeros_like(cy), torch.ones_like(cy)], dim=-1)
            ], dim=-2)
            Ry = torch.stack([
                torch.stack([cp, torch.zeros_like(cp), sp], dim=-1),
                torch.stack([torch.zeros_like(cp), torch.ones_like(cp), torch.zeros_like(cp)], dim=-1),
                torch.stack([-sp, torch.zeros_like(cp), cp], dim=-1)
            ], dim=-2)
            Rx = torch.stack([
                torch.stack([torch.ones_like(cr), torch.zeros_like(cr), torch.zeros_like(cr)], dim=-1),
                torch.stack([torch.zeros_like(cr),  cr, -sr], dim=-1),
                torch.stack([torch.zeros_like(cr),  sr,  cr], dim=-1)
            ], dim=-2)
            R_pr = Rz @ Ry @ Rx
        else:
            raise ValueError("pose_format must be 'axis-angle' or 'ypr'")

        deg = geodesic_distance_deg(R_gt, R_pr).item()
        apd_deg_vals.append(deg)

        apd_param_mse = F.mse_loss(p_first3, rot_gt).item()
        apd_param_mse_vals.append(apd_param_mse)

    def stats(arr):
        arr = np.array(arr, dtype=np.float32)
        if arr.size == 0: return (float('nan'), float('nan'))
        return float(arr.mean()), float(arr.std(ddof=1) if arr.size>1 else 0.0)

    return {
        # AED (GT-based)
        'AED_rmse_mean': stats(aed_rmse_vals)[0], 'AED_rmse_std': stats(aed_rmse_vals)[1],
        'AED_mse_mean':  stats(aed_mse_vals)[0],  'AED_mse_std':  stats(aed_mse_vals)[1],
        'AED_rmse_list': aed_rmse_vals, 'AED_mse_list': aed_mse_vals,

        # APD (GT-based)
        'APD_deg_mean': stats(apd_deg_vals)[0], 'APD_deg_std': stats(apd_deg_vals)[1],
        'APD_param_mse_mean': stats(apd_param_mse_vals)[0], 'APD_param_mse_std': stats(apd_param_mse_vals)[1],
        'APD_deg_list': apd_deg_vals, 'APD_param_mse_list': apd_param_mse_vals,
    }

@torch.no_grad()
def compute_AED_APD_consistency_pred2pred(imgs_A: List[Image.Image],
                                          imgs_B: List[Image.Image],
                                          d3fr: D3FRWrapper,
                                          pose_format: str = 'axis-angle') -> Dict[str, float]:
    nhwc_A = torch.cat([pil_to_nhwc(img) for img in imgs_A], dim=0).to(d3fr.device)
    nhwc_B = torch.cat([pil_to_nhwc(img) for img in imgs_B], dim=0).to(d3fr.device)

    pred_A = d3fr.predict_batch(nhwc_A)
    pred_B = d3fr.predict_batch(nhwc_B)

    exp_A, exp_B   = pred_A['exp'],  pred_B['exp']
    pose_A, pose_B = pred_A['pose'], pred_B['pose']

    Dexp = min(exp_A.shape[1], exp_B.shape[1])
    aed_mse_each = F.mse_loss(exp_A[:, :Dexp], exp_B[:, :Dexp], reduction='none').mean(dim=1).detach().cpu().numpy()

    apd_param_mse_each = F.mse_loss(pose_A[:, :3], pose_B[:, :3], reduction='none').mean(dim=1).detach().cpu().numpy()

    # geodezyjny kąt w deg
    if pose_format == 'axis-angle':
        R_A = axis_angle_to_matrix(pose_A[:, :3])
        R_B = axis_angle_to_matrix(pose_B[:, :3])
    elif pose_format == 'ypr':
        def ypr_to_R(ypr):
            yaw, pitch, roll = ypr[:,0], ypr[:,1], ypr[:,2]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            cp, sp = torch.cos(pitch), torch.sin(pitch)
            cr, sr = torch.cos(roll), torch.sin(roll)
            Rz = torch.stack([
                torch.stack([cy, -sy, torch.zeros_like(cy)], dim=-1),
                torch.stack([sy,  cy, torch.zeros_like(cy)], dim=-1),
                torch.stack([torch.zeros_like(cy), torch.zeros_like(cy), torch.ones_like(cy)], dim=-1)
            ], dim=-2)
            Ry = torch.stack([
                torch.stack([cp, torch.zeros_like(cp), sp], dim=-1),
                torch.stack([torch.zeros_like(cp), torch.ones_like(cp), torch.zeros_like(cp)], dim=-1),
                torch.stack([-sp, torch.zeros_like(cp), cp], dim=-1)
            ], dim=-2)
            Rx = torch.stack([
                torch.stack([torch.ones_like(cr), torch.zeros_like(cr), torch.zeros_like(cr)], dim=-1),
                torch.stack([torch.zeros_like(cr),  cr, -sr], dim=-1),
                torch.stack([torch.zeros_like(cr),  sr,  cr], dim=-1)
            ], dim=-2)
            return Rz @ Ry @ Rx
        R_A = ypr_to_R(pose_A[:, :3])
        R_B = ypr_to_R(pose_B[:, :3])
    else:
        raise ValueError("pose_format must be 'axis-angle' or 'ypr'")

    deg_each = geodesic_distance_deg(R_A, R_B).detach().cpu().numpy()

    def stats(x):
        x = np.asarray(x, dtype=np.float32)
        return float(x.mean()), float(x.std(ddof=1) if x.size > 1 else 0.0)

    return {
        'AED_mse_mean': stats(aed_mse_each)[0], 'AED_mse_std': stats(aed_mse_each)[1],
        'APD_param_mse_mean': stats(apd_param_mse_each)[0], 'APD_param_mse_std': stats(apd_param_mse_each)[1],
        'APD_deg_mean': stats(deg_each)[0], 'APD_deg_std': stats(deg_each)[1],
        # NEW: per-frame lists for CSV
        'AED_mse_list': aed_mse_each.tolist(),
        'APD_param_mse_list': apd_param_mse_each.tolist(),
        'APD_deg_list': deg_each.tolist(),
    }



def run(orig_dir: str, mod_dir: str, json_map: str, repo_root: Optional[str], device='cpu',
        pose_format='axis-angle', save_csv: Optional[str]=None):
    if repo_root:
        sys.path.insert(0, repo_root)
    jmap = load_json(json_map)

    opaths, mpaths, gt_expr, gt_rot = collect_pairs(orig_dir, mod_dir, jmap)
    assert len(opaths)>0, "No matched pairs between folders & JSON."

    # Load images
    orig_imgs = [read_image(p) for p in opaths]
    mod_imgs  = [read_image(p) for p in mpaths]

    # ID same-view
    # id_mean, id_std, id_list = compute_ID(orig_imgs, mod_imgs, device=device)
    id_mean, id_std, id_list = compute_ID(
            orig_imgs, mod_imgs,
            device=device,
            repo_root=repo_root,   
            id_align=True,         
            net='r50'              
    )

    # D3FR
    d3fr = D3FRWrapper(device=device, repo_align=False)

    # AED/APD against GT for orig & mod
    res_orig = compute_AED_APD_with_D3FR(orig_imgs, gt_expr, gt_rot, d3fr, pose_format=pose_format)
    res_mod  = compute_AED_APD_with_D3FR(mod_imgs,  gt_expr, gt_rot, d3fr, pose_format=pose_format)
    res_consistency = compute_AED_APD_consistency_pred2pred(orig_imgs, mod_imgs, d3fr, pose_format=pose_format)

    out = {
    'N_pairs': len(opaths),
    'ID': {'mean': id_mean, 'std': id_std},

    # ---------- GT-based ----------
    # AED (MSE + RMSE)
    'AED_vsGT_MSE_orig': {'mean': res_orig['AED_mse_mean'],  'std': res_orig['AED_mse_std']},
    'AED_vsGT_MSE_mod':  {'mean': res_mod['AED_mse_mean'],   'std': res_mod['AED_mse_std']},
    'AED_vsGT_MSE_delta': {'mean': res_mod['AED_mse_mean'] - res_orig['AED_mse_mean']},

    'AED_vsGT_RMSE_orig': {'mean': res_orig['AED_rmse_mean'], 'std': res_orig['AED_rmse_std']},
    'AED_vsGT_RMSE_mod':  {'mean': res_mod['AED_rmse_mean'],  'std': res_mod['AED_rmse_std']},
    'AED_vsGT_RMSE_delta': {'mean': res_mod['AED_rmse_mean'] - res_orig['AED_rmse_mean']},

    # APD (deg + param MSE)
    'APDdeg_vsGT_orig': {'mean': res_orig['APD_deg_mean'], 'std': res_orig['APD_deg_std']},
    'APDdeg_vsGT_mod':  {'mean': res_mod['APD_deg_mean'],  'std': res_mod['APD_deg_std']},
    'APDdeg_vsGT_delta': {'mean': res_mod['APD_deg_mean'] - res_orig['APD_deg_mean']},

    'APD_paramMSE_vsGT_orig': {'mean': res_orig['APD_param_mse_mean'], 'std': res_orig['APD_param_mse_std']},
    'APD_paramMSE_vsGT_mod':  {'mean': res_mod['APD_param_mse_mean'],  'std': res_mod['APD_param_mse_std']},
    'APD_paramMSE_vsGT_delta': {'mean': res_mod['APD_param_mse_mean'] - res_orig['APD_param_mse_mean']},

    # ---------- Pred-vs-Pred (paper-style) ----------
    'AED_pred2pred_MSE': {
        'mean': res_consistency['AED_mse_mean'],
        'std':  res_consistency['AED_mse_std'],
    },
    'APD_paramMSE_pred2pred': {
        'mean': res_consistency['APD_param_mse_mean'],
        'std':  res_consistency['APD_param_mse_std'],
    },
    'APDdeg_pred2pred': {
        'mean': res_consistency['APD_deg_mean'],
        'std':  res_consistency['APD_deg_std'],
    },
}


    if save_csv:
        import csv

        filenames = [os.path.basename(p) for p in opaths]

        id_per_frame = id_list 

        aed_mse_orig_list   = res_orig.get('AED_mse_list',   [])
        aed_mse_mod_list    = res_mod.get('AED_mse_list',    [])
        aed_rmse_orig_list  = res_orig.get('AED_rmse_list',  [])
        aed_rmse_mod_list   = res_mod.get('AED_rmse_list',   [])
        apd_deg_orig_list   = res_orig.get('APD_deg_list',   [])
        apd_deg_mod_list    = res_mod.get('APD_deg_list',    [])
        apd_pMSE_orig_list  = res_orig.get('APD_param_mse_list', [])
        apd_pMSE_mod_list   = res_mod.get('APD_param_mse_list',  [])

        # Pred-vs-Pred (paper-style) — z compute_AED_APD_consistency_pred2pred
        aed_mse_p2p_list    = res_consistency.get('AED_mse_list',        [])
        apd_pMSE_p2p_list   = res_consistency.get('APD_param_mse_list',  [])
        apd_deg_p2p_list    = res_consistency.get('APD_deg_list',        [])

        N = len(filenames)

        with open(save_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow([
                'filename',
                'ID',

                # --- GT-based (vs GT) ---
                'AED_vsGT_MSE_orig', 'AED_vsGT_MSE_mod',
                'AED_vsGT_RMSE_orig', 'AED_vsGT_RMSE_mod',
                'APDdeg_vsGT_orig',   'APDdeg_vsGT_mod',
                'APD_paramMSE_vsGT_orig', 'APD_paramMSE_vsGT_mod',

                # --- Pred-vs-Pred (paper-style) ---
                'AED_pred2pred_MSE',
                'APD_paramMSE_pred2pred',
                'APDdeg_pred2pred',
            ])

            for i in range(N):
                row = [
                    filenames[i],
                    id_per_frame[i] if i < len(id_per_frame) else '',

                    # GT-based
                    aed_mse_orig_list[i]  if i < len(aed_mse_orig_list)  else '',
                    aed_mse_mod_list[i]   if i < len(aed_mse_mod_list)   else '',
                    aed_rmse_orig_list[i] if i < len(aed_rmse_orig_list) else '',
                    aed_rmse_mod_list[i]  if i < len(aed_rmse_mod_list)  else '',
                    apd_deg_orig_list[i]  if i < len(apd_deg_orig_list)  else '',
                    apd_deg_mod_list[i]   if i < len(apd_deg_mod_list)   else '',
                    apd_pMSE_orig_list[i] if i < len(apd_pMSE_orig_list) else '',
                    apd_pMSE_mod_list[i]  if i < len(apd_pMSE_mod_list)  else '',

                    # Pred-vs-Pred
                    aed_mse_p2p_list[i]   if i < len(aed_mse_p2p_list)   else '',
                    apd_pMSE_p2p_list[i]  if i < len(apd_pMSE_p2p_list)  else '',
                    apd_deg_p2p_list[i]   if i < len(apd_deg_p2p_list)   else '',
                ]
                w.writerow(row)


    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig_dir', required=True)
    ap.add_argument('--mod_dir',  required=True)
    ap.add_argument('--json_map', required=True)
    ap.add_argument('--repo_root', default=None, help="Path where face_predict.py lives")
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--pose_format', default='axis-angle', choices=['axis-angle','ypr'],
                    help="Interpretation of d3fr['pose'] first 3 dims")
    ap.add_argument('--save_csv', default=None, help='Optional path to save per-frame metrics CSV')
    args = ap.parse_args()

    out = run(args.orig_dir, args.mod_dir, args.json_map, args.repo_root, device=args.device,
              pose_format=args.pose_format, save_csv=args.save_csv)
    import pprint; pprint.pprint(out)

if __name__ == '__main__':
    main()
