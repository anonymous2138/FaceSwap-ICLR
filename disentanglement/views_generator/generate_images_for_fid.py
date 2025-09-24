#!/usr/bin/env python3
import json
import os
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from gaussian_renderer import GaussianModel, FlameGaussianModel, render
from mesh_renderer import NVDiffRenderer  # noqa: F401  (unused import to ensure dependency)
from utils.viewer_utils import Mini3DViewer, Mini3DViewerConfig
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def fov_from_focal(f: float, size: int) -> float:
    """Field-of-view [rad] from focal length and image size."""
    return 2.0 * math.atan(size / (2.0 * float(f)))


def to_hom(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a homogeneous 4x4 transform from rotation and translation."""
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R.astype(np.float32)
    M[:3, 3] = t.astype(np.float32)
    return M


@dataclass
class RenderCam:
    FoVx: float
    FoVy: float
    image_height: int
    image_width: int
    world_view_transform: torch.Tensor   # (4,4) **TRANSPOSED**
    full_proj_transform: torch.Tensor    # (4,4) **TRANSPOSED**
    camera_center: torch.Tensor          # (3,)


def build_cam_graphdeco(v: dict, c2w_cv: np.ndarray, znear=0.01, zfar=100.0) -> RenderCam:
    """Build a camera using Graphdeco conventions."""
    W, H = int(v["width"]), int(v["height"])
    fx, fy = float(v["fx"]), float(v["fy"])
    fovx = 2.0 * math.atan(W / (2.0 * fx))
    fovy = 2.0 * math.atan(H / (2.0 * fy))

    R_c2w = c2w_cv[:3, :3]
    t_c2w = c2w_cv[:3, 3]
    R_w2c = R_c2w.T
    T_w2c = (-R_w2c @ t_c2w).astype(np.float32)

    W2V = getWorld2View2(R_w2c, T_w2c, np.array([0.0, 0.0, 0.0], dtype=np.float32), 1.0)
    W2V = torch.from_numpy(W2V) if isinstance(W2V, np.ndarray) else W2V.to(dtype=torch.float32)

    P = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy)
    P = torch.from_numpy(P) if isinstance(P, np.ndarray) else P.to(dtype=torch.float32)

    W2V_T = W2V.transpose(0, 1).contiguous()
    P_T = P.transpose(0, 1).contiguous()
    full_T = W2V_T @ P_T
    cam_center = torch.inverse(W2V_T)[3, :3].contiguous()

    W2V_T = W2V_T.to("cuda")
    full_T = full_T.to("cuda")
    cam_center = cam_center.to("cuda")

    return RenderCam(
        FoVx=float(fovx),
        FoVy=float(fovy),
        image_height=H,
        image_width=W,
        world_view_transform=W2V_T,
        full_proj_transform=full_T,
        camera_center=cam_center,
    )


def coverage_percent(cam: RenderCam, xyz_world: np.ndarray, sample=4000) -> float:
    """Fraction of points inside the view frustum."""
    w2c_T = cam.world_view_transform
    full_T = cam.full_proj_transform
    w2c = w2c_T.T.detach().cpu().numpy()
    full = full_T.T.detach().cpu().numpy()

    pts = xyz_world
    if pts.shape[0] > sample:
        idx = np.random.choice(pts.shape[0], sample, replace=False)
        pts = pts[idx]
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
    clip = pts_h @ full.T
    w = np.clip(clip[:, 3:4], 1e-8, None)
    ndc = clip[:, :3] / w
    x, y, z = ndc[:, 0], ndc[:, 1], ndc[:, 2]
    inside = (x >= -1) & (x <= 1) & (y >= -1) & (y <= 1) & (z >= 0) & (z <= 1)
    return float(inside.mean())


def pick_c2w_by_coverage(
    R_json: np.ndarray,
    t_json: np.ndarray,
    v: dict,
    xyz_world: np.ndarray,
    znear=0.01,
    zfar=100.0,
):
    """
    Try two interpretations:
      (A) JSON is OpenCV C2W
      (B) JSON is OpenCV W2C (convert to C2W)
    Return the one with higher scene coverage.
    """
    c2w_A = to_hom(R_json, t_json)
    c2w_B = to_hom(R_json.T, -R_json.T @ t_json)

    camA = build_cam_graphdeco(v, c2w_A, znear=znear, zfar=zfar)
    camB = build_cam_graphdeco(v, c2w_B, znear=znear, zfar=zfar)

    sA = coverage_percent(camA, xyz_world)
    sB = coverage_percent(camB, xyz_world)
    return (c2w_A, camA) if sA >= sB else (c2w_B, camB)


def forward_dir_world_from_c2w(c2w_cv: np.ndarray):
    """Camera forward (z+) direction in world space."""
    R_c2w = c2w_cv[:3, :3]
    fwd = R_c2w @ np.array([0, 0, 1], dtype=np.float32)
    return fwd / (np.linalg.norm(fwd) + 1e-8)


def rescue_view_if_needed(v, c2w_cv, xyz_world, base_cam, znear, zfar, min_cov=0.05):
    """
    If coverage is too low, try:
      1) increasing FOV slightly,
      2) dollying forward along the forward direction.
    """
    base_cov = coverage_percent(base_cam, xyz_world)
    if base_cov >= min_cov:
        return base_cam, c2w_cv

    best = (base_cov, base_cam, c2w_cv)

    # Increase FOV slightly
    for s in (1.1, 1.25, 1.5):
        v2 = dict(v)
        v2["fx"] = float(v["fx"]) / s
        v2["fy"] = float(v["fy"]) / s
        cam2 = build_cam_graphdeco(v2, c2w_cv, znear=znear, zfar=zfar)
        cov2 = coverage_percent(cam2, xyz_world)
        if cov2 > best[0]:
            best = (cov2, cam2, c2w_cv)

    # Dolly forward
    center = xyz_world.mean(0)
    radius = np.linalg.norm(xyz_world - center, axis=1).mean()
    fwd = forward_dir_world_from_c2w(c2w_cv)
    t0 = c2w_cv[:3, 3].copy()
    for mul in (0.25, 0.5, 1.0):
        c2w3 = c2w_cv.copy()
        c2w3[:3, 3] = t0 - fwd * (mul * radius)
        cam3 = build_cam_graphdeco(v, c2w3, znear=znear, zfar=zfar)
        cov3 = coverage_percent(cam3, xyz_world)
        if cov3 > best[0]:
            best = (cov3, cam3, c2w3)

    _, cam_best, c2w_best = best
    return cam_best, c2w_best


@dataclass
class PipelineConfig:
    debug: bool = False
    compute_cov3D_python: bool = False
    convert_SHs_python: bool = False


@dataclass
class Config(Mini3DViewerConfig):
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    cam_convention: str = "opencv"
    point_path: Path | None = None
    motion_path: Path | None = None
    sh_degree: int = 3
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    save_folder: Path = Path("./viewer_output_default")


class LocalViewer(Mini3DViewer):
    def __init__(self, cfg: Config, passed_timestep: int = 0):
        self.cfg = cfg

        # Load FLAME if available
        if (Path(self.cfg.point_path).parent / "flame_param.npz").exists():
            self.gaussians = FlameGaussianModel(self.cfg.sh_degree)
        else:
            self.gaussians = GaussianModel(self.cfg.sh_degree)

        if not self.cfg.point_path.exists():
            raise FileNotFoundError(self.cfg.point_path)

        print("[info] Loading gaussians from", self.cfg.point_path)
        self.gaussians.load_ply(
            self.cfg.point_path, has_target=False, motion_path=self.cfg.motion_path, disable_fid=[]
        )

        # Initialize Mini3DViewer (sets default camera, intrinsics, etc.)
        super().__init__(cfg, "GaussianAvatars - Local Viewer (headless one-shot)")

        # If timesteps are present, select the requested one
        if getattr(self.gaussians, "binding", None) is not None:
            self.num_timesteps = self.gaussians.num_timesteps
            self.gaussians.select_mesh_by_timestep(self.timestep)
            self.gaussians.select_mesh_by_timestep(passed_timestep)

    def prepare_camera(self):
        @dataclass
        class Cam:
            FoVx = float(np.radians(self.cam.fovx))
            FoVy = float(np.radians(self.cam.fovy))
            image_height = self.cam.image_height
            image_width = self.cam.image_width
            world_view_transform = torch.tensor(self.cam.world_view_transform).float().cuda().T
            full_proj_transform = torch.tensor(self.cam.full_proj_transform).float().cuda().T
            camera_center = torch.tensor(self.cam.pose[:3, 3]).cuda()

        return Cam


def main(
    point_path: str,
    out_dir: str = "./viewer_output_default",
    scaling_modifier: float = 1.0,
    count: int = 1,
    prefix: str = "",
    use_cameras: bool = False,
    views_json: Optional[str] = None,
    znear: float = 0.01,
    zfar: float = 100.0,
    seed: Optional[int] = 42,
):
    # Deterministic randomness (for reproducibility)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"[info] Using seed={seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required by gaussian_renderer.")

    cfg = Config(point_path=Path(point_path), save_folder=Path(out_dir))
    viewer = LocalViewer(cfg, 0)

    # Number of timesteps (expressions)
    num_timesteps = int(getattr(viewer.gaussians, "num_timesteps", 1))

    # Choose timesteps
    if count == -1 or count >= num_timesteps:
        timesteps = list(range(num_timesteps))
    else:
        timesteps = random.sample(range(num_timesteps), k=max(1, count))
    print(f"[info] Selected timesteps: {timesteps}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    base = Path(point_path).stem
    pipe = PipelineConfig()
    bg = torch.tensor(cfg.background_color, dtype=torch.float32, device="cuda")

    # Mode 1: default viewer camera (no JSON cameras)
    if not use_cameras:
        for t in timesteps:
            if hasattr(viewer.gaussians, "select_mesh_by_timestep"):
                viewer.gaussians.select_mesh_by_timestep(t)

            cam = viewer.prepare_camera()
            with torch.no_grad():
                out = render(cam, viewer.gaussians, pipe, bg, scaling_modifier=scaling_modifier)

            rgb = out["render"].permute(1, 2, 0).contiguous().clamp(0, 1).cpu().numpy()
            img = Image.fromarray((rgb * 255).astype("uint8"))

            img_path = os.path.join(out_dir, f"{prefix}{base}_timestamp_{t}_camera_default.png")
            img.save(img_path)
            print("[ok] Saved", img_path)

        return

    # Mode 2: use all cameras from JSON
    if use_cameras and not views_json:
        raise ValueError("--use_cameras requires --views_json")

    with open(views_json, "r") as f:
        views: List[Dict[str, Any]] = json.load(f)

    # Geometry for coverage calculations
    xyz_world = viewer.gaussians._xyz.detach().cpu().numpy()

    for t in timesteps:
        if hasattr(viewer.gaussians, "select_mesh_by_timestep"):
            viewer.gaussians.select_mesh_by_timestep(t)

        for i, v in enumerate(views):
            raw_id = v.get("id", i)
            try:
                cam_id = int(raw_id)
            except Exception:
                cam_id = i

            R = np.array(v["rotation"], dtype=np.float32)
            tpos = np.array(v["position"], dtype=np.float32)

            # Choose interpretation by coverage
            c2w_cv, cam = pick_c2w_by_coverage(R, tpos, v, xyz_world, znear=znear, zfar=zfar)

            # Optionally improve coverage
            cam, c2w_cv = rescue_view_if_needed(v, c2w_cv, xyz_world, cam, znear, zfar, min_cov=0.05)

            with torch.no_grad():
                out = render(cam, viewer.gaussians, pipe, bg, scaling_modifier=scaling_modifier)

            rgb = out["render"].permute(1, 2, 0).contiguous().clamp(0, 1).cpu().numpy()
            img = Image.fromarray((rgb * 255).astype("uint8"))
            img_name = f"{prefix}{base}_timestamp_{t}_camera_{cam_id}.png"
            img_path = os.path.join(out_dir, img_name)
            img.save(img_path)
            print("[ok] Saved", img_path)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser("Headless Gaussian renderer: default view or all cameras from JSON")
    ap.add_argument("--point_path", required=True, help="Path to the .ply file (points/gaussians)")
    ap.add_argument("--out_dir", default="./viewer_output_default", help="Output folder (no subfolders)")
    ap.add_argument("--scaling_modifier", type=float, default=1.0, help="Scale adjustment during rendering")
    ap.add_argument("--count", type=int, default=1, help="How many random timesteps; -1 = all")
    ap.add_argument("--prefix", type=str, default="", help="Filename prefix")
    ap.add_argument("--use_cameras", action="store_true", help="Use all cameras from the JSON file")
    ap.add_argument("--views_json", type=str, default=None, help="Path to the cameras JSON (required with --use_cameras)")
    ap.add_argument("--znear", type=float, default=0.01, help="Near plane distance")
    ap.add_argument("--zfar", type=float, default=100.0, help="Far plane distance")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    main(
        point_path=args.point_path,
        out_dir=args.out_dir,
        scaling_modifier=args.scaling_modifier,
        count=args.count,
        prefix=args.prefix,
        use_cameras=args.use_cameras,
        views_json=args.views_json,
        znear=args.znear,
        zfar=args.zfar,
        seed=args.seed,
    )
