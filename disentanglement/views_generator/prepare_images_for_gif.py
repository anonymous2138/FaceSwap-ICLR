#!/usr/bin/env python3
import argparse
from dataclasses import dataclass, field
from pathlib import Path
import os

import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from gaussian_renderer import GaussianModel, FlameGaussianModel, render
from utils.viewer_utils import Mini3DViewer, Mini3DViewerConfig
from disentanglement.utils.gaussian_params_utils import *  # noqa

TARGET_HEIGHT = 256 
CROP_TOP    = 0     
CROP_BOTTOM = 0
CROP_LEFT   = 85
CROP_RIGHT  = 85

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
    background_color: tuple[float, float, float] = (1., 1., 1.)
    save_folder: Path = Path("./viewer_output_default")

class LocalViewer(Mini3DViewer):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if (Path(self.cfg.point_path).parent / "flame_param.npz").exists():
            self.gaussians = FlameGaussianModel(self.cfg.sh_degree)
        else:
            self.gaussians = GaussianModel(self.cfg.sh_degree)

        if not self.cfg.point_path.exists():
            raise FileNotFoundError(self.cfg.point_path)
        print("[info] Loading gaussians from", self.cfg.point_path)
        self.gaussians.load_ply(self.cfg.point_path, has_target=False,
                                motion_path=self.cfg.motion_path, disable_fid=[])

        super().__init__(cfg, 'GaussianAvatars - Local Viewer (headless one-shot)')

        if getattr(self.gaussians, "binding", None) is not None:
            self.num_timesteps = self.gaussians.num_timesteps
        else:
            raise ValueError("Missing 'binding' in model")

    def prepare_camera(self):
        @dataclass
        class Cam:
            FoVx = float(np.radians(self.cam.fovx))
            FoVy = float(np.radians(self.cam.fovy))
            image_height = self.cam.image_height
            image_width = self.cam.image_width
            world_view_transform = torch.tensor(self.cam.world_view_transform).float().cuda().T
            full_proj_transform  = torch.tensor(self.cam.full_proj_transform).float().cuda().T
            camera_center        = torch.tensor(self.cam.pose[:3, 3]).cuda()
        return Cam

# ------------------ skalowanie i crop ------------------

def resize_height_keep_aspect(img: Image.Image, target_h: int) -> Image.Image:
    w, h = img.size
    if h == target_h:
        return img
    new_w = max(1, round(w * (target_h / h)))
    return img.resize((new_w, target_h), Image.LANCZOS)

def crop_fixed_pixels(pil_img: Image.Image,
                      top: int, bottom: int, left: int, right: int) -> Image.Image:
    w, h = pil_img.size
    top    = max(0, min(top,    h))
    bottom = max(0, min(bottom, h))
    left   = max(0, min(left,   w))
    right  = max(0, min(right,  w))

    x0 = left
    y0 = top
    x1 = max(x0 + 1, w - right)  
    y1 = max(y0 + 1, h - bottom) 

    if x1 <= x0 or y1 <= y0:
        return pil_img
    return pil_img.crop((x0, y0, x1, y1))

# ------------------ render + zapis ------------------

def render_single_timestep(
    viewer: LocalViewer,
    cam,
    pipe: PipelineConfig,
    bg: torch.Tensor,
    scaling_modifier: float,
    timestep: int,
    out_dir: str,
):
    if getattr(viewer.gaussians, "select_mesh_by_timestep", None) is not None:
        viewer.gaussians.select_mesh_by_timestep(timestep)

    with torch.no_grad():
        out = render(cam, viewer.gaussians, pipe, bg, scaling_modifier=scaling_modifier)

    rgb = out["render"].permute(1, 2, 0).contiguous().clamp(0, 1).cpu().numpy()
    img = Image.fromarray((rgb * 255).astype("uint8"))

    resized = resize_height_keep_aspect(img, TARGET_HEIGHT)
    final_img = crop_fixed_pixels(resized, CROP_TOP, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    img_path = os.path.join(out_dir, f"rimestemp_{timestep}.png")
    final_img.save(img_path, format="PNG")
    print("[ok] Saved", img_path)

def main(
    point_path: str,
    out_dir: str = "./viewer_output_default",
    scaling_modifier: float = 1.0,
    t0: int = 0,
    t1: int | None = None,
):
    cfg = Config(point_path=Path(point_path), save_folder=Path(out_dir))
    viewer = LocalViewer(cfg)
    cam = viewer.prepare_camera()

    pipe = PipelineConfig()
    bg = torch.tensor(cfg.background_color, dtype=torch.float32, device="cuda")

    total = int(viewer.num_timesteps)
    if total <= 0:
        raise ValueError('total number of timestamps <= 0')
    if t1 is None:
        t1 = total - 1

    t0 = max(0, min(t0, total - 1))
    t1 = max(0, min(t1, total - 1))
    if t1 < t0:
        raise ValueError(f"Incorrect values:  t1({t1}) < t0({t0}).")

    for t in range(t0, t1 + 1):
        render_single_timestep(
            viewer, cam, pipe, bg, scaling_modifier, t, out_dir
        )

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Render timesteps, scale to height 256, and then perform a deterministic crop."
    )
    ap.add_argument("--point_path", required=True, help="Path to .ply (point cloud)")
    ap.add_argument("--out_dir", default="./viewer_output_default", help="Output folder")
    ap.add_argument("--scaling_modifier", type=float, default=1.0)
    ap.add_argument("--t0", type=int, default=0, help="First timestep (inclusive)")
    ap.add_argument("--t1", type=int, default=None,
                   help="Last timestep (inclusive). Default: the last available")
    args = ap.parse_args()

    main(
        point_path=args.point_path,
        out_dir=args.out_dir,
        scaling_modifier=args.scaling_modifier,
        t0=args.t0,
        t1=args.t1,
    )
