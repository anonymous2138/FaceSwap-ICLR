#!/usr/bin/env python3
import json
from pathlib import Path
from dataclasses import dataclass, field
import torch
from PIL import Image
import numpy as np
import os

from gaussian_renderer import GaussianModel, FlameGaussianModel, render
from mesh_renderer import NVDiffRenderer  # not used, but ensures deps are OK
from utils.viewer_utils import Mini3DViewer, Mini3DViewerConfig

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
    def __init__(self, cfg: Config, passed_timestep = 0):
        self.cfg = cfg
        if (Path(self.cfg.point_path).parent / "flame_param.npz").exists():
            self.gaussians = FlameGaussianModel(self.cfg.sh_degree)
            

        else:
            self.gaussians = GaussianModel(self.cfg.sh_degree)

        if not self.cfg.point_path.exists():
            raise FileNotFoundError(self.cfg.point_path)
        print("[info] Loading gaussians from", self.cfg.point_path)
        self.gaussians.load_ply(self.cfg.point_path, has_target=False, motion_path=self.cfg.motion_path, disable_fid=[])

        super().__init__(cfg, 'GaussianAvatars - Local Viewer (headless one-shot)')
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
            full_proj_transform  = torch.tensor(self.cam.full_proj_transform).float().cuda().T
            camera_center        = torch.tensor(self.cam.pose[:3, 3]).cuda()
        return Cam

def main(point_path: str, out_dir: str = "./viewer_output_default", scaling_modifier: float = 1.0, timestamp = 0, prefix = ''):
    cfg = Config(point_path=Path(point_path), save_folder=Path(out_dir))
    viewer = LocalViewer(cfg, timestamp)
    cam = viewer.prepare_camera()

    pipe = PipelineConfig()
    bg = torch.tensor(cfg.background_color, dtype=torch.float32, device="cuda")

    with torch.no_grad():
        out = render(cam, viewer.gaussians, pipe, bg, scaling_modifier=scaling_modifier)

    # save image
    rgb = out["render"].permute(1, 2, 0).contiguous().clamp(0, 1).cpu().numpy()
    img = Image.fromarray((rgb * 255).astype("uint8"))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    img_path = os.path.join(out_dir, f"{prefix}timestamp_{timestamp}.png")
    img.save(img_path)
    print("[ok] Saved", img_path)
    viewer

    dump = None
    return img, dump

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--point_path", required=True)
    ap.add_argument("--out_dir", default="./viewer_output_default")
    ap.add_argument("--scaling_modifier", type=float, default=1.0)
    ap.add_argument('--count', type=int, default=0)
    ap.add_argument('--prefix', type=str, default='')

    args = ap.parse_args()
    _, dump = main(args.point_path, args.out_dir, args.scaling_modifier, args.count, args.prefix)
