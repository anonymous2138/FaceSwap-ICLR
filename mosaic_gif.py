import argparse
import os
import re
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

def natural_key(s: str):
    """Key for natural sorting (e.g., img2 before img10)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def list_subdirs(root: str) -> List[str]:
    return [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]

def list_segments(root: str, pattern: str, folders_arg: str) -> List[str]:
    import fnmatch
    if folders_arg:
        wanted = [name.strip() for name in folders_arg.split(',') if name.strip()]
        paths = [os.path.join(root, n) for n in wanted]
        missing = [p for p in paths if not os.path.isdir(p)]
        if missing:
            raise RuntimeError("Did not find folder(s): " + ", ".join(os.path.basename(m) for m in missing))
        return paths
    subdirs = list_subdirs(root)
    if pattern:
        subdirs = [d for d in subdirs if fnmatch.fnmatch(d, pattern)]
    if not subdirs:
        raise RuntimeError(f"No subfolders in '{root}' (after applying pattern='{pattern}').")
    subdirs.sort(key=natural_key)
    return [os.path.join(root, d) for d in subdirs]

def list_images(folder: str) -> List[str]:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=natural_key)
    return [os.path.join(folder, f) for f in files]

def load_font(font_path: str = None, size: int = 24) -> ImageFont.ImageFont:
    try:
        if font_path:
            return ImageFont.truetype(font_path, size=size)
        # Try Pillow's bundled scalable font
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        # Last resort
        return ImageFont.load_default()


def scale_to_max_h(im: Image.Image, max_h: int) -> Image.Image:
    if max_h is None:
        return im
    w, h = im.size
    if h <= max_h:
        return im
    ratio = max_h / float(h)
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    return im.resize((new_w, new_h), Image.LANCZOS)

def draw_centered_text(draw: ImageDraw.ImageDraw, box: Tuple[int,int,int,int], text: str, font: ImageFont.ImageFont):
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    try:
        tw, th = draw.textsize(text, font=font)
    except AttributeError:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = x0 + (w - tw) // 2
    ty = y0 + (h - th) // 2
    draw.text((tx, ty), text, font=font, fill=(255,255,255))

def compose_frame(tile_paths: List[str],
                  max_height: int,
                  title_text: str,
                  labels: List[str],
                  font: ImageFont.ImageFont,
                  title_h: int,
                  label_h: int,
                  gap: int,
                  bg_color=(0,0,0)) -> Image.Image:
    tiles = []
    for p in tile_paths:
        im = Image.open(p).convert("RGB")
        im = scale_to_max_h(im, max_height)
        tiles.append(im)
    widths = [im.size[0] for im in tiles]
    heights = [im.size[1] for im in tiles]
    row_h = max(heights) if heights else 0

    total_w = sum(widths) + gap * (len(tiles) - 1) if tiles else 0
    total_h = (title_h if title_text else 0) + row_h + (label_h if labels else 0)

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    if title_text:
        draw_centered_text(draw, (0, 0, total_w, title_h), title_text, font)

    x = 0
    y_tiles = (title_h if title_text else 0)
    for im in tiles:
        y_offset = y_tiles + (row_h - im.size[1]) // 2
        canvas.paste(im, (x, y_offset))
        x += im.size[0] + gap

    if labels:
        x = 0
        y_label_top = (title_h if title_text else 0) + row_h
        for idx, im in enumerate(tiles):
            seg_label = labels[idx] if idx < len(labels) else ""
            if seg_label:
                box = (x, y_label_top, x + im.size[0], y_label_top + label_h)
                draw_centered_text(draw, box, seg_label, font)
            x += im.size[0] + gap

    return canvas

def main():
    parser = argparse.ArgumentParser(description="Build a side-by-side mosaic GIF from multiple folders (listdir by default).")
    parser.add_argument("--root", required=True, help="Root folder containing subfolders with images.")
    parser.add_argument("--pattern", default="*", help="Glob pattern for subfolder names. Default '*' (all).")
    parser.add_argument("--folders", default=None, help='Comma-separated list of specific subfolders, in desired order, e.g. "A,B,C".')
    parser.add_argument("--out", default="mosaic.gif", help="Output GIF path.")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second (default 12).")
    parser.add_argument("--max-height", type=int, default=None, help="Maximum height of a single tile (optional).")
    parser.add_argument("--title", default="", help="Title text at the top (optional).")
    parser.add_argument("--font", default=None, help="Path to a .ttf font.")
    parser.add_argument("--labels", action="store_true", help="Draw labels under tiles (folder names).")
    parser.add_argument("--gap", type=int, default=4, help="Gap (px) between tiles.")
    parser.add_argument("--title-height", type=int, default=40, help="Title bar height (px).")
    parser.add_argument("--label-height", type=int, default=36, help="Label bar height (px).")
    parser.add_argument("--pad-last", action="store_true", help="Match lengths: pad missing frames with the last frame (instead of trimming).")

    args = parser.parse_args()

    segments = list_segments(args.root, args.pattern, args.folders)
    seg_names = [os.path.basename(s) for s in segments]
    seg_images = [list_images(s) for s in segments]

    if any(len(imgs) == 0 for imgs in seg_images):
        empties = [seg_names[i] for i, imgs in enumerate(seg_images) if len(imgs) == 0]
        raise RuntimeError(f"The following folders contain no images: {', '.join(empties)}")

    lengths = [len(imgs) for imgs in seg_images]
    min_len = min(lengths)
    max_len = max(lengths)
    num_frames = max_len if args.pad_last else min_len

    font = load_font(args.font, size=30)
    duration = 1.0 / max(1, args.fps)

    frames = []
    for i in range(num_frames):
        paths = []
        for imgs in seg_images:
            if i < len(imgs):
                paths.append(imgs[i])
            else:
                paths.append(imgs[-1])
        frame = compose_frame(
            tile_paths=paths,
            max_height=args.max_height,
            title_text=args.title,
            labels=seg_names if args.labels else [],
            font=font,
            title_h=args.title_height,
            label_h=args.label_height,
            gap=args.gap,
            bg_color=(0,0,0)
        )
        frames.append(frame)

    import numpy as np

    frames_np = [np.array(f) for f in frames]
    imageio.mimsave(args.out, frames_np, duration=duration, loop=0)

    print(f"Saved GIF: {args.out}")
    print(f"Folders: {', '.join(seg_names)}")
    print(f"Frames: {num_frames}, FPS: {args.fps}")

if __name__ == "__main__":
    main()
