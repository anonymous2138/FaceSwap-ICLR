#!/usr/bin/env python3

import os
import csv
import sys
import traceback

from avatar_metrics_d3fr import run

REPO_ROOT = os.path.abspath(".")
POSE_FORMAT = "axis-angle"
DEVICE = "cuda"

avatar_id = [
    218, 253, 264, 302, 304, 306, 460, 140, "047", 104, 210,
]

modifications_by_part = {
    "beard": ["165", "218", "047"],
    "eyes": ["140", "047", "218"],
    "eyebrows": ["140", "218"],
    "moustache": ["047", "218"],
}

ROOT_FOLDER = "path/to/root"
DETAILS_DIR = "detailed_results"
FINAL_CSV = "final_csv_results.csv"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def flatten_out(base_row, out_dict):
    row = dict(base_row)
    for key, val in out_dict.items():
        if isinstance(val, dict):
            for subk, subv in val.items():
                if isinstance(subv, (int, float)):
                    row[f"{key}_{subk}"] = subv
        elif isinstance(val, (int, float)):
            row[key] = val
    return row


def main():
    ensure_dir(DETAILS_DIR)

    all_rows = []
    experiment_id = 0

    for current_avatar in avatar_id:
        original_avatar_path = os.path.join(ROOT_FOLDER, str(current_avatar), "original")
        cameras_params = os.path.join(original_avatar_path, "default_view_camera.json")

        if not os.path.isdir(original_avatar_path):
            print(f"[WARN] Missing original folder: {original_avatar_path} — skipping")
            continue
        if not os.path.isfile(cameras_params):
            print(f"[WARN] Missing camera/FLAME params JSON: {cameras_params} — skipping avatar {current_avatar}")
            continue

        for segment_type, segment_ids in modifications_by_part.items():
            for segment_id in segment_ids:
                if str(segment_id) == str(current_avatar):
                    continue
                modified_path = os.path.join(ROOT_FOLDER, str(current_avatar), str(segment_type), str(segment_id))
                if not os.path.isdir(modified_path):
                    print(f"[WARN] Missing modification folder: {modified_path} — skipping")
                    continue

                detail_name = f"{current_avatar}_{segment_type}_{segment_id}.csv"
                detail_csv_path = os.path.join(DETAILS_DIR, detail_name)

                meta = {
                    "id": experiment_id,
                    "original_avatar": str(current_avatar),
                    "segment_type": segment_type,
                    "segment_id": str(segment_id),
                    "modification_name": f"{segment_type}_{segment_id}",
                }

                try:
                    out = run(
                        original_avatar_path,
                        modified_path,
                        cameras_params,
                        repo_root=REPO_ROOT,
                        device=DEVICE,
                        pose_format=POSE_FORMAT,
                        save_csv=detail_csv_path,
                    )
                    row = flatten_out(meta, out)
                    all_rows.append(row)
                    print(f'[OK] {meta["modification_name"]} for avatar {current_avatar} — saved {detail_csv_path}')
                except Exception:
                    print(f'[ERR] Experiment {meta["modification_name"]} (avatar {current_avatar}) failed:')
                    traceback.print_exc()
                finally:
                    experiment_id += 1

    if all_rows:
        headers = set()
        for r in all_rows:
            headers |= set(r.keys())
        headers = [
            "id",
            "original_avatar",
            "segment_type",
            "segment_id",
            "modification_name",
        ] + sorted(
            [h for h in headers if h not in {"id", "original_avatar", "segment_type", "segment_id", "modification_name"}]
        )

        with open(FINAL_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=headers)
            w.writeheader()
            for r in all_rows:
                w.writerow(r)

        print(f"\n[DONE] Wrote final results to: {FINAL_CSV}")
    else:
        print("\n[INFO] No rows to write to the final CSV — check warnings above.")


if __name__ == "__main__":
    main()
