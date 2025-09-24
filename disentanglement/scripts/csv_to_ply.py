import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from plyfile import PlyData, PlyElement

from utils.conversion_utils import csv_to_ply

def _ensure_ext(name: str, expected_ext: str) -> str:
    p = Path(name)
    return str(p if p.suffix.lower() == expected_ext else p.with_suffix(expected_ext))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a CSV (from INPUT_DIR) to a PLY (in OUTPUT_DIR)"
    )
    parser.add_argument(
        "--in-name",
        required=True,
        help="Input csv full path",
    )
    parser.add_argument(
        "--out-name",
        required=False,
        help="Output PLY file name (no path). Example: output_gaussian.ply or output_gaussian",
    )
    parser.add_argument(
        "--with_bindin",
        action="store_true",
        help="if passed- drop binding_0 column.",
    )
    args = parser.parse_args()

    in_name = _ensure_ext(args.in_name, ".csv")
    out_name = _ensure_ext(in_name, ".ply") if args.out_name is None else _ensure_ext(args.out_name, ".ply")


    # Run conversion
    csv_to_ply(
        csv_path=in_name,
        ply_output_path=out_name,
        with_bindin=args.with_bindin
    )
