import argparse
import os
import sys
from plyfile import PlyData
import pandas as pd

from disentanglement.utils.conversion_utils import ply_to_dataframe

def main():
    parser = argparse.ArgumentParser(
        description=".ply (vertex) to CSV."
    )
    parser.add_argument(
        "--input_file",
        required=True,
        help="path to.ply",
    )
    parser.add_argument(
        "--output_csv",
        required=True,
        help="path to oytput csv .csv",
    )
    parser.add_argument(
        "--with_bindin",
        action="store_true",
        help="if passed- drop binding_0 column.",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.input_file):
        print(f"could not find the file: {args.input_file}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)) or ".", exist_ok=True)

    df, fmt = ply_to_dataframe(args.input_file)

    if not args.with_bindin:
        df = df.drop(columns=["binding_0"])
    df.to_csv(args.output_csv, index=False)

    print(f"Saved to CSV {args.output_csv}")


if __name__ == "__main__":
    main()
