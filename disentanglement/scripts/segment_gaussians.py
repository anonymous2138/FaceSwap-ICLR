import pandas as pd
import re

def build_gauss_segment(bottlenecks_csv: str,
                        gaussians_csv: str,
                        output_path: str = "gauss_segment.csv") -> pd.DataFrame:
   
    bdf = pd.read_csv(bottlenecks_csv)
    gdf = pd.read_csv(gaussians_csv)

    if len(bdf) != len(gdf):
        raise ValueError(f"Not equal number of rows: bottlenecks={len(bdf)} vs gaussians={len(gdf)}")

    bottleneck_cols = [c for c in bdf.columns if c.startswith("bottleneck_")]
    if not bottleneck_cols:
        raise ValueError("Column 'bottleneck_*' not found")

    def bn_index(cname):
        m = re.search(r"(\d+)$", cname)
        return int(m.group(1)) if m else 0

    bottleneck_cols = sorted(bottleneck_cols, key=bn_index)

    bdf[bottleneck_cols] = bdf[bottleneck_cols].apply(pd.to_numeric, errors="coerce")
    max_col_names = bdf[bottleneck_cols].idxmax(axis=1)
    color = max_col_names.str.extract(r"(\d+)$").astype(int)[0]
    required_xyz = ["x", "y", "z"]
    missing = [c for c in required_xyz if c not in gdf.columns]
    if missing:
        raise ValueError(f"Missing column: {missing}")
    out = gdf[required_xyz].copy()
    out["color"] = color.values.astype(int)

    out.to_csv(output_path, index=False)
    return out

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bottlenecks-csv", type=str, required=True, help="Path to the bottlenecks CSV file.")
    parser.add_argument("--gaussians-csv", type=str, required=True, help="Path to the gaussians CSV file.")
    parser.add_argument("--output-path", type=str, default="gauss_segment.csv", help="Output path for the segment CSV file.")
    args = parser.parse_args()  

    build_gauss_segment(args.bottlenecks_csv, args.gaussians_csv, args.output_path)