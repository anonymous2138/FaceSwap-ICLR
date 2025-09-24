import argparse
from pathlib import Path
import open3d as o3d
import pandas as pd
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize point cloud from CSV file.")
    parser.add_argument("--csv-file", type=str, help="Path to the CSV file containing point cloud data.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    # df = df[df['color'] == 1]
    points = df[['x', 'y', 'z']].to_numpy()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if 'color' in df.columns:
        color_labels = df['color'].to_numpy().astype(int)
        predefined_colors = np.array([
            [0.0, 0.0, 1.0], 
            [1.0, 1.0, 0.0], 
            [0.0, 1.0, 0.0], 
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0], 
            [1.0, 0.5, 0.0],
            [0.5, 0.0, 1.0],
            [0.5, 0.5, 0.5], 
            [0.0, 0.0, 0.0],
        ])

        colors = predefined_colors[color_labels]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd], window_name=Path(args.csv_file).name)