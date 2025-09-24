import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from plyfile import PlyData, PlyElement


def csv_to_ply(
    csv_path: str | Path,
    ply_output_path: str | Path,
    *,
    format: str = "binary_little_endian",   # "binary_little_endian", "binary_big_endian", or "ascii"
    dtype_overrides: dict | None = None,    # e.g. {"x": "float32", "segment": "int32"}
    prefer_xyz_first: bool = True,
    with_bindin: bool = True
):
    """
    Convert a CSV (exported from PLY) back into a .ply file.

    Parameters
    ----------
    csv_path : str | Path
        Input CSV path.
    ply_output_path : str | Path
        Output .ply path.
    dtype_overrides : dict | None
        Optional mapping {column_name: numpy dtype str/np.dtype} to force exact types
        (recommended if you need a faithful round-trip).
    prefer_xyz_first : bool
        If True and x/y/z columns exist, they are placed first in the PLY property order.
    """
    csv_path = Path(csv_path)
    ply_output_path = Path(ply_output_path)

    # Load CSV
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("CSV has no rows.")
    if not with_bindin and 'binding_0' in df.columns:
        df.drop(columns=['binding_0'], inplace=True) 
    
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True) 


    cols = list(df.columns)
    if prefer_xyz_first:
        xyz = [c for c in ["x", "y", "z"] if c in df.columns]
        other = [c for c in cols if c not in xyz]
        cols = xyz + other

    def infer_dtype(series: pd.Series) -> np.dtype:
        if dtype_overrides and series.name in dtype_overrides:
            return np.dtype(dtype_overrides[series.name])

        if pd.api.types.is_bool_dtype(series):
            return np.dtype("uint8")       # PLY has no bool; use 0/1
        if pd.api.types.is_integer_dtype(series):
            return np.dtype("int32")       # safe default; override if needed
        if pd.api.types.is_float_dtype(series):
            return np.dtype("float32")     # common for point clouds
        # Strings/objects are not well-supported in vertex properties
        raise TypeError(
            f"Column '{series.name}' has unsupported dtype {series.dtype}. "
            "Cast to numeric or provide dtype_overrides."
        )

    dtypes = [(col, infer_dtype(df[col])) for col in cols]

    vertex = np.empty(len(df), dtype=dtypes)
    for col, dt in dtypes:
        values = df[col].to_numpy()
        # Basic NaN/None guard for numeric types
        if np.issubdtype(dt, np.number) and np.isnan(values).any():
            raise ValueError(f"Column '{col}' contains NaN; please fill before export.")
        vertex[col] = values.astype(dt, copy=False)

    vertex_el = PlyElement.describe(vertex, "vertex")

    if format == "ascii":
        text = True
        byte_order = None
    elif format == "binary_little_endian":
        text = False
        byte_order = "<"
    elif format == "binary_big_endian":
        text = False
        byte_order = ">"
    else:
        raise ValueError("format must be 'ascii', 'binary_little_endian', or 'binary_big_endian'.")

    # Ensure output folder exists
    ply_output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write PLY
    ply = PlyData([vertex_el], text=text, byte_order=byte_order)
    ply.write(ply_output_path)


def ply_to_dataframe(ply_path: str) -> tuple[pd.DataFrame, str | None]:
    plydata = PlyData.read(ply_path)
    vertex_data = plydata["vertex"].data

    df = pd.DataFrame(vertex_data.tolist(), columns=vertex_data.dtype.names)

    is_ascii = getattr(plydata, "text", None)
    byte_order = getattr(plydata, "byte_order", None)

    if is_ascii is True:
        fmt = "ascii"
    elif is_ascii is False:
        fmt = "binary_little_endian" if byte_order == "<" else "binary_big_endian"
    else:
        fmt = None

    return df, fmt