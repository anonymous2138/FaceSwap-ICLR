import torch
import numpy as np


def to_jsonable(x):
    # Convert tensors/ndarrays to Python lists suitable for JSON
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    # Scalars / lists are already JSONable
    if isinstance(x, (float, int, list, tuple, dict, str, bool)) or x is None:
        return x
    # Fallback: try numpy conversion
    try:
        return np.array(x).tolist()
    except Exception:
        return str(x)
    
def extract_flame_params(gaussians, timestep: int):
    # Access exactly as requested, then convert to JSONable lists
    fp = getattr(gaussians, "flame_param", None)
    if fp is None:
        raise ValueError('not a flame')
    out = {}
    keys = ["expr", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "translation"]
    for k in keys:
        v = fp.get(k, None)
        if v is None:
            continue
        # Index using [[timestep]] just like in the instructions
        try:
            # Handle torch / numpy similarly
            if isinstance(v, torch.Tensor):
                vv = v[[timestep]]
            else:
                vv = v[[timestep]]  # numpy supports this too
            out[k] = to_jsonable(vv)
        except Exception:
            # Fallback if the shape is unexpected
            out[k] = to_jsonable(v)
    return out