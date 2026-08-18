from pathlib import Path
import numpy as np

def load_npy(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f'{path.name}: expected (H,W) or (H,W,1), got {arr.shape}')
    arr = np.asarray(arr, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)

def save_npy(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    np.save(path, np.clip(arr, 0.0, 1.0))
