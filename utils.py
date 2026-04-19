from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
import torch

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


ImageLike = Union[str, Path, np.ndarray, Image.Image]

def _as_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr)
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255)
        else:
            arr = np.clip(arr, 0, 255)
        arr = arr.astype(np.uint8, copy=False)
    return arr


def _to_image_array(source: ImageLike) -> np.ndarray:
    if isinstance(source, np.ndarray):
        arr = source
    elif isinstance(source, Image.Image):
        arr = np.array(source)
    else:
        arr = np.array(Image.open(source))

    arr = _as_uint8(arr)

    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0]
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return np.array(Image.fromarray(arr).convert("RGB"))
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def _to_uint8_grayscale(source: ImageLike, size: int = 400) -> np.ndarray:
    arr = _to_image_array(source)

    if arr.ndim == 3:
        arr = np.array(Image.fromarray(arr).convert("L"))
    elif arr.ndim != 2:
        raise ValueError(f"Unsupported grayscale shape: {arr.shape}")

    if size is not None:
        arr = np.array(Image.fromarray(arr).resize((size, size), Image.BILINEAR))

    return arr.astype(np.uint8, copy=False)


def _to_tensor_rgb01(source: ImageLike, device: torch.device, size: int = 400) -> torch.Tensor:
    gray = _to_uint8_grayscale(source, size=size).astype(np.float32) / 255.0
    rgb = np.repeat(gray[None, ...], 3, axis=0)
    tensor = torch.from_numpy(rgb).unsqueeze(0).to(device=device, dtype=torch.float32)
    return tensor


def _tensor_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)

    
def resize_to_400(img: np.ndarray) -> np.ndarray:
    """
    Resize any image to 400x400 before similarity computation.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr)
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255)
        else:
            arr = np.clip(arr, 0, 255)
        arr = arr.astype(np.uint8, copy=False)
    pil_img = Image.fromarray(arr)
    pil_img = pil_img.resize((400, 400), Image.BILINEAR)
    return np.array(pil_img)


def list_image_files(folder: Union[str, Path], recursive: bool = False) -> List[Path]:
    root = Path(folder)
    seen = set()
    out = []

    if not root.exists() or not root.is_dir():
        return []
    if recursive:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    else:
        files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]

    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    
    return sorted(out)


# Backward-compatible alias for the app layer.
list_images_in_dir = list_image_files


def is_reference_file(path: Path, delim: str, ref_identifier: str) -> bool:
    stem = path.stem.lower()
    parts = stem.split(delim) if delim else [stem]
    return ref_identifier.lower() in parts


def list_comparison_folders(root_folder: Union[str, Path], recursive: bool = False) -> List[Path]:
    root = Path(root_folder)
    if not root.exists() or not root.is_dir():
        return []
    if not recursive:
        return [root]
    folders = [root]
    folders.extend([p for p in root.rglob("*") if p.is_dir()])
    seen = set()
    ordered: List[Path] = []
    for folder in sorted(folders, key=lambda p: (len(p.parts), str(p))):
        if folder not in seen:
            ordered.append(folder)
            seen.add(folder)
    return ordered


def make_results_df(rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(list(rows))
    fixed = [c for c in ("candidate", "reference") if c in df.columns]
    rest = [c for c in df.columns if c not in fixed]
    return df[fixed + sorted(rest)]
