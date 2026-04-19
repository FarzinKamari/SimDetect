from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union

import lpips
import numpy as np
import pandas as pd
import piq
import torch
import torchvision
from PIL import Image
from skimage.metrics import (
    mean_squared_error,
    normalized_mutual_information,
    normalized_root_mse,
    peak_signal_noise_ratio,
    structural_similarity,
)
from torch import nn
from torchvision import transforms as tr
from torchvision.models import ViT_H_14_Weights, vit_h_14
from sewar.full_ref import uqi

from utils import (
    _as_uint8,
    _to_image_array,
    _to_uint8_grayscale,
    _to_tensor_rgb01,
    _tensor_to_float,
    is_reference_file,
    list_comparison_folders,
    list_image_files,
    make_results_df,
)

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

ImageLike = Union[str, Path, np.ndarray, Image.Image]

METRICS_LIST = [
    "MAE",
    "MSE",
    "NRMSE",
    "SSIM",
    "NCC",
    "NMI",
    "PSNR",
    "LPIPS",
    "CSE",
    "DISTS",
    "DSS",
    "FSIM",
    "GMSD",
    "HaarPSI",
    "IW-SSIM",
    "MDSI",
    "MS-SSIM",
    "VIFp",
    "VSI",
    "SR-SIM",
    "UQI"
]

def list_metrics() -> List[str]:
    return METRICS_LIST.copy()


## see the link for more: https://xcdskd.readthedocs.io/en/latest/cross_correlation/cross_correlation_coefficient.html
def ncc_(image1: np.ndarray, image2: np.ndarray) -> float:
    a = image1.astype(np.float64, copy=False).ravel()
    b = image2.astype(np.float64, copy=False).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(a * b) / denom)


# the same as sklearn.metrics.mean_absolute_error
def mean_absolute_error(image1: np.ndarray, image2: np.ndarray) -> float:
    return float(np.mean(np.abs(image2 - image1)))

## please see: https://onyekaokonji.medium.com/cosine-similarity-measuring-similarity-between-multiple-images-f289aaf40c2b
class cosineSimilarity:
    """Compute cosine similarity from embeddings."""

    def __init__(self, image_path_1, image_path_2, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_path_1 = image_path_1
        self.image_path_2 = image_path_2

    def model(self):
        wt = ViT_H_14_Weights.DEFAULT
        model = vit_h_14(weights=wt)
        model.heads = nn.Sequential(*list(model.heads.children())[:-1])
        model = model.to(self.device)
        model.eval()
        return model

    def process_test_image(self, image_arr):
        img = Image.fromarray(np.uint8(image_arr))
        if img.mode != "RGB":
            img = img.convert("RGB")
        transformations = tr.Compose(
            [
                tr.ToTensor(),
                tr.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                tr.Resize((518, 518)),
            ]
        )
        img = transformations(img).float()
        img = img.unsqueeze_(0)
        return img.to(self.device)

    def get_embeddings(self):
        img1 = self.process_test_image(self.image_path_1)
        img2 = self.process_test_image(self.image_path_2)
        model = self.model()
        with torch.no_grad():
            emb_one = model(img1).detach().cpu()
            emb_two = model(img2).detach().cpu()
        return emb_one, emb_two

    def compute_scores(self):
        emb_one, emb_two = self.get_embeddings()
        scores = torch.nn.functional.cosine_similarity(emb_one, emb_two)
        return scores.detach().cpu().numpy().tolist()


def _compare_tensor_metric(metric: str, x: torch.Tensor, y: torch.Tensor) -> float:
    device = x.device

    if metric == "DISTS":
        return _tensor_to_float(piq.DISTS(reduction="none")(x, y))
    if metric == "DSS":
        return _tensor_to_float(piq.dss(x, y, data_range=1.0, reduction="none"))
    if metric == "FSIM":
        return _tensor_to_float(piq.fsim(x, y, data_range=1.0, reduction="none"))
    if metric == "GMSD":
        return _tensor_to_float(piq.gmsd(x, y, data_range=1.0, reduction="none"))
    if metric == "HaarPSI":
        return _tensor_to_float(piq.haarpsi(x, y, data_range=1.0, reduction="none"))
    if metric == "IW-SSIM":
        return _tensor_to_float(piq.information_weighted_ssim(x, y, data_range=1.0))
    if metric == "MDSI":
        return _tensor_to_float(piq.mdsi(x, y, data_range=1.0, reduction="none"))
    if metric == "MS-SSIM":
        return _tensor_to_float(piq.multi_scale_ssim(x, y, data_range=1.0))
    if metric == "VIFp":
        return _tensor_to_float(piq.vif_p(x, y, data_range=1.0))
    if metric == "VSI":
        return _tensor_to_float(piq.vsi(x, y, data_range=1.0))
    if metric == "SR-SIM":
        return _tensor_to_float(piq.srsim(x, y, data_range=1.0))

    raise KeyError(metric)


def compute_similarity(candidate_img: ImageLike, reference_img: ImageLike, metric_name: str) -> float:
    metric = str(metric_name).strip()

    reference = _to_uint8_grayscale(reference_img)
    candidate = _to_uint8_grayscale(candidate_img)

    reference_f = reference.astype(np.float32) / 255.0
    candidate_f = candidate.astype(np.float32) / 255.0

    if metric == "MAE":
        return float(mean_absolute_error(reference, candidate))
    if metric == "MSE":
        return float(mean_squared_error(reference, candidate))
    if metric == "NRMSE":
        return float(normalized_root_mse(reference, candidate))
    if metric == "SSIM":
        return float(structural_similarity(reference, candidate, data_range=255))
    if metric == "NCC":
        return float(ncc_(reference, candidate))
    if metric == "NMI":
        return float(normalized_mutual_information(reference, candidate))
    if metric == "PSNR":
        return float(peak_signal_noise_ratio(reference, candidate, data_range=255))
    ## see the link for more: https://github.com/richzhang/PerceptualSimilarity
    if metric == "LPIPS":
        tensor_ref = torch.from_numpy(np.repeat(reference_f[None, ...], 3, axis=0)).unsqueeze(0)
        tensor_cand = torch.from_numpy(np.repeat(candidate_f[None, ...], 3, axis=0)).unsqueeze(0)
        tensor_ref = tensor_ref * 2.0 - 1.0
        tensor_cand = tensor_cand * 2.0 - 1.0
        loss_fn_alex = lpips.LPIPS(net="alex")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        loss_fn_alex = loss_fn_alex.to(device)
        with torch.no_grad():
            value = loss_fn_alex(tensor_ref.to(device), tensor_cand.to(device))
        return _tensor_to_float(value)
    if metric == "CSE":
        return float(cosineSimilarity(reference, candidate).compute_scores()[0])
    if metric == "UQI":
        return float(uqi(reference, candidate))

    x = torch.from_numpy(np.repeat(reference_f[None, ...], 3, axis=0)).unsqueeze(0)
    y = torch.from_numpy(np.repeat(candidate_f[None, ...], 3, axis=0)).unsqueeze(0)
    if torch.cuda.is_available():
        x = x.cuda()
        y = y.cuda()

    if metric in {
        "DISTS",
        "DSS",
        "FSIM",
        "GMSD",
        "HaarPSI",
        "IW-SSIM",
        "MDSI",
        "MS-SSIM",
        "VIFp",
        "VSI",
        "SR-SIM",
    }:
        return _compare_tensor_metric(metric, x, y)

    raise KeyError(f"Unknown metric: {metric}")


def compare_single(
    candidate_img: ImageLike,
    reference_img: ImageLike,
    metrics: Sequence[str],
    candidate_name: str = "candidate",
    reference_name: str = "reference",
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"candidate": candidate_name, "reference": reference_name}
    for metric in metrics:
        raw = compute_similarity(candidate_img, reference_img, metric)
        row[f"{metric}"] = float(raw)
    return row


def compare_batch(
    root_folder: Union[str, Path],
    metrics: Sequence[str],
    recursive: bool = True,
    delimiter: str = "_",
    ref_identifier: str = "ref",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    messages: List[Tuple[str, str]] = []
    rows: List[Dict[str, Any]] = []

    # First pass: collect everything so we can compute a real total for progress.
    folder_data = []
    total_files = 0

    for folder in list_comparison_folders(root_folder, recursive=recursive):
        images = list(dict.fromkeys(list_image_files(folder, recursive=False)))
        if not images:
            continue

        refs = [f for f in images if is_reference_file(f, delimiter, ref_identifier)]
        refs = list(dict.fromkeys(refs))
        candidates = [f for f in images if f not in refs]
        candidates = list(dict.fromkeys(candidates))

        folder_data.append((folder, refs, candidates))
        if refs:
            total_files += len(candidates) * len(refs)

    done_files = 0

    for folder, refs, candidates in folder_data:
        if not refs:
            messages.append(("warning", f"No reference image found in folder {folder}"))
            continue

        if len(refs) > 1:
            messages.append(
                ("warning", f"Multiple reference images in {folder}; comparing all candidates to all references.")
            )

        # Load references once per folder.
        ref_images = {}
        for ref_path in refs:
            try:
                ref_images[ref_path] = _to_uint8_grayscale(ref_path)
                messages.append(("info", f"Loaded reference image: {ref_path.name}"))
            except Exception as exc:
                messages.append(("error", f"Failed to read reference image {ref_path.name} in {folder}: {exc}"))

        # Compare each candidate against all valid references.
        for cand_path in candidates:
            try:
                cand_img = _to_uint8_grayscale(cand_path)
                messages.append(("info", f"Loaded candidate image: {cand_path.name}"))
            except Exception as exc:
                messages.append(("error", f"Failed to read candidate image {cand_path.name} in {folder}: {exc}"))
                continue

            for ref_path, ref_img in ref_images.items():
                try:
                    if cand_path.resolve() == ref_path.resolve():
                        continue

                    row = compare_single(
                        cand_img,
                        ref_img,
                        metrics,
                        candidate_name=str(cand_path),
                        reference_name=str(ref_path),
                    )
                    rows.append(row)

                except Exception as exc:
                    messages.append(("error", f"Error comparing {cand_path.name} to {ref_path.name}: {exc}"))

                done_files += 1
                if progress_callback is not None and total_files > 0:
                    progress_callback(done_files, total_files, f"{cand_path.name} vs {ref_path.name}")

    return make_results_df(rows), messages