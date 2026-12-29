"""Resident, offline TotalSegmentator v2 inference on one worker device.

Use one Segmenter per process, after selecting CUDA_VISIBLE_DEVICES. The Python
nnU-Net single-volume API replaces the temporary NIfTI files and repeated
checkpoint initialization in TotalSegmentator 2.8.0's nnUNet_predict_image.
"""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import nibabel as nib
import numpy as np
from scipy import ndimage
from totalsegmentator.alignment import undo_canonical
from totalsegmentator.map_to_binary import (
    class_map, class_map_5_parts, map_taskid_to_partname_ct,
)
from totalsegmentator.resampling import change_spacing

NORMAL_TASKS = (291, 292, 293, 294, 295, 299)
FAST_TASKS = (297, 300)
# nnUNetPredictor changes process-level torch thread settings during inference.
_INFERENCE_LOCK = Lock()


def _checkpoint_folder(root: Path, task_id: int) -> Path:
    matches = list(root.glob(f"Dataset{task_id}_*/*__3d_fullres/fold_0/checkpoint_final.pth"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one staged Dataset{task_id} fold_0 checkpoint under {root}, "
            f"got {len(matches)}. Automatic downloads are disabled."
        )
    folder = matches[0].parents[1]
    for name in ("plans.json", "dataset.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    return folder


def _label_lut(task_id: int) -> np.ndarray:
    if task_id in (299, 300):
        return np.arange(3, dtype=np.uint8)
    if task_id == 297:
        return np.arange(118, dtype=np.uint8)
    part = class_map_5_parts[map_taskid_to_partname_ct[task_id]]
    dest = {name: j for j, name in class_map["total"].items()}
    return np.array([0] + [dest[part[i]] for i in range(1, len(part) + 1)], dtype=np.uint8)


def _clean_body(mask: np.ndarray, spacing: float) -> np.ndarray:
    """Same components as TS 2.8: largest trunk, extremities over 50 cm³."""
    out = np.zeros_like(mask, dtype=np.uint8)
    for label in (1, 2):
        blobs, n = ndimage.label(mask == label)
        if n:
            sizes = np.bincount(blobs.ravel())
            if label == 1:
                out[blobs == (sizes[1:].argmax() + 1)] = 1
            else:
                keep = sizes * spacing**3 > 50000.0
                keep[0] = False
                out[keep[blobs]] = 2
        del blobs
    return out


def _model_input(canonical: nib.Nifti1Image, spacing: float) -> np.ndarray:
    volume = change_spacing(canonical, spacing, order=3, dtype=np.int32, nr_cpus=1)
    # The official NibabelIOWithReorient / SimpleITKIO convention is C, Z, Y, X.
    return np.ascontiguousarray(np.asarray(volume.dataobj).transpose(2, 1, 0)[None], dtype=np.float32)


def _restore(mask: np.ndarray, source: nib.Nifti1Image, canonical: nib.Nifti1Image) -> nib.Nifti1Image:
    # TS uses nearest interpolation with target_shape and force_affine. Use
    # the exact same zoom but no intermediate NIfTI I/O or float64 labels.
    data = mask.transpose(2, 1, 0)
    if data.shape != canonical.shape:
        data = ndimage.zoom(data, np.divide(canonical.shape, data.shape), order=0, mode="nearest")
    restored = undo_canonical(nib.Nifti1Image(data, canonical.affine), source)
    if restored.shape != source.shape or not np.allclose(restored.affine, source.affine, atol=1e-4, rtol=0):
        raise ValueError("Restored segmentation does not match the CT grid")
    header = source.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    return nib.Nifti1Image(np.ascontiguousarray(restored.dataobj), source.affine.copy(), header)


class Segmenter:
    """Load pre-staged TotalSegmentator models once. Never fetch a checkpoint."""

    def __init__(self, device="gpu:0", fast=False):
        import torch
        from totalsegmentator.config import get_weights_dir, setup_nnunet

        if device == "gpu":
            device = "gpu:0"
        self.device = torch.device(str(device).replace("gpu:", "cuda:"))
        if self.device.type == "cuda":
            if not torch.cuda.is_available() or (self.device.index or 0) >= torch.cuda.device_count():
                raise RuntimeError(f"No accessible device {device}. Check CUDA_VISIBLE_DEVICES.")
        elif self.device.type != "cpu":
            raise ValueError("Use cpu, gpu:N or cuda:N")
        self.fast = bool(fast)
        self.task_ids = FAST_TASKS if self.fast else NORMAL_TASKS
        self.total_spacing_mm, self.body_spacing_mm = (3., 6.) if self.fast else (1.5, 1.5)
        self._pid = os.getpid()
        self._models = {}
        root = get_weights_dir()
        folders = {i: _checkpoint_folder(root, i) for i in self.task_ids}
        setup_nnunet()
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        with _INFERENCE_LOCK:
            for task_id, folder in folders.items():
                is_body = task_id in (299, 300)
                step = 0.5 if is_body or self.fast else 0.8
                predictor = nnUNetPredictor(
                    tile_step_size=step, use_gaussian=True, use_mirroring=False,
                    perform_everything_on_device=self.device.type == "cuda",
                    device=self.device, verbose=False, verbose_preprocessing=False,
                    allow_tqdm=False,
                )
                predictor.initialize_from_trained_model_folder(
                    str(folder), use_folds=[0], checkpoint_name="checkpoint_final.pth"
                )
                lut = _label_lut(task_id)
                if predictor.label_manager.num_segmentation_heads != len(lut):
                    raise ValueError(f"Unexpected number of labels in {folder}")
                reader = predictor.plans_manager.plans.get("image_reader_writer")
                if reader not in {"NibabelIO", "NibabelIOWithReorient", "SimpleITKIO"}:
                    raise ValueError(f"Unsupported reader {reader} in {folder}")
                # nnUNet normally reloads CPU checkpoint tensors per case for
                # fold ensembling. Only fold 0 is used here. Keep its state on
                # the network's own device instead of a second host/device copy.
                predictor.network.to(self.device).eval()
                predictor.list_of_parameters = [predictor.network.state_dict()]
                self._models[task_id] = (predictor, lut)

    def _run(self, task_id: int, data: np.ndarray, spacing: float) -> np.ndarray:
        model, lut = self._models[task_id]
        seg = np.asarray(model.predict_single_npy_array(data, {"spacing": [spacing] * 3}))
        if seg.shape != data.shape[1:] or seg.dtype.kind not in "iu" or seg.min() < 0 or seg.max() >= len(lut):
            raise ValueError(f"Unexpected output for Dataset{task_id}: {seg.shape} {seg.dtype}")
        return lut[seg]

    def predict(self, hu_img: nib.Nifti1Image) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
        """Return aligned total (v2, IDs 0–117) and body (0–2) masks for CT in HU."""
        if self._pid != os.getpid():
            raise RuntimeError("Initialize Segmenter inside the inference worker, after process creation.")
        with _INFERENCE_LOCK:
            return self._predict(hu_img)

    def _predict(self, hu_img):
        hu = np.asarray(hu_img.dataobj)
        if hu.ndim != 3 or not np.isfinite([hu.min(), hu.max()]).all():
            raise ValueError("Expected a finite 3D CT in HU")
        if hu.min() >= 0 and hu.max() <= 1:
            raise ValueError("Normalized input detected. Segment the pre-normalization HU image.")
        # New header + separate data avoid mutating the caller's cache and affine.
        canonical = nib.as_closest_canonical(nib.Nifti1Image(hu.astype(np.float64), hu_img.affine.copy()))
        inp = _model_input(canonical, self.total_spacing_mm)
        total = np.zeros(inp.shape[1:], dtype=np.uint8)
        for task_id in self.task_ids[:-1]:
            pred = self._run(task_id, inp, self.total_spacing_mm)
            # TS combines the five predictions in order, later foreground wins.
            np.copyto(total, pred, where=pred != 0)
            del pred
        if self.body_spacing_mm != self.total_spacing_mm:
            inp = _model_input(canonical, self.body_spacing_mm)
        body = _clean_body(self._run(self.task_ids[-1], inp, self.body_spacing_mm), self.body_spacing_mm)
        if not total.any() or not (body == 1).any():
            raise ValueError("Empty TotalSegmentator total or trunk output")
        return _restore(total, hu_img, canonical), _restore(body, hu_img, canonical)
