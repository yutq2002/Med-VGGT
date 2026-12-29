"""Fast inference for the uncropped 1.5 mm CT plans staged for Lung2w."""
from __future__ import annotations

import numpy as np

from .predict import NORMAL_TASKS, Segmenter


def _full_bbox(data: np.ndarray) -> bool:
    # A foreground voxel on each outer face is necessary and sufficient for
    # the default nonzero bounding box to span the complete volume. Filling
    # enclosed holes cannot add voxels to an entirely empty external face.
    if data.ndim != 4 or data.shape[0] != 1 or data.dtype != np.float32:
        return False
    image = data[0]
    return all(np.any(np.take(image, side, axis=axis))
               for axis in range(3) for side in (0, -1))


def _compatible(predictor, spacing: float) -> bool:
    cfg = predictor.configuration_manager.configuration
    plans = predictor.plans_manager.plans
    return (
        len(predictor.list_of_parameters) == 1
        and not predictor.label_manager.has_regions
        and plans.get("transpose_forward") == [0, 1, 2]
        and plans.get("transpose_backward") == [0, 1, 2]
        and cfg.get("preprocessor_name") == "DefaultPreprocessor"
        and cfg.get("normalization_schemes") == ["CTNormalization"]
        and cfg.get("use_mask_for_norm") == [False]
        and list(cfg.get("spacing", [])) == [spacing] * 3
        and cfg.get("resampling_fn_data") == "resample_data_or_seg_to_shape"
        and cfg.get("resampling_fn_probabilities") == "resample_data_or_seg_to_shape"
        and "0" in predictor.plans_manager.foreground_intensity_properties_per_channel
    )


def _normalized_copy(model, data: np.ndarray) -> np.ndarray:
    # Use nnU-Net's own float32 clip/subtract/divide order. Each trained
    # checkpoint has different statistics; the common HU input stays intact.
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import CTNormalization

    properties = model.plans_manager.foreground_intensity_properties_per_channel["0"]
    return CTNormalization(False, properties).run(data.copy(order="C"))


class AcceleratedSegmenter(Segmenter):
    """Same API, models and sliding windows. Only a byte mask returns from GPU."""

    def _run(self, task_id: int, data: np.ndarray, spacing: float) -> np.ndarray:
        import torch

        model, lut = self._models[task_id]
        if (task_id not in NORMAL_TASKS or self.fast or spacing != 1.5
                or not _compatible(model, spacing) or not _full_bbox(data)):
            return super()._run(task_id, data, spacing)

        # Segmenter initializes a single fold and retains the network's own
        # state_dict tensors. There is no fold reload/average or inverse resize.
        with torch.inference_mode():
            image = torch.from_numpy(_normalized_copy(model, data))
            logits = model.predict_sliding_window_return_logits(image)
            if tuple(logits.shape) != (len(lut), *data.shape[1:]):
                raise ValueError(f"Dataset{task_id}: unexpected logits shape {tuple(logits.shape)}")
            # nnU-Net's non-region path uses NumPy argmax. torch.argmax uses
            # the same first-maximum tie rule and works on the resident device.
            labels = torch.argmax(logits, dim=0).to(dtype=torch.uint8).cpu().numpy()
        return lut[labels]
