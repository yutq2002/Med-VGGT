"""Physical FOV-preserving CT preparation and three-class Lung2w label fusion."""

from __future__ import annotations

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

TARGET_SHAPE = (256, 256, 256)
HU_MIN, HU_MAX = -1000.0, 2000.0
AIR_THRESHOLD_HU = -500.0
LABELS = {
    "0": "background_and_extrapulmonary_air",
    "1": "skeleton",
    "2": "lungs",
    "3": "soft_tissue",
}
# TotalSegmentator v2: skeletal structures across the whole CT field.
# 25 sacrum, 26-50 vertebrae, 69-78 paired limb/girdle bones,
# 91 skull, 92-115 individual ribs, 116 sternum. 117 costal cartilage
# is not ossified bone and belongs with the remaining soft tissues.
TOTAL_IDS = {
    1: (*range(25, 51), *range(69, 79), *range(91, 117)),
    2: (10, 11, 12, 13, 14),
}
_LUT = np.zeros(118, dtype=np.uint8)
for _dst, _src in TOTAL_IDS.items():
    _LUT[list(_src)] = _dst


def _check_image(image: nib.Nifti1Image, name: str) -> None:
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f"{name}: need a 3-D volume, received {image.shape}")
    a = np.asarray(image.affine, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
    ):
        raise ValueError(f"{name}: invalid affine")
    spacing = np.linalg.norm(a[:3, :3], axis=0)
    if (spacing <= 0).any():
        raise ValueError(f"{name}: invalid voxel sizes")
    directions = a[:3, :3] / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError(f"{name}: nonorthogonal voxel axes")
    units = image.header.get_xyzt_units()[0]
    if units not in ("mm", "unknown"):
        raise ValueError(f"{name}: expected millimetres, found {units}")


def _ct(image: nib.Nifti1Image) -> np.ndarray:
    a = np.asanyarray(image.dataobj)
    if a.dtype.kind not in "iuf" or not np.isfinite([a.min(), a.max()]).all():
        raise ValueError("CT: expected finite real HU values")
    return a


def resample_ct(native: nib.Nifti1Image, source_meta: dict) -> nib.Nifti1Image:
    """Resample HU linearly in xyz, retaining voxel-edge FOV. Append provenance."""
    _check_image(native, "native CT")
    src = _ct(native)
    # Never modify a shared array or DICOM reader buffer.
    hu = np.array(src, dtype=np.float32, copy=True, order="K")
    pads = source_meta.get("source_padding_hu", [])
    if pads is None:
        pads = []
    marked = 0
    ranges = source_meta.get("source_padding_hu_ranges", [])
    if len(np.atleast_1d(pads)) or ranges:
        mask = np.zeros(
            hu.shape, dtype=bool, order="F" if hu.flags.f_contiguous else "C"
        )
        for padding in np.unique(np.atleast_1d(pads).astype(float)):
            if not np.isfinite(padding):
                raise ValueError("Nonfinite source padding HU")
            mask |= hu == padding
        for bounds in ranges:
            low, high = sorted(map(float, bounds))
            if not np.isfinite([low, high]).all():
                raise ValueError("Nonfinite source padding range")
            mask |= (hu >= low) & (hu <= high)
        marked = int(np.count_nonzero(mask))
        hu[mask] = HU_MIN
        del mask
    # NLST scanners can use -2048 or -3024 HU outside the acquisition circle
    # without consistently declaring a DICOM PixelPaddingValue.
    undeclared = hu < -1024.0
    below = int(np.count_nonzero(undeclared))
    hu[undeclared] = HU_MIN
    del undeclared

    old_shape = np.asarray(native.shape, dtype=float)
    ratio = old_shape / np.asarray(TARGET_SHAPE, dtype=float)
    # For voxel centres, input index = (output index + 0.5) * ratio - 0.5.
    transform = np.diag([*ratio, 1.0])
    transform[:3, 3] = (ratio - 1.0) / 2.0
    affine = np.asarray(native.affine) @ transform
    vox = ndi.zoom(
        hu,
        1.0 / ratio,
        order=1,
        mode="nearest",
        grid_mode=True,
        prefilter=False,
        output=np.float32,
    )
    if vox.shape != TARGET_SHAPE or not np.isfinite([vox.min(), vox.max()]).all():
        raise ValueError(f"Bad resampled CT: {vox.shape}")
    img = nib.Nifti1Image(vox, affine)
    img.header.set_xyzt_units("mm")
    img.header.set_slope_inter(1, 0)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    # Respect the scanner's original coordinate frame and field of view.
    old_corners = np.array([[-0.5, -0.5, -0.5], old_shape - 0.5])
    new_corners = np.array([[-0.5, -0.5, -0.5], np.asarray(TARGET_SHAPE) - 0.5])
    corner_error = abs(
        nib.affines.apply_affine(native.affine, old_corners)
        - nib.affines.apply_affine(img.affine, new_corners)
    ).max()
    if corner_error > 0.001:
        raise ValueError(f"Voxel edges shifted by {corner_error:g} mm")
    source_meta["resampling"] = {
        "interpolation": "trilinear_voxel_edges_nearest_boundary",
        "shape_xyz": list(TARGET_SHAPE),
        "spacing_mm": nib.affines.voxel_sizes(img.affine).tolist(),
        "affine_ras_mm": img.affine.tolist(),
        "axis_directions": list(nib.aff2axcodes(img.affine)),
        "max_corner_error_mm": float(corner_error),
        "declared_padding_voxels": marked,
        "other_below_minus1024_voxels": below,
        "padding_fill_hu": HU_MIN,
    }
    return img


def _mask(image, reference, name, maximum):
    _check_image(image, name)
    if image.shape != reference.shape or not np.allclose(
        image.affine, reference.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f"{name}: segmentation grid mismatch")
    data = np.asanyarray(image.dataobj)
    if data.dtype.kind not in "iufb" or not (data.min() >= 0 and data.max() <= maximum):
        raise ValueError(f"{name}: invalid label range (expected 0 to {maximum})")
    labels = data.astype(np.uint8, copy=False)
    if data.dtype.kind == "f" and not np.array_equal(data, labels):
        raise ValueError(f"{name}: fractional mask labels")
    if not labels.any():
        raise ValueError(f"{name}: empty segmentation")
    return labels


def _fallback_body(hu):
    """Coarse axial threshold and component mask for tests without the body model."""
    out = np.zeros(hu.shape, dtype=bool)
    xx, yy = np.ogrid[-2:3, -2:3]
    disk = (xx * xx + yy * yy) <= 4
    for z in range(hu.shape[2]):
        tissue = ndi.binary_opening(hu[:, :, z] > AIR_THRESHOLD_HU, structure=disk)
        cc, count = ndi.label(tissue)
        if count:
            main = int(np.argmax(np.bincount(cc.ravel())[1:])) + 1
            out[:, :, z] = cc == main
    if not out.any():
        raise ValueError("Fallback body mask empty")
    return out


def finalize(
    hu_img: nib.Nifti1Image,
    total_img: nib.Nifti1Image,
    body_img: nib.Nifti1Image | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return xyz normalized float32, semantic uint8 labels, and JSON-ready QC."""
    _check_image(hu_img, "resampled CT")
    if hu_img.shape != TARGET_SHAPE:
        raise ValueError(f"Expected {TARGET_SHAPE}, got {hu_img.shape}")
    hu = _ct(hu_img)
    total = _mask(total_img, hu_img, "total", 117)
    warnings = []
    if body_img is None:
        body = _fallback_body(hu)
        method = "axial_largest_component_fallback"
        warnings.append("no_pretrained_body_mask")
    else:
        body = _mask(body_img, hu_img, "body", 2) > 0
        method = "TotalSegmentator-body"
    # Fill each axial cross section independently. Airways opening through
    # the top/bottom of the scan are still internal to the torso.
    before = int(body.sum())
    for z in range(body.shape[2]):
        body[:, :, z] = ndi.binary_fill_holes(body[:, :, z])
    inside = int(body.sum())
    seg = _LUT[total]
    organ = seg > 0
    outside = int(np.count_nonzero(organ & ~body))
    body |= organ
    other = body & ~organ
    seg[other & (hu > AIR_THRESHOLD_HU)] = 3
    # All remaining voxels (outside body and non-pulmonary gas) are background.
    # Leave lung parenchyma labelled as lung regardless of its HU.
    internal_gas = int(np.count_nonzero(other & (hu <= AIR_THRESHOLD_HU)))
    counts = np.bincount(seg.ravel(), minlength=len(LABELS))
    if not counts[1:3].sum():
        raise ValueError("TotalSegmentator produced no requested organ labels")
    if not counts[3] or not counts[0]:
        raise ValueError("Degenerate body segmentation: missing tissue or background")
    missing = [LABELS[str(k)] for k in TOTAL_IDS if not counts[k]]
    if missing:
        warnings.append("missing_target_organ")
    if outside > 0.01 * counts[1:3].sum():
        warnings.append("over_1pct_of_organ_mask_outside_body")
    if not 0.05 <= body.mean() <= 0.95:
        warnings.append("atypical_body_fraction")
    edge = body[0].any(axis=0) | body[-1].any(axis=0)
    edge |= body[:, 0].any(axis=0) | body[:, -1].any(axis=0)
    if edge.any():
        warnings.append("body_touches_in_plane_edge")
    # Retain the full CT intensities, including background, in the volume.
    volume = np.empty(hu.shape, dtype=np.float32)
    np.clip(hu, HU_MIN, HU_MAX, out=volume)
    volume -= HU_MIN
    volume /= HU_MAX - HU_MIN
    meta = {
        "labels": LABELS.copy(),
        "label_counts": {str(k): int(v) for k, v in enumerate(counts)},
        "normalization": {
            "method": "fixed_global_linear",
            "clip_hu": [HU_MIN, HU_MAX],
            "range": [0.0, 1.0],
            "inverse_clipped_hu": "volume * 3000 - 1000",
        },
        "total_v2_source_ids": {str(k): list(v) for k, v in TOTAL_IDS.items()},
        "air_threshold_hu": AIR_THRESHOLD_HU,
        "air_rule": "outside classes 1 and 2, HU <= threshold is background (0)",
        "nonpulmonary_air_voxels_in_body": internal_gas,
        "bone_rule": "TotalSegmentator v2 named osseous structures. Costal cartilage is soft tissue.",
        "soft_tissue_rule": "body minus skeleton, lungs and nonpulmonary air; includes heart, muscle, adipose, other soft tissue",
        "body_method": method,
        "axial_hole_fill_voxels": inside - before,
        "organ_voxels_outside_body_prediction": outside,
        "slices_touching_in_plane_edge": int(edge.sum()),
        "input_hu_min_max": [float(hu.min()), float(hu.max())],
        "missing_organs": missing,
        "qc_warnings": warnings,
    }
    return volume, seg, meta
