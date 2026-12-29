"""Read-back-verified NIfTI pairs, with sharded JSON metadata as commit index."""

from .config import (
    DATA,
    RUN,
    WEIGHTS,
    INCOMING,
    INDEX,
    now,
    log,
    atomic_json,
    digest,
    ensure,
    syncdir,
)
import json
import os
import re
import threading
from functools import lru_cache
from importlib.metadata import version

import nibabel as nib
import numpy as np
from .transform import LABELS, TARGET_SHAPE

WRITE_LOCK = threading.Lock()
TYPES = {"volume": np.dtype("float32"), "seg": np.dtype("uint8")}


def casepaths(pid, stage=False):
    ensure(re.fullmatch("[0-9]{6}", pid), "Bad identifier")
    d = RUN / "tmp" if stage else DATA / pid[:3]
    return {key: d / (pid + "_" + key + ".nii.gz") for key in TYPES}


def shard(pid):
    return DATA / pid[:3] / "metadata.json"


@lru_cache(maxsize=1)
def version_record():
    return {
        "software": "TotalSegmentator",
        "version": version("TotalSegmentator"),
        "nnunetv2_version": version("nnunetv2"),
        "tasks": ["total", "body"],
        "model_spacing_mm": 1.5,
        "datasets": [291, 292, 293, 294, 295, 299],
        "weights_manifest_sha256": digest(WEIGHTS / "weights.json"),
    }


def stage(r, hu, v, s, meta):
    pid = r["PatientID"]
    files = casepaths(pid, True)
    ensure(
        meta["source_series_uid"] == r["SeriesInstanceUID"]
        and meta["source_patient_id"] == pid,
        "source mismatch",
    )
    ensure(
        meta["md5_verified_slices"] == int(r["instanceCount"]),
        "incomplete MD5 verification",
    )
    ensure(
        v.dtype == np.float32
        and s.dtype == np.uint8
        and v.shape == s.shape == TARGET_SHAPE,
        "unexpected output arrays",
    )
    ensure(
        np.isfinite(v).all() and 0.0 <= v.min() and v.max() <= 1 and s.max() <= 3,
        "output range",
    )
    ensure(
        np.array_equal(
            v, (np.clip(np.asanyarray(hu.dataobj), -1000.0, 2000.0) + 1000.0) / 3000.0
        ),
        "normalization mismatch",
    )
    ensure(
        not meta["missing_organs"],
        "missing requested class: " + str(meta["missing_organs"]),
    )
    ensure(meta["body_method"] == "TotalSegmentator-body", "body inference required")
    meta.update(
        {
            "format_version": "Lung2w-2",
            "patient_id": pid,
            "split": r["split"],
            "source": "NLST",
            "source_doi": r["source_DOI"],
            "license": r["license_short_name"],
            "model": version_record(),
            "source_manufacturer": r["Manufacturer"],
            "source_model": r["ManufacturerModelName"],
            "kernel": r["kernel"],
            "kvp": r["KVP"],
            "original_spacing_mm": meta["source_spacing_mm"],
            "shape_xyz": list(TARGET_SHAPE),
            "axis_order": ["x", "y", "z"],
            "axis_directions": list(nib.aff2axcodes(hu.affine)),
            "spacing_mm": nib.affines.voxel_sizes(hu.affine).tolist(),
            "affine_ras_mm": hu.affine.tolist(),
            "world_coordinates": "RAS+",
            "units": {
                "space": "mm",
                "volume": "dimensionless [0,1]",
                "seg": "class ID",
            },
            "channel_axis": None,
            "angle_axis": None,
            "prepared_at": now(),
        }
    )
    embedded = {
        k: meta[k]
        for k in (
            "format_version",
            "patient_id",
            "source_series_uid",
            "source_spacing_mm",
            "source_affine_ras_mm",
            "source_shape_xyz",
            "shape_xyz",
            "axis_order",
            "spacing_mm",
            "units",
            "normalization",
            "labels",
        )
    }
    fileinfo = {}
    for key, data in [("volume", v), ("seg", s)]:
        path = files[key]
        tmp = path.with_name("." + path.stem + ".partial.nii.gz")
        ensure(not path.is_symlink() and not tmp.is_symlink(), "invalid staging file")
        im = nib.Nifti1Image(data, hu.affine, dtype=data.dtype)
        im.header.set_xyzt_units("mm")
        im.set_qform(hu.affine, code=1)
        im.set_sform(hu.affine, code=1)
        im.header.set_slope_inter(1, 0)
        im.header["cal_min"] = 0
        im.header["cal_max"] = 3 if key == "seg" else 1
        if key == "seg":
            im.header.set_intent("label")
        im.header.extensions.append(
            nib.nifti1.Nifti1Extension(
                6, json.dumps({**embedded, "role": key}, separators=(",", ":")).encode()
            )
        )
        nib.save(im, str(tmp))
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fileinfo[key] = {
            "file": path.name,
            "dtype": str(data.dtype),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
    syncdir(RUN / "tmp")
    meta["files"] = fileinfo
    return files, meta


def validate_pair(files, meta, v=None, s=None, hashes=True):
    pid = meta["patient_id"]
    points = np.asarray(
        [[i, j, k] for i in (-0.5, 255.5) for j in (-0.5, 255.5) for k in (-0.5, 255.5)]
    )
    ix = (points + 0.5) * (np.array(meta["source_shape_xyz"]) / 256.0) - 0.5
    ref = nib.affines.apply_affine(np.array(meta["source_affine_ras_mm"]), ix)
    for key, expected in [("volume", v), ("seg", s)]:
        file = files[key]
        entry = meta["files"][key]
        ensure(
            file.is_file()
            and not file.is_symlink()
            and file.stat().st_size == entry["bytes"],
            "file size",
        )
        if hashes:
            ensure(digest(file) == entry["sha256"], "file digest")
        im = nib.load(str(file))
        ensure(
            im.shape == TARGET_SHAPE and im.get_data_dtype() == TYPES[key],
            "shape/dtype",
        )
        ensure(
            im.header.get_xyzt_units()[0] == "mm"
            and list(nib.aff2axcodes(im.affine))
            == meta["axis_directions"]
            == ["L", "P", "S"],
            "units/orientation",
        )
        ensure(
            np.allclose(im.affine, meta["affine_ras_mm"], rtol=0, atol=1e-4), "affine"
        )
        ensure(
            np.allclose(im.header.get_zooms(), meta["spacing_mm"], rtol=0, atol=1e-6),
            "spacing",
        )
        for mat in (im.get_qform(), im.get_sform()):
            ensure(
                np.max(np.abs(nib.affines.apply_affine(mat, points) - ref)) < 0.001,
                "corner mismatch",
            )
        tag = json.loads(im.header.extensions[0].get_content())
        ensure(
            tag["patient_id"] == pid
            and tag["source_spacing_mm"] == meta["source_spacing_mm"]
            and tag["role"] == key
            and tag["labels"] == LABELS,
            "embedded provenance",
        )
        raw = np.asanyarray(im.dataobj)
        ensure(raw.dtype == TYPES[key], "unexpected value scaling")
        if expected is not None:
            ensure(np.array_equal(raw, expected), "numeric readback mismatch")
        if key == "volume":
            ensure(
                np.isfinite(raw).all() and 0 <= raw.min() < raw.max() <= 1, "volume QC"
            )
        else:
            counts = np.bincount(raw.ravel(), minlength=4)
            ensure(
                len(counts) == 4
                and all(
                    int(n) == meta["label_counts"][str(i)] for i, n in enumerate(counts)
                ),
                "label counts",
            )
        del raw, im
    return True


def initialize():
    ensure(DATA.is_dir() and not DATA.is_symlink(), "unexpected output root")
    (RUN / "pending").mkdir(exist_ok=True)
    doc = {
        "name": "Lung2w",
        "schema": "Lung2w-2",
        "source_collection": "NLST",
        "source_doi": "10.7937/TCIA.HMQ8-J677",
        "license": "CC BY 4.0",
        "source_manifest_sha256": digest(INDEX),
        "expected_subjects": 20000,
        "metadata_path": "<first 3 digits of NLST ID>/metadata.json",
        "files": ["<PatientID>_volume.nii.gz", "<PatientID>_seg.nii.gz"],
        "shape_xyz": [256, 256, 256],
        "axis_directions": "LPS",
        "world_coordinates": "NIfTI RAS+ mm",
        "volume_dtype": "float32",
        "seg_dtype": "uint8",
        "labels": LABELS,
        "volume_normalization": "(clip(HU,-1000,2000)+1000)/3000",
        "note": "0 background and nonpulmonary air; 1 osseous skeleton; 2 lungs; 3 remaining tissue including heart, muscle, fat and costal cartilage. Model-generated labels.",
        "model": version_record(),
        "weights": json.loads((WEIGHTS / "weights.json").read_text()),
    }
    index = DATA / "metadata.json"
    if index.exists():
        ensure(
            not index.is_symlink() and json.loads(index.read_text()) == doc,
            "Unexpected output configuration",
        )
    else:
        ensure(
            not any(DATA.iterdir()),
            "Output directory is not empty and has no Lung2w index",
        )
        atomic_json(index, doc)
        syncdir(DATA)
    return doc


def same_record(meta, row):
    pid = row["PatientID"]
    return (
        meta.get("format_version") == "Lung2w-2"
        and meta.get("labels") == LABELS
        and meta.get("patient_id") == pid
        and meta.get("source_series_uid") == row["SeriesInstanceUID"]
        and meta.get("split") == row["split"]
        and meta.get("source_study_uid") == row["StudyInstanceUID"]
        and meta.get("model") == version_record()
    )


def checked_meta(row, meta, full=False):
    pid = row["PatientID"]
    paths = casepaths(pid)
    ensure(same_record(meta, row), "UID or model mismatch " + pid)
    for k, f in paths.items():
        entry = meta["files"][k]
        ensure(
            f.name == entry["file"]
            and not f.is_symlink()
            and f.stat().st_size == entry["bytes"],
            "Unmatched pair " + pid,
        )
    ensure(
        meta["verified"] and meta["md5_verified_slices"] == int(row["instanceCount"]),
        "missing verification",
    )
    if full:
        validate_pair(paths, meta)
    return meta


def clean_zip(row, meta):
    pid = row["PatientID"]
    raw = INCOMING / (pid + ".zip")
    if not raw.exists():
        return
    ensure(
        re.fullmatch("[0-9]{6}", pid) and raw.parent.resolve() == INCOMING.resolve(),
        "unsafe cleanup path",
    )
    ensure(
        raw.is_file()
        and not raw.is_symlink()
        and raw.stat().st_size == meta["zip_bytes"],
        "unexpected archive",
    )
    ensure(digest(raw) == meta["source_zip_sha256"], "source archive changed")
    raw.unlink()
    syncdir(INCOMING)


def commit(row, meta, vol=None, seg=None):
    """Only the verified shared JSON is a commit. Retries may resume partial links."""
    pid = row["PatientID"]
    ensure(same_record(meta, row), "Mismatched commit")
    paths = casepaths(pid)
    staged = casepaths(pid, True)
    meta_file = shard(pid)
    journal = RUN / "pending" / (pid + ".json")
    raw = INCOMING / (pid + ".zip")
    meta_file.parent.mkdir(exist_ok=True)
    syncdir(DATA)
    ensure(
        not meta_file.parent.is_symlink() and not meta_file.is_symlink(), "unsafe shard"
    )
    if not journal.exists():
        ensure(
            not any(f.exists() for f in paths.values()),
            "will not replace existing output " + pid,
        )
        ensure(
            raw.is_file()
            and not raw.is_symlink()
            and raw.stat().st_size == meta["zip_bytes"],
            "input size changed",
        )
        meta["source_zip_sha256"] = digest(raw)
        meta["verified"] = True
        meta["committed_at"] = now()
        atomic_json(journal, meta)
        syncdir(journal.parent)
    else:
        meta = json.loads(journal.read_text())
        ensure(same_record(meta, row), "pending metadata mismatch")
    for k, target in paths.items():
        if not target.exists():
            os.link(staged[k], target)
        ensure(
            not target.is_symlink()
            and (not staged[k].exists() or os.path.samefile(staged[k], target)),
            "inconsistent partial link",
        )
    # Verify *at the requested destination*, not just the staged files.
    validate_pair(paths, meta, vol, seg)
    syncdir(meta_file.parent)
    with WRITE_LOCK:
        store = (
            json.loads(meta_file.read_bytes())
            if meta_file.exists()
            else {"schema": "Lung2w-2", "cases": {}}
        )
        ensure(store["schema"] == "Lung2w-2", "shard schema mismatch")
        if pid in store["cases"]:
            ensure(store["cases"][pid] == meta, "different case already committed")
        else:
            store["cases"][pid] = meta
            atomic_json(meta_file, store)
            syncdir(meta_file.parent)
        back = json.loads(meta_file.read_bytes())["cases"][pid]
        ensure(meta == back, "metadata readback mismatch")
        checked_meta(row, back)
    # Release only matching hardlinks created by this job; leave the committed pair intact.
    for k, src in staged.items():
        if src.exists():
            ensure(os.path.samefile(src, paths[k]), "unsafe staged cleanup")
            src.unlink()
    retire_old_pair(row, meta)
    clean_zip(row, meta)
    journal.unlink()
    syncdir(journal.parent)
    return meta


def recover(rows):
    table = {r["PatientID"]: r for r in rows}
    for p in sorted((RUN / "pending").glob("*.json")):
        row = table[p.stem]
        result = commit(row, json.loads(p.read_text()))
        log("RECOVERED", result["patient_id"])
    ready = {}
    for meta_file in sorted(DATA.glob("[0-9][0-9][0-9]/metadata.json")):
        ensure(
            not meta_file.is_symlink() and not meta_file.parent.is_symlink(),
            "unsafe shared metadata path",
        )
        for pid, record in json.loads(meta_file.read_bytes())["cases"].items():
            ensure(
                meta_file == shard(pid) and pid in table and pid not in ready,
                "unrecognized entry " + pid,
            )
            checked_meta(table[pid], record)
            ready[pid] = record
    return ready


@lru_cache(maxsize=1)
def migration():
    f = RUN / "v1_log" / "migration.json"
    return json.loads(f.read_bytes()) if f.exists() else {}


def retire_old_pair(row, meta):
    pid = row["PatientID"]
    if pid not in migration():
        return
    d = RUN / "v1_log" / "previous_outputs" / pid[:3]
    ensure(not d.is_symlink(), "unexpected migration folder")
    entry = migration()[pid]
    ensure(entry["uid"] == meta["source_series_uid"], "wrong old series")
    paths = {k: d / (pid + "_" + k + ".nii.gz") for k in TYPES}
    for k, f in paths.items():
        if f.exists():
            ensure(
                not f.is_symlink() and digest(f) == entry["files"][k]["sha256"],
                "old pair changed",
            )
    # Reprocessed from the same verified ZIP. Changing label definitions
    # must not affect the saved normalized CT or its physical grid.
    if paths["volume"].exists():
        a = nib.load(paths["volume"])
        b = nib.load(casepaths(pid)["volume"])
        ensure(
            np.array_equal(a.affine, b.affine)
            and np.array_equal(np.asanyarray(a.dataobj), np.asanyarray(b.dataobj)),
            "migration changed volume",
        )
    for f in paths.values():
        if f.exists():
            f.unlink()
    syncdir(d)
