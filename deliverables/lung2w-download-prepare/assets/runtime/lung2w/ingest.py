"""Verified, bounded NLST ingestion. ZIPs are never extracted onto disk."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import requests

from .limits import transfer_slot

ROOT = "https://nlst.cancerimagingarchive.net/nbia-api/services/v1/getImageWithMD5Hash?SeriesInstanceUID="
_LOCK = threading.Lock()
_NEXT_REQUEST = 0.0
_UUID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
_IDC_ENDPOINTS = {
    "gcs": "https://storage.googleapis.com/idc-open-data/",
    "s3": "https://idc-open-data.s3.amazonaws.com/",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _url(row):
    uid = str(row["SeriesInstanceUID"])
    _require(
        0 < len(uid) <= 64 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", uid),
        "Invalid DICOM series UID",
    )
    _require(
        str(row["direct_url"]) == ROOT + uid, "Unexpected NLST endpoint or series UID"
    )
    _require(str(row.get("collection_id", "nlst")) == "nlst", "Unexpected collection")
    return ROOT + uid


def _throttle():
    """Stagger request starts across all fetch threads, including retries."""
    global _NEXT_REQUEST
    while True:
        with _LOCK:
            now = time.monotonic()
            delay = _NEXT_REQUEST - now
            if delay <= 0:
                _NEXT_REQUEST = now + 0.35
                return
        time.sleep(delay)


def _backoff(response, floor):
    global _NEXT_REQUEST
    value = "" if response is None else response.headers.get("Retry-After", "")
    if value.isdigit():
        floor = max(floor, int(value))
    elif value:
        try:
            floor = max(
                floor,
                (
                    parsedate_to_datetime(value) - datetime.now(timezone.utc)
                ).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            pass
    with _LOCK:
        _NEXT_REQUEST = max(_NEXT_REQUEST, time.monotonic() + floor)


def _idc_origin(row, comment, inventory):
    """Bind the IDC object table to this frozen series. Never persist supplied URLs."""
    info = json.loads(comment.decode("utf-8"))
    _require(
        isinstance(info, dict)
        and set(info)
        == {"source", "prefix", "inventory_sha256", "storage", "providers"}
        and info["source"] == "IDC"
        and info["storage"] == "idc-open-data",
        "Invalid IDC archive source",
    )
    prefix = info["prefix"]
    _require(
        isinstance(prefix, str)
        and re.fullmatch(_UUID + "/", prefix)
        and row.get("series_aws_url") == f"s3://idc-open-data/{prefix}*",
        "IDC prefix disagrees with NLST manifest",
    )
    providers = info["providers"]
    _require(
        isinstance(providers, list)
        and providers
        and all(isinstance(p, str) and p in _IDC_ENDPOINTS for p in providers)
        and len(set(providers)) == len(providers),
        "Invalid IDC storage providers",
    )
    checksum = hashlib.sha256(inventory).hexdigest()
    _require(info["inventory_sha256"] == checksum, "IDC inventory SHA-256 mismatch")
    urls = {p: _IDC_ENDPOINTS[p] + prefix for p in providers}
    return {
        "source_repository": "IDC",
        "source_storage": info["storage"],
        "source_prefix": prefix,
        "source_providers": providers,
        "source_provider_urls": urls,
        "source_url": urls[providers[0]],
        "source_nbia_reference": _url(row),
        "source_inventory_sha256": checksum,
        "source_checksum_method": "IDC remote per-object MD5",
    }


@contextmanager
def _verified_slices(row, path, *, provenance=None):
    """Check inventory and compressed member limits before reading any pixels."""
    n = int(row["instanceCount"])
    expected = int(row["FileSize"])
    _require(n >= 2 and expected > 0, "Invalid expected CT size")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = set(archive.namelist())
        _require(
            len(names) == len(members) == n + 1, "Missing or duplicate ZIP members"
        )
        _require("md5hashes.csv" in names, "No official md5hashes.csv")
        _require(
            archive.getinfo("md5hashes.csv").file_size < (n + 1) * 1024,
            "Implausible checksum table",
        )
        inventory = archive.read("md5hashes.csv")
        origin = (
            _idc_origin(row, archive.comment, inventory) if archive.comment else None
        )
        checks = csv.DictReader(
            io.StringIO(inventory.decode("utf-8-sig")), strict=bool(origin)
        )
        _require(
            {"Filename", "MD5Hash"}.issubset(checks.fieldnames or []),
            "Bad checksum header",
        )
        if origin:
            _require(
                checks.fieldnames == ["Filename", "MD5Hash", "Size"],
                "Bad IDC inventory header",
            )
        manifest = []
        try:
            for r in checks:
                k = r["Filename"]
                if origin:
                    _require(
                        None not in r
                        and re.fullmatch(_UUID + r"\.dcm", k or "")
                        and k in names
                        and r["Size"] == str(archive.getinfo(k).file_size),
                        "Invalid IDC object name or size",
                    )
                manifest.append((k, (r["MD5Hash"] or "").strip().lower()))
        except csv.Error as exc:
            raise ValueError("Invalid checksum inventory") from exc
        _require(
            len(manifest) == n
            and {k for k, _ in manifest} == names - {"md5hashes.csv"},
            "Checksum manifest differs from ZIP inventory",
        )
        _require(
            sum(archive.getinfo(k).file_size for k, _ in manifest) == expected,
            "Uncompressed DICOM bytes disagree with NLST manifest",
        )
        # A single-frame CT plus generous room for scanner metadata.
        max_slice = 4 * int(row["Rows"]) * int(row["Columns"]) + 4 * 1024**2
        for k, checksum in manifest:
            _require(
                re.fullmatch("[0-9a-f]{32}", checksum)
                and 0 < archive.getinfo(k).file_size <= max_slice,
                f"Invalid DICOM member or digest: {k!r}",
            )

        def verified():
            for k, checksum in manifest:
                raw = archive.read(k)  # zipfile also verifies the member CRC32.
                if hashlib.md5(raw).hexdigest() != checksum:
                    raise ValueError(f"Official MD5 mismatch: {k!r}")
                yield raw

        yield verified()
        if provenance is not None and origin:
            provenance.update(origin)


def _identity(ds, row):
    for key in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID"):
        _require(
            str(ds.get(key, "")) == str(row[key]), f"{key} disagrees with manifest"
        )


def _check_cache(row, path):
    with _verified_slices(row, path) as members:
        first = next(members)
        _identity(pydicom.dcmread(io.BytesIO(first), stop_before_pixels=True), row)
        for _ in members:
            pass


def _transport_frames(exc):
    """Log only diagnostic call names, never proxy settings or patient URLs."""
    names = {
        "getaddrinfo",
        "create_connection",
        "_prepare_proxy",
        "_tunnel",
        "do_handshake",
        "getresponse",
        "iter_content",
    }
    observed = set()
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            name = tb.tb_frame.f_code.co_name
            if name in names:
                observed.add(name)
            tb = tb.tb_next
        exc = exc.__cause__ or exc.__context__
    return sorted(observed)


def download(row: dict, zip_path: Path, *, report=None) -> None:
    """Fetch a single TCIA archive atomically. The caller owns queue-level retries."""
    url = _url(row)
    dest = Path(zip_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("ZIP cache must not be a symlink")
    if dest.exists():
        try:
            _check_cache(row, dest)
            return
        except (
            ValueError,
            zipfile.BadZipFile,
            pydicom.errors.InvalidDicomError,
            EOFError,
        ):
            # Preserve the old incomplete cache until a full replacement is verified.
            pass
    limit = int(row["FileSize"]) * 11 // 10 + 1024**2
    for attempt in range(3):
        _throttle()
        tmp = None
        route = "direct" if attempt == 1 else "environment"
        details = dict(attempt=attempt + 1, route=route, http=None, bytes=0)
        started = time.monotonic()
        try:
            with transfer_slot(), requests.Session() as session:
                started = time.monotonic()
                if report:
                    report("started", **details)
                # Prefer the site's configured route. A transport failure on it may
                # be retried via a direct HTTPS connection to the same trusted URL.
                session.trust_env = attempt != 1
                with session.get(
                    url,
                    stream=True,
                    timeout=(20, 105),
                    allow_redirects=False,
                    headers={"Accept-Encoding": "identity"},
                ) as response:
                    details.update(
                        http=response.status_code,
                        headers_s=round(time.monotonic() - started, 3),
                    )
                    response.raise_for_status()
                    _require(
                        response.status_code == 200,
                        f"Unexpected HTTP {response.status_code}",
                    )
                    length = int(response.headers.get("Content-Length", "0"))
                    _require(0 <= length <= limit, "Implausible HTTP Content-Length")
                    with tempfile.NamedTemporaryFile(
                        dir=dest.parent,
                        prefix="." + dest.name + ".",
                        suffix=".part",
                        delete=False,
                    ) as out:
                        tmp = Path(out.name)
                        for block in response.iter_content(512 * 1024):
                            if not block:
                                continue
                            _require(
                                out.tell() + len(block) <= limit,
                                "Excess download bytes",
                            )
                            out.write(block)
                            details["bytes"] = out.tell()
                        _require(
                            not length or out.tell() == length,
                            "Incomplete HTTP transfer",
                        )
                        out.flush()
                        os.fsync(out.fileno())
            _check_cache(row, tmp)
            os.replace(tmp, dest)
            if report:
                report(
                    "verified",
                    **details,
                    elapsed_s=round(time.monotonic() - started, 3),
                )
            return
        except (
            requests.RequestException,
            zipfile.BadZipFile,
            EOFError,
            ValueError,
        ) as exc:
            if report:
                report(
                    "failed",
                    **details,
                    elapsed_s=round(time.monotonic() - started, 3),
                    error=type(exc).__name__,
                    transport_frames=_transport_frames(exc),
                )
            resp = getattr(exc, "response", None)
            if (
                resp is not None
                and resp.status_code < 500
                and resp.status_code not in (408, 429)
            ):
                raise
            if resp is not None and resp.status_code in (429, 503):
                _backoff(resp, 60 if resp.status_code == 429 else 15)
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def _hu(ds):
    slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
    _require(
        math.isfinite(slope) and slope > 0 and math.isfinite(intercept),
        "Invalid rescale slope or intercept",
    )
    raw = ds.pixel_array
    _require(raw.ndim == 2 and raw.dtype.kind in "iu", "Expected integer CT pixels")
    if (
        slope == 1
        and intercept.is_integer()
        and abs(intercept) < 2**20
        and raw.itemsize <= 2
    ):
        hu = raw.astype(np.int32) + int(intercept)
        if hu.min() >= -32768 and hu.max() <= 32767:
            hu = hu.astype(np.int16)
    else:
        hu = raw.astype(np.float64) * slope + intercept
        _require(np.isfinite(hu).all(), "Nonfinite HU")
    pad = None
    if "PixelPaddingValue" in ds:
        value = float(ds.PixelPaddingValue)
        limit = float(ds.get("PixelPaddingRangeLimit", value))
        pad = (value * slope + intercept, limit * slope + intercept)
    return hu, pad


def read_ct(row: dict, zip_path: Path) -> tuple[nib.Nifti1Image, dict]:
    """Return native HU in column, row, ascending slice order. Stored padding is
    retained for audit. Suppress out-of-air-range padding before interpolation.
    """
    provenance = {"source_url": _url(row)}
    path = Path(zip_path)
    shape = (int(row["Rows"]), int(row["Columns"]))
    frame_ids = set()
    pads = set()
    frames = []
    reference_spacing = None
    direction = None
    frame_of_reference = None
    expected_spacing = np.array(
        [row["PixelSpacing_row_mm"], row["PixelSpacing_col_mm"]], float
    )
    with _verified_slices(row, path, provenance=provenance) as members:
        for raw in members:
            ds = pydicom.dcmread(io.BytesIO(raw))
            _identity(ds, row)
            _require(
                ds.Modality == "CT"
                and ds.PhotometricInterpretation == "MONOCHROME2"
                and int(ds.get("NumberOfFrames", 1)) == 1
                and (ds.Rows, ds.Columns) == shape,
                "DICOM modality, pixel layout, or dimensions disagree",
            )
            sid = str(ds.SOPInstanceUID)
            _require(sid and sid not in frame_ids, "Empty or duplicate SOPInstanceUID")
            frame_ids.add(sid)
            sp = np.asarray(ds.PixelSpacing, dtype=np.float64)
            iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
            pos = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
            ref = str(ds.get("FrameOfReferenceUID", ""))
            _require(
                sp.shape == (2,)
                and (sp > 0).all()
                and np.max(np.abs(sp - expected_spacing)) < 1e-5,
                "PixelSpacing disagrees with manifest",
            )
            _require(
                iop.shape == (6,)
                and np.max(np.abs(iop - [1, 0, 0, 0, 1, 0])) <= 1.01e-5,
                "Selected NLST CT must be axial in LPS",
            )
            _require(
                pos.shape == (3,) and np.isfinite(pos).all(),
                "Invalid ImagePositionPatient",
            )
            if reference_spacing is None:
                reference_spacing = sp
                direction = iop
                frame_of_reference = ref
            _require(
                np.max(np.abs(sp - reference_spacing)) < 1e-5
                and np.max(np.abs(iop - direction)) < 1e-6
                and ref == frame_of_reference,
                "Inconsistent orientation, spacing or frame of reference",
            )
            _require(
                abs(float(ds.SliceThickness) - float(row["SliceThickness"])) < 0.001,
                "SliceThickness disagrees with manifest",
            )
            hu, pad = _hu(ds)
            if pad is not None:
                pads.add(pad)
            frames.append((pos, hu))
    # ImageOrientationPatient gives the direction of increasing column first.
    dx, dy = direction[:3], direction[3:]
    normal = np.cross(dx, dy)
    normal /= np.linalg.norm(normal)
    frames.sort(key=lambda f: float(f[0] @ normal))
    pos = np.stack([f[0] for f in frames])
    centers = pos @ normal
    dz = float((centers[-1] - centers[0]) / (len(centers) - 1))
    _require(
        np.all(np.diff(centers) > 0)
        and abs(dz - float(row["slice_spacing_mm"])) < 0.001,
        "Duplicate or inconsistent CT slice positions",
    )
    expected = pos[0] + np.arange(len(centers))[:, None] * normal[None, :] * dz
    error = float(np.max(np.abs(expected - pos)))
    _require(error <= 0.01, f"Irregular slice positions: {error:.6f} mm")
    spacing = [float(reference_spacing[1]), float(reference_spacing[0]), dz]
    lps = np.eye(4)
    lps[:3, :3] = np.column_stack([dx, dy, normal]) * spacing
    lps[:3, 3] = pos[0]
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps
    data = np.stack([f[1] for f in frames], axis=0).transpose(2, 1, 0)
    del frames
    image = nib.Nifti1Image(data, affine, dtype=data.dtype)
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    image.header.set_xyzt_units("mm")
    _require(
        nib.aff2axcodes(image.affine) == ("L", "P", "S"), "Unexpected NIfTI orientation"
    )
    meta = {
        "source_patient_id": str(row["PatientID"]),
        "source_study_uid": str(row["StudyInstanceUID"]),
        "source_series_uid": str(row["SeriesInstanceUID"]),
        **provenance,
        "source_spacing_mm": spacing,
        "source_shape_xyz": list(data.shape),
        "source_affine_ras_mm": affine.tolist(),
        "source_origin_lps_mm": pos[0].tolist(),
        "source_orientation_lps": direction.tolist(),
        "source_axis_codes": "LPS",
        "source_slice_thickness_mm": float(row["SliceThickness"]),
        "source_units": "HU",
        "source_dtype": str(data.dtype),
        "source_padding_hu": sorted({v for v, _ in pads}),
        "source_padding_hu_ranges": [sorted(p) for p in sorted(pads) if p[0] != p[1]],
        "source_hu_minmax": [float(data.min()), float(data.max())],
        "max_position_error_mm": error,
        "md5_verified_slices": len(frame_ids),
        "zip_bytes": path.stat().st_size,
        "dicom_bytes": int(row["FileSize"]),
    }
    return image, meta
