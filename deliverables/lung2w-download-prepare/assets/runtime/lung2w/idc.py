"""Stream exact IDC open-data series. Only byte- and digest-checked objects enter ZIPs."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET
import zipfile

import requests

from .config import RUN, atomic_json, now, syncdir
from .idc_transport import read_gcs
from .ingest import _UUID, _IDC_ENDPOINTS, _check_cache, _require, _url
from .limits import TRANSFERS, transfer_slot

LOCAL = threading.local()
WORKERS = min(TRANSFERS, int(os.environ.get("LUNG2W_OBJECT_WORKERS", str(TRANSFERS))))
POOL = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="idc-slice")
PARTS = RUN / "idc_parts"
ROUTES = (("gcs", False), ("gcs", True), ("s3", True))


def get(route, key="", params=None, limit=1024 * 1024):
    with transfer_slot():
        return _get(route, key, params, limit)


def _get(route, key, params, limit):
    provider, proxy = route
    if provider == "gcs" and not proxy:
        return read_gcs(key, params, limit)
    if not hasattr(LOCAL, "sessions"):
        LOCAL.sessions = {}
    if route not in LOCAL.sessions:
        s = requests.Session()
        s.trust_env = proxy
        s.headers.update(
            {"Accept-Encoding": "identity", "User-Agent": "Lung2w-CT-research/1.0"}
        )
        LOCAL.sessions[route] = s
    with LOCAL.sessions[route].get(
        _IDC_ENDPOINTS[provider] + key,
        params=params,
        stream=True,
        timeout=(12, 40),
        allow_redirects=False,
    ) as res:
        if res.status_code == 429 or res.status_code == 503:
            after = res.headers.get("Retry-After", "")
            time.sleep(int(after) if after.isdigit() else 10)
        res.raise_for_status()
        if res.status_code != 200 or int(res.headers.get("Content-Length", 0)) > limit:
            raise IOError("Unexpected IDC response")
        buf = bytearray()
        for block in res.iter_content(65536):
            buf.extend(block)
            if len(buf) > limit:
                raise IOError("Oversized IDC object")
        return bytes(buf)


def parse_listing(row, prefix, raw):
    root = ET.fromstring(raw)
    _require(
        root.findtext("{*}Name") == "idc-open-data"
        and root.findtext("{*}Prefix") == prefix
        and root.findtext("{*}IsTruncated") == "false",
        "Incomplete or unrelated IDC listing",
    )
    found = {}
    for obj in root.findall("{*}Contents"):
        key = obj.findtext("{*}Key", "")
        size = int(obj.findtext("{*}Size", "0"))
        checksum = obj.findtext("{*}ETag", "").strip('"').lower()
        _require(
            key.startswith(prefix)
            and re.fullmatch(_UUID + r"\.dcm", key[len(prefix) :])
            and key not in found
            and 0 < size < 5 * 1024**2
            and re.fullmatch("[a-f0-9]{32}", checksum),
            "Malformed or duplicate IDC DICOM object",
        )
        found[key] = (checksum, size)
    _require(
        len(found) == int(row["instanceCount"])
        and sum(x[1] for x in found.values()) == int(row["FileSize"]),
        "IDC instance count or total size mismatch",
    )
    return found


def listing(row):
    _url(row)
    match = re.fullmatch(
        r"s3://idc-open-data/(" + _UUID + r"/)\*", row["series_aws_url"]
    )
    _require(match is not None, "Invalid series_aws_url in NLST index")
    prefix = match[1]
    for route in ROUTES:
        try:
            xml = get(route, params={"list-type": "2", "prefix": prefix})
            return prefix, parse_listing(row, prefix, xml), route
        except (OSError, ValueError, ET.ParseError):
            if route == ROUTES[-1]:
                raise


def object_path(folder, key, provider):
    return folder / (provider + "-" + key.rsplit("/", 1)[1])


def fetch_object(folder, key, expected):
    md5, size = expected
    for provider in _IDC_ENDPOINTS:
        path = object_path(folder, key, provider)
        if (
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == size
            and hashlib.md5(path.read_bytes()).hexdigest() == md5
        ):
            return key, path, provider
    routes = [ROUTES[0], ROUTES[0], ROUTES[1], ROUTES[2], ROUTES[0], ROUTES[1]]
    for i, route in enumerate(routes):
        try:
            data = get(route, key=key, limit=size)
            if len(data) != size or hashlib.md5(data).hexdigest() != md5:
                raise IOError("IDC remote digest/size mismatch")
        except OSError:
            if i == len(routes) - 1:
                raise
            time.sleep(1 + random.random())
            continue
        path = object_path(folder, key, route[0])
        with tempfile.NamedTemporaryFile(
            dir=folder, delete=False, prefix=".slice-"
        ) as f:
            f.write(data)
        os.replace(f.name, path)
        return key, path, route[0]


def assemble(row, folder, dest, prefix, inventory, paths):
    buf = io.StringIO()
    csvout = csv.writer(buf, lineterminator="\n")
    csvout.writerow(["Filename", "MD5Hash", "Size"])
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix="." + dest.name + ".", suffix=".part", delete=False
        ) as fp:
            temp = Path(fp.name)
            with zipfile.ZipFile(fp, "w", compression=zipfile.ZIP_STORED) as archive:
                for key, (md5, size) in sorted(inventory.items()):
                    name = key[len(prefix) :]
                    archive.write(paths[key][0], name)
                    csvout.writerow([name, md5, size])
                csvbytes = buf.getvalue().encode()
                archive.writestr("md5hashes.csv", csvbytes)
                archive.comment = json.dumps(
                    dict(
                        source="IDC",
                        prefix=prefix,
                        storage="idc-open-data",
                        providers=sorted(set(p for _, p in paths.values())),
                        inventory_sha256=hashlib.sha256(csvbytes).hexdigest(),
                    )
                ).encode()
            fp.flush()
            os.fsync(fp.fileno())
        _check_cache(row, temp)
        os.replace(temp, dest)
        syncdir(dest.parent)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    for path, _ in paths.values():
        path.unlink(missing_ok=True)
    (folder / "progress.json").unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass


def download_idc(row, dest):
    pid = row["PatientID"]
    _require(
        re.fullmatch(r"[0-9]{6}", pid) and not dest.is_symlink(), "Unsafe IDC output"
    )
    if dest.exists():
        _check_cache(row, dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefix, inventory, preferred = listing(row)
    folder = PARTS / pid
    _require(
        not folder.is_symlink() and not PARTS.is_symlink(), "Unsafe partial directory"
    )
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}

    def update():
        atomic_json(
            folder / "progress.json",
            dict(
                patient=pid,
                as_of=now(),
                prefix=prefix,
                objects=len(inventory),
                verified=len(paths),
                bytes=sum(inventory[k][1] for k in paths),
                listing_route=preferred,
            ),
        )

    update()
    for attempt in range(3):
        futures = [
            POOL.submit(fetch_object, folder, k, v)
            for k, v in inventory.items()
            if k not in paths
        ]
        errors = []
        for future in as_completed(futures):
            try:
                k, path, provider = future.result()
                paths[k] = (path, provider)
            except OSError as exc:
                errors.append(exc)
            if len(paths) % 8 == 0:
                update()
        update()
        if not errors:
            break
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    if errors:
        raise IOError(f"{len(errors)} IDC objects pending: {errors[0]}")
    assemble(row, folder, dest, prefix, inventory, paths)


if __name__ == "__main__":
    from .config import read_rows
    from .ingest import read_ct
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    args = ap.parse_args()
    row = next(r for r in read_rows() if r["PatientID"] == args.pid)
    dst = RUN / "idc_stage" / (args.pid + ".zip")
    print(now(), "IDC series", args.pid, flush=True)
    download_idc(row, dst)
    im, meta = read_ct(row, dst)
    print(
        now(),
        "IDC verified",
        args.pid,
        im.shape,
        meta["source_repository"],
        meta["md5_verified_slices"],
        meta["dicom_bytes"],
        flush=True,
    )
