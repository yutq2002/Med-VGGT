import threading
import os
from pathlib import Path
import csv
import hashlib
import json
import re
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/lung2w_20261222"
DATA = Path(os.environ.get("LUNG2W_DATA", str(ROOT / "Lung2w"))).expanduser().resolve()
INDEX = ROOT / "00_Dataset/ChestCT_similar_FOV_20k/NLST_20000.csv"
WEIGHTS = RUN / "weights"
INCOMING = RUN / "incoming"
os.environ["TOTALSEG_HOME_DIR"] = str(WEIGHTS)
os.environ["TOTALSEG_WEIGHTS_PATH"] = str(WEIGHTS / "nnunet/results")
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "nnUNet_def_n_proc",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ[key] = "3"
os.environ["nnUNet_compile"] = "false"
os.environ["nnUNet_raw"] = os.environ["nnUNet_results"] = os.environ[
    "nnUNet_preprocessed"
] = os.environ["TOTALSEG_WEIGHTS_PATH"]
os.environ["MPLCONFIGDIR"] = str(RUN / "tmp/mpl")
Z = timezone(timedelta(hours=8))


def now():
    return datetime.now(Z).isoformat(timespec="seconds")


def log(*msg):
    print(now(), *msg, flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def ensure(b, msg):
    if not b:
        raise ValueError(msg)


def read_rows():
    with INDEX.open() as f:
        rows = list(csv.DictReader(f))
    ensure(
        len(rows)
        == len({r["PatientID"] for r in rows})
        == len({r["SeriesInstanceUID"] for r in rows})
        == 20000,
        "Wrong cohort size",
    )
    ensure(
        all(
            re.fullmatch("[0-9]{6}", r["PatientID"]) and r["collection_id"] == "nlst"
            for r in rows
        ),
        "Invalid patient ID",
    )
    ensure(sum(int(r["FileSize"]) for r in rows) == 1810689817736, "Wrong CT size")
    return rows


def atomic_json(path, obj):
    temp = path.with_name(
        "."
        + path.name
        + "."
        + str(os.getpid())
        + "."
        + str(threading.get_ident())
        + ".tmp"
    )
    with temp.open("w") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def syncdir(d):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
