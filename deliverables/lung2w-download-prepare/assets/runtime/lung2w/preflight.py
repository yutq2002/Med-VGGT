"""Check the destination, manifest and pinned model before starting ingestion."""

import fcntl
import os
import shutil
import tempfile
from pathlib import Path

from .config import DATA, INDEX, ROOT, RUN, WEIGHTS, digest, ensure, read_rows
from .limits import release_cache
from .output import initialize, recover

MANIFEST_SHA256 = "ee81c9735c487df40f1fb26d7611038ff390bf4b650c5a76a0f5a5a8bead3018"


def main():
    import json
    from importlib.metadata import version

    import torch

    from .predict import Segmenter  # noqa: F401

    for pkg, expected in (("TotalSegmentator", "2.8.0"), ("nnunetv2", "2.6.0")):
        ensure(version(pkg) == expected, f"Expected {pkg} {expected}")
    ensure(torch.cuda.is_available(), "PyTorch cannot access an NVIDIA GPU")
    ensure(digest(INDEX) == MANIFEST_SHA256, "Lung2w cohort has changed")
    rows = read_rows()
    manifest = WEIGHTS / "weights.json"
    ensure(
        manifest.read_bytes() == (ROOT / "expected-weights.json").read_bytes(),
        "Unexpected model manifest",
    )
    for model in json.loads(manifest.read_bytes()):
        file = WEIGHTS / model["checkpoint"]
        ensure(digest(file) == model["sha256"], f"Invalid checkpoint {file.name}")
        release_cache(file)
    ensure(
        DATA != ROOT and DATA != RUN and RUN not in DATA.parents,
        "Choose a dedicated output directory outside the runtime state",
    )
    ensure(
        DATA.is_dir() and RUN.is_dir(), "Create the output and run directories first"
    )
    ensure(
        DATA.stat().st_dev == RUN.stat().st_dev,
        "LUNG2W_DATA and the runtime must share the same filesystem for atomic hard links",
    )
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".lung2w-check-") as check:
        test_link = Path(check) / "linked"
        with tempfile.NamedTemporaryFile(dir=RUN, prefix=".lung2w-check-") as temp:
            temp.write(b"Lung2w filesystem check")
            temp.flush()
            os.link(temp.name, test_link)
            ensure(
                test_link.read_bytes() == b"Lung2w filesystem check", "Read-back failed"
            )
    with (RUN / "job.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = RUN / "data_root.json"
        if binding.exists():
            ensure(
                json.loads(binding.read_bytes()) == str(DATA),
                "This runtime is bound to a different LUNG2W_DATA",
            )
        initialize()
        done = recover(rows)
    free = shutil.disk_usage(DATA).free
    print(
        f"Confirmed {len(done)}/{len(rows)} existing cases. Free {free / 1e9:.1f} GB."
    )
    print(f"Output {DATA}")
    print(f"CUDA devices {torch.cuda.device_count()}")


if __name__ == "__main__":
    main()
