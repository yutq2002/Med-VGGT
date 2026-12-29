"""Stage the official, pinned TotalSegmentator v2 CT checkpoints in this run only."""

from pathlib import Path
import hashlib
import json
import re
import zipfile
import requests
import concurrent.futures
import time

ROOT = Path(__file__).resolve().parents[1] / "runs/lung2w_20261222/weights"
TARGET = ROOT / "nnunet/results"
IDS = [291, 292, 293, 294, 295, 299]
URL = "https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/"


def sha(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
        return h.hexdigest()


def get(a):
    name = a["name"]
    assert re.fullmatch(r"Dataset29[1-59]_[a-zA-Z0-9_]+\.zip", name)
    assert a["browser_download_url"] == URL + name
    z = ROOT / name
    tmp = ROOT / (name + ".part")
    model = TARGET / z.stem
    if not model.is_dir():
        for i in range(4):
            try:
                if not (
                    tmp.exists()
                    and tmp.stat().st_size == a["size"]
                    and zipfile.is_zipfile(tmp)
                ):
                    with requests.get(URL + name, stream=True, timeout=(20, 90)) as r:
                        r.raise_for_status()
                        with tmp.open("wb") as f:
                            for b in r.iter_content(2**19):
                                f.write(b)
                if tmp.stat().st_size != a["size"]:
                    raise ValueError("archive length")
                if (
                    a.get("digest")
                    and a["digest"].startswith("sha256:")
                    and a["digest"] != "sha256:" + sha(tmp)
                ):
                    raise ValueError("archive checksum")
                with zipfile.ZipFile(tmp) as f:
                    members = [
                        p
                        for p in f.namelist()
                        if p.startswith(z.stem + "/")
                        and not Path(p).name.startswith(".")
                    ]
                    assert members and all(".." not in Path(p).parts for p in members)
                    assert f.testzip() is None
                    unpack = ROOT / ("stage_" + z.stem)
                    f.extractall(unpack, members=members)
                    assert list((unpack / z.stem).glob("*/fold_0/checkpoint_final.pth"))
                    (unpack / z.stem).rename(model)
                tmp.unlink()
                break
            except Exception as e:
                print("error", name, type(e).__name__, str(e)[:140], flush=True)
                if i == 3:
                    raise
                time.sleep(3 * (i + 1))
    ck = list(model.glob("*/fold_0/checkpoint_final.pth"))
    assert len(ck) == 1
    obj = {
        "source": URL + name,
        "archive_bytes": a["size"],
        "release_digest": a.get("digest"),
        "checkpoint": str(ck[0].relative_to(ROOT)),
        "sha256": sha(ck[0]),
    }
    print("ready", name, obj["sha256"], flush=True)
    return obj


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    cfg = ROOT / "config.json"
    if not cfg.exists():
        cfg.write_text(
            json.dumps(
                {
                    "totalseg_id": "totalseg_lung2w",
                    "send_usage_stats": False,
                    "statistics_disclaimer_shown": True,
                    "prediction_counter": 0,
                }
            )
        )
    expected_file = ROOT.parents[2] / "expected-weights.json"
    expected = json.loads(expected_file.read_bytes())
    assets = [
        dict(
            name=item["source"].rsplit("/", 1)[1],
            browser_download_url=item["source"],
            size=item["archive_bytes"],
            digest=item["release_digest"],
        )
        for item in expected
    ]
    assert len(assets) == len(IDS)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        meta = list(pool.map(get, assets))
    if meta != expected:
        raise ValueError(
            "Checkpoint SHA-256 or layout differs from the frozen Lung2w weights"
        )
    (ROOT / "weights.json").write_bytes(expected_file.read_bytes())


if __name__ == "__main__":
    main()
