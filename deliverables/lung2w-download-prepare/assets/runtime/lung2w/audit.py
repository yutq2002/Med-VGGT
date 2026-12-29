"""Read-only inspection of the active three-label Lung2w output and migration."""

from .config import DATA, RUN, INCOMING, read_rows, now, ensure
from .output import checked_meta, migration, LABELS
import argparse
from collections import Counter
import json


def audit(full=False, only_migrated=False):
    rows = {r["PatientID"]: r for r in read_rows()}
    meta = json.loads((DATA / "metadata.json").read_bytes())
    ensure(
        meta["schema"] == "Lung2w-2" and meta["labels"] == LABELS,
        "Dataset version is not the three-class version",
    )
    progress = json.loads((RUN / "progress.json").read_bytes())
    old = migration()
    checked = set()
    counts = Counter()
    volumes = Counter()
    for path in sorted(DATA.glob("[0-9][0-9][0-9]/metadata.json")):
        doc = json.loads(path.read_bytes())
        ensure(doc["schema"] == "Lung2w-2", "Wrong shard version")
        for pid, m in doc["cases"].items():
            if only_migrated and pid not in old:
                continue
            if (RUN / "pending" / (pid + ".json")).exists():
                continue
            ensure(pid not in checked and pid[:3] == path.parent.name, "Unexpected ID")
            checked_meta(rows[pid], m, full=full)
            ensure(
                m["labels"] == LABELS and set(m["label_counts"]) == set(LABELS),
                "Label list mismatch",
            )
            ensure(
                sum(m["label_counts"].values()) == 256**3
                and min(m["label_counts"].values()) > 0,
                "Empty class",
            )
            ensure(
                not (INCOMING / (pid + ".zip")).exists(),
                "Original remains after commit",
            )
            if pid in old:
                q = RUN / "v1_log" / "previous_outputs" / pid[:3]
                ensure(
                    not any(
                        (q / (pid + "_" + k + ".nii.gz")).exists()
                        for k in ["volume", "seg"]
                    ),
                    "Superseded data remains",
                )
            counts.update(m["qc_warnings"])
            volumes.update(m["label_counts"])
            checked.add(pid)
    print(
        json.dumps(
            {
                "as_of": now(),
                "status": progress["status"],
                "full_file_readback": full,
                "only_migrated": only_migrated,
                "verified_pairs_in_snapshot": len(checked),
                "previously_7class": len(old),
                "replaced_and_cleaned": len(set(old) & checked),
                "old_remaining": sorted(set(old) - checked),
                "qc_flags": counts,
                "voxel_count": volumes,
                "file_count": len(checked) * 2,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--only-migrated", action="store_true")
    args = parser.parse_args()
    audit(args.full, args.only_migrated)
