"""Limits shared by the entire Lung2w worker, including both HTTP backends."""

from contextlib import contextmanager
import os
from pathlib import Path
import threading


TRANSFERS = 2
_lock = threading.Condition()
_counts = dict(
    active=0,
    peak=0,
    requests=0,
    cache_advised_bytes=0,
    cache_errors=0,
    mac_waiting=0,
    mac_active=0,
)


@contextmanager
def transfer_slot(*, mac=False):
    # Admit the single SSH client at the next free slot even during a busy
    # sequence of IDC slice requests. It holds that slot across download + upload.
    with _lock:
        _counts["mac_waiting"] += int(mac)
        try:
            _lock.wait_for(
                lambda: _counts["active"] < TRANSFERS
                and (mac or not _counts["mac_waiting"])
            )
        finally:
            _counts["mac_waiting"] -= int(mac)
        _counts["active"] += 1
        _counts["mac_active"] += int(mac)
        _counts["requests"] += int(not mac)
        _counts["peak"] = max(_counts["peak"], _counts["active"])
    try:
        yield
    finally:
        with _lock:
            _counts["active"] -= 1
            _counts["mac_active"] -= int(mac)
            _lock.notify_all()


def release_cache(path):
    """Advise Linux to release clean pages only for this finished file."""
    try:
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        # A cache hint must never turn a verified commit into a failed case.
        with _lock:
            _counts["cache_errors"] += 1
    else:
        with _lock:
            _counts["cache_advised_bytes"] += size


def resource_stats():
    with _lock:
        result = dict(_counts, transfer_limit=TRANSFERS)
    result["cpus"] = sorted(os.sched_getaffinity(0))
    try:
        group = Path("/proc/self/cgroup").read_text().strip().split("0::", 1)[1]
        directory = Path("/sys/fs/cgroup") / group.lstrip("/")
        result["cgroup"] = group
        for key in ("current", "high", "max", "peak"):
            value = (directory / ("memory." + key)).read_text().strip()
            result["memory_" + key] = int(value) if value.isdigit() else value
        values = dict(
            s.split() for s in (directory / "memory.stat").read_text().splitlines()
        )
        result["file_bytes"] = int(values["file"])
    except (OSError, IndexError, KeyError, ValueError):
        pass
    return result


if __name__ == "__main__":
    stats = resource_stats()
    print("Lung2w limits", stats, flush=True)
    if (
        len(stats["cpus"]) != 4
        or stats.get("memory_high") != 4 * 1024**3
        or stats.get("memory_max") != 8 * 1024**3
    ):
        raise SystemExit("Resource limits missing. Start via bash lung2w/launch.sh")
