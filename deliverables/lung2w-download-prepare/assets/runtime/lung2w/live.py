"""Read-only terminal monitor. No GPU, SSH session to the uploader or data writes."""

import argparse
from datetime import datetime, timedelta
import fcntl
import json
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parents[1] / "runs/lung2w_20261222"


def running(root):
    try:
        with (root / "job.lock").open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False
    return False


class Recent:
    """Read only newly appended bytes after the first snapshot."""

    def __init__(self):
        self.pos = 0
        self.last_mac = None
        self.last_done = None
        self.completed = []

    def poll(self, path, now):
        with path.open("rb") as file:
            if file.seek(0, 2) < self.pos:
                self.__init__()
            file.seek(self.pos)
            for line in file:
                if not line.endswith(b"\n"):
                    break
                self.pos += len(line)
                try:
                    row = json.loads(line)
                    stamp = datetime.fromisoformat(row["time"])
                    if row["event"] == "verified_and_cleaned":
                        self.last_done = stamp
                        self.completed.append(stamp)
                    elif (
                        row.get("transport") == "mac_ssh"
                        and row["event"] == "zip_verified"
                    ):
                        self.last_mac = stamp
                except (KeyError, ValueError):
                    continue
        self.completed = [t for t in self.completed if t >= now - timedelta(minutes=10)]


def render(recent, root=RUN):
    snap = json.loads((root / "progress.json").read_bytes())
    now = datetime.now().astimezone()
    recent.poll(root / "logs/events.jsonl", now)
    age = max(
        0, int(now.timestamp() - datetime.fromisoformat(snap["as_of"]).timestamp())
    )
    live = running(root)
    state = {
        "running": "运行中",
        "draining": "正在收尾",
        "low_space": "等待磁盘空间",
        "waiting_retry": "等待重试",
        "final_audit": "最终核验",
    }.get(snap["status"], snap["status"])
    if not live:
        state = "已完成" if (root / "verified.json").is_file() else "已停止"
    elif age > 30:
        state = "心跳延迟"

    def last(t):
        return t.strftime("%m-%d %H:%M:%S") if t else "暂无"

    done, total = snap["completed_verified"], snap["total"]
    mac = snap.get("mac_upload", {})
    res = snap.get("resources", {})
    connected = "已连接" if mac.get("connected") else "未连接"
    if not live or age > 30:
        connected = "状态待确认，以下为上次记录"
    lines = [
        f"Lung2w   {now:%m-%d %H:%M:%S}   {state}   距服务更新 {age} 秒",
        f"完成分割并校验   {done:,} / {total:,}   ({done / total:.2%})   剩余 {total - done:,} 例",
        f"最近 10 分钟完成 {len(recent.completed)} 例   上次完成 {last(recent.last_done)}",
        f"Mac   {connected}   本次服务已接收 {mac.get('accepted', 0)} 例",
        f"上次 Mac 整包进入处理队列   {last(recent.last_mac)}",
    ]
    pid = mac.get("reserved")
    if pid and str(pid).isdigit():
        part = root / "local_upload/.mac" / (pid + ".part")
        try:
            note = f"暂存 {part.stat().st_size / 1e6:.2f} MB"
        except FileNotFoundError:
            note = "等待 ZIP 或接收确认"
        lines.append(f"Mac 已领取 {pid}   {note}")
    lines.append(
        f"传输名额   {res.get('active', 0)} / {res.get('transfer_limit', '?')}   "
        f"等待重试 {snap.get('pending_retries', 0)}   待复核 {snap.get('needs_review_count', 0)}"
    )
    for folder in sorted((root / "idc_parts").glob("*")):
        if not folder.name.isdigit():
            continue
        try:
            data = json.loads((folder / "progress.json").read_bytes())
            count = sum(1 for _ in folder.glob("*.dcm"))
        except (FileNotFoundError, ValueError):
            continue
        lines.append(
            f"IDC   {folder.name}   已落盘 {count}/{data['objects']} 张   "
            f"校验记录 {data['verified']} 张 ({data['as_of'][11:19]})"
        )
    phase = snap.get("in_flight", {})
    lines.append(
        "   ".join(
            f"{label} {phase.get(k, 0)}"
            for k, label in (
                ("downloading", "下载"),
                ("preparing", "预处理"),
                ("inference", "分割"),
                ("saving", "保存"),
            )
        )
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--watch",
        type=int,
        nargs="?",
        const=3,
        default=0,
        help="Refresh every N seconds (default 3)",
    )
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("Choose a nonnegative interval")
    recent = Recent()
    try:
        while True:
            try:
                text = render(recent)
            except (OSError, ValueError) as exc:
                text = f"暂时无法读取服务器进度   {exc}"
            prefix = "\033[H\033[2J" if args.watch and sys.stdout.isatty() else ""
            print(prefix + text, flush=True)
            if not args.watch:
                return
            print(f"每 {args.watch} 秒刷新，Ctrl+C 仅退出查看", flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
