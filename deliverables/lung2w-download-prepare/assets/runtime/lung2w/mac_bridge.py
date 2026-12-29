"""Claim and receive one NBIA archive at a time via the owner's SSH connection.

This runs inside the coordinator's cgroup and job.lock. Only pending (unassigned)
IDs can be reserved. A recovered archive is processed by the normal cache path.
"""

from collections import deque
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import struct
import tempfile
import threading
import time

from .config import INDEX, RUN, INCOMING, atomic_json, digest, ensure, log, now, syncdir
from .ingest import _check_cache
from .limits import transfer_slot

MAX_READY = 4
FIELDS = ("PatientID", "SeriesInstanceUID", "direct_url", "FileSize", "instanceCount")


def send(conn, status, **info):
    conn.sendall((json.dumps(dict(status=status, **info)) + "\n").encode())


def read_message(reader):
    raw = reader.readline(4097)
    if not raw:
        raise EOFError
    ensure(len(raw) <= 4096 and raw.endswith(b"\n"), "Invalid message length")
    req = json.loads(raw)
    ensure(isinstance(req, dict), "Expected a command")
    return req


def _identifier(req):
    pid = req.get("pid")
    ensure(isinstance(pid, str) and re.fullmatch(r"[0-9]{6}", pid), "Invalid patient")
    return pid


def _upload_info(req, row):
    size, sha = req.get("size"), req.get("sha256")
    ensure(
        type(size) is int and 0 < size <= int(row["FileSize"]) * 11 // 10 + 1024**2,
        "Invalid archive length",
    )
    ensure(
        isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha), "Invalid SHA-256"
    )
    return size, sha


class MacBridge:
    def __init__(
        self,
        by_id,
        pending,
        done,
        stop,
        min_free,
        *,
        run=RUN,
        incoming=INCOMING,
        index=INDEX,
    ):
        self.rows, self.pending, self.done = by_id, pending, done
        self.stop, self.min_free = stop, min_free
        self.run, self.incoming = Path(run), Path(incoming)
        self.root = self.run / "local_upload"
        self.sock_path = self.root / "bridge.sock"
        self.storage = self.root / ".mac"
        self.manifest = digest(index)
        self.ready = deque()
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.reserved = None
        self.accepted = 0
        self.listener = None
        self.connection = None
        self.attached = False
        self.cooldown = {}

    def stats(self):
        with self.lock:
            return dict(
                listening=self.listener is not None,
                connected=self.attached,
                reserved=self.reserved,
                queued=len(self.ready),
                accepted=self.accepted,
            )

    def next_job(self, allow_network):
        """Called only by the coordinator, in the same lock as Mac reservations."""
        with self.lock:
            if self.ready:
                return self.ready.popleft(), True
            if allow_network and self.pending:
                return self.pending.popleft(), False
        return None

    def retry(self, pid):
        with self.lock:
            self.pending.appendleft(pid)

    def _free(self):
        return shutil.disk_usage(self.incoming).free >= self.min_free + 512 * 1024**2

    def _eligible(self, pid):
        return not (
            (self.run / "idc_parts" / pid).exists()
            or (self.incoming / (pid + ".zip")).exists()
            or (self.run / "pending" / (pid + ".json")).exists()
        )

    def reserve(self, preferred=None):
        with self.lock:
            ensure(self.reserved is None, "Existing reservation")
            if len(self.ready) >= MAX_READY or not self._free() or self.stop.is_set():
                return None
            if preferred:
                if preferred not in self.pending or not self._eligible(preferred):
                    return None
                pid = preferred
            else:
                # Preserve cohort order among training cases so the next 500-person
                # training window fills first. Validation and test follow later.
                stamp = time.monotonic()
                pid = next(
                    (
                        p
                        for split in ("train", "validation", "test")
                        for p in self.pending
                        if self.rows[p]["split"] == split
                        and self.cooldown.get(p, 0) <= stamp
                        and self._eligible(p)
                    ),
                    None,
                )
                if pid is None:
                    return None
            self.pending.remove(pid)
            self.reserved = pid
            return pid

    def _return(self, pid, cooldown=False):
        with self.lock:
            if self.reserved != pid:
                return
            self.reserved = None
            if cooldown:
                self.cooldown[pid] = time.monotonic() + 300
            if cooldown or (self.incoming / (pid + ".zip")).is_file():
                self.pending.appendleft(pid)
            else:
                # Leave a brief opportunity for SSH to reconnect. A Mac going
                # offline must not move a training case behind all 20k records.
                self.pending.insert(min(4, len(self.pending)), pid)

    def _receipt(self, pid):
        return self.storage / (pid + ".json")

    def acknowledged(self, pid, req):
        if "sha256" not in req:
            return False
        size, sha = _upload_info(req, self.rows[pid])
        if pid in self.done:
            record = self.done[pid]
            return (
                record.get("source_zip_sha256") == sha
                and record.get("zip_bytes") == size
            )
        receipt = self._receipt(pid)
        path = self.incoming / (pid + ".zip")
        if receipt.is_file() and path.is_file() and not path.is_symlink():
            item = json.loads(receipt.read_bytes())
            try:
                return (
                    item.get("pid") == pid
                    and item.get("size") == size
                    and item.get("sha256") == sha
                    and path.stat().st_size == size
                    and digest(path) == sha
                )
            except FileNotFoundError:
                return False
        return False

    def _receive(self, conn, reader, req, pid):
        row = self.rows[pid]
        size, sha = _upload_info(req, row)
        ensure(
            self._free() and self._eligible(pid),
            "Case unavailable or insufficient disk",
        )
        part = self.storage / (pid + ".part")
        # O_NOFOLLOW + a private directory keep resume writes confined to our files.
        fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+b") as f:
            info = os.fstat(fd)
            ensure(
                stat.S_ISREG(info.st_mode)
                and info.st_nlink == 1
                and info.st_uid == os.getuid(),
                "Unsafe partial archive",
            )
            if req.get("reset") is True or info.st_size > size:
                f.truncate(0)
            prefix = hashlib.sha256()
            for block in iter(lambda: f.read(256 * 1024), b""):
                prefix.update(block)
            offset = f.tell()
            send(conn, "send", offset=offset, prefix_sha256=prefix.hexdigest())
            left = size - offset
            while left:
                block = reader.read1(min(256 * 1024, left))
                if not block:
                    raise EOFError
                f.write(block)
                left -= len(block)
            f.flush()
            os.fsync(fd)
        ensure(part.stat().st_size == size and digest(part) == sha, "SHA-256 mismatch")
        _check_cache(row, part)
        ensure(self._eligible(pid), "Case has a competing source")
        dest = self.incoming / (pid + ".zip")
        # No replacement of an existing archive. A crash after publication
        # is recoverable via queue_order even if the acknowledgement was lost.
        os.link(part, dest)
        syncdir(self.incoming)
        part.unlink()
        syncdir(self.storage)
        atomic_json(
            self._receipt(pid), dict(pid=pid, sha256=sha, size=size, received_at=now())
        )
        syncdir(self.storage)
        with self.lock:
            self.ready.append(pid)
            self.reserved = None
            self.accepted += 1
            self.cooldown.pop(pid, None)
        log("MAC verified ZIP", pid, size)
        send(conn, "accepted", pid=pid, sha256=sha, size=size)

    def cleanup_partial(self, pid):
        # Delete only our own interrupted copy after the original is committed.
        part = self.storage / (pid + ".part")
        try:
            if part.is_file() and not part.is_symlink():
                part.unlink()
        except OSError as exc:
            log("Mac partial cleanup", pid, type(exc).__name__)

    def _check(self):
        payload = os.urandom(128)
        with tempfile.NamedTemporaryFile(dir=self.storage) as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            ensure(Path(f.name).read_bytes() == payload, "Storage self-check failed")
        ensure(not Path(f.name).exists(), "Temporary file cleanup failed")

    def _claim(self, conn, reader, req):
        requested = _identifier(req) if "pid" in req else None
        if requested:
            ensure(requested in self.rows, "Patient outside cohort")
            if self.acknowledged(requested, req):
                return send(
                    conn,
                    "accepted",
                    pid=requested,
                    size=req["size"],
                    sha256=req["sha256"],
                )
            with self.lock:
                unavailable = requested not in self.pending or not self._eligible(
                    requested
                )
            if unavailable:
                return send(conn, "skip", pid=requested)
        pid = self.reserve(requested)
        if not pid:
            if not self.pending:
                return send(conn, "done", completed=len(self.done))
            return send(conn, "wait", seconds=10)
        try:
            with transfer_slot(mac=True):
                if self.stop.is_set() or self.closed.is_set():
                    return send(conn, "wait", seconds=10)
                send(conn, "case", row={k: self.rows[pid][k] for k in FIELDS})
                put = read_message(reader)
                ensure(_identifier(put) == pid, "Unexpected upload ID")
                if put.get("op") == "release":
                    self._return(pid, cooldown=True)
                    return send(conn, "ok")
                ensure(put.get("op") == "put", "Expected an upload")
                self._receive(conn, reader, put, pid)
        finally:
            self._return(pid)

    def _session(self, conn):
        cred = conn.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
        )
        ensure(struct.unpack("3i", cred)[1] == os.getuid(), "Wrong SSH account")
        conn.settimeout(600)
        with conn.makefile("rb") as reader:
            ensure(read_message(reader).get("op") == "hello", "Missing handshake")
            send(
                conn,
                "ok",
                protocol=1,
                total=len(self.rows),
                completed=len(self.done),
                manifest_sha256=self.manifest,
            )
            while not self.closed.is_set():
                req = read_message(reader)
                if req.get("op") == "check":
                    self._check()
                    send(conn, "ok")
                elif req.get("op") == "claim":
                    self._claim(conn, reader, req)
                else:
                    raise ValueError("Unknown operation")

    def _serve(self):
        while not self.closed.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                if not self.closed.is_set():
                    log("Mac socket closed unexpectedly")
                return
            with conn:
                self.connection = conn
                self.attached = True
                try:
                    if self.closed.is_set():
                        return
                    self._session(conn)
                except (EOFError, ConnectionError, socket.timeout):
                    pass
                except Exception as exc:
                    log("Mac upload rejected", type(exc).__name__, str(exc)[:140])
                    with suppress(OSError):
                        send(
                            conn,
                            "error",
                            message="Upload rejected: " + type(exc).__name__,
                        )
                finally:
                    self.connection = None
                    self.attached = False

    def __enter__(self):
        for folder in (self.root, self.storage):
            folder.mkdir(mode=0o700, exist_ok=True)
            ensure(
                folder.is_dir()
                and not folder.is_symlink()
                and folder.stat().st_uid == os.getuid(),
                "Unsafe Mac staging directory",
            )
        for path in self.storage.glob("??????.part"):
            if path.stem in self.done:
                self.cleanup_partial(path.stem)
        if self.sock_path.exists():
            ensure(
                self.sock_path.is_socket()
                and not self.sock_path.is_symlink()
                and self.sock_path.stat().st_uid == os.getuid(),
                "Unsafe socket path",
            )
            self.sock_path.unlink()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.sock_path))
            self.sock_path.chmod(0o600)
            sock.settimeout(0.5)
            sock.listen(1)
        except BaseException:
            sock.close()
            raise
        self.listener = sock
        self.thread = threading.Thread(
            target=self._serve, name="lung2w-mac", daemon=True
        )
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.listener.close()
        conn = self.connection
        if conn is not None:
            with suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        self.thread.join()
        self.listener = None
        self.sock_path.unlink(missing_ok=True)
