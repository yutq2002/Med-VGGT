"""HTTPS for the documented public IDC GCS endpoint with DNS over HTTPS.

The local resolver can be unavailable even when the data path works. Resolve
only the public storage hostname. The HTTPS hostname and CA checks remain on.
"""

from __future__ import annotations
import ipaddress
import threading
import time
from urllib.parse import urlencode
import urllib3
import requests

HOST = "storage.googleapis.com"
_LOCK = threading.Lock()
_UNTIL = 0.0
_POOLS = []
_INDEX = 0


def _pool():
    global _POOLS, _INDEX, _UNTIL
    with _LOCK:
        if time.monotonic() > _UNTIL:
            try:
                res = requests.get(
                    "https://dns.google/resolve",
                    params={"name": HOST, "type": "A"},
                    timeout=(8, 14),
                    allow_redirects=False,
                )
                res.raise_for_status()
                answers = [
                    a
                    for a in res.json()["Answer"]
                    if a["type"] == 1 and ipaddress.IPv4Address(a["data"]).is_global
                ]
                if not answers:
                    raise OSError("No public GCS addresses")
                old = {p.host: p for p in _POOLS}
                _POOLS = [
                    old.get(a["data"])
                    or urllib3.HTTPSConnectionPool(
                        a["data"],
                        port=443,
                        maxsize=5,
                        block=False,
                        cert_reqs="CERT_REQUIRED",
                        ca_certs=requests.certs.where(),
                        server_hostname=HOST,
                        assert_hostname=HOST,
                    )
                    for a in answers
                ]
                _UNTIL = time.monotonic() + max(
                    30, min(int(a.get("TTL", 60)) for a in answers)
                )
            except (OSError, ValueError, KeyError, TypeError):
                _POOLS = []
                _UNTIL = time.monotonic() + 30
        if not _POOLS:
            raise OSError("GCS name resolution unavailable")
        pool = _POOLS[_INDEX % len(_POOLS)]
        _INDEX += 1
        return pool


def read_gcs(key, params, limit):
    uri = "/idc-open-data/" + key + ("?" + urlencode(params) if params else "")
    pool = _pool()
    try:
        with pool.urlopen(
            "GET",
            uri,
            headers={
                "Host": HOST,
                "Accept-Encoding": "identity",
                "User-Agent": "Lung2w-CT-research/1.0",
            },
            timeout=urllib3.Timeout(connect=10, read=30),
            retries=False,
            redirect=False,
            preload_content=False,
        ) as obj:
            if obj.status in (429, 503):
                after = obj.headers.get("Retry-After", "")
                time.sleep(int(after) if after.isdigit() else 10)
            if obj.status != 200 or int(obj.headers.get("Content-Length", 0)) > limit:
                raise OSError(f"IDC response status {obj.status} or size mismatch")
            result = obj.read(limit + 1)
            if len(result) > limit:
                raise OSError("Oversized IDC object")
            return result
    except urllib3.exceptions.HTTPError as exc:
        raise OSError("GCS transfer failed") from exc
