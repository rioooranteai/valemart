# /// script
# requires-python = ">=3.10"
# dependencies = ["pinecone>=5", "requests>=2.31"]
# ///
"""Download only the H&M images whose products are already indexed in Pinecone.

Step 1  List every vector ID in the Pinecone indexes (e.g. "0111586001#img")
        and derive the product IDs.
Step 2  Read the table of contents of the Kaggle competition zip
        (h-and-m-personalized-fashion-recommendations, ~30 GB) with HTTP range
        requests, then fetch only the matching images/xxx/<id>.jpg entries.
        The full zip is never downloaded.

Credentials
    PINECONE_API_KEY  in .env (project root) or the environment
    Kaggle            ~/.kaggle/kaggle.json  or  KAGGLE_USERNAME + KAGGLE_KEY
                      (the competition rules must be accepted on kaggle.com once)

Usage
    uv run scripts/download_images_from_pinecone.py --dry-run
    uv run scripts/download_images_from_pinecone.py --out data/hm/images
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "h-and-m-personalized-fashion-recommendations"
DOWNLOAD_ALL_URL = "https://api.kaggle.com/v1/competitions.CompetitionApiService/DownloadDataFiles"
LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")  # 30 bytes
LOCAL_HEADER_SIG = b"PK\x03\x04"
# Vale Mart vector IDs look like "0111586001#img" / "0111586001#txt".
VECTOR_ID = re.compile(r"^(\d{10})#(img|txt)$")


# --------------------------------------------------------------------------- #
# Step 1: product IDs from Pinecone
# --------------------------------------------------------------------------- #
def load_env() -> None:
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def list_product_ids(index_names: list[str] | None, namespace: str | None) -> set[str]:
    from pinecone import Pinecone

    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        sys.exit("PINECONE_API_KEY not set (put it in .env).")
    pc = Pinecone(api_key=api_key)

    headers = {"Api-Key": api_key, "X-Pinecone-API-Version": "2025-04"}
    session = requests.Session()

    names = index_names or [i["name"] for i in pc.list_indexes()]
    product_ids: set[str] = set()
    for name in names:
        host = pc.describe_index(name).host
        base = host if host.startswith("http") else f"https://{host}"
        stats = pc.Index(name).describe_index_stats()
        namespaces = [namespace] if namespace is not None else list(stats.namespaces.keys())
        print(f"[pinecone] index '{name}': {stats.total_vector_count} vectors, "
              f"namespaces {list(stats.namespaces.keys())}")
        for ns in namespaces:
            matched = skipped = 0
            token = None
            while True:
                # The SDK's list() encodes the space in "Fashion Product" as "+",
                # which Pinecone reads literally and returns nothing; build the
                # query string ourselves with %20.
                url = f"{base}/vectors/list?namespace={quote(ns, safe='')}&limit=100"
                if token:
                    url += f"&paginationToken={quote(token, safe='')}"
                r = session.get(url, headers=headers, timeout=60)
                r.raise_for_status()
                body = r.json()
                for v in body.get("vectors", []):
                    m = VECTOR_ID.match(v["id"])
                    if m:
                        product_ids.add(m.group(1))
                        matched += 1
                    else:
                        skipped += 1
                token = (body.get("pagination") or {}).get("next")
                if not token or (skipped >= 100 and not matched):
                    break  # done, or not a Vale Mart namespace
            note = " (skipped: not Vale Mart IDs)" if not matched else ""
            print(f"[pinecone]   namespace '{ns}': {matched} Vale Mart IDs{note}")
    print(f"[pinecone] unique product IDs: {len(product_ids)}")
    return product_ids


# --------------------------------------------------------------------------- #
# Step 2: selective download from the remote Kaggle zip
# --------------------------------------------------------------------------- #
class _Bearer(requests.auth.AuthBase):
    def __init__(self, token: str) -> None:
        self.token = token

    def __call__(self, r):
        r.headers["Authorization"] = f"Bearer {self.token}"
        return r


def kaggle_auth():
    """New-style KAGGLE_API_TOKEN (Bearer), else legacy username + key (Basic)."""
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return _Bearer(token)
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        data = json.loads(cfg.read_text())
        return data["username"], data["key"]
    sys.exit("Kaggle credentials not found (KAGGLE_API_TOKEN, KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json).")


class SignedUrl:
    """Holds the signed storage URL Kaggle redirects to; refreshes it on expiry."""

    def __init__(self) -> None:
        self._auth = kaggle_auth()
        self._lock = threading.Lock()
        self.url = ""
        self.refresh()

    def refresh(self) -> None:
        with self._lock:
            # Kaggle answers 404 to requests without a User-Agent.
            r = requests.post(DOWNLOAD_ALL_URL, json={"competitionName": COMPETITION},
                              headers={"User-Agent": "kaggle-api/v2.2.5"},
                              auth=self._auth, allow_redirects=False, timeout=60)
            if r.status_code in (301, 302, 303, 307, 308):
                self.url = r.headers["Location"]
                return
            if r.status_code == 401:
                sys.exit("Kaggle 401: credentials rejected. Check KAGGLE_USERNAME/KAGGLE_KEY or KAGGLE_API_TOKEN.")
            if r.status_code == 403:
                sys.exit(f"Kaggle 403: accept the rules at https://www.kaggle.com/competitions/{COMPETITION}/rules")
            sys.exit(f"Kaggle download-all returned {r.status_code}: {r.text[:300]}")


def get_range(signed: SignedUrl, start: int, end: int, session: requests.Session) -> bytes:
    """Inclusive byte range, with retry and signed-URL refresh."""
    for attempt in range(6):
        try:
            r = session.get(signed.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206:
                return r.content
            if r.status_code in (400, 401, 403):
                signed.refresh()
            elif r.status_code == 200:
                raise RuntimeError("Server ignored the Range header; selective download not possible.")
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Range {start}-{end} failed after retries")


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests (for zipfile)."""

    def __init__(self, signed: SignedUrl) -> None:
        self.signed = signed
        self.session = requests.Session()
        r = self.session.get(signed.url, headers={"Range": "bytes=0-0"}, timeout=60)
        if r.status_code != 206:
            raise RuntimeError(f"Range requests not supported (HTTP {r.status_code}).")
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf) -> int:
        n = len(buf)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        data = get_range(self.signed, self.pos, end, self.session)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_entry(signed: SignedUrl, info: zipfile.ZipInfo, dest: Path,
                local: threading.local) -> int:
    session = getattr(local, "session", None) or requests.Session()
    local.session = session
    # Local header extra field can differ from the central one: fetch with slack.
    slack = 30 + len(info.orig_filename.encode()) + 1024
    raw = get_range(signed, info.header_offset, info.header_offset + slack + info.compress_size, session)
    sig, *_rest, name_len, extra_len = LOCAL_HEADER.unpack_from(raw, 0)
    if sig != LOCAL_HEADER_SIG:
        raise RuntimeError(f"Bad local header for {info.filename}")
    start = 30 + name_len + extra_len
    payload = raw[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(payload)
    else:
        raise RuntimeError(f"Unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"CRC mismatch for {info.filename}")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", action="append", help="Pinecone index name (repeatable). Default: all indexes.")
    ap.add_argument("--namespace", default=None, help="Namespace. Default: all namespaces.")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "hm" / "images"))
    ap.add_argument("--ids-file", default=str(PROJECT_ROOT / "data" / "hm" / "pinecone_product_ids.txt"),
                    help="Cache of product IDs; reused if it exists (delete to re-list).")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="List IDs and matching zip entries, download nothing.")
    args = ap.parse_args()

    load_env()
    ids_file = Path(args.ids_file)
    if ids_file.exists():
        product_ids = set(ids_file.read_text().split())
        print(f"[ids] {len(product_ids)} product IDs from {ids_file}")
    else:
        product_ids = list_product_ids(args.index, args.namespace)
        ids_file.parent.mkdir(parents=True, exist_ok=True)
        ids_file.write_text("\n".join(sorted(product_ids)) + "\n")
        print(f"[ids] saved to {ids_file}")

    signed = SignedUrl()
    remote = HttpRangeFile(signed)
    print(f"[zip] remote size {remote.size / 1e9:.1f} GB, reading table of contents...")
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as zf:
        entries = {Path(i.filename).stem: i for i in zf.infolist()
                   if i.filename.startswith("images/") and i.filename.endswith(".jpg")}
    print(f"[zip] {len(entries)} images in the zip")

    wanted = sorted(product_ids & entries.keys())
    missing = sorted(product_ids - entries.keys())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [entries[p] for p in wanted if not (out / f"{p}.jpg").exists()]
    total_bytes = sum(entries[p].file_size for p in wanted)
    print(f"[plan] {len(wanted)} matched ({total_bytes / 1e9:.2f} GB), "
          f"{len(wanted) - len(todo)} already on disk, {len(todo)} to download, "
          f"{len(missing)} IDs have no image in the zip")
    if missing:
        (out.parent / "missing_images.txt").write_text("\n".join(missing) + "\n")
    if args.dry_run:
        return

    local = threading.local()
    done, failed, t0 = 0, [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_entry, signed, info, out / f"{Path(info.filename).stem}.jpg", local): info
                   for info in todo}
        for fut in as_completed(futures):
            try:
                fut.result()
                done += 1
            except Exception as e:  # keep going; report at the end
                failed.append(f"{futures[fut].filename}\t{e}")
            if (done + len(failed)) % 500 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[download] {done}/{len(todo)} ok, {len(failed)} failed, {rate:.1f} img/s")
    print(f"[done] {done} downloaded, {len(failed)} failed in {time.time() - t0:.0f}s -> {out}")
    if failed:
        (out.parent / "failed_images.txt").write_text("\n".join(failed) + "\n")
        print(f"[done] failures listed in {out.parent / 'failed_images.txt'} (re-run to retry)")


if __name__ == "__main__":
    main()
