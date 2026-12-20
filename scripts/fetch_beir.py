#!/usr/bin/env python3
"""Chunked, resumable, multi-connection downloader for the BEIR zip archives.

The public UKP mirror throttles each TCP connection to roughly 8 KB/s, so a plain
``curl`` needs tens of minutes for the larger collections. This script slices the
file into small byte ranges and downloads them with a thread pool, retrying
individual chunks on failure.

Usage:  python scripts/fetch_beir.py --out data scidocs fiqa
"""
from __future__ import annotations

import argparse
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
CHUNK = 256 * 1024


def head_size(url: str) -> int:
    for _ in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"cannot stat {url}")


def fetch_chunk(url: str, lo: int, hi: int, path: str, tries: int = 6) -> None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as fh:
                while True:
                    buf = r.read(1 << 14)
                    if not buf:
                        break
                    fh.write(buf)
            if os.path.getsize(path) == hi - lo + 1:
                return
        except Exception:
            time.sleep(1 + attempt)
    raise RuntimeError(f"chunk {lo}-{hi} failed")


def download(name: str, out_dir: str, conns: int = 64) -> str:
    url = BASE.format(name=name)
    zpath = os.path.join(out_dir, f"{name}.zip")
    if os.path.exists(zpath):
        try:
            with zipfile.ZipFile(zpath) as z:
                z.testzip()
            print(f"[ok  ] {name} already complete")
            return zpath
        except zipfile.BadZipFile:
            os.remove(zpath)
    total = head_size(url)
    tmp = zpath + ".chunks"
    os.makedirs(tmp, exist_ok=True)
    todo = []
    for lo in range(0, total, CHUNK):
        hi = min(lo + CHUNK, total) - 1
        part = os.path.join(tmp, f"{lo:012d}")
        if not (os.path.exists(part) and os.path.getsize(part) == hi - lo + 1):
            todo.append((lo, hi, part))
    print(f"[get ] {name}: {total/1e6:.1f} MB, {len(todo)} chunks to fetch, {conns} connections", flush=True)
    with ThreadPoolExecutor(max_workers=conns) as pool:
        list(pool.map(lambda a: fetch_chunk(url, *a), todo))
    with open(zpath, "wb") as out:
        for lo in range(0, total, CHUNK):
            with open(os.path.join(tmp, f"{lo:012d}"), "rb") as fh:
                out.write(fh.read())
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    with zipfile.ZipFile(zpath) as z:
        z.testzip()
    print(f"[ok  ] {name}: {os.path.getsize(zpath)/1e6:.1f} MB complete")
    return zpath


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--conns", type=int, default=64)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.names:
        zpath = download(name, args.out, args.conns)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(args.out)
        print(f"[done] {name} extracted")


if __name__ == "__main__":
    main()