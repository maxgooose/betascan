"""Read The Way Up dataset (Zenodo 15196867, one 21 GB zip) without downloading all of it.

Zenodo serves byte ranges, so zipfile can read the central directory and single members
over HTTP. List the archive, then pull only what you need (labels first, a few videos later).

    python scripts/wayup_fetch.py list                      # every member, grouped
    python scripts/wayup_fetch.py get "*.json" "*.csv"      # members matching globs -> data/wayup/
    python scripts/wayup_fetch.py get "*/video_03*" --out data/wayup
"""
import argparse
import fnmatch
import io
import os
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict

URL = "https://zenodo.org/api/records/15196867/files/dataset.zip/content"
UA = "betascan-research/0.1"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a small block cache."""

    def __init__(self, url, block=4 << 20, max_blocks=64):
        self.url, self.block, self.max_blocks = url, block, max_blocks
        self.pos, self.cache, self.requests = 0, {}, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get_block(self, i):
        if i in self.cache:
            return self.cache[i]
        start = i * self.block
        end = min(start + self.block, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f"expected 206, got {r.status}")
                    data = r.read()
                break
            except Exception as e:  # network hiccup: back off and retry
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        self.requests += 1
        if len(self.cache) >= self.max_blocks:
            self.cache.pop(next(iter(self.cache)))
        self.cache[i] = data
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.block)
            chunk = self._get_block(i)[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def cmd_list(zf, args):
    infos = zf.infolist()
    print(f"{len(infos)} members, {human(sum(i.file_size for i in infos))} uncompressed")
    groups = defaultdict(lambda: [0, 0])
    for i in infos:
        parts = i.filename.split("/")
        key = "/".join(parts[: args.depth]) if len(parts) > args.depth else os.path.dirname(i.filename) or "."
        ext = os.path.splitext(i.filename)[1].lower() or "(dir)"
        groups[(key, ext)][0] += 1
        groups[(key, ext)][1] += i.file_size
    for (key, ext), (cnt, size) in sorted(groups.items()):
        print(f"  {key:<60} {ext:<8} {cnt:>6} files {human(size):>10}")
    if args.all:
        for i in infos:
            print(f"{i.file_size:>14,}  {i.filename}")


def cmd_get(zf, args):
    out = os.path.abspath(args.out)
    picked = [i for i in zf.infolist() if not i.is_dir() and any(fnmatch.fnmatch(i.filename, p) for p in args.patterns)]
    print(f"{len(picked)} members match, {human(sum(i.file_size for i in picked))}")
    for i in picked:
        dest = os.path.abspath(os.path.join(out, i.filename))
        if not dest.startswith(out + os.sep):  # zip-slip guard
            print(f"  skip unsafe path {i.filename}")
            continue
        if os.path.exists(dest) and os.path.getsize(dest) == i.file_size:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zf.open(i) as src, open(dest + ".part", "wb") as dst:
            while True:
                buf = src.read(8 << 20)
                if not buf:
                    break
                dst.write(buf)
        os.replace(dest + ".part", dest)
        print(f"  {human(i.file_size):>10}  {i.filename}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--depth", type=int, default=2, help="group by this many path components")
    p.add_argument("--all", action="store_true", help="also print every member")
    p = sub.add_parser("get")
    p.add_argument("patterns", nargs="+", help="fnmatch globs on member paths")
    p.add_argument("--out", default="data/wayup")
    args = ap.parse_args()

    f = HttpRangeFile(URL)
    zf = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    {"list": cmd_list, "get": cmd_get}[args.cmd](zf, args)
    print(f"[{f.requests} range requests]", file=sys.stderr)


if __name__ == "__main__":
    main()
