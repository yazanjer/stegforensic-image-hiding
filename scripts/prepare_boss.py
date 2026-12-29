"""BOSSbase 1.01 (10,000 grey 512 x 512 PGM images) as an extra cover source for testing only.

  python scripts/prepare_boss.py --data /workspace/data [--count 1000]

Downloads the archive, keeps the first ``count`` files in sorted order under <data>/boss/
(PGM, unchanged) and writes splits/boss.txt. Pillow's convert("RGB") replicates the grey
plane, so a BOSSbase cover enters the hiding networks as R = G = B. If every mirror fails
the split is not written and the BOSSbase rows are reported as unavailable.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import zipfile

URLS = ["https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip",
        "http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--count", type=int, default=1000)
    a = ap.parse_args()
    split = os.path.join(a.data, "splits", "boss.txt")
    if os.path.exists(split):
        print("boss split present")
        return 0
    tmp = os.path.join(os.environ.get("WORK", "/workspace"), "tmp")
    os.makedirs(tmp, exist_ok=True)
    z = os.path.join(tmp, "BOSSbase_1.01.zip")
    ok = os.path.exists(z)
    for u in URLS:
        if ok:
            break
        r = subprocess.run(["curl", "-fL", "--retry", "3", "--connect-timeout", "30", "-o", z + ".part", u])
        if r.returncode == 0:
            os.replace(z + ".part", z)
            ok = True
    if not ok:
        print("BOSSbase download failed on every mirror; BOSSbase rows will be reported as unavailable")
        return 1
    out = os.path.join(a.data, "boss")
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".pgm"))[: a.count]
        h = hashlib.sha1()
        for n in names:
            dst = os.path.join(out, os.path.basename(n))
            if not os.path.exists(dst):
                with zf.open(n) as src, open(dst, "wb") as fh:
                    fh.write(src.read())
            h.update(os.path.basename(n).encode())
    with open(split, "w") as fh:
        fh.writelines(f"boss/{os.path.basename(n)}\n" for n in names)
    print(f"boss: {len(names)} images, list sha1 {h.hexdigest()}")
    os.remove(z)
    return 0


if __name__ == "__main__":
    sys.exit(main())
