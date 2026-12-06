"""Download only the OptiTrack mocap CSVs from the Cornell handover dataset (Zenodo 7767535),
without downloading the whole 8.9 GB zip (reads just the needed parts over HTTP).

  pip install remotezip
  python -m armmap.get_cornell list                       # what is inside, per pair
  python -m armmap.get_cornell get --pair P07_P08         # one pair -> data/
  python -m armmap.get_cornell get --all                  # every pair's global-frame CSVs

If remotezip fails (server refuses partial downloads), download the full zip from
https://zenodo.org/records/7767535 and run:  python -m armmap.get_cornell get --zip <file.zip> --pair P07_P08
"""
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path

URL = "https://zenodo.org/records/7767535/files/Bimanual%20Handovers%20Dataset.zip?download=1"
WANT = "OptiTrack_Global_Frame"


def open_zip(local=None):
    if local:
        return zipfile.ZipFile(local)
    from remotezip import RemoteZip
    return RemoteZip(URL)


def pair_of(name):
    for part in Path(name).parts:
        if part.startswith("P") and "_P" in part and "." not in part:
            return part
    return "?"


def cmd_list(z):
    info = z.infolist()
    by = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i in info:
        if i.is_dir():
            continue
        folder = Path(i.filename).parent.name
        s = by[pair_of(i.filename)][folder]
        s[0] += 1
        s[1] += i.file_size
    total = sum(i.file_size for i in info)
    print(f"{len(info)} entries, {total / 1e9:.2f} GB uncompressed")
    for p in sorted(by):
        print(p)
        for f, (n, b) in sorted(by[p].items()):
            print(f"    {f:28s} {n:4d} files  {b / 1e6:9.1f} MB")
    others = [i.filename for i in info if pair_of(i.filename) == "?" and not i.is_dir()]
    if others:
        print("other files:", others[:10])


def cmd_get(z, pair=None, out="data", all_pairs=False):
    out = Path(out)
    sel = [i for i in z.infolist() if not i.is_dir() and (
        (WANT in i.filename and i.filename.lower().endswith(".csv")
         and (all_pairs or pair_of(i.filename) == pair))
        or "anthropomorphic" in i.filename.lower())]
    if not sel:
        print("nothing matched; run 'list' to see the pair names")
        return
    mb = sum(i.file_size for i in sel) / 1e6
    print(f"extracting {len(sel)} files ({mb:.1f} MB) to {out.resolve()}")
    for k, i in enumerate(sel, 1):
        z.extract(i, out)
        print(f"  [{k}/{len(sel)}] {i.filename}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "get"])
    ap.add_argument("--pair", default=None, help="e.g. P07_P08")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--zip", default=None, help="use a local copy of the zip instead")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    with open_zip(a.zip) as z:
        if a.cmd == "list":
            cmd_list(z)
        else:
            cmd_get(z, a.pair, a.out, a.all)