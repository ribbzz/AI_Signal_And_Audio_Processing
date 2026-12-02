"""Fetch the data everyone needs into data/ (not tracked by git).

    uv run python scripts/download_data.py --seed "/path/to/Support de cours/project/dataset"
    uv run python scripts/download_data.py --esc50          # full ESC-50 (~600 MB)

--seed copies the course's seed dataset to data/seed/.
--esc50 downloads ESC-50 to data/raw/ESC-50-master/ (extra background clips).
Owner: Amjad. Add Freesound / FSD50K sources here so the whole team can
rebuild the same training set with one command.
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def copy_seed(src: Path) -> None:
    dst = DATA / "seed"
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".DS_Store"))
    print(f"seed dataset -> {dst}")


def download_esc50() -> None:
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "ESC-50-master.zip"
    if not zpath.exists():
        print(f"downloading {ESC50_URL} ...")
        urllib.request.urlretrieve(ESC50_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    print(f"ESC-50 -> {raw / 'ESC-50-master'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=Path, help="path to the course's project/dataset folder")
    ap.add_argument("--esc50", action="store_true")
    args = ap.parse_args()
    if not (args.seed or args.esc50):
        ap.error("nothing to do: pass --seed and/or --esc50")
    if args.seed:
        copy_seed(args.seed)
    if args.esc50:
        download_esc50()


if __name__ == "__main__":
    main()
