"""Collect extra training audio for the five animals and the background class.

    uv run --no-sync python scripts/fetch_extra.py --seed data/seed --out data/extra \
        --urbansound "/path/to/UrbanSound8K_mini"

Sources:
- FSD50K (CC-licensed Freesound clips, Hugging Face mirror Fhrozen/FSD50k).
  Dog: Dog label. Cat: Cat + Meow. Rooster: Chicken_and_rooster with a rooster
  keyword in the title/tags. Cow and sheep: the Livestock label plus a cow or
  sheep keyword (FSD50K has no separate cow/sheep labels). Clips that also
  carry non-animal labels are skipped; at most 12 clips per uploader.
- ESC-50 folds 1-3, classes other than our five animals -> background.
  Folds 4-5 are left out because the validation/test soundscapes use them.
- UrbanSound8K (optional, local copy): dog_bark -> dog, other classes -> background.

Every clip whose Freesound ID also appears in the seed set is dropped, so no
extra clip duplicates a validation/test recording. Writes data/extra/<class>/
and data/extra/manifest.csv (source, Freesound ID, uploader, license).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main"
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
TARGETS = {"dog", "cat", "sheep", "cow", "rooster"}
ANIMAL_OK = {"Animal", "Domestic_animals_and_pets", "Livestock_and_farm_animals_and_working_animals",
             "Fowl", "Dog", "Bark", "Cat", "Meow", "Chicken_and_rooster"}
COW = r"\b(cow|cows|moo|mooing|cattle|bull|calf|vache)\b"
SHEEP = r"\b(sheep|bleat|bleating|lamb|lambs|ewe|baa|mouton)\b"
ROOSTER = r"\b(rooster|roosters|cock|cockerel|crowing|cock a doodle doo|cockadoodledoo|kikeriki|cocorico|gallo)\b"
OTHER_ANIMALS = r"\b(goat|pig|horse|donkey|dog|cat|duck|goose|turkey|hen|hens|chick|chicks|gravel|footsteps)\b"
PER_UPLOADER = 12


def fetch(url: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    return dst


def seed_ids(seed: Path) -> set[str]:
    return {p.name.split("-")[1] for p in seed.rglob("*.wav") if p.name.count("-") >= 3}


def select_fsd50k(cache: Path) -> dict[str, list[tuple[str, str, dict]]]:
    labels, info = [], {}
    for split in ("dev", "eval"):
        path = fetch(f"{HF}/labels/{split}.csv", cache / f"{split}.csv")
        labels += [(r["fname"], set(r["labels"].split(",")), split) for r in csv.DictReader(open(path))]
        info.update(json.load(open(fetch(f"{HF}/metadata/{split}_clips_info_FSD50K.json",
                                         cache / f"{split}_info.json"))))
    found = collections.defaultdict(list)
    for fname, labs, split in labels:
        if not labs <= ANIMAL_OK:
            continue
        meta = info.get(fname, {})
        text = (meta.get("title", "") + " " + " ".join(meta.get("tags", []))).lower().replace("_", " ").replace("-", " ")
        animal = None
        if "Dog" in labs and not labs & {"Cat", "Livestock_and_farm_animals_and_working_animals", "Fowl"}:
            animal = "dog"
        elif {"Cat", "Meow"} <= labs and "Dog" not in labs:
            animal = "cat"
        elif ("Livestock_and_farm_animals_and_working_animals" in labs and "Fowl" not in labs
              and not re.search(OTHER_ANIMALS, text)):
            cow, sheep = re.search(COW, text), re.search(SHEEP, text)
            animal = "cow" if cow and not sheep else "sheep" if sheep and not cow else None
        elif "Chicken_and_rooster" in labs and re.search(ROOSTER, text) and not re.search(OTHER_ANIMALS, text):
            animal = "rooster"
        if animal:
            found[animal].append((fname, split, meta))
    capped = {}
    for animal, clips in found.items():
        per = collections.Counter()
        capped[animal] = []
        for fname, split, meta in sorted(clips, key=lambda c: int(c[0])):
            if per[meta.get("uploader", "?")] < PER_UPLOADER:
                per[meta.get("uploader", "?")] += 1
                capped[animal].append((fname, split, meta))
    return capped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--urbansound", type=Path, help="UrbanSound8K folder with audio/ and metadata/")
    args = ap.parse_args()
    cache = args.out / "_cache"
    banned = seed_ids(args.seed)
    manifest = []

    selected = select_fsd50k(cache)
    jobs = []
    for animal, clips in selected.items():
        for fname, split, meta in clips:
            if fname in banned:
                continue
            dst = args.out / animal / f"fsd50k-{fname}.wav"
            jobs.append((f"{HF}/clips/{split}/{fname}.wav", dst))
            manifest.append(("fsd50k", animal, fname, meta.get("uploader", ""), meta.get("license", ""), dst.name))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: fetch(*j), jobs))
    print(f"FSD50K: {len(jobs)} clips")

    esc_zip = fetch(ESC50_URL, cache / "ESC-50-master.zip")
    with zipfile.ZipFile(esc_zip) as z:
        meta = list(csv.DictReader(z.read("ESC-50-master/meta/esc50.csv").decode().splitlines()))
        n = 0
        for r in meta:
            if r["fold"] in {"1", "2", "3"} and r["category"] not in TARGETS | {"rooster"} \
                    and r["src_file"] not in banned:
                dst = args.out / "others" / f"esc50-{r['filename']}"
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(z.read(f"ESC-50-master/audio/{r['filename']}"))
                manifest.append(("esc50", "others", r["src_file"], "", "see ESC-50 README", dst.name))
                n += 1
    print(f"ESC-50 background (folds 1-3): {n} clips")

    if args.urbansound:
        rows = list(csv.DictReader(open(args.urbansound / "metadata" / "UrbanSound8K.csv")))
        n = collections.Counter()
        for r in rows:
            src = args.urbansound / "audio" / f"fold{r['fold']}" / r["slice_file_name"]
            if not src.exists() or r["fsID"] in banned:
                continue
            label = "dog" if r["class"] == "dog_bark" else "others"
            if label == "others" and n["others"] >= 600:     # enough background
                continue
            dst = args.out / label / f"us8k-{r['slice_file_name']}"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
            manifest.append(("urbansound8k", label, r["fsID"], "", "CC BY-NC 3.0", dst.name))
            n[label] += 1
        print(f"UrbanSound8K: {dict(n)}")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "class", "freesound_id", "uploader", "license", "file"])
        w.writerows(manifest)
    counts = collections.Counter(m[1] for m in manifest)
    print("total per class:", dict(counts))


if __name__ == "__main__":
    main()
