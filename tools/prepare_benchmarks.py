"""Download the evaluation benchmarks into data/ in the exact form the code checks (md5 gates).

  ViewSpatial-Bench   git clone of the official repository at the pinned commit -> data/raw/viewspatial/
  3DSRBench           the VLMEvalKit TSV and COCO images from the Hugging Face dataset ccvl/3DSRBench, converted to
                      data/viewpoint/3dsr.json (flipped copies dropped). Image paths are written with the prefix of the
                      machine on which the file was first built, because the reports check this file's md5; the loaders
                      fall back to data/viewpoint/3dsr/images/ when a recorded path does not exist.
  COCO val2017        instances_val2017.json (Figure 1 only) and the Figure 1 photo.

Usage:  python3 tools/prepare_benchmarks.py [--skip-coco]
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VSB_REPO = "https://github.com/ZJU-REAL/ViewSpatial-Bench"
VSB_COMMIT = "2e85a5e41a29e7919b1d326d8aba316661579983"
VSB_MD5 = "b9e6d108ba71a850d92f08f4504b074c"
TDSR_MD5 = "a1dc68b4c211ae50a71472507d03b3ac"
ORIGINAL_PREFIX = "/home/ubuntu/cs230-spatial"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
FIG1 = "000000080153.jpg"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def viewspatial():
    d = ROOT / "data" / "raw" / "viewspatial"
    if not (d / ".git").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", VSB_REPO, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "checkout", "--quiet", VSB_COMMIT], check=True)
    f = d / "eval" / "ViewSpatial-Bench.json"
    assert md5(f) == VSB_MD5, f"unexpected md5 for {f}"
    print("ViewSpatial-Bench:", f)


def threedsr():
    from huggingface_hub import hf_hub_download
    d = ROOT / "data" / "viewpoint"
    tsv = hf_hub_download("ccvl/3DSRBench", "3dsrbench_v1_vlmevalkit.tsv", repo_type="dataset", local_dir=d / "3dsr")
    z = hf_hub_download("ccvl/3DSRBench", "coco_images.zip", repo_type="dataset", local_dir=d / "3dsr")
    if not (d / "3dsr" / "images").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(d / "3dsr" / "images")
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    files = {os.path.basename(p): p for p in glob.glob(str(d / "3dsr" / "images" / "**" / "*.jpg"), recursive=True)}
    items = []
    for r in rows:
        if r["index"].endswith("-flip"):
            continue
        img = files.get(os.path.basename(r.get("image_url", "")))
        if img is None:
            continue
        img = ORIGINAL_PREFIX + "/" + str(Path(img).resolve().relative_to(ROOT))
        opts = [r[L] for L in "ABCD" if r.get(L) not in (None, "", "nan")]
        items.append({"id": r["index"], "bench": "3dsr", "task": r["category"], "image": img, "question": r["question"],
                      "options": opts, "answer": "ABCD".index(r["answer"].strip())})
    json.dump(items, open(d / "3dsr.json", "w"))
    got = md5(d / "3dsr.json")
    if got != TDSR_MD5:
        raise SystemExit(f"3DSRBench: {d / '3dsr.json'} has md5 {got}, not {TDSR_MD5} (the file used for the report). "
                         "The dataset revision on the Hugging Face Hub may have changed; obtain the original file with "
                         "the artifacts instead.")
    print("3DSRBench:", d / "3dsr.json", "md5 ok")


def coco():
    ann = ROOT / "data" / "coco" / "annotations" / "instances_val2017.json"
    if not ann.exists():
        z = ROOT / "data" / "coco" / "annotations_trainval2017.zip"
        z.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(COCO_ANN, z)
        with zipfile.ZipFile(z) as f:
            f.extract("annotations/instances_val2017.json", ROOT / "data" / "coco")
    img = ROOT / "data" / "raw" / "coco_val2017" / FIG1
    if not img.exists():
        img.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{FIG1}", img)
    print("COCO:", ann, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-coco", action="store_true")
    a = ap.parse_args()
    viewspatial()
    threedsr()
    if not a.skip_coco:
        coco()


if __name__ == "__main__":
    main()
