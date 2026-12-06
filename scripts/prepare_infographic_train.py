"""Build the ViInfographicVQA single-image train/val files (data/infographic/single_{train,val}.jsonl).

Only text columns are read from the parquet shards (over HTTP range requests); images come from the repo's loose
images/ folder, which avoids downloading ~8.7 GB of image parquet.

Val is split off train BY IMAGE, so no image is in both. Train/val images whose decoded pixels equal a test image are
dropped (the file names are already disjoint).

  python scripts/prepare_infographic_train.py
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "VLAI-AIVN/ViInfographicVQA"
REVISION = "587be24db1adaeef8e090f0699522cd99af147f8"  # pinned: keeps train/val identical across machines
COLUMNS = ["question_id", "images_paths", "image_type", "answer_source", "element", "question", "answer"]


def read_rows(fs, name):
    import pyarrow.parquet as pq

    with fs.open(f"datasets/{REPO}@{REVISION}/{name}") as f:
        return pq.ParquetFile(f).read(columns=COLUMNS).to_pylist()


def pixel_hash(path):
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def split_by_image(rows, val_frac, seed):
    """Deterministic split on sorted image names. Returns (train_rows, val_rows)."""
    images = sorted({r["images_paths"][0] for r in rows})
    random.Random(seed).shuffle(images)
    val_images = set(images[: round(len(images) * val_frac)])
    return ([r for r in rows if r["images_paths"][0] not in val_images],
            [r for r in rows if r["images_paths"][0] in val_images])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "data" / "infographic"))
    args = p.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("unset HF_HUB_OFFLINE: this script downloads from the Hub")
    from huggingface_hub import HfApi, HfFileSystem, snapshot_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO, revision=REVISION).siblings)
    rows = [r for f in files if f.startswith("data/single_train-") for r in read_rows(fs, f)]
    test_names = {n for f in files if f.startswith(("data/single_test-", "data/multi_test-"))
                  for r in read_rows(fs, f) for n in r["images_paths"]}
    train_names = {r["images_paths"][0] for r in rows}
    if train_names & test_names:
        raise SystemExit(f"{len(train_names & test_names)} train image names also appear in test")
    print(f"{len(rows)} train QA on {len(train_names)} images; {len(test_names)} test images", flush=True)

    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=out,
                      allow_patterns=[f"images/{n}" for n in sorted(train_names | test_names)])
    img = out / "images"
    test_hashes = {pixel_hash(img / n) for n in test_names}
    leaked = {n for n in train_names if pixel_hash(img / n) in test_hashes}
    rows = [r for r in rows if r["images_paths"][0] not in leaked]
    print(f"dropped {len(leaked)} train images identical to a test image")

    train, val = split_by_image(rows, args.val_frac, args.split_seed)
    for name, part in (("train", train), ("val", val)):
        part = sorted(part, key=lambda r: int(r["question_id"]))
        with open(out / f"single_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
        print(f"single_{name}: {len(part)} QA, {len({r['images_paths'][0] for r in part})} images")
    (out / "single_split.json").write_text(json.dumps(
        {"repo": REPO, "revision": REVISION, "val_frac": args.val_frac, "split_seed": args.split_seed,
         "dropped_images": sorted(leaked), "n_train": len(train), "n_val": len(val)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
