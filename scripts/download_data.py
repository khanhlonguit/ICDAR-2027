"""Download benchmark files into data/<name>/ (git-ignored).

  python scripts/download_data.py vitextvqa openvivqa infographic
  python scripts/download_data.py infographic --with-train   # also train splits (large)

VMMU is loaded directly through `datasets` (see src/viloop/data/vmmu.py).
"""

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SOURCES = {
    # Single repo with test answers public; images referenced by filename under images/.
    "infographic": ("VLAI-AIVN/ViInfographicVQA", ["data/single_test-*.parquet", "data/multi_test-*.parquet"]),
    # Official ViTextVQA (gated: accept the terms on the HF page, then `hf auth login`). Test answers in *_test_gt.json.
    "vitextvqa": ("minhquan6203/ViTextVQA", ["README.md", "ViTextVQA_dev.json", "ViTextVQA_test.json",
                                             "ViTextVQA_test_gt.json", "ViTextVQA_images.zip"]),
    # Official test answers are hidden (CodaLab), so dev is our evaluation split.
    "openvivqa": ("uitnlp/OpenViVQA-dataset", ["vlsp2023_dev_data.json", "vlsp2023_test_data.json", "dev-images.zip",
                                               "test-images.zip"]),
}
# Local folder under data/ when it differs from the benchmark name.
LOCAL_DIRS = {"vitextvqa": "vitextvqa_official"}
TRAIN_PATTERNS = {
    "infographic": ["data/single_train-*.parquet", "data/multi_train-*.parquet"],
    "openvivqa": ["vlsp2023_train_data.json", "train-images.zip"],
    "vitextvqa": ["ViTextVQA_train.json"],
}


def unzip_once(zip_path):
    marker = zip_path.with_suffix(".unzipped")
    if marker.exists():
        return
    print(f"  unzipping {zip_path.name}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(zip_path.parent)
    marker.touch()


def fetch_infographic_images(out):
    """Parquet rows embed only the first image; multi-image questions need the loose files from images/."""
    import pyarrow.parquet as pq

    names = set()
    for f in (out / "data").glob("multi_*.parquet"):
        for paths in pq.read_table(f, columns=["images_paths"]).column("images_paths").to_pylist():
            names.update(paths)
    print(f"  fetching {len(names)} images referenced by multi-image splits")
    snapshot_download(SOURCES["infographic"][0], repo_type="dataset",
                      allow_patterns=[f"images/{n}" for n in sorted(names)], local_dir=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=sorted(SOURCES))
    p.add_argument("--with-train", action="store_true")
    args = p.parse_args()

    for name in args.names:
        repo, patterns = SOURCES[name]
        if args.with_train:
            patterns = patterns + TRAIN_PATTERNS.get(name, [])
        out = DATA / LOCAL_DIRS.get(name, name)
        print(f"{name}: {repo} -> {out}")
        snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=out)
        for z in out.glob("*.zip"):
            unzip_once(z)
        if name == "infographic":
            fetch_infographic_images(out)


if __name__ == "__main__":
    main()
