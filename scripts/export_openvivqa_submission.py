"""Turn OpenViVQA test predictions into CodaLab submission files (VLSP 2023 ViVRC, competition 15212).

The exact required file name/structure is only visible on CodaLab after sign-in, so two common forms are written:
  submission/vlsp2023_test_data.json   the official test file with every "your answer" replaced by our prediction
  submission/results.json              flat {annotation_key: answer}
and each is also zipped on its own (CodaLab expects a zip). Check Participate > Submit for which one is expected.

Predictions are lowercased and punctuation is space-separated, matching the dataset's answer preprocessing.

  python scripts/export_openvivqa_submission.py results/openvivqa_test/qwen25vl3b_base
"""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from viloop.eval.openqa_metrics import caption_tokenize  # noqa: E402
from viloop.eval.runlog import load_jsonl  # noqa: E402


def main():
    run_dir = Path(sys.argv[1])
    test = json.loads((ROOT / "data/openvivqa/vlsp2023_test_data.json").read_text(encoding="utf-8"))
    preds = {r["id"]: caption_tokenize(r["prediction"]) for r in load_jsonl(run_dir / "predictions.jsonl")}

    missing = [k for k in test["annotations"] if k not in preds]
    if missing:
        sys.exit(f"{len(missing)} of {len(test['annotations'])} test questions have no prediction; finish the run first")

    out = run_dir / "submission"
    out.mkdir(exist_ok=True)
    for key, ann in test["annotations"].items():
        ann["answer"] = preds[key]
    files = {
        "vlsp2023_test_data.json": test,
        "results.json": {key: preds[key] for key in test["annotations"]},
    }
    for name, obj in files.items():
        path = out / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        with zipfile.ZipFile(path.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(path, arcname=name)
        print("wrote", path, "and", path.with_suffix(".zip"))
    print(f"{len(preds)} answers, {sum(not v for v in preds.values())} empty")


if __name__ == "__main__":
    main()
