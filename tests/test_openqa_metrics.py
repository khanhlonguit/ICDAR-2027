import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viloop.eval import openqa_metrics as M  # noqa: E402
from viloop.models.qwen_vl import build_messages  # noqa: E402


def test_infographic_anls_official():
    assert M.infographic_anls("Nam Bộ", "nam bộ.", multi=False) == 1.0
    assert M.infographic_anls("15.874; 188.678", '"15.874; 188.678"', multi=True) == 1.0
    assert M.infographic_anls("hà nội", "thành phố hồ chí minh", multi=False) == 0.0
    assert M.infographic_acc("Nam Bộ", "<nam bộ>")


def test_parse_answer():
    assert M.parse_answer("Question: x\nAnswer: 42") == "42"
    assert M.parse_answer("  42 ") == "42"


def test_short_answer_metrics_take_max_over_refs():
    refs = ["nhà thuốc", "nhà thuốc an khang"]
    assert M.exact_match("Nhà thuốc.", refs) == 1.0
    assert M.token_f1("nhà thuốc an", refs) > 0.85
    assert abs(M.anls("nha thuoc", ["nhà thuốc"]) - 7 / 9) < 1e-9  # missing diacritics: 2 edits out of 9 chars
    assert M.anls("hà nội", ["thành phố hồ chí minh"]) == 0.0
    assert M.anls("nhà thuốc", refs) == 1.0


def test_generation_metrics_perfect_match():
    out = M.generation_metrics({"1": "có năm con tàu", "2": "màu đỏ"}, {"1": ["có năm con tàu"], "2": ["màu đỏ"]})
    assert out["bleu1"] > 0.99 and out["rouge_l"] > 0.99


def test_build_messages_order():
    m = build_messages(2, "Q", system="S", image_first=True)
    assert m[0]["role"] == "system" and [c["type"] for c in m[1]["content"]] == ["image", "image", "text"]
    m = build_messages(1, "Q")
    assert len(m) == 1 and [c["type"] for c in m[0]["content"]] == ["text", "image"]
