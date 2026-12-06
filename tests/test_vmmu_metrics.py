import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viloop.eval.vmmu_metrics import extract_answer, is_correct, summarize  # noqa: E402
from viloop.models.qwen_vl import smart_resize  # noqa: E402


def test_extract_last_single_letter_brace():
    assert extract_answer("Ví dụ {Z}... vậy đáp án là {B}", False) == "B"
    assert extract_answer("set {x+1} then answer {C}", False) == "C"
    assert extract_answer("no braces here", False) is None
    assert extract_answer("only {long text}", False) is None


def test_extract_multiple_question_keeps_full_brace():
    assert extract_answer("answers {A, C}", True) == "A, C"
    assert is_correct("A, C", "AC")


def test_normalized_match():
    assert is_correct("b", "B")
    assert is_correct("(C)", "C")
    assert not is_correct(None, "A")
    assert not is_correct("A", "B")


def test_summary_mean_is_macro():
    recs = [{"subject": "Math", "correct": True, "extracted": "A"}] * 3 + [
        {"subject": "IQTest", "correct": False, "extracted": None}
    ]
    s = summarize(recs, n_boot=50)
    assert s["overall_acc"] == 75.0
    assert s["mean_acc"] == 50.0
    assert s["extraction_rate"] == 75.0


def test_smart_resize_bounds():
    h, w = smart_resize(3000, 2000, 256 * 28 * 28, 1280 * 28 * 28)
    assert h % 28 == 0 and w % 28 == 0 and h * w <= 1280 * 28 * 28
    h, w = smart_resize(100, 100, 256 * 28 * 28, 1280 * 28 * 28)
    assert h * w >= 256 * 28 * 28
