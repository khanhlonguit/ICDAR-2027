"""Metrics for the open-ended benchmarks.

- ViInfographicVQA: official ANLS from github.com/duongtruongbinh/ViInfographicVQA (src/common/metrics.py,
  src/inference/{single,multi}/calculate_scores.py). Note it uses Levenshtein.ratio (indel similarity),
  not 1 - normalized edit distance, with threshold 0.5. Single and multi clean predictions slightly differently.
- ViTextVQA: EM and token F1 (official metrics; the paper does not specify normalization, so ours is
  lowercase + whitespace collapse + strip surrounding punctuation), max over reference answers.
  Also standard ANLS (1 - NL, tau 0.5) for cross-benchmark comparison.
- OpenViVQA: BLEU-1..4, ROUGE-L, CIDEr via pycocoevalcap on lowercased, punctuation-separated tokens.
  METEOR is not computed (pycocoevalcap's METEOR needs Java and is English-specific).
"""

import re
import string
from collections import Counter

import Levenshtein


# ---------- ViInfographicVQA (official) ----------

def _official_compute_anls(gt, predict, threshold=0.5):
    p = predict.replace('"', "").rstrip(".").lower()
    g = gt.lower()
    score = Levenshtein.ratio(p, g)
    return score if score >= threshold else 0.0


def _infographic_clean(predict, multi):
    if multi:
        return predict.lower().strip().rstrip(".").replace('"', "")
    return predict.lower().strip().rstrip(".").replace('"', "").rstrip(">").lstrip("<")


def infographic_anls(gt, predict, multi):
    return _official_compute_anls(gt.lower().strip(), _infographic_clean(predict, multi))


def infographic_acc(gt, predict):
    """Official single-image exact-match accuracy (the multi-image script reports ANLS only)."""
    return float(gt.lower().strip() == _infographic_clean(predict, multi=False))


def parse_answer(response):
    """Official ViInfographicVQA post-processing of the raw model output."""
    return response.split("Answer:")[-1].strip() if "Answer:" in response else response.strip()


# ---------- generic short-answer metrics ----------

_PUNCT = string.punctuation + "“”‘’…–—"


def normalize_text(s):
    s = re.sub(r"\s+", " ", str(s).lower()).strip()
    return s.strip(_PUNCT + " ")


def anls(pred, answers, threshold=0.5):
    """Standard ANLS: max over references of 1 - NL if NL < threshold else 0."""
    p = normalize_text(pred)
    best = 0.0
    for a in answers:
        a = normalize_text(a)
        if not a and not p:
            return 1.0
        nl = Levenshtein.distance(p, a) / max(len(p), len(a))
        best = max(best, 1 - nl if nl < threshold else 0.0)
    return best


def exact_match(pred, answers):
    p = normalize_text(pred)
    return float(any(p == normalize_text(a) for a in answers))


def token_f1(pred, answers):
    p_toks = normalize_text(pred).split()
    best = 0.0
    for a in answers:
        a_toks = normalize_text(a).split()
        common = sum((Counter(p_toks) & Counter(a_toks)).values())
        if not p_toks or not a_toks:
            f1 = float(p_toks == a_toks)
        elif common == 0:
            f1 = 0.0
        else:
            prec, rec = common / len(p_toks), common / len(a_toks)
            f1 = 2 * prec * rec / (prec + rec)
        best = max(best, f1)
    return best


# ---------- OpenViVQA (corpus-level generation metrics) ----------

def caption_tokenize(s):
    s = str(s).lower()
    s = re.sub(rf"([{re.escape(_PUNCT)}])", r" \1 ", s)
    return " ".join(s.split())


def generation_metrics(preds, refs):
    """preds: {id: str}; refs: {id: [str, ...]}. Returns BLEU-1..4, ROUGE-L, CIDEr (pycocoevalcap)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    res = {k: [caption_tokenize(v) or "<empty>"] for k, v in preds.items()}
    gts = {k: [caption_tokenize(r) for r in refs[k]] for k in preds}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    rouge, _ = Rouge().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    out = {f"bleu{i + 1}": float(b) for i, b in enumerate(bleu)}
    out.update({"rouge_l": float(rouge), "cider": float(cider)})
    return out
