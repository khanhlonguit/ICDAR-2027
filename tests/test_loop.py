import pytest
import torch
from test_train import DEV, EXAMPLES, collate, model  # noqa: F401

from viloop.models.loop import DecoderLoop


def run(m, upto=None, **kw):
    b = collate([EXAMPLES[0]])
    b.pop("labels")
    b.pop("attention_mask", None)
    if upto:
        b["input_ids"], b["mm_token_type_ids"] = b["input_ids"][:, :upto], b["mm_token_type_ids"][:, :upto]
    return m(**b, **kw)


@torch.no_grad()
def test_k1_is_the_original_model(model):  # noqa: F811
    model.eval()
    ref = run(model, use_cache=False).logits
    for mode in ("naive", "damped"):
        loop = DecoderLoop(model, 1, 2, 1, mode)
        assert torch.equal(run(model, use_cache=False).logits, ref)
        loop.remove()
    assert torch.equal(run(model, use_cache=False).logits, ref)


@torch.no_grad()
@pytest.mark.parametrize("window", [(0, 2), (1, 3), (0, 4)])
@pytest.mark.parametrize("k,mode", [(2, "naive"), (2, "damped"), (3, "damped")])
def test_exact_cache_matches_full_forward(model, window, k, mode):  # noqa: F811
    model.eval()
    ref = run(model, use_cache=False).logits
    DecoderLoop(model, *window, k, mode, "exact")
    full = run(model, use_cache=False).logits
    assert not torch.allclose(full, ref, atol=1e-3)
    n = full.shape[1]
    out = run(model, upto=n - 2, use_cache=True)
    got, ids = [out.logits[:, -1]], collate([EXAMPLES[0]])["input_ids"]
    for t in range(n - 2, n):
        out = model(input_ids=ids[:, t:t + 1], past_key_values=out.past_key_values, use_cache=True)
        got.append(out.logits[:, -1])
        assert out.past_key_values.get_seq_length() == t + 1
    assert torch.allclose(torch.stack(got, 1), full[:, n - 3:], atol=1e-3)


@torch.no_grad()
def test_damped_matches_manual_euler(model):  # noqa: F811
    model.eval()
    layers, seen, kw = model.model.language_model.layers, {}, {}

    def capture(store, key):
        return lambda m, a, k: store.__setitem__(key, (a[0], k))

    loop = DecoderLoop(model, 1, 2, 2, "damped")
    h = layers[3].register_forward_pre_hook(capture(seen, 3), with_kwargs=True)
    run(model, use_cache=False)
    h.remove()
    loop.remove()
    hooks = [layers[i].register_forward_pre_hook(capture(kw, i), with_kwargs=True) for i in (1, 2)]
    run(model, use_cache=False)
    for h in hooks:
        h.remove()
    x, args = kw[1][0], (kw[1][1], kw[2][1])
    for _ in range(2):
        x = x + 0.5 * (layers[2](layers[1](x, **args[0]), **args[1]) - x)
    assert torch.allclose(x, seen[3][0], atol=1e-5)


@torch.no_grad()
def test_last_cache_grows_by_one_token(model):  # noqa: F811
    model.eval()
    DecoderLoop(model, 0, 4, 3, "damped", "last")
    out = run(model, use_cache=True)
    n = out.past_key_values.get_seq_length()
    out = model(input_ids=torch.tensor([[5]], device=DEV), past_key_values=out.past_key_values, use_cache=True)
    assert out.past_key_values.get_seq_length() == n + 1 and torch.isfinite(out.logits).all()
