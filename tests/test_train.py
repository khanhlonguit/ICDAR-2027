import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from viloop.train.core import (answer_loss_sum, epoch_batches, lr_scale, micro_batches, param_groups,  # noqa: E402
                               set_trainable)
from viloop.train.data import IGNORE, Collate  # noqa: E402

IMG, V_START, V_END, PAD = 90, 91, 92, 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # the fast linear-attention kernels exist only on GPU


def collate(examples):
    return {k: v.to(DEV) for k, v in Collate(PAD)(examples).items()}



@pytest.fixture
def model():
    """Random 4-layer Qwen3.5 (3 linear-attention + 1 full-attention layers), same module classes as the real one."""
    q = pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    cfg = q.Qwen3_5Config(
        text_config=dict(
            vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
            linear_num_value_heads=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 0],
                                 mrope_interleaved=True, partial_rotary_factor=0.25)),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32, patch_size=4,
                           spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16,
                           deepstack_visual_indexes=[]),
        image_token_id=IMG, vision_start_token_id=V_START, vision_end_token_id=V_END, tie_word_embeddings=True)
    torch.manual_seed(0)
    return Qwen3_5ForConditionalGeneration(cfg).float().to(DEV)


def example(grid, question, answer, seed):
    """grid = (h, w) in patches; image tokens = h*w/4."""
    h, w = grid
    prompt = [V_START] + [IMG] * (h * w // 4) + [V_END] + question
    types = [0] + [1] * (h * w // 4) + [0] * (1 + len(question) + len(answer))
    return {"input_ids": torch.tensor(prompt + answer), "labels": torch.tensor([IGNORE] * len(prompt) + answer),
            "mm_token_type_ids": torch.tensor(types), "image_grid_thw": torch.tensor([[1, h, w]]),
            "pixel_values": torch.randn(h * w, 3 * 2 * 4 * 4, generator=torch.Generator().manual_seed(seed))}


EXAMPLES = [example((4, 4), [5, 6, 7], [8, 9], 1), example((4, 8), [5, 6, 7, 10, 11], [12, 13, 14], 2)]


def test_loss_matches_full_logits(model):
    batch = collate(EXAMPLES[:1])
    s, n = answer_loss_sum(model, batch)
    assert n == 2
    ref = model(**batch, use_cache=False).loss
    assert torch.allclose(s / n, ref, atol=1e-5)


def test_padding_does_not_change_the_loss(model):
    model.eval()
    joint, n = answer_loss_sum(model, collate(EXAMPLES))
    single = [answer_loss_sum(model, collate([e])) for e in EXAMPLES]
    assert n == sum(k for _, k in single) == 5
    assert torch.allclose(joint, sum(s for s, _ in single), atol=1e-3)


def test_micro_batching_gives_the_same_gradient(model):
    set_trainable(model)
    w = model.model.language_model.layers[0].mlp.up_proj.weight

    def grad(batches):
        model.zero_grad()
        for b in batches:
            (answer_loss_sum(model, b)[0] / 5).backward()
        return w.grad.clone()

    assert torch.allclose(grad([collate(EXAMPLES)]), grad([collate([e]) for e in EXAMPLES]), atol=1e-4)


def test_vision_is_frozen_and_training_reduces_the_loss(model):
    set_trainable(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    vision = [p.clone() for p in model.model.visual.parameters()]
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-2)
    batch, losses = collate(EXAMPLES), []
    for _ in range(30):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            s, n = answer_loss_sum(model, batch)
        (s / n).backward()
        opt.step()
        opt.zero_grad()
        losses.append(s.item() / n)
    assert losses[-1] < 0.2 * losses[0]
    assert all(torch.equal(a, b) for a, b in zip(vision, model.model.visual.parameters()))
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_param_groups_cover_every_trainable_parameter_once(model):
    set_trainable(model)
    groups = param_groups(model, 0.01)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(p.requires_grad for p in model.parameters())
    assert all(p.ndim >= 2 for p in groups[0]["params"])


def test_batches_are_deterministic_and_resumable():
    a, b = epoch_batches(21, 4, seed=0, epoch=0), epoch_batches(21, 4, seed=0, epoch=1)
    assert a == epoch_batches(21, 4, seed=0, epoch=0) and a != b
    assert len(a) == 5 and len({i for x in a for i in x}) == 20
    assert micro_batches(a, 3) == [m for x in a for m in (x[:3], x[3:])]


def test_lr_schedule():
    assert lr_scale(0, 100, 10) == pytest.approx(0.1) and lr_scale(9, 100, 10) == 1.0
    assert lr_scale(10, 100, 10) == 1.0 and lr_scale(100, 100, 10) == pytest.approx(0.1)


def test_split_by_image_is_disjoint_and_stable():
    from prepare_infographic_train import split_by_image

    rows = [{"question_id": str(i), "images_paths": [f"{i // 3}.jpg"]} for i in range(60)]
    train, val = split_by_image(rows, 0.1, 0)
    images = lambda rs: {r["images_paths"][0] for r in rs}  # noqa: E731
    assert not images(train) & images(val) and len(images(val)) == 2 and len(train) + len(val) == 60
    assert split_by_image(rows[::-1], 0.1, 0)[1] == val[::-1]
