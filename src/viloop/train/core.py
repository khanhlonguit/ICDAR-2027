"""Training pieces kept separate from the script so they can be unit-tested on a tiny CPU model."""

import math

import torch
import torch.nn.functional as F

from viloop.train.data import IGNORE


def answer_loss_sum(model, batch):
    """(summed cross-entropy, number of target tokens). Logits are computed at target positions only: with a 248k
    vocabulary, full-sequence logits would cost over 1 GB per sample."""
    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    hidden = model.model(**inputs, use_cache=False).last_hidden_state
    keep = labels[:, 1:] != IGNORE
    logits = model.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), labels[:, 1:][keep], reduction="sum"), int(keep.sum())


def set_trainable(model, train_vision=False, train_embeddings=True):
    """Language model trainable; vision encoder + merger frozen by default (project rule: gains must come from the
    decoder). Frozen vision weights are cast to bf16 to save memory."""
    model.requires_grad_(True)
    model.model.visual.requires_grad_(train_vision)
    if not train_embeddings:
        if not model.config.tie_word_embeddings:
            raise ValueError("freezing embeddings is only defined for tied embeddings")
        model.get_input_embeddings().weight.requires_grad_(False)
    if not train_vision:
        for p in model.model.visual.parameters():  # parameters only: rotary buffers must stay fp32
            p.data = p.data.to(torch.bfloat16)


def param_groups(model, weight_decay):
    """No weight decay on 1-D parameters (norms, biases, A_log, dt_bias) or embeddings."""
    emb = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
    decay, no_decay = [], []
    for p in model.parameters():  # yields tied weights once
        if p.requires_grad:
            (no_decay if p.ndim < 2 or id(p) in emb else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_scale(step, total, warmup, min_ratio=0.1):
    """Linear warmup then cosine to min_ratio; `step` counts from 0."""
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def epoch_batches(n, batch_size, seed, epoch):
    """Index lists, one per optimizer step (incomplete last batch dropped). The order depends only on (seed, epoch), so
    a resumed run and every compared system see the same batches."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100_003 + epoch)).tolist()
    return [order[i : i + batch_size] for i in range(0, n - batch_size + 1, batch_size)]


def micro_batches(batches, micro):
    """Split each optimizer-step batch into micro-batches, flattened for a DataLoader batch_sampler."""
    return [b[i : i + micro] for b in batches for i in range(0, len(b), micro)]
