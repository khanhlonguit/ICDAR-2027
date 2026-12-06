"""Qwen VLM (Qwen2.5-VL, Qwen3.5) loading and single-sample generation (no recurrence yet)."""

import math

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

IMAGE_FACTOR = 28  # Qwen2.5-VL: patch 14 x spatial merge 2 (Qwen3.5 uses 16 x 2 = 32)


def image_factor(model_id):
    """Side in pixels of one image token, read from the model config."""
    v = AutoConfig.from_pretrained(model_id).vision_config
    return v.patch_size * v.spatial_merge_size


def smart_resize(height, width, min_pixels, max_pixels, factor=IMAGE_FACTOR):
    """Same rule as qwen-vl-utils: sides divisible by `factor`, area within [min_pixels, max_pixels]."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def resize_image(image, min_pixels, max_pixels, factor=IMAGE_FACTOR):
    """Resize ourselves so the image-token budget is fixed by our config, not by processor defaults/version."""
    image = image.convert("RGB")
    h, w = smart_resize(image.height, image.width, min_pixels, max_pixels, factor)
    return image if (w, h) == image.size else image.resize((w, h), resample=3)  # bicubic


def pick_dtype(name):
    if name != "auto":
        return getattr(torch, name)
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_qwen_vl(model_id, dtype="auto", attn_implementation="sdpa", device_map="auto"):
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=pick_dtype(dtype), attn_implementation=attn_implementation, device_map=device_map
    ).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def build_messages(n_images, prompt, system=None, image_first=False):
    images = [{"type": "image"}] * n_images
    text = [{"type": "text", "text": prompt}]
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    messages.append({"role": "user", "content": images + text if image_first else text + images})
    return messages


def eos_override(model, processor):
    """Qwen3.5 repos ship no generation_config: the default EOS is <|endoftext|>, so generation would run past the
    <|im_end|> that ends a chat turn. Add it only when missing (Qwen2.5-VL behaviour is unchanged)."""
    eos = model.generation_config.eos_token_id
    eos = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
    end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return {} if end in eos else {"eos_token_id": eos + [end], "pad_token_id": processor.tokenizer.pad_token_id}


@torch.inference_mode()
def generate(model, processor, images, prompt, max_new_tokens, system=None, image_first=False):
    """Greedy generation for one sample. `images` is a PIL image or a list of them.

    Defaults (text before image, no system prompt) match the official VMMU OpenRouter handler.
    """
    images = images if isinstance(images, list) else [images]
    messages = build_messages(len(images), prompt, system, image_first)
    # enable_thinking is ignored by templates without a thinking mode (Qwen2.5-VL).
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
        **eos_override(model, processor),
    )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return {
        "output": processor.decode(new_tokens, skip_special_tokens=True),
        "n_input_tokens": int(inputs["input_ids"].shape[1]),
        "n_image_tokens": int(inputs["image_grid_thw"].prod(-1).sum() // 4),
        "n_output_tokens": int(new_tokens.shape[0]),
        "hit_max_tokens": int(new_tokens.shape[0]) >= max_new_tokens,
    }
