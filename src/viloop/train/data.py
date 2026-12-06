"""Training samples: prompt identical to evaluation, target = answer + <|im_end|>, loss on the target only."""

import torch
from torch.utils.data import Dataset

from viloop.models.qwen_vl import build_messages, resize_image
from viloop.prompts import format_prompt

IGNORE = -100


def encode(processor, images, system, prompt, answer):
    """One training example. The answer is tokenised on its own because at test time the model generates it token by
    token after the prompt; tokenising prompt+answer jointly could merge tokens across the boundary."""
    messages = build_messages(len(images), prompt, system, image_first=True)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = processor(text=[text], images=images, return_tensors="pt")
    prompt_ids = enc["input_ids"][0]
    target = processor.tokenizer(answer.strip(), add_special_tokens=False)["input_ids"]
    target = torch.tensor(target + [processor.tokenizer.convert_tokens_to_ids("<|im_end|>")], dtype=prompt_ids.dtype)
    ex = {
        "input_ids": torch.cat([prompt_ids, target]),
        "labels": torch.cat([torch.full_like(prompt_ids, IGNORE), target]),
        "pixel_values": enc["pixel_values"],
        "image_grid_thw": enc["image_grid_thw"],
    }
    if "mm_token_type_ids" in enc:  # 0 = text; needed for multimodal RoPE
        ex["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0], torch.zeros_like(target)])
    return ex


class VQADataset(Dataset):
    def __init__(self, samples, bench, processor, min_pixels, max_pixels, factor):
        self.samples, self.bench, self.processor = samples, bench, processor
        self.min_pixels, self.max_pixels, self.factor = min_pixels, max_pixels, factor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        images = [resize_image(im, self.min_pixels, self.max_pixels, self.factor) for im in s["load_images"]()]
        system, prompt = format_prompt(self.bench, s["question"])
        return encode(self.processor, images, system, prompt, s["answers"][0])


class Collate:
    """Right-pads a list of examples into a batch."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        def pad(rows, value):
            return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=value)

        batch = {
            "input_ids": pad([e["input_ids"] for e in examples], self.pad_id),
            "labels": pad([e["labels"] for e in examples], IGNORE),
            "attention_mask": pad([torch.ones_like(e["input_ids"]) for e in examples], 0),
            "pixel_values": torch.cat([e["pixel_values"] for e in examples]),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in examples]),
        }
        if "mm_token_type_ids" in examples[0]:
            batch["mm_token_type_ids"] = pad([e["mm_token_type_ids"] for e in examples], 0)
        return batch
