"""Task 2 helpers: model loading, message building, generation, parsing."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import vlm_config as C

ROOT = Path(__file__).resolve().parents[1]
CACHE_512 = ROOT / "data" / f"cache_{C.IMAGE_SIZE}"


def check_frozen() -> None:
    assert hashlib.sha256(C.SINGLE_PROMPT.encode()).hexdigest() == C.SINGLE_PROMPT_SHA256, "SINGLE_PROMPT changed"
    assert hashlib.sha256(C.PAIR_PROMPT.encode()).hexdigest() == C.PAIR_PROMPT_SHA256, "PAIR_PROMPT changed"
    assert C.PRIMARY_PARSE == "strict"


def load_model():
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    check_frozen()
    torch.manual_seed(C.SEED)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        C.MODEL_ID, revision=C.MODEL_REVISION, dtype=getattr(torch, C.DTYPE), device_map="cuda")
    model.eval()
    processor = AutoProcessor.from_pretrained(
        C.MODEL_ID, revision=C.MODEL_REVISION,
        size={"shortest_edge": C.MIN_PIXELS, "longest_edge": C.MAX_PIXELS})
    return model, processor


def load_png(image_id: str) -> Image.Image:
    im = Image.open(CACHE_512 / f"{image_id}.png").convert("RGB")
    assert im.size == (C.IMAGE_SIZE, C.IMAGE_SIZE), im.size
    return im


def gray_image() -> Image.Image:
    return Image.fromarray(np.full((C.IMAGE_SIZE, C.IMAGE_SIZE, 3), C.GRAY_VALUE, dtype=np.uint8))


def single_messages(img: Image.Image) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": C.SINGLE_PROMPT}]}]


def pair_messages(img_a: Image.Image, img_b: Image.Image) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": C.PAIR_LABEL_A},
                                         {"type": "image", "image": img_a},
                                         {"type": "text", "text": C.PAIR_LABEL_B},
                                         {"type": "image", "image": img_b},
                                         {"type": "text", "text": C.PAIR_PROMPT}]}]


@torch.no_grad()
def generate(model, processor, messages: list[dict]) -> dict:
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    grid = inputs["image_grid_thw"].tolist()
    for g in grid:
        assert tuple(g) == C.EXPECTED_GRID_THW, f"unexpected image grid {g}"
    out = model.generate(**inputs, **C.GEN_KWARGS)
    new = out[0, inputs["input_ids"].shape[1]:]
    raw = processor.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    n_img_tok = int(sum(np.prod(g) for g in grid) // 4)
    return {"raw": raw, "image_grid_thw": grid, "n_image_tokens": n_img_tok,
            "n_input_tokens": int(inputs["input_ids"].shape[1]), "n_new_tokens": int(len(new))}


def _norm(s: str) -> str:
    s = s.strip().strip("`*\"' \n\t").rstrip(".").strip().upper()
    return re.sub(r"\s+", " ", s)


def parse_single(raw: str) -> dict:
    n = _norm(raw)
    if n in C.SINGLE_LABELS:
        return {"strict": n, "lenient": n}
    found = set(re.findall(r"\b(LOWER_DENSITY|HIGHER_DENSITY|UNSURE)\b", raw.upper()))
    return {"strict": "MALFORMED", "lenient": found.pop() if len(found) == 1 else "MALFORMED"}


def parse_pair(raw: str) -> dict:
    n = _norm(raw)
    m = re.fullmatch(r"(?:(?:MAMMOGRAM|IMAGE) )?(A|B)|UNSURE", n)
    if m:
        lab = m.group(1) or "UNSURE"
        return {"strict": lab, "lenient": lab}
    up = raw.upper()
    found = set(re.findall(r"\b(?:MAMMOGRAM|IMAGE)\s+(A|B)\b", up))
    if len(found) == 1:
        return {"strict": "MALFORMED", "lenient": found.pop()}
    m2 = re.match(r"\s*[`*\"']*(A|B)(?![A-Z])", up)
    if m2:
        other = "B" if m2.group(1) == "A" else "A"
        if not re.search(rf"\b{other}\b", up[m2.end():]):
            return {"strict": "MALFORMED", "lenient": m2.group(1)}
    return {"strict": "MALFORMED", "lenient": "MALFORMED"}
