"""Task 2 smoke test on VALIDATION images only (never test).

- 5 val images, single-image prompt
- 2 val lower/higher pairs, both orders
- 1 gray control run (pipeline check)
Outputs: outputs/dev/vlm_smoke/smoke.jsonl, outputs/dev/vlm_smoke/rendered_prompts.txt
Run: venv\\Scripts\\python src\\vlm_smoke.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_config as C  # noqa: E402
from vlm_common import (ROOT, gray_image, generate, load_model, load_png, pair_messages,  # noqa: E402
                        parse_pair, parse_single, single_messages)

OUT = ROOT / "outputs" / "dev" / "vlm_smoke"
LAB = {0: "LOWER_DENSITY", 1: "HIGHER_DENSITY"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(ROOT / "splits" / "split.csv")
    val = split[split.split == "val"]
    val = val[val.image_id.map(lambda i: (ROOT / "data" / "cache_512" / f"{i}.png").exists())]
    assert (val.split == "val").all()
    singles = val.sample(n=5, random_state=C.SEED)
    rest = val[~val.image_id.isin(singles.image_id)]
    lo = rest[rest.label == 0].sample(n=2, random_state=C.SEED).image_id.tolist()
    hi = rest[rest.label == 1].sample(n=2, random_state=C.SEED).image_id.tolist()

    model, processor = load_model()
    recs = []

    def run(kind, msgs, meta, parser):
        t = time.time()
        g = generate(model, processor, msgs)
        rec = {"kind": kind, **meta, **g, "parsed": parser(g["raw"]), "seconds": round(time.time() - t, 2)}
        recs.append(rec)
        print(f"[{kind}] {meta} -> {g['raw']!r}  parsed={rec['parsed']}  img_tok={g['n_image_tokens']}")

    for r in singles.itertuples():
        run("single", single_messages(load_png(r.image_id)),
            {"image_id": r.image_id, "true": LAB[r.label], "density": int(r.density)}, parse_single)
    for k, (l, h) in enumerate(zip(lo, hi)):
        run("pair", pair_messages(load_png(h), load_png(l)), {"pair": k, "A": h, "B": l, "true": "A"}, parse_pair)
        run("pair", pair_messages(load_png(l), load_png(h)), {"pair": k, "A": l, "B": h, "true": "B"}, parse_pair)
    run("gray", single_messages(gray_image()), {"image_id": f"gray{C.GRAY_VALUE}"}, parse_single)

    with open(OUT / "smoke.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")

    # rendered chat templates (image tokens collapsed) to document exactly what the model sees
    with open(OUT / "rendered_prompts.txt", "w", encoding="utf-8") as f:
        for name, msgs in (("single", single_messages(gray_image())),
                           ("pair", pair_messages(gray_image(), gray_image()))):
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            f.write(f"===== {name} =====\n{txt}\n")
    print(f"\nsaved {len(recs)} records -> {OUT}")


if __name__ == "__main__":
    main()
