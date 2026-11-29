"""Task 2: run Qwen3-VL on the frozen evaluation set.

Test mode (default): splits/vlm_eval_40.csv + splits/pairs_20.csv -> outputs/vlm_test/
  single.jsonl  (40 images, SINGLE_PROMPT)
  gray.jsonl    (GRAY_N_RUNS runs of one uniform-gray image, SINGLE_PROMPT)
  pairs.jsonl   (20 pairs x 2 orders, PAIR_PROMPT)
  run_meta.json (versions, config snapshot, timing)
Refuses to overwrite existing outputs without --force (log any re-run in DEVIATIONS.md).

Dry-run mode (--dryrun-val): builds a small VAL set (10 images, 5 pairs) and writes to outputs/dev/vlm_dryrun/.
Run: venv\\Scripts\\python src\\run_vlm.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_config as C  # noqa: E402
from vlm_common import (CACHE_512, ROOT, check_frozen, generate, gray_image, load_model,  # noqa: E402
                        load_png, pair_messages, parse_pair, parse_single, single_messages)

LAB = {0: "LOWER_DENSITY", 1: "HIGHER_DENSITY"}
FILES = ("single.jsonl", "gray.jsonl", "pairs.jsonl", "run_meta.json")


def make_val_set(split: pd.DataFrame, out: Path, n_per_class: int = 5) -> tuple[Path, Path]:
    """Dry run only: small val evaluation list + pairs in the same format as the test files."""
    val = split[split.split == "val"]
    val = val[val.image_id.map(lambda i: (CACHE_512 / f"{i}.png").exists())]
    one = val.sample(frac=1.0, random_state=C.SEED).drop_duplicates("participant_id")
    lo = one[one.label == 0].sample(n=n_per_class, random_state=C.SEED).reset_index(drop=True)
    hi = one[one.label == 1].sample(n=n_per_class, random_state=C.SEED).reset_index(drop=True)
    ev = pd.concat([lo, hi]).sort_values("image_id").reset_index(drop=True)
    ev.insert(0, "eval_idx", range(len(ev)))
    ev = ev[["eval_idx", "image_id", "participant_id", "side", "density", "label"]]
    rows = []
    for k in range(n_per_class):
        hf = k % 2 == 0
        a1, b1 = (hi.image_id[k], lo.image_id[k]) if hf else (lo.image_id[k], hi.image_id[k])
        rows.append({"pair_id": k, "lower_id": lo.image_id[k], "higher_id": hi.image_id[k],
                     "run1_A": a1, "run1_B": b1, "run2_A": b1, "run2_B": a1,
                     "run1_higher_pos": "A" if hf else "B", "run2_higher_pos": "B" if hf else "A"})
    ev_p, pr_p = out / "vlm_eval.csv", out / "pairs.csv"
    ev.to_csv(ev_p, index=False)
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    return ev_p, pr_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dryrun-val", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    check_frozen()

    split = pd.read_csv(ROOT / "splits" / "split.csv")
    if args.dryrun_val:
        out = ROOT / "outputs" / "dev" / "vlm_dryrun"
        out.mkdir(parents=True, exist_ok=True)
        ev_p, pr_p = make_val_set(split, out)
        expect_split, n_gray = "val", 10
    else:
        out = ROOT / "outputs" / "vlm_test"
        existing = [f for f in FILES if (out / f).exists()]
        if existing and not args.force:
            raise SystemExit(f"{out} already has {existing}. Test runs are done once; re-running needs --force "
                             "and an entry in DEVIATIONS.md.")
        out.mkdir(parents=True, exist_ok=True)
        ev_p, pr_p = ROOT / "splits" / "vlm_eval_40.csv", ROOT / "splits" / "pairs_20.csv"
        expect_split, n_gray = "test", C.GRAY_N_RUNS

    ev, pairs = pd.read_csv(ev_p), pd.read_csv(pr_p)
    sp = split.set_index("image_id").split
    assert (sp[ev.image_id] == expect_split).all(), f"eval images must all be {expect_split}"
    missing = [i for i in ev.image_id if not (CACHE_512 / f"{i}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} eval PNGs missing in {CACHE_512}. Run preprocess first.")

    t_start = time.time()
    model, processor = load_model()

    def write(name: str, recs: list[dict]) -> None:
        with open(out / name, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def call(msgs, parser) -> dict:
        t = time.time()
        g = generate(model, processor, msgs)
        return {**g, "parsed_strict": (p := parser(g["raw"]))["strict"], "parsed_lenient": p["lenient"],
                "seconds": round(time.time() - t, 3)}

    singles = []
    for r in ev.itertuples():
        singles.append({"eval_idx": r.eval_idx, "image_id": r.image_id, "label": int(r.label),
                        "true": LAB[int(r.label)], **call(single_messages(load_png(r.image_id)), parse_single)})
        print(f"single {r.eval_idx:2d} {r.image_id}: {singles[-1]['raw']!r}")
    write("single.jsonl", singles)

    grays = []
    g_img = gray_image()
    for k in range(n_gray):
        grays.append({"run_idx": k, "gray_value": C.GRAY_VALUE, **call(single_messages(g_img), parse_single)})
    write("gray.jsonl", grays)
    print(f"gray: {pd.Series([g['raw'] for g in grays]).value_counts().to_dict()}")

    prs = []
    for r in pairs.itertuples():
        for run in (1, 2):
            a, b = getattr(r, f"run{run}_A"), getattr(r, f"run{run}_B")
            prs.append({"pair_id": r.pair_id, "run": run, "A": a, "B": b,
                        "higher_pos": getattr(r, f"run{run}_higher_pos"),
                        **call(pair_messages(load_png(a), load_png(b)), parse_pair)})
            print(f"pair {r.pair_id:2d} run{run}: {prs[-1]['raw']!r} (higher={prs[-1]['higher_pos']})")
    write("pairs.jsonl", prs)

    import torch
    import transformers
    meta = {"mode": "dryrun_val" if args.dryrun_val else "test", "eval_csv": str(ev_p.relative_to(ROOT)),
            "pairs_csv": str(pr_p.relative_to(ROOT)), "n_single": len(singles), "n_gray": len(grays),
            "n_pair_runs": len(prs), "model_id": C.MODEL_ID, "revision": C.MODEL_REVISION,
            "gen_kwargs": {k: v for k, v in C.GEN_KWARGS.items()}, "image_size": C.IMAGE_SIZE,
            "single_prompt_sha256": C.SINGLE_PROMPT_SHA256, "pair_prompt_sha256": C.PAIR_PROMPT_SHA256,
            "primary_parse": C.PRIMARY_PARSE, "transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "seconds_total": round(time.time() - t_start, 1),
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start))}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}  ({meta['seconds_total']} s)")


if __name__ == "__main__":
    main()
