"""Task 2: choose the 40 VLM evaluation images and 20 lower/higher pairs from the TEST split.

Uses only splits/split.csv (no images, no model outputs).
Outputs: splits/vlm_eval_40.csv, splits/pairs_20.csv
Run: venv\\Scripts\\python src\\select_vlm_eval.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_PER_CLASS = 20
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    split = pd.read_csv(ROOT / "splits" / "split.csv")
    test = split[split.split == "test"].sort_values("image_id").reset_index(drop=True)

    # one image per participant (random, fixed seed)
    one = (test.sample(frac=1.0, random_state=SEED)
               .drop_duplicates("participant_id", keep="first")
               .sort_values("image_id").reset_index(drop=True))
    avail = one.label.value_counts().to_dict()
    n = min(N_PER_CLASS, avail.get(0, 0), avail.get(1, 0))
    if n < N_PER_CLASS:
        print(f"WARNING: largest balanced subset is {n} per class")

    low = one[one.label == 0].sample(n=n, random_state=SEED).reset_index(drop=True)
    high = one[one.label == 1].sample(n=n, random_state=SEED).reset_index(drop=True)
    ev = pd.concat([low, high], ignore_index=True).sort_values("image_id").reset_index(drop=True)
    ev.insert(0, "eval_idx", range(len(ev)))
    ev = ev[["eval_idx", "image_id", "participant_id", "side", "density", "label"]]

    # pairs: shuffle each class list and zip; balance which position holds the higher image in run 1
    rng = np.random.default_rng(SEED)
    lo_ids = low.image_id.to_numpy()[rng.permutation(n)]
    hi_ids = high.image_id.to_numpy()[rng.permutation(n)]
    higher_first = np.array([True] * (n // 2) + [False] * (n - n // 2))
    rng.shuffle(higher_first)
    rows = []
    for k in range(n):
        a1, b1 = (hi_ids[k], lo_ids[k]) if higher_first[k] else (lo_ids[k], hi_ids[k])
        rows.append({"pair_id": k, "lower_id": lo_ids[k], "higher_id": hi_ids[k],
                     "run1_A": a1, "run1_B": b1, "run2_A": b1, "run2_B": a1,
                     "run1_higher_pos": "A" if higher_first[k] else "B",
                     "run2_higher_pos": "B" if higher_first[k] else "A"})
    pairs = pd.DataFrame(rows)

    # ---- checks ----
    assert (ev.label.value_counts() == n).all() and len(ev) == 2 * n
    assert ev.participant_id.is_unique and ev.image_id.is_unique
    assert set(ev.image_id) <= set(split.loc[split.split == "test", "image_id"])
    lab = ev.set_index("image_id").label
    assert (lab[pairs.lower_id].values == 0).all() and (lab[pairs.higher_id].values == 1).all()
    used = pd.concat([pairs.lower_id, pairs.higher_id])
    assert used.is_unique and set(used) == set(ev.image_id)
    assert (pairs.run1_higher_pos == "A").sum() == n // 2
    assert ((pairs.run1_A == pairs.run2_B) & (pairs.run1_B == pairs.run2_A)).all()
    print("ALL CHECKS PASSED")

    ev.to_csv(ROOT / "splits" / "vlm_eval_40.csv", index=False)
    pairs.to_csv(ROOT / "splits" / "pairs_20.csv", index=False)
    print(f"eval images: {len(ev)} (lower={n}, higher={n}); test participants available: "
          f"lower={avail.get(0, 0)}, higher={avail.get(1, 0)}")
    print("density counts:", ev.groupby("label").density.value_counts().to_dict())
    print(f"pairs: {len(pairs)}; run1 higher in A: {(pairs.run1_higher_pos == 'A').sum()}, in B: "
          f"{(pairs.run1_higher_pos == 'B').sum()}")


if __name__ == "__main__":
    main()
