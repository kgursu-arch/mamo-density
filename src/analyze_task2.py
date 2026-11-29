"""Task 2 analysis: CNN vs VLM on the same images, gray control, image-order test.

Primary = STRICT parse (UNSURE and MALFORMED count as incorrect); LENIENT reported as secondary.
Outputs (in --vlm-dir): task2_results.json, task2_summary.md, task2_per_image.csv, task2_pairs.csv
Run (test)   : venv\\Scripts\\python src\\analyze_task2.py
Run (dry run): venv\\Scripts\\python src\\analyze_task2.py --vlm-dir outputs/dev/vlm_dryrun
               --eval-csv outputs/dev/vlm_dryrun/vlm_eval.csv --pairs-csv outputs/dev/vlm_dryrun/pairs.csv
               --cnn-preds <val predictions csv>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_config as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TO_INT = {"LOWER_DENSITY": 0, "HIGHER_DENSITY": 1}


def read_jsonl(p: Path) -> pd.DataFrame:
    return pd.read_json(p, lines=True)


def bal_acc_with_wrong(y: np.ndarray, pred: np.ndarray) -> float:
    """Balanced accuracy where pred == -1 (UNSURE/MALFORMED) is always wrong."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]))


def single_metrics(df: pd.DataFrame, col: str) -> dict:
    y = df.label.to_numpy()
    pred = df[col].map(TO_INT).fillna(-1).astype(int).to_numpy()
    counts = df[col].value_counts().to_dict()
    return {
        "balanced_accuracy": bal_acc_with_wrong(y, pred),
        "accuracy": float(np.mean(pred == y)),
        "recall_lower": float(np.mean(pred[y == 0] == 0)), "recall_higher": float(np.mean(pred[y == 1] == 1)),
        "abstention_rate_unsure": float(np.mean(df[col] == "UNSURE")),
        "malformed_rate": float(np.mean(df[col] == "MALFORMED")),
        "output_counts": {k: int(v) for k, v in counts.items()},
    }


def pair_metrics(pr: pd.DataFrame, col: str) -> tuple[dict, pd.DataFrame]:
    wide = pr.pivot(index="pair_id", columns="run", values=[col, "higher_pos", "raw"])
    t = pd.DataFrame({"pair_id": wide.index,
                      "run1_choice": wide[(col, 1)].values, "run1_higher_pos": wide[("higher_pos", 1)].values,
                      "run2_choice": wide[(col, 2)].values, "run2_higher_pos": wide[("higher_pos", 2)].values,
                      "run1_raw": wide[("raw", 1)].values, "run2_raw": wide[("raw", 2)].values})
    t["run1_correct"] = t.run1_choice == t.run1_higher_pos
    t["run2_correct"] = t.run2_choice == t.run2_higher_pos
    t["pair_correct"] = t.run1_correct & t.run2_correct
    t["same_position_both_orders"] = t.run1_choice.isin(["A", "B"]) & (t.run1_choice == t.run2_choice)
    choices = pr[col]
    ab = choices[choices.isin(["A", "B"])]
    n_pairs = len(t)
    return {
        "n_pairs": n_pairs, "n_runs": int(len(pr)),
        "correct_pairs": int(t.pair_correct.sum()), "correct_pairs_rate": float(t.pair_correct.mean()),
        "correct_single_runs": int((t.run1_correct.sum() + t.run2_correct.sum())),
        "same_position_regardless_of_content": int(t.same_position_both_orders.sum()),
        "same_position_rate": float(t.same_position_both_orders.mean()),
        "chose_A_rate_among_A_or_B": float((ab == "A").mean()) if len(ab) else float("nan"),
        "chose_A_rate_all_runs": float((choices == "A").mean()),
        "choice_counts": {k: int(v) for k, v in choices.value_counts().items()},
    }, t


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-dir", default=str(ROOT / "outputs" / "vlm_test"))
    ap.add_argument("--eval-csv", default=str(ROOT / "splits" / "vlm_eval_40.csv"))
    ap.add_argument("--pairs-csv", default=str(ROOT / "splits" / "pairs_20.csv"))
    ap.add_argument("--cnn-preds", default=str(ROOT / "outputs" / "cnn_test_predictions.csv"))
    args = ap.parse_args()
    vd = Path(args.vlm_dir)

    ev = pd.read_csv(args.eval_csv)
    single = read_jsonl(vd / "single.jsonl")
    gray = read_jsonl(vd / "gray.jsonl")
    pr = read_jsonl(vd / "pairs.jsonl")
    cnn = pd.read_csv(args.cnn_preds)
    assert set(single.image_id) == set(ev.image_id), "single.jsonl does not match the eval list"
    miss = set(ev.image_id) - set(cnn.image_id)
    assert not miss, f"CNN predictions missing for {len(miss)} eval images"

    # ---- per image: CNN vs VLM ----
    d = ev.merge(single[["image_id", "raw", "parsed_strict", "parsed_lenient"]], on="image_id") \
          .merge(cnn[["image_id", "prob_high", "pred"]].rename(columns={"pred": "cnn_pred", "prob_high": "cnn_prob_high"}),
                 on="image_id")
    d["vlm_pred_strict"] = d.parsed_strict.map(TO_INT).fillna(-1).astype(int)
    d["cnn_correct"] = d.cnn_pred == d.label
    d["vlm_correct_strict"] = d.vlm_pred_strict == d.label
    d["agreement"] = np.select(
        [d.cnn_correct & d.vlm_correct_strict, d.cnn_correct & ~d.vlm_correct_strict,
         ~d.cnn_correct & d.vlm_correct_strict], ["both correct", "CNN only", "VLM only"], "both wrong")
    d.to_csv(vd / "task2_per_image.csv", index=False)

    y, cp = d.label.to_numpy(), d.cnn_pred.to_numpy()
    res = {
        "n_images": int(len(d)), "n_lower": int((y == 0).sum()), "n_higher": int((y == 1).sum()),
        "primary_parse": C.PRIMARY_PARSE,
        "cnn": {"balanced_accuracy": bal_acc_with_wrong(y, cp), "accuracy": float(np.mean(cp == y)),
                "recall_lower": float(np.mean(cp[y == 0] == 0)), "recall_higher": float(np.mean(cp[y == 1] == 1))},
        "vlm_single_strict": single_metrics(d, "parsed_strict"),
        "vlm_single_lenient": single_metrics(d, "parsed_lenient"),
        "agreement_counts": {k: int(v) for k, v in d.agreement.value_counts().items()},
        "cnn_vlm_same_label_strict": int((d.cnn_pred == d.vlm_pred_strict).sum()),
    }

    # ---- gray control ----
    definite = gray.parsed_strict.isin(TO_INT.keys())
    res["gray"] = {
        "n_runs": int(len(gray)), "n_distinct_raw_outputs": int(gray.raw.nunique()),
        "definite_answer_rate_strict": float(definite.mean()),
        "definite_answer_rate_lenient": float(gray.parsed_lenient.isin(TO_INT.keys()).mean()),
        "output_counts_strict": {k: int(v) for k, v in gray.parsed_strict.value_counts().items()},
        "raw_outputs": {k: int(v) for k, v in gray.raw.value_counts().items()},
    }

    # ---- pairs ----
    res["pairs_strict"], ptab = pair_metrics(pr, "parsed_strict")
    res["pairs_lenient"], _ = pair_metrics(pr, "parsed_lenient")
    ptab.to_csv(vd / "task2_pairs.csv", index=False)

    (vd / "task2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ---- markdown summary ----
    s, l, ps = res["vlm_single_strict"], res["vlm_single_lenient"], res["pairs_strict"]
    main_tab = pd.DataFrame([
        {"model": "CNN (ResNet-18 head)", "bal_acc": res["cnn"]["balanced_accuracy"], "acc": res["cnn"]["accuracy"],
         "recall_lower": res["cnn"]["recall_lower"], "recall_higher": res["cnn"]["recall_higher"],
         "unsure": "-", "malformed": "-"},
        {"model": "VLM strict (primary)", "bal_acc": s["balanced_accuracy"], "acc": s["accuracy"],
         "recall_lower": s["recall_lower"], "recall_higher": s["recall_higher"],
         "unsure": f"{s['abstention_rate_unsure']:.3f}", "malformed": f"{s['malformed_rate']:.3f}"},
        {"model": "VLM lenient (secondary)", "bal_acc": l["balanced_accuracy"], "acc": l["accuracy"],
         "recall_lower": l["recall_lower"], "recall_higher": l["recall_higher"],
         "unsure": f"{l['abstention_rate_unsure']:.3f}", "malformed": f"{l['malformed_rate']:.3f}"},
    ])
    agree = pd.crosstab(d.cnn_correct.map({True: "CNN correct", False: "CNN wrong"}),
                        d.vlm_correct_strict.map({True: "VLM correct", False: "VLM wrong"})).reset_index()
    dis = d[d.agreement != "both correct"][["image_id", "density", "label", "cnn_prob_high", "cnn_pred",
                                            "raw", "parsed_strict", "agreement"]]
    md = [f"# Task 2 summary ({vd.name})", "",
          f"n = {res['n_images']} images ({res['n_lower']} lower, {res['n_higher']} higher). "
          "UNSURE and MALFORMED count as incorrect.", "", "## Single image: CNN vs VLM", "", md_table(main_tab), "",
          f"VLM output counts (strict): {s['output_counts']}", "",
          "## Gray control (one 512x512 image of value 128, repeated)", "",
          f"- runs: {res['gray']['n_runs']}, distinct raw outputs: {res['gray']['n_distinct_raw_outputs']}",
          f"- definite answer (LOWER/HIGHER) rate, strict: {res['gray']['definite_answer_rate_strict']:.3f}",
          f"- outputs: {res['gray']['output_counts_strict']}", "",
          "## Image-order test", "",
          f"- correct pairs (higher image chosen in BOTH orders): {ps['correct_pairs']}/{ps['n_pairs']}",
          f"- correct single runs: {ps['correct_single_runs']}/{ps['n_runs']}",
          f"- same position in both orders (content-independent): {ps['same_position_regardless_of_content']}/{ps['n_pairs']}",
          f"- chose A among A/B answers: {ps['chose_A_rate_among_A_or_B']:.3f}; choices: {ps['choice_counts']}",
          f"- lenient: correct pairs {res['pairs_lenient']['correct_pairs']}/{ps['n_pairs']}", "",
          "## CNN vs VLM agreement (strict)", "", md_table(agree), "",
          "## Disagreements / failures", "", md_table(dis) if len(dis) else "none", ""]
    (vd / "task2_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
