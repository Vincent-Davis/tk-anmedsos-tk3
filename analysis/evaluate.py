"""Evaluation without corpus reference labels.

1. SemEval-2016 Task 6 (TweetEval stance test): Qwen with the same prompting
   pipeline against human labels. Invalid outputs count as errors.
2. Coverage of the corpus run (valid first time, retried, failed).
3. Format lock: schema-constrained versus unconstrained decoding (same 500).
4. Prompt stability: frozen versus paraphrased prompt (same 1,000).
5. Method agreement: Qwen versus DeBERTa NLI on relevant comments.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from common import DATA, FIG, SERIES, TAB, TEXT2, style
from labels import QWEN, analysis_frame, read_jsonl

STANCE = ["favor", "against", "none"]


def semeval() -> dict:
    gold = pd.read_csv(DATA / "kaggle_inputs/semeval_stance_test.csv")
    pred = read_jsonl(QWEN / "semeval_stance.jsonl").rename(columns={"id": "bench_id"})
    d = gold.merge(pred[["bench_id", "status", "stance"]], on="bench_id", how="left")
    d["pred"] = np.where(d.status.eq("valid"), d.stance, "invalid")
    labels = STANCE + (["invalid"] if d.pred.eq("invalid").any() else [])
    f1 = dict(zip(STANCE, f1_score(d.gold, d.pred, labels=STANCE, average=None)))
    majority = d.gold.value_counts().idxmax()

    def favg(x):  # SemEval official metric: mean F1 of favor and against
        return float(np.mean(f1_score(x.gold, x.pred, labels=["favor", "against"], average=None)))

    out = {
        "n": len(d), "coverage_valid": float(d.status.eq("valid").mean()),
        "accuracy": accuracy_score(d.gold, d.pred), "macro_f1_3class": float(np.mean(list(f1.values()))),
        "f_avg_favor_against": favg(d), "per_class_f1": f1,
        "per_target_f_avg": {t: favg(g) for t, g in d.groupby("target")},
        "confusion": {"labels": labels, "rows_gold_cols_pred": confusion_matrix(d.gold, d.pred, labels=labels).tolist()},
        "majority_baseline": {"label": majority, "accuracy": float((d.gold == majority).mean()),
                              "macro_f1_3class": float(f1_score(d.gold, [majority] * len(d), labels=STANCE, average="macro")),
                              "f_avg_favor_against": float(np.mean(f1_score(d.gold, [majority] * len(d), labels=["favor", "against"], average=None)))},
    }
    style()
    cm = np.array(out["confusion"]["rows_gold_cols_pred"])[:3, :]
    names = {"favor": "Mendukung", "against": "Menolak", "none": "Tanpa\nsikap", "invalid": "Tidak\nvalid"}
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            share = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                    color="white" if share > 0.55 else "#0b0b0b")
    ax.set_xticks(range(len(labels)), [names[l] for l in labels], fontsize=6.5)
    ax.set_yticks(range(3), [names[l] for l in STANCE], fontsize=6.5)
    ax.set_xlabel("Prediksi Qwen3-8B")
    ax.set_ylabel("Label acuan SemEval")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_semeval_confusion.png")
    plt.close(fig)
    return out


def agreement(a: pd.DataFrame, b: pd.DataFrame, cols=("relevance", "D", "A")) -> dict:
    m = a.merge(b, on="comment_id", suffixes=("_a", "_b"))
    m = m[m.status_a.eq("valid") & m.status_b.eq("valid")]
    out = {"n_both_valid": len(m)}
    for c in cols:
        out[c] = {"agreement": float((m[f"{c}_a"] == m[f"{c}_b"]).mean()),
                  "kappa": float(cohen_kappa_score(m[f"{c}_a"], m[f"{c}_b"]))}
    for c in ("D", "A"):
        out[f"{c}_asserted_share"] = {"a": float(m[f"{c}_a"].eq("asserted").mean()), "b": float(m[f"{c}_b"].eq("asserted").mean())}
    return out


def task_stats(task: str) -> dict:
    q = read_jsonl(QWEN / f"{task}.jsonl")
    first = q.get("first_error", pd.Series(index=q.index, dtype=object))
    if "error" in q:  # rows that failed twice keep their first error under "error"
        first = first.fillna(q.error.where(q.status.eq("parse_failed")))
    errors = first.dropna().str.split(":").str[-1].value_counts().to_dict()
    return {"n": len(q), "valid_first_attempt": int((q.status.eq("valid") & q.attempt.eq(1)).sum()),
            "valid_after_retry": int((q.status.eq("valid") & q.attempt.eq(2)).sum()),
            "parse_failed": int(q.status.eq("parse_failed").sum()), "coverage": float(q.status.eq("valid").mean()),
            "first_error_types": errors}


def main() -> None:
    res = {"semeval": semeval()}
    from labels import qwen_frame
    main_q = qwen_frame("corpus_main")
    res["coverage"] = {t: task_stats(t) for t in ("corpus_main", "corpus_unconstrained", "corpus_paraphrase", "semeval_stance")}
    res["format_lock_vs_unconstrained"] = agreement(main_q, qwen_frame("corpus_unconstrained"))
    res["prompt_paraphrase"] = agreement(main_q, qwen_frame("corpus_paraphrase"))
    df = analysis_frame()
    if "nli_D" in df.columns:
        rel = df[df.relevant]
        res["deberta_nli"] = {"n_relevant": len(rel)}
        for dim in ("D", "A"):
            q = rel[f"{dim}_asserted"]
            res["deberta_nli"][dim] = {
                f"t{t}": {"kappa": float(cohen_kappa_score(q, (rel[f"nli_{dim}"] >= t).astype(int))),
                          "agreement": float((q == (rel[f"nli_{dim}"] >= t).astype(int)).mean()),
                          "nli_share": float((rel[f"nli_{dim}"] >= t).mean()), "qwen_share": float(q.mean())}
                for t in (0.4, 0.5, 0.6)}
    (TAB / "evaluation.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
