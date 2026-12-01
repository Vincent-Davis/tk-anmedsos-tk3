"""Compare method families on the two human-labelled benchmarks, following Tutorial 3.

Families: lexicon (VADER), classical machine learning (TF-IDF + logistic regression),
deep learning (RoBERTa fine-tuned on TweetEval; DeBERTa zero-shot NLI for stance), and a
generative LLM (Qwen3-8B zero-shot, run on Kaggle with the same pipeline as the corpus).
Thresholds and C are chosen on the validation split; the test split is scored once.
Invalid LLM outputs count as errors. 95% intervals come from 1,000 bootstrap resamples
of test items.

The corpus itself has no reference labels, so these scores rank methods on the task
type, not on the D/A labels.
"""
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import DATA, FIG, ROOT, SERIES, TAB, TEXT2, style
from labels import read_jsonl
from nli import MODEL as NLI_MODEL, REVISION as NLI_REVISION
from polarity import preprocess

BENCH = ROOT / "data/benchmarks/tweet_eval"
SEED = 20261128
STANCE = {0: "none", 1: "against", 2: "favor"}
SENTIMENT = {0: "negative", 1: "neutral", 2: "positive"}
# config -> (target name used in the Qwen prompt, phrase used in NLI hypotheses)
TARGETS = {
    "stance_abortion": ("Legalization of Abortion", "the legalization of abortion"),
    "stance_atheism": ("Atheism", "atheism"),
    "stance_climate": ("Climate Change is a Real Concern", "the view that climate change is a real concern"),
    "stance_feminist": ("Feminist Movement", "the feminist movement"),
    "stance_hillary": ("Hillary Clinton", "Hillary Clinton"),
}
# TweetEval stance models fine-tuned per target (Barbieri et al. 2020), pinned commits.
ROBERTA_STANCE = {
    "stance_abortion": "a5dfd786bcba5214ae882d6aa82986664c0fa50a",
    "stance_atheism": "2e7ec17a64c7a1aadf7944fc80bf927cb41f3552",
    "stance_climate": "486525f889ef59d3bece33d386a77a8d17081775",
    "stance_feminist": "0341d51c496dc3041bbb17791dcac6e360833b2a",
    "stance_hillary": "3bebf4d2ca9bf3d1bb42f587958dd69d792572f9",
}
THRESHOLDS_VADER = [0.05, 0.1, 0.2, 0.3, 0.5]
THRESHOLDS_NLI = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
CS = [0.1, 1.0, 10.0]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load(config: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(next((BENCH / config).glob(f"{split}-*.parquet")))


def f_avg(gold, pred) -> float:
    """Official SemEval-2016 Task 6 metric: mean F1 of favor and against."""
    return float(np.mean(f1_score(gold, pred, labels=["favor", "against"], average=None, zero_division=0)))


def stance_metrics(gold, pred) -> dict:
    return {"f_avg": f_avg(gold, pred), "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, labels=list(STANCE.values()), average="macro", zero_division=0))}


def sentiment_metrics(gold, pred) -> dict:
    labels = list(SENTIMENT.values())
    return {"macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(gold, pred)),
            "macro_recall": float(recall_score(gold, pred, labels=labels, average="macro", zero_division=0))}


def boot_ci(gold, pred, metric, b: int = 1000) -> list:
    rng = np.random.default_rng(SEED)
    gold, pred = np.asarray(gold), np.asarray(pred)
    vals = [metric(gold[i], pred[i]) for i in (rng.integers(0, len(gold), len(gold)) for _ in range(b))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def pick(candidates, score):
    """Best candidate on validation; ties go to the earlier (smaller) value."""
    scores = [score(c) for c in candidates]
    return candidates[int(np.argmax(scores))], dict(zip(map(str, candidates), scores))


def vader_scores(texts) -> np.ndarray:
    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(t)["compound"] for t in texts])


def three_way(scores, t, pos, neg, mid) -> np.ndarray:
    return np.where(scores > t, pos, np.where(scores < -t, neg, mid))


def tfidf_lr(c: float) -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=c, max_iter=1000, random_state=SEED))])


def classify(model_id: str, revision: str, texts, batch: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).to(DEVICE).eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([preprocess(t) for t in texts[i:i + batch]], padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def entailment(premises, hypotheses, batch: int = 32) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, revision=NLI_REVISION).to(DEVICE).eval()
    ent = next(v for k, v in {k.lower(): v for k, v in model.config.label2id.items()}.items() if k.startswith("entail"))
    out = []
    for i in range(0, len(premises), batch):
        enc = tok(premises[i:i + batch], hypotheses[i:i + batch], padding=True, truncation="only_first",
                  max_length=512, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out.append(torch.softmax(model(**enc).logits, -1)[:, ent].float().cpu().numpy())
    return np.concatenate(out)


def qwen(task: str, ids, field: str):
    path = DATA / "qwen" / f"{task}.jsonl"
    if not path.exists():
        return None
    q = read_jsonl(path).set_index("id")
    return np.array([q.at[i, field] if q.at[i, "status"] == "valid" else "invalid" for i in ids])


def entry(family, label, training, gold, pred, metrics, key, selected=None) -> dict:
    return {"family": family, "label": label, "training_labels": training, "selected": selected,
            "test": metrics(gold, pred), "ci95": boot_ci(gold, pred, lambda g, p: metrics(g, p)[key])}


def stance() -> dict:
    data = {s: pd.concat([load(c, s).assign(config=c, gold=lambda d: d.label.map(STANCE)) for c in TARGETS],
                         ignore_index=True) for s in ("train", "validation", "test")}
    test, val = data["test"], data["validation"]
    test["bench_id"] = [f"{c}-{i:04d}" for c in TARGETS for i in range((test.config == c).sum())]
    gold = test.gold.to_numpy()
    res = {}

    majority = test.config.map(data["train"].groupby("config").gold.agg(lambda s: s.value_counts().idxmax()))
    res["majority"] = entry("Baseline", "Kelas mayoritas per target", "train", gold, majority.to_numpy(), stance_metrics, "f_avg")

    v_val, v_test = vader_scores(val.text.tolist()), vader_scores(test.text.tolist())
    t, grid = pick(THRESHOLDS_VADER, lambda t: f_avg(val.gold, three_way(v_val, t, "favor", "against", "none")))
    res["vader"] = entry("Leksikon", "VADER (positif=favor, negatif=against)", "tidak", gold,
                         three_way(v_test, t, "favor", "against", "none"), stance_metrics, "f_avg",
                         {"threshold": t, "validation_f_avg": grid})

    def lr_predict(c, split):
        pred = pd.Series(index=data[split].index, dtype=object)
        for config in TARGETS:
            tr = data["train"][data["train"].config == config]
            m = data[split].config == config
            pred[m] = tfidf_lr(c).fit(tr.text, tr.gold).predict(data[split].text[m])
        return pred.to_numpy()
    c, grid = pick(CS, lambda c: f_avg(val.gold, lr_predict(c, "validation")))
    res["tfidf_lr"] = entry("ML klasik", "TF-IDF + Logistic Regression per target", "ya", gold,
                            lr_predict(c, "test"), stance_metrics, "f_avg", {"C": c, "validation_f_avg": grid})

    pred = pd.Series(index=test.index, dtype=object)
    for config, rev in ROBERTA_STANCE.items():
        m = test.config == config
        model_id = f"cardiffnlp/twitter-roberta-base-{config.replace('_', '-')}"
        pred[m] = [STANCE[int(k)] for k in classify(model_id, rev, test.text[m].tolist())]
    res["roberta"] = entry("Deep learning", "RoBERTa fine-tuned per target", "ya", gold, pred.to_numpy(),
                           stance_metrics, "f_avg", {"revisions": ROBERTA_STANCE})

    def nli_probs(d):
        phrases = d.config.map(lambda c: TARGETS[c][1])
        fav = entailment(d.text.tolist(), [f"The author supports {p}." for p in phrases])
        ag = entailment(d.text.tolist(), [f"The author opposes {p}." for p in phrases])
        return fav, ag

    def nli_label(fav, ag, t):
        return np.where(np.maximum(fav, ag) < t, "none", np.where(fav >= ag, "favor", "against"))
    fv, av = nli_probs(val)
    t, grid = pick(THRESHOLDS_NLI, lambda t: f_avg(val.gold, nli_label(fv, av, t)))
    ft, at = nli_probs(test)
    res["deberta_nli_default"] = entry("Deep learning", "DeBERTa-v3 NLI zero-shot (ambang 0,5)", "tidak", gold,
                                       nli_label(ft, at, 0.5), stance_metrics, "f_avg", {"threshold": 0.5})
    res["deberta_nli"] = entry("Deep learning", "DeBERTa-v3 NLI zero-shot (ambang validation)", "tidak", gold,
                               nli_label(ft, at, t), stance_metrics, "f_avg", {"threshold": t, "validation_f_avg": grid})

    q = qwen("semeval_stance", test.bench_id, "stance")
    res["qwen"] = entry("LLM", "Qwen3-8B zero-shot", "tidak", gold, q, stance_metrics, "f_avg")
    return {"n_test": len(test), "n_validation": len(val), "n_train": len(data["train"]), "methods": res}


def sentiment() -> dict:
    data = {s: load("sentiment", s).assign(gold=lambda d: d.label.map(SENTIMENT)) for s in ("train", "validation", "test")}
    train, val, test = data["train"], data["validation"], data["test"]
    gold = test.gold.to_numpy()
    res = {}
    res["majority"] = entry("Baseline", "Kelas mayoritas", "train", gold,
                            np.full(len(test), train.gold.value_counts().idxmax()), sentiment_metrics, "macro_f1")

    v_val, v_test = vader_scores(val.text.tolist()), vader_scores(test.text.tolist())
    t, grid = pick(THRESHOLDS_VADER, lambda t: sentiment_metrics(val.gold, three_way(v_val, t, "positive", "negative", "neutral"))["macro_f1"])
    res["vader"] = entry("Leksikon", "VADER", "tidak", gold, three_way(v_test, t, "positive", "negative", "neutral"),
                         sentiment_metrics, "macro_f1", {"threshold": t, "validation_macro_f1": grid})

    c, grid = pick(CS, lambda c: sentiment_metrics(val.gold, tfidf_lr(c).fit(train.text, train.gold).predict(val.text))["macro_f1"])
    res["tfidf_lr"] = entry("ML klasik", "TF-IDF + Logistic Regression", "ya", gold,
                            tfidf_lr(c).fit(train.text, train.gold).predict(test.text), sentiment_metrics, "macro_f1",
                            {"C": c, "validation_macro_f1": grid})

    from polarity import MODEL, REVISION
    pred = [SENTIMENT[int(k)] for k in classify(MODEL, REVISION, test.text.tolist())]
    res["roberta"] = entry("Deep learning", "RoBERTa (twitter-roberta-base-sentiment-latest)", "ya", gold,
                           np.array(pred), sentiment_metrics, "macro_f1", {"revision": REVISION})

    q = qwen_sentiment(test)
    if q is not None:
        res["qwen"] = q
    return {"n_test": len(test), "n_validation": len(val), "n_train": len(train), "methods": res}


def qwen_sentiment(test=None):
    test = load("sentiment", "test").assign(gold=lambda d: d.label.map(SENTIMENT)) if test is None else test
    q = qwen("tweeteval_sentiment", [f"sentiment-{i:05d}" for i in range(len(test))], "sentiment")
    if q is None:
        return None
    return entry("LLM", "Qwen3-8B zero-shot", "tidak", test.gold.to_numpy(), q, sentiment_metrics, "macro_f1")


SHORT = {"majority": "Kelas mayoritas", "vader": "VADER", "tfidf_lr": "TF-IDF + LR", "roberta": "RoBERTa fine-tuned",
         "deberta_nli_default": "DeBERTa NLI (ambang 0,5)", "deberta_nli": "DeBERTa NLI (ambang validation)",
         "qwen": "Qwen3-8B zero-shot"}
FAMILY_COLOR = {"Baseline": "#b9b8b2", "Leksikon": SERIES[3], "ML klasik": SERIES[2],
                "Deep learning": SERIES[0], "LLM": SERIES[1]}


def figure(out: dict) -> None:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    for ax, (task, key, title) in zip(axes, (("stance", "f_avg", "(a) Stance SemEval-2016: F_avg"),
                                               ("sentiment", "macro_f1", "(b) Sentimen TweetEval: macro-F1"))):
        keys = list(out[task]["methods"])[::-1]
        rows = [out[task]["methods"][k] for k in keys]
        for i, r in enumerate(rows):
            v, (lo, hi) = r["test"][key], r["ci95"]
            ax.barh(i, v, color=FAMILY_COLOR[r["family"]], height=0.62)
            ax.plot([lo, hi], [i, i], color="#0b0b0b", linewidth=0.8)
            ax.text(hi + 0.015, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=6.5, color="#0b0b0b")
        ax.set_yticks(range(len(rows)), [SHORT[k] for k in keys], fontsize=6.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(handles, FAMILY_COLOR.keys(), ncol=5, frameon=False, loc="lower center", fontsize=6.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_method_comparison.png")
    plt.close(fig)


def main() -> None:
    if len(sys.argv) > 1:  # "figure": redraw; "qwen-sentiment": add the Kaggle sentiment run without refitting
        out = json.loads((TAB / "method_comparison.json").read_text())
        if sys.argv[1] == "qwen-sentiment":
            out["sentiment"]["methods"]["qwen"] = qwen_sentiment()
            (TAB / "method_comparison.json").write_text(json.dumps(out, indent=1, default=float))
            print(out["sentiment"]["methods"]["qwen"])
        figure(out)
        return
    out = {"stance": stance(), "sentiment": sentiment()}
    (TAB / "method_comparison.json").write_text(json.dumps(out, indent=1, default=float))
    figure(out)
    for task in out:
        for k, r in out[task]["methods"].items():
            print(task, k, {m: round(v, 3) for m, v in r["test"].items()}, [round(x, 3) for x in r["ci95"]], r["selected"] and {
                kk: vv for kk, vv in r["selected"].items() if kk in ("threshold", "C")})


if __name__ == "__main__":
    main()
