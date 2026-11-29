"""Three-class sentiment polarity with a pretrained Twitter RoBERTa.

Runs on the corpus and on the TweetEval sentiment test split, which has human
labels, and writes benchmark metrics (accuracy, macro-F1, macro-recall,
confusion matrix, majority baseline).
"""
import json
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DATA, ROOT, TAB, load_corpus

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"  # Hugging Face commit used for the reported run
LABELS = ["negative", "neutral", "positive"]


def preprocess(text: str) -> str:
    # Model-card normalisation: mask user handles and links.
    text = re.sub(r"@\w+", "@user", str(text))
    return re.sub(r"http\S+", "http", text)


def predict(texts, tok, model, device, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([preprocess(t) for t in texts[i:i + batch]], padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            out.append(torch.softmax(model(**enc).logits, -1).float().cpu().numpy())
    return np.vstack(out)


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    assert [model.config.id2label[i].lower() for i in range(3)] == LABELS

    bench = pd.read_parquet(next((ROOT / "data/benchmarks/tweet_eval/sentiment").glob("test-*.parquet")))
    probs = predict(bench.text.tolist(), tok, model, device)
    pred = probs.argmax(1)
    gold = bench.label.to_numpy()
    majority = np.full_like(gold, np.bincount(gold).argmax())
    metrics = {
        "model": MODEL, "revision": REVISION, "n": int(len(gold)),
        "accuracy": accuracy_score(gold, pred), "macro_f1": f1_score(gold, pred, average="macro"),
        "macro_recall": recall_score(gold, pred, average="macro"),
        "per_class_f1": dict(zip(LABELS, f1_score(gold, pred, average=None).round(4).tolist())),
        "confusion_rows_gold_cols_pred": confusion_matrix(gold, pred).tolist(),
        "majority_baseline": {"label": LABELS[int(majority[0])], "accuracy": accuracy_score(gold, majority),
                              "macro_f1": f1_score(gold, majority, average="macro"),
                              "macro_recall": recall_score(gold, majority, average="macro")},
    }
    (TAB / "polarity_benchmark.json").write_text(json.dumps(metrics, indent=1))

    df, _ = load_corpus()
    probs = predict(df.text_original.tolist(), tok, model, device)
    res = pd.DataFrame(probs, columns=[f"p_{l}" for l in LABELS])
    res.insert(0, "comment_id", df.comment_id.values)
    res["polarity"] = [LABELS[i] for i in probs.argmax(1)]
    res.to_parquet(DATA / "polarity_corpus.parquet", index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_rows_gold_cols_pred"}, indent=1))
    print(res.polarity.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
