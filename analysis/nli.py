"""DeBERTa NLI comparison model: entailment probability for D and A assertions.

A method comparison, not a reference label. Uses the same hypotheses as the
TK1 protocol. Agreement with Qwen is computed later in evaluate.py.
"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DATA, load_corpus

MODEL = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
REVISION = "cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2"  # Hugging Face commit used for the reported run
HYPOTHESES = {
    "D": "The author says AI reduces demand for human workers.",
    "A": "The author says AI helps people perform their work better.",
}


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    label2id = {k.lower(): v for k, v in model.config.label2id.items()}
    ent = next(v for k, v in label2id.items() if k.startswith("entail"))
    df, _ = load_corpus()
    texts = df.text_original.astype(str).tolist()
    out = {"comment_id": df.comment_id.values}
    for dim, hyp in HYPOTHESES.items():
        scores = []
        order = np.argsort([len(t) for t in texts])  # length-sorted batches run faster
        for i in range(0, len(texts), 32):
            idx = order[i:i + 32]
            enc = tok([texts[j] for j in idx], [hyp] * len(idx), padding=True, truncation="only_first",
                      max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                p = torch.softmax(model(**enc).logits, -1)[:, ent].float().cpu().numpy()
            scores.append(pd.Series(p, index=idx))
        out[f"nli_{dim}"] = pd.concat(scores).sort_index().values
    pd.DataFrame(out).to_parquet(DATA / "nli_corpus.parquet", index=False)
    print({k: float(np.mean(np.asarray(v) >= 0.5)) for k, v in out.items() if k.startswith("nli_")})


if __name__ == "__main__":
    main()
