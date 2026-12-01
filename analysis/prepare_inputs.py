"""Build the private Kaggle input bundle for the TK3 Qwen run.

Inputs: the TK2 processed corpus and the TweetEval stance test splits.
Output: data/kaggle_inputs/ (corpus text, benchmark tweets, fixed random
samples, frozen prompts, and a marker file the notebook searches for).
"""
import hashlib
import json
import sys
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.environ.get("TK3_CORPUS_DIR", ROOT.parent / "TK2/pipeline/data/tk2-20261027/processed")) / "comments.parquet"
BENCH = ROOT / "data/benchmarks/tweet_eval"
OUT = ROOT / "data/kaggle_inputs"
SEED = 20261128
TARGETS = {
    "stance_abortion": "Legalization of Abortion",
    "stance_atheism": "Atheism",
    "stance_climate": "Climate Change is a Real Concern",
    "stance_feminist": "Feminist Movement",
    "stance_hillary": "Hillary Clinton",
}
STANCE_LABELS = {0: "none", 1: "against", 2: "favor"}
SENTIMENT_LABELS = {0: "negative", 1: "neutral", 2: "positive"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(owner: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(CORPUS)[["comment_id", "text_original"]]
    corpus = corpus.rename(columns={"text_original": "text"})
    assert corpus.comment_id.is_unique
    corpus.to_csv(OUT / "corpus.csv", index=False)

    frames = []
    for config, target in TARGETS.items():
        frame = pd.read_parquet(next((BENCH / config).glob("test-*.parquet")))
        frame["bench_id"] = [f"{config}-{i:04d}" for i in range(len(frame))]
        frame["target"] = target
        frame["gold"] = frame["label"].map(STANCE_LABELS)
        frames.append(frame[["bench_id", "target", "text", "gold"]])
    pd.concat(frames).to_csv(OUT / "semeval_stance_test.csv", index=False)

    sent = pd.read_parquet(next((BENCH / "sentiment").glob("test-*.parquet")))
    sent["bench_id"] = [f"sentiment-{i:05d}" for i in range(len(sent))]
    sent["gold"] = sent["label"].map(SENTIMENT_LABELS)
    sent[["bench_id", "text", "gold"]].to_csv(OUT / "tweeteval_sentiment_test.csv", index=False)

    rng = np.random.default_rng(SEED)
    ids = corpus.comment_id.to_numpy()
    samples = {
        "unconstrained_500": sorted(rng.choice(ids, 500, replace=False).tolist()),
        "paraphrase_1000": sorted(rng.choice(ids, 1000, replace=False).tolist()),
    }
    (OUT / "samples.json").write_text(json.dumps(samples, indent=1))

    prompts = OUT / "prompts"
    prompts.mkdir(exist_ok=True)
    for src in (ROOT / "prompts").glob("*.txt"):
        shutil.copy(src, prompts / src.name)

    manifest = {
        "seed": SEED,
        "corpus_rows": len(corpus),
        "semeval_rows": int(sum(len(f) for f in frames)),
        "sentiment_rows": len(sent),
        "files": {p.relative_to(OUT).as_posix(): sha256(p)
                  for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "tk3_inputs_marker.json"
                  and p.name != "dataset-metadata.json"},
    }
    (OUT / "tk3_inputs_marker.json").write_text(json.dumps(manifest, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "tk3-anmedsos-inputs",
        "id": f"{owner}/tk3-anmedsos-inputs",
        "licenses": [{"name": "other"}],
    }, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}))


if __name__ == "__main__":
    main(sys.argv[1])  # Kaggle account that will own the private dataset
