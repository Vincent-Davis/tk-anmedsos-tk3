"""Download the human-labelled TweetEval splits used to evaluate and compare the classifiers.

Stance: SemEval-2016 Task 6 (five targets). Sentiment: SemEval-2017 Task 4.
The dataset revision is pinned so every run reads the same files.
"""
from huggingface_hub import snapshot_download

from common import ROOT

REPO = "cardiffnlp/tweet_eval"
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
CONFIGS = ["stance_abortion", "stance_atheism", "stance_climate", "stance_feminist", "stance_hillary", "sentiment"]

if __name__ == "__main__":
    path = snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                             allow_patterns=[f"{c}/{s}-*.parquet" for c in CONFIGS for s in ("train", "validation", "test")] + ["README.md"],
                             local_dir=ROOT / "data/benchmarks/tweet_eval")
    print(path)
