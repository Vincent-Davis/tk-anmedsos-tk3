"""Load Qwen outputs and derive the analysis frame used by every RQ script."""
import json
from pathlib import Path

import pandas as pd

from common import DATA, load_corpus

QWEN = DATA / "qwen"


def read_jsonl(path: Path) -> pd.DataFrame:
    with path.open() as fh:
        return pd.DataFrame([json.loads(line) for line in fh if line.strip()])


def qwen_frame(task: str = "corpus_main") -> pd.DataFrame:
    q = read_jsonl(QWEN / f"{task}.jsonl").rename(columns={"id": "comment_id"})
    keep = ["comment_id", "status", "relevance", "D", "A", "evidence_D", "evidence_A", "attempt"]
    return q[[c for c in keep if c in q.columns]]


def analysis_frame() -> pd.DataFrame:
    """Corpus joined with Qwen labels, polarity, and NLI scores, plus derived flags."""
    df, _ = load_corpus()
    df = df.merge(qwen_frame(), on="comment_id", how="left", validate="one_to_one")
    for extra in ("polarity_corpus", "nli_corpus"):
        path = DATA / f"{extra}.parquet"
        if path.exists():
            df = df.merge(pd.read_parquet(path), on="comment_id", how="left", validate="one_to_one")
    df["valid"] = df.status.eq("valid")
    df["relevant"] = df.valid & df.relevance.eq("relevant")
    # Komentar yang dapat dianalisis: relevant and neither dimension uncertain.
    df["analyzable"] = df.relevant & ~df.D.eq("uncertain") & ~df.A.eq("uncertain")
    df["D_asserted"] = df.D.eq("asserted").astype(int)
    df["A_asserted"] = df.A.eq("asserted").astype(int)
    df["profile"] = pd.NA
    a = df.analyzable
    df.loc[a, "profile"] = (df.loc[a, "D_asserted"].map({1: "D", 0: ""})
                            + df.loc[a, "A_asserted"].map({1: "A", 0: ""})).replace(
        {"DA": "Keduanya", "D": "Hanya D", "A": "Hanya A", "": "Tidak keduanya"})
    return df


PROFILES = ["Hanya D", "Hanya A", "Keduanya", "Tidak keduanya"]
