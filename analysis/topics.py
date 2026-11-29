"""BERTopic on relevant comments, with coherence, seed stability, and topic-by-profile tables.

Stage 0 (`python topics.py embed`) caches sentence embeddings for the whole corpus.
Stage 1 (`python topics.py grid`): fit HDBSCAN with both cluster-selection modes over
five min_cluster_size values and pick one configuration by the rule in `choose`,
fixed before any topic is read.
Stage 2 (`python topics.py final`): fit the chosen configuration with 5 seeds, report
stability, and write assignments plus representative documents.
Topic labels are written by the researchers after reading terms and documents.
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

from common import DATA, TAB, load_corpus
from labels import analysis_frame

EMBED = "sentence-transformers/all-mpnet-base-v2"
SEEDS = [11, 22, 33, 44, 55]
MIN_SAMPLES = 10
GRID = [(sel, mcs) for sel in ("eom", "leaf") for mcs in (15, 25, 40, 60, 90)]


def embed() -> None:
    """Embed every corpus comment once; embeddings do not depend on the Qwen labels."""
    from huggingface_hub import model_info
    revision = model_info(EMBED).sha
    df, _ = load_corpus()
    emb = SentenceTransformer(EMBED, revision=revision, device="mps").encode(
        df.text_original.astype(str).tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    np.savez(DATA / "embeddings_corpus.npz", ids=df.comment_id.to_numpy(dtype=str), emb=emb, revision=revision)
    print(emb.shape, revision)


def corpus():
    df = analysis_frame()
    rel = df[df.relevant].reset_index(drop=True)
    z = np.load(DATA / "embeddings_corpus.npz")
    row = {c: i for i, c in enumerate(z["ids"])}
    emb = z["emb"][[row[c] for c in rel.comment_id.astype(str)]]
    return rel, emb, str(z["revision"])


def clean(docs):
    """Mirror BERTopic 0.17.4 `_preprocess_text`: c-TF-IDF counts words in this cleaned text."""
    out = [re.sub(r"[^A-Za-z0-9 ]+", "", d.replace("\n", " ").replace("\t", " ")) for d in docs]
    return [d if d else "emptydoc" for d in out]


def vectorizer(docs):
    """Vocabulary filtered at comment level (min_df=5 comments).

    BERTopic fits its vectorizer on one joined document per topic, so a min_df set
    there would count topics and drop exactly the words that distinguish topics.
    """
    vocab = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5).fit(clean(docs)).vocabulary_
    return CountVectorizer(stop_words="english", ngram_range=(1, 2), vocabulary=sorted(vocab))


def fit(docs, emb, mcs, seed, selection):
    vec = vectorizer(docs)
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=mcs, min_samples=MIN_SAMPLES, metric="euclidean",
                              cluster_selection_method=selection, prediction_data=True),
        vectorizer_model=vec, top_n_words=10, calculate_probabilities=False)
    topics, _ = model.fit_transform(docs, emb)
    return model, np.asarray(topics)


def coherence(model, docs) -> tuple:
    analyzer = CountVectorizer(stop_words="english").build_analyzer()
    texts = [analyzer(d) for d in clean(docs)]
    dictionary = Dictionary(texts)
    words = []
    for t in sorted(k for k in model.get_topics() if k != -1):
        uni = [w for w, _ in model.get_topic(t) if " " not in w and w in dictionary.token2id][:10]
        if len(uni) >= 3:
            words.append(uni)
    cm = CoherenceModel(topics=words, texts=texts, dictionary=dictionary, coherence="c_npmi")
    per = cm.get_coherence_per_topic()
    return float(np.mean(per)), per


def choose(rows: list) -> dict:
    """Selection rule, fixed before reading topics.

    1. Drop degenerate fits whose largest topic holds more than half of the documents.
    2. Keep fits with 5-30 topics, a number the researchers can read and label.
    3. Take the highest mean NPMI; ties go to the lower outlier share.
    """
    ok = [r for r in rows if r["largest_topic_share"] <= 0.5 and 5 <= r["topics"] <= 30]
    return max(ok, key=lambda r: (round(r["npmi"], 3), -r["outlier_share"]))


def grid() -> None:
    rel, emb, _ = corpus()
    docs = rel.text_original.tolist()
    rows = []
    for sel, mcs in GRID:
        model, topics = fit(docs, emb, mcs, SEEDS[0], sel)
        npmi, _ = coherence(model, docs)
        sizes = np.bincount(topics[topics >= 0]) if (topics >= 0).any() else np.array([0])
        rows.append({"selection": sel, "min_cluster_size": mcs, "min_samples": MIN_SAMPLES,
                     "topics": int(len(set(topics)) - (-1 in topics)), "outlier_share": float((topics == -1).mean()),
                     "largest_topic_share": float(sizes.max() / len(topics)), "npmi": npmi})
        print(rows[-1])
    out = {"n_docs": len(docs), "rule": choose.__doc__, "grid": rows, "chosen": choose(rows)}
    (TAB / "topics_grid.json").write_text(json.dumps(out, indent=1))
    print("chosen", out["chosen"])


def final() -> None:
    chosen = json.loads((TAB / "topics_grid.json").read_text())["chosen"]
    sel, mcs = chosen["selection"], chosen["min_cluster_size"]
    rel, emb, revision = corpus()
    docs = rel.text_original.tolist()
    runs = [fit(docs, emb, mcs, s, sel) for s in SEEDS]
    model, topics = runs[0]
    npmi, per_topic = coherence(model, docs)

    def top_words(m):
        return {t: {w for w, _ in m.get_topic(t)} for t in m.get_topics() if t != -1}

    base = top_words(model)
    stability = []
    for m, t in runs[1:]:
        other = top_words(m)
        best = [max(len(base[k] & o) / len(base[k] | o) for o in other.values()) for k in base]
        stability.append({"ari_all_docs": float(adjusted_rand_score(topics, t)), "mean_best_jaccard_top10": float(np.mean(best))})
    rel["topic"] = topics
    profiles = rel.groupby("topic").profile.value_counts(normalize=True).unstack(fill_value=0).round(4)
    polarity = rel.groupby("topic").polarity.value_counts(normalize=True).unstack(fill_value=0).round(4) if "polarity" in rel else None
    info = []
    for t in sorted(set(topics)):
        sub = rel[rel.topic == t]
        # int(): BERTopic returns the whole dict for a non-int key such as numpy.int64.
        reps = model.get_representative_docs(int(t)) if t != -1 else []
        info.append({"topic": int(t), "size": len(sub), "share": len(sub) / len(rel),
                     "words": [w for w, _ in model.get_topic(t)] if t != -1 else [],
                     "videos": int(sub.video_id.nunique()),
                     "representative_ids": rel.loc[rel.text_original.isin(reps), "comment_id"].tolist()[:3],
                     "profile_share": profiles.loc[t].to_dict() if t in profiles.index else {},
                     "polarity_share": polarity.loc[t].to_dict() if polarity is not None and t in polarity.index else {}})
    out = {"embedding": EMBED, "embedding_revision": revision, "selection": sel, "min_cluster_size": mcs,
           "min_samples": MIN_SAMPLES, "n_docs": len(docs), "npmi_mean": npmi,
           "npmi_per_topic": per_topic, "outlier_share": float((topics == -1).mean()),
           "seed_stability": stability, "topics": info}
    (TAB / "topics_final.json").write_text(json.dumps(out, indent=1, default=float))
    rel[["comment_id", "topic"]].to_parquet(DATA / "topic_assignments.parquet", index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "topics"}, indent=1, default=float))
    for i in info:
        print(i["topic"], i["size"], i["videos"], i["words"][:8])


if __name__ == "__main__":
    {"embed": embed, "grid": grid, "final": final}[sys.argv[1]]()
