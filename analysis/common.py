"""Shared paths, data loading, and chart style for the TK3 analysis."""
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
# Folder holding comments.parquet and video_manifest.csv from the collection pipeline.
TK2 = Path(os.environ.get("TK3_CORPUS_DIR", ROOT.parent / "TK2/pipeline/data/tk2-20261027/processed"))
DATA = ROOT / "data"
FIG = ROOT / "outputs/figures"
TAB = ROOT / "outputs/tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill, light mode), fixed slot order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CONTEXT_LABEL = {"labour_impact": "Dampak pekerjaan", "professional_ai_use": "Penggunaan profesional"}


def load_corpus() -> pd.DataFrame:
    comments = pd.read_parquet(TK2 / "comments.parquet")
    videos = pd.read_csv(TK2 / "video_manifest.csv")
    videos = videos[videos.selected.astype(bool)]
    order = videos.sort_values("video_published_at").video_id.tolist()
    codes = {v: f"V{i + 1:02d}" for i, v in enumerate(order)}
    videos = videos.assign(video_code=videos.video_id.map(codes))
    keep = ["video_id", "video_code", "eligibility_reason", "video_published_at", "eligible_english_comments"]
    return comments.merge(videos[keep], on="video_id", how="left", suffixes=("", "_v")), videos


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
