"""Descriptive analytics on the TK2 corpus (before any model labels)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CONTEXT_LABEL, FIG, SERIES, TAB, TEXT2, load_corpus, style


def q(s: pd.Series, p: float) -> float:
    return float(np.quantile(s, p))


def main() -> None:
    df, videos = load_corpus()
    per_video = df.groupby("video_id").size()
    dup_groups = df.duplicate_text_group.duplicated(keep=False)
    out = {
        "dataset": {
            "comments": len(df), "videos": df.video_id.nunique(), "channels": df.channel_id.nunique(),
            "per_video_min": int(per_video.min()), "per_video_median": float(per_video.median()),
            "per_video_max": int(per_video.max()), "videos_at_cap_400": int((per_video == 400).sum()),
            "context_videos": videos.eligibility_reason.map(CONTEXT_LABEL).value_counts().to_dict(),
            "context_comments": df.eligibility_reason.map(CONTEXT_LABEL).value_counts().to_dict(),
            "rows_in_repeated_text_groups": int(dup_groups.sum()),
            "extra_rows_beyond_first_copy": int(df.duplicate_text_group.duplicated().sum()),
        },
        "temporal": {
            "upload_month_videos": videos.video_published_at.str[:7].value_counts().sort_index().to_dict(),
            "delay_hours_median": float(df.delay_hours.median()),
            "share_within_24h": float((df.delay_hours < 24).mean()),
            "share_within_72h": float((df.delay_hours < 72).mean()),
            "share_within_7d": float((df.delay_hours < 168).mean()),
            # equal weight per video: median of each video's own share within 24 h
            "video_median_share_within_24h": float(df.groupby("video_id").delay_hours.apply(lambda s: (s < 24).mean()).median()),
        },
        "content": {
            "words_median": float(df.word_count.median()), "words_p25": q(df.word_count, .25),
            "words_p75": q(df.word_count, .75), "words_p90": q(df.word_count, .90),
            "share_5_words_or_less": float((df.word_count <= 5).mean()),
            "share_over_100_words": float((df.word_count > 100).mean()),
        },
        "engagement": {},
    }
    for col in ("like_count", "total_reply_count"):
        s = df[col].astype(float)
        out["engagement"][col] = {
            "share_zero": float((s == 0).mean()), "median": float(s.median()), "mean": float(s.mean()),
            "p90": q(s, .9), "p99": q(s, .99), "max": float(s.max()),
            "top1pct_share_of_total": float(s[s >= q(s, .99)].sum() / s.sum()),
        }
    rho, p = spearmanr(df.delay_hours, df.like_count.astype(float))
    out["engagement"]["spearman_delay_likes"] = {"rho": float(rho), "p": float(p)}
    (TAB / "descriptive.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # Figure: (a) upload month of the 40 videos, (b) comment arrival within the 30-day window.
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
    months = pd.period_range("2025-01", "2026-06", freq="M")
    counts = videos.video_published_at.str[:7].value_counts().reindex([str(m) for m in months], fill_value=0)
    ax1.bar(range(len(months)), counts.values, color=SERIES[0], width=0.75)
    ticks = [i for i, m in enumerate(months) if m.month in (1, 4, 7, 10)]
    bulan = {1: "Jan", 4: "Apr", 7: "Jul", 10: "Okt"}
    ax1.set_xticks(ticks, [f"{bulan[months[i].month]}\n{months[i].year}" for i in ticks])
    ax1.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.set_ylabel("Jumlah video")
    ax1.set_title("(a) Bulan unggah video", loc="left", fontsize=8, color=TEXT2)

    days = np.arange(0, 30.5, 0.5)
    curves = np.array([[(g.delay_hours < d * 24).mean() for d in days] for _, g in df.groupby("video_id")])
    ax2.fill_between(days, np.quantile(curves, .25, 0) * 100, np.quantile(curves, .75, 0) * 100,
                     color=SERIES[0], alpha=0.18, linewidth=0, label="IQR antarvideo")
    ax2.plot(days, np.median(curves, 0) * 100, color=SERIES[0], linewidth=2, label="Median antarvideo")
    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Hari sejak video diunggah")
    ax2.set_ylabel("Komentar kumulatif (%)")
    ax2.set_title("(b) Waktu kedatangan komentar", loc="left", fontsize=8, color=TEXT2)
    ax2.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_temporal.png")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
