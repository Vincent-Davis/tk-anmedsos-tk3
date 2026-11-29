"""RQ1–RQ3 on Qwen labels, plus polarity and engagement by profile.

Weighting: the main estimates give every video equal weight (as RQ2 in TK1);
comment-weighted (pooled) results are reported as the comparison. Uncertainty
comes from resampling videos with replacement.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from common import FIG, SERIES, TAB, TEXT2, style
from labels import PROFILES, analysis_frame

B = 10_000
RNG = np.random.default_rng(20261128)


def video_mean(d: pd.DataFrame, col: str) -> float:
    return float(d.groupby("video_id")[col].mean().mean())


def boot_videos(d: pd.DataFrame, stat, b: int = B) -> np.ndarray:
    groups = [g for _, g in d.groupby("video_id")]
    out = np.empty(b)
    for i in range(b):
        pick = RNG.integers(0, len(groups), len(groups))
        out[i] = stat(pd.concat([groups[k].assign(video_id=f"b{j}") for j, k in enumerate(pick)]))
    return out


def ci(x: np.ndarray) -> list:
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def lpm(d: pd.DataFrame, weighted: bool = True, controls: bool = True) -> float:
    """Coefficient of D_asserted on A_asserted with video fixed effects (within transform)."""
    cols = ["D_asserted"] + (["ld", "lw"] if controls else [])
    X = d[cols].to_numpy(float)
    y = d["A_asserted"].to_numpy(float)
    g = d["video_id"].to_numpy()
    codes, inv = np.unique(g, return_inverse=True)
    n = np.bincount(inv)
    Xd = X - (np.stack([np.bincount(inv, X[:, j]) for j in range(X.shape[1])], 1) / n[:, None])[inv]
    yd = y - (np.bincount(inv, y) / n)[inv]
    w = (1.0 / n[inv]) if weighted else np.ones_like(y)
    XtW = Xd.T * w
    return float(np.linalg.lstsq(XtW @ Xd, XtW @ yd, rcond=None)[0][0])


def obs_exp(d: pd.DataFrame) -> tuple:
    g = d.groupby("video_id")
    expected = float((g.size() * g.D_asserted.mean() * g.A_asserted.mean()).sum())
    observed = int((d.D_asserted & d.A_asserted).sum())
    return observed, expected


def main() -> None:
    df = analysis_frame()
    res = {}
    n = len(df)
    res["flow"] = {
        "corpus": n, "valid": int(df.valid.sum()), "parse_failed": int(df.status.eq("parse_failed").sum()),
        "relevance": df[df.valid].relevance.value_counts().to_dict(),
        "relevant": int(df.relevant.sum()), "analyzable": int(df.analyzable.sum()),
        "analyzable_videos": int(df[df.analyzable].video_id.nunique()),
        "relevant_share_by_context": df[df.valid].groupby("eligibility_reason").relevant.mean().round(4).to_dict(),
        "relevant_share_video_min_max": [float(x) for x in df[df.valid].groupby("video_id").relevant.mean().agg(["min", "max"])],
    }
    rel = df[df.relevant]
    an = df[df.analyzable].copy()
    an["ld"] = np.log1p(an.delay_hours)
    an["lw"] = np.log1p(an.word_count)

    # RQ1: status distributions (relevant) and asserted prevalence (analyzable).
    res["rq1"] = {"status_among_relevant": {dim: rel[dim].value_counts().to_dict() for dim in ("D", "A")}}
    for dim in ("D", "A"):
        col = f"{dim}_asserted"
        res["rq1"][f"{dim}_asserted"] = {
            "video_weighted": video_mean(an, col), "ci95": ci(boot_videos(an, lambda x: video_mean(x, col), 2000)),
            "pooled": float(an[col].mean()),
            "video_range": [float(v) for v in an.groupby("video_id")[col].mean().agg(["min", "max"])],
        }

    # RQ2: four profiles.
    for p in PROFILES:
        an[p] = an.profile.eq(p).astype(int)
    res["rq2"] = {p: {"n": int(an[p].sum()), "pooled": float(an[p].mean()), "video_weighted": video_mean(an, p),
                      "ci95": ci(boot_videos(an, lambda x, p=p: video_mean(x, p), 2000)),
                      "videos_with_any": int((an.groupby("video_id")[p].sum() > 0).sum())} for p in PROFILES}

    # RQ1/RQ2 by video selection context (descriptive only, no test: one context has 5 videos),
    # and with repeated texts collapsed to one comment.
    cols = ["D_asserted", "A_asserted"] + PROFILES
    res["rq12_by_context"] = {ctx: {"videos": int(d.video_id.nunique()), "n": len(d),
                                    **{c: video_mean(d, c) for c in cols}}
                              for ctx, d in an.groupby("eligibility_reason")}
    once = an.drop_duplicates("duplicate_text_group")
    res["rq12_without_repeated_text"] = {"n": len(once), **{c: video_mean(once, c) for c in cols}}

    # RQ3: co-assertion versus within-video independence, and the LPM coefficient.
    o, e = obs_exp(an)
    boots = boot_videos(an, lambda x: lpm(x))
    ratio_boot = boot_videos(an, lambda x: (lambda oe: oe[0] / oe[1])(obs_exp(x)), 2000)
    res["rq3"] = {
        "observed_both": o, "expected_both_within_video": e, "obs_exp_ratio": o / e, "obs_exp_ratio_ci95": ci(ratio_boot),
        "P_A_given_D": float(an[an.D_asserted == 1].A_asserted.mean()),
        "P_A_given_notD": float(an[an.D_asserted == 0].A_asserted.mean()),
        "main": {"beta": lpm(an), "ci95": ci(boots), "bootstrap_ok": int(np.isfinite(boots).sum())},
    }
    dedup = an.drop_duplicates("duplicate_text_group")
    loo = [lpm(an[an.video_id != v]) for v in an.video_id.unique()]
    sens = {
        "comment_weighted": lpm(an, weighted=False),
        "video_FE_only_no_controls": lpm(an, controls=False),
        "without_repeated_text": lpm(dedup),
        "leave_one_video_out_min": float(np.min(loo)), "leave_one_video_out_max": float(np.max(loo)),
        "leave_one_video_out_sign_flips": int(np.sum(np.sign(loo) != np.sign(res["rq3"]["main"]["beta"]))),
    }
    for ctx, d in an.groupby("eligibility_reason"):
        sens[f"context_{ctx}"] = {"beta": lpm(d), "videos": int(d.video_id.nunique()), "n": len(d),
                                  "ci95": ci(boot_videos(d, lambda x: lpm(x), 2000)) if d.video_id.nunique() >= 10 else None}
    res["rq3"]["sensitivity"] = sens

    # Polarity versus narrative profile, and engagement by profile (descriptive only).
    if "polarity" in df.columns:
        grp = df.loc[df.valid].assign(group=lambda x: x.profile.fillna(
            x.relevance.map({"irrelevant": "Tidak relevan", "uncertain": "Relevansi tidak pasti", "relevant": "Relevan, status tidak pasti"})))
        tab = pd.crosstab(grp.group, grp.polarity)
        chi2, p, dof, _ = chi2_contingency(tab.loc[PROFILES])
        k = min(tab.loc[PROFILES].shape) - 1
        res["polarity"] = {"crosstab_row_share": (tab.div(tab.sum(1), axis=0)).round(4).to_dict(orient="index"),
                           "counts": tab.to_dict(orient="index"),
                           "cramers_v_profiles": float(np.sqrt(chi2 / (tab.loc[PROFILES].values.sum() * k))), "chi2_p": float(p)}
    res["engagement_by_profile"] = an.groupby("profile").agg(
        n=("like_count", "size"), likes_median=("like_count", "median"),
        likes_zero_share=("like_count", lambda s: float((s == 0).mean())),
        replies_zero_share=("total_reply_count", lambda s: float((s == 0).mean()))).round(4).to_dict(orient="index")
    (TAB / "rq_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    an.to_parquet(TAB.parent.parent / "data/analyzable.parquet", index=False)
    figures(df, an, res)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


def figures(df: pd.DataFrame, an: pd.DataFrame, res: dict) -> None:
    style()
    # Figure: profile composition per video, sorted by share of "Hanya D".
    share = an.groupby("video_code")[PROFILES].mean()
    share = share.sort_values(["Hanya D", "Hanya A"], ascending=False)
    fig, ax = plt.subplots(figsize=(5.8, 2.4))
    bottom = np.zeros(len(share))
    # "Tidak keduanya" is the absence of both claims, so it gets a neutral grey, not an identity hue.
    for p, c in zip(PROFILES, SERIES[:3] + ["#d6d5d0"]):
        ax.bar(range(len(share)), share[p] * 100, bottom=bottom, color=c, width=0.8, label=p,
               edgecolor="white", linewidth=0.5)
        bottom += share[p].values * 100
    professional = set(an.loc[an.eligibility_reason.eq("professional_ai_use"), "video_code"])
    ax.set_xticks(range(len(share)), [f"{v}*" if v in professional else v for v in share.index], rotation=90, fontsize=6)
    ax.set_ylabel("Komentar yang dapat\ndianalisis (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_profiles_by_video.png")
    plt.close(fig)

    # Figure: RQ3 estimate across specifications.
    s = res["rq3"]["sensitivity"]
    rows = [("Utama (bobot setara per video)", res["rq3"]["main"]["beta"], res["rq3"]["main"]["ci95"]),
            ("Bobot per komentar", s["comment_weighted"], None),
            ("Tanpa kontrol waktu dan panjang", s["video_FE_only_no_controls"], None),
            ("Tanpa teks berulang", s["without_repeated_text"], None),
            ("Keluarkan satu video (rentang)", None, [s["leave_one_video_out_min"], s["leave_one_video_out_max"]])]
    for key, label in (("context_labour_impact", "Hanya video dampak pekerjaan"),
                       ("context_professional_ai_use", "Hanya video penggunaan profesional")):
        if key in s:
            rows.append((f"{label} ({s[key]['videos']} video)", s[key]["beta"], s[key]["ci95"]))
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    for i, (label, b, interval) in enumerate(rows[::-1]):
        if interval and b is None:  # leave-one-video-out range, not a confidence interval
            ax.plot([interval[0] * 100, interval[1] * 100], [i, i], color=TEXT2, linewidth=1,
                    marker="|", markersize=7)
        elif interval:
            ax.plot([interval[0] * 100, interval[1] * 100], [i, i], color=SERIES[0], linewidth=2)
        if b is not None:
            ax.plot(b * 100, i, "o", color=SERIES[0], markersize=5, markeredgecolor="white", markeredgewidth=1)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlabel("Selisih peluang A ditegaskan bila D ditegaskan (poin persentase)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rq3_specs.png")
    plt.close(fig)

    # Figure: polarity within each narrative profile.
    if "polarity" in res:
        order = PROFILES + ["Tidak relevan"]
        shares = pd.DataFrame(res["polarity"]["crosstab_row_share"]).T.reindex(order)[["negative", "neutral", "positive"]]
        colors = {"negative": SERIES[1], "neutral": "#b9b8b2", "positive": SERIES[0]}
        names = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
        fig, ax = plt.subplots(figsize=(5.8, 1.9))
        left = np.zeros(len(order))
        for col in shares.columns:
            ax.barh(range(len(order)), shares[col] * 100, left=left, color=colors[col], label=names[col],
                    edgecolor="white", linewidth=0.8, height=0.7)
            for i, v in enumerate(shares[col]):
                if v >= 0.08:
                    ax.text(left[i] + v * 50, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=6.5,
                            color="white" if col != "neutral" else "#0b0b0b")
            left += shares[col].values * 100
        ax.set_yticks(range(len(order)), order)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Komentar (%)")
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "fig_polarity_by_profile.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
