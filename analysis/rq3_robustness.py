"""RQ3 robustness: repeat the co-assertion test with other definitions and another classifier.

Same comments (Qwen-relevant and analyzable) and the same estimators as rq.py; only the
D and A labels change.
- qwen_D_mentioned: Qwen labels, but D counts when asserted or denied (mention, not assertion).
- nli_t0.5 / nli_t0.3: DeBERTa NLI labels; a dimension counts when its entailment probability
  reaches 0.5 (default, uses no labels) or 0.3 (a lower cut that flags more comments).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score

from common import FIG, SERIES, TAB, TEXT2, style
from labels import analysis_frame
from rq import boot_videos, ci, lpm, obs_exp


def main() -> None:
    df = analysis_frame()
    an = df[df.analyzable].copy()
    an["ld"] = np.log1p(an.delay_hours)
    an["lw"] = np.log1p(an.word_count)
    out = {"n": len(an), "videos": int(an.video_id.nunique())}
    variants = {"qwen_D_mentioned": an.assign(D_asserted=an.D.isin(["asserted", "denied"]).astype(int))}
    for t in (0.5, 0.3):
        variants[f"nli_t{t}"] = an.assign(D_asserted=(an.nli_D >= t).astype(int), A_asserted=(an.nli_A >= t).astype(int))
    for name, d in variants.items():
        o, e = obs_exp(d)
        out[name] = {
            "D_share": float(d.D_asserted.mean()), "A_share": float(d.A_asserted.mean()),
            "observed_both": o, "expected_both_within_video": e, "obs_exp_ratio": o / e,
            "obs_exp_ratio_ci95": ci(boot_videos(d, lambda x: (lambda oe: oe[0] / oe[1])(obs_exp(x)), 2000)),
            "P_A_given_D": float(d[d.D_asserted == 1].A_asserted.mean()),
            "P_A_given_notD": float(d[d.D_asserted == 0].A_asserted.mean()),
            "beta": lpm(d), "beta_ci95": ci(boot_videos(d, lambda x: lpm(x), 2000)),
            "kappa_with_qwen": {dim: float(cohen_kappa_score(an[f"{dim}_asserted"], d[f"{dim}_asserted"])) for dim in ("D", "A")},
        }
        print(name, out[name])
    (TAB / "rq3_robustness.json").write_text(json.dumps(out, indent=1))
    figure(json.loads((TAB / "rq_results.json").read_text())["rq3"], out)


def figure(rq3: dict, rob: dict) -> None:
    """Coefficient of D on A across specifications (rq.py) and definitions/classifiers (this script)."""
    s = rq3["sensitivity"]
    main = [("Utama (bobot setara per video)", rq3["main"]["beta"], rq3["main"]["ci95"]),
            ("Bobot per komentar", s["comment_weighted"], None),
            ("Tanpa kontrol waktu dan panjang", s["video_FE_only_no_controls"], None),
            ("Tanpa teks berulang", s["without_repeated_text"], None),
            ("Keluarkan satu video (rentang)", None, [s["leave_one_video_out_min"], s["leave_one_video_out_max"]]),
            (f"Hanya video dampak pekerjaan ({s['context_labour_impact']['videos']} video)",
             s["context_labour_impact"]["beta"], s["context_labour_impact"]["ci95"]),
            (f"Hanya video penggunaan profesional ({s['context_professional_ai_use']['videos']} video)",
             s["context_professional_ai_use"]["beta"], s["context_professional_ai_use"]["ci95"])]
    other = [("Qwen, D disebut (ditegaskan atau disangkal)", rob["qwen_D_mentioned"]["beta"], rob["qwen_D_mentioned"]["beta_ci95"]),
             ("Label DeBERTa NLI, ambang 0,5", rob["nli_t0.5"]["beta"], rob["nli_t0.5"]["beta_ci95"]),
             ("Label DeBERTa NLI, ambang 0,3", rob["nli_t0.3"]["beta"], rob["nli_t0.3"]["beta_ci95"])]
    rows = [(r, SERIES[0]) for r in main] + [(r, SERIES[1]) for r in other]
    style()
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    n = len(rows)
    for i, ((label, b, interval), color) in enumerate(rows):
        y = n - 1 - i
        if interval and b is None:  # leave-one-video-out range, not a confidence interval
            ax.plot([interval[0] * 100, interval[1] * 100], [y, y], color=TEXT2, linewidth=1, marker="|", markersize=7)
        elif interval:
            ax.plot([interval[0] * 100, interval[1] * 100], [y, y], color=color, linewidth=2)
        if b is not None:
            ax.plot(b * 100, y, "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1)
    ax.axhline(len(other) - 0.5, color="#e4e3df", linewidth=0.8)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_yticks(range(n), [r[0][0] for r in rows][::-1])
    ax.set_xlabel("Koefisien D terhadap peluang A (poin persentase)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rq3_specs.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
