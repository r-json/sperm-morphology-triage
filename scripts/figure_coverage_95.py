"""Accuracy-coverage curves for the 95% push (deliverable 3).

Per dataset (small multiples, one y-axis each):
  * pooled curves of the outer predictions (descriptive: thresholds not fitted on held-out
    data): AniFA (purged), the joint SVM, and H12 agreement deferral (joint SVM's class,
    accepted when AniFA agrees; score = smaller of the two confidences);
  * certified operating points where they exist (SGR at 95%, δ = 0.05): mean coverage and
    pooled realised accuracy over the 25 test folds (SMIDS: 20% calibration split; HuSHeM:
    cross-fitted, approximate).

Writes results/method/x95/figures/accuracy_coverage.png and accuracy_coverage_points.csv.
Usage: python scripts/figure_coverage_95.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.evaluation.selective import risk_coverage_curve
from spermtriage.method.analysis import load_predictions
from spermtriage.method.selective95 import agreement_scores

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"AniFA": "#2a78d6", "Joint SVM": "#eb6834", "Agreement (H12)": "#1baf7a"}
# SMIDS: `concat_svm`, the model whose certified run was pre-registered for H12.
JOINT = {"hushem": "concat_svm_tuned", "smids": "concat_svm"}
FALLBACK_JOINT = "concat_svm"
ROOT = project_root() / "results" / "method"


def _joint(ds: str) -> str:
    path = ROOT / "x95" / ds / f"{JOINT[ds]}__predictions.csv"
    return JOINT[ds] if path.exists() else FALLBACK_JOINT


def _with_conf(df: pd.DataFrame) -> pd.DataFrame:
    probs = df.filter(like="prob_").to_numpy()
    out = df[["repeat", "fold", "image_id", "label_idx", "pred"]].copy()
    out["confidence"] = probs.max(1)
    return out.sort_values(["repeat", "fold", "image_id"]).reset_index(drop=True)


def curves(ds: str) -> dict[str, pd.DataFrame]:
    a = _with_conf(load_predictions("x95", ds, "anifa"))
    j = _with_conf(load_predictions("x95", ds, _joint(ds)))
    assert (a["image_id"] == j["image_id"]).all()
    out = {}
    for name, (score, correct) in {
        "AniFA": (a["confidence"].to_numpy(), (a.pred == a.label_idx).to_numpy()),
        "Joint SVM": (j["confidence"].to_numpy(), (j.pred == j.label_idx).to_numpy()),
        "Agreement (H12)": agreement_scores(j, a),
    }.items():
        cov, risk = risk_coverage_curve(score, correct)
        out[name] = pd.DataFrame({"coverage": cov, "accuracy": 1 - risk})
    return out


def certified(ds: str) -> list[dict]:
    """Certified points from whatever selective runs exist."""
    base = ROOT / "x95-selective" / ds
    kind = "crossfit" if ds == "hushem" else "selective"
    joint = _joint(ds) if ds == "hushem" else "concat_svm"
    files = {
        "AniFA": base / f"anifa__{kind}_folds.csv",
        "Joint SVM": base / f"{joint}__{kind}_folds.csv",
        "Agreement (H12)": base / f"agree_{joint}__anifa__{kind}_folds.csv",
    }
    pts = []
    for name, path in files.items():
        if not path.exists():
            continue
        f = pd.read_csv(path)
        acc = f.dropna(subset=["selective_accuracy"])
        pooled = (acc.selective_accuracy * acc.n_accepted).sum() / max(acc.n_accepted.sum(), 1)
        pts.append(
            {
                "dataset": ds,
                "series": name,
                "kind": kind,
                "coverage_mean": float(f.coverage.mean()),
                "coverage_sd": float(f.coverage.std(ddof=1)),
                "pooled_selective_accuracy": float(pooled) if acc.n_accepted.sum() else np.nan,
                "folds_with_acceptance": int((f.n_accepted > 0).sum()),
            }
        )
    return pts


def main() -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, sharey=True)
    points = []
    curves_end = {
        ds: {n: float(c.accuracy.iloc[-1]) for n, c in curves(ds).items()}
        for ds in ("hushem", "smids")
    }
    names = ("HuSHeM (216)", "SMIDS (2,947)")
    for ax, ds, title in zip(axes, ("hushem", "smids"), names, strict=True):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.axhline(95, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(3, 94.7, "95% target", color=INK_2, fontsize=9, va="top")
        ends = []
        for name, c in curves(ds).items():
            ax.plot(
                100 * c.coverage,
                100 * c.accuracy,
                color=SERIES[name],
                linewidth=2,
                solid_capstyle="round",
                label=name,
                zorder=2,
            )
            ends.append([100 * c.accuracy.iloc[-1], name])
        # Direct labels at the line ends, spread apart so they never overlap.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 1.6)
        for y, name in ends:
            ax.annotate(
                f"{name} {100 * curves_end[ds][name]:.1f}%",
                (100, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
                annotation_clip=False,
            )
        for p in certified(ds):
            points.append(p)
            if np.isnan(p["pooled_selective_accuracy"]):
                continue
            ax.scatter(
                100 * p["coverage_mean"],
                100 * p["pooled_selective_accuracy"],
                s=70,
                color=SERIES[p["series"]],
                edgecolors=SURFACE,
                linewidths=2,
                zorder=3,
            )
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_ylim(75, 100.5)
        ax.set_xlabel("Coverage: % of images accepted, most confident first", color=INK_2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2)
    axes[0].set_ylabel("Accuracy on accepted images (%)", color=INK_2)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.text(
        0.01,
        0.01,
        "Lines: pooled outer predictions, 25 folds (descriptive).\n"
        "Dots: certified operating points (SGR, 95%, δ = 0.05): mean coverage and "
        "realised accuracy over 25 test folds (SMIDS). HuSHeM: no fold could be certified, "
        "even with cross-fitted calibration.",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.08, 0.95, 1), w_pad=9)
    out = ROOT / "x95" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "accuracy_coverage.png", dpi=160, facecolor=SURFACE)
    pd.DataFrame(points).to_csv(
        out / "accuracy_coverage_points.csv", index=False, float_format="%.4f"
    )
    print(pd.DataFrame(points).to_string(index=False) if points else "no certified points yet")


if __name__ == "__main__":
    main()
