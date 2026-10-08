"""Accuracy-coverage curves for the 92% push: AniFA, the best single GPU baseline and the
pre-registered primary fusion (F1 linear pool). Pooled out-of-fold predictions over 5 repeats
(descriptive; no certified points: the GPU members have no calibration predictions).

Writes results/method/x92/figures/accuracy_coverage_92.png.
Usage: python scripts/figure_coverage_92.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spermtriage.config import project_root
from spermtriage.evaluation.selective import risk_coverage_curve
from spermtriage.method.fusion92 import systems

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
SERIES = {
    "hushem": [
        ("AniFA v1", "anifa"),
        ("Ilhan & Serbes", "ilhan_serbes"),
        ("F1 linear pool", "F1 linear pool"),
    ],
    "smids": [
        ("AniFA v1", "anifa"),
        ("Kılıç full", "kilic_full"),
        ("F1 linear pool", "F1 linear pool"),
    ],
}


def curves(ds: str) -> dict[str, pd.DataFrame]:
    keys, probs = systems(ds)
    y = keys["label_idx"].to_numpy()
    out = {}
    for label, name in SERIES[ds]:
        p = probs[name]
        cov, risk = risk_coverage_curve(p.max(1), p.argmax(1) == y)
        out[label] = pd.DataFrame({"coverage": cov, "accuracy": 1 - risk})
    return out


def main() -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, sharey=True)
    names = ("HuSHeM (216)", "SMIDS (2,947)")
    for ax, ds, title in zip(axes, ("hushem", "smids"), names, strict=True):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.axhline(95, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(3, 94.7, "95% target", color=INK_2, fontsize=9, va="top")
        ends = []
        for (label, c), colour in zip(curves(ds).items(), COLOURS, strict=True):
            ax.plot(
                100 * c.coverage,
                100 * c.accuracy,
                color=colour,
                linewidth=2,
                solid_capstyle="round",
                label=label,
                zorder=2,
            )
            ends.append([100 * c.accuracy.iloc[-1], label, 100 * c.accuracy.iloc[-1]])
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 1.6)
        for y, label, acc in ends:
            ax.annotate(
                f"{label} {acc:.1f}%",
                (100, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
                annotation_clip=False,
            )
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_ylim(75, 100.5)
        ax.set_xlabel("Coverage: % of images accepted, most confident first", color=INK_2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    axes[0].set_ylabel("Accuracy on accepted images (%)", color=INK_2)
    fig.text(
        0.01,
        0.01,
        "Pooled out-of-fold predictions, 5 repeats (descriptive). GPU members on their own "
        "Kaggle fold partition; all predictions are out-of-fold per image.\n"
        "No certified points: the GPU members have no calibration-split predictions.",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.08, 0.95, 1), w_pad=9)
    out = project_root() / "results" / "method" / "x92" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "accuracy_coverage_92.png", dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main()
