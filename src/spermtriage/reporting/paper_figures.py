"""Vector figures for paper D, rebuilt from results files (skill ``paper-numbers``).

IEEE one-column width (3.5 in), 8 pt text, Okabe-Ito colours with one fixed colour and
marker per system, TrueType fonts (fonttype 42), and no creation date in the PDF so that a
rebuild is byte-identical.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from spermtriage.reporting import numbers as nb

WIDTH = 3.5
COLORS = {"T*": "#0072B2", "AniFA": "#D55E00", "Ilhan-8": "#009E73"}
MARKERS = {"T*": "o", "AniFA": "s", "Ilhan-8": "^"}
LABELS = {"T*": r"$T^\ast$ (fused)", "AniFA": "AniFA", "Ilhan-8": "Ilhan & Serbes 8-view"}
GREY = "#999999"


def _style() -> None:
    # Start from matplotlib's defaults so the output never depends on what ran before
    # (other figure code in the same process changes rcParams).
    matplotlib.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def fig_accuracy_coverage(out: Path) -> Path:
    """Accuracy of the accepted images against coverage (pooled SMIDS test folds), with each
    system's certified LTT operating point (mean coverage, pooled accepted accuracy)."""
    s = nb.load(nb.SCORES)
    _style()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    target = nb.values()["ProtoTargetAcc"]
    for name in ("T*", "Ilhan-8", "AniFA"):
        t = s[s.system == name].sort_values("conf", ascending=False)
        ok = (t.pred == t.y).to_numpy()
        k = np.arange(1, len(ok) + 1)
        cov, acc = 100 * k / len(ok), 100 * np.cumsum(ok) / k
        keep = cov >= 5
        ax.plot(
            cov[keep],
            acc[keep],
            color=COLORS[name],
            label=LABELS[name],
            linestyle="-" if name == "T*" else ("--" if name == "AniFA" else ":"),
        )
        a = t[t.accepted]
        ax.plot(
            100 * t.accepted.mean(),
            100 * (a.pred == a.y).mean(),
            marker=MARKERS[name],
            color=COLORS[name],
            markersize=5,
            markeredgecolor="black",
            markeredgewidth=0.5,
            linestyle="none",
        )
    ax.axhline(target, color=GREY, linewidth=0.8, linestyle="-.")
    ax.text(6, target + 0.25, "target", color=GREY, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_ylim(85, 100.5)
    ax.set_xlabel("Coverage: share of test images auto-classified (%)")
    ax.set_ylabel("Accuracy of accepted images (%)")
    handles, _ = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color="white",
            markerfacecolor=GREY,
            markeredgecolor="black",
            markeredgewidth=0.5,
            markersize=5,
            label="Certified operating point (LTT)",
        )
    )
    ax.legend(handles=handles, loc="lower left", frameon=False)
    return _save(fig, out / "fig_accuracy_coverage.pdf")


def fig_min_n(out: Path) -> Path:
    """Certified coverage when SMIDS calibration splits are subsampled to n images (P1b),
    with the calibration sizes HuSHeM and SMIDS actually provide."""
    d = nb.load(nb.POST)["P1_min_calibration_size"]
    curve = pd.DataFrame(d["curve"])
    full = curve[curve.n_cal == "all"].iloc[0]
    sub = curve[curve.n_cal != "all"].astype({"n_cal": int})
    n_smids = float(np.mean(d["smids_sessionE_n_calib_range"]))
    xs = np.append(sub.n_cal.to_numpy(), n_smids)
    cov = np.append(sub.coverage_mean_pct.to_numpy(), full.coverage_mean_pct)
    lo = np.append(sub.coverage_p10_pct.to_numpy(), full.coverage_p10_pct)
    hi = np.append(sub.coverage_p90_pct.to_numpy(), full.coverage_p90_pct)
    share = 100 * np.append(sub.share_certifying_anything.to_numpy(), 1.0)
    _style()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    ax.fill_between(xs, lo, hi, color=COLORS["T*"], alpha=0.15, linewidth=0)
    ax.plot(xs, cov, color=COLORS["T*"], marker="o", markersize=3, label="Mean certified coverage")
    ax.plot(
        xs,
        share,
        color="black",
        linestyle="--",
        marker="x",
        markersize=3,
        label="Draws certifying anything",
    )
    h_lo, h_hi = d["hushem_setB_n_calib_range"]
    ax.axvspan(h_lo, h_hi, color=COLORS["AniFA"], alpha=0.25, linewidth=0)
    ax.text(h_hi * 1.08, 30, "HuSHeM\nfolds", color=COLORS["AniFA"], fontsize=7, va="top")
    ax.axvline(nb.values()["MinnLtt"], color=GREY, linestyle=":", linewidth=0.8)
    ax.text(
        nb.values()["MinnLtt"] * 1.06,
        50,
        "LTT minimum",
        color=GREY,
        fontsize=7,
        rotation=90,
        va="center",
    )
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400, 583])
    ax.set_xticklabels(["25", "50", "100", "200", "400", "583"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(20, 700)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Calibration images per fold (log scale)")
    ax.set_ylabel("Percent")
    ax.legend(loc="upper left", bbox_to_anchor=(0.16, 1.02), frameon=False)
    return _save(fig, out / "fig_min_n.pdf")


def fig_per_class(out: Path) -> Path:
    """Per true class under the confirmed certificate (pooled SMIDS test folds): referral
    rate and the accuracy of accepted images, with fold-mean 95% intervals."""
    v = nb.values()
    classes = [("Normal", "Normal"), ("Abnormal", "Abnormal"), ("Non-sperm", "NonSperm")]
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 1.9))
    x = np.arange(len(classes))
    ref = [100 * v[f"Cert{k}Referral"] for _, k in classes]
    a1.bar(x, ref, color=COLORS["T*"], width=0.6)
    a1.set_xticks(x, [c for c, _ in classes], rotation=25, ha="right")
    a1.set_ylabel("Referred to expert (%)")
    a1.set_ylim(0, 35)
    acc = np.array([v[f"Cert{k}AccMean"] for _, k in classes])
    lo = acc - np.array([v[f"Cert{k}AccCiLo"] for _, k in classes])
    hi = np.array([v[f"Cert{k}AccCiHi"] for _, k in classes]) - acc
    a2.errorbar(
        x, acc, yerr=[lo, hi], fmt="o", color=COLORS["T*"], markersize=4, capsize=2, linewidth=0.8
    )
    a2.axhline(v["ProtoTargetAcc"], color=GREY, linestyle="-.", linewidth=0.8)
    a2.set_xticks(x, [c for c, _ in classes], rotation=25, ha="right")
    a2.set_ylabel("Accuracy of accepted (%)")
    a2.set_ylim(90, 100)
    a2.set_xlim(-0.5, len(classes) - 0.5)
    fig.tight_layout(w_pad=1.0)
    return _save(fig, out / "fig_per_class.pdf")


FIGURES = (fig_accuracy_coverage, fig_min_n, fig_per_class)


def make_paper_figures(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [f(out) for f in FIGURES]
