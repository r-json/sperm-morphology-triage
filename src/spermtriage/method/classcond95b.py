"""Class-conditional certificates for the SMIDS triage rule - EXPLORATORY
(``docs/method/12_experiments_95b.md``, entry of 2026-10-14).

Session E's calibration and test splits were opened by its confirmatory analysis, so
everything computed here is exploratory, whatever it shows.

**Rule (Mondrian / class-conditional Learn-then-Test).** The calibration split C is divided
by the system's *predicted* class. For each predicted class c, the same fixed-sequence LTT as
the marginal certificate (α = 0.05, grid 0.95, 0.94, …, 0.50) is run on the calibration
images predicted c, giving a threshold λ̂_c (+inf if its first test fails). A test cell is
accepted iff its score reaches the threshold of its own predicted class.

**How δ is split** (``delta_split``):

* ``"union"``: δ_c = δ / K. With probability ≥ 1 - δ over C, accepted cells of *every*
  predicted class are simultaneously ≥ 95% accurate (Bonferroni over the K classes).
* ``"per_class"``: δ_c = δ. For *each* predicted class separately, with probability
  ≥ 1 - δ; no simultaneous statement.

**What is and is not guaranteed.** The guarantee concerns accuracy among accepted cells with
a given *predicted* label (the label the laboratory would see). It is not a guarantee on
accepted cells of a given *true* class, which the rule cannot condition on. Both are
reported.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spermtriage.evaluation.selective import LTT_GRID, SelectiveThreshold, ltt_fixed_sequence

TARGET, DELTA = 0.95, 0.05


def classcond_thresholds(
    scores: np.ndarray,
    pred: np.ndarray,
    correct: np.ndarray,
    n_classes: int,
    target: float = TARGET,
    delta: float = DELTA,
    delta_split: str = "union",
    grid: tuple[float, ...] = LTT_GRID,
) -> list[SelectiveThreshold]:
    """One LTT fixed-sequence threshold per predicted class."""
    if delta_split not in ("union", "per_class"):
        raise ValueError(delta_split)
    d = delta / n_classes if delta_split == "union" else delta
    return [
        ltt_fixed_sequence(scores[pred == c], correct[pred == c], target, d, grid)
        for c in range(n_classes)
    ]


def certify_classcond(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_te: np.ndarray,
    y_te: np.ndarray,
    delta_split: str = "union",
    target: float = TARGET,
    delta: float = DELTA,
) -> dict[str, Any]:
    """Fit the class-conditional rule on (p_cal, y_cal); apply it once to p_te."""
    k = p_cal.shape[1]
    s_cal, pr_cal = p_cal.max(1), p_cal.argmax(1)
    s_te, pr_te = p_te.max(1), p_te.argmax(1)
    ok_te = pr_te == y_te
    thr = classcond_thresholds(s_cal, pr_cal, pr_cal == y_cal, k, target, delta, delta_split)
    lam = np.array([t.threshold for t in thr])
    acc = s_te >= lam[pr_te]
    out: dict[str, Any] = {
        "delta_split": delta_split,
        "coverage": float(acc.mean()),
        "n_accepted": int(acc.sum()),
        "accepted_accuracy": float(ok_te[acc].mean()) if acc.any() else math.nan,
        "full_coverage_accuracy": float(ok_te.mean()),
    }
    for c in range(k):
        mp, mt = pr_te == c, y_te == c
        out |= {
            f"pred{c}_threshold": float(lam[c]),
            f"pred{c}_n_calib": int((pr_cal == c).sum()),
            f"pred{c}_certified_nothing": bool(math.isinf(lam[c])),
            f"pred{c}_coverage": float(acc[mp].mean()) if mp.any() else math.nan,
            f"pred{c}_n_accepted": int((acc & mp).sum()),
            f"pred{c}_n_correct": int((acc & mp & ok_te).sum()),
            f"pred{c}_accepted_accuracy": (
                float(ok_te[acc & mp].mean()) if (acc & mp).any() else math.nan
            ),
            f"true{c}_referral": float(1 - acc[mt].mean()) if mt.any() else math.nan,
            f"true{c}_n_accepted": int((acc & mt).sum()),
            f"true{c}_n_correct": int((acc & mt & ok_te).sum()),
            f"true{c}_accepted_accuracy": (
                float(ok_te[acc & mt].mean()) if (acc & mt).any() else math.nan
            ),
        }
    # Accepted images by (true, predicted) label: where accepted errors go.
    for t in range(k):
        for c in range(k):
            out[f"acc_true{t}_pred{c}"] = int((acc & (y_te == t) & (pr_te == c)).sum())
    return out
