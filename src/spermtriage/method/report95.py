"""Final tables of the 95% push: every method on both datasets, paired tests, Holm.

A row is identified by ``(tag, method)`` so results from different runs can be compared on
the same test folds. Examples: the purged ``x95`` runs, the v1 AniFA, the GPU runs and the
fresh-seed confirmation ``x95-confirm``. Only predictions on identical (repeat, fold, image)
triples are paired.

Primary test: corrected repeated-CV t-test on the 25 fold accuracies (Bouckaert & Frank,
2004), Holm-adjusted over the whole family of reported comparisons. Secondary: exact McNemar
per repeat (b, c, p), summarised as the number of repeats with p < 0.05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.stats import holm
from spermtriage.method.analysis import (
    corrected_repeated_cv_ttest,
    fold_accuracy,
    load_predictions,
    mcnemar_exact,
)
from spermtriage.method.selective95 import coverage_at


def summarise(dataset: str, rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """``rows`` = (label, tag, method) -> accuracy mean ± SD over folds, errors per repeat,
    and the pooled (descriptive) coverage at which selective accuracy reaches 95%."""
    out = []
    for label, tag, method in rows:
        df = load_predictions(tag, dataset, method)
        acc = fold_accuracy(df)
        errs = df.groupby("repeat")["correct"].apply(lambda c: int((~c).sum()))
        out.append(
            {
                "dataset": dataset,
                "label": label,
                "tag": tag,
                "method": method,
                "n_folds": len(acc),
                "acc_mean": 100 * float(acc.mean()),
                "acc_sd": 100 * float(acc.std(ddof=1)),
                "errors_per_repeat": float(errs.mean()),
                "coverage_at_95_pooled": 100 * coverage_at(df),
            }
        )
    return pd.DataFrame(out)


def paired(
    dataset: str, ref: tuple[str, str, str], others: list[tuple[str, str, str]]
) -> pd.DataFrame:
    """Each of ``others`` against ``ref`` (label, tag, method) on common folds and images."""
    n = load_manifest(dataset).shape[0]
    _, rtag, rmethod = ref
    a = load_predictions(rtag, dataset, rmethod)
    fa = fold_accuracy(a)
    out = []
    for label, tag, method in others:
        b = load_predictions(tag, dataset, method)
        fb = fold_accuracy(b)
        common = fa.index.intersection(fb.index)
        # Folds pair only if they hold the same test images (same partition), not merely the
        # same (repeat, fold) index.
        ia = a.groupby(["repeat", "fold"])["image_id"].apply(frozenset)
        ib = b.groupby(["repeat", "fold"])["image_id"].apply(frozenset)
        bad = [key for key in common if ia[key] != ib[key]]
        if bad:
            raise ValueError(f"{label}: folds {bad[:3]} hold different test images than {ref[0]}")
        diff = (fb[common] - fa[common]).to_numpy()
        t, p = corrected_repeated_cv_ttest(diff, 0.8 * n, 0.2 * n)
        merged = a.merge(b, on=["image_id", "repeat", "fold"], suffixes=("_ref", "_m"))
        mc = [
            mcnemar_exact(g["correct_m"].to_numpy(), g["correct_ref"].to_numpy())
            for _, g in merged.groupby("repeat")
        ]
        out.append(
            {
                "dataset": dataset,
                "label": label,
                "vs": ref[0],
                "n_common_folds": len(common),
                "diff_pts": 100 * float(diff.mean()),
                "corrected_t": t,
                "p": p,
                "mcnemar_b_c": "; ".join(f"{x[0]}/{x[1]}" for x in mc),
                "mcnemar_repeats_p_lt_05": int(sum(x[2] < 0.05 for x in mc)),
            }
        )
    return pd.DataFrame(out)


def holm_family(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate comparison tables and Holm-adjust ``p`` over all of them together."""
    df = pd.concat(tables, ignore_index=True)
    df["p_holm"] = holm(df["p"].tolist())
    return df


def fmt_acc(row: pd.Series) -> str:
    return f"{row.acc_mean:.1f} ± {row.acc_sd:.1f}"


def fmt_p(p: float) -> str:
    return "< 10⁻⁴" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def coverage_curve_points(
    dataset: str, tag: str, method: str, grid: np.ndarray | None = None
) -> pd.DataFrame:
    """Pooled accuracy at fixed coverages (for the figure and the table)."""
    from spermtriage.method.selective95 import coverage_curve

    curve = coverage_curve(load_predictions(tag, dataset, method))
    grid = np.linspace(0.05, 1.0, 20) if grid is None else grid
    idx = np.clip(np.searchsorted(curve["coverage"].to_numpy(), grid), 0, len(curve) - 1)
    return pd.DataFrame(
        {
            "coverage": curve["coverage"].to_numpy()[idx],
            "accuracy": curve["selective_accuracy"].to_numpy()[idx],
        }
    )
