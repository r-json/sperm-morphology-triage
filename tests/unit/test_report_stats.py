"""Regression tests for review findings C1, C2 and M1 (docs/review/CODE_REVIEW.md).

C1: a Wilcoxon p on per-image scores must be reported with its direction, because the mean
    difference can point the other way.
C2: fold means of quantities that are undefined on some folds must say how many folds they
    average, and SGR coverage must also be given over the certified folds alone.
M1: the corrected resampled t-test must also be reported with n_train = the images the model
    was fitted on (outer training fold minus validation and calibration).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spermtriage.evaluation.stats import corrected_resampled_ttest, holm, signed_rank_summary
from spermtriage.reporting import report


def _summary(sgr_cov: list[float], sgr_acc: list[float]) -> pd.DataFrame:
    rows = []
    for model, shift in (("m1", 0.0), ("m2", 0.02)):
        for k in range(5):
            row = {
                "dataset": "ds",
                "model_id": model,
                "fold": k,
                "n_test": 100,
                "n_val": 75,
                "n_calib": 80,
                "sgr_certified": sgr_cov[k] > 0,
                "sgr_test_coverage": sgr_cov[k],
                "sgr_test_sel_acc": sgr_acc[k],
                "n_parameters": 1,
                "git_commit": "abc",
            }
            for m in report.AGG_METRICS:
                row.setdefault(m, 0.8 + shift + 0.01 * k + (0.003 * k * k if model == "m2" else 0))
            rows.append(row)
    return pd.DataFrame(rows)


def test_signed_rank_summary_reports_direction_opposite_to_mean() -> None:
    # Most images slightly worse (a < b), a few much better: mean > 0, ranks < 0.
    rng = np.random.default_rng(0)
    d = np.concatenate([-rng.uniform(0.001, 0.01, 90), rng.uniform(0.5, 1.0, 10)])
    out = signed_rank_summary(d, np.zeros_like(d))
    assert d.mean() > 0
    assert out["median_diff"] < 0
    assert out["rank_biserial"] < 0
    assert out["frac_positive"] == pytest.approx(0.10)
    assert out["p_mean"] < 1.0


def test_aggregate_reports_defined_fold_counts_and_certified_only_coverage(monkeypatch) -> None:
    cov = [0.4915, 0.3610, 0.6435, 0.0, 0.6401]
    acc = [0.990, 1.0, 0.971, np.nan, 0.963]
    s = _summary(cov, acc)
    monkeypatch.setattr(report, "pooled_statistics", lambda *a, **k: {})
    agg = report.aggregate(s, {("ds", "m1"): {}, ("ds", "m2"): {}}, 10, 0)
    row = agg[agg.model_id == "m1"].iloc[0]
    assert row["sgr_test_coverage_mean"] == pytest.approx(np.mean(cov))
    assert row["sgr_test_coverage_n"] == 5
    assert row["sgr_test_sel_acc_n"] == 4
    certified = [c for c in cov if c > 0]
    assert row["sgr_test_coverage_certified_mean"] == pytest.approx(np.mean(certified))
    assert row["sgr_test_coverage_certified_sd"] == pytest.approx(np.std(certified, ddof=1))


def test_statistical_tests_add_fit_set_sensitivity() -> None:
    s = _summary([0.5] * 5, [0.97] * 5)
    pooled = {}
    tests = report.statistical_tests(s, pooled)
    acc = tests[(tests.family == "model_comparison") & (tests.metric == "accuracy")].iloc[0]
    d = s[s.model_id == "m1"]["accuracy"].to_numpy() - s[s.model_id == "m2"]["accuracy"].to_numpy()
    n_total, n_test = 500, 100
    _, p_outer = corrected_resampled_ttest(d, n_total - n_test, n_test)
    _, p_fit = corrected_resampled_ttest(d, n_total - n_test - 75 - 80, n_test)
    assert acc["p"] == pytest.approx(p_outer)  # unchanged primary column
    assert acc["n_train_outer"] == n_total - n_test
    assert acc["n_train_fit"] == n_total - n_test - 75 - 80
    assert acc["p_fitset"] == pytest.approx(p_fit)
    assert acc["p_fitset"] > acc["p"]
    family = tests[(tests.family == "model_comparison") & (tests.metric == "accuracy")]
    assert family["p_fitset_holm"].tolist() == pytest.approx(holm(family["p_fitset"].tolist()))


def test_temperature_rows_carry_direction() -> None:
    s = _summary([0.5] * 5, [0.97] * 5)
    n = 200
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, n)
    logits = rng.normal(size=(n, 3)) + 2 * np.eye(3)[y]
    p_raw = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    p_ts = np.exp(logits / 1.5) / np.exp(logits / 1.5).sum(1, keepdims=True)
    pooled = {("ds", "m1"): {"y": y, "p_raw": p_raw, "p_ts": p_ts}}
    ts = report.statistical_tests(s, pooled)
    row = ts[(ts.family == "temperature_scaling") & (ts.metric == "nll")].iloc[0]
    for col in ("median_diff", "rank_biserial", "frac_positive", "p_mean", "p_mean_holm"):
        assert col in row.index and np.isfinite(row[col])
