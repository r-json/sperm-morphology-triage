"""Secondary target of the 95% push: the certified "refer to expert" rule (SGR) for a method.

Protocol, matching the main study (``evaluation/selective.py``). In every outer fold (same
folds, purged training fold):

1. A stratified 20% calibration split is carved from the training fold, and every
   near-duplicate of a calibration image is removed from the remaining 80% (as the test
   fold's near-duplicates are removed from the training fold; 11_audit_95.md, B1).
2. The method (all of its nested selection included) is fitted on that purged 80%.
3. SGR (Geifman & El-Yaniv, 2017) picks the max-softmax threshold on the calibration split, so
   that, with probability ≥ 1 - δ over the calibration draw, accepted test predictions are at
   least ``target`` accurate. The Learn-then-Test fixed-sequence threshold
   (``evaluation.selective.ltt_fixed_sequence``) is computed beside it.
4. The threshold is applied once to the test fold: coverage and realised selective accuracy.

``min_certifiable_n`` gives the smallest number of error-free accepted calibration samples
that SGR could certify. Below it a fold defers everything by construction, which is the case
for HuSHeM's ~34-image calibration splits.

``crossfit_run`` is an *approximate* variant for small datasets (HuSHeM): the SGR threshold
is fitted on the inner out-of-fold probabilities of the whole training fold. Those come from
models trained on (K-1)/K of the fold, not from the final model, so the guarantee holds only
approximately. Its test predictions are those of the ordinary outer run.

A descriptive (not certified) pooled accuracy-coverage curve of the main outer predictions is
given by ``coverage_curve``.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import (
    clopper_pearson_upper,
    guaranteed_threshold,
    ltt_fixed_sequence,
    max_coverage_at_accuracy,
    risk_coverage_curve,
)
from spermtriage.method.classify import fit_predict
from spermtriage.method.experiment import (
    METHODS,
    SPLIT_SEED,
    load_inputs,
    outer_splits,
    requirements,
)
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.repro import git_commit

TARGET, DELTA, CALIB_FRACTION = 0.95, 0.05, 0.20


def min_certifiable_n(n_calib: int, target: float = TARGET, delta: float = DELTA) -> int:
    """Smallest m such that 0 errors in m accepted calibration samples is certified by SGR's
    union-bounded Clopper-Pearson test (δ split over ceil(log2 n) steps); n_calib + 1 if none."""
    d = delta / max(1, math.ceil(math.log2(max(n_calib, 2))))
    for m in range(1, n_calib + 1):
        if clopper_pearson_upper(0, m, d) < 1 - target:
            return m
    return n_calib + 1


def selective_run(
    dataset: str,
    method: str,
    inner_k: int,
    tag: str = "x95-selective",
    repeats: int = 5,
    target: float = TARGET,
    delta: float = DELTA,
    purge: bool = True,
    split_seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    need_d4, extra, need_shape2 = requirements([method])
    inp = load_inputs(dataset, "dinov2_vits14", need_d4, extra, need_shape2)
    manifest = load_manifest(dataset)
    # The calibration split is always purged against its fit part; ``purge`` controls only the
    # usual purge of the training fold against the test fold.
    all_pairs = near_duplicate_pairs(dataset)
    pairs = all_pairs if purge else np.zeros((0, 2), dtype=np.int64)
    rows: list[dict] = []
    calib: list[dict] = []
    folds: list[dict] = []
    t0 = time.time()
    out = project_root() / "results" / "method" / tag / dataset
    parts = (
        out
        / "_parts"
        / (
            f"{method}__selective__seed{split_seed}__purge{int(purge)}__calpurge1"
            f"__t{target:g}__d{delta:g}__k{inner_k}"
        )
    )
    parts.mkdir(parents=True, exist_ok=True)
    for r, k, tr, te in outer_splits(dataset, repeats, split_seed):
        part = parts / f"r{r}f{k}.json"
        if part.exists():  # crash-resumable, like experiment.run
            saved = json.loads(part.read_text())
            rows += saved["rows"]
            calib += saved["calib"]
            folds.append(saved["fold"])
            continue
        tr = purge_train(tr, te, pairs)
        fit, cal = train_test_split(
            tr, test_size=CALIB_FRACTION, stratify=inp.y[tr], random_state=split_seed + 10 * r + k
        )
        n_fit_before = len(fit)
        fit = purge_train(fit, cal, all_pairs)
        res = fit_predict(
            METHODS[method](), inp, fit, np.concatenate([cal, te]), inner_k, seed=r * 10 + k
        )
        p_cal, p_te = res.proba[: len(cal)], res.proba[len(cal) :]
        ok_cal = p_cal.argmax(1) == inp.y[cal]
        thr = guaranteed_threshold(p_cal.max(1), ok_cal, target, delta)
        ltt = ltt_fixed_sequence(p_cal.max(1), ok_cal, target, delta)
        ok_te = p_te.argmax(1) == inp.y[te]
        accepted = p_te.max(1) >= thr.threshold
        accepted_ltt = p_te.max(1) >= ltt.threshold
        fold = {
            "repeat": r,
            "fold": k,
            "n_fit": len(fit),
            "n_fit_purged_against_calib": n_fit_before - len(fit),
            "n_calib": len(cal),
            "min_certifiable_n": min_certifiable_n(len(cal), target, delta),
            "threshold": thr.threshold,
            "calib_coverage": thr.calib_coverage,
            "risk_bound": thr.risk_bound,
            "test_accuracy": float(ok_te.mean()),
            "coverage": float(accepted.mean()),
            "n_accepted": int(accepted.sum()),
            "selective_accuracy": float(ok_te[accepted].mean()) if accepted.any() else math.nan,
            "ltt_threshold": ltt.threshold,
            "ltt_coverage": float(accepted_ltt.mean()),
            "ltt_n_accepted": int(accepted_ltt.sum()),
            "ltt_selective_accuracy": (
                float(ok_te[accepted_ltt].mean()) if accepted_ltt.any() else math.nan
            ),
        }
        fold_rows = [
            {
                "image_id": manifest["image_id"].iloc[i],
                "repeat": r,
                "fold": k,
                "label_idx": int(inp.y[i]),
                "pred": int(p_te[j].argmax()),
                "confidence": float(p_te[j].max()),
                "accepted": bool(accepted[j]),
            }
            for j, i in enumerate(te)
        ]
        calib_rows = _pred_rows(manifest, inp.y, cal, p_cal, r, k)
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fold": fold, "rows": fold_rows, "calib": calib_rows}))
        tmp.replace(part)
        rows += fold_rows
        calib += calib_rows
        folds.append(fold)
    pd.DataFrame(rows).to_csv(out / f"{method}__selective.csv", index=False, float_format="%.6f")
    pd.DataFrame(calib).to_csv(
        out / f"{method}__selective_calib.csv", index=False, float_format="%.6f"
    )
    summary = pd.DataFrame(folds)
    summary.to_csv(out / f"{method}__selective_folds.csv", index=False, float_format="%.6f")
    acc_rows = summary[summary.n_accepted > 0]
    (out / f"{method}__selective_meta.json").write_text(
        json.dumps(
            {
                "method": method,
                "dataset": dataset,
                "target": target,
                "delta": delta,
                "calib_fraction": CALIB_FRACTION,
                "purge_near_duplicates": purge,
                "split_seed": split_seed,
                "code_commit": git_commit(project_root()),
                "seconds": round(time.time() - t0, 1),
                "coverage_mean": float(summary.coverage.mean()),
                "coverage_sd": float(summary.coverage.std(ddof=1)),
                "folds_with_any_acceptance": int((summary.n_accepted > 0).sum()),
                "pooled_selective_accuracy": float(
                    (acc_rows.selective_accuracy * acc_rows.n_accepted).sum()
                    / max(acc_rows.n_accepted.sum(), 1)
                ),
                "accuracy_80pct_training_mean": float(summary.test_accuracy.mean()),
            },
            indent=1,
        )
    )
    return summary


def crossfit_run(
    dataset: str,
    method: str,
    inner_k: int,
    tag: str = "x95-selective",
    repeats: int = 5,
    target: float = TARGET,
    delta: float = DELTA,
    split_seed: int = SPLIT_SEED,
    reference_tag: str | None = "x95",
) -> pd.DataFrame:
    """Approximate (cross-fitted) certified coverage; see the module docstring. If
    ``reference_tag`` is given, the refitted test predictions must equal that outer run's."""
    need_d4, extra, need_shape2 = requirements([method])
    inp = load_inputs(dataset, "dinov2_vits14", need_d4, extra, need_shape2)
    manifest = load_manifest(dataset)
    pairs = near_duplicate_pairs(dataset)
    out = project_root() / "results" / "method" / tag / dataset
    parts = (
        out
        / "_parts"
        / (f"{method}__crossfit__seed{split_seed}__t{target:g}__d{delta:g}__k{inner_k}")
    )
    parts.mkdir(parents=True, exist_ok=True)
    ref = None
    if reference_tag:
        path = project_root() / "results" / "method" / reference_tag / dataset
        ref = pd.read_csv(path / f"{method}__predictions.csv").set_index(
            ["repeat", "fold", "image_id"]
        )
    folds: list[dict] = []
    for r, k, tr, te in outer_splits(dataset, repeats, split_seed):
        part = parts / f"r{r}f{k}.json"
        if part.exists():
            folds.append(json.loads(part.read_text()))
            continue
        tr = purge_train(tr, te, pairs)
        res = fit_predict(METHODS[method](), inp, tr, te, inner_k, seed=r * 10 + k)
        assert res.oof is not None
        if ref is not None:
            ids = manifest["image_id"].to_numpy()[te]
            expected = ref.loc[[(r, k, i) for i in ids]].filter(like="prob_").to_numpy()
            assert np.allclose(res.proba, expected, atol=2e-6), "refit differs from outer run"
        ok_cal = res.oof.argmax(1) == inp.y[tr]
        thr = guaranteed_threshold(res.oof.max(1), ok_cal, target, delta)
        ok_te = res.proba.argmax(1) == inp.y[te]
        accepted = res.proba.max(1) >= thr.threshold
        fold = {
            "repeat": r,
            "fold": k,
            "n_calib": len(tr),
            "min_certifiable_n": min_certifiable_n(len(tr), target, delta),
            "threshold": thr.threshold,
            "calib_coverage": thr.calib_coverage,
            "risk_bound": thr.risk_bound,
            "test_accuracy": float(ok_te.mean()),
            "coverage": float(accepted.mean()),
            "n_accepted": int(accepted.sum()),
            "selective_accuracy": float(ok_te[accepted].mean()) if accepted.any() else math.nan,
        }
        saved = {
            "fold": fold,
            "calib": _pred_rows(manifest, inp.y, tr, res.oof, r, k),
            "test": _pred_rows(manifest, inp.y, te, res.proba, r, k),
        }
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved))
        tmp.replace(part)
        folds.append(saved)
    summary = pd.DataFrame([f["fold"] for f in folds])
    summary.to_csv(out / f"{method}__crossfit_folds.csv", index=False, float_format="%.6f")
    for key in ("calib", "test"):
        pd.DataFrame([row for f in folds for row in f[key]]).to_csv(
            out / f"{method}__crossfit_{key}.csv", index=False, float_format="%.6f"
        )
    return summary


def _pred_rows(
    manifest: pd.DataFrame, y: np.ndarray, idx: np.ndarray, proba: np.ndarray, r: int, k: int
) -> list[dict]:
    return [
        {
            "image_id": manifest["image_id"].iloc[i],
            "repeat": r,
            "fold": k,
            "label_idx": int(y[i]),
            "pred": int(proba[j].argmax()),
            "confidence": float(proba[j].max()),
        }
        for j, i in enumerate(idx)
    ]


def agreement_scores(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """H12: (score, correct) for predicting ``a``'s class, accepted only when ``b`` agrees.
    Rows must be aligned (same images, same order)."""
    agree = a["pred"].to_numpy() == b["pred"].to_numpy()
    score = np.where(agree, np.minimum(a["confidence"], b["confidence"]), -1.0)
    return score, (a["pred"] == a["label_idx"]).to_numpy()


def agreement_sgr(
    dataset: str,
    method_a: str,
    method_b: str,
    kind: str = "selective",
    tag: str = "x95-selective",
    target: float = TARGET,
    delta: float = DELTA,
) -> pd.DataFrame:
    """H12 from saved predictions only (no refitting). ``kind`` = "selective" (20% split) or
    "crossfit" (training-fold OOF, approximate)."""
    out = project_root() / "results" / "method" / tag / dataset
    if kind == "selective":
        files = {"calib": "__selective_calib.csv", "test": "__selective.csv"}
    else:
        files = {"calib": "__crossfit_calib.csv", "test": "__crossfit_test.csv"}
    keys = ["repeat", "fold", "image_id"]
    data = {
        part: [
            pd.read_csv(out / f"{m}{suffix}").sort_values(keys).reset_index(drop=True)
            for m in (method_a, method_b)
        ]
        for part, suffix in files.items()
    }
    rows = []
    for (r, k), cal_a in data["calib"][0].groupby(["repeat", "fold"]):
        sel = {
            part: [d[(d.repeat == r) & (d.fold == k)].reset_index(drop=True) for d in pair]
            for part, pair in data.items()
        }
        for part in sel:
            assert (sel[part][0]["image_id"] == sel[part][1]["image_id"]).all()
        s_cal, ok_cal = agreement_scores(*sel["calib"])
        thr = guaranteed_threshold(s_cal, ok_cal, target, delta)
        s_te, ok_te = agreement_scores(*sel["test"])
        # A disagreement (score -1) is never accepted, even if the search certified down to -1.
        accepted = (s_te >= thr.threshold) & (s_te > -1)
        rows.append(
            {
                "repeat": r,
                "fold": k,
                "n_calib": len(cal_a),
                "threshold": thr.threshold,
                "coverage": float(accepted.mean()),
                "n_accepted": int(accepted.sum()),
                "selective_accuracy": float(ok_te[accepted].mean()) if accepted.any() else math.nan,
                "agreement_rate": float((s_te > -1).mean()),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(
        out / f"agree_{method_a}__{method_b}__{kind}_folds.csv", index=False, float_format="%.6f"
    )
    return summary


def coverage_curve(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pooled (all folds and repeats) accuracy-coverage curve of outer predictions, by max
    softmax probability. Descriptive only: thresholds are not fitted on held-out data."""
    probs = predictions.filter(like="prob_").to_numpy()
    correct = (predictions["pred"] == predictions["label_idx"]).to_numpy()
    cov, risk = risk_coverage_curve(probs.max(1), correct)
    return pd.DataFrame({"coverage": cov, "selective_accuracy": 1 - risk})


def coverage_at(predictions: pd.DataFrame, target: float = TARGET) -> float:
    probs = predictions.filter(like="prob_").to_numpy()
    correct = (predictions["pred"] == predictions["label_idx"]).to_numpy()
    return max_coverage_at_accuracy(probs.max(1), correct, target)
