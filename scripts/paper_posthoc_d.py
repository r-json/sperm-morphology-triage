"""Post-hoc analyses P1-P5 for paper D, pre-registered in EXPERIMENTS.md (2026-11-08).

    python scripts/paper_posthoc_d.py

Re-uses the saved x95b Session E predictions (SMIDS, repeats 0-2) and the exact
confirmatory pipeline (``confirm95b._smids_members``, ``screen95b.pool``,
``ltt_fixed_sequence``). Nothing is trained or refitted, and no test fold chooses anything.
Before computing, it asserts that the recomputed T* and AniFA certificates equal the committed
``results/method/x95b/smidsB_certificates.csv``. Writes ``results/paper-v1/``.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import (
    LTT_GRID,
    clopper_pearson_upper,
    ltt_fixed_sequence,
)
from spermtriage.method import confirm95b as cf
from spermtriage.method import screen95b as sc
from spermtriage.method.analysis import corrected_repeated_cv_ttest
from spermtriage.repro import environment_info, git_commit, sha256_file

TAG, DS = "x95b-smidsB", "smids"
TARGET, DELTA = 0.95, 0.05
SEED = 20261108
N_SUB = 200
SIZES = (25, 35, 50, 75, 100, 150, 200, 300, 400)
GRID_099 = tuple(round(0.99 - 0.01 * i, 2) for i in range(50))
ROOT = project_root()
OUT = ROOT / "results" / "paper-v1"
PARTS = ROOT / "results" / "method" / TAG / DS / "_parts"
COMMIT = git_commit()  # captured at process start


# ------------------------------------------------------------------------------- loading
def load_folds() -> list[dict[str, Any]]:
    fixed = cf.systems_fixed()
    kacc, _ = cf.kilic_keys(fixed["kilic_form"])
    ikey = "ilhan_8" if fixed["ilhan_form_smids"] == "8view" else "ilhan_plain"
    man = load_manifest(DS)
    y, ids = man["label_idx"].to_numpy(), man["image_id"].to_numpy()
    anifa = pd.read_csv(cf.x95b() / "smids" / f"{TAG}__anifa_cal__predictions.csv")
    folds = []
    for r, k in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        cal, te, m = cf._smids_members(TAG, DS, r, k, anifa, ids)
        fit = np.flatnonzero(np.load(PARTS / f"kilic_full__r{r}f{k}__views.npz")["is_train"])
        sys_ = {
            "T*": tuple(sc.pool(m[p]["anifa"], m[p][kacc], m[p][ikey]) for p in ("cal", "test")),
            "AniFA": (m["cal"]["anifa"], m["test"]["anifa"]),
            "Ilhan-8": (m["cal"]["ilhan_8"], m["test"]["ilhan_8"]),
        }
        folds.append({"r": r, "k": k, "cal": cal, "test": te, "fit": fit, "y": y, "systems": sys_})
    return folds


def ltt_on_test(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_te: np.ndarray,
    y_te: np.ndarray,
    delta: float = DELTA,
    grid: tuple[float, ...] = LTT_GRID,
) -> dict[str, Any]:
    thr = ltt_fixed_sequence(p_cal.max(1), p_cal.argmax(1) == y_cal, TARGET, delta, grid)
    acc = p_te.max(1) >= thr.threshold
    ok = p_te.argmax(1) == y_te
    return {
        "threshold": thr.threshold,
        "coverage": float(acc.mean()),
        "n_accepted": int(acc.sum()),
        "n_correct": int((ok & acc).sum()),
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cov = np.array([r["coverage"] for r in rows])
    n_acc = sum(r["n_accepted"] for r in rows)
    n_ok = sum(r["n_correct"] for r in rows)
    return {
        "coverage_mean_pct": 100 * float(cov.mean()),
        "coverage_sd_pct": 100 * float(cov.std(ddof=1)) if len(cov) > 1 else math.nan,
        "folds": len(cov),
        "folds_certifying_nothing": int(sum(r["n_accepted"] == 0 for r in rows)),
        "pooled_accepted_accuracy_pct": 100 * n_ok / n_acc if n_acc else math.nan,
    }


def check_against_committed(folds: list[dict[str, Any]]) -> None:
    ref = pd.read_csv(cf.x95b() / "smidsB_certificates.csv")
    for f in folds:
        y = f["y"]
        for name in ("T*", "AniFA"):
            pc, pt = f["systems"][name]
            got = ltt_on_test(pc, y[f["cal"]], pt, y[f["test"]])
            row = ref[(ref.system == name) & (ref.repeat == f["r"]) & (ref.fold == f["k"])]
            assert len(row) == 1
            want = float(row["ltt_coverage"].iloc[0])
            assert abs(got["coverage"] - want) < 1e-12, (name, f["r"], f["k"], got, want)


# ------------------------------------------------------------------------------- P1
def min_error_free(target: float, level: float, rule: str) -> int:
    """Smallest m such that m accepted images with 0 errors certify at this level."""
    risk = 1 - target
    for m in range(1, 100_000):
        if rule == "ltt" and stats.binom.cdf(0, m, risk) <= level:
            return m
        if rule == "sgr" and clopper_pearson_upper(0, m, level) < risk:
            return m
    raise RuntimeError("not reached")


def p1(folds: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for target in (0.90, 0.95, 0.975, 0.99):
        for delta in (0.01, 0.05, 0.10):
            row: dict[str, Any] = {
                "target_accuracy": target,
                "delta": delta,
                "ltt_min_error_free": min_error_free(target, delta, "ltt"),
            }
            for n in (25, 35, 100, 580):
                level = delta / math.ceil(math.log2(n))
                row[f"sgr_min_error_free_ncal{n}"] = min_error_free(target, level, "sgr")
            rows.append(row)
    analytic = pd.DataFrame(rows)
    analytic.to_csv(OUT / "p1_min_n_analytic.csv", index=False)

    rng = np.random.default_rng(SEED)
    sub_rows = []
    for f in folds:
        y = f["y"]
        pc, pt = f["systems"]["T*"]
        yc, yt = y[f["cal"]], y[f["test"]]
        for n in (*SIZES, len(yc)):
            reps = 1 if n >= len(yc) else N_SUB
            for b in range(reps):
                if n >= len(yc):
                    idx = np.arange(len(yc))
                else:
                    idx, _ = train_test_split(
                        np.arange(len(yc)),
                        train_size=n,
                        stratify=yc,
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    )
                res = ltt_on_test(pc[idx], yc[idx], pt, yt)
                sub_rows.append(
                    {
                        "repeat": f["r"],
                        "fold": f["k"],
                        "n_cal": n if reps > 1 else "all",
                        "b": b,
                        **res,
                    }
                )
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(OUT / "p1_subsample_runs.csv.gz", index=False, compression="gzip")
    agg = []
    for n_cal, g in sub.groupby("n_cal", sort=False):
        acc = int(g["n_accepted"].sum())
        per = g.assign(a=g.n_correct / g.n_accepted.where(g.n_accepted > 0))
        agg.append(
            {
                "n_cal": n_cal,
                "runs": len(g),
                "coverage_mean_pct": 100 * g["coverage"].mean(),
                "coverage_p10_pct": 100 * g["coverage"].quantile(0.10),
                "coverage_p90_pct": 100 * g["coverage"].quantile(0.90),
                "share_certifying_anything": float((g["n_accepted"] > 0).mean()),
                "pooled_accepted_accuracy_pct": (
                    100 * g["n_correct"].sum() / acc if acc else math.nan
                ),
                "share_runs_test_accepted_acc_below_target": float((per["a"] < TARGET).mean()),
            }
        )
    curve = pd.DataFrame(agg)
    curve.to_csv(OUT / "p1_subsample_curve.csv", index=False)
    setb = pd.read_csv(cf.x95b() / "setB_certificates.csv")
    smids_ncal = pd.read_csv(cf.x95b() / "smidsB_certificates.csv")["n_calib"]
    return {
        "analytic_at_target_0.95_delta_0.05": analytic[
            (analytic.target_accuracy == 0.95) & (analytic.delta == 0.05)
        ].to_dict("records")[0],
        "hushem_setB_n_calib_range": [int(setb.n_calib.min()), int(setb.n_calib.max())],
        "smids_sessionE_n_calib_range": [int(smids_ncal.min()), int(smids_ncal.max())],
        "curve": curve.to_dict("records"),
    }


# ------------------------------------------------------------------------------- P2, P4, P5
def per_fold(folds: list[dict[str, Any]], name: str, **kw: Any) -> list[dict[str, Any]]:
    out = []
    for f in folds:
        y = f["y"]
        pc, pt = f["systems"][name]
        res = ltt_on_test(pc, y[f["cal"]], pt, y[f["test"]], **kw)
        out.append({"repeat": f["r"], "fold": f["k"], **res})
    return out


def paired_t(d: np.ndarray, ratio: float) -> dict[str, float]:
    t, p = corrected_repeated_cv_ttest(d, 1.0, ratio)  # n_test / n_train = ratio
    return {"ratio_test_over_train": ratio, "diff_pts": 100 * float(d.mean()), "t": t, "p": p}


def p2_p4_p5(folds: list[dict[str, Any]]) -> dict[str, Any]:
    t_star = per_fold(folds, "T*")
    anifa = per_fold(folds, "AniFA")
    cov_t = np.array([r["coverage"] for r in t_star])
    cov_a = np.array([r["coverage"] for r in anifa])
    d = cov_t - cov_a
    actual = float(np.mean([len(f["test"]) / len(f["fit"]) for f in folds]))
    p2a = [paired_t(d, 0.25), paired_t(d, 1 / 3), paired_t(d, actual)]
    p2b = {
        "delta_0.05 (confirmatory)": summarise(t_star),
        "delta_over_2": summarise(per_fold(folds, "T*", delta=DELTA / 2)),
        "delta_over_3": summarise(per_fold(folds, "T*", delta=DELTA / 3)),
    }
    t99 = per_fold(folds, "T*", grid=GRID_099)
    a99 = per_fold(folds, "AniFA", grid=GRID_099)
    d99 = np.array([r["coverage"] for r in t99]) - np.array([r["coverage"] for r in a99])
    p2c = {
        "grid": "0.99 -> 0.50, step 0.01",
        "T*": summarise(t99),
        "AniFA": summarise(a99),
        "T*_minus_AniFA_ratio_1_4": paired_t(d99, 0.25),
    }

    # P4: intervals from code (confirm95b.interval: mean +- t sqrt((1/J + 1/4) s^2)).
    per_class: dict[str, Any] = {}
    certs = []
    for f in folds:
        y = f["y"]
        pc, pt = f["systems"]["T*"]
        certs.append(sc.certify(pc, y[f["cal"]], pt, y[f["test"]], TARGET, DELTA))
    certs_df = pd.DataFrame(certs)
    for c in range(3):
        acc_c = 1 - certs_df[f"ltt_accepted_error_class{c}"]
        per_class[f"class{c}"] = cf.interval(acc_c)
    worst = min(t_star, key=lambda r: r["n_correct"] / max(r["n_accepted"], 1))
    errs = worst["n_accepted"] - worst["n_correct"]
    p4 = {
        "diff_T_minus_AniFA_pts": cf.interval(pd.Series(d)),
        "coverage_T": cf.interval(pd.Series(cov_t)),
        "per_true_class_accepted_accuracy": per_class,
        "worst_fold": {
            "repeat": worst["repeat"],
            "fold": worst["fold"],
            "n_accepted": worst["n_accepted"],
            "errors": errs,
            "P_binom_errors_ge_observed_at_risk_0.05": float(
                stats.binom.sf(errs - 1, worst["n_accepted"], 1 - TARGET)
            ),
        },
    }

    ilhan = per_fold(folds, "Ilhan-8")
    d5 = cov_t - np.array([r["coverage"] for r in ilhan])
    p5 = {
        "status": "EXPLORATORY: data already seen in results/method/x95b/smidsB_members.csv",
        "Ilhan-8": summarise(ilhan),
        "T*": summarise(t_star),
        "T*_minus_Ilhan8_ratio_1_4": paired_t(d5, 0.25),
        "folds_T_ahead": int((d5 > 0).sum()),
    }
    pd.DataFrame(
        [
            {
                "repeat": a["repeat"],
                "fold": a["fold"],
                "T*": a["coverage"],
                "AniFA": b["coverage"],
                "Ilhan-8": c["coverage"],
                "T*_delta_over_2": e["coverage"],
            }
            for a, b, c, e in zip(
                t_star, anifa, ilhan, per_fold(folds, "T*", delta=DELTA / 2), strict=True
            )
        ]
    ).to_csv(OUT / "p2_p5_per_fold_coverage.csv", index=False)
    return {
        "P2a_corrected_t_conventions": p2a,
        "P2b_delta_split": p2b,
        "P2c_grid_start_0.99": p2c,
        "P4_intervals": p4,
        "P5_T_vs_best_member": p5,
    }


# ------------------------------------------------------------------------------- P3
def popcount_min(h: np.ndarray, others: np.ndarray) -> int:
    x = np.bitwise_xor(others, h)
    bits = np.unpackbits(x.view(np.uint8)).reshape(len(x), 64)
    return int(np.min(bits.sum(axis=1)))


def p3(folds: list[dict[str, Any]]) -> dict[str, Any]:
    man = load_manifest(DS)
    dh = np.array([int(v, 16) for v in man["dhash"]], dtype=np.uint64)
    out: dict[str, Any] = {}
    for thr in (8, 10):
        rows, n_twins = [], []
        for f in folds:
            y = f["y"]
            dist = np.array([popcount_min(dh[i], dh[f["fit"]]) for i in f["cal"]])
            keep = dist > thr
            n_twins.append(int((~keep).sum()))
            pc, pt = f["systems"]["T*"]
            rows.append(ltt_on_test(pc[keep], y[f["cal"]][keep], pt, y[f["test"]]))
        out[f"dhash_le_{thr}"] = {
            "calib_images_with_twin_in_F_per_fold_mean": float(np.mean(n_twins)),
            "calib_images_with_twin_in_F_total": int(np.sum(n_twins)),
            "T*_after_removal": summarise(rows),
        }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    folds = load_folds()
    check_against_committed(folds)
    result = {
        "meta": {
            "preregistration": "EXPERIMENTS.md, 'Pre-registration: post-hoc analyses for paper D'",
            "code_commit_at_start": COMMIT,
            "environment": environment_info(),
            "seed": SEED,
            "inputs_sha256": {
                p.name: sha256_file(p)
                for p in (
                    cf.x95b() / "smidsB_certificates.csv",
                    cf.x95b() / "setB_certificates.csv",
                    cf.x95b() / "systems_fixed.json",
                    cf.x95b() / "smids" / f"{TAG}__anifa_cal__predictions.csv",
                )
            },
            "check": "recomputed T* and AniFA LTT coverage equal smidsB_certificates.csv",
        },
        "P1_min_calibration_size": p1(folds),
        **p2_p4_p5(folds),
        "P3_near_duplicates_dhash": p3(folds),
    }
    (OUT / "paper_d_posthoc.json").write_text(json.dumps(result, indent=1, default=float))
    shown = {k: v for k, v in result.items() if k != "meta"}
    print(json.dumps(shown, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
