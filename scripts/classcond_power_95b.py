"""PLANNING simulation for a class-conditional SMIDS certificate (exploratory).

    python scripts/classcond_power_95b.py

Resamples Session E's (already opened) pooled T* test predictions: per draw, a 583-image
calibration split from one repeat's test images, the rest as the test fold. Models are held
fixed and fold dependence is ignored, so every figure is optimistic. Class-conditional LTT per
predicted class at δ/3 (union bound), grid 0.85 → 0.50. Power: one-sided corrected repeated-CV
t-test (n_train/n_test = 4) on 10 folds of predicted-Abnormal certified coverage. Writes
``results/method/x95b/classcond/planning_simulation.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import ltt_fixed_sequence
from spermtriage.method import confirm95b as cf
from spermtriage.method import screen95b as sc

TAG, DS = "x95b-smidsB", "smids"
N_CAL, DRAWS, RESAMPLES, FOLDS, SEED = 583, 600, 4000, 10, 7
GRID = tuple(np.round(np.arange(0.85, 0.495, -0.01), 2))
ABNORMAL = 1


def main() -> None:
    man = load_manifest(DS)
    y, ids = man["label_idx"].to_numpy(), man["image_id"].to_numpy()
    anifa = pd.read_csv(cf.x95b() / "smids" / f"{TAG}__anifa_cal__predictions.csv")
    s, pr, ok, rep = [], [], [], []
    for r, f in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        _, te, m = cf._smids_members(TAG, DS, r, f, anifa, ids)
        p = sc.pool(m["test"]["anifa"], m["test"]["kilic_svm_8"], m["test"]["ilhan_plain"])
        s.append(p.max(1))
        pr.append(p.argmax(1))
        ok.append(p.argmax(1) == y[te])
        rep.append(np.full(len(te), r))
    s, pr, ok, rep = map(np.concatenate, (s, pr, ok, rep))
    k = int(pr.max()) + 1
    rng = np.random.default_rng(SEED)
    out: dict = {
        "status": "PLANNING (resamples Session E's opened predictions; optimistic)",
        "n_calibration": N_CAL,
        "draws": DRAWS,
        "grid": [GRID[0], GRID[-1]],
        "delta_per_class": 0.05 / k,
    }
    for target in (0.95, 0.90):
        cov_a, cov_all, cert = [], [], []
        for b in range(DRAWS):
            pool_idx = np.flatnonzero(rep == b % 3)
            cal = rng.choice(pool_idx, N_CAL, replace=False)
            rest = np.setdiff1d(pool_idx, cal)
            lam = np.array(
                [
                    ltt_fixed_sequence(
                        s[cal][pr[cal] == c], ok[cal][pr[cal] == c], target, 0.05 / k, GRID
                    ).threshold
                    for c in range(k)
                ]
            )
            acc = s[rest] >= lam[pr[rest]]
            cov_a.append(acc[pr[rest] == ABNORMAL].mean())
            cov_all.append(acc.mean())
            cert.append(bool(np.isfinite(lam[ABNORMAL])))
        cov_a, cert = np.array(cov_a), np.array(cert)
        power = {}
        for bar in (0.0, 0.20):
            hits = 0
            for _ in range(RESAMPLES):
                x = rng.choice(cov_a, FOLDS)
                sd = x.std(ddof=1)
                if sd == 0:
                    hits += x.mean() > bar
                    continue
                t = (x.mean() - bar) / (sd * np.sqrt(1 / FOLDS + 1 / 4))
                hits += t > tdist.ppf(0.95, FOLDS - 1)
            power[f"bar_{bar:.2f}"] = hits / RESAMPLES
        out[f"target_{target:.2f}"] = {
            "p_fold_certifies_abnormal": float(cert.mean()),
            "abnormal_coverage_mean_incl_zeros": float(cov_a.mean()),
            "abnormal_coverage_sd": float(cov_a.std(ddof=1)),
            "abnormal_coverage_mean_when_certified": (
                float(cov_a[cert].mean()) if cert.any() else None
            ),
            "overall_coverage_mean": float(np.mean(cov_all)),
            "power_10_folds": power,
        }
    path = cf.x95b() / "classcond" / "planning_simulation.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
