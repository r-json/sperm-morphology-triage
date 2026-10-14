"""DESCRIPTIVE: each SMIDS member alone on Session E's folds, beside T*.

    python scripts/members_95b.py

Same folds, calibration splits and LTT rule (α = δ = 0.05, grid 0.95 → 0.50) as the confirmed
T* certificate (``confirm95b.confirm_smids``). Not a pre-registered test: it answers how far the
pool is ahead of its best single member. Writes ``results/method/x95b/smidsB_members.csv``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import ltt_fixed_sequence
from spermtriage.method import confirm95b as cf
from spermtriage.method import screen95b as sc

TAG, DS = "x95b-smidsB", "smids"
T_STAR = ("anifa", "kilic_svm_8", "ilhan_plain")


def main() -> None:
    man = load_manifest(DS)
    y, ids = man["label_idx"].to_numpy(), man["image_id"].to_numpy()
    anifa = pd.read_csv(cf.x95b() / "smids" / f"{TAG}__anifa_cal__predictions.csv")
    rows = []
    for r, f in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        cal, te, m = cf._smids_members(TAG, DS, r, f, anifa, ids)
        systems = {name: (m["cal"][name], m["test"][name]) for name in m["test"]}
        systems["T*"] = (
            sc.pool(*(m["cal"][n] for n in T_STAR)),
            sc.pool(*(m["test"][n] for n in T_STAR)),
        )
        for name, (p_cal, p_te) in systems.items():
            ok_c, ok_t = p_cal.argmax(1) == y[cal], p_te.argmax(1) == y[te]
            lam = ltt_fixed_sequence(p_cal.max(1), ok_c, 0.95, 0.05).threshold
            acc = p_te.max(1) >= lam
            rows.append(
                {
                    "repeat": r,
                    "fold": f,
                    "system": name,
                    "full_coverage_accuracy": float(ok_t.mean()),
                    "ltt_threshold": float(lam),
                    "ltt_coverage": float(acc.mean()),
                    "ltt_accepted_accuracy": float(ok_t[acc].mean()) if acc.any() else math.nan,
                }
            )
    df = pd.DataFrame(rows)
    confirmed = pd.read_csv(cf.x95b() / "smidsB_certificates.csv")
    confirmed = confirmed[confirmed.system == "T*"].set_index(["repeat", "fold"]).ltt_coverage
    mine = df[df.system == "T*"].set_index(["repeat", "fold"]).ltt_coverage
    assert np.allclose(mine.loc[confirmed.index], confirmed, atol=1e-9), "T* does not reproduce"
    df.to_csv(cf.x95b() / "smidsB_members.csv", index=False)
    summary = df.groupby("system", sort=False).agg(
        full_coverage_accuracy=("full_coverage_accuracy", "mean"),
        ltt_coverage=("ltt_coverage", "mean"),
        ltt_folds_certifying_nothing=("ltt_threshold", lambda s: int(np.isinf(s).sum())),
    )
    print("DESCRIPTIVE (15 folds, means)")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
