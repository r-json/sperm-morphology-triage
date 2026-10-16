"""EXPLORATORY class-conditional certificate on Session E's (already opened) splits.

    python scripts/classcond_95b.py

T* (fixed 2026-10-13: AniFA + Kılıç-SVM-8 + Ilhan-plain) per fold, exactly as in
``confirm95b.confirm_smids``. For each fold: the marginal LTT certificate (reference; must
reproduce the confirmed per-fold values) and the class-conditional LTT under both δ splits.
Writes ``results/method/x95b/classcond/``.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import ltt_fixed_sequence
from spermtriage.method import classcond95b as cc
from spermtriage.method import confirm95b as cf
from spermtriage.method import screen95b as sc

TAG, DS = "x95b-smidsB", "smids"


def main() -> None:
    man = load_manifest(DS)
    y, ids = man["label_idx"].to_numpy(), man["image_id"].to_numpy()
    names = man.drop_duplicates("label_idx").sort_values("label_idx")["label"].tolist()
    k = len(names)
    anifa = pd.read_csv(cf.x95b() / "smids" / f"{TAG}__anifa_cal__predictions.csv")
    confirmed = pd.read_csv(cf.x95b() / "smidsB_certificates.csv")
    confirmed = confirmed[confirmed.system == "T*"].set_index(["repeat", "fold"])
    rows = []
    for r, f in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        cal, te, m = cf._smids_members(TAG, DS, r, f, anifa, ids)
        p_cal = sc.pool(m["cal"]["anifa"], m["cal"]["kilic_svm_8"], m["cal"]["ilhan_plain"])
        p_te = sc.pool(m["test"]["anifa"], m["test"]["kilic_svm_8"], m["test"]["ilhan_plain"])
        s_c, s_t = p_cal.max(1), p_te.max(1)
        ok_c, ok_t = p_cal.argmax(1) == y[cal], p_te.argmax(1) == y[te]
        lam = ltt_fixed_sequence(s_c, ok_c, 0.95, 0.05).threshold
        acc = s_t >= lam
        assert math.isclose(acc.mean(), confirmed.loc[(r, f), "ltt_coverage"], abs_tol=1e-9), (
            "the marginal certificate does not reproduce the confirmed one"
        )
        # Re-express the marginal rule (one threshold for every class) in the same layout.
        pr_te = p_te.argmax(1)
        marg_row: dict = {
            "rule": "marginal LTT (confirmed)",
            "coverage": float(acc.mean()),
            "n_accepted": int(acc.sum()),
            "accepted_accuracy": float(ok_t[acc].mean()) if acc.any() else math.nan,
        }
        for c in range(k):
            mp, mt = pr_te == c, y[te] == c
            marg_row |= {
                f"pred{c}_threshold": float(lam),
                f"pred{c}_certified_nothing": bool(math.isinf(lam)),
                f"pred{c}_coverage": float(acc[mp].mean()),
                f"pred{c}_n_accepted": int((acc & mp).sum()),
                f"pred{c}_n_correct": int((acc & mp & ok_t).sum()),
                f"true{c}_referral": float(1 - acc[mt].mean()),
                f"true{c}_n_accepted": int((acc & mt).sum()),
                f"true{c}_n_correct": int((acc & mt & ok_t).sum()),
            }
        for t in range(k):
            for c in range(k):
                marg_row[f"acc_true{t}_pred{c}"] = int((acc & (y[te] == t) & (pr_te == c)).sum())
        rows.append({"repeat": r, "fold": f, **marg_row})
        for split in ("union", "per_class"):
            res = cc.certify_classcond(p_cal, y[cal], p_te, y[te], delta_split=split)
            label = (
                f"class-conditional LTT, δ/{k} per class (union bound)"
                if split == "union"
                else "class-conditional LTT, δ per class"
            )
            rows.append({"repeat": r, "fold": f, "rule": label, **res})
    df = pd.DataFrame(rows)
    out = cf.x95b() / "classcond"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "classcond_folds.csv", index=False)
    summary: dict = {"status": "EXPLORATORY (Session E splits already opened)", "classes": names}
    for rule, g in df.groupby("rule", sort=False):
        s: dict = {
            "coverage_mean": float(g.coverage.mean()),
            "coverage_sd": float(g.coverage.std(ddof=1)),
            "coverage_min": float(g.coverage.min()),
            "coverage_max": float(g.coverage.max()),
            "folds_certifying_nothing_at_all": int((g.n_accepted == 0).sum()),
            "pooled_accepted_accuracy": float(
                sum(g[f"pred{c}_n_correct"].sum() for c in range(k)) / max(g.n_accepted.sum(), 1)
            ),
        }
        s["accepted_confusion_true_x_pred"] = [
            [int(g[f"acc_true{t}_pred{c}"].sum()) for c in range(k)] for t in range(k)
        ]
        for c, nm in enumerate(names):
            na, nc = g[f"pred{c}_n_accepted"], g[f"pred{c}_n_correct"]
            ta, tc = g[f"true{c}_n_accepted"], g[f"true{c}_n_correct"]
            fold_acc_pred = nc / na.replace(0, np.nan)
            s[f"predicted {nm}"] = {
                "coverage_mean": float(g[f"pred{c}_coverage"].mean()),
                "folds_certifying_nothing": int(g[f"pred{c}_certified_nothing"].sum()),
                "pooled_accepted_accuracy": float(nc.sum() / max(na.sum(), 1)),
                "folds_accepted_accuracy_below_95": int((fold_acc_pred < 0.95).sum()),
                "threshold_median": float(g[f"pred{c}_threshold"].replace(np.inf, np.nan).median()),
            }
            s[f"true {nm}"] = {
                "referral_mean": float(g[f"true{c}_referral"].mean()),
                "pooled_accepted_accuracy": float(tc.sum() / max(ta.sum(), 1)),
                "fold_mean_accepted_accuracy": float((tc / ta.replace(0, np.nan)).mean()),
            }
        summary[rule] = s
    (out / "classcond_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
