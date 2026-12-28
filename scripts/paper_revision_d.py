"""Revision analyses P6-P9 for paper D, pre-registered in EXPERIMENTS.md (2026-11-10).

    python scripts/paper_revision_d.py

Prompted by the reviewer panel (docs/paper/REVIEW_RESPONSE.md). Post-hoc: the confirmatory
result and P1-P5 were known. Same inputs and rule as ``paper_posthoc_d.py``; nothing is
trained or refitted, no threshold changes, and no test fold chooses anything.

* P6: sperm-only coverage and accepted accuracy, accepted errors by direction, precision per
  predicted class, referred sperm cells per 200 (T*, confirmed thresholds).
* P7: model-based label shift (class-conditional rates assumed to transfer).
* P8: test images with a looser-hash twin in F removed.
* P9: export of every T* member's (and Ilhan-8's) calibration and test probabilities, with a
  check that LTT refitted from the export reproduces the committed certificates.

Writes ``results/paper-v1/paper_d_revision.json`` and ``smidsB_member_probs.csv.gz``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_posthoc_d as ph

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import ltt_fixed_sequence
from spermtriage.method import confirm95b as cf
from spermtriage.method import screen95b as sc
from spermtriage.repro import environment_info, git_commit, sha256_file

NORMAL, ABNORMAL, NONSPERM = 0, 1, 2
CLASSES = {NORMAL: "Normal", ABNORMAL: "Abnormal", NONSPERM: "Non-sperm"}
PI_NORMAL = (0.05, 0.10, 0.25, 0.50)
CELLS = 200
MEMBERS = ("anifa", "kilic_svm_8", "ilhan_plain", "ilhan_8")
REFIT_SYSTEMS = (("T*", ("anifa", "kilic_svm_8", "ilhan_plain")), ("AniFA", ("anifa",)))
SCORES = ph.OUT / "smidsB_test_scores.csv.gz"
PROBS = ph.OUT / "smidsB_member_probs.csv.gz"
COMMIT = git_commit()


# ------------------------------------------------------------------------------- P6
def p6(s: pd.DataFrame) -> dict[str, Any]:
    t = s[s.system == "T*"]
    sperm = t[t.y != NONSPERM]
    acc_sperm = sperm[sperm.accepted]
    a = t[t.accepted]
    err = a[a.pred != a.y]
    directions = {
        f"{CLASSES[i]}->{CLASSES[j]}": int(((err.y == i) & (err.pred == j)).sum())
        for i in CLASSES
        for j in CLASSES
        if i != j
    }
    precision = {}
    for c, name in CLASSES.items():
        sel = a[a.pred == c]
        hit = (sel.y == sel.pred).astype(float)
        per_fold = hit.groupby([sel.repeat, sel.fold]).mean().to_numpy()
        precision[name] = {
            "pooled": float((sel.y == sel.pred).mean()),
            "n_accepted_predicted": len(sel),
            "folds_below_target": int((per_fold < ph.TARGET).sum()),
            "folds": len(per_fold),
        }
    ref_fold = sperm.groupby(["repeat", "fold"])["accepted"].apply(lambda v: 1 - v.mean())
    return {
        "sperm_only": {
            "coverage": float(sperm.accepted.mean()),
            "accepted_accuracy_pooled": float((acc_sperm.y == acc_sperm.pred).mean()),
            "n": len(sperm),
        },
        "accepted_errors_total": len(err),
        "accepted_errors_by_direction": directions,
        "precision_by_predicted_class": precision,
        "referred_sperm_per_200": {
            "pooled": CELLS * float(1 - sperm.accepted.mean()),
            "fold_min": CELLS * float(ref_fold.min()),
            "fold_max": CELLS * float(ref_fold.max()),
        },
    }


# ------------------------------------------------------------------------------- P7
def p7(s: pd.DataFrame) -> dict[str, Any]:
    t = s[s.system == "T*"]
    rates: dict[int, dict[str, float]] = {}
    for c in (NORMAL, ABNORMAL):
        g = t[t.y == c]
        n = len(g)
        acc = g[g.accepted]
        rates[c] = {
            "accept": len(acc) / n,
            # joint P(accepted, predicted j | true c)
            **{f"acc_pred{j}": float((acc.pred == j).sum() / n) for j in CLASSES},
        }
    rows = []
    for pi in PI_NORMAL:
        w = {NORMAL: pi, ABNORMAL: 1 - pi}
        accepted = sum(w[c] * rates[c]["accept"] for c in w)
        correct = sum(w[c] * rates[c][f"acc_pred{c}"] for c in w)
        pred_n = sum(w[c] * rates[c][f"acc_pred{NORMAL}"] for c in w)
        pred_a = sum(w[c] * rates[c][f"acc_pred{ABNORMAL}"] for c in w)
        # hybrid: accepted cells as predicted; referred cells read correctly by an expert;
        # sperm cells accepted as Non-sperm drop out of the count
        ref_n = w[NORMAL] * (1 - rates[NORMAL]["accept"])
        ref_a = w[ABNORMAL] * (1 - rates[ABNORMAL]["accept"])
        rows.append(
            {
                "pi_normal": pi,
                "accepted_accuracy": correct / accepted,
                "coverage": accepted,
                "normal_share_accepted_only": pred_n / (pred_n + pred_a),
                "normal_share_hybrid": (pred_n + ref_n) / (pred_n + pred_a + ref_n + ref_a),
            }
        )
    return {
        "assumption": "T*'s pooled class-conditional acceptance and confusion rates "
        "(true Normal, true Abnormal) transfer to the new mix; sperm cells only",
        "class_rates": {CLASSES[c]: v for c, v in rates.items()},
        "rows": rows,
    }


# ------------------------------------------------------------------------------- P8
def p8(folds: list[dict[str, Any]]) -> dict[str, Any]:
    man = load_manifest(ph.DS)
    dh = np.array([int(v, 16) for v in man["dhash"]], dtype=np.uint64)
    out: dict[str, Any] = {}
    for thr in (8, 10):
        rows, dropped = [], []
        for f in folds:
            y = f["y"]
            pc, pt = f["systems"]["T*"]
            t = ltt_fixed_sequence(pc.max(1), pc.argmax(1) == y[f["cal"]], ph.TARGET, ph.DELTA)
            dist = np.array([ph.popcount_min(dh[i], dh[f["fit"]]) for i in f["test"]])
            keep = dist > thr
            dropped.append(int((~keep).sum()))
            acc = pt[keep].max(1) >= t.threshold
            ok = pt[keep].argmax(1) == y[f["test"]][keep]
            rows.append(
                {
                    "coverage": float(acc.mean()),
                    "n_accepted": int(acc.sum()),
                    "n_correct": int((ok & acc).sum()),
                }
            )
        out[f"dhash_le_{thr}"] = {
            "test_images_with_twin_in_F_per_fold_mean": float(np.mean(dropped)),
            "T*_after_removal": ph.summarise(rows),
        }
    return out


# ------------------------------------------------------------------------------- P9
def p9() -> dict[str, Any]:
    fixed = cf.systems_fixed()
    kacc, _ = cf.kilic_keys(fixed["kilic_form"])
    assert kacc == "kilic_svm_8" and fixed["ilhan_form_smids"] == "plain", fixed
    man = load_manifest(ph.DS)
    y, ids = man["label_idx"].to_numpy(), man["image_id"].to_numpy()
    anifa = pd.read_csv(cf.x95b() / "smids" / f"{ph.TAG}__anifa_cal__predictions.csv")
    frames = []
    for r, k in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        cal, te, m = cf._smids_members(ph.TAG, ph.DS, r, k, anifa, ids)
        for part, idx in (("cal", cal), ("test", te)):
            d: dict[str, Any] = {"repeat": r, "fold": k, "role": part, "image_id": ids[idx]}
            d["y"] = y[idx]
            for name in MEMBERS:
                for c in CLASSES:
                    d[f"{name}_p{c}"] = m[part][name][:, c]
            frames.append(pd.DataFrame(d))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(
        PROBS,
        index=False,
        compression={"method": "gzip", "mtime": 0},
        float_format="%.17g",
    )

    # refit from the export alone and compare with the committed certificates
    back = pd.read_csv(PROBS)
    ref = pd.read_csv(cf.x95b() / "smidsB_certificates.csv")
    checked = 0
    for (rr, kk), g in back.groupby(["repeat", "fold"]):

        def probs(role: str, name: str, g: pd.DataFrame = g) -> np.ndarray:
            sub = g[g.role == role]
            return sub[[f"{name}_p{c}" for c in CLASSES]].to_numpy()

        for system, names in REFIT_SYSTEMS:
            pc = sc.pool(*[probs("cal", n) for n in names])
            pt = sc.pool(*[probs("test", n) for n in names])
            yc = g[g.role == "cal"].y.to_numpy()
            thr = ltt_fixed_sequence(pc.max(1), pc.argmax(1) == yc, ph.TARGET, ph.DELTA)
            cov = float((pt.max(1) >= thr.threshold).mean())
            row = ref[(ref.system == system) & (ref.repeat == rr) & (ref.fold == kk)]
            assert abs(cov - float(row["ltt_coverage"].iloc[0])) < 1e-12, (system, rr, kk)
            checked += 1
    return {"rows": len(out), "certificates_reproduced_from_export": checked}


def main() -> None:
    folds = ph.load_folds()
    ph.check_against_committed(folds)
    s = pd.read_csv(SCORES)
    result = {
        "meta": {
            "preregistration": "EXPERIMENTS.md, 'Pre-registration: revision analyses for paper D'",
            "code_commit_at_start": COMMIT,
            "environment": environment_info(),
            "inputs_sha256": {
                p.name: sha256_file(p)
                for p in (
                    SCORES,
                    cf.x95b() / "smidsB_certificates.csv",
                    cf.x95b() / "systems_fixed.json",
                    cf.x95b() / "smids" / f"{ph.TAG}__anifa_cal__predictions.csv",
                )
            },
            "check": "recomputed T* and AniFA LTT coverage equal smidsB_certificates.csv",
        },
        "P6_sperm_and_errors": p6(s),
        "P7_label_shift_model_based": p7(s),
        "P8_test_twins_dhash": p8(folds),
        "P9_export": p9(),
    }
    (ph.OUT / "paper_d_revision.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=1, default=float))


if __name__ == "__main__":
    main()
