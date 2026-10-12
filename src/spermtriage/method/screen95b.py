"""Zero-GPU corrections and screens of the 95b push (``docs/method/12_experiments_95b.md``).

* **C0** (audit B1, B5): AniFA's x95 SMIDS certificate recomputed after dropping calibration
  images with a near-duplicate in the fit part (SGR as reported, plus LTT); the H12 acceptance
  check; tie-aware coverage at 95% for every reported 92% system.
* **Z1** (HuSHeM; ``x92-origA`` and set A): Kılıç's member as the 8-view mean of its own
  softmax head instead of its in-sample PCA-SVM stage, inside G2.
* **Z2** (SMIDS; Session B repeats 2-5 on ``kaggle-v1``): the score form of the certified
  rule, plain vs 8-view, for the pool of AniFA (refitted on the 85% fit part) and Ilhan &
  Serbes.
* **Z3** (same data): a learned two-member combiner, its weight chosen by NLL on the
  early-stopping split.

Certificates fitted on an early-stopping split are *approximate*: that split chose the
stopping epoch (``heldout95b``). Every screened fold set was analysed before.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import (
    achievable_coverage_at_accuracy,
    guaranteed_threshold,
    ltt_fixed_sequence,
    max_coverage_at_accuracy,
)
from spermtriage.method import heldout95b as ho
from spermtriage.method.analysis import corrected_repeated_cv_ttest, mcnemar_exact
from spermtriage.method.experiment import outer_splits
from spermtriage.method.leakage import near_duplicate_pairs, purge_train

TARGET, DELTA = 0.95, 0.05
ANIFA_FULL = {"x92-origA": "x95", "x92-confirmA": "x92-confirmA"}
Z1_BAR, Z3_BAR, Z3_REPEATS = 0.5, 0.5, 3
W_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)


def screen_dir() -> Path:
    path = project_root() / "results" / "method" / "x95b" / "screen"
    path.mkdir(parents=True, exist_ok=True)
    return path


def pool(*ps: np.ndarray) -> np.ndarray:
    """Equal-weight linear pool."""
    return np.mean(ps, axis=0)


# --------------------------------------------------------------------------- certificates
def certify(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_te: np.ndarray,
    y_te: np.ndarray,
    target: float = TARGET,
    delta: float = DELTA,
) -> dict[str, Any]:
    """LTT (primary) and SGR (secondary) fitted on (p_cal, y_cal), applied once to p_te.
    Score = max pooled probability. Per class (true label): referral rate and the error rate
    among accepted images."""
    s_cal, ok_cal = p_cal.max(1), p_cal.argmax(1) == y_cal
    s_te, ok_te = p_te.max(1), p_te.argmax(1) == y_te
    out: dict[str, Any] = {
        "n_calib": len(y_cal),
        "full_coverage_accuracy": float(ok_te.mean()),
    }
    for name, thr in (
        ("ltt", ltt_fixed_sequence(s_cal, ok_cal, target, delta)),
        ("sgr", guaranteed_threshold(s_cal, ok_cal, target, delta)),
    ):
        acc = s_te >= thr.threshold
        out |= {
            f"{name}_threshold": thr.threshold,
            f"{name}_calib_coverage": thr.calib_coverage,
            f"{name}_coverage": float(acc.mean()),
            f"{name}_n_accepted": int(acc.sum()),
            f"{name}_accepted_accuracy": float(ok_te[acc].mean()) if acc.any() else math.nan,
        }
        for c in range(p_te.shape[1]):
            m = y_te == c
            out[f"{name}_referral_class{c}"] = float(1 - acc[m].mean()) if m.any() else math.nan
            out[f"{name}_accepted_error_class{c}"] = (
                float(1 - ok_te[m & acc].mean()) if (m & acc).any() else math.nan
            )
    return out


def summarise_certificates(folds: pd.DataFrame, prefix: str) -> dict[str, float]:
    cov = folds[f"{prefix}_coverage"]
    acc = folds[f"{prefix}_n_accepted"]
    right = (folds[f"{prefix}_accepted_accuracy"].fillna(0) * acc).sum()
    return {
        "coverage_mean": float(cov.mean()),
        "coverage_sd": float(cov.std(ddof=1)),
        "coverage_median": float(cov.median()),
        "coverage_min": float(cov.min()),
        "coverage_max": float(cov.max()),
        "folds_certifying_nothing": int((acc == 0).sum()),
        "pooled_accepted_accuracy": float(right / acc.sum()) if acc.sum() else math.nan,
        "folds_accepted_accuracy_below_target": int(
            (folds[f"{prefix}_accepted_accuracy"] < TARGET).sum()
        ),
    }


# --------------------------------------------------------------------------- statistics
def paired(
    a: pd.Series, b: pd.Series, n_images: int, ok_a: Any = None, ok_b: Any = None
) -> dict[str, Any]:
    """b vs a on identical folds: mean difference (pts), corrected repeated-CV t-test
    (n_train/n_test = 4), repeats where b > a, and exact McNemar per repeat if per-image
    correctness is given (``ok_*``: dict repeat -> boolean array on identical images)."""
    assert a.index.equals(b.index)
    d = (b - a).to_numpy(dtype=float)
    t, p = corrected_repeated_cv_ttest(d, 0.8 * n_images, 0.2 * n_images)
    rep = (b - a).groupby(level=0).mean()
    out: dict[str, Any] = {
        "diff_pts": 100 * float(d.mean()),
        "t": t,
        "p": p,
        "n_folds": len(d),
        "repeats_better": int((rep > 0).sum()),
        "repeats": len(rep),
        "per_repeat_diff_pts": [round(100 * float(v), 3) for v in rep],
    }
    if ok_a is not None:
        out["mcnemar_b_c"] = [mcnemar_exact(ok_b[r], ok_a[r])[:2] for r in sorted(ok_a)]
    return out


def fold_accuracy(rows: pd.DataFrame, proba: np.ndarray) -> pd.Series:
    ok = proba.argmax(1) == rows["label_idx"].to_numpy()
    return (
        pd.Series(ok, index=pd.MultiIndex.from_frame(rows[["repeat", "fold"]]))
        .groupby(level=[0, 1])
        .mean()
    )


def per_repeat_ok(rows: pd.DataFrame, proba: np.ndarray) -> dict[int, np.ndarray]:
    ok = proba.argmax(1) == rows["label_idx"].to_numpy()
    order = rows.sort_values(["repeat", "image_id"]).index
    r = rows.loc[order, "repeat"].to_numpy()
    return {int(rep): ok[order][r == rep] for rep in np.unique(r)}


# --------------------------------------------------------------------------- data
@dataclass
class Fold:
    repeat: int
    fold: int
    te: np.ndarray
    val: np.ndarray  # held-out split without twins of the fit part
    test: dict[str, np.ndarray]
    held: dict[str, np.ndarray]


def _by_id(df: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    d = df.set_index("image_id")
    return d.loc[ids].filter(like="prob_").to_numpy(dtype=float)


def _ilhan(iz: Any, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nets = [iz[f"{n}_view_proba"][idx].astype(float) for n in ("vgg16", "googlenet")]
    return np.mean([v[:, 0] for v in nets], 0), np.mean([v.mean(1) for v in nets], 0)


def hushem_folds(tag: str, ds: str = "hushem") -> list[Fold]:
    """Every member form Z1 needs, on each fold's test images and clean held-out split."""
    root = project_root() / "results" / "method"
    ids = load_manifest(ds)["image_id"].to_numpy()
    splits = ho.load(tag, ds)
    anifa = pd.read_csv(root / ANIFA_FULL[tag] / ds / "anifa__predictions.csv")
    a85 = pd.read_csv(root / ho.OUT_TAG / ds / f"{tag}__anifa85__predictions.csv")
    k85 = pd.read_csv(root / ho.OUT_TAG / ds / f"{tag}__kilicsvm85__predictions.csv")
    kparts, iparts = ho._parts(tag, ds, "kilic_full"), ho._parts(tag, ds, "ilhan_serbes")
    out = []
    for s in splits:
        kz, iz = np.load(kparts[(s.repeat, s.fold)]), np.load(iparts[(s.repeat, s.fold)])
        order = {int(t): j for j, t in enumerate(kz["test_index"])}
        perm = np.array([order[int(t)] for t in s.te])
        svm = kz["svm_view_proba_test"][perm].astype(float)
        head = kz["cnn_view_proba"].astype(float)

        def fold_rows(df: pd.DataFrame, role: str, s: ho.Heldout = s) -> pd.DataFrame:
            return df[(df.repeat == s.repeat) & (df.fold == s.fold) & (df.role == role)]

        a_full = anifa[(anifa.repeat == s.repeat) & (anifa.fold == s.fold)]
        i_plain_te, i8_te = _ilhan(iz, s.te)
        i_plain_v, i8_v = _ilhan(iz, s.val_clean)
        k85_8 = k85[k85.views == "8view"]
        out.append(
            Fold(
                s.repeat,
                s.fold,
                s.te,
                s.val_clean,
                test={
                    "anifa": _by_id(a_full, ids[s.te]),
                    "kilic_svm_plain": svm[:, 0],
                    "kilic_svm_8": svm.mean(1),
                    "kilic_head_8": head[s.te].mean(1),
                    "ilhan_plain": i_plain_te,
                    "ilhan_8": i8_te,
                    "anifa85": _by_id(fold_rows(a85, "test"), ids[s.te]),
                    "kilic_svm85_8": _by_id(fold_rows(k85_8, "test"), ids[s.te]),
                },
                held={
                    "anifa85": _by_id(fold_rows(a85, "val"), ids[s.val_clean]),
                    "kilic_svm85_8": _by_id(fold_rows(k85_8, "val"), ids[s.val_clean]),
                    "kilic_head_8": head[s.val_clean].mean(1),
                    "ilhan_plain": i_plain_v,
                    "ilhan_8": i8_v,
                },
            )
        )
    return out


def smids_folds(tag: str = "v1-kaggle", ds: str = "smids") -> list[Fold]:
    """AniFA (85% refit) and Ilhan & Serbes on Session B's folds (repeats 2-5)."""
    root = project_root() / "results" / "method"
    ids = load_manifest(ds)["image_id"].to_numpy()
    a85 = pd.read_csv(root / ho.OUT_TAG / ds / f"{tag}__anifa85__predictions.csv")
    iparts = ho._parts(tag, ds, "ilhan_serbes")
    out = []
    for s in ho.load(tag, ds):
        iz = np.load(iparts[(s.repeat, s.fold)])
        f = a85[(a85.repeat == s.repeat) & (a85.fold == s.fold)]
        i_plain_te, i8_te = _ilhan(iz, s.te)
        i_plain_v, i8_v = _ilhan(iz, s.val_clean)
        out.append(
            Fold(
                s.repeat,
                s.fold,
                s.te,
                s.val_clean,
                test={
                    "anifa85": _by_id(f[f.role == "test"], ids[s.te]),
                    "ilhan_plain": i_plain_te,
                    "ilhan_8": i8_te,
                },
                held={
                    "anifa85": _by_id(f[f.role == "val"], ids[s.val_clean]),
                    "ilhan_plain": i_plain_v,
                    "ilhan_8": i8_v,
                },
            )
        )
    return out


def _rows(dataset: str, folds: list[Fold]) -> pd.DataFrame:
    ids = load_manifest(dataset)["image_id"].to_numpy()
    y = load_manifest(dataset)["label_idx"].to_numpy()
    return pd.concat(
        [
            pd.DataFrame(
                {"repeat": f.repeat, "fold": f.fold, "image_id": ids[f.te], "label_idx": y[f.te]}
            )
            for f in folds
        ],
        ignore_index=True,
    )


def _stack(folds: list[Fold], fn: Any) -> np.ndarray:
    return np.concatenate([fn(f.test) for f in folds])


def _cert_table(dataset: str, folds: list[Fold], systems: dict[str, Any]) -> pd.DataFrame:
    y = load_manifest(dataset)["label_idx"].to_numpy()
    rows = []
    for f in folds:
        for name, fn in systems.items():
            rows.append(
                {
                    "system": name,
                    "repeat": f.repeat,
                    "fold": f.fold,
                    **certify(fn(f.held), y[f.val], fn(f.test), y[f.te]),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Z1
G2 = {"G2": lambda m: pool(m["anifa"], m["kilic_svm_8"], m["ilhan_8"])}
Z1 = {"Z1": lambda m: pool(m["anifa"], m["kilic_head_8"], m["ilhan_8"])}
CERT_HUSHEM = {
    "G2 (85% AniFA and Kılıç SVM)": lambda m: pool(m["anifa85"], m["kilic_svm85_8"], m["ilhan_8"]),
    "Z1 (85% AniFA)": lambda m: pool(m["anifa85"], m["kilic_head_8"], m["ilhan_8"]),
}


def reproduces_g2(tag: str, g2_pct: float) -> None:
    """The recomputed G2 must equal the committed G2 of that partition (G-screen table for
    ``x92-origA``, the G2 check for set A) before any Z1 number is used."""
    root = project_root() / "results" / "method" / "x92"
    if tag == "x92-origA":
        t = pd.read_csv(root / "gscreen" / "gscreen_table.csv").set_index("system")
        expected, tol = (
            float(t["acc_mean"].astype(float)["G2"]),
            5e-4,
        )  # table rounded to 4 decimals
    elif tag == "x92-confirmA":
        expected = json.loads((root / "g2_setA" / "g2_check.json").read_text())["summary"]["G2"]
        expected, tol = float(expected["acc_mean"]), 1e-6
    else:
        return
    if abs(g2_pct - expected) > tol:
        raise AssertionError(f"{tag}: recomputed G2 {g2_pct:.6f}% != committed {expected:.6f}%")


def z1(tags: tuple[str, ...] = ("x92-origA", "x92-confirmA"), ds: str = "hushem") -> dict[str, Any]:
    res: dict[str, Any] = {"per_partition": {}}
    diffs = []
    n_img = len(load_manifest(ds))
    for tag in tags:
        folds = hushem_folds(tag, ds)
        rows = _rows(ds, folds)
        p_g2, p_z1 = _stack(folds, G2["G2"]), _stack(folds, Z1["Z1"])
        members = {
            m: fold_accuracy(rows, _stack(folds, lambda t, m=m: t[m]))
            for m in ("kilic_svm_plain", "kilic_svm_8", "kilic_head_8", "ilhan_8", "anifa")
        }
        a_g2, a_z1 = fold_accuracy(rows, p_g2), fold_accuracy(rows, p_z1)
        reproduces_g2(tag, 100 * float(a_g2.mean()))
        test = paired(a_g2, a_z1, n_img, per_repeat_ok(rows, p_g2), per_repeat_ok(rows, p_z1))
        certs = _cert_table(ds, folds, CERT_HUSHEM)
        certs.to_csv(screen_dir() / f"z1_certificates_{tag}.csv", index=False)
        res["per_partition"][tag] = {
            "G2_acc_mean": float(a_g2.mean()),
            "Z1_acc_mean": float(a_z1.mean()),
            "G2_errors_per_repeat": float((1 - a_g2).groupby(level=0).mean().mean() * n_img),
            "Z1_errors_per_repeat": float((1 - a_z1).groupby(level=0).mean().mean() * n_img),
            "members_acc_mean": {m: float(v.mean()) for m, v in members.items()},
            "test_Z1_vs_G2": test,
            "certificates": {
                name: {
                    "ltt": summarise_certificates(g, "ltt"),
                    "sgr": summarise_certificates(g, "sgr"),
                }
                for name, g in certs.groupby("system")
            },
        }
        diffs.append(float(a_z1.mean() - a_g2.mean()))
    mean_diff = 100 * float(np.mean(diffs))
    res["decision"] = {
        "mean_diff_pts": mean_diff,
        "z1_not_below_g2_on_each": all(d >= 0 for d in diffs),
        "kilic_form": ("head" if mean_diff >= Z1_BAR and all(d >= 0 for d in diffs) else "svm"),
    }
    return res


# --------------------------------------------------------------------------- Z2 and Z3
SMIDS_SYSTEMS = {
    "P (plain)": lambda m: pool(m["anifa85"], m["ilhan_plain"]),
    "P8 (8-view)": lambda m: pool(m["anifa85"], m["ilhan_8"]),
}


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def z2_z3(tag: str = "v1-kaggle", ds: str = "smids") -> dict[str, Any]:
    folds = smids_folds(tag, ds)
    y = load_manifest(ds)["label_idx"].to_numpy()
    n_img = len(y)
    rows = _rows(ds, folds)
    certs = _cert_table(ds, folds, SMIDS_SYSTEMS)
    certs.to_csv(screen_dir() / "z2_certificates.csv", index=False)
    cov = {
        name: g.set_index(["repeat", "fold"])["ltt_coverage"] for name, g in certs.groupby("system")
    }
    p, p8 = cov["P (plain)"], cov["P8 (8-view)"]
    z2_test = paired(p, p8, n_img)
    z2 = {
        "certificates": {
            name: {"ltt": summarise_certificates(g, "ltt"), "sgr": summarise_certificates(g, "sgr")}
            for name, g in certs.groupby("system")
        },
        "test_P8_vs_P_ltt_coverage": z2_test,
        "score_form": "8view" if p8.mean() > p.mean() else "plain",
    }
    # Z3: weight of AniFA in the two-member linear pool, chosen per fold by NLL on the
    # clean early-stopping split; plain Ilhan & Serbes, as in P.
    weights, p_w = [], []
    for f in folds:
        nll = [
            _nll(w * f.held["anifa85"] + (1 - w) * f.held["ilhan_plain"], y[f.val]) for w in W_GRID
        ]
        w = float(W_GRID[int(np.argmin(nll))])
        weights.append({"repeat": f.repeat, "fold": f.fold, "w_anifa": w})
        p_w.append(w * f.test["anifa85"] + (1 - w) * f.test["ilhan_plain"])
    p_learned = np.concatenate(p_w)
    p_equal = _stack(folds, SMIDS_SYSTEMS["P (plain)"])
    a_eq, a_lw = fold_accuracy(rows, p_equal), fold_accuracy(rows, p_learned)
    z3_test = paired(
        a_eq, a_lw, n_img, per_repeat_ok(rows, p_equal), per_repeat_ok(rows, p_learned)
    )
    pd.DataFrame(weights).to_csv(screen_dir() / "z3_weights.csv", index=False)
    z3 = {
        "P_acc_mean": float(a_eq.mean()),
        "learned_acc_mean": float(a_lw.mean()),
        "weights": pd.DataFrame(weights)["w_anifa"].describe().to_dict(),
        "test_learned_vs_P": z3_test,
        "secondary_in_E": bool(
            z3_test["diff_pts"] >= Z3_BAR and z3_test["repeats_better"] >= Z3_REPEATS
        ),
    }
    full = {
        name: float(fold_accuracy(rows, _stack(folds, fn)).mean())
        for name, fn in SMIDS_SYSTEMS.items()
    }
    return {"z2": z2, "z3": z3, "full_coverage_acc_mean": full}


# --------------------------------------------------------------------------- C0
def c0_x95_certificate(method: str = "anifa", dataset: str = "smids") -> dict[str, Any]:
    """AniFA's x95 certificate (20% calibration split) from its saved predictions, after
    dropping calibration images with a near-duplicate in the fit part. The models are not
    refitted: the remaining calibration images have no twin in training, like the test images."""
    d = project_root() / "results" / "method" / "x95-selective" / dataset
    cal = pd.read_csv(d / f"{method}__selective_calib.csv")
    te = pd.read_csv(d / f"{method}__selective.csv")
    saved = pd.read_csv(d / f"{method}__selective_folds.csv").set_index(["repeat", "fold"])
    ids = load_manifest(dataset)["image_id"].to_numpy()
    row = pd.Series(np.arange(len(ids)), index=ids)
    pairs = near_duplicate_pairs(dataset)
    out = []
    for r, k, tr, te_idx in outer_splits(dataset, 5):
        tr = purge_train(tr, te_idx, pairs)
        c = cal[(cal.repeat == r) & (cal.fold == k)]
        t = te[(te.repeat == r) & (te.fold == k)]
        cal_idx = row[c["image_id"]].to_numpy()
        fit = np.setdiff1d(tr, cal_idx)
        twin = ho.has_twin_in(cal_idx, fit, pairs)
        s_c, ok_c = c["confidence"].to_numpy(), (c["pred"] == c["label_idx"]).to_numpy()
        s_t, ok_t = t["confidence"].to_numpy(), (t["pred"] == t["label_idx"]).to_numpy()
        res: dict[str, Any] = {
            "repeat": r,
            "fold": k,
            "n_calib": len(c),
            "n_twins": int(twin.sum()),
        }
        for label, keep in (("as_reported", np.ones(len(c), bool)), ("twin_purged", ~twin)):
            for name, fn in (("sgr", guaranteed_threshold), ("ltt", ltt_fixed_sequence)):
                thr = fn(s_c[keep], ok_c[keep], TARGET, DELTA)
                acc = s_t >= thr.threshold
                res[f"{label}_{name}_coverage"] = float(acc.mean())
                res[f"{label}_{name}_n_accepted"] = int(acc.sum())
                res[f"{label}_{name}_accepted_accuracy"] = (
                    float(ok_t[acc].mean()) if acc.any() else math.nan
                )
        # The saved fold table is written with 6 decimals: the accepted count must match
        # exactly, the coverage to within that rounding.
        assert res["as_reported_sgr_n_accepted"] == int(
            saved["n_accepted"][(r, k)]
        ) and math.isclose(
            res["as_reported_sgr_coverage"],
            float(saved["coverage"].astype(float)[(r, k)]),
            abs_tol=1e-6,
        ), "the saved certificate does not reproduce"
        out.append(res)
    df = pd.DataFrame(out)
    df.to_csv(screen_dir() / f"c0_{method}_{dataset}_certificate.csv", index=False)

    def summ(label: str, name: str) -> dict[str, float]:
        n = df[f"{label}_{name}_n_accepted"]
        right = (df[f"{label}_{name}_accepted_accuracy"].fillna(0) * n).sum()
        return {
            "coverage_mean": float(df[f"{label}_{name}_coverage"].mean()),
            "coverage_sd": float(df[f"{label}_{name}_coverage"].std(ddof=1)),
            "folds_certifying_nothing": int((n == 0).sum()),
            "pooled_accepted_accuracy": float(right / n.sum()) if n.sum() else math.nan,
        }

    return {
        "twins_dropped_per_fold": float(df["n_twins"].mean()),
        **{
            f"{lab}_{nm}": summ(lab, nm)
            for lab in ("as_reported", "twin_purged")
            for nm in ("sgr", "ltt")
        },
    }


def c0_h12() -> dict[str, Any]:
    d = project_root() / "results" / "method" / "x95-selective"
    out = {}
    for path in sorted(d.glob("*/agree_*_folds.csv")):
        t = pd.read_csv(path)["threshold"]
        out[f"{path.parent.name}/{path.name}"] = {
            "min_threshold": float(t.min()),
            "folds_certified_down_to_minus_one": int((t <= -1).sum()),
        }
    return out


def c0_ties() -> pd.DataFrame:
    """Coverage at 95% as reported (stable order inside ties) and as achievable by a threshold."""
    from spermtriage.method.report92 import eval_sets

    rows = []
    for es in eval_sets():
        y = es.keys["label_idx"].to_numpy()
        for name, p in {**es.members, **es.systems}.items():
            s, ok = p.max(1), p.argmax(1) == y
            rows.append(
                {
                    "set": es.name,
                    "system": name,
                    "as_reported": max_coverage_at_accuracy(s, ok, TARGET),
                    "tie_aware": achievable_coverage_at_accuracy(s, ok, TARGET),
                }
            )
    df = pd.DataFrame(rows)
    df["diff_pts"] = 100 * (df["tie_aware"] - df["as_reported"])
    df.to_csv(screen_dir() / "c0_ties.csv", index=False)
    return df


def write(result: dict[str, Any], name: str) -> Path:
    path = screen_dir() / f"{name}.json"
    path.write_text(json.dumps(result, indent=1, default=float))
    return path
