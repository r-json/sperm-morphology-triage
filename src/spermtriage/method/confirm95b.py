"""Analyses of the 95b GPU sessions, exactly as pre-registered
(``docs/method/12_experiments_95b.md`` §6). Committed before any session output exists.

* ``nscreen``: Session C's members N2 and N3 added to the base pool B on ``x92-origA``;
  single primary test per candidate (S_N vs B, corrected t-test, Holm over the two) and the
  promotion rule (≥ +1.0 pt and better in ≥ 4 of 5 repeats). Writes ``promotion.json``.
* ``confirm_setb``: Session D (HuSHeM set B). H1: S* vs F1. Secondary (Holm): S* vs B,
  S* vs AniFA. The 95% check with its interval and one-sided lower bound.
* ``confirm_smids``: Session E (SMIDS). AniFA is fitted on each fold's fit part on CPU. T* is
  certified on the calibration split C (LTT primary, SGR secondary). Primary: per-fold LTT
  certified coverage, T* minus AniFA. Secondary (Holm): full-coverage accuracy and SGR
  coverage, T* vs AniFA.

The base forms (Kılıç head or SVM; Ilhan & Serbes plain or 8-view on SMIDS; whether Z3's
secondary exists) come from the committed ``results/method/x95b/systems_fixed.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.stats import holm
from spermtriage.method import heldout95b as ho
from spermtriage.method import screen95b as sc
from spermtriage.method.classify import fit_predict
from spermtriage.method.experiment import METHODS, load_inputs
from spermtriage.method.folds import load_splits
from spermtriage.method.fusion92 import yule_q
from spermtriage.method.leakage import near_duplicate_pairs

N_FILES = {"n2": "ft_canon_dinov2_vitb14_from_smids", "n3": "mask2s"}
PROMOTE_PTS, PROMOTE_REPEATS = 1.0, 4
TARGET = sc.TARGET


def x95b() -> Path:
    path = project_root() / "results" / "method" / "x95b"
    path.mkdir(parents=True, exist_ok=True)
    return path


def systems_fixed() -> dict[str, Any]:
    path = x95b() / "systems_fixed.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} must be committed before any GPU analysis")
    return json.loads(path.read_text())


def kilic_keys(form: str) -> tuple[str, str]:
    """(member used for accuracy, 85%-version used for the approximate certificates)."""
    return ("kilic_head_8", "kilic_head_8") if form == "head" else ("kilic_svm_8", "kilic_svm85_8")


def add_member(folds: list[sc.Fold], dataset: str, tag: str, n: str) -> None:
    """Attach N's 8-view-mean probabilities (test and clean held-out split) to every fold."""
    root = project_root() / "results" / "method" / tag / dataset
    test = pd.read_csv(root / f"{N_FILES[n]}__predictions.csv")
    val = pd.read_csv(root / f"{N_FILES[n]}__val.csv")
    ids = load_manifest(dataset)["image_id"].to_numpy()
    for f in folds:
        t = test[(test.repeat == f.repeat) & (test.fold == f.fold)]
        v = val[(val.repeat == f.repeat) & (val.fold == f.fold)]
        f.test[n] = sc._by_id(t, ids[f.te])
        f.held[n] = sc._by_id(v, ids[f.val])


def interval(fold_acc: pd.Series) -> dict[str, float]:
    """Mean ± t·sqrt((1/J + 1/4) s²) and the one-sided 95% lower bound (in %)."""
    a = 100 * fold_acc.to_numpy(dtype=float)
    j, m = len(a), float(a.mean())
    se = math.sqrt((1 / j + 1 / 4) * a.var(ddof=1))
    return {
        "mean": m,
        "ci95": [m - stats.t.ppf(0.975, j - 1) * se, m + stats.t.ppf(0.975, j - 1) * se],
        "lower_bound_one_sided_95": m - stats.t.ppf(0.95, j - 1) * se,
    }


def errors_per_repeat(rows: pd.DataFrame, proba: np.ndarray) -> float:
    wrong = proba.argmax(1) != rows["label_idx"].to_numpy()
    return float(pd.Series(wrong).groupby(rows["repeat"].to_numpy()).sum().mean())


def diversity(rows: pd.DataFrame, members: dict[str, np.ndarray], new: str) -> dict[str, Any]:
    y = rows["label_idx"].to_numpy()
    ok = {m: p.argmax(1) == y for m, p in members.items()}
    q = {m: yule_q(ok[new], ok[m]) for m in ok if m != new}
    n_right = np.sum(list(ok.values()), axis=0)
    return {"yule_q_with": q, "oracle": float((n_right > 0).mean())}


def _cert_summary(table: pd.DataFrame) -> dict[str, Any]:
    return {
        str(name): {
            "ltt": sc.summarise_certificates(g, "ltt"),
            "sgr": sc.summarise_certificates(g, "sgr"),
        }
        for name, g in table.groupby("system")
    }


# --------------------------------------------------------------------------- N screen
def nscreen(
    src_tag: str = "x92-origA", n_tag: str = "x95b-origA", ds: str = "hushem"
) -> dict[str, Any]:
    fixed = systems_fixed()
    kacc, kcert = kilic_keys(fixed["kilic_form"])
    folds = sc.hushem_folds(src_tag, ds)
    for n in N_FILES:
        add_member(folds, ds, n_tag, n)
    rows = sc._rows(ds, folds)
    n_img = len(load_manifest(ds))

    def stack(key: str) -> np.ndarray:
        return np.concatenate([f.test[key] for f in folds])

    base = sc.pool(stack("anifa"), stack(kacc), stack("ilhan_8"))
    a_base = sc.fold_accuracy(rows, base)
    res: dict[str, Any] = {
        "base": {"kilic_form": fixed["kilic_form"], "acc_mean": float(a_base.mean())}
    }
    cands: dict[str, dict[str, Any]] = {}
    for n in N_FILES:
        s_n = sc.pool(stack("anifa"), stack(kacc), stack("ilhan_8"), stack(n))
        a_s = sc.fold_accuracy(rows, s_n)
        test = sc.paired(
            a_base, a_s, n_img, sc.per_repeat_ok(rows, base), sc.per_repeat_ok(rows, s_n)
        )
        cands[n] = {
            "member_acc_mean": float(sc.fold_accuracy(rows, stack(n)).mean()),
            "S_acc_mean": float(a_s.mean()),
            "S_errors_per_repeat": errors_per_repeat(rows, s_n),
            "test_S_vs_B": test,
            "diversity": diversity(
                rows,
                {
                    "anifa": stack("anifa"),
                    "kilic": stack(kacc),
                    "ilhan": stack("ilhan_8"),
                    n: stack(n),
                },
                n,
            ),
        }
    for n, p_holm in zip(
        N_FILES, holm([cands[n]["test_S_vs_B"]["p"] for n in N_FILES]), strict=True
    ):
        cands[n]["test_S_vs_B"]["p_holm"] = p_holm
    best = max(N_FILES, key=lambda n: cands[n]["S_acc_mean"])
    t = cands[best]["test_S_vs_B"]
    promoted = (
        best if (t["diff_pts"] >= PROMOTE_PTS and t["repeats_better"] >= PROMOTE_REPEATS) else None
    )
    systems: dict[str, Any] = {
        "B (85%)": lambda m: sc.pool(m["anifa85"], m[kcert], m["ilhan_8"]),
        **{
            f"S_{n} (85%)": (lambda m, n=n: sc.pool(m["anifa85"], m[kcert], m["ilhan_8"], m[n]))
            for n in N_FILES
        },
    }
    certs = sc._cert_table(ds, folds, systems)
    out = x95b() / "nscreen"
    out.mkdir(parents=True, exist_ok=True)
    certs.to_csv(out / "nscreen_certificates.csv", index=False)
    res |= {
        "candidates": cands,
        "best": best,
        "promoted": promoted,
        "rule": f"Δ ≥ +{PROMOTE_PTS} pt and better in ≥ {PROMOTE_REPEATS} of 5 repeats",
        "certificates_approximate": _cert_summary(certs),
    }
    (out / "nscreen.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "promotion.json").write_text(json.dumps({"promoted": promoted, "best": best}, indent=1))
    return res


# --------------------------------------------------------------------------- set B (D)
def confirm_setb(tag: str = "x95b-setB", ds: str = "hushem") -> dict[str, Any]:
    fixed = systems_fixed()
    promoted = json.loads((x95b() / "nscreen" / "promotion.json").read_text())["promoted"]
    if promoted not in N_FILES:
        raise RuntimeError("no promoted member: set B was not to be run")
    kacc, kcert = kilic_keys(fixed["kilic_form"])
    sc.ANIFA_FULL.setdefault(tag, tag)
    folds = sc.hushem_folds(tag, ds)
    add_member(folds, ds, tag, promoted)
    rows = sc._rows(ds, folds)
    n_img = len(load_manifest(ds))

    def stack(key: str) -> np.ndarray:
        return np.concatenate([f.test[key] for f in folds])

    p = {
        "AniFA": stack("anifa"),
        "F1": sc.pool(stack("anifa"), stack("kilic_svm_plain"), stack("ilhan_plain")),
        "B": sc.pool(stack("anifa"), stack(kacc), stack("ilhan_8")),
        "S*": sc.pool(stack("anifa"), stack(kacc), stack("ilhan_8"), stack(promoted)),
    }
    acc = {k: sc.fold_accuracy(rows, v) for k, v in p.items()}
    ok = {k: sc.per_repeat_ok(rows, v) for k, v in p.items()}
    h1 = sc.paired(acc["F1"], acc["S*"], n_img, ok["F1"], ok["S*"])
    sec = {
        f"S* vs {r}": sc.paired(acc[r], acc["S*"], n_img, ok[r], ok["S*"]) for r in ("B", "AniFA")
    }
    for name, ph in zip(sec, holm([v["p"] for v in sec.values()]), strict=True):
        sec[name]["p_holm"] = ph
    check = interval(acc["S*"]) | {"errors_per_repeat": errors_per_repeat(rows, p["S*"])}
    check["reached_95_point_estimate"] = check["mean"] >= 95.0
    systems = {
        "B (85%)": lambda m: sc.pool(m["anifa85"], m[kcert], m["ilhan_8"]),
        "S* (85%)": lambda m: sc.pool(m["anifa85"], m[kcert], m["ilhan_8"], m[promoted]),
    }
    certs = sc._cert_table(ds, folds, systems)
    certs.to_csv(x95b() / "setB_certificates.csv", index=False)
    res = {
        "promoted": promoted,
        "systems_acc_mean": {k: float(v.mean()) for k, v in acc.items()},
        "errors_per_repeat": {k: errors_per_repeat(rows, v) for k, v in p.items()},
        "H1_S_vs_F1": h1,
        "secondary": sec,
        "check_95": check,
        "certificates_approximate": _cert_summary(certs),
    }
    (x95b() / "setB_confirmatory.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# --------------------------------------------------------------------------- SMIDS (E)
def anifa_cal(
    tag: str = "x95b-smidsB",
    ds: str = "smids",
    repeats: tuple[int, ...] = (0, 1, 2),
    folds_name: str = "seeds20251030-20251034",
) -> Path:
    """AniFA (v1 configuration, inner k = 3) fitted on each fold's fit part F, predicting C and
    the test fold. F and C are re-derived and must equal those the GPU session saved."""
    y = load_manifest(ds)["label_idx"].to_numpy()
    ids = load_manifest(ds)["image_id"].to_numpy()
    pairs = near_duplicate_pairs(ds)
    inp = load_inputs(ds, "dinov2_vits14", need_d4=False)
    parts_dir = project_root() / "results" / "method" / tag / ds / "_parts"
    out = ho.out_dir(ds)
    pdir = out / "_parts" / f"{tag}__anifa_cal"
    pdir.mkdir(parents=True, exist_ok=True)
    frames = []
    for r, k, tr, te in load_splits(ds, folds_name):
        if r not in repeats:
            continue
        fit, cal = ho.calib_split(tr, te, y, r, k, pairs)
        for member in ("kilic_full", "ilhan_serbes"):
            z = np.load(parts_dir / f"{member}__r{r}f{k}__views.npz")
            assert np.array_equal(np.flatnonzero(z["is_train"]), fit), f"{member}: F differs"
            assert np.array_equal(np.sort(z["cal_index"]), cal), f"{member}: C differs"
            assert np.array_equal(np.sort(z["test_index"]), np.sort(te)), f"{member}: test differs"
            assert np.array_equal(np.sort(z["es_val_index"]), ho.es_split(fit, y, r, k)[1])
        part = pdir / f"r{r}f{k}.csv"
        if not part.exists():
            target = np.concatenate([cal, np.sort(te)])
            res = fit_predict(METHODS["anifa"](), inp, fit, target, ho.INNER_K[ds], seed=r * 10 + k)
            df = pd.concat(
                [
                    ho._rows(ids, y, cal, "cal", res.proba[: len(cal)], r, k),
                    ho._rows(ids, y, np.sort(te), "test", res.proba[len(cal) :], r, k),
                ]
            )
            tmp = part.with_suffix(".tmp")
            df.to_csv(tmp, index=False, float_format="%.6f")
            tmp.replace(part)
        frames.append(pd.read_csv(part))
    path = out / f"{tag}__anifa_cal__predictions.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.6f")
    return path


def _smids_members(
    tag: str, ds: str, r: int, k: int, anifa: pd.DataFrame, ids: np.ndarray
) -> tuple:
    root = project_root() / "results" / "method" / tag / ds / "_parts"
    kz = np.load(root / f"kilic_full__r{r}f{k}__views.npz")
    iz = np.load(root / f"ilhan_serbes__r{r}f{k}__views.npz")
    cal, te = np.sort(kz["cal_index"]), np.sort(kz["test_index"])
    # Kılıç's SVM outputs are stored in the session's (cal, test) order: re-order to sorted.
    oc = np.argsort(kz["cal_index"])
    ot = np.argsort(kz["test_index"])
    a = anifa[(anifa.repeat == r) & (anifa.fold == k)]
    m: dict[str, dict[str, np.ndarray]] = {"cal": {}, "test": {}}
    for part, idx, order, svm_key in (
        ("cal", cal, oc, "svm_view_proba_cal"),
        ("test", te, ot, "svm_view_proba_test"),
    ):
        svm = kz[svm_key][order].astype(float)
        m[part] = {
            "anifa": sc._by_id(a[a.role == part], ids[idx]),
            "kilic_svm_plain": svm[:, 0],
            "kilic_svm_8": svm.mean(1),
            "kilic_head_8": kz["cnn_view_proba"][idx].astype(float).mean(1),
        }
        m[part]["ilhan_plain"], m[part]["ilhan_8"] = sc._ilhan(iz, idx)
    return cal, te, m


def confirm_smids(
    tag: str = "x95b-smidsB",
    ds: str = "smids",
    folds_name: str = "seeds20251030-20251034",
    repeats: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    fixed = systems_fixed()
    if fixed.get("z3_secondary"):
        raise NotImplementedError(
            "Z3 passed: implement its secondary before Session E outputs exist"
        )
    kacc, _ = kilic_keys(fixed["kilic_form"])
    ikey = "ilhan_8" if fixed["ilhan_form_smids"] == "8view" else "ilhan_plain"
    y = load_manifest(ds)["label_idx"].to_numpy()
    ids = load_manifest(ds)["image_id"].to_numpy()
    anifa = pd.read_csv(anifa_cal(tag, ds, repeats, folds_name))
    systems = {
        "T*": lambda m: sc.pool(m["anifa"], m[kacc], m[ikey]),
        "AniFA": lambda m: m["anifa"],
        "F1 form (descriptive)": lambda m: sc.pool(
            m["anifa"], m["kilic_svm_plain"], m["ilhan_plain"]
        ),
        "G2 form (descriptive)": lambda m: sc.pool(m["anifa"], m["kilic_svm_8"], m["ilhan_8"]),
    }
    rows = []
    for r, k in sorted({(int(a), int(b)) for a, b in zip(anifa.repeat, anifa.fold, strict=True)}):
        cal, te, m = _smids_members(tag, ds, r, k, anifa, ids)
        for name, fn in systems.items():
            p_cal, p_te = fn(m["cal"]), fn(m["test"])
            rows.append(
                {"system": name, "repeat": r, "fold": k, **sc.certify(p_cal, y[cal], p_te, y[te])}
            )
    certs = pd.DataFrame(rows)
    certs.to_csv(x95b() / "smidsB_certificates.csv", index=False)
    by = {name: g.set_index(["repeat", "fold"]) for name, g in certs.groupby("system")}
    n_img = len(y)
    primary = sc.paired(by["AniFA"]["ltt_coverage"], by["T*"]["ltt_coverage"], n_img)
    sec = {
        "full-coverage accuracy, T* vs AniFA": sc.paired(
            by["AniFA"]["full_coverage_accuracy"], by["T*"]["full_coverage_accuracy"], n_img
        ),
        "SGR coverage, T* vs AniFA": sc.paired(
            by["AniFA"]["sgr_coverage"], by["T*"]["sgr_coverage"], n_img
        ),
    }
    for name, ph in zip(sec, holm([v["p"] for v in sec.values()]), strict=True):
        sec[name]["p_holm"] = ph
    full = {name: float(g["full_coverage_accuracy"].mean()) for name, g in by.items()}
    res = {
        "systems_fixed": fixed,
        "primary_ltt_coverage_T_vs_AniFA": primary,
        "secondary": sec,
        "certificates": _cert_summary(certs),
        "full_coverage_acc_mean": full,
        "full_coverage_interval_T": interval(by["T*"]["full_coverage_accuracy"]),
        "check_95_full_coverage": {
            "T_mean": 100 * full["T*"],
            "reached_95_point_estimate": 100 * full["T*"] >= 95.0,
            "leakage_alarm": any(100 * v >= 95.0 for v in full.values()),
        },
    }
    (x95b() / "smidsB_confirmatory.json").write_text(json.dumps(res, indent=1, default=float))
    return res
