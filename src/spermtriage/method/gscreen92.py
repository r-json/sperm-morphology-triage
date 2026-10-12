"""The G-screen (pre-registered in ``docs/method/08_experiments_92.md``, section "G-screen"):
CPU candidates on Session A's instrumented runs. Exploratory: HuSHeM ``x92-origA``, a
partition that has already been analysed.

* G1: Kılıç + shape. Kılıç's PCA-SVM stage is refitted on [CBAM GAP of the plain view ‖
  AniFA's 39 shape descriptors]. It is selected by inner 5-fold log-loss on each purged
  training fold, with seed r·10+k, as Kılıç.
* G2: dihedral test-time averaging of both CNN members, from outputs saved in-run.
* G12 (primary): both. The fitted G1 model is applied to each view's GAP and the 8 outputs
  averaged; Ilhan & Serbes as in G2.

Every candidate keeps F1's equal-weight linear pool of AniFA, Kılıç and Ilhan & Serbes. Only
the CNN members change.

Training-image outputs are used only to fit the SVM head on training embeddings, as Kılıç's
DFE stage does. They are never used to fit fusion weights.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.stats import holm
from spermtriage.method.classify import (
    CappedPCA,
    Inputs,
    Learner,
    _platt_svc,
    fit_predict,
    kilic_lite,
)
from spermtriage.method.features import frames_and_shape
from spermtriage.method.folds import fold_hash
from spermtriage.method.fusion92 import compare, evaluate, linear_pool

N_VIEWS = 8
GRID: dict[str, list[Any]] = {"n_pca": [32, 64, 128], "C": [1.0, 10.0], "gamma": ["scale"]}
PROMOTE_PTS = 1.0  # promotion rule (fixed in the pre-registration)
PROMOTE_REPEATS = 4
CANDIDATES = ["G12 (primary)", "G1", "G2"]
# AniFA's run on each tag's folds (purged): x95 on AniFA's partition, its own run on set A.
ANIFA_TAG = {"x92-origA": "x95", "x92-confirmA": "x92-confirmA"}


# --------------------------------------------------------------------------- G1 learner
def kilic_shape_model(n_gap: int) -> Callable[[dict[str, Any], int], Any]:
    """GAP -> standardise -> PCA (as Kılıç-lite); shape -> standardise; RBF-SVM (Platt)."""

    def build(hp: dict[str, Any], seed: int) -> Any:
        cols = ColumnTransformer(
            [
                (
                    "gap",
                    make_pipeline(
                        StandardScaler(), CappedPCA(n_components=hp["n_pca"], random_state=seed)
                    ),
                    slice(0, n_gap),
                ),
                ("shape", StandardScaler(), slice(n_gap, None)),
            ]
        )
        return make_pipeline(cols, _platt_svc(hp))

    return build


def kilic_shape(n_gap: int) -> Learner:
    return Learner(
        "kilic_shape",
        dict(GRID),
        lambda inp, idx, hp: np.hstack([inp.extra["cbam_gap"][idx], inp.shape[idx]]),  # type: ignore[index]
        kilic_shape_model(n_gap),
    )


def svm_views(
    learner: Learner,
    gap_views: np.ndarray,
    shape: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    seed: int,
    inner_k: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select and fit ``learner`` on the plain view (view 0) of the training images; apply
    the fitted model to all 8 views of the test images (``len(te) x 8 x C``). Shape
    descriptors are rotation- and reflection-invariant, so every view shares them."""
    n, v, d = gap_views.shape
    gap_views = gap_views.astype(np.float32)
    inp = Inputs(y=y, anisotropy=np.zeros(n), shape=shape, extra={"cbam_gap": gap_views[:, 0]})
    stacked = Inputs(
        y=np.zeros(n * v, int),
        anisotropy=np.zeros(n * v),
        shape=np.repeat(shape, v, axis=0),
        extra={"cbam_gap": gap_views.reshape(n * v, d)},
    )
    rows = (te[:, None] * v + np.arange(v)).ravel()
    res = fit_predict([learner], inp, tr, rows, inner_k, seed=seed, test_inp=stacked)
    return res.proba.reshape(len(te), v, -1), res.selected[learner.name]


# --------------------------------------------------------------------------- data
def load_members(tag: str, dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray], str]:
    """AniFA (x95 purged) and the two CNN members of ``tag``, all on the same pinned folds,
    sorted by (repeat, fold, image_id)."""
    root = project_root() / "results" / "method"
    folds_name = json.loads((root / tag / dataset / "kilic_full__meta.json").read_text())["folds"]
    expected = json.loads((root / "folds" / "HASHES.json").read_text())[f"{dataset}/{folds_name}"]
    paths = {
        "anifa": root / ANIFA_TAG[tag] / dataset / "anifa__predictions.csv",
        "kilic_full": root / tag / dataset / "kilic_full__predictions.csv",
        "ilhan_serbes": root / tag / dataset / "ilhan_serbes__predictions.csv",
    }
    key = ["repeat", "fold", "image_id"]
    frames = {m: pd.read_csv(p).sort_values(key).reset_index(drop=True) for m, p in paths.items()}
    base = frames["anifa"]
    probs = {}
    for m, d in frames.items():
        assert fold_hash(d) == expected, f"{m} is not on the pinned folds {folds_name}"
        assert (d["image_id"] == base["image_id"]).all()
        assert (d["label_idx"] == base["label_idx"]).all()
        probs[m] = d.filter(like="prob_").to_numpy(dtype=float)
    return base[[*key, "label_idx"]], probs, folds_name


def fold_views(
    tag: str, dataset: str, keys: pd.DataFrame, probs: dict[str, np.ndarray]
) -> dict[tuple[int, int], dict[str, Any]]:
    """Per (repeat, fold): the rows of ``keys`` it covers, the manifest indices of its test
    and training images, and the saved instrumentation, re-ordered to ``keys``. Checks that the
    saved view-0 outputs reproduce the reported predictions."""
    parts = project_root() / "results" / "method" / tag / dataset / "_parts"
    ids = load_manifest(dataset)["image_id"].to_numpy()
    pos = {iid: i for i, iid in enumerate(ids)}
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for r, k in keys[["repeat", "fold"]].drop_duplicates().itertuples(index=False):
        rows = np.flatnonzero((keys["repeat"] == r) & (keys["fold"] == k))
        te = np.array([pos[i] for i in keys.loc[rows, "image_id"]])
        kz = np.load(parts / f"kilic_full__r{r}f{k}__views.npz")
        iz = np.load(parts / f"ilhan_serbes__r{r}f{k}__views.npz")
        assert set(kz["test_index"]) == set(te) == set(iz["test_index"])
        order = {int(t): j for j, t in enumerate(kz["test_index"])}
        perm = np.array([order[int(t)] for t in te])
        svm_v = kz["svm_view_proba_test"][perm].astype(float)
        assert np.allclose(svm_v[:, 0], probs["kilic_full"][rows], atol=1e-3)
        nets = [iz[f"{n}_view_proba"][te].astype(float) for n in ("vgg16", "googlenet")]
        plain = np.mean([p[:, 0] for p in nets], 0)
        assert np.allclose(plain, probs["ilhan_serbes"][rows], atol=1e-4)
        out[(int(r), int(k))] = {
            "rows": rows,
            "te": te,
            "tr": np.flatnonzero(kz["is_train"]),
            "gap_views": kz["gap_views"],
            "kilic_tta": svm_v.mean(1),
            "ilhan_tta": np.mean([p.mean(1) for p in nets], 0),
        }
    return out


# --------------------------------------------------------------------------- screen
def screen_probs(
    tag: str = "x92-origA", dataset: str = "hushem", inner_k: int = 5
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list]:
    """Per-image probabilities: (keys, members, fused candidates, fused ablations, per-fold
    selections)."""
    keys, probs, _ = load_members(tag, dataset)
    y_all = load_manifest(dataset)["label_idx"].to_numpy()
    _, shape = frames_and_shape(dataset)
    n_cls = probs["anifa"].shape[1]
    g1_views = np.zeros((len(keys), N_VIEWS, n_cls))
    refit = np.zeros((len(keys), n_cls))
    kilic_tta, ilhan_tta = np.zeros_like(refit), np.zeros_like(refit)
    sel = []
    for (r, k), f in fold_views(tag, dataset, keys, probs).items():
        seed = r * 10 + k
        g, hp = svm_views(
            kilic_shape(f["gap_views"].shape[-1]),
            f["gap_views"],
            shape,
            y_all,
            f["tr"],
            f["te"],
            seed,
            inner_k,
        )
        g1_views[f["rows"]] = g
        # Control: Kılıç's own stage refitted on the saved (float16) GAP, no shape.
        c, hp_c = svm_views(
            kilic_lite("cbam_gap"), f["gap_views"], shape, y_all, f["tr"], f["te"], seed, inner_k
        )
        refit[f["rows"]] = c[:, 0]
        kilic_tta[f["rows"]], ilhan_tta[f["rows"]] = f["kilic_tta"], f["ilhan_tta"]
        sel.append(
            {
                "repeat": r,
                "fold": k,
                **{f"g1_{a}": b for a, b in hp.items()},
                **{f"control_{a}": b for a, b in hp_c.items()},
            }
        )
    a, kf, il = probs["anifa"], probs["kilic_full"], probs["ilhan_serbes"]
    members = {
        "AniFA": a,
        "Kılıç full": kf,
        "Kılıç refit from saved GAP (control)": refit,
        "Kılıç + shape (G1 member)": g1_views[:, 0],
        "Kılıç, 8-view mean (G2 member)": kilic_tta,
        "Kılıç + shape, 8-view mean (G12 member)": g1_views.mean(1),
        "Ilhan & Serbes": il,
        "Ilhan & Serbes, 8-view mean (G2/G12 member)": ilhan_tta,
    }
    fused = {
        "F1 baseline": linear_pool([a, kf, il]),
        "G12 (primary)": linear_pool([a, g1_views.mean(1), ilhan_tta]),
        "G1": linear_pool([a, g1_views[:, 0], il]),
        "G2": linear_pool([a, kilic_tta, ilhan_tta]),
    }
    fused_ablations = {
        "G1 with the control refit as baseline Kılıç": linear_pool([a, refit, il]),
        "G2, Kılıç only": linear_pool([a, kilic_tta, il]),
        "G2, Ilhan & Serbes only": linear_pool([a, kf, ilhan_tta]),
    }
    return keys, members, fused, fused_ablations, sel


def screen(
    tag: str = "x92-origA", dataset: str = "hushem", inner_k: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Returns (accuracy table, pre-registered comparisons, per-fold selections, per-image
    probabilities)."""
    keys, members, fused, fused_ablations, sel = screen_probs(tag, dataset, inner_k)
    y_all = load_manifest(dataset)["label_idx"].to_numpy()
    y = keys["label_idx"].to_numpy()
    rows = []
    for group, d in (("member", members), ("fused", fused), ("fused ablation", fused_ablations)):
        for name, p in d.items():
            acc = evaluate(keys, p)
            rows.append(
                {
                    "group": group,
                    "system": name,
                    "acc_mean": 100 * acc.mean(),
                    "acc_sd": 100 * acc.std(ddof=1),
                    "errors_per_repeat": float((p.argmax(1) != y).sum() / keys["repeat"].nunique()),
                }
            )
    table = pd.DataFrame(rows)
    n = len(y_all)
    comps = []
    for cand in CANDIDATES:
        comps.append({"candidate": cand, **compare(keys, fused["F1 baseline"], fused[cand], n)})
    comp = pd.DataFrame(comps)
    comp["p_adjusted"] = comp["p"]
    secondary = comp["candidate"] != "G12 (primary)"
    comp.loc[secondary, "p_adjusted"] = holm(comp.loc[secondary, "p"].tolist())
    comp["promoted"] = (comp["diff_pts"] >= PROMOTE_PTS) & (
        comp["repeats_better"] >= PROMOTE_REPEATS
    )
    probs = {"keys": keys, **members, **fused, **fused_ablations}
    return table, comp, pd.DataFrame(sel), probs


def save(
    table: pd.DataFrame, comp: pd.DataFrame, sel: pd.DataFrame, out: Path, probs: dict
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "gscreen_table.csv", index=False, float_format="%.4f")
    comp.to_csv(out / "gscreen_comparisons.csv", index=False, float_format="%.6f")
    sel.to_csv(out / "gscreen_selected.csv", index=False)
    probs["keys"].to_csv(out / "gscreen_probs_keys.csv", index=False)
    names = [n for n in probs if n != "keys"]
    np.savez_compressed(
        out / "gscreen_probs.npz", names=np.array(names), probs=np.stack([probs[n] for n in names])
    )


def load_screen_probs(out: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-image probabilities saved by ``save`` (rows aligned to the keys CSV)."""
    z = np.load(out / "gscreen_probs.npz")
    probs = dict(zip(z["names"].tolist(), z["probs"], strict=True))
    return pd.read_csv(out / "gscreen_probs_keys.csv"), probs


# --------------------------------------------------------------------------- G2 on set A
def g2_check(tag: str = "x92-confirmA", dataset: str = "hushem") -> dict:
    """The pre-registered G2 check on set A (08 log, "G2 CHECK ON SET A"): G2 exactly as in
    the G-screen vs plain F1, corrected t-test on the 25 identical folds + exact McNemar per
    repeat. Writes ``results/method/x92/g2_setA/g2_check.json``."""
    from scipy import stats

    keys, probs, folds_name = load_members(tag, dataset)
    n_cls = probs["anifa"].shape[1]
    kilic_tta, ilhan_tta = np.zeros((len(keys), n_cls)), np.zeros((len(keys), n_cls))
    for f in fold_views(tag, dataset, keys, probs).values():
        kilic_tta[f["rows"]], ilhan_tta[f["rows"]] = f["kilic_tta"], f["ilhan_tta"]
    a, kf, il = probs["anifa"], probs["kilic_full"], probs["ilhan_serbes"]
    f1 = linear_pool([a, kf, il])
    g2 = linear_pool([a, kilic_tta, ilhan_tta])
    root = project_root() / "results" / "method"
    confirmed = json.loads((root / tag / dataset / "confirmatory_result.json").read_text())
    assert abs(100 * evaluate(keys, f1).mean() - confirmed["summary"]["F1"]["acc_mean"]) < 1e-9
    test = compare(keys, f1, g2, load_manifest(dataset).shape[0])
    acc = evaluate(keys, g2)
    s2 = float(acc.var(ddof=1))
    half = float(stats.t.ppf(0.975, len(acc) - 1) * np.sqrt((1 / len(acc) + 1 / 4) * s2))
    diff, p = float(test["diff_pts"]), float(test["p"])
    outcome = (
        "A: improvement shown"
        if diff > 0 and p < 0.05
        else "B: not shown"
        if diff > 0
        else "C: not reproduced"
    )
    y = keys["label_idx"].to_numpy()
    summary = {
        name: {
            "acc_mean": 100 * float(evaluate(keys, q).mean()),
            "acc_sd": 100 * float(evaluate(keys, q).std(ddof=1)),
            "errors_per_repeat": float((q.argmax(1) != y).sum() / keys["repeat"].nunique()),
        }
        for name, q in {
            "Kılıç full": kf,
            "Kılıç, 8-view mean": kilic_tta,
            "Ilhan & Serbes": il,
            "Ilhan & Serbes, 8-view mean": ilhan_tta,
            "F1 (plain)": f1,
            "G2": g2,
        }.items()
    }
    res = {
        "folds": folds_name,
        "summary": summary,
        "test_G2_vs_F1": test,
        "outcome": outcome,
        "g2_92": {
            "mean": 100 * float(acc.mean()),
            "ci95": [100 * (float(acc.mean()) - half), 100 * (float(acc.mean()) + half)],
            "at_least_92": bool(acc.mean() >= 0.92),
        },
    }
    out = root / "x92" / "g2_setA" / "g2_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    return res
