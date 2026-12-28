"""Held-out early-stopping splits of the saved GPU runs, and members refitted without them
(``docs/method/12_experiments_95b.md``; audit ``11_audit_95.md``, C1 and B1-B3).

Every fine-tuning fold of ``gpu_baselines._finetune`` (and so of ``gpu92``) early-stops on a
stratified 15% split of its training fold, drawn as
``train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=10 r + k)``. The saved
instrumentation records ``tr`` (``is_train``) and the 8-view softmax of every image, so the
split, and the networks' predictions on it, can be recovered exactly:

* ``tr`` is the pinned (hash-checked) training fold, purged as the run's meta says;
* scikit-learn's stratified shuffle split uses NumPy's legacy ``RandomState``; the Kaggle runs
  asserted scikit-learn 1.9.1, and so does this module.

**The split chose the stopping epoch** (lowest NLL on it), so predictions on it are slightly
optimistic. Anything fitted or certified on it is labelled *approximate*.

**Twins.** Held-out images with a near-duplicate (or pixel-identical) partner in their fold's
85% fit part are dropped from every use as calibration data (``val_clean``).

**Members fitted on the whole training fold** (AniFA, Kılıç's PCA-SVM stage) are refitted on
the 85% fit part (``refit_anifa``, ``refit_kilic_svm``), so that their outputs on the
held-out split are out of sample, and the calibrated predictor is the deployed one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.method.classify import fit_predict, kilic_lite
from spermtriage.method.experiment import METHODS, load_inputs
from spermtriage.method.features import frames_and_shape
from spermtriage.method.folds import FoldMismatchError
from spermtriage.method.gscreen92 import svm_views
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.repro import git_commit

log = logging.getLogger(__name__)

ES_FRACTION = 0.15
SKLEARN_VERSION = "1.9.1"
INNER_K = {"hushem": 5, "smids": 3}
OUT_TAG = "x95b"


def heldout_dir() -> Path:
    return project_root() / "results" / "method" / "heldout"


def out_dir(dataset: str) -> Path:
    path = project_root() / "results" / "method" / OUT_TAG / dataset
    (path / "_parts").mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- the split
def es_split(tr: np.ndarray, y: np.ndarray, r: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit, held-out) exactly as ``gpu_baselines._finetune`` draws them."""
    fit, val = train_test_split(tr, test_size=ES_FRACTION, stratify=y[tr], random_state=r * 10 + k)
    return np.sort(fit), np.sort(val)


CAL_FRACTION = 0.25
CAL_SEED_BASE = 20251030


def calib_split(
    tr: np.ndarray,
    te: np.ndarray,
    y: np.ndarray,
    r: int,
    k: int,
    pairs: np.ndarray,
    fraction: float = CAL_FRACTION,
    seed_base: int = CAL_SEED_BASE,
) -> tuple[np.ndarray, np.ndarray]:
    """Session E (``12_experiments_95b.md`` §6): (fit part F, calibration split C).

    The training fold is purged of the test fold's near-duplicates; C is a stratified
    ``fraction`` of it; F is the rest with every near-duplicate of a C image removed, so no
    calibration image has a twin in any member's training data."""
    tr = purge_train(tr, te, pairs)
    rest, cal = train_test_split(
        tr, test_size=fraction, stratify=y[tr], random_state=seed_base + 10 * r + k
    )
    cal = np.sort(cal)
    return np.sort(purge_train(np.sort(rest), cal, pairs)), cal


def has_twin_in(held: np.ndarray, other: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Boolean mask over ``held``: the image has a near-duplicate partner in ``other``."""
    if len(pairs) == 0 or len(held) == 0 or len(other) == 0:
        return np.zeros(len(held), bool)
    other_set = np.zeros(int(max(pairs.max(), held.max(), other.max())) + 1, bool)
    other_set[other] = True
    partner_in_other = np.zeros_like(other_set)
    a, b = pairs[:, 0], pairs[:, 1]
    partner_in_other[a[other_set[b]]] = True
    partner_in_other[b[other_set[a]]] = True
    return partner_in_other[held]


@dataclass
class Heldout:
    repeat: int
    fold: int
    tr: np.ndarray  # the run's (purged) training fold
    te: np.ndarray
    fit: np.ndarray  # 85%: what the network's gradients saw
    val: np.ndarray  # 15%: the early-stopping split
    val_clean: np.ndarray  # val without images that have a twin in ``fit``


def _parts(tag: str, dataset: str, member: str) -> dict[tuple[int, int], Path]:
    folder = project_root() / "results" / "method" / tag / dataset / "_parts"
    out = {}
    for path in sorted(folder.glob(f"{member}__r*f*__views.npz")):
        m = re.search(r"__r(\d+)f(\d+)__views", path.name)
        assert m is not None
        out[(int(m.group(1)), int(m.group(2)))] = path
    return out


def derive(tag: str, dataset: str, members: tuple[str, ...] | None = None) -> list[Heldout]:
    """Re-derive every fold's early-stopping split of a saved ``gpu92`` run. All members of the
    run must agree on ``tr`` and ``te``, and must have run with scikit-learn 1.9.1."""
    if sklearn.__version__ != SKLEARN_VERSION:
        raise RuntimeError(f"scikit-learn {SKLEARN_VERSION} is required to re-derive the split")
    root = project_root() / "results" / "method" / tag / dataset
    members = members or tuple(
        m for m in ("kilic_full", "ilhan_serbes") if (root / f"{m}__meta.json").exists()
    )
    for m in members:
        meta = json.loads((root / f"{m}__meta.json").read_text())
        if meta["versions"]["sklearn"] != SKLEARN_VERSION:
            raise RuntimeError(f"{tag}/{m} ran with scikit-learn {meta['versions']['sklearn']}")
    y = load_manifest(dataset)["label_idx"].to_numpy()
    pairs = near_duplicate_pairs(dataset)
    parts = {m: _parts(tag, dataset, m) for m in members}
    keys = sorted(set.intersection(*(set(p) for p in parts.values())))
    if not keys or any(set(p) != set(keys) for p in parts.values()):
        raise FoldMismatchError(f"{tag}/{dataset}: members do not cover the same folds")
    out = []
    for r, k in keys:
        z = [np.load(parts[m][(r, k)]) for m in members]
        tr, te = np.flatnonzero(z[0]["is_train"]), np.sort(z[0]["test_index"])
        for zz in z[1:]:
            assert np.array_equal(np.flatnonzero(zz["is_train"]), tr), "members differ in tr"
            assert np.array_equal(np.sort(zz["test_index"]), te), "members differ in te"
        assert not np.intersect1d(tr, te).size
        fit, val = es_split(tr, y, r, k)
        out.append(Heldout(r, k, tr, te, fit, val, val[~has_twin_in(val, fit, pairs)]))
    return out


def split_table(dataset: str, splits: list[Heldout]) -> pd.DataFrame:
    """image_id, repeat, fold, role in {fit, val, val_twin}; test images are not listed (the
    fold pin covers them)."""
    ids = load_manifest(dataset)["image_id"].to_numpy()
    rows = []
    for s in splits:
        twin = np.setdiff1d(s.val, s.val_clean)
        for role, idx in (("fit", s.fit), ("val", s.val_clean), ("val_twin", twin)):
            rows.append(
                pd.DataFrame(
                    {"image_id": ids[idx], "repeat": s.repeat, "fold": s.fold, "role": role}
                )
            )
    t = pd.concat(rows, ignore_index=True)
    return t.sort_values(["repeat", "fold", "role", "image_id"]).reset_index(drop=True)


def _hash(table: pd.DataFrame) -> str:
    return hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()


def pin(tag: str, dataset: str) -> str:
    """Write the split table and its SHA-256 (``results/method/heldout``); never overwrite a
    different assignment."""
    table = split_table(dataset, derive(tag, dataset))
    h = _hash(table)
    hashes_path = heldout_dir() / "HASHES.json"
    hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    key = f"{dataset}/{tag}"
    if key in hashes and hashes[key] != h:
        raise FoldMismatchError(f"{key} is already pinned with a different assignment")
    heldout_dir().mkdir(parents=True, exist_ok=True)
    table.to_csv(heldout_dir() / f"{dataset}__{tag}.csv", index=False)
    hashes[key] = h
    hashes_path.write_text(json.dumps(dict(sorted(hashes.items())), indent=1))
    return h


def load(tag: str, dataset: str) -> list[Heldout]:
    """The re-derived splits, checked against the pinned table's hash."""
    splits = derive(tag, dataset)
    hashes = json.loads((heldout_dir() / "HASHES.json").read_text())
    if _hash(split_table(dataset, splits)) != hashes.get(f"{dataset}/{tag}"):
        raise FoldMismatchError(f"{dataset}/{tag}: re-derived split does not match its pin")
    return splits


def split_check(tag: str, dataset: str, control_offset: int = 777) -> pd.DataFrame:
    """The statistical check of the re-derivation: each network's accuracy (plain view) on its
    85% fit part, on the re-derived 15% split, and on a split drawn with a wrong seed. A right
    derivation shows held-out < fit; a wrong one would show held-out ≈ fit."""
    y = load_manifest(dataset)["label_idx"].to_numpy()
    rows = []
    for s in derive(tag, dataset):
        nets: dict[str, np.ndarray] = {}
        for member, keys in (
            ("kilic_full", ("cnn_view_proba",)),
            ("ilhan_serbes", ("vgg16_view_proba", "googlenet_view_proba")),
        ):
            path = _parts(tag, dataset, member).get((s.repeat, s.fold))
            if path is not None:
                z = np.load(path)
                nets |= {f"{member}:{key}": z[key][:, 0] for key in keys}
        _, wrong = train_test_split(
            s.tr,
            test_size=ES_FRACTION,
            stratify=y[s.tr],
            random_state=s.repeat * 10 + s.fold + control_offset,
        )
        for net, p in nets.items():
            ok = p.argmax(1) == y
            rows.append(
                {
                    "repeat": s.repeat,
                    "fold": s.fold,
                    "network": net,
                    "acc_fit": float(ok[s.fit].mean()),
                    "acc_heldout": float(ok[s.val].mean()),
                    "acc_wrong_seed_control": float(ok[wrong].mean()),
                    "n_heldout": len(s.val),
                    "n_heldout_clean": len(s.val_clean),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- refits
def _rows(
    ids: np.ndarray, y: np.ndarray, idx: np.ndarray, role: str, proba: np.ndarray, r: int, k: int
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ids[idx],
            "repeat": r,
            "fold": k,
            "role": role,
            "label_idx": y[idx],
            "pred": proba.argmax(1),
            **{f"prob_{c}": proba[:, c] for c in range(proba.shape[1])},
        }
    )


def refit_anifa(tag: str, dataset: str, anifa_method: str = "anifa") -> Path:
    """AniFA (v1 configuration, nested selection inside the fit part) fitted on each fold's
    85% fit part; predictions for its held-out split (all of it, twins flagged by role) and its
    test fold. Checkpointed per fold."""
    splits = load(tag, dataset)
    inp = load_inputs(dataset, "dinov2_vits14", need_d4=False)
    ids = load_manifest(dataset)["image_id"].to_numpy()
    out = out_dir(dataset)
    parts = out / "_parts" / f"{tag}__{anifa_method}85"
    parts.mkdir(parents=True, exist_ok=True)
    frames = []
    for s in splits:
        part = parts / f"r{s.repeat}f{s.fold}.csv"
        if not part.exists():
            target = np.concatenate([s.val, s.te])
            res = fit_predict(
                METHODS[anifa_method](),
                inp,
                s.fit,
                target,
                INNER_K[dataset],
                seed=s.repeat * 10 + s.fold,
            )
            pv, pt = res.proba[: len(s.val)], res.proba[len(s.val) :]
            twin = ~np.isin(s.val, s.val_clean)
            df = pd.concat(
                [
                    _rows(ids, inp.y, s.val[~twin], "val", pv[~twin], s.repeat, s.fold),
                    _rows(ids, inp.y, s.val[twin], "val_twin", pv[twin], s.repeat, s.fold),
                    _rows(ids, inp.y, s.te, "test", pt, s.repeat, s.fold),
                ]
            )
            tmp = part.with_suffix(".tmp")
            df.to_csv(tmp, index=False, float_format="%.6f")
            tmp.replace(part)
            log.info("anifa85 %s %s r%d f%d", tag, dataset, s.repeat, s.fold)
        frames.append(pd.read_csv(part))
    path = out / f"{tag}__{anifa_method}85__predictions.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.6f")
    (out / f"{tag}__{anifa_method}85__meta.json").write_text(
        json.dumps(
            {
                "source_tag": tag,
                "method": anifa_method,
                "fitted_on": "85% fit part of each fold (early-stopping split held out)",
                "inner_k": INNER_K[dataset],
                "heldout_sha256": json.loads((heldout_dir() / "HASHES.json").read_text())[
                    f"{dataset}/{tag}"
                ],
                "code_commit": git_commit(project_root()),
            },
            indent=1,
        )
    )
    return path


def refit_kilic_svm(tag: str, dataset: str) -> Path:
    """Kılıç's PCA-SVM stage (unchanged: ``kilic_lite("cbam_gap")``, inner 5-fold, seed
    10 r + k) refitted on the saved GAP features of each fold's 85% fit part; 8-view
    probabilities for its held-out split and test fold (mean over views and view 0 saved)."""
    splits = load(tag, dataset)
    y = load_manifest(dataset)["label_idx"].to_numpy()
    ids = load_manifest(dataset)["image_id"].to_numpy()
    _, shape = frames_and_shape(dataset)
    parts_in = _parts(tag, dataset, "kilic_full")
    out = out_dir(dataset)
    parts = out / "_parts" / f"{tag}__kilicsvm85"
    parts.mkdir(parents=True, exist_ok=True)
    frames = []
    for s in splits:
        part = parts / f"r{s.repeat}f{s.fold}.csv"
        if not part.exists():
            gap = np.load(parts_in[(s.repeat, s.fold)])["gap_views"]
            target = np.concatenate([s.val, s.te])
            views, _ = svm_views(
                kilic_lite("cbam_gap"), gap, shape, y, s.fit, target, s.repeat * 10 + s.fold, 5
            )
            twin = ~np.isin(s.val, s.val_clean)
            role = np.r_[np.where(twin, "val_twin", "val"), np.full(len(s.te), "test")]
            frames_fold = []
            for kind, p in (("8view", views.mean(1)), ("plain", views[:, 0])):
                df = pd.concat(
                    [
                        _rows(ids, y, target[role == r_], r_, p[role == r_], s.repeat, s.fold)
                        for r_ in ("val", "val_twin", "test")
                    ]
                ).assign(views=kind)
                frames_fold.append(df)
            tmp = part.with_suffix(".tmp")
            pd.concat(frames_fold).to_csv(tmp, index=False, float_format="%.6f")
            tmp.replace(part)
            log.info("kilicsvm85 %s %s r%d f%d", tag, dataset, s.repeat, s.fold)
        frames.append(pd.read_csv(part))
    path = out / f"{tag}__kilicsvm85__predictions.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.6f")
    return path
