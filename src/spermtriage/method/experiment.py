"""Protocol for the AniFA study: group-aware repeated 5-fold CV, nested selection, logging.

* Outer splits: ``StratifiedGroupKFold`` (5 folds) repeated with 5 seeds; groups are
  perceptual-hash (identical dHash) clusters, so near-duplicates never straddle folds.
* Every method (AniFA, its ablations and the re-implemented baselines) runs through the same
  harness on the same folds, so per-image predictions are paired.
* ``inner_only=True`` reports inner-CV scores without touching any outer test fold; this is
  the only mode used while iterating on the method. Outer scores are computed once per
  frozen version, and each call is appended to ``EXPERIMENTS.md``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.method.classify import (
    Inputs,
    Learner,
    cl_pruned,
    concat_svm,
    concat_svm_tuned,
    deep_lr,
    fit_predict,
    kilic_lite,
    shape2_lr,
    shape2_svm,
    shape_svm,
    view_pooled_lr,
)
from spermtriage.method.features import extended_shape, frames_and_shape, view_features
from spermtriage.method.folds import is_pinned, load_splits, seeds_name
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.repro import git_commit

log = logging.getLogger(__name__)

SPLIT_SEED = 20251005
FRESH_SEED = 20251010  # confirmation seeds 20251010-20251014, never used for selection
N_FOLDS = 5
VITB, VITL = "canon@dinov2_vitb14", "canon@dinov2_vitl14"
MASKED = "canon@dinov2_vits14+mask"

METHODS: dict[str, Callable[[], list[Learner]]] = {
    # Proposed method.
    "anifa": lambda: [deep_lr("canon"), shape_svm()],
    # Ablations (one component removed or replaced at a time).
    "anifa_hard_frame": lambda: [deep_lr("canon", betas=[math.inf]), shape_svm()],
    "anifa_uniform_frame": lambda: [deep_lr("canon", betas=[0.0]), shape_svm()],
    "anifa_single_view": lambda: [deep_lr("canon_single"), shape_svm()],
    "anifa_no_shape": lambda: [deep_lr("canon")],
    "anifa_unanchored_d4": lambda: [deep_lr("d4"), shape_svm()],
    "shape_only": lambda: [shape_svm()],
    # Re-implemented baselines on the same folds.
    "frozen_raw_lr": lambda: [deep_lr("raw")],
    "kilic_lite": lambda: [kilic_lite()],
    # 95% push (docs/method/06_experiments_95.md). H2: extended shape mathematics.
    "anifa_shape2": lambda: [deep_lr("canon"), shape2_svm()],
    "anifa_plus_shape2lr": lambda: [deep_lr("canon"), shape_svm(), shape2_lr()],
    "shape2_only": lambda: [shape2_svm()],
    # H1: larger frozen self-supervised backbones inside AniFA.
    "anifa_vitb": lambda: [deep_lr(VITB), shape_svm()],
    "anifa_vitl": lambda: [deep_lr(VITL), shape_svm()],
    # H3: several frozen backbones stacked with the shape SVM.
    "stack_sbl": lambda: [deep_lr("canon"), deep_lr(VITB), deep_lr(VITL), shape_svm()],
    "stack_bl": lambda: [deep_lr(VITB), deep_lr(VITL), shape_svm()],
    # H10: per-view classifier, log-probabilities averaged over the frame (ViT-S).
    "anifa_viewpool": lambda: [view_pooled_lr("canon"), shape_svm()],
    # H11: one RBF-SVM on deep PCA + shape (ViT-S), alone and stacked with AniFA's members.
    "concat_svm": lambda: [concat_svm("canon")],
    "anifa_plus_concat": lambda: [deep_lr("canon"), shape_svm(), concat_svm("canon")],
    # H11b: the joint SVM on the larger backbones' frame-averaged features.
    "concat_svm_vitb": lambda: [concat_svm(VITB)],
    "concat_svm_vitl": lambda: [concat_svm(VITL)],
    # SMIDS screen. H7: confident-learning pruning inside every training fit; H5: views of
    # the head with the background masked out (ViT-S).
    "concat_svm_cl": lambda: [cl_pruned(concat_svm("canon"))],
    "concat_svm_mask": lambda: [concat_svm(MASKED)],
    # H11c: shape-block kernel weight and bandwidth multiplier in the nested grid.
    "concat_svm_tuned": lambda: [concat_svm_tuned("canon")],
    # Ablations of H11 (run on outer repeat 0 once the winner is fixed; not used to select).
    "concat_no_shape": lambda: [concat_svm("canon", with_shape=False)],
    "concat_single_view": lambda: [concat_svm("canon_single")],
    "concat_unanchored_d4": lambda: [concat_svm("d4")],
    "concat_raw": lambda: [concat_svm("raw")],
}


def requirements(methods: list[str]) -> tuple[bool, list[str], bool]:
    """(needs D4 views, extra backbones' canonical views, needs extended shape)."""
    learners = [learner for name in methods for learner in METHODS[name]()]
    extra = sorted({lr.name.split("canon@", 1)[1] for lr in learners if "canon@" in lr.name})
    return (
        any("d4" in m for m in methods),
        extra,
        any(lr.name.startswith("shape2") for lr in learners),
    )


def outer_splits(
    dataset: str, repeats: int, seed: int = SPLIT_SEED
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    name = seeds_name(seed)
    if is_pinned(dataset, name):  # committed folds win over re-running the splitter
        return load_splits(dataset, name, repeats)
    m = load_manifest(dataset)
    y = m["label_idx"].to_numpy()
    groups = pd.factorize(m["dhash"])[0]
    out = []
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            assert not set(groups[tr]) & set(groups[te])
            out.append((r, k, tr, te))
    return out


def load_inputs(
    dataset: str,
    backbone: str,
    need_d4: bool,
    extra_backbones: tuple[str, ...] | list[str] = (),
    need_shape2: bool = False,
) -> Inputs:
    m = load_manifest(dataset)
    frames, shape = frames_and_shape(dataset)
    cache = project_root() / "results" / "cache" / "features"
    raw = np.load(cache / f"{dataset}__{backbone}__224.npy")
    res = np.load(cache / f"{dataset}__resnet50__224.npy")
    assert len(raw) == len(m) == len(res)
    extra = {"resnet50_raw": res}
    for bk in extra_backbones:
        base, masked = bk.removesuffix("+mask"), bk.endswith("+mask")
        extra[f"canon@{bk}"] = view_features(dataset, base, True, frames, masked=masked)
    if need_shape2:
        extra["shape2"] = extended_shape(dataset)
    return Inputs(
        y=m["label_idx"].to_numpy(),
        anisotropy=frames["anisotropy"].to_numpy(),
        canon=view_features(dataset, backbone, True, frames),
        d4=view_features(dataset, backbone, False, frames) if need_d4 else None,
        raw=raw,
        shape=shape,
        extra=extra,
    )


def stratified_subsample(idx: np.ndarray, y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    if frac >= 1.0:
        return idx
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[idx]):
        members = idx[y[idx] == c]
        n = max(2, round(frac * len(members)))
        keep.append(rng.choice(members, n, replace=False))
    return np.sort(np.concatenate(keep))


def run(
    dataset: str,
    methods: list[str],
    tag: str,
    backbone: str = "dinov2_vits14",
    repeats: int = 5,
    train_fraction: float = 1.0,
    inner_only: bool = False,
    inner_k: int = 5,
    purge: bool = False,
    split_seed: int = SPLIT_SEED,
) -> Path:
    """``purge`` drops near-duplicates of each fold's test images from its training fold
    (``leakage.py``); ``split_seed`` = ``FRESH_SEED`` gives the untouched confirmation folds."""
    need_d4, extra_backbones, need_shape2 = requirements(methods)
    inp = load_inputs(dataset, backbone, need_d4, extra_backbones, need_shape2)
    manifest = load_manifest(dataset)
    out_dir = project_root() / "results" / "method" / tag / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = outer_splits(dataset, repeats, split_seed)
    pairs = near_duplicate_pairs(dataset) if purge else np.zeros((0, 2), dtype=np.int64)
    commit = git_commit(project_root())
    for name in methods:
        suffix = f"__frac{train_fraction:g}" if train_fraction < 1 else ""
        mode = "inner" if inner_only else "outer"
        done = out_dir / f"{name}{suffix}__{mode}_meta.json"
        if done.exists():  # resumable: a completed method run is never repeated
            prev = json.loads(done.read_text())
            wanted = {
                "purge_near_duplicates": purge,
                "split_seed": split_seed,
                "repeats": repeats,
                "backbone": backbone,
            }
            clash = {k: (prev.get(k), v) for k, v in wanted.items() if prev.get(k, v) != v}
            if clash:  # never skip, and never overwrite, a run made with other settings
                raise ValueError(f"{done} was made with other settings {clash}; use a new tag")
            log.info("skip (complete): %s", done)
            continue
        rows: list[dict] = []
        meta: list[dict] = []
        # Finished folds are checkpointed, so a crash costs one fold, not the whole run.
        parts = out_dir / "_parts" / f"{name}{suffix}__{mode}__seed{split_seed}__purge{int(purge)}"
        parts.mkdir(parents=True, exist_ok=True)
        for r, k, tr, te in splits:
            part = parts / f"r{r}f{k}.json"
            if part.exists():
                saved = json.loads(part.read_text())
                rows += saved["rows"]
                meta.append(saved["meta"])
                continue
            t_fold = time.time()
            n_before = len(tr)
            tr = purge_train(tr, te, pairs)
            n_purged = n_before - len(tr)
            tr = stratified_subsample(tr, inp.y, train_fraction, SPLIT_SEED + 100 * r + k)
            fold_rows = []
            if inner_only:
                res = fit_predict(METHODS[name](), inp, tr, te[:1], inner_k, seed=r * 10 + k)
            else:
                res = fit_predict(METHODS[name](), inp, tr, te, inner_k, seed=r * 10 + k)
                for i, idx in enumerate(te):
                    fold_rows.append(
                        {
                            "image_id": manifest["image_id"].iloc[idx],
                            "repeat": r,
                            "fold": k,
                            "label_idx": int(inp.y[idx]),
                            "pred": int(res.proba[i].argmax()),
                            **{f"prob_{c}": float(p) for c, p in enumerate(res.proba[i])},
                        }
                    )
            fold_meta = {
                "repeat": r,
                "fold": k,
                "n_train": len(tr),
                "n_purged": n_purged,
                "selected": res.selected,
                "inner_logloss": res.inner_logloss,
                "inner_acc": res.inner_acc,
                "seconds": round(time.time() - t_fold, 1),
            }
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps({"meta": fold_meta, "rows": fold_rows}))
            tmp.replace(part)
            rows += fold_rows
            meta.append(fold_meta)
            log.info("%s %s r%d f%d inner %s", dataset, name, r, k, res.inner_acc)
        if rows:
            pd.DataFrame(rows).to_csv(
                out_dir / f"{name}{suffix}__predictions.csv", index=False, float_format="%.6f"
            )
        (out_dir / f"{name}{suffix}__{mode}_meta.json").write_text(
            json.dumps(
                {
                    "method": name,
                    "dataset": dataset,
                    "backbone": backbone,
                    "repeats": repeats,
                    "train_fraction": train_fraction,
                    "mode": mode,
                    "purge_near_duplicates": purge,
                    "split_seed": split_seed,
                    "code_commit": commit,
                    "seconds": round(sum(f["seconds"] for f in meta), 1),
                    "folds": meta,
                },
                indent=1,
                default=str,
            )
        )
        label = name + (" [purged]" if purge else "")
        label += f" [seed {split_seed}]" if split_seed != SPLIT_SEED else ""
        _log_experiment(tag, dataset, label, mode, train_fraction, commit, meta, rows)
    return out_dir


def _log_experiment(
    tag: str,
    dataset: str,
    name: str,
    mode: str,
    frac: float,
    commit: str,
    meta: list[dict],
    rows: list[dict],
) -> None:
    inner = [f["inner_acc"].get("stack", next(iter(f["inner_acc"].values()))) for f in meta]
    line = (
        f"| {datetime.now(UTC).strftime('%Y-%m-%d %H:%M')} | {tag} | {dataset} | {name} | {mode} "
        f"| {frac:g} | {commit[:7]} "
        f"| inner acc {100 * np.mean(inner):.1f} ± {100 * np.std(inner, ddof=1):.1f}"
    )
    if rows:
        df = pd.DataFrame(rows)
        acc = df.assign(ok=df["pred"] == df["label_idx"]).groupby(["repeat", "fold"])["ok"].mean()
        line += (
            f"; OUTER acc {100 * acc.mean():.1f} ± {100 * acc.std(ddof=1):.1f} (n folds {len(acc)})"
        )
    path = project_root() / "EXPERIMENTS.md"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + " |\n")
