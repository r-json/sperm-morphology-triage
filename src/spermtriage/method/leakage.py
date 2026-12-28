"""Near-duplicate images and the training-fold purge (docs/method/06_experiments_95.md §0.1).

Identical dHash clusters are already kept on one side of every split (``outer_splits``
groups). Re-cropped or re-encoded copies of the same cell are not identical, so they can
straddle train/test. They are found with three independent signals:

* dHash Hamming distance ≤ ``HAMMING`` (64-bit difference hash),
* cosine similarity ≥ ``COSINE`` of frozen DINOv2 ViT-S/14 features of the raw image, or
* cosine similarity ≥ ``CANON_COSINE`` of the mean canonical-view features, which also
  catches the same cell photographed again after it rotated or the focus changed (the three
  HuSHeM pairs; see the experiment log, entry E0).

The purge removes, from each outer *training* fold, every image that is a near-duplicate of
an image in that fold's *test* set. Test folds, seeds and labels are never changed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest

HAMMING = 6
COSINE = 0.97
CANON_COSINE = 0.975


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x.astype(np.uint64)).astype(np.int64)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def pairs_from_signals(
    dhash: np.ndarray,
    feats: np.ndarray,
    canon: np.ndarray | None = None,
    hamming: int = HAMMING,
    cosine: float = COSINE,
    canon_cosine: float = CANON_COSINE,
) -> np.ndarray:
    """``P x 2`` row-index pairs (i < j) that are near-duplicates by any signal.
    Pairs with identical hashes are included; the split grouping already handles them."""
    f = _unit(feats)
    g = _unit(canon) if canon is not None else None
    h = dhash.astype(np.uint64)
    n = len(h)
    out: list[tuple[int, int]] = []
    for i in range(n - 1):
        hit = _popcount64(np.bitwise_xor(h[i + 1 :], h[i])) <= hamming
        hit |= f[i + 1 :] @ f[i] >= cosine
        if g is not None:
            hit |= g[i + 1 :] @ g[i] >= canon_cosine
        out.extend((i, int(j)) for j in np.flatnonzero(hit) + i + 1)
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def frozen_pairs_path(dataset: str) -> Path:
    return project_root() / "results" / "method" / "x95" / dataset / "near_duplicate_pairs.csv"


def compute_pairs(dataset: str) -> np.ndarray:
    m = load_manifest(dataset)
    root = project_root() / "results" / "cache"
    feats = np.load(root / "features" / f"{dataset}__dinov2_vits14__224.npy")
    canon = np.load(root / "method" / f"{dataset}__dinov2_vits14__canon.npy").mean(axis=1)
    dhash = np.array([int(x, 16) for x in m["dhash"]], dtype=np.uint64)
    return pairs_from_signals(dhash, feats, canon)


def freeze_pairs(dataset: str) -> Path:
    """Write the pair list (image ids) once, so every later run - including GPU runs on
    another machine without the feature caches - purges exactly the same images."""
    path = frozen_pairs_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs_table(dataset, compute_pairs(dataset)).to_csv(path, index=False)
    return path


def near_duplicate_pairs(dataset: str) -> np.ndarray:
    """Row-index pairs from the frozen list if it exists, else computed from the caches."""
    path = frozen_pairs_path(dataset)
    if not path.exists():
        return compute_pairs(dataset)
    ids = load_manifest(dataset)["image_id"]
    row = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
    df = pd.read_csv(path)
    return np.stack([row[df["a"]].to_numpy(), row[df["b"]].to_numpy()], axis=1).astype(np.int64)


def purge_train(train_idx: np.ndarray, test_idx: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """``train_idx`` without the near-duplicate partners of any test image."""
    if len(pairs) == 0:
        return train_idx
    in_test = np.zeros(int(max(pairs.max(), train_idx.max(), test_idx.max())) + 1, bool)
    in_test[test_idx] = True
    partners = np.concatenate([pairs[in_test[pairs[:, 0]], 1], pairs[in_test[pairs[:, 1]], 0]])
    return train_idx[~np.isin(train_idx, partners)]


def pairs_table(dataset: str, pairs: np.ndarray) -> pd.DataFrame:
    m = load_manifest(dataset)
    return pd.DataFrame(
        {
            "a": m["image_id"].to_numpy()[pairs[:, 0]],
            "b": m["image_id"].to_numpy()[pairs[:, 1]],
            "label_a": m["label"].to_numpy()[pairs[:, 0]],
            "label_b": m["label"].to_numpy()[pairs[:, 1]],
        }
    )
