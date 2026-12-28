"""Pinned outer folds: committed CSVs instead of re-running the splitter on each machine.

The Kaggle runs regenerated *different* partitions from the same seeds (a library version
difference; ``docs/method/08_experiments_92.md`` §1.2). From now on every run reads its folds
from ``results/method/folds/<dataset>__<name>.csv`` (columns image_id, repeat, fold). It also
checks a SHA-256 of the assignment it actually derived against ``HASHES.json`` and stops if
they differ.

Names:

* ``seeds20251005-20251009``: the original partition (AniFA v1, x95).
* ``seeds20251010-20251014``: the x95 confirmation set (spent).
* ``seeds20251020-20251024``: confirmation set A (F1 only).
* ``seeds20251030-20251034``: confirmation set B (reserved).
* ``kaggle-v1``: the partition the Kaggle environment produced from the original seeds,
  reconstructed from the delivered predictions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest

Split = tuple[int, int, np.ndarray, np.ndarray]


class FoldMismatchError(RuntimeError):
    """The derived fold assignment does not match the committed hash."""


def folds_dir() -> Path:
    return project_root() / "results" / "method" / "folds"


def seeds_name(seed: int, repeats: int = 5) -> str:
    return f"seeds{seed}-{seed + repeats - 1}"


def folds_path(dataset: str, name: str) -> Path:
    return folds_dir() / f"{dataset}__{name}.csv"


def canonical(table: pd.DataFrame) -> pd.DataFrame:
    t = table[["image_id", "repeat", "fold"]].astype({"repeat": int, "fold": int})
    return t.sort_values(["repeat", "fold", "image_id"]).reset_index(drop=True)


def fold_hash(table: pd.DataFrame) -> str:
    return hashlib.sha256(canonical(table).to_csv(index=False).encode()).hexdigest()


def table_from_splits(dataset: str, splits: list[Split]) -> pd.DataFrame:
    ids = load_manifest(dataset)["image_id"].to_numpy()
    rows = [pd.DataFrame({"image_id": ids[te], "repeat": r, "fold": k}) for r, k, _tr, te in splits]
    return canonical(pd.concat(rows, ignore_index=True))


def _hashes() -> dict[str, str]:
    path = folds_dir() / "HASHES.json"
    return json.loads(path.read_text()) if path.exists() else {}


def write_folds(dataset: str, name: str, table: pd.DataFrame) -> str:
    """Write the CSV and record its hash; refuses to overwrite a different assignment."""
    table = canonical(table)
    h = fold_hash(table)
    hashes = _hashes()
    key = f"{dataset}/{name}"
    if key in hashes and hashes[key] != h:
        raise FoldMismatchError(f"{key} is already pinned with a different assignment")
    folds_dir().mkdir(parents=True, exist_ok=True)
    table.to_csv(folds_path(dataset, name), index=False)
    hashes[key] = h
    (folds_dir() / "HASHES.json").write_text(json.dumps(dict(sorted(hashes.items())), indent=1))
    return h


def load_splits(dataset: str, name: str, repeats: int | None = None) -> list[Split]:
    """Splits from the pinned CSV. Every manifest image must be in exactly one test fold per
    repeat, and the assignment re-derived from the index sets must hash to the committed
    value; otherwise ``FoldMismatchError``."""
    table = pd.read_csv(folds_path(dataset, name))
    manifest = load_manifest(dataset)
    row = pd.Series(np.arange(len(manifest)), index=manifest["image_id"].to_numpy())
    missing = set(table["image_id"]) - set(row.index)
    if missing:
        raise FoldMismatchError(f"{len(missing)} fold-table images are not in the manifest")
    splits: list[Split] = []
    for r in sorted(table["repeat"].unique()):
        t = table[table["repeat"] == r]
        if len(t) != len(manifest) or t["image_id"].duplicated().any():
            raise FoldMismatchError(f"repeat {r} does not cover the manifest exactly once")
        for k in sorted(t["fold"].unique()):
            te = np.sort(row[t.loc[t["fold"] == k, "image_id"]].to_numpy())
            tr = np.setdiff1d(np.arange(len(manifest)), te)
            splits.append((int(r), int(k), tr, te))
    expected = _hashes().get(f"{dataset}/{name}")
    if expected is None or fold_hash(table_from_splits(dataset, splits)) != expected:
        raise FoldMismatchError(f"{dataset}/{name}: derived folds do not match HASHES.json")
    return [s for s in splits if repeats is None or s[0] < repeats]


def is_pinned(dataset: str, name: str) -> bool:
    return folds_path(dataset, name).exists()
