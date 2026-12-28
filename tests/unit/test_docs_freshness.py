"""Ensure README.md, REPRODUCE.md, and docs/results/index.md never drift from results files."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from spermtriage.config import project_root


def _load_sync_module():
    path = project_root() / "scripts" / "sync_pub_docs.py"
    spec = importlib.util.spec_from_file_location("sync_pub_docs", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_publication_docs_are_fresh() -> None:
    mod = _load_sync_module()
    stale: list[Path] = mod.sync_all(write=False)
    assert stale == [], (
        "Stale generated documentation files (run `python scripts/sync_pub_docs.py --write`): "
        + ", ".join(str(p) for p in stale)
    )


def test_experiment_registry_is_fresh() -> None:
    path = project_root() / "scripts" / "build_experiment_registry.py"
    spec = importlib.util.spec_from_file_location("build_experiment_registry", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.sync(write=False) is False, (
        "Stale docs/experiments/INDEX.md "
        "(run `python scripts/build_experiment_registry.py --write`)"
    )
