"""GPU sessions of the 92% push (``docs/method/08_experiments_92.md``), Kaggle-ready.

**The reported predictions are computed by the code of ``gpu_baselines.kilic_full`` /
``ilhan_serbes``, verbatim.** That is the code of the first Kaggle run: same seeding order,
TrainConfig, augmentation, early stopping, inner_k = 5 PCA-SVM stage and 224 px images.
Allowed changes only:

* **Pinned folds.** Read from the committed CSVs (``folds.load_splits``: hash-checked; a
  mismatch stops everything before any training).
* **Purge.** Training folds are purged of near-duplicates of their test images, using the
  committed frozen pair lists.
* **Instrumentation,** computed after the reported prediction, so it cannot change it. For
  every image, training and test alike:
  * the softmax of the 8 dihedral views (order: rot 0°, 90°, 180°, 270°, then the same after
    a horizontal flip);
  * the penultimate embeddings (Kılıç: CBAM GAP for all 8 views; Ilhan & Serbes: VGG16 and
    GoogLeNet pooled features of the plain view).

  Kılıç also gets its PCA-SVM probabilities for the 8 views of each test image. **Asserted:**
  view 0 equals the plain-view features, and view 0 of the 8-view SVM output equals the
  reported probabilities (a separate plain-view fit). Training-image outputs are
  **in-sample**: the fold model saw those images. They must not be used to fit fusion
  weights, temperatures or stackers.
* **Ilhan & Serbes stage 1** is cached once per source dataset in a shared directory, as
  whole-classifier state dicts (the first notebook's format). It is reused across tags; only
  backbone weights are loaded. Session B loads the first run's own stage-1 networks and
  refuses to train new ones.
* **Resumable** per fold, with a wall-clock deadline between folds.

Usage (Kaggle): ``python -m spermtriage.method.gpu92 session-a --hours 11``
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from torch import nn

from spermtriage.config import TrainConfig, load_dataset_spec, project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.data.torchdata import load_images
from spermtriage.method.classify import Inputs, fit_predict, kilic_lite
from spermtriage.method.folds import fold_hash, load_splits, table_from_splits
from spermtriage.method.gpu_baselines import (
    _classifier,
    _finetune,
    cbam_resnet50,
    googlenet_backbone,
)
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.models.heads import Classifier
from spermtriage.repro import git_commit, seed_everything
from spermtriage.training.finetune import predict_logits

log = logging.getLogger(__name__)

# The v1 Kaggle configuration (gpu_baselines.py, unchanged since c9300d7).
V1_CFG = TrainConfig(batch_size=32, max_epochs=30, lr=1e-4, patience=6, warmup_epochs=3)
N_VIEWS = 8


class DeadlineReachedError(Exception):
    """The session's wall-clock budget is spent; finished folds are saved."""


# --------------------------------------------------------------------------- views
def d4_views(x: torch.Tensor) -> list[torch.Tensor]:
    """The 8 dihedral views of an NCHW batch: rot 0/90/180/270, then the same flipped."""
    rots = [torch.rot90(x, k, dims=(-2, -1)) for k in range(4)]
    return rots + [torch.flip(r, dims=(-1,)) for r in rots]


@torch.no_grad()
def view_outputs(
    net: Classifier, images: torch.Tensor, device: str, batch: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """(softmax N x 8 x C, embeddings N x 8 x D) over the dihedral views."""
    net.eval()
    probs, embs = [], []
    for i in range(0, len(images), batch):
        x = images[i : i + batch].to(device)
        p_v, e_v = [], []
        for v in d4_views(x):
            f = net.features(v)
            p_v.append(torch.softmax(net.head(f), 1).float().cpu())
            e_v.append(f.float().cpu())
        probs.append(torch.stack(p_v, 1))
        embs.append(torch.stack(e_v, 1))
    return torch.cat(probs).numpy(), torch.cat(embs).numpy()


# --------------------------------------------------------------------------- helpers
def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.time() > deadline:
        raise DeadlineReachedError


def _out(tag: str, dataset: str) -> Path:
    path = project_root() / "results" / "method" / tag / dataset
    (path / "_parts").mkdir(parents=True, exist_ok=True)
    return path


def _pred_frame(
    manifest: pd.DataFrame, y: np.ndarray, te: np.ndarray, proba: np.ndarray, r: int, k: int
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": manifest["image_id"].to_numpy()[te],
            "repeat": r,
            "fold": k,
            "label_idx": y[te],
            "pred": proba.argmax(1),
            **{f"prob_{c}": proba[:, c] for c in range(proba.shape[1])},
        }
    )


def _finish(out: Path, name: str, meta: dict) -> None:
    parts = sorted((out / "_parts").glob(f"{name}__r*f*.csv"))
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(
        out / f"{name}__predictions.csv", index=False, float_format="%.6f"
    )
    meta["folds_done"] = len(parts)
    (out / f"{name}__meta.json").write_text(json.dumps(meta, indent=1, default=str))


def _setup(dataset: str, folds_name: str, purge: bool, size: int) -> tuple:
    spec, manifest = load_dataset_spec(dataset), load_manifest(dataset)
    splits = load_splits(dataset, folds_name)  # hash-checked; raises before any training
    pairs = near_duplicate_pairs(dataset) if purge else np.zeros((0, 2), dtype=np.int64)
    images = load_images([spec.extracted_dir / p for p in manifest["relpath"]], size)
    return spec, manifest, splits, pairs, images, manifest["label_idx"].to_numpy()


def _base_meta(dataset: str, folds_name: str, purge: bool, cfg: TrainConfig, device: str) -> dict:
    import sklearn

    return {
        "dataset": dataset,
        "folds": folds_name,
        "folds_sha256": fold_hash(table_from_splits(dataset, load_splits(dataset, folds_name))),
        "purge_near_duplicates": purge,
        "train_config": asdict(cfg),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "code_commit": git_commit(project_root()),
        "versions": {
            "torch": torch.__version__,
            "timm": timm.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "instrumented_training_outputs": "in-sample (the fold model saw these images)",
    }


# --------------------------------------------------------------------------- Kılıç full
def run_kilic(
    dataset: str,
    folds_name: str,
    tag: str,
    purge: bool = True,
    device: str = "cuda",
    inner_k: int = 5,
    cfg: TrainConfig = V1_CFG,
    pretrained: bool = True,
    repeats: list[int] | None = None,
    deadline: float | None = None,
) -> Path:
    """``gpu_baselines.kilic_full`` on pinned folds, purged, instrumented, resumable."""
    spec, manifest, splits, pairs, images, y = _setup(dataset, folds_name, purge, cfg.image_size)
    out = _out(tag, dataset)
    for r, k, tr, te in splits:
        if repeats is not None and r not in repeats:
            continue
        part = out / "_parts" / f"kilic_full__r{r}f{k}.csv"
        if part.exists():
            continue
        _check_deadline(deadline)
        t0 = time.time()
        tr = purge_train(tr, te, pairs)
        seed_everything(1000 * r + k)
        # ---- the reported prediction: gpu_baselines.kilic_full, verbatim ----
        net = _classifier(
            cbam_resnet50(pretrained), spec.num_classes, cfg.image_size, "cbam_resnet50"
        ).to(device)
        _finetune(net, images, y, tr, replace(cfg, seed=1000 * r + k), seed=r * 10 + k)
        net.eval()
        with torch.no_grad():
            feats = np.concatenate(
                [
                    net.features(images[i : i + 64].to(device)).cpu().numpy()
                    for i in range(0, len(images), 64)
                ]
            )
        inp = Inputs(y=y, anisotropy=np.zeros(len(y)), extra={"cbam_gap": feats})
        proba = fit_predict([kilic_lite("cbam_gap")], inp, tr, te, inner_k, seed=r * 10 + k).proba
        # ---- instrumentation (after; it cannot change the prediction above) ----
        view_p, view_e = view_outputs(net, images, device)
        assert np.allclose(view_e[:, 0], feats, rtol=1e-3, atol=1e-3), (
            "view 0 is not the plain view"
        )
        stacked = Inputs(
            y=np.zeros(len(y) * N_VIEWS, int),
            anisotropy=np.zeros(len(y) * N_VIEWS),
            extra={"cbam_gap": view_e.reshape(-1, view_e.shape[-1])},
        )
        view_rows = (te[:, None] * N_VIEWS + np.arange(N_VIEWS)).ravel()
        res_v = fit_predict(
            [kilic_lite("cbam_gap")], inp, tr, view_rows, inner_k, seed=r * 10 + k, test_inp=stacked
        )
        svm_views = res_v.proba.reshape(len(te), N_VIEWS, -1)
        # The same fitted SVM stage (same training features, seeds and selection) on view 0
        # must reproduce the reported plain-view probabilities.
        assert np.allclose(svm_views[:, 0], proba, atol=1e-3), "8-view SVM output, view 0 != plain"
        np.savez_compressed(
            out / "_parts" / f"kilic_full__r{r}f{k}__views.npz",
            index=np.arange(len(y)),
            is_train=np.isin(np.arange(len(y)), tr),
            test_index=te,
            cnn_view_proba=view_p.astype(np.float32),
            gap_views=view_e.astype(np.float16),
            svm_view_proba_test=svm_views.astype(np.float32),
        )
        _pred_frame(manifest, y, te, proba, r, k).to_csv(part, index=False)
        log.info(
            "kilic_full %s %s r%d f%d acc %.3f (%.0f s)",
            dataset,
            folds_name,
            r,
            k,
            (proba.argmax(1) == y[te]).mean(),
            time.time() - t0,
        )
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    _finish(
        out,
        "kilic_full",
        _base_meta(dataset, folds_name, purge, cfg, device)
        | {"method": "kilic_full", "inner_k": inner_k},
    )
    return out


# --------------------------------------------------------------------------- Ilhan & Serbes
def _ilhan_builders(pretrained: bool) -> dict:
    return {
        "vgg16": lambda: timm.create_model("vgg16.tv_in1k", pretrained=pretrained, num_classes=0),
        "googlenet": lambda: googlenet_backbone(pretrained),
    }


STAGE1_DIR = Path("results") / "method" / "x92-stage1"


def ilhan_stage1(
    source: str,
    cfg: TrainConfig,
    device: str,
    pretrained: bool,
    stage1_dir: Path | None = None,
    must_exist: bool = False,
) -> dict[str, nn.Module]:
    """Stage 1 on all of ``source`` (a different dataset), exactly as
    ``gpu_baselines.ilhan_serbes``: seed 7, *then* build, then fine-tune. Cached as
    whole-classifier state dicts ``<source>__<net>.pt``, the format of the first Kaggle
    notebook, so its files can be reused. Only the backbone weights are loaded from a cache."""
    stage1_dir = stage1_dir or project_root() / STAGE1_DIR
    sspec, sman = load_dataset_spec(source), load_manifest(source)
    s_y = sman["label_idx"].to_numpy()
    s_images = None
    stage1: dict[str, nn.Module] = {}
    for name, build in _ilhan_builders(pretrained).items():
        cache = stage1_dir / f"{source}__{name}.pt"
        seed_everything(7)
        net = _classifier(build(), sspec.num_classes, cfg.image_size, name)
        if cache.exists():
            state = torch.load(cache, map_location="cpu")
            backbone = {
                k.removeprefix("backbone."): v
                for k, v in state.items()
                if k.startswith("backbone.")
            }
            net.backbone.load_state_dict(backbone)  # strict: every backbone weight present
            log.info("stage 1 %s on %s: loaded %s", name, source, cache)
        elif must_exist:
            raise FileNotFoundError(f"stage-1 network {cache} is required but missing")
        else:
            if s_images is None:
                s_images = load_images(
                    [sspec.extracted_dir / p for p in sman["relpath"]], cfg.image_size
                )
            net = net.to(device)
            _finetune(net, s_images, s_y, np.arange(len(s_y)), cfg, seed=7)
            stage1_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
            tmp.replace(cache)
        stage1[name] = net.backbone.cpu()
    return stage1


def run_ilhan(
    dataset: str,
    source: str,
    folds_name: str,
    tag: str,
    purge: bool = True,
    device: str = "cuda",
    cfg: TrainConfig = V1_CFG,
    pretrained: bool = True,
    repeats: list[int] | None = None,
    deadline: float | None = None,
    stage1_dir: Path | None = None,
    stage1_must_exist: bool = False,
) -> Path:
    """``gpu_baselines.ilhan_serbes`` on pinned folds, purged, instrumented, resumable. The
    stage-1 networks are shared across tags (trained once per source dataset)."""
    spec, manifest, splits, pairs, images, y = _setup(dataset, folds_name, purge, cfg.image_size)
    out = _out(tag, dataset)
    stage1 = None
    for r, k, tr, te in splits:
        if repeats is not None and r not in repeats:
            continue
        part = out / "_parts" / f"ilhan_serbes__r{r}f{k}.csv"
        if part.exists():
            continue
        _check_deadline(deadline)
        stage1 = stage1 or ilhan_stage1(
            source, cfg, device, pretrained, stage1_dir, stage1_must_exist
        )
        t0 = time.time()
        tr = purge_train(tr, te, pairs)
        probas: list[np.ndarray] = []
        saved: dict[str, Any] = {}
        for name in _ilhan_builders(pretrained):
            # ---- the reported prediction: gpu_baselines.ilhan_serbes, verbatim ----
            seed_everything(1000 * r + k)
            net = _classifier(
                copy.deepcopy(stage1[name]), spec.num_classes, cfg.image_size, name
            ).to(device)
            _finetune(net, images, y, tr, replace(cfg, seed=1000 * r + k), seed=r * 10 + k)
            p_plain = torch.softmax(predict_logits(net, images[te]), 1).numpy()
            probas.append(p_plain)
            # ---- instrumentation (after) ----
            view_p, view_e = view_outputs(net, images, device)
            assert np.allclose(view_p[te, 0], p_plain, atol=1e-4), "view 0 is not the plain view"
            saved[f"{name}_view_proba"] = view_p.astype(np.float32)
            saved[f"{name}_emb"] = view_e[:, 0].astype(np.float16)
            del net
            if device == "cuda":
                torch.cuda.empty_cache()
        proba = np.mean(probas, axis=0)
        np.savez_compressed(
            out / "_parts" / f"ilhan_serbes__r{r}f{k}__views.npz",
            index=np.arange(len(y)),
            is_train=np.isin(np.arange(len(y)), tr),
            test_index=te,
            **saved,
        )
        _pred_frame(manifest, y, te, proba, r, k).to_csv(part, index=False)
        log.info(
            "ilhan_serbes %s %s r%d f%d acc %.3f (%.0f s)",
            dataset,
            folds_name,
            r,
            k,
            (proba.argmax(1) == y[te]).mean(),
            time.time() - t0,
        )
    _finish(
        out,
        "ilhan_serbes",
        _base_meta(dataset, folds_name, purge, cfg, device)
        | {"method": "ilhan_serbes", "source": source},
    )
    return out


# --------------------------------------------------------------------------- sessions
Step = tuple[str, str, str, str, bool, list[int] | None]
SESSIONS: dict[str, list[Step]] = {
    # Session A (HuSHeM): (1) confirmation set A, then (3) AniFA's original partition.
    "session-a": [
        ("kilic", "hushem", "seeds20251020-20251024", "x92-confirmA", True, None),
        ("ilhan", "hushem", "seeds20251020-20251024", "x92-confirmA", True, None),
        ("kilic", "hushem", "seeds20251005-20251009", "x92-origA", True, None),
        ("ilhan", "hushem", "seeds20251005-20251009", "x92-origA", True, None),
    ],
    # Session B (SMIDS): Ilhan & Serbes repeats 2-5 (0-based 1-4) on the Kaggle partition
    # of repeat 1, unpurged like that repeat and the delivered Kılıç SMIDS run.
    "session-b": [("ilhan", "smids", "kaggle-v1", "v1-kaggle", False, [1, 2, 3, 4])],
}
SOURCE = {"hushem": "smids", "smids": "hushem"}


def run_session(
    name: str, hours: float, device: str = "cuda", stage1_dir: Path | None = None
) -> None:
    """Session B must reuse the first Kaggle run's stage-1 networks (``stage1_dir``), so its
    repeats share stage 1 with repeat 1; it refuses to train new ones."""
    if name == "session-b" and stage1_dir is None:
        raise ValueError(
            "session-b needs --stage1-dir (the first run's spermtriage-results/stage1)"
        )
    deadline = time.time() + 3600 * hours
    try:
        for kind, ds, folds_name, tag, purge, reps in SESSIONS[name]:
            log.info("=== %s %s %s -> %s", kind, ds, folds_name, tag)
            if kind == "kilic":
                run_kilic(ds, folds_name, tag, purge, device, repeats=reps, deadline=deadline)
            else:
                run_ilhan(
                    ds,
                    SOURCE[ds],
                    folds_name,
                    tag,
                    purge,
                    device,
                    repeats=reps,
                    deadline=deadline,
                    stage1_dir=stage1_dir,
                    stage1_must_exist=name == "session-b",
                )
    except DeadlineReachedError:
        log.warning("Deadline reached: finished folds are saved; re-run to continue.")
        return
    log.info("=== %s COMPLETE", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", choices=sorted(SESSIONS))
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage1-dir", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_session(args.session, args.hours, args.device, args.stage1_dir)


if __name__ == "__main__":
    main()
