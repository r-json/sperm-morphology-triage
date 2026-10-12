"""H4/H6: fine-tune a pretrained backbone on AniFA's canonical views (GPU; runbook
``notebooks/gpu_95_runbook.md``).

Per outer fold (the same group-aware folds, training fold purged of near-duplicates):

1. A stratified 15% validation split is carved from the training fold (seeded per fold).
2. Training: each step draws one of the 8 anchored views of each image (the dihedral orbit
   of the moment frame), plus a mild random resized crop and colour jitter. Stage 1 trains
   the head on a frozen backbone. Stage 2 fine-tunes everything with layer-wise learning
   rate decay (ViTs), AdamW, cosine decay and label smoothing.
3. The epoch with the lowest validation NLL is kept (early stopping inside the training fold).
4. Test prediction: softmax averaged over the 8 anchored views (Reynolds averaging over the
   frame orbit, uniform weights).

Every hyperparameter is fixed in ``FTConfig`` before any run; only the stopping epoch is
selected, and only on the validation split. Validation-split probabilities are saved too, so
the H8 ensemble weight can be chosen inside the training fold (``ensemble_weight``).

``init_from`` (H6) starts the backbone from a checkpoint fine-tuned on a *different*
dataset (``pretrain_source``), so no target-dataset image is seen before its fold.

Guards (``docs/method/11_audit_95.md``, B4): folds come only from the pinned, hash-checked
CSVs (``folds.load_splits``); the fold checkpoints and the stage-1 cache are keyed by a hash
of the configuration, the fold set, the purge setting and the mode; every fold records its
commit and its validation (early-stopping) indices; a wall-clock ``deadline`` stops between
folds. ``SPERMTRIAGE_VIEW_BANK_DIR`` moves the view bank (3.5 GB for SMIDS) out of the
project tree.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.transforms import v2

from spermtriage.config import load_dataset_spec, project_root
from spermtriage.data.images import read_rgb
from spermtriage.data.integrity import load_manifest
from spermtriage.method.canonical import N_VIEWS, Frame, sample_views
from spermtriage.method.experiment import SPLIT_SEED
from spermtriage.method.features import OUT_SIZE, WINDOW, cache_dir, frames_and_shape
from spermtriage.method.folds import (
    FoldMismatchError,
    fold_hash,
    is_pinned,
    load_splits,
    seeds_name,
    table_from_splits,
)
from spermtriage.method.gpu92 import DeadlineReachedError
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.models.heads import Classifier
from spermtriage.repro import git_commit, seed_everything

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FTConfig:
    backbone: str = "dinov2_vitb14"
    batch_size: int = 32
    warmup_epochs: int = 3
    warmup_lr: float = 1e-3
    max_epochs: int = 30
    lr: float = 5e-5  # top-layer rate in stage 2; the head gets 10x
    layer_decay: float = 0.75
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    patience: int = 8
    min_epochs: int = 5
    val_fraction: float = 0.15
    dropout: float = 0.2
    amp: bool = True  # mixed precision on CUDA only
    pretrained: bool = True  # False only in offline tests


def config_hash(cfg: FTConfig) -> str:
    """Short, stable hash of every configuration field (keys checkpoints and caches)."""
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def bank_dir() -> Path:
    env = os.environ.get("SPERMTRIAGE_VIEW_BANK_DIR")
    if env:
        Path(env).mkdir(parents=True, exist_ok=True)
        return Path(env)
    return cache_dir()


# --------------------------------------------------------------------------- views
def canonical_view_bank(dataset: str) -> np.ndarray:
    """``N x 8 x 3 x S x S`` uint8 anchored views, cached as a memory-mapped ``.npy``."""
    path = bank_dir() / f"{dataset}__views_u8_{OUT_SIZE}.npy"
    manifest = load_manifest(dataset)
    shape = (len(manifest), N_VIEWS, 3, OUT_SIZE, OUT_SIZE)
    if path.exists():
        bank = np.load(path, mmap_mode="r")
        if bank.shape == shape:
            return bank
    frames, _ = frames_and_shape(dataset)
    spec = load_dataset_spec(dataset)
    tmp = path.with_name(path.name + ".tmp.npy")
    bank = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    for k, rel in enumerate(manifest["relpath"]):
        img = read_rgb(spec.extracted_dir / rel)
        r = frames.iloc[k]
        fr = Frame(
            (r["cx"], r["cy"]), r["phi0"], r["anisotropy"], (1.0, 1.0), bool(r["mask_found"])
        )
        window = WINDOW.get(dataset, float(max(img.shape[:2])))
        bank[k] = sample_views(img, fr, window, OUT_SIZE, anchored=True).numpy()
    bank.flush()
    del bank
    tmp.replace(path)
    return np.load(path, mmap_mode="r")


class ViewDataset(torch.utils.data.Dataset[tuple[torch.Tensor, int]]):
    """One random anchored view per image per draw, plus mild photometric/crop jitter."""

    def __init__(self, bank: np.ndarray, idx: np.ndarray, y: np.ndarray, seed: int) -> None:
        self.bank, self.idx, self.y = bank, idx, y
        self.rng = np.random.default_rng(seed)
        self.aug = v2.Compose(
            [
                v2.RandomResizedCrop(OUT_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            ]
        )

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        k = int(self.rng.integers(N_VIEWS))
        x = torch.from_numpy(np.array(self.bank[self.idx[i], k]))
        return self.aug(x), int(self.y[self.idx[i]])


# --------------------------------------------------------------------------- optimisation
def layerwise_param_groups(model: Classifier, lr: float, decay: float, wd: float) -> list[dict]:
    """Layer-wise LR decay for timm ViTs (``blocks.<i>``): rate ``lr * decay**(L - layer)``,
    embeddings at layer 0, final norm at L. Other backbones get one group at ``lr``.
    The head trains at ``10 * lr``."""
    names = [n for n, _ in model.backbone.named_parameters()]
    blocks = {int(m.group(1)) for n in names if (m := re.match(r"blocks\.(\d+)\.", n))}
    n_layers = max(blocks) + 2 if blocks else 1
    groups: dict[tuple[int, bool], dict] = {}
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        m = re.match(r"blocks\.(\d+)\.", name)
        if not blocks:
            layer = 0
        elif m:
            layer = int(m.group(1)) + 1
        elif name.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token", "mask_token")):
            layer = 0
        else:
            layer = n_layers - 1  # final norm
        no_wd = p.ndim == 1 or name.endswith(".bias") or "token" in name or "pos_embed" in name
        scale = decay ** (n_layers - 1 - layer) if blocks else 1.0
        g = groups.setdefault(
            (layer, no_wd), {"params": [], "lr": lr * scale, "weight_decay": 0.0 if no_wd else wd}
        )
        g["params"].append(p)
    head = {"params": list(model.head.parameters()), "lr": 10 * lr, "weight_decay": wd}
    return [*groups.values(), head]


@torch.no_grad()
def predict_views(model: Classifier, bank: np.ndarray, idx: np.ndarray, device: str) -> np.ndarray:
    """Softmax averaged over the 8 anchored views: ``len(idx) x C``."""
    model.eval()
    out = []
    for i in range(0, len(idx), 8):
        x = torch.from_numpy(np.array(bank[idx[i : i + 8]])).flatten(0, 1).to(device)
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = model(x).float()
        p = torch.softmax(logits, 1).view(-1, N_VIEWS, logits.shape[1]).mean(1)
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def _nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1))))


def fit_views(
    model: Classifier,
    bank: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    cfg: FTConfig,
    seed: int,
    device: str,
) -> dict:
    loader = torch.utils.data.DataLoader(
        ViewDataset(bank, train, y, seed),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=len(train) > cfg.batch_size,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device == "cuda")
    history: list[dict] = []

    def run_epoch(opt: torch.optim.Optimizer, freeze_backbone: bool) -> float:
        model.train()
        if freeze_backbone:
            model.backbone.eval()
        total = 0.0
        for x, t in loader:
            x, t = x.to(device), t.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cfg.amp and device == "cuda"):
                loss = loss_fn(model(x), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(t)
        return total / len(loader.dataset)  # type: ignore[arg-type]

    model.set_backbone_trainable(False)
    opt: torch.optim.Optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg.warmup_lr)
    for epoch in range(cfg.warmup_epochs):
        tl = run_epoch(opt, freeze_backbone=True)
        vl = _nll(predict_views(model, bank, val, device), y[val])
        history.append({"stage": "warmup", "epoch": epoch, "train_loss": tl, "val_nll": vl})
    model.set_backbone_trainable(True)
    opt = torch.optim.AdamW(
        layerwise_param_groups(model, cfg.lr, cfg.layer_decay, cfg.weight_decay)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    best = (math.inf, -1, copy.deepcopy(model.state_dict()))
    stale = 0
    for epoch in range(cfg.max_epochs):
        tl = run_epoch(opt, freeze_backbone=False)
        sched.step()
        vp = predict_views(model, bank, val, device)
        vl = _nll(vp, y[val])
        va = float((vp.argmax(1) == y[val]).mean())
        history.append(
            {"stage": "finetune", "epoch": epoch, "train_loss": tl, "val_nll": vl, "val_acc": va}
        )
        log.info("epoch %d train %.3f val nll %.3f acc %.3f", epoch, tl, vl, va)
        if vl < best[0] - 1e-4:
            best, stale = (vl, epoch, copy.deepcopy(model.state_dict())), 0
        else:
            stale += 1
        if epoch + 1 >= cfg.min_epochs and stale >= cfg.patience:
            break
    model.load_state_dict(best[2])
    return {"best_epoch": best[1], "best_val_nll": best[0], "history": history}


# --------------------------------------------------------------------------- protocol
def method_name(cfg: FTConfig, init_from: str | None) -> str:
    return f"ft_canon_{cfg.backbone}" + (f"_from_{init_from}" if init_from else "")


def _build(cfg: FTConfig, num_classes: int, init_state: dict | None) -> Classifier:
    net = Classifier.build(cfg.backbone, num_classes, OUT_SIZE, cfg.dropout, cfg.pretrained)
    if init_state is not None:
        net.backbone.load_state_dict(init_state)
    return net


def pretrain_source(
    source: str, cfg: FTConfig, device: str = "cuda", must_exist: bool = False
) -> Path:
    """H6 stage 1: fine-tune on all of ``source`` (15% validation for stopping); save the
    backbone weights to ``results/cache/method/``, keyed by the configuration hash, with a
    JSON sidecar recording the configuration and the commit."""
    path = cache_dir() / f"{source}__{cfg.backbone}__{config_hash(cfg)}__ft_backbone.pt"
    if path.exists():
        return path
    if must_exist:
        raise FileNotFoundError(f"stage-1 backbone {path} is required but missing")
    y = load_manifest(source)["label_idx"].to_numpy()
    bank = canonical_view_bank(source)
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=cfg.val_fraction, stratify=y, random_state=7)
    seed_everything(7)
    net = _build(cfg, int(y.max()) + 1, None).to(device)
    info = fit_views(net, bank, y, tr, va, cfg, 7, device)
    tmp = path.with_suffix(".part")
    torch.save(net.backbone.state_dict(), tmp)
    tmp.replace(path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": source,
                "config": asdict(cfg),
                "best_epoch": info["best_epoch"],
                "best_val_nll": info["best_val_nll"],
                "history": info["history"],
                "code_commit": git_commit(project_root()),
            },
            indent=1,
            default=str,
        )
    )
    log.info("pretrained on %s: best epoch %d", source, info["best_epoch"])
    return path


def _rows(
    manifest: pd.DataFrame, y: np.ndarray, idx: np.ndarray, proba: np.ndarray, r: int, k: int
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": manifest["image_id"].to_numpy()[idx],
            "repeat": r,
            "fold": k,
            "label_idx": y[idx],
            "pred": proba.argmax(1),
            **{f"prob_{c}": proba[:, c] for c in range(proba.shape[1])},
        }
    )


def finetune_canon(
    dataset: str,
    tag: str = "x95",
    cfg: FTConfig | None = None,
    repeats: int = 5,
    device: str = "cuda",
    init_from: str | None = None,
    purge: bool = True,
    split_seed: int = SPLIT_SEED,
    folds: int | None = None,
    screen: bool = False,
    folds_name: str | None = None,
    deadline: float | None = None,
    stage1_must_exist: bool = False,
) -> Path:
    """Writes ``<name>__predictions.csv`` (test, paired with ``experiment.run`` output),
    ``<name>__val.csv`` (validation-split probabilities, for H8) and ``<name>__outer_meta.json``.

    ``screen=True`` never predicts the test fold: only validation-split scores are written
    (``<name>__screen_meta.json``). ``folds`` limits the run to the first few folds (smoke
    tests). Finished folds are kept under ``_parts/`` so an interrupted session resumes.

    ``folds_name`` names the pinned fold set (default: the one of ``split_seed``); a missing
    or tampered pin stops everything before any training."""
    cfg = cfg or FTConfig()
    if init_from == dataset:
        raise ValueError("init_from must be a different dataset from the target")
    folds_name = folds_name or seeds_name(split_seed)
    if not is_pinned(dataset, folds_name):
        raise FoldMismatchError(f"{dataset}/{folds_name} is not pinned; refusing to regenerate")
    all_splits = load_splits(dataset, folds_name, repeats)  # hash-checked
    name = method_name(cfg, init_from)
    manifest = load_manifest(dataset)
    y = manifest["label_idx"].to_numpy()
    n_classes = load_dataset_spec(dataset).num_classes
    bank = canonical_view_bank(dataset)
    init_state = None
    if init_from:
        init_state = torch.load(
            pretrain_source(init_from, cfg, device, stage1_must_exist), map_location="cpu"
        )
    out_dir = project_root() / "results" / "method" / tag / dataset
    mode = "screen" if screen else "outer"
    key = f"{name}__{config_hash(cfg)}__{folds_name}__purge{int(purge)}__{mode}"
    parts = out_dir / "_parts" / key
    parts.mkdir(parents=True, exist_ok=True)
    pairs = near_duplicate_pairs(dataset) if purge else np.zeros((0, 2), dtype=np.int64)
    t_start = time.time()
    splits = all_splits[:folds]
    for r, k, tr, te in splits:
        fold_meta = parts / f"r{r}f{k}.json"
        if fold_meta.exists():
            continue
        if deadline is not None and time.time() > deadline:
            raise DeadlineReachedError
        tr = purge_train(tr, te, pairs)
        fit_idx, val_idx = train_test_split(
            tr, test_size=cfg.val_fraction, stratify=y[tr], random_state=r * 10 + k
        )
        seed_everything(1000 * r + k)
        net = _build(cfg, n_classes, init_state).to(device)
        t0 = time.time()
        info = fit_views(net, bank, y, fit_idx, val_idx, cfg, 1000 * r + k, device)
        vp = predict_views(net, bank, val_idx, device)
        _rows(manifest, y, val_idx, vp, r, k).to_csv(parts / f"r{r}f{k}__val.csv", index=False)
        info["val_acc"] = float((vp.argmax(1) == y[val_idx]).mean())
        if not screen:
            tp = predict_views(net, bank, te, device)
            _rows(manifest, y, te, tp, r, k).to_csv(parts / f"r{r}f{k}__test.csv", index=False)
            info["test_acc"] = float((tp.argmax(1) == y[te]).mean())
        log.info("%s %s r%d f%d %s", name, dataset, r, k, {a: info[a] for a in info if "acc" in a})
        info.update(
            repeat=r,
            fold=k,
            n_fit=len(fit_idx),
            n_val=len(val_idx),
            val_index=[int(i) for i in val_idx],
            seconds=time.time() - t0,
            code_commit=git_commit(project_root()),
        )
        tmp = fold_meta.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, default=str))
        tmp.replace(fold_meta)
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    meta = [json.loads((parts / f"r{r}f{k}.json").read_text()) for r, k, _, _ in splits]
    val = pd.concat([pd.read_csv(parts / f"r{r}f{k}__val.csv") for r, k, _, _ in splits])
    val.to_csv(out_dir / f"{name}__val.csv", index=False, float_format="%.6f")
    if not screen:
        test = pd.concat([pd.read_csv(parts / f"r{r}f{k}__test.csv") for r, k, _, _ in splits])
        test.to_csv(out_dir / f"{name}__predictions.csv", index=False, float_format="%.6f")
    (out_dir / f"{name}__{mode}_meta.json").write_text(
        json.dumps(
            {
                "method": name,
                "dataset": dataset,
                "config": asdict(cfg),
                "init_from": init_from,
                "purge_near_duplicates": purge,
                "split_seed": split_seed,
                "folds": folds_name,
                "folds_sha256": fold_hash(table_from_splits(dataset, all_splits)),
                "config_hash": config_hash(cfg),
                "repeats": repeats,
                "mode": mode,
                "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                "code_commit": git_commit(project_root()),
                "seconds_this_session": round(time.time() - t_start, 1),
                "mean_val_acc": float(np.mean([m["val_acc"] for m in meta])),
                "fold_results": meta,
            },
            indent=1,
            default=str,
        )
    )
    return out_dir


def ensemble_weight(
    p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None
) -> float:
    """H8: weight ``w`` of the log-linear pool ``w log p_a + (1 - w) log p_b`` with the
    lowest log-loss on a validation split (inside the training fold)."""
    grid = np.linspace(0, 1, 21) if grid is None else grid
    la, lb = np.log(np.clip(p_a, 1e-12, 1)), np.log(np.clip(p_b, 1e-12, 1))
    losses = [_nll(pool(la, lb, w), y) for w in grid]
    return float(grid[int(np.argmin(losses))])


def pool(log_a: np.ndarray, log_b: np.ndarray, w: float) -> np.ndarray:
    z = w * log_a + (1 - w) * log_b
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)
