"""GPU sessions of the 95b push (``docs/method/12_experiments_95b.md`` §6-7), Kaggle-ready.

* **session-c** (HuSHeM screen, ``x92-origA`` folds, purged; tag ``x95b-origA``): N2 (DINOv2
  ViT-B/14 on canonical views after a stage 1 on SMIDS; ``finetune_canon``) and N3 (mask-guided
  two-stream CNN; ``mask_member``). N3 reads the committed mask decision
  (``results/method/x95b/mask_qa.json``).
* **session-d** (HuSHeM set B, ``seeds20251030-20251034``, purged; tag ``x95b-setB``; only if a
  member was promoted): Kılıç full and Ilhan & Serbes exactly as ``gpu92`` (v1
  configurations; Ilhan's stage 1 on SMIDS loaded from Session A's cache), plus the promoted
  member named in the committed ``results/method/x95b/nscreen/promotion.json``.
* **session-e** (SMIDS, ``seeds20251030-20251034`` repeats 0-2; tag ``x95b-smidsB``): Kılıç full
  and Ilhan & Serbes trained on the fit part F of each fold, with a 25% calibration split C held
  out of every training and stopping step (``heldout95b.calib_split``). The reported Kılıç and
  Ilhan & Serbes code paths are ``gpu92``'s, verbatim, with F in place of the training fold;
  Ilhan's stage 1 on HuSHeM is the first Kaggle run's networks, loaded.

Every session reads pinned, hash-checked folds, resumes per fold, and stops between folds at
its deadline. Session E saves, per fold, the indices of F, C and the members' early-stopping
split, the 8-view softmax of every image, Kılıç's 8-view SVM probabilities for C and the test
fold, and Kılıç's plain-view GAP features (for a refit on the 85% part of F if needed).

Usage (Kaggle): ``python -m spermtriage.method.gpu95b session-e --hours 11 --stage1-dir ...``
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spermtriage.config import TrainConfig, project_root
from spermtriage.method import mask_member
from spermtriage.method.classify import Inputs, fit_predict, kilic_lite
from spermtriage.method.finetune_canon import FTConfig, finetune_canon
from spermtriage.method.gpu92 import (
    N_VIEWS,
    V1_CFG,
    DeadlineReachedError,
    _base_meta,
    _check_deadline,
    _finish,
    _ilhan_builders,
    _out,
    _pred_frame,
    _setup,
    ilhan_stage1,
    run_ilhan,
    run_kilic,
    view_outputs,
)
from spermtriage.method.gpu_baselines import _classifier, _finetune, cbam_resnet50
from spermtriage.method.heldout95b import CAL_FRACTION, CAL_SEED_BASE, calib_split, es_split
from spermtriage.method.leakage import near_duplicate_pairs
from spermtriage.repro import git_commit, seed_everything
from spermtriage.training.finetune import predict_logits

log = logging.getLogger(__name__)

ORIG, SETB = "seeds20251005-20251009", "seeds20251030-20251034"
SOURCE = {"hushem": "smids", "smids": "hushem"}
E_REPEATS = [0, 1, 2]
X95B = Path("results") / "method" / "x95b"


# --------------------------------------------------------------------------- decisions
def mask_dilate() -> bool:
    """N3's committed mask decision (made before Session C from the 24-mask check)."""
    path = project_root() / X95B / "mask_qa.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} must be committed before any N3 training")
    return bool(json.loads(path.read_text())["dilate"])


def promoted_member() -> str:
    """The member the N screen promoted to set B; Session D refuses to run without one."""
    path = project_root() / X95B / "nscreen" / "promotion.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: the N screen has not been decided")
    promoted = json.loads(path.read_text())["promoted"]
    if promoted not in ("n2", "n3"):
        raise RuntimeError(f"no member was promoted ({promoted!r}): set B stays reserved")
    return str(promoted)


# --------------------------------------------------------------------------- new members
def run_n2(
    dataset: str,
    folds_name: str,
    tag: str,
    device: str,
    deadline: float | None,
    stage1_must_exist: bool = False,
    cfg: FTConfig | None = None,
    max_folds: int | None = None,
) -> Path:
    return finetune_canon(
        dataset,
        tag=tag,
        cfg=cfg or FTConfig(),
        repeats=5,
        device=device,
        init_from=SOURCE[dataset],
        purge=True,
        folds_name=folds_name,
        deadline=deadline,
        stage1_must_exist=stage1_must_exist,
        folds=max_folds,
    )


def run_n3(
    dataset: str,
    folds_name: str,
    tag: str,
    device: str,
    deadline: float | None,
    cfg: TrainConfig = mask_member.N3_CFG,
    pretrained: bool = True,
    max_folds: int | None = None,
) -> Path:
    return mask_member.run(
        dataset,
        folds_name,
        tag,
        purge=True,
        device=device,
        cfg=cfg,
        dilate=mask_dilate(),
        pretrained=pretrained,
        deadline=deadline,
        max_folds=max_folds,
    )


# --------------------------------------------------------------------------- Session E
def _cal_meta(out: Path, name: str) -> None:
    parts = sorted((out / "_parts").glob(f"{name}_cal__r*f*.csv"))
    if parts:
        pd.concat([pd.read_csv(p) for p in parts]).to_csv(
            out / f"{name}__calib.csv", index=False, float_format="%.6f"
        )


def _split_record(
    fit: np.ndarray, cal: np.ndarray, te: np.ndarray, es_val: np.ndarray, n: int
) -> dict:
    assert not np.intersect1d(fit, cal).size and not np.intersect1d(fit, te).size
    assert not np.intersect1d(cal, te).size
    return {
        "index": np.arange(n),
        "is_train": np.isin(np.arange(n), fit),  # the fit part F: all a member was trained on
        "cal_index": cal,
        "test_index": te,
        "es_val_index": es_val,
    }


def run_kilic_cal(
    dataset: str,
    folds_name: str,
    tag: str,
    device: str = "cuda",
    inner_k: int = 5,
    cfg: TrainConfig = V1_CFG,
    pretrained: bool = True,
    repeats: list[int] | None = None,
    deadline: float | None = None,
) -> Path:
    """``gpu92.run_kilic`` with the fit part F in place of the training fold; the PCA-SVM stage
    is fitted on F and predicts C and the test fold."""
    spec, manifest, splits, _, images, y = _setup(dataset, folds_name, False, cfg.image_size)
    pairs = near_duplicate_pairs(dataset)
    out = _out(tag, dataset)
    for r, k, tr, te in splits:
        if repeats is not None and r not in repeats:
            continue
        part = out / "_parts" / f"kilic_full__r{r}f{k}.csv"
        if part.exists():
            continue
        _check_deadline(deadline)
        t0 = time.time()
        fit, cal = calib_split(tr, te, y, r, k, pairs)
        _, es_val = es_split(fit, y, r, k)
        seed_everything(1000 * r + k)
        net = _classifier(
            cbam_resnet50(pretrained), spec.num_classes, cfg.image_size, "cbam_resnet50"
        ).to(device)
        _finetune(net, images, y, fit, replace(cfg, seed=1000 * r + k), seed=r * 10 + k)
        net.eval()
        with torch.no_grad():
            feats = np.concatenate(
                [
                    net.features(images[i : i + 64].to(device)).cpu().numpy()
                    for i in range(0, len(images), 64)
                ]
            )
        inp = Inputs(y=y, anisotropy=np.zeros(len(y)), extra={"cbam_gap": feats})
        targets = np.concatenate([cal, te])
        proba = fit_predict(
            [kilic_lite("cbam_gap")], inp, fit, targets, inner_k, seed=r * 10 + k
        ).proba
        view_p, view_e = view_outputs(net, images, device)
        assert np.allclose(view_e[:, 0], feats, rtol=1e-3, atol=1e-3), (
            "view 0 is not the plain view"
        )
        stacked = Inputs(
            y=np.zeros(len(y) * N_VIEWS, int),
            anisotropy=np.zeros(len(y) * N_VIEWS),
            extra={"cbam_gap": view_e.reshape(-1, view_e.shape[-1])},
        )
        rows = (targets[:, None] * N_VIEWS + np.arange(N_VIEWS)).ravel()
        res_v = fit_predict(
            [kilic_lite("cbam_gap")], inp, fit, rows, inner_k, seed=r * 10 + k, test_inp=stacked
        )
        svm = res_v.proba.reshape(len(targets), N_VIEWS, -1)
        assert np.allclose(svm[:, 0], proba, atol=1e-3), "8-view SVM output, view 0 != plain"
        np.savez_compressed(
            out / "_parts" / f"kilic_full__r{r}f{k}__views.npz",
            **_split_record(fit, cal, te, es_val, len(y)),
            cnn_view_proba=view_p.astype(np.float32),
            gap_view0=feats.astype(np.float16),
            svm_view_proba_cal=svm[: len(cal)].astype(np.float32),
            svm_view_proba_test=svm[len(cal) :].astype(np.float32),
        )
        _pred_frame(manifest, y, cal, proba[: len(cal)], r, k).to_csv(
            out / "_parts" / f"kilic_full_cal__r{r}f{k}.csv", index=False
        )
        _pred_frame(manifest, y, te, proba[len(cal) :], r, k).to_csv(part, index=False)
        log.info(
            "kilic_full(cal) %s r%d f%d test acc %.3f (%.0f s)",
            dataset,
            r,
            k,
            (proba[len(cal) :].argmax(1) == y[te]).mean(),
            time.time() - t0,
        )
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    _cal_meta(out, "kilic_full")
    _finish(
        out,
        "kilic_full",
        _base_meta(dataset, folds_name, True, cfg, device)
        | {
            "method": "kilic_full",
            "inner_k": inner_k,
            "calibration": {"fraction": CAL_FRACTION, "seed_base": CAL_SEED_BASE},
            "repeats": repeats,
        },
    )
    return out


def run_ilhan_cal(
    dataset: str,
    source: str,
    folds_name: str,
    tag: str,
    device: str = "cuda",
    cfg: TrainConfig = V1_CFG,
    pretrained: bool = True,
    repeats: list[int] | None = None,
    deadline: float | None = None,
    stage1_dir: Path | None = None,
    stage1_must_exist: bool = True,
) -> Path:
    """``gpu92.run_ilhan`` with the fit part F in place of the training fold."""
    spec, manifest, splits, _, images, y = _setup(dataset, folds_name, False, cfg.image_size)
    pairs = near_duplicate_pairs(dataset)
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
        fit, cal = calib_split(tr, te, y, r, k, pairs)
        _, es_val = es_split(fit, y, r, k)
        targets = np.concatenate([cal, te])
        probas: list[np.ndarray] = []
        saved: dict[str, Any] = {}
        for name in _ilhan_builders(pretrained):
            seed_everything(1000 * r + k)
            net = _classifier(
                copy.deepcopy(stage1[name]), spec.num_classes, cfg.image_size, name
            ).to(device)
            _finetune(net, images, y, fit, replace(cfg, seed=1000 * r + k), seed=r * 10 + k)
            p_plain = torch.softmax(predict_logits(net, images[targets]), 1).numpy()
            probas.append(p_plain)
            view_p, view_e = view_outputs(net, images, device)
            assert np.allclose(view_p[targets, 0], p_plain, atol=1e-4), "view 0 is not plain"
            saved[f"{name}_view_proba"] = view_p.astype(np.float32)
            saved[f"{name}_emb"] = view_e[:, 0].astype(np.float16)
            del net
            if device == "cuda":
                torch.cuda.empty_cache()
        proba = np.mean(probas, axis=0)
        np.savez_compressed(
            out / "_parts" / f"ilhan_serbes__r{r}f{k}__views.npz",
            **_split_record(fit, cal, te, es_val, len(y)),
            **saved,
        )
        _pred_frame(manifest, y, cal, proba[: len(cal)], r, k).to_csv(
            out / "_parts" / f"ilhan_serbes_cal__r{r}f{k}.csv", index=False
        )
        _pred_frame(manifest, y, te, proba[len(cal) :], r, k).to_csv(part, index=False)
        log.info(
            "ilhan_serbes(cal) %s r%d f%d test acc %.3f (%.0f s)",
            dataset,
            r,
            k,
            (proba[len(cal) :].argmax(1) == y[te]).mean(),
            time.time() - t0,
        )
    _cal_meta(out, "ilhan_serbes")
    _finish(
        out,
        "ilhan_serbes",
        _base_meta(dataset, folds_name, True, cfg, device)
        | {
            "method": "ilhan_serbes",
            "source": source,
            "calibration": {"fraction": CAL_FRACTION, "seed_base": CAL_SEED_BASE},
            "repeats": repeats,
        },
    )
    return out


# --------------------------------------------------------------------------- sessions
SESSIONS = ("session-c", "session-d", "session-e")


def run_session(
    name: str,
    hours: float,
    device: str = "cuda",
    stage1_dir: Path | None = None,
    member: str | None = None,
) -> None:
    deadline = time.time() + 3600 * hours
    log.info("=== %s at %s", name, git_commit(project_root()))
    try:
        if name == "session-c":
            run_n2("hushem", ORIG, "x95b-origA", device, deadline)
            run_n3("hushem", ORIG, "x95b-origA", device, deadline)
        elif name == "session-d":
            promoted = promoted_member()
            if member != promoted:
                raise RuntimeError(f"--member {member} is not the promoted member {promoted}")
            if stage1_dir is None:
                raise ValueError("session-d needs --stage1-dir (Session A's x92-stage1)")
            run_kilic("hushem", SETB, "x95b-setB", True, device, deadline=deadline)
            run_ilhan(
                "hushem",
                "smids",
                SETB,
                "x95b-setB",
                True,
                device,
                deadline=deadline,
                stage1_dir=stage1_dir,
                stage1_must_exist=True,
            )
            if promoted == "n2":
                run_n2("hushem", SETB, "x95b-setB", device, deadline, stage1_must_exist=True)
            else:
                run_n3("hushem", SETB, "x95b-setB", device, deadline)
        elif name == "session-e":
            if stage1_dir is None:
                raise ValueError("session-e needs --stage1-dir (the first run's stage1)")
            run_kilic_cal(
                "smids", SETB, "x95b-smidsB", device, repeats=E_REPEATS, deadline=deadline
            )
            run_ilhan_cal(
                "smids",
                "hushem",
                SETB,
                "x95b-smidsB",
                device,
                repeats=E_REPEATS,
                deadline=deadline,
                stage1_dir=stage1_dir,
            )
        else:
            raise ValueError(name)
    except DeadlineReachedError:
        log.warning("Deadline reached: finished folds are saved; re-run to continue.")
        return
    log.info("=== %s COMPLETE", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", choices=SESSIONS)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage1-dir", type=Path, default=None)
    ap.add_argument("--member", choices=["n2", "n3"], default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_session(args.session, args.hours, args.device, args.stage1_dir, args.member)


if __name__ == "__main__":
    main()
