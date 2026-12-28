"""AniFA: invariance and correctness tests (synthetic images; offline)."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from spermtriage.method.analysis import confident_learning, mcnemar_exact
from spermtriage.method.canonical import (
    N_VIEWS,
    frame_weights,
    head_mask,
    moment_frame,
    rotate_image,
    sample_views,
)
from spermtriage.method.classify import Inputs, deep_lr, fit_predict, shape_svm
from spermtriage.method.shape import FEATURE_NAMES, shape_features
from spermtriage.models.heads import Classifier


def pear(size: int = 131, angle: float = 0.3, seed: int = 0) -> np.ndarray:
    """A dark pear-shaped 'head' with a thin 'tail' on a light background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2
    x, y = xx - c, yy - c
    u = math.cos(angle) * x + math.sin(angle) * y
    v = -math.sin(angle) * x + math.cos(angle) * y
    half_width = 9 + 5 * np.clip((u + 22) / 44, 0, 1)  # wider at one end: pear shape
    head = (np.abs(u) <= 22) & (np.abs(v) <= half_width * np.sqrt(np.clip(1 - (u / 23) ** 2, 0, 1)))
    tail = (u < -22) & (u > -60) & (np.abs(v) < 1.2)
    img = np.full((size, size, 3), (235, 200, 215), float)
    img[head] = (90, 30, 110)
    img[tail] = (160, 120, 160)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_mask_finds_head_not_tail():
    img = pear()
    mask = head_mask(img)
    fr = moment_frame(mask)
    assert fr.mask_found and 800 < mask.sum() < 2500
    assert fr.anisotropy > 0.3


@pytest.mark.parametrize("angle,flip", [(0.7, False), (2.1, True), (4.4, False)])
def test_frame_is_equivariant_and_anisotropy_invariant(angle, flip):
    img = pear()
    f0 = moment_frame(head_mask(img))
    f1 = moment_frame(head_mask(rotate_image(img, angle, flip)))
    assert f1.anisotropy == pytest.approx(f0.anisotropy, abs=0.03)


@pytest.mark.parametrize("angle,flip", [(0.7, False), (2.1, True), (5.0, True)])
def test_shape_descriptors_are_invariant(angle, flip):
    img = pear()
    a = shape_features(img, head_mask(img))
    t = rotate_image(img, angle, flip)
    b = shape_features(t, head_mask(t))
    assert len(a) == len(FEATURE_NAMES)
    # Discretisation of a rotated raster changes pixel counts slightly; compare relative error
    # on the well-conditioned descriptors.
    rel = np.abs(a - b) / (np.abs(a) + 1e-3)
    assert np.median(rel) < 0.05


def test_frame_weights_limits_and_normalisation():
    w_inf = frame_weights(np.array([0.5, 0.0]), math.inf)
    assert np.allclose(w_inf.sum(1), 1) and np.count_nonzero(w_inf[0]) == 4
    w0 = frame_weights(np.array([0.9]), 0.0)
    assert np.allclose(w0, 1 / N_VIEWS)
    w = frame_weights(np.array([0.1, 0.8]), 4.0)
    # More anisotropic heads put more weight on major-axis views.
    assert w[1, 0] > w[0, 0]


@pytest.mark.parametrize("angle,flip", [(0.9, False), (3.3, True)])
def test_frame_averaged_features_are_rotation_invariant(angle, flip):
    """The invariance test the method claims: features averaged over the weighted frame of a
    rotated (and mirrored) input match those of the original."""
    torch.manual_seed(0)
    net = Classifier.build("resnet50", 4, 96, dropout=0.0, pretrained=False).eval()
    img = pear()

    def averaged(x: np.ndarray) -> np.ndarray:
        fr = moment_frame(head_mask(x))
        views = sample_views(x, fr, window=131, out_size=96)
        with torch.no_grad():
            f = net.features(views).numpy()
        return frame_weights(np.array(fr.anisotropy), 1.0) @ f

    a, b = averaged(img), averaged(rotate_image(img, angle, flip))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.98

    # Without the frame (raw input), the same network is far from invariant.
    def raw(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net.features(torch.from_numpy(x).permute(2, 0, 1)[None].contiguous()).numpy()[0]

    ra, rb = raw(img), raw(rotate_image(img, angle, flip))
    assert cos > float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def test_mcnemar_exact_matches_binomial():
    a = np.array([True] * 3 + [False] * 0 + [True] * 10)
    b = np.array([False] * 3 + [True] * 10)
    bb, cc, p = mcnemar_exact(a, b)
    assert (bb, cc) == (3, 0) and p == pytest.approx(0.25)


def test_confident_learning_flags_flipped_labels():
    rng = np.random.default_rng(0)
    n, k = 600, 3
    true = rng.integers(0, k, n)
    proba = np.full((n, k), 0.05)
    proba[np.arange(n), true] = 0.9
    labels = true.copy()
    flipped = rng.choice(n, 30, replace=False)
    labels[flipped] = (labels[flipped] + 1) % k
    res = confident_learning(proba, labels)
    assert res["n_suspected_label_issues"] == 30
    assert set(res["suspect_rows"]) == set(flipped.tolist())


def test_stacked_fit_predict_on_separable_synthetic_data():
    rng = np.random.default_rng(0)
    n, d = 120, 16
    y = np.repeat(np.arange(3), n // 3)
    canon = rng.normal(0, 1, (n, 8, d)) + y[:, None, None] * 1.5
    shape = rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None]
    inp = Inputs(y=y, anisotropy=rng.uniform(0, 1, n), canon=canon, shape=shape)
    idx = rng.permutation(n)
    res = fit_predict([deep_lr("canon", Cs=[0.1]), shape_svm()], inp, idx[:90], idx[90:], k=3)
    assert res.proba.shape == (30, 3) and np.allclose(res.proba.sum(1), 1)
    assert (res.proba.argmax(1) == y[idx[90:]]).mean() > 0.9
    assert "stack" in res.inner_acc and "beta" in res.selected["deep_canon"]


def test_cbam_resnet50_backbone_shapes():
    from spermtriage.method.gpu_baselines import CBAM, cbam_resnet50

    x = torch.randn(2, 64, 8, 8)
    assert CBAM(64)(x).shape == x.shape
    net = Classifier(cbam_resnet50(pretrained=False), 3, 64, backbone_key="cbam_resnet50")
    assert net(torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)).shape == (2, 3)


def test_view_feature_extraction_resumes_from_checkpoint(tiny_project, tiny_spec):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method.features import cache_dir, frames_and_shape, view_features

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    frames, shape = frames_and_shape("tiny")
    assert shape.shape == (36, len(FEATURE_NAMES))
    full = view_features("tiny", "tiny_test", True, frames, checkpoint_every=10)
    assert full.shape[:2] == (36, 8)
    # Simulate a crash after 20 images: only the checkpoint survives.
    final = cache_dir() / "tiny__tiny_test__canon.npy"
    partial = cache_dir() / "tiny__tiny_test__canon.partial.npy"
    np.save(partial, full[:20])
    final.unlink()
    resumed = view_features("tiny", "tiny_test", True, frames, checkpoint_every=10)
    assert np.allclose(resumed, full, atol=1e-5) and not partial.exists()


def test_capped_pca_on_tiny_training_sets():
    from spermtriage.method.classify import CappedPCA

    X = np.random.default_rng(0).normal(size=(20, 50))
    assert CappedPCA(n_components=64).fit_transform(X).shape == (20, 19)
    assert CappedPCA(n_components=8).fit(X).n_components_ == 8


# --------------------------------------------------------------------------- 95% push
@pytest.mark.parametrize("angle,flip", [(0.7, False), (2.1, True), (5.0, True)])
def test_extended_shape_descriptors_are_invariant(angle, flip):
    from spermtriage.method.shape2 import FEATURE_NAMES as NAMES2
    from spermtriage.method.shape2 import extended_shape_features

    img = pear()
    a = extended_shape_features(img, head_mask(img))
    t = rotate_image(img, angle, flip)
    b = extended_shape_features(t, head_mask(t))
    assert len(a) == len(NAMES2) and np.all(np.isfinite(a))
    rel = np.abs(a - b) / (np.abs(a) + 1e-3)
    assert np.median(rel[len(FEATURE_NAMES) :]) < 0.05


def test_elliptic_fourier_amplitudes():
    """Circle = pure first harmonic; an ellipse's amplitudes (arc-length parameterised, so
    odd higher harmonics are non-zero) are exactly invariant to rotation, scale, traversal
    direction and starting point."""
    from spermtriage.method.shape2 import efd_amplitudes

    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = efd_amplitudes(np.stack([10 * np.cos(t), 10 * np.sin(t)], axis=1), 3)
    assert circle == pytest.approx([1, 1, 0, 0, 0, 0], abs=1e-6)
    ellipse = np.stack([3 + 20 * np.cos(t), -4 + 8 * np.sin(t)], axis=1)
    rot = np.array([[np.cos(0.8), -np.sin(0.8)], [np.sin(0.8), np.cos(0.8)]])
    ref = efd_amplitudes(ellipse, 6)
    assert ref[2:4] == pytest.approx([0, 0], abs=1e-6) and ref[4] > 0.05
    for other in (2.5 * ellipse @ rot.T, ellipse[::-1], np.roll(ellipse, 77, axis=0)):
        assert np.allclose(efd_amplitudes(other, 6), ref, atol=1e-9)


def test_shape2_learners_fit_with_signature_pca_inside_the_fold():
    from spermtriage.method.classify import shape2_lr, shape2_svm
    from spermtriage.method.shape2 import FEATURE_NAMES as NAMES2

    rng = np.random.default_rng(0)
    n = 90
    y = np.repeat(np.arange(3), n // 3)
    shape2 = rng.normal(0, 1, (n, len(NAMES2))) + y[:, None]
    inp = Inputs(y=y, anisotropy=np.zeros(n), extra={"shape2": shape2})
    idx = rng.permutation(n)
    for learner in (shape2_svm(), shape2_lr()):
        res = fit_predict([learner], inp, idx[:70], idx[70:], k=3)
        assert (res.proba.argmax(1) == y[idx[70:]]).mean() > 0.9
        assert res.selected[learner.name]["n_sig"] in (8, 16)


def test_other_backbone_views_are_frame_averaged_like_canon():
    from spermtriage.method.classify import deep_matrix

    rng = np.random.default_rng(0)
    views = rng.normal(size=(5, 8, 4))
    inp = Inputs(y=np.zeros(5, int), anisotropy=rng.uniform(0, 1, 5), canon=views)
    inp.extra["canon@other"] = views
    idx = np.arange(5)
    assert np.allclose(
        deep_matrix(inp, idx, "canon@other", 1.0), deep_matrix(inp, idx, "canon", 1.0)
    )
    assert "beta" in deep_lr("canon@other").grid


def test_near_duplicate_signals_and_training_fold_purge():
    from spermtriage.method.leakage import pairs_from_signals, purge_train

    rng = np.random.default_rng(0)
    feats = rng.normal(size=(6, 32))
    feats[1] = feats[0] + 0.01 * rng.normal(size=32)  # re-encoded copy of image 0
    canon = rng.normal(size=(6, 32))
    canon[5] = canon[4]  # same cell, rotated: only the canonical views agree
    dhash = rng.integers(0, 2**63, size=6, dtype=np.uint64)  # unrelated: Hamming about 32
    dhash[3] = dhash[2] ^ np.uint64(0b111)  # 2 and 3: Hamming distance 3
    pairs = pairs_from_signals(dhash, feats, canon)
    assert {tuple(p) for p in pairs.tolist()} == {(0, 1), (2, 3), (4, 5)}
    train, test = np.array([1, 2, 4, 5]), np.array([0, 3])
    # 1 is a copy of test image 0 and 2 a copy of test image 3; 4 and 5 only copy each other.
    assert purge_train(train, test, pairs).tolist() == [4, 5]
    assert purge_train(train, test, np.zeros((0, 2), dtype=np.int64)).tolist() == train.tolist()


@pytest.mark.slow
def test_finetune_on_canonical_views_cpu_smoke(tiny_project, tiny_spec):
    """H4 pipeline end to end on CPU: view bank, LLRD groups, one fold, outputs written."""
    from dataclasses import replace

    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method.experiment import outer_splits
    from spermtriage.method.finetune_canon import (
        FTConfig,
        canonical_view_bank,
        config_hash,
        ensemble_weight,
        finetune_canon,
        layerwise_param_groups,
    )
    from spermtriage.method.folds import FoldMismatchError, table_from_splits, write_folds

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    bank = canonical_view_bank("tiny")
    assert bank.shape[:2] == (36, 8) and bank.dtype == np.uint8
    cfg = FTConfig(
        backbone="tiny_test",
        batch_size=8,
        warmup_epochs=1,
        max_epochs=1,
        min_epochs=1,
        pretrained=False,
        amp=False,
    )
    # Folds are read only from a pin: an unpinned fold set stops everything.
    with pytest.raises(FoldMismatchError):
        finetune_canon("tiny", tag="smoke", cfg=cfg, repeats=1, device="cpu", folds=1)
    with pytest.raises(ValueError, match="different dataset"):
        finetune_canon("tiny", tag="smoke", cfg=cfg, device="cpu", init_from="tiny")
    write_folds(
        "tiny", "seeds20251005-20251009", table_from_splits("tiny", outer_splits("tiny", 5))
    )
    out = finetune_canon(
        "tiny", tag="smoke", cfg=cfg, repeats=1, device="cpu", purge=False, folds=1
    )
    pred = pd.read_csv(out / "ft_canon_tiny_test__predictions.csv")
    val = pd.read_csv(out / "ft_canon_tiny_test__val.csv")
    probs = pred.filter(like="prob_").to_numpy()
    assert len(pred) > 0 and np.allclose(probs.sum(1), 1, atol=1e-4)
    assert not set(pred["image_id"]) & set(val["image_id"])
    meta = json.loads((out / "ft_canon_tiny_test__outer_meta.json").read_text())
    assert meta["folds"] == "seeds20251005-20251009" and len(meta["folds_sha256"]) == 64
    fold = meta["fold_results"][0]
    assert fold["code_commit"] and len(fold["val_index"]) == fold["n_val"]
    ids = manifest["image_id"].to_numpy()
    assert set(ids[fold["val_index"]]) == set(val["image_id"])
    # Checkpoints are keyed by the configuration: a changed setting never reuses them.
    assert config_hash(cfg) != config_hash(replace(cfg, max_epochs=2))
    key = f"ft_canon_tiny_test__{config_hash(cfg)}__seeds20251005-20251009__purge0__outer"
    assert (out / "_parts" / key).is_dir()

    vit = Classifier.build("dinov2_vits14", 3, 224, pretrained=False)
    groups = layerwise_param_groups(vit, 1e-4, 0.5, 0.05)
    rates = sorted({g["lr"] for g in groups})
    assert rates[-1] == pytest.approx(1e-3) and rates[0] == pytest.approx(1e-4 * 0.5**12)
    n_params = sum(len(g["params"]) for g in groups)
    assert n_params == len(list(vit.parameters()))

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    good = np.full((200, 3), 0.1)
    good[np.arange(200), y] = 0.8
    noise = rng.dirichlet(np.ones(3), 200)
    assert ensemble_weight(good, noise, y) >= 0.9


def test_view_pooled_lr_and_concat_svm_on_synthetic_data():
    from spermtriage.method.classify import ViewPooledLR, concat_svm, view_pooled_lr

    rng = np.random.default_rng(0)
    n, d = 120, 16
    y = np.repeat(np.arange(3), n // 3)
    canon = rng.normal(0, 1, (n, 8, d)) + y[:, None, None] * 1.5
    shape = rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None]
    inp = Inputs(y=y, anisotropy=rng.uniform(0, 1, n), canon=canon, shape=shape)
    idx = rng.permutation(n)
    for learner in (view_pooled_lr(), concat_svm()):
        res = fit_predict([learner], inp, idx[:90], idx[90:], k=3)
        assert np.allclose(res.proba.sum(1), 1)
        assert (res.proba.argmax(1) == y[idx[90:]]).mean() > 0.9
    # Pooling with uniform weights does not depend on the order of the views.
    X = np.hstack([canon.reshape(n, -1), np.full((n, 8), 1 / 8)])
    model = ViewPooledLR(C=0.1).fit(X, y)
    perm = np.hstack([canon[:, ::-1].reshape(n, -1), np.full((n, 8), 1 / 8)])
    assert np.allclose(model.predict_proba(X), model.predict_proba(perm))


def test_certifiability_floor_and_coverage_curve():
    from spermtriage.evaluation.selective import clopper_pearson_upper
    from spermtriage.method.selective95 import coverage_at, coverage_curve, min_certifiable_n

    m = min_certifiable_n(590)
    d = 0.05 / math.ceil(math.log2(590))
    assert clopper_pearson_upper(0, m, d) < 0.05 <= clopper_pearson_upper(0, m - 1, d)
    assert min_certifiable_n(34) == 35  # HuSHeM-sized calibration splits: nothing certifiable
    pred = pd.DataFrame(
        {
            "label_idx": [0, 0, 1, 1],
            "pred": [0, 1, 1, 1],
            "prob_0": [0.99, 0.6, 0.2, 0.05],
            "prob_1": [0.01, 0.4, 0.8, 0.95],
        }
    )
    curve = coverage_curve(pred)
    assert curve.selective_accuracy.iloc[-1] == pytest.approx(0.75)
    assert coverage_at(pred, 0.95) == pytest.approx(0.75)


def test_requirements_find_every_learner_input():
    from spermtriage.method.experiment import requirements

    need_d4, extra, shape2 = requirements(["concat_svm_vitb", "anifa_vitl", "anifa_shape2"])
    assert not need_d4 and shape2
    assert extra == ["dinov2_vitb14", "dinov2_vitl14"]
    assert requirements(["anifa_unanchored_d4"])[0]


def test_cl_pruning_drops_flipped_training_labels():
    from spermtriage.method.classify import CLPruned, svm_model

    rng = np.random.default_rng(0)
    n = 300
    y = np.repeat(np.arange(3), n // 3)
    X = rng.normal(0, 1, (n, 5)) + 3 * y[:, None]
    noisy = y.copy()
    flipped = rng.choice(n, 15, replace=False)
    noisy[flipped] = (noisy[flipped] + 1) % 3
    model = CLPruned(svm_model({"C": 1.0, "gamma": "scale"}, 0), seed=0).fit(X, noisy)
    assert 10 <= model.n_pruned_ <= 30
    assert (model.predict(X) == y).mean() > 0.95


def test_mask_background_keeps_head_and_flattens_the_rest():
    from spermtriage.method.experiment import requirements
    from spermtriage.method.features import mask_background

    img = pear()
    out = mask_background(img)
    mask = head_mask(img)
    assert np.array_equal(out[mask], img[mask])
    far = np.ones_like(mask)
    far[20:-20, 20:-20] = False  # image border, far from the central head
    assert len(np.unique(out[far].reshape(-1, 3), axis=0)) == 1
    assert requirements(["concat_svm_mask"])[1] == ["dinov2_vits14+mask"]


def test_concat_svm_ablation_variants_fit():
    from spermtriage.method.classify import concat_svm

    rng = np.random.default_rng(1)
    n, d = 90, 12
    y = np.repeat(np.arange(3), n // 3)
    canon = rng.normal(0, 1, (n, 8, d)) + 2 * y[:, None, None]
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, n),
        canon=canon,
        d4=canon,
        raw=canon[:, 0],
        shape=rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None],
    )
    idx = rng.permutation(n)
    for learner in (
        concat_svm("canon", with_shape=False),
        concat_svm("canon_single"),
        concat_svm("d4"),
        concat_svm("raw"),
    ):
        res = fit_predict([learner], inp, idx[:70], idx[70:], k=3)
        assert (res.proba.argmax(1) == y[idx[70:]]).mean() > 0.8, learner.name
    assert concat_svm("raw").grid["beta"] == [math.inf]
    assert concat_svm("canon").name == "concat_svm_canon"


def test_h8_ensemble_weight_chosen_inside_training_fold(tiny_project, tiny_spec, monkeypatch):
    from sklearn.model_selection import train_test_split

    from spermtriage.config import project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import ensemble95
    from spermtriage.method.experiment import outer_splits

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    n = len(y)
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, n),
        canon=rng.normal(0, 1, (n, 8, 6)) + 2 * y[:, None, None],
        shape=rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None],
    )
    monkeypatch.setattr(ensemble95, "load_inputs", lambda *a, **k: inp)
    monkeypatch.setattr(ensemble95, "near_duplicate_pairs", lambda ds: np.zeros((0, 2), int))
    out = project_root() / "results" / "method" / "x95" / "tiny"
    out.mkdir(parents=True)

    def frame(idx, proba, r, k):
        return pd.DataFrame(
            {
                "image_id": manifest["image_id"].to_numpy()[idx],
                "repeat": r,
                "fold": k,
                "label_idx": y[idx],
                "pred": proba.argmax(1),
                **{f"prob_{c}": proba[:, c] for c in range(3)},
            }
        )

    uniform = np.full((n, 3), 1 / 3)  # an uninformative "fine-tuned" model
    good = np.eye(3)[y] * 0.9 + 0.1 / 3  # an accurate CPU method
    val_rows, test_rows, cpu_rows = [], [], []
    for r, k, tr, te in outer_splits("tiny", 1):
        _, val = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=r * 10 + k)
        val_rows.append(frame(val, uniform[val], r, k))
        test_rows.append(frame(te, uniform[te], r, k))
        cpu_rows.append(frame(te, good[te], r, k))
    pd.concat(val_rows).to_csv(out / "ft__val.csv", index=False)
    pd.concat(test_rows).to_csv(out / "ft__predictions.csv", index=False)
    pd.concat(cpu_rows).to_csv(out / "anifa__predictions.csv", index=False)
    w = ensemble95.h8_ensemble("tiny", "anifa", "ft", inner_k=3, repeats=1)
    assert len(w) == 5 and (w.w_cpu >= 0.9).all()  # the useless member gets ~no weight
    pred = pd.read_csv(out / "ens_anifa__ft__predictions.csv")
    assert len(pred) == n and (pred.pred == pred.label_idx).all()


def test_tuned_joint_svm_reduces_to_concat_svm_at_unit_weights():
    from sklearn.svm import SVC

    from spermtriage.method.classify import ScaledGammaSVC, concat_svm, concat_svm_tuned

    rng = np.random.default_rng(2)
    n, d = 90, 12
    y = np.repeat(np.arange(3), n // 3)
    X = rng.normal(0, 1, (n, 7)) + y[:, None]
    assert np.allclose(
        ScaledGammaSVC(C=3.0).fit(X, y).decision_function(X),
        SVC(C=3.0, gamma="scale").fit(X, y).decision_function(X),
    )
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, n),
        canon=rng.normal(0, 1, (n, 8, d)) + y[:, None, None],
        shape=rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None],
    )
    idx = rng.permutation(n)
    base, tuned = concat_svm(), concat_svm_tuned()
    hp = {"n_pca": 8, "C": 10.0, "gamma": "scale", "beta": 0.0}
    hp_t = {**hp, "shape_weight": 1.0, "gamma_mult": 1.0}
    pa = base.model(hp, 0).fit(base.features(inp, idx[:70], hp), y[idx[:70]])
    pb = tuned.model(hp_t, 0).fit(tuned.features(inp, idx[:70], hp_t), y[idx[:70]])
    xa, xb = base.features(inp, idx[70:], hp), tuned.features(inp, idx[70:], hp_t)
    assert np.allclose(pa.predict_proba(xa), pb.predict_proba(xb), atol=1e-8)
    assert len(tuned.combos()) == 162


def test_experiment_run_resumes_from_fold_checkpoints(tiny_project, tiny_spec, monkeypatch):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import experiment

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, len(y)),
        shape=rng.normal(0, 1, (len(y), len(FEATURE_NAMES))) + y[:, None],
    )
    monkeypatch.setattr(experiment, "load_inputs", lambda *a, **k: inp)
    monkeypatch.setattr(experiment, "_log_experiment", lambda *a, **k: None)
    calls = []
    real = experiment.fit_predict
    monkeypatch.setattr(experiment, "fit_predict", lambda *a, **k: calls.append(1) or real(*a, **k))
    out = experiment.run("tiny", ["shape_only"], "resume", repeats=1, inner_k=3)
    first = pd.read_csv(out / "shape_only__predictions.csv")
    assert len(calls) == 5
    # Crash after fold 2: the final outputs and the last two checkpoints are gone.
    (out / "shape_only__outer_meta.json").unlink()
    parts = sorted((out / "_parts").glob("*/*.json"))
    for p in parts[3:]:
        p.unlink()
    experiment.run("tiny", ["shape_only"], "resume", repeats=1, inner_k=3)
    assert len(calls) == 7  # only the two missing folds were recomputed
    again = pd.read_csv(out / "shape_only__predictions.csv")
    pd.testing.assert_frame_equal(first, again)


def test_selective_run_writes_certified_coverage(tiny_project, tiny_spec, monkeypatch):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import selective95

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, len(y)),
        shape=rng.normal(0, 1, (len(y), len(FEATURE_NAMES))) + 3 * y[:, None],
    )
    monkeypatch.setattr(selective95, "load_inputs", lambda *a, **k: inp)
    # Same-class "twins" (0, 1), (2, 3), ...: the calibration split must be purged against its
    # fit part even when the test-fold purge is off.
    twins = np.array([(i, i + 1) for i in range(0, len(y) - 1, 2) if y[i] == y[i + 1]])
    monkeypatch.setattr(selective95, "near_duplicate_pairs", lambda ds: twins)
    folds = selective95.selective_run("tiny", "shape_only", inner_k=3, repeats=1, purge=False)
    assert len(folds) == 5
    assert folds.n_fit_purged_against_calib.sum() > 0
    # 36 images -> ~6 calibration images per fold: nothing can be certified, by either rule.
    assert (folds.min_certifiable_n > folds.n_calib).all() and (folds.coverage == 0).all()
    assert (folds.ltt_coverage == 0).all() and np.isinf(folds.ltt_threshold).all()
    again = selective95.selective_run("tiny", "shape_only", inner_k=3, repeats=1, purge=False)
    pd.testing.assert_frame_equal(folds, again)  # resumed from the fold checkpoints


def test_fit_predict_returns_training_oof_and_crossfit_run(tiny_project, tiny_spec, monkeypatch):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import selective95

    rng = np.random.default_rng(0)
    n = 90
    y = np.repeat(np.arange(3), n // 3)
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, n),
        canon=rng.normal(0, 1, (n, 8, 8)) + y[:, None, None],
        shape=rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None],
    )
    idx = rng.permutation(n)
    single = fit_predict([shape_svm()], inp, idx[:60], idx[60:], k=3)
    stack = fit_predict([deep_lr("canon", Cs=[0.1]), shape_svm()], inp, idx[:60], idx[60:], k=3)
    for res in (single, stack):
        assert res.oof is not None and res.oof.shape == (60, 3)
        assert np.allclose(res.oof.sum(1), 1)

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    yt = manifest["label_idx"].to_numpy()
    tiny = Inputs(
        y=yt,
        anisotropy=rng.uniform(0, 1, len(yt)),
        shape=rng.normal(0, 1, (len(yt), len(FEATURE_NAMES))) + 3 * yt[:, None],
    )
    monkeypatch.setattr(selective95, "load_inputs", lambda *a, **k: tiny)
    monkeypatch.setattr(selective95, "near_duplicate_pairs", lambda ds: np.zeros((0, 2), int))
    folds = selective95.crossfit_run("tiny", "shape_only", inner_k=3, repeats=1, reference_tag=None)
    assert len(folds) == 5 and (folds.n_calib > 20).all()


def test_agreement_deferral_scores_and_pipeline(tiny_project, tiny_spec, monkeypatch):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import selective95

    a = pd.DataFrame({"pred": [0, 1, 2], "label_idx": [0, 1, 1], "confidence": [0.9, 0.6, 0.8]})
    b = pd.DataFrame({"pred": [0, 2, 2], "label_idx": [0, 1, 1], "confidence": [0.7, 0.9, 0.5]})
    score, correct = selective95.agreement_scores(a, b)
    assert np.allclose(score, [0.7, -1.0, 0.5]) and correct.tolist() == [True, True, False]

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, len(y)),
        canon=rng.normal(0, 1, (len(y), 8, 6)) + 2 * y[:, None, None],
        shape=rng.normal(0, 1, (len(y), len(FEATURE_NAMES))) + 3 * y[:, None],
    )
    monkeypatch.setattr(selective95, "load_inputs", lambda *a, **k: inp)
    monkeypatch.setattr(selective95, "near_duplicate_pairs", lambda ds: np.zeros((0, 2), int))
    for m in ("shape_only", "anifa"):
        selective95.selective_run("tiny", m, inner_k=3, repeats=1, purge=False)
        selective95.crossfit_run("tiny", m, inner_k=3, repeats=1, reference_tag=None)
    for kind in ("selective", "crossfit"):
        folds = selective95.agreement_sgr("tiny", "shape_only", "anifa", kind=kind)
        assert len(folds) == 5 and folds.agreement_rate.between(0, 1).all()


def test_report95_summary_paired_tests_and_screen_summary(tiny_project, tiny_spec):
    import json

    from spermtriage.config import project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method.report95 import holm_family, paired, summarise
    from spermtriage.method.run_95 import screen_summary

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    out = project_root() / "results" / "method" / "t" / "tiny"
    out.mkdir(parents=True)
    for name, flip in (("good", 0.05), ("bad", 0.4)):
        rows = []
        for r in range(2):
            for k in range(5):
                idx = np.arange(k, len(y), 5)
                pred = np.where(rng.random(len(idx)) < flip, (y[idx] + 1) % 3, y[idx])
                proba = np.full((len(idx), 3), 0.1)
                proba[np.arange(len(idx)), pred] = 0.8
                rows.append(
                    pd.DataFrame(
                        {
                            "image_id": manifest["image_id"].to_numpy()[idx],
                            "repeat": r,
                            "fold": k,
                            "label_idx": y[idx],
                            "pred": pred,
                            **{f"prob_{c}": proba[:, c] for c in range(3)},
                        }
                    )
                )
        pd.concat(rows).to_csv(out / f"{name}__predictions.csv", index=False)
    table = summarise("tiny", [("good", "t", "good"), ("bad", "t", "bad")])
    assert table.acc_mean.iloc[0] > table.acc_mean.iloc[1] and (table.n_folds == 10).all()
    comps = holm_family([paired("tiny", ("good", "t", "good"), [("bad", "t", "bad")])])
    assert comps.diff_pts.iloc[0] < 0 and comps.p_holm.iloc[0] >= comps.p.iloc[0]
    assert comps.mcnemar_b_c.iloc[0].count("/") == 2  # one b/c pair per repeat

    screen = project_root() / "results" / "method" / "x95-screen" / "tiny"
    screen.mkdir(parents=True)
    folds = [{"inner_acc": {"m": 0.8, "stack": 0.9}, "inner_logloss": {"m": 0.5, "stack": 0.3}}] * 2
    (screen / "x__inner_meta.json").write_text(
        json.dumps({"method": "x", "seconds": 60, "folds": folds})
    )
    s = screen_summary("tiny")
    assert s.inner_acc.iloc[0] == pytest.approx(90) and s.inner_logloss.iloc[0] == pytest.approx(
        0.3
    )


def test_fusion_rules_and_diversity():
    from spermtriage.method.fusion92 import (
        gate_threshold,
        gated,
        linear_pool,
        log_pool,
        majority_vote,
        margin,
        yule_q,
    )

    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    b = np.array([[0.4, 0.5, 0.1], [0.2, 0.2, 0.6]])
    c = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
    assert np.allclose(linear_pool([a, b]), (a + b) / 2)
    lp = log_pool([a, b])
    assert np.allclose(lp.sum(1), 1) and lp[0].argmax() == np.sqrt(a[0] * b[0]).argmax()
    # A confident veto: one member gives ~0 to the class the others like.
    veto = np.array([[1e-9, 0.5, 0.5 - 1e-9]])
    assert log_pool([np.array([[0.9, 0.05, 0.05]]), veto])[0].argmax() != 0
    assert majority_vote([a, b, c]).argmax(1).tolist() == [0, 2]
    assert majority_vote([a, b]).argmax(1).tolist() == linear_pool([a, b]).argmax(1).tolist()
    trust = np.array([True, False])
    g = gated(a, [b, c], trust)
    assert np.allclose(g[0], a[0]) and np.allclose(g[1], (b[1] + c[1]) / 2)
    assert np.allclose(margin(a), [0.5, 0.7])
    m = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    ok = np.array([True, True, True, False, False])
    assert gate_threshold(m, ok, 0.95) == pytest.approx(0.7)
    assert gate_threshold(m, ~ok, 0.95) == float("inf")
    x = np.array([True, True, False, False])
    assert yule_q(x, x) == pytest.approx(1.0) and yule_q(x, ~x) == pytest.approx(-1.0)


def test_pinned_folds_roundtrip_and_tamper_detection(tiny_project, tiny_spec):
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import folds
    from spermtriage.method.experiment import outer_splits

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    computed = outer_splits("tiny", 5, 777)
    table = folds.table_from_splits("tiny", computed)
    folds.write_folds("tiny", folds.seeds_name(777), table)
    pinned = outer_splits("tiny", 5, 777)  # now read from the CSV
    assert [(r, k) for r, k, _, _ in pinned] == [(r, k) for r, k, _, _ in computed]
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(pinned, computed, strict=True))
    assert len(outer_splits("tiny", 2, 777)) == 10
    # Tampering with one assignment is caught by the hash.
    path = folds.folds_path("tiny", folds.seeds_name(777))
    t = pd.read_csv(path)
    swap = t.index[(t.repeat == 0) & (t.fold == 0)][0], t.index[(t.repeat == 0) & (t.fold == 1)][0]
    t.loc[list(swap), "fold"] = t.loc[list(swap)[::-1], "fold"].to_numpy()
    t.to_csv(path, index=False)
    with pytest.raises(folds.FoldMismatchError):
        folds.load_splits("tiny", folds.seeds_name(777))
    with pytest.raises(folds.FoldMismatchError):
        folds.write_folds("tiny", folds.seeds_name(777), t)


@pytest.mark.slow
def test_gpu92_session_cpu_smoke(tiny_project, tiny_spec, monkeypatch):
    """Session A code end to end on CPU: pinned + hash-checked folds, purge, both pipelines,
    instrumentation shapes, resume, deadline, and tamper detection before training."""
    import torch

    from spermtriage.config import TrainConfig, project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import folds, gpu92

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    # Two folds (alternating images, both classes in each) keep the CPU run short.
    ids = manifest["image_id"].to_numpy()
    folds.write_folds(
        "tiny", "smoke", pd.DataFrame({"image_id": ids, "repeat": 0, "fold": np.arange(36) % 2})
    )
    # One near-duplicate pair straddling a fold: 0 is a test image of some fold, 1 its twin.
    monkeypatch.setattr(gpu92, "near_duplicate_pairs", lambda ds: np.array([[0, 1]]))
    cfg = TrainConfig(
        batch_size=8, max_epochs=1, warmup_epochs=1, min_epochs=1, patience=1, image_size=64
    )
    x = torch.arange(16.0).view(1, 1, 4, 4)
    v = gpu92.d4_views(x)
    assert len(v) == 8 and torch.equal(v[0], x) and torch.equal(torch.rot90(v[3], 1, (-2, -1)), x)

    out = gpu92.run_kilic(
        "tiny", "smoke", "t92", purge=True, device="cpu", inner_k=3, cfg=cfg, pretrained=False
    )
    pred = pd.read_csv(out / "kilic_full__predictions.csv")
    assert len(pred) == 36 and np.allclose(pred.filter(like="prob_").sum(axis=1), 1, atol=1e-5)
    z = np.load(out / "_parts" / "kilic_full__r0f0__views.npz")
    te = z["test_index"]
    assert z["cnn_view_proba"].shape == (36, 8, 3) and z["gap_views"].shape[:2] == (36, 8)
    assert z["svm_view_proba_test"].shape == (len(te), 8, 3)
    assert not z["is_train"][te].any()
    for r, k, _tr, te_k in folds.load_splits("tiny", "smoke"):
        zk = np.load(out / "_parts" / f"kilic_full__r{r}f{k}__views.npz")
        if 0 in te_k:
            assert not zk["is_train"][1], "near-duplicate twin of a test image was trained on"
    meta = json.loads((out / "kilic_full__meta.json").read_text())
    assert meta["folds_done"] == 2 and meta["folds_sha256"] == folds._hashes()["tiny/smoke"]

    out = gpu92.run_ilhan(
        "tiny", "tiny", "smoke", "t92", purge=False, device="cpu", cfg=cfg, pretrained=False
    )
    z = np.load(out / "_parts" / "ilhan_serbes__r0f0__views.npz")
    assert z["vgg16_view_proba"].shape == (36, 8, 3) and z["googlenet_emb"].shape[0] == 36
    assert len(pd.read_csv(out / "ilhan_serbes__predictions.csv")) == 36
    # Stage 1 is cached once, shared across tags, as whole-classifier state dicts (the first
    # Kaggle notebook's format); a second tag reuses it without retraining stage 1.
    stage1_dir = project_root() / gpu92.STAGE1_DIR
    state = torch.load(stage1_dir / "tiny__googlenet.pt")
    assert any(k.startswith("backbone.") for k in state)
    assert any(k.startswith("head.") for k in state)
    seeds = []
    real = gpu92._finetune
    monkeypatch.setattr(
        gpu92, "_finetune", lambda *a, **k: seeds.append(k["seed"]) or real(*a, **k)
    )
    gpu92.run_ilhan(
        "tiny", "tiny", "smoke", "t92-other", purge=False, device="cpu", cfg=cfg, pretrained=False
    )
    assert 7 not in seeds and len(seeds) == 4  # 2 folds x 2 networks, no stage-1 fit
    # Session B's mode: a required stage 1 that is missing stops before any training.
    with pytest.raises(FileNotFoundError):
        gpu92.run_ilhan(
            "tiny",
            "tiny",
            "smoke",
            "t92-b",
            device="cpu",
            cfg=cfg,
            pretrained=False,
            stage1_dir=stage1_dir / "absent",
            stage1_must_exist=True,
        )
    with pytest.raises(ValueError, match="stage1"):
        gpu92.run_session("session-b", hours=0.01, device="cpu")

    # Resume: nothing left to do, so nothing is retrained.
    calls = []
    monkeypatch.setattr(gpu92, "_finetune", lambda *a, **k: calls.append(1))
    gpu92.run_kilic("tiny", "smoke", "t92", device="cpu", cfg=cfg, pretrained=False)
    assert calls == []
    # Deadline in the past: stops before training a new fold.
    with pytest.raises(gpu92.DeadlineReachedError):
        gpu92.run_kilic(
            "tiny", "smoke", "t92b", device="cpu", cfg=cfg, pretrained=False, deadline=0.0
        )
    # A tampered fold table stops everything before any training.
    path = folds.folds_path("tiny", "smoke")
    t = pd.read_csv(path)
    i0, i1 = t.index[t.fold == 0][0], t.index[t.fold == 1][0]  # swap two images' folds
    t.loc[[i0, i1], "fold"] = [1, 0]
    t.to_csv(path, index=False)
    with pytest.raises(folds.FoldMismatchError):
        gpu92.run_kilic("tiny", "smoke", "t92c", device="cpu", cfg=cfg, pretrained=False)
    assert calls == []


def test_confirmatory_analysis_on_synthetic_members(tiny_project, tiny_spec):
    from spermtriage.config import project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import folds
    from spermtriage.method.experiment import outer_splits
    from spermtriage.method.fusion92 import confirmatory

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    splits = outer_splits("tiny", 2, 11)
    folds.write_folds("tiny", "conf", folds.table_from_splits("tiny", splits))
    y = manifest["label_idx"].to_numpy()
    rng = np.random.default_rng(0)
    out = project_root() / "results" / "method" / "t" / "tiny"
    out.mkdir(parents=True)
    # AniFA right 70%, the CNNs right 75% with independent errors -> F1 beats each.
    for name, acc in (("anifa", 0.7), ("kilic_full", 0.75), ("ilhan_serbes", 0.75)):
        rows = []
        for r, k, _tr, te in splits:
            ok = rng.random(len(te)) < acc
            pred = np.where(ok, y[te], (y[te] + 1) % 3)
            p = np.full((len(te), 3), 0.2)
            p[np.arange(len(te)), pred] = 0.6
            rows.append(
                pd.DataFrame(
                    {
                        "image_id": manifest["image_id"].to_numpy()[te],
                        "repeat": r,
                        "fold": k,
                        "label_idx": y[te],
                        "pred": pred,
                        **{f"prob_{c}": p[:, c] for c in range(3)},
                    }
                )
            )
        pd.concat(rows).to_csv(out / f"{name}__predictions.csv", index=False)
    res = confirmatory("t", "conf", "tiny")
    assert set(res["tests"]) == {"H_A: F1 vs C2 (primary)", "H_B: F1 vs AniFA"}
    for t in res["tests"].values():
        assert t["p_holm"] >= t["p"]
    lo, hi = res["check_92"]["ci95"]
    assert lo < res["check_92"]["f1_mean"] < hi
    assert res["summary"]["F1"]["acc_mean"] > res["summary"]["AniFA"]["acc_mean"]
    assert (out / "confirmatory_result.json").exists()


def test_gscreen_shape_svm_on_views():
    """G1's learner uses the shape block (the class is in the shape descriptors only), fits
    on the plain view and applies one fitted model to every view; view 0 is the plain fit."""
    from spermtriage.method.classify import kilic_lite
    from spermtriage.method.gscreen92 import N_VIEWS, kilic_shape, svm_views

    rng = np.random.default_rng(0)
    n, d = 120, 40
    y = np.arange(n) % 4
    shape = rng.normal(size=(n, 39))
    shape[:, :4] += 8.0 * np.eye(4)[y]
    gap = rng.normal(size=(n, N_VIEWS, d)).astype(np.float16)
    tr, te = np.arange(80), np.arange(80, n)
    p, hp = svm_views(kilic_shape(d), gap, shape, y, tr, te, seed=3, inner_k=3)
    assert p.shape == (len(te), N_VIEWS, 4)
    assert np.allclose(p.sum(-1), 1)
    assert hp["n_pca"] in (32, 64, 128) and hp["C"] in (1.0, 10.0)
    assert (p[:, 0].argmax(1) == y[te]).mean() >= 0.85
    # the same fitted model on the plain test view alone
    plain = gap[:, :1].repeat(N_VIEWS, axis=1)
    p_plain, hp_plain = svm_views(kilic_shape(d), plain, shape, y, tr, te, seed=3, inner_k=3)
    assert hp_plain == hp and np.allclose(p_plain[:, 0], p[:, 0])
    # the control (no shape) cannot see the class
    c, _ = svm_views(kilic_lite("cbam_gap"), gap, shape, y, tr, te, seed=3, inner_k=3)
    assert (c[:, 0].argmax(1) == y[te]).mean() < 0.6


def test_smids_final_analysis_on_synthetic_members():
    """Confirmatory tests use only the confirmation repeats; Holm >= raw; the 92% interval
    holds the mean; leaked images are those whose twin sat in another fold on any partition."""
    from spermtriage.method.fusion92 import final_analysis, leak_flags

    rng = np.random.default_rng(1)
    n, reps = 100, 5
    ids = [f"i{j}" for j in range(n)]
    y = np.arange(n) % 3
    rows = []
    for r in range(reps):
        fold = rng.permutation(np.arange(n) % 5)
        rows.append(pd.DataFrame({"repeat": r, "fold": fold, "image_id": ids, "label_idx": y}))
    keys = pd.concat(rows, ignore_index=True).sort_values(["repeat", "fold", "image_id"])
    keys = keys.reset_index(drop=True)
    yk = keys["label_idx"].to_numpy()
    probs = {}
    for name, acc in (("anifa", 0.8), ("kilic_full", 0.85), ("ilhan_serbes", 0.85)):
        ok = rng.random(len(keys)) < acc
        pred = np.where(ok, yk, (yk + 1) % 3)
        p = np.full((len(keys), 3), 0.2)
        p[np.arange(len(keys)), pred] = 0.6
        probs[name] = p
    alt = rng.integers(0, 5, len(keys))
    cols = zip(keys["repeat"], keys["image_id"], keys["fold"], strict=True)
    part_a = {(r, i): int(f) for r, i, f in cols}
    part_b = {(r, i): 0 for r, i in part_a}  # everything in one fold: never leaks
    pairs = [("i0", "i1"), ("i2", "i3")]
    leak = leak_flags(keys, [part_a, part_b], pairs)
    for (a, b), r in itertools.product(pairs, range(reps)):
        expect = part_a[(r, a)] != part_a[(r, b)]
        sel = (keys["repeat"] == r) & keys["image_id"].isin([a, b])
        assert (leak[sel.to_numpy()] == expect).all()
    assert leak.sum() <= 4 * reps
    res = final_analysis(keys, probs, alt, leak, n)
    for family in ("tests", "sensitivity_cnn_partition_grouping"):
        for t in res[family].values():
            assert t["p_holm"] >= t["p"]
            assert len(t["mcnemar_b_c"].split("; ")) == 4  # confirmation repeats only
    chk = res["check_92"]
    assert chk["ci95"][0] < chk["f1_mean"] < chk["ci95"][1]
    assert [r["seen"] for r in res["mcnemar_per_repeat_exact"]["F1 vs C2"]] == [True] + [False] * 4
    desc = res["descriptive"]
    assert desc["F1"]["confirm_acc_mean"] > desc["AniFA"]["confirm_acc_mean"]


def test_g2_check_on_synthetic_instrumentation(tiny_project, tiny_spec):
    """G2 = AniFA + the 8-view means of both CNN members; the plain F1 must equal the saved
    confirmatory F1; saved view 0 must reproduce the reported predictions."""
    from spermtriage.config import project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import folds
    from spermtriage.method.experiment import outer_splits
    from spermtriage.method.fusion92 import confirmatory
    from spermtriage.method.gscreen92 import g2_check

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    splits = outer_splits("tiny", 2, 11)
    folds.write_folds("tiny", "conf", folds.table_from_splits("tiny", splits))
    y = manifest["label_idx"].to_numpy()
    n = len(y)
    rng = np.random.default_rng(0)
    out = project_root() / "results" / "method" / "x92-confirmA" / "tiny"
    (out / "_parts").mkdir(parents=True)
    (out / "kilic_full__meta.json").write_text(json.dumps({"folds": "conf"}))

    def noisy(labels: np.ndarray, acc: float) -> np.ndarray:
        ok = rng.random(len(labels)) < acc
        pred = np.where(ok, labels, (labels + 1) % 3)
        p = np.full((len(labels), 3), 0.2)
        p[np.arange(len(labels)), pred] = 0.6
        return p

    frames: dict[str, list[pd.DataFrame]] = {"anifa": [], "kilic_full": [], "ilhan_serbes": []}
    expected_g2 = {}
    for r, k, tr, te in splits:
        # view 0 is noisy; the other views mostly right -> the 8-view mean beats view 0
        svm = np.stack([noisy(y[te], 0.5 if v == 0 else 0.9) for v in range(8)], 1)
        nets = {
            m: np.stack([noisy(y, 0.5 if v == 0 else 0.9) for v in range(8)], 1)
            for m in ("vgg16", "googlenet")
        }
        np.savez(
            out / "_parts" / f"kilic_full__r{r}f{k}__views.npz",
            index=np.arange(n),
            is_train=np.isin(np.arange(n), tr),
            test_index=te,
            gap_views=rng.normal(size=(n, 8, 4)).astype(np.float16),
            svm_view_proba_test=svm.astype(np.float32),
        )
        np.savez(
            out / "_parts" / f"ilhan_serbes__r{r}f{k}__views.npz",
            index=np.arange(n),
            is_train=np.isin(np.arange(n), tr),
            test_index=te,
            **{f"{m}_view_proba": v.astype(np.float32) for m, v in nets.items()},
        )
        reported = {
            "anifa": noisy(y[te], 0.7),
            "kilic_full": svm[:, 0].astype(np.float32).astype(float),
            "ilhan_serbes": np.mean([v[te, 0].astype(np.float32) for v in nets.values()], 0),
        }
        kilic_tta = svm.astype(np.float32).astype(float).mean(1)
        ilhan_tta = np.mean(
            [v[te].astype(np.float32).astype(float).mean(1) for v in nets.values()], 0
        )
        for j, i in enumerate(te):
            expected_g2[(r, manifest["image_id"].iloc[i])] = (
                reported["anifa"][j] + kilic_tta[j] + ilhan_tta[j]
            ) / 3
        for name, p in reported.items():
            frames[name].append(
                pd.DataFrame(
                    {
                        "image_id": manifest["image_id"].to_numpy()[te],
                        "repeat": r,
                        "fold": k,
                        "label_idx": y[te],
                        "pred": p.argmax(1),
                        **{f"prob_{c}": p[:, c] for c in range(3)},
                    }
                )
            )
    for name, fs in frames.items():
        pd.concat(fs).to_csv(out / f"{name}__predictions.csv", index=False)
    confirmatory("x92-confirmA", "conf", "tiny")
    res = g2_check("x92-confirmA", "tiny")
    s = res["summary"]
    assert s["Kılıç, 8-view mean"]["acc_mean"] > s["Kılıç full"]["acc_mean"]
    assert s["G2"]["acc_mean"] > s["F1 (plain)"]["acc_mean"]
    assert res["test_G2_vs_F1"]["diff_pts"] > 0 and res["outcome"] != "C: not reproduced"
    lo, hi = res["g2_92"]["ci95"]
    assert lo < res["g2_92"]["mean"] < hi
    assert (project_root() / "results/method/x92/g2_setA/g2_check.json").exists()
    labels = dict(zip(manifest["image_id"], y, strict=True))
    errors = sum(int(p.argmax() != labels[i]) for (_r, i), p in expected_g2.items())
    assert len(expected_g2) == 2 * n and s["G2"]["errors_per_repeat"] == errors / 2


def test_report92_tables_on_synthetic_sets(tiny_project, tiny_spec, tmp_path):
    """Holm is applied over all rows per reference; the best single baseline is the more
    accurate CNN; the agreement decomposition covers every image once; the G-screen
    probabilities round-trip."""
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method.gscreen92 import load_screen_probs, save
    from spermtriage.method.report92 import EvalSet, ablations, agreement, everything_tried

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    rng = np.random.default_rng(3)
    n = len(manifest)
    rows = [
        pd.DataFrame(
            {
                "repeat": r,
                "fold": rng.permutation(np.arange(n) % 3),
                "image_id": manifest["image_id"],
                "label_idx": manifest["label_idx"],
            }
        )
        for r in range(3)
    ]
    keys = pd.concat(rows, ignore_index=True)
    y = keys["label_idx"].to_numpy()

    def member(acc: float) -> np.ndarray:
        ok = rng.random(len(y)) < acc
        pred = np.where(ok, y, (y + 1) % 3)
        p = np.full((len(y), 3), 0.2)
        p[np.arange(len(y)), pred] = 0.6
        return p

    members = {"anifa": member(0.7), "kilic_full": member(0.6), "ilhan_serbes": member(0.9)}
    pool = (members["anifa"] + members["kilic_full"] + members["ilhan_serbes"]) / 3
    sets = [
        EvalSet(f"set{i}", "tiny", keys, members, {"F1": pool}, {"F1": 2.5}, "synthetic")
        for i in range(2)
    ]
    table, base = everything_tried(sets)
    assert len(table) == 2 and (table["best_single"] == "Ilhan & Serbes").all()
    assert (table["vs_anifa_p_holm"] >= table["vs_anifa_p"]).all()
    assert base["vs_anifa_p_holm"].notna().sum() == 4
    agr = agreement(sets)
    assert np.isclose(agr.groupby("set")["share_of_images"].sum(), 100).all()
    assert len(ablations(sets)) == 2 * 7
    save(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        tmp_path,
        {"keys": keys, "G2/G12 member": pool},
    )
    k2, p2 = load_screen_probs(tmp_path)
    assert len(k2) == len(keys) and np.array_equal(p2["G2/G12 member"], pool)


# --------------------------------------------------------------------------- 95b
def test_has_twin_in_and_certify_on_synthetic_data():
    from spermtriage.method.heldout95b import has_twin_in
    from spermtriage.method.screen95b import certify

    pairs = np.array([[0, 5], [2, 9], [3, 4]])
    held, other = np.array([0, 2, 3, 7]), np.array([5, 6, 8])
    assert has_twin_in(held, other, pairs).tolist() == [True, False, False, False]
    assert has_twin_in(held, other, np.zeros((0, 2), int)).tolist() == [False] * 4

    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 3, n)
    # Half the images very confident and almost always right: enough for LTT's first step.
    conf = np.where(rng.random(n) < 0.5, 0.99, rng.uniform(0.4, 0.9, n))
    right = rng.random(n) < np.where(conf >= 0.99, 0.995, conf)
    pred = np.where(right, y, (y + 1) % 3)
    p = np.full((n, 3), 0.0)
    p[np.arange(n), pred] = conf
    p[np.arange(n), (pred + 1) % 3] = 1 - conf
    res = certify(p[:300], y[:300], p[300:], y[300:])
    assert res["n_calib"] == 300 and 0 <= res["ltt_coverage"] <= 1
    assert res["ltt_n_accepted"] > 0 and res["ltt_accepted_accuracy"] > 0.9
    assert {"sgr_coverage", "ltt_referral_class0", "ltt_accepted_error_class2"} <= set(res)


@pytest.mark.slow
def test_heldout_split_refits_and_zero_gpu_screens_on_synthetic_runs(
    tiny_project, tiny_spec, monkeypatch
):
    import sklearn

    from spermtriage.config import project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import folds as folds_mod
    from spermtriage.method import heldout95b as ho
    from spermtriage.method import screen95b as sc
    from spermtriage.method.experiment import outer_splits

    monkeypatch.setattr(ho, "SKLEARN_VERSION", sklearn.__version__)

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    ids = manifest["image_id"].to_numpy()
    n = len(y)
    splits = outer_splits("tiny", 2, 11)
    folds_mod.write_folds("tiny", "syn", folds_mod.table_from_splits("tiny", splits))
    # Same-class twins: (0, 1), (2, 3), ...
    twins = np.array([(i, i + 1) for i in range(0, n - 1, 2) if y[i] == y[i + 1]])
    monkeypatch.setattr(ho, "near_duplicate_pairs", lambda ds: twins)
    monkeypatch.setattr(sc, "near_duplicate_pairs", lambda ds: twins)
    monkeypatch.setitem(ho.INNER_K, "tiny", 3)
    rng = np.random.default_rng(1)

    def probs(labels: np.ndarray, acc: float, views: int = 8) -> np.ndarray:
        out = np.full((len(labels), views, 3), 0.1)
        for v in range(views):
            ok = rng.random(len(labels)) < acc
            pred = np.where(ok, labels, (labels + 1) % 3)
            out[np.arange(len(labels)), v, pred] = 0.8
        return out

    def write_run(tag: str, members: tuple[str, ...]) -> None:
        out = project_root() / "results" / "method" / tag / "tiny"
        (out / "_parts").mkdir(parents=True)
        for m in members:
            meta = {"folds": "syn", "versions": {"sklearn": ho.SKLEARN_VERSION}}
            (out / f"{m}__meta.json").write_text(json.dumps(meta))
        for r, k, tr, te in splits:
            fit, _ = ho.es_split(tr, y, r, k)
            in_fit = np.isin(np.arange(n), fit)

            def nets(in_fit: np.ndarray = in_fit) -> np.ndarray:  # right on the fit part only
                good, bad = probs(y, 1.0), probs(y, 0.6)
                return np.where(in_fit[:, None, None], good, bad).astype(np.float32)

            base = {"index": np.arange(n), "is_train": np.isin(np.arange(n), tr), "test_index": te}
            if "kilic_full" in members:
                np.savez(
                    out / "_parts" / f"kilic_full__r{r}f{k}__views.npz",
                    **base,
                    cnn_view_proba=nets(),
                    gap_views=(rng.normal(size=(n, 8, 4)) + y[:, None, None]).astype(np.float16),
                    svm_view_proba_test=probs(y[te], 0.7).astype(np.float32),
                )
            np.savez(
                out / "_parts" / f"ilhan_serbes__r{r}f{k}__views.npz",
                **base,
                vgg16_view_proba=nets(),
                googlenet_view_proba=nets(),
            )

    write_run("x92-origA", ("kilic_full", "ilhan_serbes"))
    write_run("v1-kaggle", ("ilhan_serbes",))

    # The split is the one gpu_baselines._finetune draws; twins of the fit part are dropped.
    hs = ho.derive("x92-origA", "tiny")
    assert len(hs) == 10
    for s, (r, k, tr, te) in zip(hs, splits, strict=True):
        fit, val = ho.es_split(tr, y, r, k)
        assert np.array_equal(s.fit, fit) and np.array_equal(s.val, val)
        assert not ho.has_twin_in(s.val_clean, s.fit, twins).any()
        assert np.array_equal(s.te, np.sort(te))
    assert sum(len(s.val) - len(s.val_clean) for s in hs) > 0
    for tag in ("x92-origA", "v1-kaggle"):
        ho.pin(tag, "tiny")
    assert len(ho.load("x92-origA", "tiny")) == 10
    check = ho.split_check("x92-origA", "tiny")
    assert (check.acc_fit > check.acc_heldout).mean() > 0.9  # right derivation: held-out < fit
    assert check.acc_wrong_seed_control.mean() > check.acc_heldout.mean()
    # Tampering with the pin stops everything.
    hashes_path = ho.heldout_dir() / "HASHES.json"
    saved = hashes_path.read_text()
    hashes_path.write_text(saved.replace(json.loads(saved)["tiny/x92-origA"], "0" * 64))
    with pytest.raises(folds_mod.FoldMismatchError):
        ho.load("x92-origA", "tiny")
    hashes_path.write_text(saved)

    # Refits on the 85% part, with synthetic AniFA inputs.
    inp = Inputs(
        y=y,
        anisotropy=rng.uniform(0, 1, n),
        canon=rng.normal(0, 1, (n, 8, 6)) + y[:, None, None],
        shape=rng.normal(0, 1, (n, len(FEATURE_NAMES))) + y[:, None],
    )
    monkeypatch.setattr(ho, "load_inputs", lambda *a, **k: inp)
    for tag in ("x92-origA", "v1-kaggle"):
        a85 = pd.read_csv(ho.refit_anifa(tag, "tiny"))
        assert (
            set(a85.role) <= {"val", "val_twin", "test"} and len(a85[a85.role == "test"]) == 2 * n
        )
    k85 = pd.read_csv(ho.refit_kilic_svm("x92-origA", "tiny"))
    assert set(k85.views) == {"8view", "plain"}

    # Z1 needs AniFA's full-training predictions of the partition.
    full = project_root() / "results" / "method" / "x95" / "tiny"
    full.mkdir(parents=True)
    rows = []
    for r, k, _tr, te in splits:
        p = probs(y[te], 0.75, 1)[:, 0]
        rows.append(
            pd.DataFrame(
                {
                    "image_id": ids[te],
                    "repeat": r,
                    "fold": k,
                    "label_idx": y[te],
                    "pred": p.argmax(1),
                    **{f"prob_{c}": p[:, c] for c in range(3)},
                }
            )
        )
    pd.concat(rows).to_csv(full / "anifa__predictions.csv", index=False)
    monkeypatch.setattr(sc, "reproduces_g2", lambda tag, value: None)
    z1 = sc.z1(("x92-origA",), ds="tiny")
    part = z1["per_partition"]["x92-origA"]
    assert z1["decision"]["kilic_form"] in {"head", "svm"}
    assert part["test_Z1_vs_G2"]["n_folds"] == 10 and len(part["test_Z1_vs_G2"]["mcnemar_b_c"]) == 2
    # About 7 calibration images per fold: nothing can be certified.
    for cert in part["certificates"].values():
        assert cert["ltt"]["folds_certifying_nothing"] == 10
    z = sc.z2_z3("v1-kaggle", ds="tiny")
    assert z["z2"]["score_form"] in {"plain", "8view"}
    assert z["z3"]["test_learned_vs_P"]["n_folds"] == 10
    assert set(pd.read_csv(sc.screen_dir() / "z3_weights.csv").w_anifa) <= set(sc.W_GRID)


@pytest.mark.slow
def test_gpu95b_sessions_cpu_smoke_and_smids_analysis(tiny_project, tiny_spec, monkeypatch):
    """Sessions C (N3), D (refusals) and E (calibration split) end to end on CPU, then the
    SMIDS confirmatory analysis on E's outputs."""
    from spermtriage.config import TrainConfig, project_root
    from spermtriage.data.integrity import build_manifest, manifest_path
    from spermtriage.method import confirm95b, folds, gpu92, gpu95b, mask_member
    from spermtriage.method import heldout95b as ho

    manifest = build_manifest(tiny_spec)
    manifest_path("tiny").parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path("tiny"), index=False)
    y = manifest["label_idx"].to_numpy()
    ids = manifest["image_id"].to_numpy()
    folds.write_folds(
        "tiny", "smoke3", pd.DataFrame({"image_id": ids, "repeat": 0, "fold": np.arange(36) % 3})
    )
    twins = np.array([[0, 3], [1, 4]])  # same class, different folds
    assert (y[twins[:, 0]] == y[twins[:, 1]]).all()
    for mod in (gpu95b, gpu92, confirm95b, mask_member):
        monkeypatch.setattr(mod, "near_duplicate_pairs", lambda ds: twins)
    monkeypatch.setitem(ho.INNER_K, "tiny", 3)
    cfg = TrainConfig(
        batch_size=8, max_epochs=1, warmup_epochs=1, min_epochs=1, patience=1, image_size=64
    )

    # Session E: members trained on F, with the calibration split C held out.
    out = gpu95b.run_kilic_cal(
        "tiny", "smoke3", "t95e", device="cpu", inner_k=3, cfg=cfg, pretrained=False, repeats=[0]
    )
    stage1_dir = project_root() / gpu92.STAGE1_DIR
    with pytest.raises(FileNotFoundError):  # E must load the stage-1 networks
        gpu95b.run_ilhan_cal(
            "tiny",
            "tiny",
            "smoke3",
            "t95e",
            device="cpu",
            cfg=cfg,
            pretrained=False,
            repeats=[0],
            stage1_dir=stage1_dir / "absent",
        )
    gpu95b.run_ilhan_cal(
        "tiny",
        "tiny",
        "smoke3",
        "t95e",
        device="cpu",
        cfg=cfg,
        pretrained=False,
        repeats=[0],
        stage1_dir=stage1_dir,
        stage1_must_exist=False,
    )
    for r, k, tr, te in folds.load_splits("tiny", "smoke3"):
        fit, cal = ho.calib_split(tr, te, y, r, k, twins)
        for member in ("kilic_full", "ilhan_serbes"):
            z = np.load(out / "_parts" / f"{member}__r{r}f{k}__views.npz")
            f_saved = np.flatnonzero(z["is_train"])
            assert np.array_equal(f_saved, fit) and np.array_equal(z["cal_index"], cal)
            assert not np.intersect1d(f_saved, cal).size and not np.intersect1d(cal, te).size
            assert not ho.has_twin_in(cal, f_saved, twins).any()
            assert np.array_equal(z["es_val_index"], ho.es_split(fit, y, r, k)[1])
        z = np.load(out / "_parts" / f"kilic_full__r{r}f{k}__views.npz")
        assert z["svm_view_proba_cal"].shape == (len(cal), 8, 3)
        assert z["cnn_view_proba"].shape == (36, 8, 3) and z["gap_view0"].shape[0] == 36
    assert len(pd.read_csv(out / "kilic_full__calib.csv")) == sum(
        len(ho.calib_split(tr, te, y, r, k, twins)[1])
        for r, k, tr, te in folds.load_splits("tiny", "smoke3")
    )
    assert len(pd.read_csv(out / "ilhan_serbes__predictions.csv")) == 36
    calls = []  # resume: nothing is retrained (patched in a scoped context only)
    with monkeypatch.context() as mp:
        mp.setattr(gpu95b, "_finetune", lambda *a, **k: calls.append(1))
        gpu95b.run_kilic_cal("tiny", "smoke3", "t95e", device="cpu", cfg=cfg, pretrained=False)
    assert calls == []
    assert str(project_root()).startswith(str(tiny_project))  # still inside the test project

    # Session C's N3 needs the committed mask decision.
    with pytest.raises(FileNotFoundError):
        gpu95b.run_n3("tiny", "smoke3", "t95c", "cpu", None, cfg=cfg, pretrained=False)
    x95b = project_root() / gpu95b.X95B
    x95b.mkdir(parents=True, exist_ok=True)
    (x95b / "mask_qa.json").write_text(json.dumps({"dilate": True}))
    out_c = gpu95b.run_n3("tiny", "smoke3", "t95c", "cpu", None, cfg=cfg, pretrained=False)
    z = np.load(out_c / "_parts" / "mask2s__r0f0__views.npz")
    assert z["view_proba"].shape == (36, 8, 3)
    pred = pd.read_csv(out_c / "mask2s__predictions.csv")
    val = pd.read_csv(out_c / "mask2s__val.csv")
    assert len(pred) == 36
    for k in range(3):  # within a fold, held-out (early-stopping) images are never test images
        assert not set(pred.image_id[pred.fold == k]) & set(val.image_id[val.fold == k])
    meta = json.loads((out_c / "mask2s__meta.json").read_text())
    assert meta["mask_dilated"] is True and meta["folds_done"] == 3
    x6 = mask_member.load_six(
        [tiny_spec.extracted_dir / p for p in manifest.relpath[:2]], 64, False
    )
    assert x6.shape == (2, 6, 64, 64) and set(np.unique(x6[:, 3:].numpy())) <= {0, 255}

    # Session D refuses to run unless a member was promoted.
    with pytest.raises(FileNotFoundError):
        gpu95b.run_session("session-d", 0.01, "cpu", stage1_dir, member="n3")
    (x95b / "nscreen").mkdir(parents=True, exist_ok=True)
    (x95b / "nscreen" / "promotion.json").write_text(json.dumps({"promoted": None}))
    with pytest.raises(RuntimeError, match="reserved"):
        gpu95b.run_session("session-d", 0.01, "cpu", stage1_dir, member="n3")

    # The SMIDS confirmatory analysis on E's outputs (AniFA on synthetic inputs).
    inp = Inputs(
        y=y,
        anisotropy=np.random.default_rng(0).uniform(0, 1, 36),
        canon=np.random.default_rng(1).normal(0, 1, (36, 8, 6)) + y[:, None, None],
        shape=np.random.default_rng(2).normal(0, 1, (36, len(FEATURE_NAMES))) + y[:, None],
    )
    monkeypatch.setattr(confirm95b, "load_inputs", lambda *a, **k: inp)
    (x95b / "systems_fixed.json").write_text(
        json.dumps({"kilic_form": "svm", "ilhan_form_smids": "8view", "z3_secondary": False})
    )
    res = confirm95b.confirm_smids("t95e", "tiny", "smoke3", repeats=(0,))
    assert res["primary_ltt_coverage_T_vs_AniFA"]["n_folds"] == 3
    assert set(res["certificates"]) == {
        "T*",
        "AniFA",
        "F1 form (descriptive)",
        "G2 form (descriptive)",
    }
    assert "leakage_alarm" in res["check_95_full_coverage"]


def test_class_conditional_ltt_certifies_each_predicted_class_separately():
    from spermtriage.method.classcond95b import certify_classcond, classcond_thresholds

    rng = np.random.default_rng(0)

    def block(c, n, score, acc):
        y = np.full(n, c)
        right = rng.random(n) < acc
        pred = np.where(right, c, (c + 1) % 3)
        p = np.full((n, 3), (1 - score) / 2)
        p[np.arange(n), pred] = score
        return p, y

    # Class 0: many confident, accurate predictions; class 1: too few confident ones to pass
    # the first step at delta/3; class 2: confident and accurate.
    parts = [block(0, 300, 0.97, 0.995), block(1, 40, 0.97, 0.99), block(2, 300, 0.97, 0.995)]
    p = np.concatenate([q for q, _ in parts])
    y = np.concatenate([t for _, t in parts])
    thr = classcond_thresholds(p.max(1), p.argmax(1), p.argmax(1) == y, 3, delta_split="union")
    assert np.isfinite(thr[0].threshold) and np.isfinite(thr[2].threshold)
    assert np.isinf(thr[1].threshold)  # too few predicted-1 images: class 1 is fully referred
    res = certify_classcond(p, y, p, y, delta_split="union")
    assert res["pred1_certified_nothing"] and res["pred1_n_accepted"] == 0
    assert res["pred0_coverage"] > 0.9 and res["coverage"] < 1
    cells = [res[f"acc_true{t}_pred{c}"] for t in range(3) for c in range(3)]
    assert sum(cells) == res["n_accepted"]
    assert all(res[f"acc_true{t}_pred1"] == 0 for t in range(3))  # nothing accepted as 1
    # A true-1 image can only be accepted under another label, so it is always an error.
    assert res["true1_n_correct"] == 0
    per = certify_classcond(p, y, p, y, delta_split="per_class")
    assert per["coverage"] >= res["coverage"]  # delta per class is never stricter
    with pytest.raises(ValueError):
        classcond_thresholds(p.max(1), p.argmax(1), p.argmax(1) == y, 3, delta_split="bad")
