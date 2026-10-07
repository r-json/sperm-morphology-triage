"""Nested model selection and stacking for AniFA and the re-implemented baselines.

Every choice (frame weight β, L2 strength, PCA dimension, SVM C and γ, stacking weights) is
made inside an outer training fold by inner stratified K-fold log-loss. The outer test fold
is touched exactly once, by ``fit_predict``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from spermtriage.method.canonical import N_VIEWS, frame_weights
from spermtriage.method.shape import FEATURE_NAMES as SHAPE_NAMES
from spermtriage.method.shape2 import FEATURE_NAMES as SHAPE2_NAMES
from spermtriage.method.shape2 import N_SIGNATURE


@dataclass
class Inputs:
    """Precomputed arrays for one dataset, indexed by manifest row."""

    y: np.ndarray
    anisotropy: np.ndarray
    canon: np.ndarray | None = None  # N x 8 x D
    # ``extra`` also holds other backbones' canonical views as "canon@<backbone>" (N x 8 x D)
    # and the extended shape descriptors as "shape2" (N x 171).
    d4: np.ndarray | None = None  # N x 8 x D
    raw: np.ndarray | None = None  # N x D (single, un-canonicalised view)
    shape: np.ndarray | None = None  # N x F
    extra: dict[str, np.ndarray] = field(default_factory=dict)


# --------------------------------------------------------------------------- base learners
def _is_canon(source: str) -> bool:
    return source == "canon" or source.startswith("canon@")


def deep_matrix(inp: Inputs, idx: np.ndarray, source: str, beta: float) -> np.ndarray:
    if _is_canon(source):
        views = inp.canon if source == "canon" else inp.extra[source]
        assert views is not None
        w = frame_weights(inp.anisotropy[idx], beta)  # n x 8
        return np.einsum("nk,nkd->nd", w, views[idx])
    if source == "canon_single":
        assert inp.canon is not None
        return inp.canon[idx, 0]
    if source == "d4":
        assert inp.d4 is not None
        return inp.d4[idx].mean(axis=1)
    if source == "raw":
        assert inp.raw is not None
        return inp.raw[idx]
    raise ValueError(source)


@dataclass(frozen=True)
class Learner:
    """A base learner: builds a feature matrix and an sklearn model from hyperparameters."""

    name: str
    grid: dict[str, list[Any]]
    features: Callable[[Inputs, np.ndarray, dict[str, Any]], np.ndarray]
    model: Callable[[dict[str, Any], int], Any]

    def combos(self) -> list[dict[str, Any]]:
        keys = list(self.grid)
        return [
            dict(zip(keys, vals, strict=True))
            for vals in itertools.product(*(self.grid[k] for k in keys))
        ]


def lr_model(hp: dict[str, Any], seed: int) -> Any:
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=hp["C"], max_iter=3000, random_state=seed)
    )


class CappedPCA(PCA):
    """PCA whose dimension is capped at what the training data allow (n_samples - 1 and
    n_features). The cap only binds on very small training sets (e.g. 25% of HuSHeM), so it
    leaves every full-data result unchanged."""

    def _cap(self, X: Any) -> None:
        n, d = np.shape(X)
        requested = int(getattr(self, "n_components"))  # noqa: B009 - sklearn param, untyped
        self.n_components = int(min(requested, n - 1, d))

    def fit(self, X: Any, y: Any = None) -> CappedPCA:
        self._cap(X)
        return super().fit(X, y)

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        self._cap(X)
        return super().fit_transform(X, y)


def pca_svm_model(hp: dict[str, Any], seed: int) -> Any:
    return make_pipeline(
        StandardScaler(),
        CappedPCA(n_components=hp["n_pca"], random_state=seed),
        _platt_svc(hp),
    )


def _platt_svc(hp: dict[str, Any]) -> Any:
    """RBF-SVM with Platt-scaled probabilities (scikit-learn's replacement for
    ``SVC(probability=True)``)."""
    return CalibratedClassifierCV(
        SVC(C=hp["C"], gamma=hp["gamma"]), method="sigmoid", cv=3, ensemble=False
    )


def svm_model(hp: dict[str, Any], seed: int) -> Any:
    return make_pipeline(StandardScaler(), _platt_svc(hp))


def deep_lr(
    source: str, betas: list[float] | None = None, Cs: list[float] | None = None
) -> Learner:
    grid: dict[str, list[Any]] = {"C": Cs or [0.01, 0.03, 0.1]}
    if _is_canon(source):
        grid["beta"] = betas if betas is not None else [0.0, 1.0, 4.0, math.inf]
    return Learner(
        f"deep_{source}",
        grid,
        lambda inp, idx, hp: deep_matrix(inp, idx, source, hp.get("beta", math.inf)),
        lr_model,
    )


def shape_svm() -> Learner:
    return Learner(
        "shape_svm",
        {"C": [1.0, 10.0, 100.0], "gamma": ["scale"]},
        lambda inp, idx, hp: inp.shape[idx],  # type: ignore[index]
        svm_model,
    )


def shape2_model(hp: dict[str, Any], seed: int) -> Any:
    """Extended descriptors: the 64-point canonical contour signature is reduced by a PCA
    fitted on the training fold (tangent-space shape modes), the rest standardised."""
    n = len(SHAPE2_NAMES)
    start = n - N_SIGNATURE
    pre = ColumnTransformer(
        [
            ("descriptors", StandardScaler(), list(range(start))),
            (
                "signature",
                make_pipeline(
                    StandardScaler(with_std=False),
                    CappedPCA(n_components=hp["n_sig"], whiten=True, random_state=seed),
                ),
                list(range(start, n)),
            ),
        ]
    )
    if hp["kind"] == "svm":
        return make_pipeline(pre, _platt_svc(hp))
    return make_pipeline(
        pre, StandardScaler(), LogisticRegression(C=hp["C"], max_iter=5000, random_state=seed)
    )


def shape2_svm() -> Learner:
    return Learner(
        "shape2_svm",
        {"kind": ["svm"], "C": [1.0, 10.0, 100.0], "gamma": ["scale"], "n_sig": [8, 16]},
        lambda inp, idx, hp: inp.extra["shape2"][idx],
        shape2_model,
    )


def shape2_lr() -> Learner:
    return Learner(
        "shape2_lr",
        {"kind": ["lr"], "C": [0.01, 0.1, 1.0], "n_sig": [8, 16]},
        lambda inp, idx, hp: inp.extra["shape2"][idx],
        shape2_model,
    )


class ViewPooledLR(ClassifierMixin, BaseEstimator):
    """H10: logistic regression fitted on every anchored view as its own sample; at test time
    log-probabilities are averaged over the views (Reynolds averaging of the classifier
    instead of the features). Input rows are ``[views (8 x D) | frame weights (8)]``; views
    with zero weight (β = ∞: minor-axis views) are dropped."""

    def __init__(self, C: float = 0.1, seed: int = 0) -> None:
        self.C = C
        self.seed = seed

    @staticmethod
    def _unpack(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = X[:, -N_VIEWS:]
        return X[:, :-N_VIEWS].reshape(len(X), N_VIEWS, -1), w

    def fit(self, X: np.ndarray, y: np.ndarray) -> ViewPooledLR:
        views, w = self._unpack(X)
        keep = w > 0
        self.model_ = lr_model({"C": self.C}, self.seed).fit(
            views[keep], np.repeat(y[:, None], N_VIEWS, axis=1)[keep]
        )
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        views, w = self._unpack(X)
        n, k, d = views.shape
        logp = np.log(np.clip(self.model_.predict_proba(views.reshape(n * k, d)), 1e-12, 1))
        z = np.einsum("nk,nkc->nc", w / w.sum(1, keepdims=True), logp.reshape(n, k, -1))
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]


def view_pooled_lr(source: str = "canon") -> Learner:
    def feats(inp: Inputs, idx: np.ndarray, hp: dict[str, Any]) -> np.ndarray:
        views = inp.canon if source == "canon" else inp.extra[source]
        assert views is not None
        w = frame_weights(inp.anisotropy[idx], hp["beta"])
        return np.hstack([views[idx].reshape(len(idx), -1), w])

    return Learner(
        f"viewpool_{source}",
        {"C": [0.01, 0.03, 0.1], "beta": [0.0, math.inf]},
        feats,
        lambda hp, seed: ViewPooledLR(hp["C"], seed),
    )


def concat_svm(source: str = "canon", with_shape: bool = True) -> Learner:
    """H11: one RBF-SVM on [whitened PCA of the frame-averaged deep features | standardised
    shape descriptors], so deep and shape evidence interact non-linearly instead of being
    combined only through a stacking meta-learner. PCA is fitted inside the fold.

    Ablations: ``source`` = "canon_single" / "d4" / "raw" replaces the frame average by one
    canonical view / the plain D4 average / the un-canonicalised image; ``with_shape=False``
    drops the shape descriptors."""
    n_shape = len(SHAPE_NAMES)

    def deep_part(hp: dict[str, Any], seed: int) -> Any:
        return make_pipeline(
            StandardScaler(), CappedPCA(n_components=hp["n_pca"], whiten=True, random_state=seed)
        )

    def model(hp: dict[str, Any], seed: int) -> Any:
        if not with_shape:
            return make_pipeline(deep_part(hp, seed), _platt_svc(hp))
        pre = ColumnTransformer(
            [
                ("deep", deep_part(hp, seed), slice(0, -n_shape)),
                ("shape", StandardScaler(), slice(-n_shape, None)),
            ]
        )
        return make_pipeline(pre, _platt_svc(hp))

    def feats(inp: Inputs, idx: np.ndarray, hp: dict[str, Any]) -> np.ndarray:
        deep = deep_matrix(inp, idx, source, hp["beta"])
        return np.hstack([deep, inp.shape[idx]]) if with_shape else deep  # type: ignore[index]

    return Learner(
        f"concat_svm_{source}" if with_shape else f"pca_svm_{source}",
        {
            "n_pca": [16, 32, 64],
            "C": [1.0, 10.0, 100.0],
            "gamma": ["scale"],
            "beta": [0.0, math.inf] if _is_canon(source) else [math.inf],
        },
        feats,
        model,
    )


class ScaledGammaSVC(ClassifierMixin, BaseEstimator):
    """RBF-SVM whose bandwidth is ``gamma_mult`` times scikit-learn's ``"scale"`` value,
    1 / (n_features · Var X), computed on the training data."""

    def __init__(self, C: float = 1.0, gamma_mult: float = 1.0) -> None:
        self.C = C
        self.gamma_mult = gamma_mult

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScaledGammaSVC:
        X = np.asarray(X)
        gamma = self.gamma_mult / (X.shape[1] * max(float(X.var()), 1e-12))
        self.svc_ = SVC(C=self.C, gamma=gamma).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.svc_.decision_function(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.svc_.predict(X)


def concat_svm_tuned(source: str = "canon") -> Learner:
    """H11c: ``concat_svm`` with the shape block's kernel weight λ and the bandwidth
    multiplier m chosen in the nested CV: k = exp(-m γ0 (‖Δdeep‖² + λ² ‖Δshape‖²))."""
    n_shape = len(SHAPE_NAMES)

    def model(hp: dict[str, Any], seed: int) -> Any:
        lam = hp["shape_weight"]
        pre = ColumnTransformer(
            [
                (
                    "deep",
                    make_pipeline(
                        StandardScaler(),
                        CappedPCA(n_components=hp["n_pca"], whiten=True, random_state=seed),
                    ),
                    slice(0, -n_shape),
                ),
                (
                    "shape",
                    make_pipeline(StandardScaler(), FunctionTransformer(lambda z: lam * z)),
                    slice(-n_shape, None),
                ),
            ]
        )
        svc = ScaledGammaSVC(C=hp["C"], gamma_mult=hp["gamma_mult"])
        return make_pipeline(
            pre, CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
        )

    return Learner(
        f"concat_svm_tuned_{source}",
        {
            "n_pca": [16, 32, 64],
            "C": [1.0, 10.0, 100.0],
            "beta": [0.0, math.inf],
            "shape_weight": [0.5, 1.0, 2.0],
            "gamma_mult": [0.5, 1.0, 2.0],
        },
        lambda inp, idx, hp: np.hstack(
            [deep_matrix(inp, idx, source, hp["beta"]), inp.shape[idx]]  # type: ignore[index]
        ),
        model,
    )


class CLPruned(ClassifierMixin, BaseEstimator):
    """H7: before fitting, drop the training images that confident learning (Northcutt et
    al., 2021) flags as likely mislabelled. The flags come from 3-fold out-of-fold
    probabilities of the same model *within this training set*, so nothing outside it is
    used. Test labels are never touched."""

    def __init__(self, base: Any = None, seed: int = 0) -> None:
        self.base = base
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> CLPruned:
        from spermtriage.method.analysis import confident_learning  # avoids an import cycle

        cv = StratifiedKFold(3, shuffle=True, random_state=self.seed)
        oof = cross_val_predict(clone(self.base), X, y, cv=cv, method="predict_proba")
        proba = np.zeros((len(y), int(y.max()) + 1))
        proba[:, np.unique(y)] = oof
        keep = np.ones(len(y), dtype=bool)
        keep[confident_learning(proba, y)["suspect_rows"]] = False
        self.n_pruned_ = int((~keep).sum())
        self.model_ = clone(self.base).fit(X[keep], y[keep])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


def cl_pruned(learner: Learner) -> Learner:
    return Learner(
        f"{learner.name}_cl",
        learner.grid,
        learner.features,
        lambda hp, seed: CLPruned(learner.model(hp, seed), seed),
    )


def kilic_lite(extra_key: str = "resnet50_raw") -> Learner:
    """Kılıç (2025) pipeline without CBAM fine-tuning: GAP features -> PCA -> SVM-RBF."""
    return Learner(
        "kilic_lite",
        {"n_pca": [32, 64, 128], "C": [1.0, 10.0], "gamma": ["scale"]},
        lambda inp, idx, hp: inp.extra[extra_key][idx],
        pca_svm_model,
    )


# --------------------------------------------------------------------------- selection
def _inner_folds(y: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    counts = np.unique(y, return_counts=True)[1]  # present classes only
    k = max(2, min(k, int(np.min(counts))))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _fit_predict(
    learner: Learner,
    hp: dict[str, Any],
    inp: Inputs,
    tr: np.ndarray,
    te: np.ndarray,
    seed: int,
    test_inp: Inputs | None = None,
) -> np.ndarray:
    """Fit on ``inp[tr]``; predict ``test_inp[te]`` (defaults to ``inp``)."""
    model = learner.model(hp, seed)
    model.fit(learner.features(inp, tr, hp), inp.y[tr])
    proba = np.zeros((len(te), int(inp.y.max()) + 1))
    proba[:, model.classes_] = model.predict_proba(learner.features(test_inp or inp, te, hp))
    return proba


def select(
    learner: Learner, inp: Inputs, train_idx: np.ndarray, k: int, seed: int
) -> tuple[dict[str, Any], float, np.ndarray]:
    """Best hyperparameters by inner-CV log-loss; also returns the out-of-fold probabilities
    of the chosen setting (needed for stacking)."""
    y = inp.y[train_idx]
    folds = _inner_folds(y, k, seed)
    best: tuple[float, dict[str, Any], np.ndarray] | None = None
    for hp in learner.combos():
        oof = np.zeros((len(train_idx), int(inp.y.max()) + 1))
        for a, b in folds:
            oof[b] = _fit_predict(learner, hp, inp, train_idx[a], train_idx[b], seed)
        loss = log_loss(y, np.clip(oof, 1e-12, 1), labels=list(range(oof.shape[1])))
        if best is None or loss < best[0]:
            best = (loss, hp, oof)
    assert best is not None
    return best[1], best[0], best[2]


@dataclass
class FoldResult:
    proba: np.ndarray
    selected: dict[str, Any]
    inner_logloss: dict[str, float]
    inner_acc: dict[str, float]
    # Inner out-of-fold probabilities of the final predictor on the training images (the
    # selected learner's OOF, or the cross-validated stack); used for cross-fitted SGR.
    oof: np.ndarray | None = None


def fit_predict(
    learners: list[Learner],
    inp: Inputs,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int = 5,
    seed: int = 0,
    test_inp: Inputs | None = None,
) -> FoldResult:
    """Select each learner by inner CV; one learner -> its probabilities; several -> stacked
    by a multinomial logistic regression on inner out-of-fold log-probabilities."""
    y_tr = inp.y[train_idx]
    selected, losses, accs, oofs, tests = {}, {}, {}, [], []
    for learner in learners:
        hp, loss, oof = select(learner, inp, train_idx, k, seed)
        selected[learner.name] = hp
        losses[learner.name] = float(loss)
        accs[learner.name] = float((oof.argmax(1) == y_tr).mean())
        oofs.append(oof)
        tests.append(_fit_predict(learner, hp, inp, train_idx, test_idx, seed, test_inp))
    if len(learners) == 1:
        return FoldResult(tests[0], selected, losses, accs, oofs[0])
    z_tr = np.log(np.clip(np.concatenate(oofs, axis=1), 1e-6, 1))
    z_te = np.log(np.clip(np.concatenate(tests, axis=1), 1e-6, 1))
    meta = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(z_tr, y_tr)
    proba = np.zeros((len(test_idx), int(inp.y.max()) + 1))
    proba[:, meta.classes_] = meta.predict_proba(z_te)
    # Inner estimate for the stack itself (meta-learner cross-validated on the OOF scores).
    meta_oof = np.zeros_like(oofs[0])
    for a, b in _inner_folds(y_tr, k, seed + 1):
        m = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(z_tr[a], y_tr[a])
        part = np.zeros((len(b), meta_oof.shape[1]))
        part[:, m.classes_] = m.predict_proba(z_tr[b])
        meta_oof[b] = part
    losses["stack"] = float(
        log_loss(y_tr, np.clip(meta_oof, 1e-12, 1), labels=list(range(meta_oof.shape[1])))
    )
    accs["stack"] = float((meta_oof.argmax(1) == y_tr).mean())
    return FoldResult(proba, selected, losses, accs, meta_oof)
