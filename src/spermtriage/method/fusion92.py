"""Fusion of AniFA with the fine-tuned GPU baselines (``docs/method/08_experiments_92.md``).

All members' predictions are out-of-fold per image, but the Kaggle runs used a different
fold partition from AniFA (§1.2), so everything here is aligned **per image and repeat**.
Fold-level scores and tests use AniFA's 25 folds: every system is scored on the same test
images.

Rules (pre-registered): F1 linear pool (primary), F2 log-linear pool (= Dempster-Shafer with
Bayesian masses, up to normalisation), F3 majority vote (ties -> F1), F4 margin-gated, F5
view-gated. F4/F5 trust AniFA when it is confident or its views agree, and otherwise defer
to the linear pool of the GPU members.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.method.analysis import corrected_repeated_cv_ttest, mcnemar_exact
from spermtriage.method.classify import deep_matrix, fit_predict, lr_model
from spermtriage.method.experiment import METHODS, load_inputs, outer_splits
from spermtriage.method.run_study import INNER_K

GPU_DIR = Path("gpu_baseline_predictions") / "results" / "method" / "v1"
MEMBERS: dict[str, dict[str, Path]] = {
    "hushem": {
        "anifa": Path("results/method/v1/hushem/anifa__predictions.csv"),
        "kilic_full": GPU_DIR / "hushem" / "kilic_full__predictions.csv",
        "ilhan_serbes": GPU_DIR / "hushem" / "ilhan_serbes__predictions.csv",
    },
    "smids": {
        "anifa": Path("results/method/v1/smids/anifa__predictions.csv"),
        "kilic_full": GPU_DIR / "smids" / "kilic_full__predictions.csv",
        "ilhan_serbes": GPU_DIR / "smids" / "ilhan_serbes__predictions.csv",
    },
}
EPS = 1e-6
GATE_TARGET = 0.95


# --------------------------------------------------------------------------- alignment
def aligned(dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Rows = (repeat, image) in AniFA's (repeat, fold, image) order; columns repeat,
    fold (AniFA's), image_id, label. Returns the key table and each available member's
    probability matrix aligned to it. A member counts as available only with all 5 repeats."""
    root = project_root()
    anifa = pd.read_csv(root / MEMBERS[dataset]["anifa"])
    keys = anifa[["repeat", "fold", "image_id", "label_idx"]].sort_values(
        ["repeat", "fold", "image_id"]
    )
    keys = keys.reset_index(drop=True)
    probs: dict[str, np.ndarray] = {}
    for name, rel in MEMBERS[dataset].items():
        path = root / rel
        if not path.exists():
            continue
        d = pd.read_csv(path)
        if d["repeat"].nunique() < 5:
            continue
        d = d.set_index(["repeat", "image_id"])
        rows = d.loc[list(zip(keys["repeat"], keys["image_id"], strict=True))]
        assert (rows["label_idx"].to_numpy() == keys["label_idx"].to_numpy()).all()
        probs[name] = rows.filter(like="prob_").to_numpy(dtype=float)
    return keys, probs


# --------------------------------------------------------------------------- diversity
def yule_q(a: np.ndarray, b: np.ndarray) -> float:
    n11 = np.sum(a & b)
    n00 = np.sum(~a & ~b)
    n10 = np.sum(a & ~b)
    n01 = np.sum(~a & b)
    den = n11 * n00 + n10 * n01
    return float((n11 * n00 - n10 * n01) / den) if den else float("nan")


def diversity(keys: pd.DataFrame, probs: dict[str, np.ndarray]) -> pd.DataFrame:
    y = keys["label_idx"].to_numpy()
    correct = {m: p.argmax(1) == y for m, p in probs.items()}
    pred = {m: p.argmax(1) for m, p in probs.items()}
    rows = []
    names = list(probs)
    for size in (2, 3):
        for combo in itertools.combinations(names, size):
            per_rep = []
            for r in sorted(keys["repeat"].unique()):
                sel = (keys["repeat"] == r).to_numpy()
                c = [correct[m][sel] for m in combo]
                row = {
                    "oracle": float(np.mean(np.any(c, axis=0))),
                    "all_wrong": float(np.mean(~np.any(c, axis=0))),
                }
                if size == 2:
                    a, b = c
                    row |= {
                        "disagreement": float(np.mean(pred[combo[0]][sel] != pred[combo[1]][sel])),
                        "double_fault": float(np.mean(~a & ~b)),
                        "yule_q": yule_q(a, b),
                    }
                per_rep.append(row)
            rows.append({"members": " + ".join(combo), **pd.DataFrame(per_rep).mean().to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- rules
def linear_pool(ps: list[np.ndarray]) -> np.ndarray:
    return np.mean(ps, axis=0)


def log_pool(ps: list[np.ndarray]) -> np.ndarray:
    z = np.mean([np.log(np.clip(p, EPS, 1)) for p in ps], axis=0)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def majority_vote(ps: list[np.ndarray]) -> np.ndarray:
    """One-hot-ish scores: votes, with the linear pool added at 1e-3 weight to break ties."""
    votes = np.zeros_like(ps[0])
    for p in ps:
        votes[np.arange(len(p)), p.argmax(1)] += 1
    return votes + 1e-3 * linear_pool(ps)


def gated(anifa: np.ndarray, others: list[np.ndarray], trust: np.ndarray) -> np.ndarray:
    """Rows where ``trust`` is True take AniFA's probabilities; others the linear pool of
    ``others``."""
    pool = linear_pool(others)
    return np.where(trust[:, None], anifa, pool)


def margin(p: np.ndarray) -> np.ndarray:
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def gate_threshold(margins: np.ndarray, correct: np.ndarray, target: float = GATE_TARGET) -> float:
    """Smallest t such that accuracy on {margin ≥ t} is at least ``target`` (inf if none)."""
    order = np.argsort(-margins, kind="stable")
    acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(acc >= target)
    return float(margins[order][ok[-1]]) if len(ok) else float("inf")


# --------------------------------------------------------------------------- AniFA gates
def anifa_gates(dataset: str, out: Path | None = None) -> pd.DataFrame:
    """Refit AniFA v1 per AniFA fold (no purge, as v1) to get (a) its inner out-of-fold
    margins on the training images -> threshold t (F4) and (b) per-view predictions of its
    deep logistic regression on the test images -> all-views-agree flag (F5). The refit's
    test probabilities must equal the saved v1 predictions (determinism check)."""
    out = out or project_root() / "results" / "method" / "x92" / dataset / "anifa_gates.csv"
    if out.exists():
        return pd.read_csv(out)
    inp = load_inputs(dataset, "dinov2_vits14", need_d4=False)
    manifest = load_manifest(dataset)
    v1 = pd.read_csv(project_root() / MEMBERS[dataset]["anifa"]).set_index(
        ["repeat", "fold", "image_id"]
    )
    rows = []
    for r, k, tr, te in outer_splits(dataset, 5):
        res = fit_predict(METHODS["anifa"](), inp, tr, te, INNER_K[dataset], seed=r * 10 + k)
        assert res.oof is not None
        ids = manifest["image_id"].to_numpy()[te]
        saved = v1.loc[[(r, k, i) for i in ids]].filter(like="prob_").to_numpy()
        assert np.allclose(res.proba, saved, atol=2e-6), "refit differs from the v1 run"
        t = gate_threshold(margin(res.oof), res.oof.argmax(1) == inp.y[tr])
        hp = res.selected["deep_canon"]
        lr = lr_model(hp, r * 10 + k).fit(deep_matrix(inp, tr, "canon", hp["beta"]), inp.y[tr])
        assert inp.canon is not None
        views = np.stack([lr.predict(inp.canon[te, v]) for v in range(inp.canon.shape[1])], 1)
        anifa_pred = res.proba.argmax(1)
        rows.append(
            pd.DataFrame(
                {
                    "repeat": r,
                    "fold": k,
                    "image_id": ids,
                    "margin": margin(res.proba),
                    "threshold": t,
                    "views_agree": (views == anifa_pred[:, None]).all(1),
                    "n_views_agree": (views == anifa_pred[:, None]).sum(1),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6f")
    return df


# --------------------------------------------------------------------------- systems
def systems(dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every member, the 5 pre-registered rules and the F1 pair ablations, as aligned
    probability matrices."""
    keys, probs = aligned(dataset)
    gpu = [p for m, p in probs.items() if m != "anifa"]
    allp = list(probs.values())
    out = {m: p for m, p in probs.items()}
    out["F1 linear pool"] = linear_pool(allp)
    out["F2 log-linear pool"] = log_pool(allp)
    out["F3 majority vote"] = majority_vote(allp)
    gates = anifa_gates(dataset).set_index(["repeat", "fold", "image_id"])
    g = gates.loc[list(zip(keys["repeat"], keys["fold"], keys["image_id"], strict=True))]
    out["F4 margin-gated"] = gated(probs["anifa"], gpu, (g["margin"] >= g["threshold"]).to_numpy())
    out["F5 view-gated"] = gated(probs["anifa"], gpu, g["views_agree"].to_numpy())
    if len(probs) >= 3:
        for a, b in itertools.combinations(probs, 2):
            out[f"F1 pair: {a} + {b}"] = linear_pool([probs[a], probs[b]])
    return keys, out


def evaluate(keys: pd.DataFrame, proba: np.ndarray) -> pd.Series:
    """Accuracy per AniFA fold (25 values, same test images for every system)."""
    ok = proba.argmax(1) == keys["label_idx"].to_numpy()
    return pd.Series(ok).groupby([keys["repeat"], keys["fold"]]).mean()


def compare(
    keys: pd.DataFrame, a: np.ndarray, b: np.ndarray, n_images: int
) -> dict[str, float | str]:
    """System ``b`` vs reference ``a`` on identical images."""
    fa, fb = evaluate(keys, a), evaluate(keys, b)
    t, p = corrected_repeated_cv_ttest((fb - fa).to_numpy(), 0.8 * n_images, 0.2 * n_images)
    y = keys["label_idx"].to_numpy()
    mc = []
    for r in sorted(keys["repeat"].unique()):
        sel = (keys["repeat"] == r).to_numpy()
        mc.append(mcnemar_exact(b[sel].argmax(1) == y[sel], a[sel].argmax(1) == y[sel]))
    return {
        "diff_pts": 100 * float((fb - fa).mean()),
        "t": t,
        "p": p,
        "mcnemar_b_c": "; ".join(f"{x[0]}/{x[1]}" for x in mc),
        "repeats_better": int(sum(x[0] > x[1] for x in mc)),
    }


def save_meta(dataset: str, info: dict) -> None:
    path = project_root() / "results" / "method" / "x92" / dataset / "fusion_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=1, default=str))


def provisional_smids_r0() -> pd.DataFrame | None:
    """Three-member SMIDS fusion on repeat 0 only (Ilhan & Serbes has one finished repeat).
    PROVISIONAL. Returns None if ``ilhan_serbes__r0.csv`` is not there yet. The Ilhan file
    must sit on the Kaggle partition (``kaggle-v1`` repeat 0)."""
    from spermtriage.method.folds import load_splits

    root = project_root()
    path = root / GPU_DIR / "smids" / "ilhan_serbes__r0.csv"
    if not path.exists():
        return None
    ilhan = pd.read_csv(path)
    ilhan = ilhan[ilhan["repeat"] == 0]
    ids = load_manifest("smids")["image_id"].to_numpy()
    kaggle = {i: k for r, k, _tr, te in load_splits("smids", "kaggle-v1", 1) for i in ids[te]}
    assert all(kaggle[i] == k for i, k in zip(ilhan["image_id"], ilhan["fold"], strict=True)), (
        "Ilhan SMIDS repeat 0 is not on the kaggle-v1 partition"
    )
    keys, probs = aligned("smids")
    sel = (keys["repeat"] == 0).to_numpy()
    k0 = keys[sel].reset_index(drop=True)
    p = {m: v[sel] for m, v in probs.items()}
    rows = ilhan.set_index("image_id").loc[k0["image_id"]]
    p["ilhan_serbes"] = rows.filter(like="prob_").to_numpy(dtype=float)
    systems_r0 = {
        **p,
        "F1 linear pool (3 members)": linear_pool(list(p.values())),
        "F1 linear pool (AniFA + Kılıç)": linear_pool([p["anifa"], p["kilic_full"]]),
        "F1 linear pool (two CNNs)": linear_pool([p["kilic_full"], p["ilhan_serbes"]]),
    }
    y = k0["label_idx"].to_numpy()
    out = []
    for name, prob in systems_r0.items():
        ok = prob.argmax(1) == y
        b, c, pv = mcnemar_exact(ok, systems_r0["anifa"].argmax(1) == y)
        out.append(
            {
                "system": name,
                "repeat0_accuracy": 100 * ok.mean(),
                "errors": int((~ok).sum()),
                "vs_anifa_b_c": f"{b}/{c}",
                "mcnemar_p": pv,
            }
        )
    return pd.DataFrame(out)
