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
def load_member(dataset: str, name: str) -> pd.DataFrame | None:
    """A member's predictions, or None while unavailable. SMIDS Ilhan & Serbes is assembled
    from the first Kaggle run (repeat 0) and Session B (repeats 1-4), see ``smids_ilhan``."""
    if dataset == "smids" and name == "ilhan_serbes":
        return smids_ilhan()
    path = project_root() / MEMBERS[dataset][name]
    return pd.read_csv(path) if path.exists() else None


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
    for name in MEMBERS[dataset]:
        d = load_member(dataset, name)
        if d is None or d["repeat"].nunique() < 5:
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


def confirmatory(
    tag: str = "x92-confirmA",
    folds_name: str = "seeds20251020-20251024",
    dataset: str = "hushem",
) -> dict:
    """The pre-registered confirmatory analysis (08_experiments_92.md), nothing more:
    H_A F1 vs C2 (primary), H_B F1 vs AniFA, corrected repeated-CV t-tests on the 25 identical
    folds, Holm over the two; the 92% check with its 95% interval; McNemar per repeat."""
    from scipy import stats

    from spermtriage.evaluation.stats import holm
    from spermtriage.method.folds import fold_hash

    root = project_root() / "results" / "method" / tag / dataset
    members = {
        m: pd.read_csv(root / f"{m}__predictions.csv")
        for m in ("anifa", "kilic_full", "ilhan_serbes")
    }
    expected = json.loads((project_root() / "results/method/folds/HASHES.json").read_text())[
        f"{dataset}/{folds_name}"
    ]
    for m, d in members.items():
        assert fold_hash(d) == expected, f"{m} is not on the pinned folds {folds_name}"
    key = ["repeat", "fold", "image_id"]
    base = members["anifa"].sort_values(key).reset_index(drop=True)
    probs = {}
    for m, d in members.items():
        d = d.sort_values(key).reset_index(drop=True)
        assert (d["image_id"] == base["image_id"]).all() and (
            d["label_idx"] == base["label_idx"]
        ).all()
        probs[m] = d.filter(like="prob_").to_numpy(dtype=float)
    keys = base[["repeat", "fold", "image_id", "label_idx"]]
    f1 = linear_pool(list(probs.values()))
    c2 = linear_pool([probs["kilic_full"], probs["ilhan_serbes"]])
    n = load_manifest(dataset).shape[0]
    n_rep = keys["repeat"].nunique()
    tests = {
        "H_A: F1 vs C2 (primary)": compare(keys, c2, f1, n),
        "H_B: F1 vs AniFA": compare(keys, probs["anifa"], f1, n),
    }
    raw_p = [float(t["p"]) for t in tests.values()]
    for t, p in zip(tests.values(), holm(raw_p), strict=True):
        t["p_holm"] = p
    acc = evaluate(keys, f1)
    s2 = float(acc.var(ddof=1))
    half = float(stats.t.ppf(0.975, len(acc) - 1) * np.sqrt((1 / len(acc) + 1 / 4) * s2))
    summary = {
        name: {
            "acc_mean": 100 * evaluate(keys, p).mean(),
            "acc_sd": 100 * evaluate(keys, p).std(ddof=1),
            "errors_per_repeat": float((p.argmax(1) != keys["label_idx"].to_numpy()).sum() / n_rep),
        }
        for name, p in {
            "AniFA": probs["anifa"],
            "Kılıç full": probs["kilic_full"],
            "Ilhan & Serbes": probs["ilhan_serbes"],
            "C2 (two CNNs)": c2,
            "F1": f1,
        }.items()
    }
    result = {
        "folds": folds_name,
        "summary": summary,
        "tests": tests,
        "check_92": {
            "f1_mean": 100 * float(acc.mean()),
            "ci95": [100 * (acc.mean() - half), 100 * (acc.mean() + half)],
            "passes": bool(acc.mean() >= 0.92),
        },
    }
    (root / "confirmatory_result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


# --------------------------------------------------------------------------- SMIDS final
# Pre-registered in 08_experiments_92.md ("SMIDS FINAL ANALYSIS") before Session B's results
# existed. Repeat 0 ("repeat 1") was looked at in the provisional analysis, so the
# confirmatory set is repeats 1-4 (0-based); all 5 repeats are descriptive.
SESSION_B = Path("results/method/v1-kaggle/smids")
SESSION_B_COMMIT = "9e598c2f9d43b341fd9a00087cb10039441cc896"
SMIDS_CONFIRM = (1, 2, 3, 4)
SMIDS_PARTITIONS = {"anifa": "seeds20251005-20251009", "cnn": "kaggle-v1"}


def _pinned_hash(dataset: str, folds_name: str) -> str:
    hashes = json.loads((project_root() / "results/method/folds/HASHES.json").read_text())
    return str(hashes[f"{dataset}/{folds_name}"])


def fold_of(dataset: str, folds_name: str) -> dict[tuple[int, str], int]:
    """(repeat, image_id) -> fold on a pinned partition."""
    from spermtriage.method.folds import load_splits

    ids = load_manifest(dataset)["image_id"].to_numpy()
    return {(r, i): k for r, k, _tr, te in load_splits(dataset, folds_name) for i in ids[te]}


def smids_ilhan() -> pd.DataFrame | None:
    """Ilhan & Serbes on SMIDS, 5 repeats on ``kaggle-v1``: repeat 0 from the first Kaggle run,
    repeats 1-4 from Session B. None until Session B's predictions exist; any failed
    completeness or provenance check raises."""
    root = project_root()
    path = root / SESSION_B / "ilhan_serbes__predictions.csv"
    if not path.exists():
        return None
    meta = json.loads((root / SESSION_B / "ilhan_serbes__meta.json").read_text())
    checks = {
        "folds": meta["folds"] == "kaggle-v1",
        "folds_sha256": meta["folds_sha256"] == _pinned_hash("smids", "kaggle-v1"),
        "unpurged": meta["purge_near_duplicates"] is False,
        "sklearn 1.9.1": meta["versions"]["sklearn"] == "1.9.1",
        "20 folds": meta["folds_done"] == 20,
        "stage 1 on HuSHeM": meta["source"] == "hushem",
        "commit": meta["code_commit"] == SESSION_B_COMMIT,
    }
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, f"Session B check failed: {failed}"
    r0 = pd.read_csv(root / GPU_DIR / "smids" / "ilhan_serbes__r0.csv")
    rest = pd.read_csv(path)
    assert set(r0["repeat"]) == {0} and set(rest["repeat"]) == set(SMIDS_CONFIRM)
    d = pd.concat([r0, rest], ignore_index=True)
    n = load_manifest("smids").shape[0]
    for r, g in d.groupby("repeat"):
        assert len(g) == n and g["image_id"].nunique() == n, f"repeat {r} incomplete"
    kaggle = fold_of("smids", "kaggle-v1")
    assert all(
        kaggle[(r, i)] == k for r, i, k in zip(d["repeat"], d["image_id"], d["fold"], strict=True)
    ), "Ilhan & Serbes SMIDS is not on the kaggle-v1 partition"
    p = d.filter(like="prob_").to_numpy(dtype=float)
    assert np.allclose(p.sum(1), 1, atol=1e-4)
    assert (p[np.arange(len(p)), d["pred"].to_numpy()] >= p.max(1) - 1e-6).all()
    return d


def leak_flags(
    keys: pd.DataFrame, partitions: list[dict[tuple[int, str], int]], pairs: list[tuple[str, str]]
) -> np.ndarray:
    """Per row (repeat, image_id): True if, on any member's partition, a near-duplicate of
    the image was in that repeat's training fold (members unpurged: training = other folds)."""
    hit: set[tuple[int, str]] = set()
    for fold in partitions:
        for r in keys["repeat"].unique():
            for a, b in pairs:
                if fold[(r, a)] != fold[(r, b)]:
                    hit |= {(r, a), (r, b)}
    return np.array([(r, i) in hit for r, i in zip(keys["repeat"], keys["image_id"], strict=True)])


def final_analysis(
    keys: pd.DataFrame,
    probs: dict[str, np.ndarray],
    alt_fold: np.ndarray,
    leak: np.ndarray,
    n_images: int,
    confirm: tuple[int, ...] = SMIDS_CONFIRM,
) -> dict:
    """The pre-registered SMIDS final analysis. ``keys``: repeat, fold (AniFA's: the primary
    grouping for the corrected t-test), image_id, label_idx. ``alt_fold``: the CNNs' fold per
    row (sensitivity grouping). ``leak``: near-duplicate flag per row."""
    from scipy import stats

    from spermtriage.evaluation.stats import holm

    a, kf, il = probs["anifa"], probs["kilic_full"], probs["ilhan_serbes"]
    f1, c2 = linear_pool([a, kf, il]), linear_pool([kf, il])
    systems_ = {"AniFA": a, "Kılıç full": kf, "Ilhan & Serbes": il, "C2 (two CNNs)": c2, "F1": f1}
    y = keys["label_idx"].to_numpy()
    sel = keys["repeat"].isin(confirm).to_numpy()
    kc = keys[sel].reset_index(drop=True)

    def tests_on(k: pd.DataFrame) -> dict[str, dict]:
        t = {
            "H_A: F1 vs C2 (primary)": compare(k, c2[sel], f1[sel], n_images),
            "H_B: F1 vs AniFA": compare(k, a[sel], f1[sel], n_images),
        }
        for v, p in zip(t.values(), holm([float(v["p"]) for v in t.values()]), strict=True):
            v["p_holm"] = p
        return t

    acc = evaluate(kc, f1[sel])
    s2 = float(acc.var(ddof=1))
    half = float(stats.t.ppf(0.975, len(acc) - 1) * np.sqrt((1 / len(acc) + 1 / 4) * s2))
    ok = f1.argmax(1) == y
    rest = float(ok[sel & ~leak].mean())
    mcnemar_all = {}
    for name, ref in (("F1 vs C2", c2), ("F1 vs AniFA", a)):
        rows = []
        for r in sorted(keys["repeat"].unique()):
            m = (keys["repeat"] == r).to_numpy()
            b, c, pv = mcnemar_exact(ok[m], ref[m].argmax(1) == y[m])
            rows.append({"repeat": int(r), "seen": r not in confirm, "b": b, "c": c, "p": pv})
        mcnemar_all[name] = rows
    descriptive = {}
    for name, p in systems_.items():
        right = p.argmax(1) == y
        conf_acc = evaluate(kc, p[sel])
        descriptive[name] = {
            "confirm_acc_mean": 100 * float(conf_acc.mean()),
            "confirm_acc_sd": 100 * float(conf_acc.std(ddof=1)),
            "all5_acc_mean": 100 * float(evaluate(keys, p).mean()),
            "per_repeat": [100 * float(right[keys["repeat"] == r].mean()) for r in range(5)],
            "errors_per_repeat_confirm": float((~right[sel]).sum() / len(confirm)),
        }
    return {
        "confirm_repeats_0based": list(confirm),
        "tests": tests_on(kc),
        "sensitivity_cnn_partition_grouping": tests_on(kc.assign(fold=np.asarray(alt_fold)[sel])),
        "check_92": {
            "f1_mean": 100 * float(acc.mean()),
            "ci95": [100 * (float(acc.mean()) - half), 100 * (float(acc.mean()) + half)],
            "passes": bool(acc.mean() >= 0.92),
            "pooled_acc": 100 * float(ok[sel].mean()),
            "leaked_per_repeat": float(leak[sel].sum() / len(confirm)),
            "acc_non_leaked": 100 * rest,
            "inflation_pts": 100 * (float(ok[sel].mean()) - rest),
            "robust_to_near_duplicates": bool(acc.mean() >= 0.92 and rest >= 0.92),
        },
        "mcnemar_per_repeat_exact": mcnemar_all,
        "descriptive": descriptive,
    }


def smids_final() -> dict | None:
    """Load, check and run the pre-registered SMIDS final analysis; None until Session B's
    predictions exist. Writes ``results/method/x92/smids/smids_final.json``."""
    from spermtriage.method.folds import fold_hash
    from spermtriage.method.leakage import near_duplicate_pairs

    keys, probs = aligned("smids")
    if "ilhan_serbes" not in probs:
        return None
    root = project_root()
    assert fold_hash(pd.read_csv(root / MEMBERS["smids"]["anifa"])) == _pinned_hash(
        "smids", SMIDS_PARTITIONS["anifa"]
    )
    assert fold_hash(pd.read_csv(root / MEMBERS["smids"]["kilic_full"])) == _pinned_hash(
        "smids", SMIDS_PARTITIONS["cnn"]
    )
    parts = {k: fold_of("smids", v) for k, v in SMIDS_PARTITIONS.items()}
    alt = np.array(
        [parts["cnn"][(r, i)] for r, i in zip(keys["repeat"], keys["image_id"], strict=True)]
    )
    ids = load_manifest("smids")["image_id"].to_numpy()
    pairs = [(ids[x], ids[z]) for x, z in near_duplicate_pairs("smids")]
    leak = leak_flags(keys, list(parts.values()), pairs)
    res = final_analysis(keys, probs, alt, leak, len(ids))
    out = root / "results" / "method" / "x92" / "smids" / "smids_final.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    return res
