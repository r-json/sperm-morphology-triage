"""Final report for the 92% brief (``docs/method/09_results_92.md``).

* **Everything tried** on every evaluation set, each system compared with AniFA and with the
  best single GPU baseline on that set. Holm is applied over all rows of the table, one family
  per reference. This is a post-hoc summary: the pre-registered tests in
  ``08_experiments_92.md`` take precedence, and their results are quoted beside each row.
* **Ablations of F1** (member removal) and the agreement decomposition: F1's accuracy grouped
  by how many members are right.

Inference cost per image (CPU, 4 threads; ``08_experiments_92.md``) is the sum over members.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import max_coverage_at_accuracy
from spermtriage.evaluation.stats import holm
from spermtriage.method import fusion92 as fu
from spermtriage.method.gscreen92 import fold_views, load_members, load_screen_probs

MEMBERS = ("anifa", "kilic_full", "ilhan_serbes")
LABEL = {"anifa": "AniFA", "kilic_full": "Kılıç full", "ilhan_serbes": "Ilhan & Serbes"}
# Seconds per image (measured 2026-10-08; 8 views = one batch of 8).
COST = {
    "anifa": 1.611,
    "kilic_full": 0.159,
    "ilhan_serbes": 0.703,
    "kilic_8view": 1.212,
    "ilhan_8view": 3.300,
}


@dataclass
class EvalSet:
    name: str
    dataset: str
    keys: pd.DataFrame  # repeat, fold (t-test grouping), image_id, label_idx
    members: dict[str, np.ndarray]
    systems: dict[str, np.ndarray]
    cost: dict[str, float]
    pairing: str
    preregistered: dict[str, str] = field(default_factory=dict)


def _pairs(m: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    a, k, i = m["anifa"], m["kilic_full"], m["ilhan_serbes"]
    return {
        "F1 linear pool": fu.linear_pool([a, k, i]),
        "C2: Kılıç + Ilhan & Serbes": fu.linear_pool([k, i]),
        "AniFA + Kılıç": fu.linear_pool([a, k]),
        "AniFA + Ilhan & Serbes": fu.linear_pool([a, i]),
    }


def _sum(*names: str) -> float:
    return round(sum(COST[n] for n in names), 3)


def eval_sets() -> list[EvalSet]:
    sets = []
    rule_cost = _sum("anifa", "kilic_full", "ilhan_serbes")
    for ds, label in (("hushem", "HuSHeM"), ("smids", "SMIDS")):
        keys, sp = fu.systems(ds)
        members = {m: sp[m] for m in MEMBERS}
        rules = {k: v for k, v in sp.items() if k.startswith("F") and not k.startswith("F1 pair")}
        pairs = _pairs(members)
        systems = {**rules, **{k: pairs[k] for k in list(pairs)[1:]}}
        cost = {k: rule_cost for k in rules} | {
            "C2: Kılıç + Ilhan & Serbes": _sum("kilic_full", "ilhan_serbes"),
            "AniFA + Kılıç": _sum("anifa", "kilic_full"),
            "AniFA + Ilhan & Serbes": _sum("anifa", "ilhan_serbes"),
        }
        sets.append(
            EvalSet(
                f"{label}, original seeds (Step 2)",
                ds,
                keys,
                members,
                systems,
                cost,
                "AniFA v1 + Kaggle CNNs (unpurged), per image on AniFA's folds",
            )
        )
        if ds == "smids":
            sel = keys["repeat"].isin(fu.SMIDS_CONFIRM).to_numpy()
            k2 = keys[sel].reset_index(drop=True)
            m2 = {m: p[sel] for m, p in members.items()}
            p2 = _pairs(m2)
            sets.append(
                EvalSet(
                    "SMIDS, repeats 2-5 (confirmatory)",
                    ds,
                    k2,
                    m2,
                    {k: p2[k] for k in ("F1 linear pool", "C2: Kılıç + Ilhan & Serbes")},
                    {
                        "F1 linear pool": rule_cost,
                        "C2: Kılıç + Ilhan & Serbes": cost["C2: Kılıç + Ilhan & Serbes"],
                    },
                    "as above; Ilhan & Serbes repeats 2-5 held out",
                )
            )
    # HuSHeM on AniFA's partition, all members purged and fold-paired (G-screen).
    k, p = load_screen_probs(project_root() / "results" / "method" / "x92" / "gscreen")
    m = {"anifa": p["AniFA"], "kilic_full": p["Kılıç full"], "ilhan_serbes": p["Ilhan & Serbes"]}
    pairs = _pairs(m)
    sets.append(
        EvalSet(
            "HuSHeM, AniFA's partition re-run (x92-origA)",
            "hushem",
            k,
            m,
            {
                "F1 linear pool": pairs["F1 linear pool"],
                "C2: Kılıç + Ilhan & Serbes": pairs["C2: Kılıç + Ilhan & Serbes"],
                "G1: Kılıç + shape in its SVM stage": p["G1"],
                "G2: 8-view averaging of both CNNs": p["G2"],
                "G12: G1 + G2": p["G12 (primary)"],
            },
            {
                "F1 linear pool": rule_cost,
                "C2: Kılıç + Ilhan & Serbes": _sum("kilic_full", "ilhan_serbes"),
                "G1: Kılıç + shape in its SVM stage": round(rule_cost + 0.001, 3),
                "G2: 8-view averaging of both CNNs": _sum("anifa", "kilic_8view", "ilhan_8view"),
                "G12: G1 + G2": round(_sum("anifa", "kilic_8view", "ilhan_8view") + 0.001, 3),
            },
            "all purged, identical folds",
        )
    )
    # HuSHeM confirmation set A, with G2 from the saved views.
    keys, probs, _ = load_members("x92-confirmA", "hushem")
    kt, it = np.zeros_like(probs["anifa"]), np.zeros_like(probs["anifa"])
    for f in fold_views("x92-confirmA", "hushem", keys, probs).values():
        kt[f["rows"]], it[f["rows"]] = f["kilic_tta"], f["ilhan_tta"]
    pairs = _pairs(probs)
    sets.append(
        EvalSet(
            "HuSHeM, confirmation set A (seeds 20251020-24)",
            "hushem",
            keys,
            {m: probs[m] for m in MEMBERS},
            {
                "F1 linear pool": pairs["F1 linear pool"],
                "C2: Kılıç + Ilhan & Serbes": pairs["C2: Kılıç + Ilhan & Serbes"],
                "G2: 8-view averaging of both CNNs": fu.linear_pool([probs["anifa"], kt, it]),
            },
            {
                "F1 linear pool": rule_cost,
                "C2: Kılıç + Ilhan & Serbes": _sum("kilic_full", "ilhan_serbes"),
                "G2: 8-view averaging of both CNNs": _sum("anifa", "kilic_8view", "ilhan_8view"),
            },
            "all purged, identical folds",
        )
    )
    return sets


def _scores(keys: pd.DataFrame, p: np.ndarray) -> dict[str, float]:
    y = keys["label_idx"].to_numpy()
    acc = fu.evaluate(keys, p)
    ok = p.argmax(1) == y
    return {
        "acc_mean": 100 * float(acc.mean()),
        "acc_sd": 100 * float(acc.std(ddof=1)),
        "errors_per_repeat": float((~ok).sum() / keys["repeat"].nunique()),
        "coverage_at_95": 100 * float(max_coverage_at_accuracy(p.max(1), ok, 0.95)),
    }


def everything_tried(sets: list[EvalSet]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(systems table with Holm per reference over all rows; baselines vs AniFA)."""
    rows, base_rows = [], []
    for s in sets:
        n = load_manifest(s.dataset).shape[0]
        best = max(
            ("kilic_full", "ilhan_serbes"), key=lambda m: fu.evaluate(s.keys, s.members[m]).mean()
        )
        for m in MEMBERS:
            row = {
                "set": s.name,
                "system": LABEL[m],
                **_scores(s.keys, s.members[m]),
                "cost_s": COST[m],
            }
            if m != "anifa":
                c = fu.compare(s.keys, s.members["anifa"], s.members[m], n)
                row |= {
                    "vs_anifa_pts": c["diff_pts"],
                    "vs_anifa_p": c["p"],
                    "vs_anifa_mcnemar": c["mcnemar_b_c"],
                }
            row["best_single"] = m == best
            base_rows.append(row)
        for name, p in s.systems.items():
            ca = fu.compare(s.keys, s.members["anifa"], p, n)
            cb = fu.compare(s.keys, s.members[best], p, n)
            rows.append(
                {
                    "set": s.name,
                    "system": name,
                    **_scores(s.keys, p),
                    "cost_s": s.cost[name],
                    "best_single": LABEL[best],
                    "vs_anifa_pts": ca["diff_pts"],
                    "vs_anifa_p": ca["p"],
                    "vs_anifa_repeats_better": ca["repeats_better"],
                    "vs_best_pts": cb["diff_pts"],
                    "vs_best_p": cb["p"],
                    "vs_best_repeats_better": cb["repeats_better"],
                    "pairing": s.pairing,
                }
            )
    table = pd.DataFrame(rows)
    for ref in ("vs_anifa", "vs_best"):
        table[f"{ref}_p_holm"] = holm(table[f"{ref}_p"].tolist())
    base = pd.DataFrame(base_rows)
    has_p = base["vs_anifa_p"].notna()
    base.loc[has_p, "vs_anifa_p_holm"] = holm(base.loc[has_p, "vs_anifa_p"].tolist())
    return table, base


def agreement(sets: list[EvalSet]) -> pd.DataFrame:
    """F1's accuracy grouped by the number of members right (0-3), per set."""
    rows = []
    for s in sets:
        y = s.keys["label_idx"].to_numpy()
        right = np.stack([s.members[m].argmax(1) == y for m in MEMBERS], 1).sum(1)
        f1 = fu.linear_pool([s.members[m] for m in MEMBERS]).argmax(1) == y
        for k in range(4):
            sel = right == k
            rows.append(
                {
                    "set": s.name,
                    "members_right": k,
                    "share_of_images": 100 * float(sel.mean()),
                    "f1_accuracy": 100 * float(f1[sel].mean()) if sel.any() else np.nan,
                    "f1_right_per_repeat": float(f1[sel].sum() / s.keys["repeat"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def ablations(sets: list[EvalSet]) -> pd.DataFrame:
    """Member removal for F1 on every set (descriptive)."""
    rows = []
    for s in sets:
        pairs = _pairs(s.members)
        for name, p in {**{LABEL[m]: s.members[m] for m in MEMBERS}, **pairs}.items():
            rows.append({"set": s.name, "system": name, **_scores(s.keys, p)})
    return pd.DataFrame(rows)
