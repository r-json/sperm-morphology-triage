"""Step 2 of the 92% brief: CPU fusion on the saved predictions (pre-registered in
docs/method/08_experiments_92.md). Writes results/method/x92/*.

Usage: python scripts/fusion_92.py [hushem] [smids]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import max_coverage_at_accuracy
from spermtriage.evaluation.stats import holm
from spermtriage.method.fusion92 import (
    aligned,
    compare,
    diversity,
    evaluate,
    provisional_smids_r0,
    systems,
)

CANDIDATES = [
    "F1 linear pool",
    "F2 log-linear pool",
    "F3 majority vote",
    "F4 margin-gated",
    "F5 view-gated",
]
BEST_GPU = {"hushem": "ilhan_serbes", "smids": "kilic_full"}


def summary(keys: pd.DataFrame, sys_probs: dict[str, np.ndarray], ds: str) -> pd.DataFrame:
    y = keys["label_idx"].to_numpy()
    rows = []
    for name, p in sys_probs.items():
        folds = evaluate(keys, p)
        ok = p.argmax(1) == y
        per_rep = pd.Series(ok).groupby(keys["repeat"]).mean()
        rows.append(
            {
                "dataset": ds,
                "system": name,
                "acc_mean": 100 * folds.mean(),
                "acc_sd": 100 * folds.std(ddof=1),
                "per_repeat": " / ".join(f"{100 * a:.1f}" for a in per_rep),
                "errors_per_repeat": float((~ok).sum() / keys["repeat"].nunique()),
                "coverage_at_95_pooled": 100 * max_coverage_at_accuracy(p.max(1), ok, 0.95),
            }
        )
    return pd.DataFrame(rows)


def main(datasets: list[str]) -> None:
    out = project_root() / "results" / "method" / "x92"
    out.mkdir(parents=True, exist_ok=True)
    tables, comps, divs = [], [], []
    for ds in datasets:
        n = load_manifest(ds).shape[0]
        keys, probs = aligned(ds)
        divs.append(diversity(keys, probs).assign(dataset=ds))
        keys, sys_probs = systems(ds)
        tables.append(summary(keys, sys_probs, ds))
        refs = {"vs AniFA v1": "anifa", "vs best single GPU baseline": BEST_GPU[ds]}
        for family, ref in refs.items():
            if ref not in sys_probs:
                continue
            for cand in CANDIDATES:
                comps.append(
                    {
                        "family": family,
                        "dataset": ds,
                        "system": cand,
                        **compare(keys, sys_probs[ref], sys_probs[cand], n),
                    }
                )
        for gpu in [m for m in probs if m != "anifa"]:
            comps.append(
                {
                    "family": "GPU baseline vs AniFA v1",
                    "dataset": ds,
                    "system": gpu,
                    **compare(keys, sys_probs["anifa"], sys_probs[gpu], n),
                }
            )
    table = pd.concat(tables, ignore_index=True)
    comp = pd.DataFrame(comps)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby("family").groups.items():
        comp.loc[idx, "p_holm"] = holm(comp.loc[idx, "p"].tolist())
    div = pd.concat(divs, ignore_index=True)
    suffix = "_".join(datasets)
    table.to_csv(out / f"fusion_table_{suffix}.csv", index=False, float_format="%.4f")
    comp.to_csv(out / f"fusion_comparisons_{suffix}.csv", index=False, float_format="%.6f")
    div.to_csv(out / f"diversity_{suffix}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(div.round(4).to_string(index=False))
    print()
    print(table.round(2).to_string(index=False))
    print()
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["provisional-smids-r0"]:
        res = provisional_smids_r0()
        if res is None:
            print("ilhan_serbes__r0.csv not found in gpu_baseline_predictions/.../smids/")
        else:
            print("PROVISIONAL (SMIDS repeat 0 only, 2,947 images):")
            print(res.round(4).to_string(index=False))
            res.to_csv(
                project_root() / "results" / "method" / "x92" / "smids_provisional_r0.csv",
                index=False,
                float_format="%.4f",
            )
    else:
        main(sys.argv[1:] or ["hushem"])
