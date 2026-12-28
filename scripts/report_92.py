"""Final tables for the 92% brief (docs/method/09_results_92.md): everything tried with Holm vs
AniFA and vs the best single baseline (post-hoc summary families), baselines vs AniFA, F1's
member ablations and the agreement decomposition. Writes results/method/x92/report/.

Usage: python scripts/report_92.py
"""

from __future__ import annotations

import pandas as pd

from spermtriage.config import project_root
from spermtriage.method.report92 import ablations, agreement, eval_sets, everything_tried

if __name__ == "__main__":
    out = project_root() / "results" / "method" / "x92" / "report"
    out.mkdir(parents=True, exist_ok=True)
    sets = eval_sets()
    table, base = everything_tried(sets)
    tables = {
        "everything_tried": table,
        "baselines_vs_anifa": base,
        "agreement": agreement(sets),
        "ablations": ablations(sets),
    }
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        print(f"== {name}")
        print(df.round(3).to_string(index=False))
        print()
