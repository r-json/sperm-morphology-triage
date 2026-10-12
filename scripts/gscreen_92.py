"""The pre-registered G-screen (docs/method/08_experiments_92.md): CPU candidates on Session A's
instrumented runs, HuSHeM x92-origA. Writes results/method/x92/gscreen/.

Usage: python scripts/gscreen_92.py
"""

from __future__ import annotations

import pandas as pd

from spermtriage.config import project_root
from spermtriage.method.gscreen92 import save, screen

if __name__ == "__main__":
    table, comp, sel, probs = screen()
    save(table, comp, sel, project_root() / "results" / "method" / "x92" / "gscreen", probs)
    pd.set_option("display.width", 220)
    print(table.round(2).to_string(index=False))
    print()
    print(comp.round(4).to_string(index=False))
    print()
    print(sel.drop(columns=["repeat", "fold"]).value_counts().to_string())
