"""The pre-registered SMIDS final analysis (docs/method/08_experiments_92.md, "SMIDS FINAL
ANALYSIS"). Run once Session B's x92_session_b.zip is unzipped at the repository root.
Writes results/method/x92/smids/smids_final.json.

Usage: python scripts/smids_final_92.py
"""

from __future__ import annotations

import json
import sys

from spermtriage.method.fusion92 import smids_final

if __name__ == "__main__":
    res = smids_final()
    if res is None:
        sys.exit("Session B predictions not found (results/method/v1-kaggle/smids/).")
    print(json.dumps(res, indent=1, default=float))
