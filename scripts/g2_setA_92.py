"""The pre-registered G2 check on HuSHeM set A (docs/method/08_experiments_92.md, "G2 CHECK ON
SET A"). Writes results/method/x92/g2_setA/g2_check.json.

Usage: python scripts/g2_setA_92.py
"""

from __future__ import annotations

import json

from spermtriage.method.gscreen92 import g2_check

if __name__ == "__main__":
    print(json.dumps(g2_check(), indent=1, default=float))
