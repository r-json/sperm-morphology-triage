"""Run the pre-registered confirmatory analysis on set A (docs/method/08_experiments_92.md).

Needs results/method/x92-confirmA/hushem/{anifa,kilic_full,ilhan_serbes}__predictions.csv.
Usage: python scripts/confirm_92.py
"""

from __future__ import annotations

import json

from spermtriage.method.fusion92 import confirmatory

if __name__ == "__main__":
    print(json.dumps(confirmatory(), indent=1, default=float))
