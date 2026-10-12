"""Confirmatory analyses of Sessions D and E, exactly as pre-registered
(``docs/method/12_experiments_95b.md`` §6).

    python scripts/confirm_95b.py setb    # HuSHeM set B (only if a member was promoted)
    python scripts/confirm_95b.py smids   # SMIDS certified triage

``setb`` first runs AniFA on set B (CPU, purged, tag ``x95b-setB``), pins the early-stopping
splits of the session and refits AniFA and Kılıç's SVM stage on their 85% parts (for the
approximate certificates). ``smids`` fits AniFA on each fold's fit part and checks every
fold's fit, calibration and early-stopping indices against the session's.
"""

from __future__ import annotations

import argparse
import json

from spermtriage.method import confirm95b, experiment
from spermtriage.method import heldout95b as ho


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["setb", "smids"])
    args = ap.parse_args()
    if args.which == "setb":
        experiment.run("hushem", ["anifa"], "x95b-setB", purge=True, split_seed=20251030, inner_k=5)
        ho.pin("x95b-setB", "hushem")
        ho.refit_anifa("x95b-setB", "hushem")
        ho.refit_kilic_svm("x95b-setB", "hushem")
        res = confirm95b.confirm_setb()
        print(
            json.dumps(
                {k: res[k] for k in ("systems_acc_mean", "H1_S_vs_F1", "check_95")},
                indent=1,
                default=float,
            )
        )
    else:
        res = confirm95b.confirm_smids()
        print(
            json.dumps(
                {
                    "primary": res["primary_ltt_coverage_T_vs_AniFA"],
                    "T*": res["certificates"]["T*"],
                    "AniFA": res["certificates"]["AniFA"],
                    "full_coverage": res["full_coverage_acc_mean"],
                    "check_95": res["check_95_full_coverage"],
                },
                indent=1,
                default=float,
            )
        )


if __name__ == "__main__":
    main()
