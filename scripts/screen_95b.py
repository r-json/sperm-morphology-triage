"""Zero-GPU stages of the 95b push (``docs/method/12_experiments_95b.md``), one CPU job at a time.

    python scripts/screen_95b.py pin     # re-derive, check and pin the early-stopping splits
    python scripts/screen_95b.py refit   # AniFA and Kılıç's SVM stage on the 85% fit parts
    python scripts/screen_95b.py c0      # corrections (B1, B5)
    python scripts/screen_95b.py z1      # Kılıç head vs SVM inside G2 (HuSHeM)
    python scripts/screen_95b.py z23     # SMIDS score form (Z2) and learned combiner (Z3)

Outputs: ``results/method/heldout/`` (pinned splits) and ``results/method/x95b/``.
"""

from __future__ import annotations

import argparse
import json
import logging

from spermtriage.method import heldout95b as ho
from spermtriage.method import screen95b as sc

RUNS = [("x92-origA", "hushem"), ("x92-confirmA", "hushem"), ("v1-kaggle", "smids")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pin", "refit", "c0", "z1", "z23"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.stage == "pin":
        summary = {}
        for tag, ds in RUNS:
            h = ho.pin(tag, ds)
            check = ho.split_check(tag, ds)
            check.to_csv(sc.screen_dir() / f"split_check_{ds}_{tag}.csv", index=False)
            summary[f"{ds}/{tag}"] = {
                "sha256": h,
                "folds": int(check[["repeat", "fold"]].drop_duplicates().shape[0]),
                "heldout_per_fold": float(
                    check.groupby(["repeat", "fold"]).n_heldout.first().mean()
                ),
                "clean_per_fold": float(
                    check.groupby(["repeat", "fold"]).n_heldout_clean.first().mean()
                ),
                "by_network": check.groupby("network")[
                    ["acc_fit", "acc_heldout", "acc_wrong_seed_control"]
                ]
                .mean()
                .round(4)
                .to_dict(orient="index"),
            }
        print(json.dumps(summary, indent=1))
        sc.write(summary, "split_check")
    elif args.stage == "refit":
        for tag, ds in RUNS:
            ho.refit_anifa(tag, ds)
            if ds == "hushem":
                ho.refit_kilic_svm(tag, ds)
    elif args.stage == "c0":
        res = {
            "x95_anifa_smids_certificate": sc.c0_x95_certificate(),
            "h12": sc.c0_h12(),
        }
        ties = sc.c0_ties()
        res["ties_max_abs_diff_pts"] = float(ties["diff_pts"].abs().max())
        res["ties_rows_changed"] = int((ties["diff_pts"].abs() > 1e-9).sum())
        print(json.dumps(res, indent=1, default=float))
        sc.write(res, "c0")
    elif args.stage == "z1":
        res = sc.z1()
        print(json.dumps(res["decision"], indent=1))
        sc.write(res, "z1")
    else:
        res = sc.z2_z3()
        print(json.dumps({"z2": res["z2"]["score_form"], "z3": res["z3"]["secondary_in_E"]}))
        sc.write(res, "z2_z3")


if __name__ == "__main__":
    main()
