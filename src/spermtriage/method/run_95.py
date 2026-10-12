"""The 95% push (``docs/method/06_experiments_95.md``): ``python -m spermtriage.method.run_95``.

Stages:

  features   cache frames, extended shape descriptors and one backbone's canonical views
  screen     inner-CV only, outer repeat 0 (no outer test fold is touched); then summary
  summary    inner stacked log-loss / accuracy of every screened method
  outer      promoted methods on the existing 5x5 outer folds (each configuration once)
  confirm    the single winner on fresh 5x5 seeds (``FRESH_SEED``), never used before
  ablate     the winner's ablations on outer repeat 0 (explanation only, not selection)
  selective  certified "refer to expert" coverage (SGR on a 20% calibration split)
  crossfit   approximate certified coverage (SGR on the training fold's inner OOF)

All stages purge near-duplicates of each fold's test images from its training fold.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.method import experiment
from spermtriage.method.features import extended_shape, frames_and_shape, view_features
from spermtriage.method.run_study import INNER_K
from spermtriage.method.selective95 import crossfit_run, selective_run

SCREEN_TAG, OUTER_TAG, CONFIRM_TAG = "x95-screen", "x95", "x95-confirm"
ABLATION_TAG, SELECTIVE_TAG = "x95-ablations", "x95-selective"


def screen_summary(dataset: str, tag: str = SCREEN_TAG) -> pd.DataFrame:
    rows = []
    for path in sorted((project_root() / "results" / "method" / tag / dataset).glob("*_meta.json")):
        meta = json.loads(path.read_text())
        if not isinstance(meta.get("folds"), list) or "inner_acc" not in meta["folds"][0]:
            continue  # not an inner-CV screen of experiment.run (e.g. a fine-tuning meta)
        key = "stack" if "stack" in meta["folds"][0]["inner_acc"] else None
        acc = [f["inner_acc"][key or next(iter(f["inner_acc"]))] for f in meta["folds"]]
        loss = [f["inner_logloss"][key or next(iter(f["inner_logloss"]))] for f in meta["folds"]]
        rows.append(
            {
                "method": meta["method"],
                "inner_acc": 100 * np.mean(acc),
                "inner_acc_sd": 100 * np.std(acc, ddof=1),
                "inner_logloss": np.mean(loss),
                "folds": len(acc),
                "minutes": meta["seconds"] / 60,
            }
        )
    return pd.DataFrame(rows).sort_values("inner_logloss")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "features",
            "screen",
            "summary",
            "outer",
            "confirm",
            "ablate",
            "selective",
            "crossfit",
        ],
    )
    ap.add_argument("--dataset", nargs="*", default=["hushem"])
    ap.add_argument("--methods", nargs="*", default=["anifa"])
    ap.add_argument("--backbone", default="dinov2_vits14", help="features stage only")
    ap.add_argument("--masked", action="store_true", help="features stage: H5 masked views")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for ds in args.dataset:
        k = INNER_K.get(ds, 5)
        if args.stage == "features":
            frames, _ = frames_and_shape(ds)
            extended_shape(ds)
            view_features(ds, args.backbone, True, frames, checkpoint_every=24, masked=args.masked)
        elif args.stage == "screen":
            experiment.run(
                ds, args.methods, SCREEN_TAG, repeats=1, inner_only=True, inner_k=k, purge=True
            )
            print(screen_summary(ds).to_string(index=False, float_format="%.3f"))
        elif args.stage == "summary":
            print(screen_summary(ds).to_string(index=False, float_format="%.3f"))
        elif args.stage == "outer":
            experiment.run(ds, args.methods, OUTER_TAG, repeats=5, inner_k=k, purge=True)
        elif args.stage == "ablate":
            experiment.run(ds, args.methods, ABLATION_TAG, repeats=1, inner_k=k, purge=True)
        elif args.stage == "selective":
            for method in args.methods:
                selective_run(ds, method, inner_k=k, tag=SELECTIVE_TAG)
        elif args.stage == "crossfit":
            for method in args.methods:
                crossfit_run(ds, method, inner_k=k, tag=SELECTIVE_TAG)
        elif args.stage == "confirm":
            experiment.run(
                ds,
                args.methods,
                CONFIRM_TAG,
                repeats=5,
                inner_k=k,
                purge=True,
                split_seed=experiment.FRESH_SEED,
            )


if __name__ == "__main__":
    main()
