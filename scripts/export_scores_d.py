"""Export per-image test scores of the confirmed SMIDS certificate for paper D's figures.

    python scripts/export_scores_d.py

Data export, not an analysis: for each Session E fold (SMIDS repeats 0-2) and each system
(T*, AniFA, Ilhan & Serbes 8-view), the pooled test-fold probabilities' confidence and
argmax, the fold's LTT threshold (fitted on C, exactly as in ``confirm95b.confirm_smids``),
and whether the image is accepted. The member predictions it reads (``_parts/*.npz``) are
not committed, so this export makes the figures and per-class numbers reproducible from a
clean checkout. It asserts that the per-fold coverage equals
``results/method/x95b/smidsB_certificates.csv`` / ``results/paper-v1/p2_p5_per_fold_coverage.csv``.
Writes ``results/paper-v1/smidsB_test_scores.csv.gz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_posthoc_d as ph

from spermtriage.data.integrity import load_manifest
from spermtriage.evaluation.selective import ltt_fixed_sequence


def main() -> None:
    folds = ph.load_folds()
    ph.check_against_committed(folds)
    ids = load_manifest(ph.DS)["image_id"].to_numpy()
    ref = pd.read_csv(ph.OUT / "p2_p5_per_fold_coverage.csv").set_index(["repeat", "fold"])
    frames = []
    for f in folds:
        y = f["y"]
        yc, yt = y[f["cal"]], y[f["test"]]
        for name, (pc, pt) in f["systems"].items():
            thr = ltt_fixed_sequence(pc.max(1), pc.argmax(1) == yc, ph.TARGET, ph.DELTA)
            conf = pt.max(1)
            acc = conf >= thr.threshold
            assert abs(acc.mean() - ref.loc[(f["r"], f["k"]), name]) < 1e-12, (name, f["r"])
            frames.append(
                pd.DataFrame(
                    {
                        "repeat": f["r"],
                        "fold": f["k"],
                        "system": name,
                        "image_id": ids[f["test"]],
                        "y": yt,
                        "pred": pt.argmax(1),
                        "conf": np.round(conf, 6),
                        "ltt_threshold": thr.threshold,
                        "accepted": acc,
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(ph.OUT / "smidsB_test_scores.csv.gz", index=False, compression="gzip")
    print(out.groupby("system")["accepted"].mean())


if __name__ == "__main__":
    main()
