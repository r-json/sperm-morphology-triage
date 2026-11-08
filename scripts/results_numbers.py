"""Every manuscript number with its source, and the paper's generated LaTeX numbers.

Usage:
    python scripts/results_numbers.py                       # print results/main numbers (unchanged)
    python scripts/results_numbers.py --latex paper/generated
        # write numbers.tex, tab_*.tex and MANIFEST.csv, and paper/figures/*.pdf
    python scripts/results_numbers.py --check paper/generated
        # exit 1 if any generated file is missing or stale

The default mode prints, for each dataset / model in results/main/aggregate.csv, the quoted
columns, then the per-fold selective-accuracy check (summary.csv) and the statistical tests.
The LaTeX modes use the declarative registry in ``spermtriage.reporting.numbers``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from spermtriage.config import project_root

COLS = [
    ("accuracy_mean", 100),
    ("accuracy_sd", 100),
    ("pooled_accuracy_ci_lo", 100),
    ("pooled_accuracy_ci_hi", 100),
    ("macro_f1_mean", 100),
    ("macro_f1_sd", 100),
    ("kappa_mean", 1),
    ("mcc_mean", 1),
    ("temperature_mean", 1),
    ("pooled_ece_raw", 1),
    ("pooled_ece_ts", 1),
    ("pooled_nll_raw", 1),
    ("pooled_nll_ts", 1),
    ("pooled_brier_raw", 1),
    ("pooled_brier_ts", 1),
    ("aurc_msp_mean", 1),
    ("oracle_cov_at_target_msp_mean", 100),
    ("plugin_test_coverage_mean", 100),
    ("plugin_test_sel_acc_mean", 100),
    ("plugin_test_sel_acc_sd", 100),
    ("sgr_certified_folds", 1),
    ("sgr_test_coverage_mean", 100),
    ("sgr_test_coverage_sd", 100),
    ("sgr_test_sel_acc_mean", 100),
    ("sgr_test_sel_acc_sd", 100),
]


def print_main() -> None:
    r = project_root() / "results" / "main"
    agg = pd.read_csv(r / "aggregate.csv")
    summ = pd.read_csv(r / "summary.csv")
    tests = pd.read_csv(r / "statistical_tests.csv")
    for _, row in agg.iterrows():
        print(
            f"\n## {row['dataset']} / {row['model_id']} "
            f"(aggregate.csv; test folds {row['test_fold_sizes']})"
        )
        print(
            "  "
            + "; ".join(f"{c}={row[c] * m:.3f}" for c, m in COLS if c in row and pd.notna(row[c]))
        )
        n_folds = int(row["n_folds"])
        for t in ("lac_a0.10", "lac_a0.05", "lac_classwise_a0.10", "aps_rand_a0.10", "aps_a0.10"):
            if f"cov_{t}_mean" in row:
                print(
                    f"  {t}: cov {100 * row[f'cov_{t}_mean']:.1f}±{100 * row[f'cov_{t}_sd']:.1f} "
                    f"worst-class {100 * row[f'worstcls_{t}_mean']:.1f} "
                    f"size {row[f'size_{t}_mean']:.2f} "
                    f"singletons {100 * row[f'singleton_{t}_mean']:.1f}% "
                    f"feasible {int(row[f'feasible_{t}_folds'])}/{n_folds}"
                )
    print("\n## Per-fold selective accuracy vs the 95% target (summary.csv)")
    for (ds, m), g in summ.groupby(["dataset", "model_id"], sort=False):
        pl = [round(100 * x, 1) for x in g["plugin_test_sel_acc"] if x == x]
        sg = [round(100 * x, 1) for x in g["sgr_test_sel_acc"] if x == x]
        n_nan = int(g["plugin_test_sel_acc"].isna().sum())
        print(
            f"  {ds}/{m}: plug-in {pl} (below 95% in {sum(x < 95 for x in pl)}/{len(pl)} "
            f"defined folds; {n_nan} folds accept nothing); "
            f"SGR certified {int(g['sgr_certified'].sum())}/{len(g)}, realised {sg}"
        )
    print("\n## statistical_tests.csv")
    pd.set_option("display.width", 250)
    cols = [
        "family",
        "dataset",
        "metric",
        "comparison",
        "mean_diff",
        "statistic",
        "p",
        "p_holm",
        "effect_size_dz",
    ]
    print(tests[cols].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--latex", type=Path, help="write generated LaTeX into this directory")
    g.add_argument("--check", type=Path, help="exit 1 if this generated directory is stale")
    ap.add_argument(
        "--figures",
        type=Path,
        default=None,
        help="figure directory for --latex (default: <latex dir>/../figures)",
    )
    args = ap.parse_args(argv)
    if args.latex is None and args.check is None:
        print_main()
        return 0
    from spermtriage.reporting import numbers

    if args.check is not None:
        stale = numbers.check(args.check)
        for name in stale:
            print(f"stale: {args.check / name}")
        return 1 if stale else 0
    for p in numbers.export(args.latex):
        print(f"wrote {p}")
    from spermtriage.reporting.paper_figures import make_paper_figures

    for p in make_paper_figures(args.figures or args.latex.parent / "figures"):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
