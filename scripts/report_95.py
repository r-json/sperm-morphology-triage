"""Deliverable 1 of the 95% push: every method on both datasets, with paired significance.

Rows are (label, tag, method). Two comparison families, each Holm-adjusted on its own:
  * vs AniFA (purged), the clean paired reference with identical training data;
  * vs AniFA v1, the "current AniFA" of docs/method/04_results.md.
The fresh-seed confirmation is a third family (one comparison).

Writes results/method/x95/final_table.csv and final_comparisons.csv, and prints Markdown.
Usage: python scripts/report_95.py
"""

from __future__ import annotations

import pandas as pd

from spermtriage.config import project_root
from spermtriage.method.report95 import fmt_p, holm_family, paired, summarise

ROWS = [
    ("AniFA v1 (published)", "v1", "anifa"),
    ("AniFA (purged)", "x95", "anifa"),
    ("Joint SVM, tuned (`concat_svm_tuned`, winner)", "x95", "concat_svm_tuned"),
    ("Joint SVM (`concat_svm`)", "x95", "concat_svm"),
    ("AniFA + joint SVM stack (`anifa_plus_concat`)", "x95", "anifa_plus_concat"),
    ("Frozen DINOv2 raw, LR (purged)", "x95", "frozen_raw_lr"),
    ("Kılıç-lite (purged)", "x95", "kilic_lite"),
]
CONFIRM = [
    ("AniFA (purged), fresh seeds", "x95-confirm", "anifa"),
    ("Joint SVM, tuned, fresh seeds", "x95-confirm", "concat_svm_tuned"),
]


def available(ds: str, rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    root = project_root() / "results" / "method"
    return [r for r in rows if (root / r[1] / ds / f"{r[2]}__predictions.csv").exists()]


def main() -> None:
    tables, vs_purged, vs_v1, confirm = [], [], [], []
    for ds in ("hushem", "smids"):
        rows = available(ds, ROWS)
        tables.append(summarise(ds, rows))
        others = [r for r in rows if r[0] not in ("AniFA (purged)",)]
        vs_purged.append(paired(ds, ROWS[1], [r for r in others if r[1] != "v1"] + [ROWS[0]]))
        vs_v1.append(paired(ds, ROWS[0], [r for r in rows if r[1] != "v1"]))
        conf = available(ds, CONFIRM)
        if len(conf) == 2:
            tables.append(summarise(ds, conf))
            confirm.append(paired(ds, conf[0], conf[1:]))
    table = pd.concat(tables, ignore_index=True)
    fam = {
        "vs AniFA (purged)": holm_family(vs_purged),
        "vs AniFA v1": holm_family(vs_v1),
    }
    if confirm:
        fam["fresh seeds: winner vs AniFA (purged)"] = holm_family(confirm)
    comps = pd.concat([d.assign(family=f) for f, d in fam.items()], ignore_index=True)
    out = project_root() / "results" / "method" / "x95"
    table.to_csv(out / "final_table.csv", index=False, float_format="%.4f")
    comps.to_csv(out / "final_comparisons.csv", index=False, float_format="%.6f")

    for ds in ("hushem", "smids"):
        print(f"\n### {ds}\n")
        print(
            "| Method | Accuracy (25 folds) | Errors per repeat | Pooled coverage at 95% "
            "| vs AniFA (purged): Δ, p (Holm) | vs AniFA v1: Δ, p (Holm) |"
        )
        print("| --- | --- | --- | --- | --- | --- |")
        for _, r in table[table.dataset == ds].iterrows():
            cells = []
            for f in ("vs AniFA (purged)", "vs AniFA v1"):
                c = comps[(comps.family == f) & (comps.dataset == ds) & (comps.label == r.label)]
                cells.append(
                    "-" if c.empty else f"{c.diff_pts.iloc[0]:+.1f}, {fmt_p(c.p_holm.iloc[0])}"
                )
            print(
                f"| {r.label} | {r.acc_mean:.1f} ± {r.acc_sd:.1f} | {r.errors_per_repeat:.1f} "
                f"| {r.coverage_at_95_pooled:.1f}% | {cells[0]} | {cells[1]} |"
            )
    if confirm:
        c = fam["fresh seeds: winner vs AniFA (purged)"]
        print("\nFresh seeds:", c[["dataset", "label", "diff_pts", "p", "p_holm"]].to_string())


if __name__ == "__main__":
    main()
