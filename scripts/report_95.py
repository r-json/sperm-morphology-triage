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
from spermtriage.method.selective95 import agreement_sgr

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


# Certified "refer to expert" rule (SGR, 95%, δ = 0.05): SMIDS on a 20% calibration split,
# HuSHeM cross-fitted on the training fold's inner OOF (approximate). H12 = joint SVM's class,
# accepted only when AniFA agrees.
CERTIFIED = {
    "smids": ("selective", "concat_svm"),
    "hushem": ("crossfit", "concat_svm_tuned"),
}


def coverage_section() -> pd.DataFrame | None:
    base = project_root() / "results" / "method" / "x95-selective"
    rows = []
    for ds, (kind, joint) in CERTIFIED.items():
        files = {m: base / ds / f"{m}__{kind}_folds.csv" for m in ("anifa", joint)}
        if not all(f.exists() for f in files.values()):
            continue
        agreement_sgr(ds, joint, "anifa", kind=kind)
        files["H12 agreement"] = base / ds / f"agree_{joint}__anifa__{kind}_folds.csv"
        for name, path in files.items():
            f = pd.read_csv(path)
            acc = f[f.n_accepted > 0]
            n_acc = int(acc.n_accepted.sum())
            pooled = (
                float((acc.selective_accuracy * acc.n_accepted).sum() / n_acc) if n_acc else None
            )
            rows.append(
                {
                    "dataset": ds,
                    "rule": name,
                    "calibration": kind,
                    "coverage_mean": 100 * f.coverage.mean(),
                    "coverage_sd": 100 * f.coverage.std(ddof=1),
                    "folds_with_acceptance": int((f.n_accepted > 0).sum()),
                    "accepted_total": n_acc,
                    "realised_accuracy_pooled": None if pooled is None else 100 * pooled,
                    "folds_below_95": int((acc.selective_accuracy < 0.95).sum()),
                }
            )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(
        project_root() / "results" / "method" / "x95" / "certified_coverage.csv",
        index=False,
        float_format="%.3f",
    )
    print(
        "\n| Dataset | Rule | Calibration | Certified coverage (mean ± SD, 25 folds) "
        "| Folds accepting anything | Realised accuracy on accepted (pooled) "
        "| Folds below 95% |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for _, r in df.iterrows():
        acc = "-" if pd.isna(r.realised_accuracy_pooled) else f"{r.realised_accuracy_pooled:.1f}%"
        print(
            f"| {r.dataset} | {r.rule} | {r.calibration} | {r.coverage_mean:.1f} ± "
            f"{r.coverage_sd:.1f}% | {r.folds_with_acceptance}/25 | {acc} | {r.folds_below_95} |"
        )
    return df


if __name__ == "__main__":
    main()
    coverage_section()
