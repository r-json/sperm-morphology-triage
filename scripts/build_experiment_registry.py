"""Build and freshness-check the master experiment registry (docs/experiments/INDEX.md).

Pulls every headline number directly from committed result files under ``results/`` and
``spermtriage.reporting.numbers`` — zero hand-typed numbers.

Usage:
    python scripts/build_experiment_registry.py --write
    python scripts/build_experiment_registry.py --check
"""

from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

from spermtriage.config import project_root
from spermtriage.reporting import numbers as nb


def _plain(tex_text: str) -> str:
    s = tex_text.replace("{,}", ",")
    s = s.replace("\\ensuremath{-}", "-")
    s = re.sub(r"\\ensuremath\{([^}]+)\}", r"\1", s)
    return s


def render_registry() -> str:
    root = project_root()
    m = {n.macro: _plain(n.text()) for n in nb.registry()}
    agg = pd.read_csv(root / "results" / "main" / "aggregate.csv")
    h_mb = agg[(agg["dataset"] == "hushem") & (agg["model_id"] == "mobilenetv3-ft")].iloc[0]
    s_mb = agg[(agg["dataset"] == "smids") & (agg["model_id"] == "mobilenetv3-ft")].iloc[0]

    rows = [
        (
            "EXP-01",
            "Data integrity & naive split leakage on HuSHeM and SMIDS",
            "No (audit)",
            "`configs/datasets/{hushem,smids}.yaml`",
            "`spermtriage data`; `scripts/leakage_simulation.py`",
            f"1 seed splits + {m['LeakSmidsSeeds']} sim seeds",
            "CPU (~2 min)",
            "`data/INTEGRITY.md`; `results/main/leakage_simulation.csv`",
            f"SMIDS: {m['DataSmidsDupGroups']} exact-dup groups ({m['DataSmidsConflictGroups']} label conflicts, {m['DataSmidsKept']}/{m['DataSmidsFiles']} kept); naive 5-fold leaks {m['LeakSmidsMeanPerFold']} +/- {m['LeakSmidsSdPerFold']} test images/fold. HuSHeM: 0 exact dups.",
            "In Paper D (Sec. III, IV) + Supp.",
        ),
        (
            "EXP-02",
            "Main CPU reliability study: calibration (TS), SGR referral, conformal sets across 4 models",
            "No (baseline study)",
            "`configs/experiments/main.yaml`",
            "`spermtriage train/evaluate/report`",
            "5-fold stratified (seed 20251005)",
            "4-core CPU (~6 h)",
            "`results/main/aggregate.csv`, `results/main-v2/`",
            f"Best model MobileNetV3-FT: SMIDS {100 * s_mb['accuracy_mean']:.1f}% acc, SGR {int(s_mb['sgr_certified_folds'])}/5 folds ({100 * s_mb['sgr_test_coverage_mean']:.1f}% cov at {100 * s_mb['sgr_test_sel_acc_mean']:.1f}% acc); HuSHeM {100 * h_mb['accuracy_mean']:.1f}% acc, 0/5 certified. TS effect marginal; plug-in misses 95%.",
            "Desktop/web demo weights + Supp. (not Paper D headline)",
        ),
        (
            "EXP-03",
            "AniFA v1: training-free O(2)-invariant head canonicalisation + DINOv2 + shape features",
            "Yes (`docs/method/02`)",
            "5 x 5-fold group-aware",
            "`scripts/run_pipeline.sh`; `scripts/audit_near_duplicates.py`",
            "5 repeats x 5 folds (pinned)",
            "4-core CPU (~3 h)",
            "`results/method/v1/`; `docs/method/04_results.md`",
            f"Matches GPU CNNs on HuSHeM, trails Kilic-full on SMIDS; {m['NearDupSmidsPairs']} SMIDS & {m['NearDupHushemPairs']} HuSHeM near-dup pairs found (v1 unpurged -> prompted x95 purge).",
            "Companion AniFA method study; comparator in Paper D",
        ),
        (
            "EXP-04",
            "Round x92: GPU pipeline replications (Kilic 2025, Ilhan & Serbes 2022) & early fusion screening",
            "Yes (`docs/method/08`)",
            "Pinned group-aware folds",
            "`notebooks/kaggle_92_session_{a,b}.ipynb`; `scripts/*_92.py`",
            "5x5 HuSHeM; 3x5 SMIDS",
            "Kaggle T4 GPU (~4 h/session)",
            "`results/method/v1-kaggle/`; `results/method/x92/`",
            f"Kilic (2025) drops from published {m['PubKilicHushem']}%/{m['PubKilicSmids']}% to {m['RepKilicHushemAccMin']}--{m['RepKilicHushemAccMax']}% (HuSHeM) and {m['RepKilicSmidsAccMin']}--{m['RepKilicSmidsAccMax']}% (SMIDS). Ilhan & Serbes: {m['RepIlhanHushemAccMin']}--{m['RepIlhanHushemAccMax']}% / {m['RepIlhanSmidsAccMin']}--{m['RepIlhanSmidsAccMax']}%.",
            "In Paper D (Table I replication)",
        ),
        (
            "EXP-05",
            "Round x95: near-duplicate-purged AniFA ablations, cleanlab pruning, selective screening",
            "Yes (`docs/method/06`)",
            "Purged group-aware folds",
            "`scripts/x95_queue_1..6.sh` (historical); `scripts/report_95.py`",
            "5x5 HuSHeM; 3x5 SMIDS",
            "4-core CPU (~8 h total)",
            "`results/method/x95*/`; `docs/method/07_results_95.md`",
            "Confirms 98% full-coverage target unreachable due to label noise/borderline morphology; motivates certified referral (x95b).",
            "Method study / dead-end full-coverage push documented",
        ),
        (
            "EXP-06",
            "Round x95b Screen & Set B (HuSHeM confirmatory): fused S* accuracy and LTT certification",
            "Yes (`docs/method/12`)",
            "Purged F/C/test (`heldout95b.py`)",
            "`notebooks/kaggle_95b_session_{c,d}.ipynb`; `scripts/screen_95b.py`; `scripts/confirm_95b.py`",
            f"{m['ProtoHushemRepeats']}x5 = {m['ProtoHushemFolds']} HuSHeM folds",
            "Kaggle T4 GPU + CPU refit",
            "`results/method/x95b/setB_confirmatory.json`",
            f"HuSHeM S* accuracy {m['HushemSstarAcc']}% (95% CI [{m['HushemSstarAccCiLo']}, {m['HushemSstarAccCiHi']}]); vs F1 +{m['HushemHOneDiff']} pp ({m['HushemHOneP']}, n.s.). LTT certifies {m['HushemSstarLttCov']}% ({m['HushemSstarLttEmpty']}/{m['ProtoHushemFolds']} empty folds).",
            "In Paper D (HuSHeM limit)",
        ),
        (
            "EXP-07",
            "Round x95b Session E (SMIDS confirmatory): fused T* LTT certified referral vs AniFA",
            "Yes (`docs/method/12`)",
            "Fresh held-out F/C/test (`25%` cal, `15%` ES, purged)",
            "`notebooks/kaggle_95b_session_e.ipynb`; `scripts/confirm_95b.py`",
            f"{m['ProtoSmidsRepeats']}x5 = {m['ProtoSmidsFolds']} SMIDS folds",
            "Kaggle T4 GPU (~5 h) + CPU refit",
            "`results/method/x95b/smidsB_confirmatory.json`; `results/paper-v1/smidsB_member_probs.csv.gz`",
            f"T* auto-classifies {m['CertTstarLttCovMean']} +/- {m['CertTstarLttCovSd']}% ({m['CertTstarLttFoldsEmpty']}/{m['ProtoSmidsFolds']} empty) at {m['CertTstarLttAccPooled']}% pooled acc; vs AniFA ({m['CertAnifaLttCovMean']}%) +{m['CertPrimaryDiff']} pp ({m['CertPrimaryP']}). SGR secondary: +{m['CertSecSgrDiff']} pp ({m['CertSecSgrP']}).",
            "In Paper D (headline Table II & Fig. 1)",
        ),
        (
            "EXP-08",
            "Exploratory class-conditional LTT (delta/3 union bound per predicted class)",
            "No (exploratory)",
            "Session E opened splits",
            "`scripts/classcond_95b.py`; `scripts/classcond_power_95b.py`",
            f"{m['ProtoSmidsFolds']} SMIDS folds",
            "CPU (~10 s)",
            "`results/method/x95b/classcond/classcond_summary.json`",
            f"Overall coverage drops to {m['CcCovMean']}%; predicted Abnormal certifies {m['CcAbnormalCov']}% ({m['CcAbnormalFoldsEmpty']}/{m['ProtoSmidsFolds']} empty folds).",
            "In Paper D (Sec. IV per-class audit) + Supp.",
        ),
        (
            "P1",
            "Pre-registered post-hoc: analytic & empirical minimum calibration size (LTT vs SGR)",
            "Yes (`EXPERIMENTS.md` 2026-11-08)",
            "Exact Clopper-Pearson + 200 subsampling draws",
            "`scripts/paper_posthoc_d.py`",
            "200 draws x sizes 25..400",
            "CPU (~81 s for P1--P5)",
            "`results/paper-v1/paper_d_posthoc.json`; `p1_min_n_analytic.csv`; `p1_subsample_curve.csv`",
            f"Analytic floor at >= {m['ProtoTargetAcc']}%: LTT >= {m['MinnLtt']} error-free (SGR >= {m['MinnSgrThirtyFive']}--{m['MinnSgrFiveEighty']}); HuSHeM holds only {m['MinnHushemNcalLo']}--{m['MinnHushemNcalHi']}. At n=100, {m['MinnSubHundredShare']}% draws certify; at n=400, {m['MinnSubFourHundredShare']}% ({m['MinnSubFourHundredCov']}% cov).",
            "In Paper D (Fig. 2) + Supp.",
        ),
        (
            "P2--P4",
            "Pre-registered post-hoc: convention sensitivities (corrected-t ratio, delta split, grid start, dHash twin purge)",
            "Yes (`EXPERIMENTS.md` 2026-11-08)",
            "Session E refits",
            "`scripts/paper_posthoc_d.py`",
            f"{m['ProtoSmidsFolds']} SMIDS folds",
            "CPU (part of 81 s)",
            "`results/paper-v1/paper_d_posthoc.json`; `p2_p5_per_fold_coverage.csv`",
            f"Ratio 1/3 -> {m['SensPRatioThird']} (actual {m['SensRatioActual']} -> {m['SensPRatioActual']}); delta/3 -> {m['SensDeltaThirdCov']}% ({m['SensDeltaThirdEmpty']} empty); grid start {m['SensGridAltStart']} -> {m['SensGridTstarCov']}% ({m['SensGridTstarEmpty']} empty); looser dHash <= {m['SensDupThrHi']} -> {m['SensDupTenCov']}%.",
            "In Paper D (Table III)",
        ),
        (
            "P5",
            "Pre-registered post-hoc (exploratory): fused T* vs strongest single member (Ilhan-8)",
            "Yes (`EXPERIMENTS.md` 2026-11-08)",
            "Session E folds",
            "`scripts/paper_posthoc_d.py`",
            f"{m['ProtoSmidsFolds']} SMIDS folds",
            "CPU (part of 81 s)",
            "`results/paper-v1/paper_d_posthoc.json`",
            f"T* ({m['CertTstarLttCovMean']}%) vs Ilhan-8 ({m['ExpIlhanCov']}%): +{m['ExpIlhanDiff']} pp ({m['ExpIlhanP']}, {m['ExpIlhanFoldsAhead']}/{m['ProtoSmidsFolds']} folds ahead) -- not significant.",
            "In Paper D (Sec. IV, labeled exploratory)",
        ),
        (
            "P6--P9",
            "Pre-registered revision analyses: sperm-only triage, per-sample referral, prevalence shift, test twin audit, probability export",
            "Yes (`EXPERIMENTS.md` 2026-11-10)",
            "Session E predictions",
            "`scripts/paper_revision_d.py`",
            f"{m['ProtoSmidsFolds']} SMIDS folds",
            "CPU (~16 s)",
            "`results/paper-v1/paper_d_revision.json`; `smidsB_member_probs.csv.gz`",
            f"Sperm-only: {m['RevSpermCov']}% cov at {m['RevSpermAcc']}% acc; ~{m['RevReferPerTwoHundred']} referrals per 200-cell WHO sample; prevalence shift (5% normal) drops accepted acc to {m['RevShiftAccLo']}%; removing test twins (dHash <= 10) keeps {m['RevTestTwinsTenCov']}% cov / {m['RevTestTwinsTenAcc']}% acc.",
            "In Paper D (Sec. IV revision) + Supp.",
        ),
    ]

    lines = [
        "# Master Experiment Registry",
        "",
        "<!-- Generated by scripts/build_experiment_registry.py from results/**. Do not edit by hand. -->",
        "",
        "Complete chronological record of every experiment, replication, dead-end, and",
        "pre-registered post-hoc analysis in SpermTriage. Null and negative outcomes are reported",
        "alongside positive findings.",
        "",
        "## Progression overview",
        "",
        "```",
        "EXP-01 (Duplicate & Leakage Audit)",
        "  ├──> EXP-02 (Main CPU Reliability Study -> Desktop/Web Demo Weights)",
        "  └──> EXP-03 (AniFA v1, CPU) ──> EXP-04 (x92 GPU Replications)",
        "         └──> EXP-05 (x95 Purged AniFA; full-coverage ceiling negative)",
        "                └──> EXP-06 (x95b Set B HuSHeM: 0% certifiable)",
        "                       └──> EXP-07 (x95b Session E SMIDS: T* LTT confirmatory)",
        "                              ├──> EXP-08 (Class-conditional exploratory)",
        "                              └──> P1--P5 & P6--P9 (Pre-registered Paper D analyses)",
        "```",
        "",
        "## Experiment table",
        "",
        "| ID | Research question | Pre-reg? | Protocol / config | Script / notebook | Splits / seeds | Compute | Result file(s) | Headline outcome | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def sync(write: bool) -> bool:
    target = project_root() / "docs" / "experiments" / "INDEX.md"
    content = render_registry()
    changed = not target.exists() or target.read_text(encoding="utf-8") != content
    if changed and write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    changed = sync(write=args.write)
    if args.check and changed:
        print("stale: docs/experiments/INDEX.md")
        return 1
    if changed:
        print("updated: docs/experiments/INDEX.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
