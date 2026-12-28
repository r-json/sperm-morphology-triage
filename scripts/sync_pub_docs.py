"""Generate and freshness-check publication Markdown blocks from results files.

Every number in README.md, REPRODUCE.md, and docs/results/index.md comes from
``spermtriage.reporting.numbers`` (the same SHA-256-pinned registry that feeds
``paper/generated/numbers.tex``) or ``results/main/aggregate.csv``.

Usage:
    python scripts/sync_pub_docs.py --write
    python scripts/sync_pub_docs.py --check
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from spermtriage.config import project_root
from spermtriage.reporting import numbers as nb

BLOCK_RE = re.compile(
    r"(?P<begin><!-- BEGIN:AUTO:(?P<name>[A-Z0-9_]+) -->\n)(?P<body>.*?)(?P<end><!-- END:AUTO:(?P=name) -->)",
    re.DOTALL,
)


def _plain(tex_text: str) -> str:
    """Convert LaTeX-formatted registry values to plain Markdown strings."""
    s = tex_text.replace("{,}", ",")
    s = s.replace("\\ensuremath{-}", "-")
    s = re.sub(r"\\ensuremath\{([^}]+)\}", r"\1", s)
    return s


def _reg_map() -> dict[str, str]:
    return {n.macro: _plain(n.text()) for n in nb.registry()}


def render_key_metrics_strip() -> str:
    m = _reg_map()
    return "\n".join(
        [
            "<table>",
            "<tr>",
            '<td width="25%" align="center" valign="top">',
            f"<h3>{m['CertTstarLttCovMean']} &plusmn; {m['CertTstarLttCovSd']}%</h3>",
            f"<sub><b>Auto-classified on SMIDS</b><br>"
            f"Fused T* (LTT) &middot; {m['ProtoSmidsFolds']}/{m['ProtoSmidsFolds']} folds certified</sub>",
            "</td>",
            '<td width="25%" align="center" valign="top">',
            f"<h3>{m['CertTstarLttAccPooled']}%</h3>",
            f"<sub><b>Pooled accepted accuracy</b><br>"
            f"Target &ge; {m['ProtoTargetAcc']}% (&alpha; = &delta; = {m['ProtoDelta']})</sub>",
            "</td>",
            '<td width="25%" align="center" valign="top">',
            f"<h3>{m['HushemSstarLttCov']}%</h3>",
            f"<sub><b>HuSHeM certified ({m['HushemSstarLttEmpty']}/{m['ProtoHushemFolds']} empty)</b><br>"
            f"Needs &ge; {m['MinnLtt']} vs. {m['MinnHushemNcalLo']}&ndash;{m['MinnHushemNcalHi']} cal. cells</sub>",
            "</td>",
            '<td width="25%" align="center" valign="top">',
            f"<h3>{m['DataSmidsDupGroups']} groups</h3>",
            f"<sub><b>SMIDS exact duplicates</b><br>"
            f"Naive 5-fold leaks {m['LeakSmidsMeanPerFold']} &plusmn; {m['LeakSmidsSdPerFold']} cells/fold</sub>",
            "</td>",
            "</tr>",
            "</table>",
        ]
    )


def render_paper_d_block() -> str:
    m = _reg_map()
    return "\n".join(
        [
            f"<sub>Source: <code>paper/generated/MANIFEST.csv</code> (SHA-256-pinned). "
            f"Target accepted accuracy &ge; {m['ProtoTargetAcc']}% "
            f"(&alpha; = &delta; = {m['ProtoDelta']}; "
            f"{m['ProtoSmidsRepeats']} &times; 5 = {m['ProtoSmidsFolds']} SMIDS held-out folds).</sub>",
            "",
            "| System (SMIDS confirmatory, LTT) | Full-coverage acc. | Certified coverage | Empty folds | Pooled accepted acc. | SGR coverage |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| **T\\* (fused, confirmed)** | {m['CertTstarFullAcc']}% "
            f"| **{m['CertTstarLttCovMean']} ± {m['CertTstarLttCovSd']}%** "
            f"| {m['CertTstarLttFoldsEmpty']} / {m['ProtoSmidsFolds']} "
            f"| **{m['CertTstarLttAccPooled']}%** | {m['CertTstarSgrCovMean']}% |",
            f"| Ilhan & Serbes 8-view *(exploratory)* | — | {m['ExpIlhanCov']}% "
            f"| 0 / {m['ProtoSmidsFolds']} | — | — |",
            f"| Kılıç full *(member)* | — | {m['MemberKilicCov']}% | — | — | — |",
            f"| AniFA *(pre-registered comparator)* | {m['CertAnifaFullAcc']}% "
            f"| {m['CertAnifaLttCovMean']} ± {m['CertAnifaLttCovSd']}% "
            f"| {m['CertAnifaLttFoldsEmpty']} / {m['ProtoSmidsFolds']} "
            f"| {m['CertAnifaLttAccPooled']}% | {m['CertAnifaSgrCovMean']}% |",
            "",
            "> [!NOTE]",
            "> **Honest caveats & negative findings** *(all generated from `results/paper-v1/`)*",
            ">",
            f"> - **Primary test:** T\\* vs. AniFA = **+{m['CertPrimaryDiff']} pp** "
            f"(95% CI [{m['CertPrimaryDiffCiLo']}, {m['CertPrimaryDiffCiHi']}], "
            f"corrected-*t* `{m['CertPrimaryP']}` at ratio 1/4; sensitivity: "
            f"`{m['SensPRatioThird']}` at 1/3, `{m['SensPRatioActual']}` at actual ratio "
            f"{m['SensRatioActual']}).",
            f"> - **No proven fusion gain over strongest member:** T\\* vs. Ilhan & Serbes "
            f"8-view = +{m['ExpIlhanDiff']} pp (`{m['ExpIlhanP']}`, "
            f"{m['ExpIlhanFoldsAhead']}/{m['ProtoSmidsFolds']} folds ahead, exploratory).",
            f"> - **Approximate multiplicity & grid sensitivity:** splitting δ across 3 fused "
            f"forms lowers coverage to **{m['SensDeltaThirdCov']} ± {m['SensDeltaThirdSd']}%** "
            f"({m['SensDeltaThirdEmpty']}/{m['ProtoSmidsFolds']} empty). Starting the LTT grid "
            f"at {m['SensGridAltStart']} instead of {m['ProtoGridStart']} drops coverage to "
            f"**{m['SensGridTstarCov']}%** ({m['SensGridTstarEmpty']}/{m['ProtoSmidsFolds']} empty).",
            f"> - **Per-class shortfall (`Abnormal`):** accepted `Abnormal` accuracy is "
            f"**{m['CertAbnormalAccMean']}%** (95% CI [{m['CertAbnormalAccCiLo']}, "
            f"{m['CertAbnormalAccCiHi']}]; {m['CertAbnormalReferral']}% referred), with "
            f"**{m['CertAbnormalAsNormal']}** true Abnormal cells accepted as Normal. "
            f"Class-conditional LTT certifies **{m['CcAbnormalCov']}%** of predicted Abnormal.",
            f"> - **HuSHeM arithmetic floor:** **{m['HushemSstarLttCov']}%** certified across "
            f"{m['HushemSstarLttEmpty']}/{m['ProtoHushemFolds']} folds — LTT needs ≥ "
            f"**{m['MinnLtt']}** error-free accepted calibration cells (SGR needs "
            f"{m['MinnSgrThirtyFive']}–{m['MinnSgrFiveEighty']}), whereas HuSHeM folds hold only "
            f"**{m['MinnHushemNcalLo']}–{m['MinnHushemNcalHi']}**.",
        ]
    )


def render_main_study_block() -> str:
    agg = pd.read_csv(project_root() / "results" / "main" / "aggregate.csv")
    h = agg[(agg["dataset"] == "hushem") & (agg["model_id"] == "mobilenetv3-ft")].iloc[0]
    s = agg[(agg["dataset"] == "smids") & (agg["model_id"] == "mobilenetv3-ft")].iloc[0]

    def pm(row: pd.Series, col_m: str, col_s: str, scale: float = 100.0) -> str:
        return f"{row[col_m] * scale:.1f} ± {row[col_s] * scale:.1f}%"

    def ci(row: pd.Series, lo: str, hi: str) -> str:
        return f"[{row[lo] * 100:.1f}, {row[hi] * 100:.1f}]"

    return "\n".join(
        [
            "Source: `results/main/aggregate.csv` (5-fold CV, MobileNetV3-Large fine-tuned; "
            "fold-0 weights back the desktop app and web demo -- *not* the fused GPU system T\\* "
            "reported in the paper).",
            "",
            "| Metric | HuSHeM (216 images, 4 classes) | SMIDS (2,947 images, 3 classes) |",
            "| --- | --- | --- |",
            f"| Accuracy (mean +/- SD, [95% CI]) | {pm(h, 'accuracy_mean', 'accuracy_sd')} "
            f"{ci(h, 'pooled_accuracy_ci_lo', 'pooled_accuracy_ci_hi')} "
            f"| {pm(s, 'accuracy_mean', 'accuracy_sd')} "
            f"{ci(s, 'pooled_accuracy_ci_lo', 'pooled_accuracy_ci_hi')} |",
            f"| Calibration (pooled ECE, raw -> temp-scaled) "
            f"| {h['pooled_ece_raw']:.3f} -> {h['pooled_ece_ts']:.3f} "
            f"| {s['pooled_ece_raw']:.3f} -> {s['pooled_ece_ts']:.3f} |",
            f"| Certified referral (SGR, >= 95% target, delta = 0.05) "
            f"| {int(h['sgr_certified_folds'])}/5 folds certified; every image referred "
            f"| {int(s['sgr_certified_folds'])}/5 folds certified; "
            f"{pm(s, 'sgr_test_coverage_mean', 'sgr_test_coverage_sd')} auto-classified at "
            f"{pm(s, 'sgr_test_sel_acc_mean', 'sgr_test_sel_acc_sd')} accuracy |",
            f"| Uncertified plug-in threshold (for contrast) "
            f"| {h['plugin_test_coverage_mean'] * 100:.1f}% at "
            f"{pm(h, 'plugin_test_sel_acc_mean', 'plugin_test_sel_acc_sd')} "
            f"| {s['plugin_test_coverage_mean'] * 100:.1f}% at "
            f"{pm(s, 'plugin_test_sel_acc_mean', 'plugin_test_sel_acc_sd')} |",
            f"| Conformal prediction sets (LAC, 90% target) "
            f"| {pm(h, 'cov_lac_a0.10_mean', 'cov_lac_a0.10_sd')} coverage, "
            f"{h['size_lac_a0.10_mean']:.2f} classes/set "
            f"| {pm(s, 'cov_lac_a0.10_mean', 'cov_lac_a0.10_sd')} coverage, "
            f"{s['size_lac_a0.10_mean']:.2f} classes/set |",
            "",
            "Null/negative findings in this study: temperature scaling changed calibration only "
            "marginally, plug-in thresholds missed the 95% target on unseen folds, HuSHeM cannot "
            "be certified, and CPU-feasible MobileNetV3 accuracy sits below published SOTA.",
        ]
    )


def render_integrity_block() -> str:
    m = _reg_map()
    return "\n".join(
        [
            f"- **SMIDS exact duplicates:** **{m['DataSmidsDupGroups']} groups** of pixel-identical "
            f"images in the official {m['DataSmidsFiles']}-image release, including "
            f"**{m['DataSmidsConflictGroups']} label-conflict groups** ({m['DataSmidsConflictImages']} "
            f"images removed, **{m['DataSmidsKept']}** kept). A naive stratified 5-fold split leaks "
            f"**{m['LeakSmidsMeanPerFold']} ± {m['LeakSmidsSdPerFold']}** test images per fold "
            f"into training ({m['LeakSmidsSeeds']} simulated splits).",
            f"- **Perceptual near-duplicates:** **{m['NearDupSmidsPairs']}** SMIDS pairs and "
            f"**{m['NearDupHushemPairs']}** HuSHeM pairs purged from training and calibration splits.",
            f"- **Nested pipeline replication:** Kılıç (2025) reported {m['PubKilicHushem']}% (HuSHeM) "
            f"and {m['PubKilicSmids']}% (SMIDS); under our nested, group-aware protocol it scored "
            f"**{m['RepKilicHushemAccMin']}–{m['RepKilicHushemAccMax']}%** (HuSHeM) and "
            f"**{m['RepKilicSmidsAccMin']}–{m['RepKilicSmidsAccMax']}%** (SMIDS). "
            f"Ilhan & Serbes (2022) scored **{m['RepIlhanHushemAccMin']}–"
            f"{m['RepIlhanHushemAccMax']}%** (HuSHeM) and **{m['RepIlhanSmidsAccMin']}–"
            f"{m['RepIlhanSmidsAccMax']}%** (SMIDS) vs. published {m['PubIlhanHushem']}% / "
            f"{m['PubIlhanSmids']}%.",
        ]
    )


def render_reproduce_md() -> str:
    root = project_root()
    manifest_path = root / "paper" / "generated" / "MANIFEST.csv"
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)

    source_commands = {
        "src/spermtriage/method/screen95b.py": "Protocol constant (in code)",
        "src/spermtriage/evaluation/selective.py": "Protocol constant (in code)",
        "src/spermtriage/method/heldout95b.py": "Protocol constant (in code)",
        "data/manifests/smids_manifest.csv": "`spermtriage data --dataset smids`",
        "data/manifests/hushem_manifest.csv": "`spermtriage data --dataset hushem`",
        "results/main/leakage_simulation.csv": "`python scripts/leakage_simulation.py`",
        "results/method/x95/smids/near_duplicate_pairs.csv": (
            "`python scripts/audit_near_duplicates.py`"
        ),
        "results/method/x95/hushem/near_duplicate_pairs.csv": (
            "`python scripts/audit_near_duplicates.py`"
        ),
        "configs/published_results.yaml": "Published benchmark table (cited in `paper/refs.bib`)",
        "results/method/x95b/smidsB_confirmatory.json": (
            "`python scripts/confirm_95b.py` (reads Session E member predictions)"
        ),
        "results/method/x95b/setB_confirmatory.json": "`python scripts/confirm_95b.py`",
        "results/method/x95b/classcond/classcond_summary.json": (
            "`python scripts/classcond_95b.py`"
        ),
        "results/paper-v1/paper_d_posthoc.json": "`python scripts/paper_posthoc_d.py`",
        "results/paper-v1/paper_d_revision.json": "`python scripts/paper_revision_d.py`",
        "results/method/v1-kaggle/hushem/kilic_full__meta.json": (
            "`notebooks/kaggle_92_session_a.ipynb` (GPU)"
        ),
        "results/method/v1-kaggle/hushem/ilhan_serbes__meta.json": (
            "`notebooks/kaggle_92_session_a.ipynb` (GPU)"
        ),
        "results/method/v1-kaggle/smids/kilic_full__meta.json": (
            "`notebooks/kaggle_92_session_b.ipynb` (GPU)"
        ),
        "results/method/v1-kaggle/smids/ilhan_serbes__meta.json": (
            "`notebooks/kaggle_92_session_b.ipynb` (GPU)"
        ),
    }

    lines = [
        "# Reproducing SpermTriage and the Paper",
        "",
        "<!-- Generated by scripts/sync_pub_docs.py from paper/generated/MANIFEST.csv. -->",
        "",
        "This document maps every table, figure, and in-text number in the paper to the exact",
        "command and SHA-256-pinned source file that produces it.",
        "",
        "## Environment setup (pinned dependencies)",
        "",
        "For exact scikit-learn RNG / split reproduction (`heldout95b.py` checks",
        "`scikit-learn==1.9.1`), install from `requirements-lock.txt` on Python 3.11--3.13:",
        "",
        "```bash",
        "python3.13 -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\activate",
        "pip install --upgrade pip",
        "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu",
        "pip install -r requirements-lock.txt",
        "pip install -e . --no-deps",
        "```",
        "",
        "## Fast path: reproduce the paper from released artifacts (< 5 min, CPU-only)",
        "",
        "All numbers, LaTeX tables, vector figures, supplementary material, slides, and",
        "freshness checks rebuild directly from committed result files in `results/`:",
        "",
        "```bash",
        "make reproduce-paper-fast",
        "```",
        "",
        "This runs:",
        "1. `python scripts/results_numbers.py --latex paper/generated` (numbers, tables, figures)",
        "2. `python scripts/sync_pub_docs.py --check` (README / REPRODUCE / docs freshness)",
        "3. `make -C paper check` (compiles `paper/main.pdf`, verifies 0 undefined refs, 0",
        "   overfull boxes, embedded fonts, and page budget)",
        "4. `pytest -q tests/unit/test_paper_numbers.py tests/unit/test_docs_freshness.py`",
        "",
        "To refit all 30 Session E certificates from the per-image member probabilities",
        "(`results/paper-v1/smidsB_member_probs.csv.gz`, committed in git) without retraining:",
        "",
        "```bash",
        "python scripts/paper_revision_d.py",
        "```",
        "",
        "To re-run the P1--P5 subsampling and sensitivity analyses (needs the 370 MB",
        "`x95b_session_e.zip` archive extracted under `results/method/x95b-smidsB/smids/_parts/`):",
        "",
        "```bash",
        "python scripts/paper_posthoc_d.py",
        "```",
        "",
        "## Full path: retrain from raw datasets",
        "",
        "| Stage | Command | Hardware & typical wall time |",
        "| --- | --- | --- |",
        "| 1. Download & verify HuSHeM + SMIDS | `spermtriage data` | CPU, ~2 min (network) |",
        "| 2. Main reliability study (40 runs) | `spermtriage train && spermtriage evaluate && spermtriage report` | 4-core CPU, ~6 h (or ~25 min on 1x T4 GPU) |",
        "| 3. Leakage simulation (1,000 splits) | `python scripts/leakage_simulation.py` | CPU, ~15 s |",
        "| 4. AniFA method study (CPU) | `scripts/run_pipeline.sh` | 4-core CPU, ~3 h (resumable) |",
        "| 5. GPU pipeline replications & Session E | `notebooks/kaggle_92_session_{a,b}.ipynb`, `notebooks/kaggle_95b_session_{c,d,e}.ipynb` | Kaggle T4 GPU, ~3--5 h per session |",
        "| 6. Confirmatory & post-hoc analyses | `python scripts/confirm_95b.py && python scripts/paper_posthoc_d.py && python scripts/paper_revision_d.py` | CPU, ~2 min |",
        "| 7. Build paper, supplementary & slides | `make reproduce-paper` | CPU, ~2 min (TeX Live) |",
        "",
        "## Paper tables and figures map",
        "",
        "| Paper artifact | Generated file | Generator command |",
        "| --- | --- | --- |",
        "| All in-text macros (`" + str(len(rows)) + "` values) | `paper/generated/numbers.tex` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Table I (Replication vs published) | `paper/generated/tab_replication.tex` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Table II (SMIDS confirmatory) | `paper/generated/tab_certified.tex` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Table III (Sensitivities) | `paper/generated/tab_sensitivity.tex` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Fig. 1 (Accuracy vs coverage) | `paper/figures/fig_accuracy_coverage.pdf` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Fig. 2 (Minimum calibration size) | `paper/figures/fig_min_n.pdf` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Fig. 3 (Per-class referral & acc) | `paper/figures/fig_per_class.pdf` "
        "| `python scripts/results_numbers.py --latex paper/generated` |",
        "| Supplementary material PDF | `paper/supplementary.pdf` | `make supplementary` |",
        "| Presentation slides PDF | `presentation/slides.pdf` | `make slides` |",
        "",
        "## Source-file provenance map (from `paper/generated/MANIFEST.csv`)",
        "",
        "| Source file | Macros | SHA-256 (prefix) | Regenerating command |",
        "| --- | ---: | --- | --- |",
    ]

    for src in sorted(by_source):
        items = by_source[src]
        sha = items[0]["source_sha256"][:12]
        cmd = source_commands.get(src, "See `results/INDEX.md`")
        lines.append(f"| `{src}` | {len(items)} | `{sha}` | {cmd} |")

    lines.append("")
    return "\n".join(lines)


BLOCKS = {
    "KEY_METRICS_STRIP": render_key_metrics_strip,
    "PAPER_D_RESULTS": render_paper_d_block,
    "MAIN_STUDY_RESULTS": render_main_study_block,
    "INTEGRITY_RESULTS": render_integrity_block,
}


def sync_marked_file(path: Path, write: bool) -> bool:
    """Return True if ``path`` changed (or would change in check mode)."""
    if not path.exists():
        return False
    original = path.read_text(encoding="utf-8")

    def _replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in BLOCKS:
            raise KeyError(f"Unknown AUTO block {name!r} in {path}")
        return f"{match.group('begin')}{BLOCKS[name]()}\n{match.group('end')}"

    updated = BLOCK_RE.sub(_replace, original)
    changed = updated != original
    if changed and write:
        path.write_text(updated, encoding="utf-8")
    return changed


def sync_all(write: bool) -> list[Path]:
    """Sync README.md, docs/results/index.md, and REPRODUCE.md. Return stale paths."""
    root = project_root()
    stale: list[Path] = []
    for rel in ("README.md", "docs/results/index.md"):
        p = root / rel
        if sync_marked_file(p, write=write):
            stale.append(p)
    repro_path = root / "REPRODUCE.md"
    repro_text = render_reproduce_md()
    if not repro_path.exists() or repro_path.read_text(encoding="utf-8") != repro_text:
        stale.append(repro_path)
        if write:
            repro_path.write_text(repro_text, encoding="utf-8")
    return stale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="update generated documentation blocks")
    g.add_argument("--check", action="store_true", help="exit 1 if any generated block is stale")
    args = ap.parse_args(argv)
    stale = sync_all(write=args.write)
    if args.check and stale:
        for p in stale:
            print(f"stale: {p}")
        return 1
    for p in stale:
        print(f"updated: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
