<div align="center">

<h1>SpermTriage</h1>

<p><strong>Finite-Sample Risk Control for Selective Referral in Sperm Morphology Classification</strong><br>
<em>Learn-then-Test referral bounds, calibration sample-size limits, and duplicate-leakage auditing on HuSHeM and SMIDS.</em></p>

<p>
  <a href="https://github.com/r-json/sperm-morphology-triage/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/r-json/sperm-morphology-triage/ci.yml?branch=master&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0f172a?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-0072B2?style=flat-square" alt="Python 3.11-3.13">
  <a href="paper/main.tex"><img src="https://img.shields.io/badge/Manuscript-LaTeX%20%2B%20PDF-009E73?style=flat-square" alt="Manuscript"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Zenodo%20DOI-pending%20release-475569?style=flat-square" alt="Zenodo DOI"></a>
</p>

<p>
  <a href="#key-findings">Key Findings</a> &middot;
  <a href="#paper-results--figures">Results &amp; Figures</a> &middot;
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#reproducing-the-paper">Reproduce Paper</a> &middot;
  <a href="#interactive-desktop-app--web-demo">Interactive Apps</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

> [!IMPORTANT]
> **Research decision support only — not a medical device.** Not for clinical diagnosis or
> treatment decisions. Every **Refer to expert** prediction must be reviewed by a qualified
> person. All reported numbers are regenerated automatically from committed files in
> `results/**` via SHA-256-pinned scripts and verified in CI.

<p align="center">
  <img src="docs/img/graphical_abstract.png" alt="SpermTriage Graphical Abstract" width="100%">
</p>

---

## Key Findings

<!-- BEGIN:AUTO:KEY_METRICS_STRIP -->
<table>
<tr>
<td width="25%" align="center" valign="top">
<h3>81.7 &plusmn; 3.4%</h3>
<sub><b>Auto-classified on SMIDS</b><br>Fused T* (LTT) &middot; 15/15 folds certified</sub>
</td>
<td width="25%" align="center" valign="top">
<h3>96.5%</h3>
<sub><b>Pooled accepted accuracy</b><br>Target &ge; 95% (&alpha; = &delta; = 0.05)</sub>
</td>
<td width="25%" align="center" valign="top">
<h3>0.0%</h3>
<sub><b>HuSHeM certified (25/25 empty)</b><br>Needs &ge; 59 vs. 24&ndash;26 cal. cells</sub>
</td>
<td width="25%" align="center" valign="top">
<h3>49 groups</h3>
<sub><b>SMIDS exact duplicates</b><br>Naive 5-fold leaks 15.7 &plusmn; 3.2 cells/fold</sub>
</td>
</tr>
</table>
<!-- END:AUTO:KEY_METRICS_STRIP -->

Deep learning models for sperm morphology are almost always evaluated by average accuracy,
which cannot tell an embryologist which individual cell predictions are safe to accept.
**SpermTriage** equips classifiers with a **finite-sample statistical referral rule**
(Learn-then-Test / Selection with Guaranteed Risk) that auto-classifies high-confidence cells
at a controlled risk bound and refers uncertain cells to a human expert — while explicitly
exposing where certification succeeds, where it breaks down, and why benchmark duplicate
hygiene must come first.

---

## Paper Results & Figures

<!-- BEGIN:AUTO:PAPER_D_RESULTS -->
<sub>Source: <code>paper/generated/MANIFEST.csv</code> (SHA-256-pinned). Target accepted accuracy &ge; 95% (&alpha; = &delta; = 0.05; 3 &times; 5 = 15 SMIDS held-out folds).</sub>

| System (SMIDS confirmatory, LTT) | Full-coverage acc. | Certified coverage | Empty folds | Pooled accepted acc. | SGR coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T\* (fused, confirmed)** | 91.1% | **81.7 ± 3.4%** | 0 / 15 | **96.5%** | 69.6% |
| Ilhan & Serbes 8-view *(exploratory)* | — | 80.1% | 0 / 15 | — | — |
| Kılıç full *(member)* | — | 56.2% | — | — | — |
| AniFA *(pre-registered comparator)* | 87.6% | 52.3 ± 23.2% | 2 / 15 | 96.6% | 31.9% |

> [!NOTE]
> **Honest caveats & negative findings** *(all generated from `results/paper-v1/`)*
>
> - **Primary test:** T\* vs. AniFA = **+29.4 pp** (95% CI [2.8, 56.0], corrected-*t* `p = 0.033` at ratio 1/4; sensitivity: `p = 0.054` at 1/3, `p = 0.056` at actual ratio 0.34).
> - **No proven fusion gain over strongest member:** T\* vs. Ilhan & Serbes 8-view = +1.6 pp (`p = 0.42`, 11/15 folds ahead, exploratory).
> - **Approximate multiplicity & grid sensitivity:** splitting δ across 3 fused forms lowers coverage to **74.2 ± 20.8%** (1/15 empty). Starting the LTT grid at 0.99 instead of 0.95 drops coverage to **16.5%** (12/15 empty).
> - **Per-class shortfall (`Abnormal`):** accepted `Abnormal` accuracy is **94.2%** (95% CI [91.8, 96.7]; 25.8% referred), with **110** true Abnormal cells accepted as Normal. Class-conditional LTT certifies **0.0%** of predicted Abnormal.
> - **HuSHeM arithmetic floor:** **0.0%** certified across 25/25 folds — LTT needs ≥ **59** error-free accepted calibration cells (SGR needs 94–104), whereas HuSHeM folds hold only **24–26**.
<!-- END:AUTO:PAPER_D_RESULTS -->

<table>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/img/fig_accuracy_coverage.png" alt="Accuracy vs coverage on SMIDS" width="100%"><br>
      <sub><b>Fig. 1 — Accuracy vs. coverage (SMIDS).</b><br>Pooled test curves with certified LTT operating points against the 95% target.</sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/img/fig_min_n.png" alt="Minimum calibration size curve" width="100%"><br>
      <sub><b>Fig. 2 — Calibration-size limit.</b><br>SMIDS subsampling vs. the analytic LTT floor (59) and HuSHeM fold sizes (24–26).</sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/img/fig_per_class.png" alt="Per-class referral and accuracy" width="100%"><br>
      <sub><b>Fig. 3 — Per-class breakdown (SMIDS).</b><br>Referral rate and accepted accuracy (95% CI) exposing the <code>Abnormal</code> shortfall.</sub>
    </td>
  </tr>
</table>

### Benchmark Integrity & Pipeline Replication

<!-- BEGIN:AUTO:INTEGRITY_RESULTS -->
- **SMIDS exact duplicates:** **49 groups** of pixel-identical images in the official 3,000-image release, including **4 label-conflict groups** (8 images removed, **2,947** kept). A naive stratified 5-fold split leaks **15.7 ± 3.2** test images per fold into training (1,000 simulated splits).
- **Perceptual near-duplicates:** **89** SMIDS pairs and **3** HuSHeM pairs purged from training and calibration splits.
- **Nested pipeline replication:** Kılıç (2025) reported 96.77% (HuSHeM) and 96.08% (SMIDS); under our nested, group-aware protocol it scored **85.6–87.7%** (HuSHeM) and **90.3–90.4%** (SMIDS). Ilhan & Serbes (2022) scored **89.6–90.8%** (HuSHeM) and **90.4–90.5%** (SMIDS) vs. published 92.13% / 90.87%.
<!-- END:AUTO:INTEGRITY_RESULTS -->

---

## Quickstart

Clone, install pinned CPU dependencies, verify release weights, and launch the desktop
prototype or rebuild the paper:

```bash
git clone https://github.com/r-json/sperm-morphology-triage.git && cd sperm-morphology-triage
python3.13 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt && pip install -e ".[gui]" --no-deps
spermtriage fetch-weights && spermtriage gui              # or: make reproduce-paper-fast
```

---

## Reproducing the Paper

Every table, figure, and in-text macro is mapped to its generating command and SHA-256 source
hash in [**`REPRODUCE.md`**](REPRODUCE.md) and [**`docs/experiments/INDEX.md`**](docs/experiments/INDEX.md).

| Goal | Command | Hardware & Time |
| :--- | :--- | :--- |
| Rebuild paper numbers, tables, figures, PDF & freshness tests | `make reproduce-paper-fast` | CPU-only, < 5 min |
| Build supplementary material (`paper/supplementary.pdf`) | `make supplementary` | CPU + TeX Live, ~1 min |
| Build Beamer slides & graphical abstract (`presentation/*.pdf`) | `make slides` | CPU + TeX Live, ~1 min |
| Refit all 30 SMIDS Session E certificates from saved member probs | `python scripts/paper_revision_d.py` | CPU-only, ~16 s |
| Run offline CI suite (ruff, mypy, pytest ≥ 80% cov, headless Qt) | `make ci` | CPU-only |

---

## Interactive Desktop App & Web Demo

Both interfaces execute the exact same `spermtriage.inference.Predictor` pipeline (shared
preprocessing, temperature scaling, SGR threshold, 90% LAC conformal sets, and Grad-CAM) and
explicitly disclose that they ship **CPU-feasible `MobileNetV3-Large` fold-0 weights**
(`models/registry.yaml`) — *not* the multi-member GPU ensemble `T*` evaluated in the paper.

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/img/gui_smids.png" alt="Desktop app running certified SMIDS demo model" width="100%"><br>
      <sub><b>SMIDS Demo Model (Certified Fold 0).</b><br>Auto-classifies at calibrated confidence ≥ 0.959; refers uncertain cells with conformal sets &amp; Grad-CAM.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/img/gui_hushem.png" alt="Desktop app showing explicit uncertified banner on HuSHeM" width="100%"><br>
      <sub><b>HuSHeM Demo Model (Uncertified — Refers All).</b><br>Displays an explicit red uncertified banner and refers every cell with zero silent plug-in fallback.</sub>
    </td>
  </tr>
</table>

- **Desktop app (PySide6):** `spermtriage fetch-weights && spermtriage gui` (or pre-built
  PyInstaller bundles on [GitHub Releases](https://github.com/r-json/sperm-morphology-triage/releases)).
  Four columns: review queues, cell list, cell image and decision. The *triage line* under the
  image places every cell on the confidence axis against the certified threshold. Supports drag
  and drop, folder batches, Grad-CAM comparison, review marks and notes, CSV and HTML report
  export, light and dark appearance, and keyboard shortcuts. The screenshots show synthetic
  cells, so their confidences say nothing about accuracy.
- **Web demo (Gradio / Hugging Face Spaces):** [`demo/README.md`](demo/README.md) (`python demo/app.py`).
  Runs on CPU with in-memory-only processing (uploaded images are never stored).

---

## Companion Studies, Datasets & Repository Structure

<details>
<summary><b>Companion CPU Reliability Study (MobileNetV3 fold-0 prototype backing the apps)</b></summary>

<br>

<!-- BEGIN:AUTO:MAIN_STUDY_RESULTS -->
Source: `results/main/aggregate.csv` (5-fold CV, MobileNetV3-Large fine-tuned; fold-0 weights back the desktop app and web demo -- *not* the fused GPU system T\* reported in the paper).

| Metric | HuSHeM (216 images, 4 classes) | SMIDS (2,947 images, 3 classes) |
| --- | --- | --- |
| Accuracy (mean +/- SD, [95% CI]) | 79.2 ± 6.7% [73.6, 84.3] | 87.8 ± 1.8% [86.6, 89.0] |
| Calibration (pooled ECE, raw -> temp-scaled) | 0.068 -> 0.080 | 0.030 -> 0.019 |
| Certified referral (SGR, >= 95% target, delta = 0.05) | 0/5 folds certified; every image referred | 4/5 folds certified; 42.7 ± 26.6% auto-classified at 98.1 ± 1.7% accuracy |
| Uncertified plug-in threshold (for contrast) | 44.9% at 96.2 ± 3.5% | 79.2% at 94.4 ± 2.2% |
| Conformal prediction sets (LAC, 90% target) | 90.7 ± 3.7% coverage, 1.46 classes/set | 90.0 ± 2.5% coverage, 1.05 classes/set |

Null/negative findings in this study: temperature scaling changed calibration only marginally, plug-in thresholds missed the 95% target on unseen folds, HuSHeM cannot be certified, and CPU-feasible MobileNetV3 accuracy sits below published SOTA.
<!-- END:AUTO:MAIN_STUDY_RESULTS -->

</details>

<details>
<summary><b>Datasets (CC BY 4.0 — downloaded &amp; SHA-256-verified from Mendeley Data, never redistributed)</b></summary>

<br>

| Dataset | Images | Classes | Official Source |
| :--- | :--- | :--- | :--- |
| **HuSHeM** | 216 (131 × 131 px heads) | Normal 54 · Tapered 53 · Pyriform 57 · Amorphous 52 | Shaker et al. (2017), [doi:10.17632/tt3yj2pf38.3](https://doi.org/10.17632/tt3yj2pf38.3), CC BY 4.0 |
| **SMIDS** | 3,000 raw → 2,947 deduplicated | Normal 1,002 · Abnormal 972 · Non-sperm 973 | Ilhan et al. (2020), [doi:10.17632/6xvdhc9fyb.1](https://doi.org/10.17632/6xvdhc9fyb.1), CC BY 4.0 |

Run `spermtriage data` to fetch and verify both datasets. See [`docs/data_card.md`](docs/data_card.md) and [`docs/model_card.md`](docs/model_card.md).

</details>

<details>
<summary><b>Repository Map &amp; Companion Artifacts</b></summary>

<br>

| Path | Role |
| :--- | :--- |
| [`src/spermtriage/`](src/spermtriage/) | Core Python package: data integrity, models, training, calibration/LTT/SGR/conformal evaluation, AniFA, inference, PySide6 GUI, reporting |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), supplementary material (`supplementary.tex`), SHA-256-pinned `generated/` macros & tables, vector `figures/` |
| [`presentation/`](presentation/) | Beamer slide deck (`slides.tex`) and vector graphical abstract (`graphical_abstract.tex`) built from `paper/generated/` |
| [`demo/`](demo/) | CPU Gradio web demo reusing `spermtriage.inference` |
| [`results/`](results/) | Append-only experiment outputs and [`results/INDEX.md`](results/INDEX.md) |
| [`docs/`](docs/) | Documentation hub ([`docs/README.md`](docs/README.md)), master experiment registry ([`docs/experiments/INDEX.md`](docs/experiments/INDEX.md)), model/data cards, ADRs, journal venue guides |
| [`scripts/`](scripts/) | Analysis, post-hoc P1–P9, figure, and freshness scripts ([`scripts/README.md`](scripts/README.md)) |
| [`notebooks/`](notebooks/) | Kaggle T4 GPU notebooks for pipeline replications and Session E |
| [`models/`](models/) | Versioned model registry (`registry.yaml`) and SHA-256 release manifest (`release_manifest.json`) |

</details>

<details>
<summary><b>Honest Limitations &amp; Claim Scope</b></summary>

<br>

1. **Statistical, not regulatory, certification.** Finite-sample risk control holds per image
   under exchangeability with the calibration split; it is not a clinical validation.
2. **No patient identifiers.** Neither HuSHeM nor SMIDS releases donor or slide IDs, so
   patient-grouped splitting is impossible on public benchmarks.
3. **Class-conditional gap & prevalence shift.** Overall risk control does not uniformly
   protect the `Abnormal` class, and lower clinical normal-form prevalence biases raw counts.
4. **Demo model vs. paper ensemble.** The desktop GUI and web demo ship CPU-feasible
   `MobileNetV3-Large` fold-0 weights, not the GPU ensemble `T*` evaluated in the paper.

</details>

---

## Citation

Machine-readable metadata is maintained in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

```bibtex
@software{rosel2026spermtriage,
  author  = {Rosel, Arjay N. and Agarin, Lawrence Ivan P. and Sanchez, Aaliyah Reign T.},
  title   = {SpermTriage: Finite-Sample Risk Control for Selective Referral in Sperm Morphology Classification},
  year    = {2026},
  url     = {https://github.com/r-json/sperm-morphology-triage},
  version = {1.0.0-paper},
  note    = {[VERIFY: DOI after Zenodo release]}
}
```

## Team & License

**Authors:** Arjay N. Rosel, Lawrence Ivan P. Agarin, Aaliyah Reign T. Sanchez — College of
Computer and Information Sciences, Polytechnic University of the Philippines (PUP).  
**Supervisor:** Regine Criseno.  
**License:** MIT for original code, configs, scripts, and documentation ([`LICENSE`](LICENSE),
[`NOTICE.md`](NOTICE.md)). Public benchmarks (HuSHeM, SMIDS) are CC BY 4.0.
