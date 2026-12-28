# Results (Generated from Files)

Every table and figure below is generated automatically from `results/**` and
`paper/generated/MANIFEST.csv` by `scripts/sync_pub_docs.py`. Never edit numbers here by hand.

## Key Metrics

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

## Certified Expert Referral (Paper D)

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

## Benchmark Integrity and Pipeline Replication

<!-- BEGIN:AUTO:INTEGRITY_RESULTS -->
- **SMIDS exact duplicates:** **49 groups** of pixel-identical images in the official 3,000-image release, including **4 label-conflict groups** (8 images removed, **2,947** kept). A naive stratified 5-fold split leaks **15.7 ± 3.2** test images per fold into training (1,000 simulated splits).
- **Perceptual near-duplicates:** **89** SMIDS pairs and **3** HuSHeM pairs purged from training and calibration splits.
- **Nested pipeline replication:** Kılıç (2025) reported 96.77% (HuSHeM) and 96.08% (SMIDS); under our nested, group-aware protocol it scored **85.6–87.7%** (HuSHeM) and **90.3–90.4%** (SMIDS). Ilhan & Serbes (2022) scored **89.6–90.8%** (HuSHeM) and **90.4–90.5%** (SMIDS) vs. published 92.13% / 90.87%.
<!-- END:AUTO:INTEGRITY_RESULTS -->

## Main Reliability Study (CPU-Feasible MobileNetV3)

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

See also:

- [Figure gallery](figures.md)
- [Complete experiment registry](../experiments/INDEX.md)
- [Model card](../model_card.md) and [Data card](../data_card.md)
