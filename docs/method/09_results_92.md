# The 92% push - results (branch `exp/95-push`)

This document answers the 92% brief. The running log, with every pre-registration committed
before its computation and every failure kept, is `docs/method/08_experiments_92.md`.

* **Code:**
  * `src/spermtriage/method/`: `folds.py` (pinned folds), `gpu92.py` (Kaggle driver),
    `fusion92.py`, `gscreen92.py`, `report92.py`;
  * `scripts/`: `fusion_92.py`, `confirm_92.py`, `gscreen_92.py`, `g2_setA_92.py`,
    `smids_final_92.py`, `report_92.py`, `figure_coverage_92.py`;
  * notebooks: `notebooks/kaggle_92_session_{a,b}.ipynb`, `notebooks/gpu_92_runbook.md`.
* **Results:** `results/method/x92*/`, `results/method/v1-kaggle/`, `results/method/folds/`.
  The tables below come from `results/method/x92/report/`.

## 1. Answer

| | HuSHeM (216 images) | SMIDS (2,947 images) |
| --- | --- | --- |
| **≥ 92% reached?** (pre-registered check) | **No.** F1 = 91.5% on fresh seeds (set A), 95% interval [86.7, 96.3] | **No.** F1 = 91.2% on held-out repeats 2-5, 95% interval [89.7, 92.7] |
| Distance from 92% | ≈ 1 image per repeat (18.4 errors; 92% allows 17.3) | ≈ 24 images per repeat (260 errors; 92% allows 236) |
| F1 vs AniFA (pre-registered) | **+5.5 pts, Holm p = 0.017** | **+3.3 pts, Holm p = 4 × 10⁻⁶** |
| F1 vs the two CNNs (pre-registered primary) | +3.4 pts, Holm p = 0.12 (not significant) | +0.4 pts, Holm p = 0.27 (not significant) |
| F1 vs the best single baseline (Ilhan & Serbes; post-hoc) | +0.6 pts, Holm p = 1.0 | +0.7 pts, Holm p = 1.0 |
| Highest point estimate seen (not a claim) | G2, 8-view averaging: 92.2-92.3% on two partitions; vs F1 +0.75 to +0.92, p ≥ 0.58 | F2 log-linear pool, 91.3% (original seeds) |
| Coverage at which pooled accuracy reaches 95% (descriptive) | F1 89%; AniFA 71%; Ilhan & Serbes 86% | F1 89%; AniFA 77%; Ilhan & Serbes 87% |
| CPU time per image | F1 2.5 s (G2 6.1 s) | F1 2.5 s |

**F1** is the pre-registered primary rule: the equal-weight average of the class probabilities
of AniFA, Kılıç full and Ilhan & Serbes (§3).

**What the push established.**

* **Fusing AniFA with the two fine-tuned CNNs is significantly more accurate than AniFA
  alone.** This holds on fresh seeds (HuSHeM) and on held-out repeats (SMIDS).
* **It is not shown to be more accurate than the CNNs.** AniFA adds +3.4 pts (HuSHeM) and
  +0.4 pts (SMIDS) to the CNN pair, neither significant. No fused system beats Ilhan & Serbes
  alone after correction on any fold set.
* **The first looks were optimistic.**
  * HuSHeM's 92.2% (Kaggle partition, members unpurged) became 91.5% on fresh seeds and 91.4%
    on AniFA's partition.
  * SMIDS's provisional 91.7% came from its best repeat; the held-out repeats gave 91.2%.
* **Replication.** Kılıç (2025)'s published 96-97% do not replicate under this protocol
  (85.6-90.4%). Ilhan & Serbes's published SMIDS 90.87% does replicate (90.5%).

**Why 92% was not reached.**

* **HuSHeM misses by about one image per repeat.** That is far inside the fold-to-fold noise:
  the per-fold SD is 4.3 pts, about 2 images in a test fold of 43. A rule that removes 1-2
  errors per repeat (G2, 8-view averaging) crosses 92% numerically on both partitions where it
  was computed. With 216 images, the corrected t-test cannot tell such a gain from noise
  (power ≈ 0.08).
* **SMIDS misses structurally.**
  * All three members are wrong on 4.7% of images, so the pool's oracle is 95.3%.
  * Their errors are strongly correlated: pairwise Yule's Q from 0.91 to 0.96.
  * F1 sits about 1-3 pts below the label-noise ceiling estimated in the 95% push (92-94%).
  * About 0.3 pts of its accuracy comes from unpurged near-duplicates.

## 2. Everything tried (deliverable 1)

**Fold sets:**

| Fold set | Members | Pairing |
| --- | --- | --- |
| **Original seeds (Step 2)**, 20251005-09 | AniFA v1, plus the Kaggle CNN runs on their own partition. Unpurged | per image, scored on AniFA's 25 folds; the corrected t-test is approximate |
| **SMIDS repeats 2-5** | the same members, with Ilhan & Serbes's repeats 2-5 held out | as above |
| **`x92-origA`** | the CNNs re-run on AniFA's own pinned partition; AniFA from the 95% push. All purged | identical folds |
| **Set A**, seeds 20251020-24 | all three retrained, never used before. All purged | identical folds |

**Tests:**

* Corrected repeated-CV t-test (Bouckaert & Frank) on fold accuracies, plus exact McNemar per
  repeat (in the CSVs).
* **Holm (post-hoc):** applied over all 26 rows of these tables, one family per reference
  (AniFA; the best single baseline on that fold set). This is stricter than the pre-registered
  families, whose results are quoted in the last column and take precedence.
* **Best single baseline:** Ilhan & Serbes on every fold set. On SMIDS, Step 2 had
  pre-registered Kılıç full, then the more accurate member; with all five Ilhan & Serbes
  repeats, Ilhan & Serbes is marginally ahead.
* **Columns:** coverage = pooled coverage at which accuracy reaches 95%; s per image = CPU
  time, the sum over members.

**HuSHeM, original seeds (Step 2)**

| System | Accuracy | Errors per repeat | Coverage at 95% | s per image | vs AniFA: Δ, Holm p | vs Ilhan & Serbes: Δ, Holm p | Pre-registered result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 linear pool | 92.2 ± 3.4 | 16.8 | 93% | 2.5 | +6.2, 0.24 | +2.6, 1.00 | Step 2 primary: vs AniFA Holm 0.086 (number of record); vs Ilhan & Serbes Holm 1.0 → set A confirmation |
| F2 log-linear pool | 91.6 ± 3.7 | 18.2 | 92% | 2.5 | +5.5, 0.47 | +2.0, 1.00 | Step 2: vs AniFA Holm 0.15; vs Ilhan & Serbes 1.0 |
| F3 majority vote | 92.5 ± 2.8 | 16.2 | 93% | 2.5 | +6.5, 0.13 | +2.9, 1.00 | Step 2: vs AniFA Holm 0.043; vs Ilhan & Serbes 1.0 |
| F4 margin-gated | 90.3 ± 3.6 | 21.0 | 90% | 2.5 | +4.2, 0.79 | +0.7, 1.00 | Step 2: vs AniFA Holm 0.26; vs Ilhan & Serbes 1.0 |
| F5 view-gated | 89.6 ± 4.9 | 22.6 | 89% | 2.5 | +3.5, 0.83 | -0.1, 1.00 | Step 2: vs AniFA Holm 0.28; vs Ilhan & Serbes 1.0 |
| C2: Kılıç + Ilhan & Serbes | 89.4 ± 4.6 | 23.0 | 89% | 0.9 | +3.3, 0.83 | -0.3, 1.00 | ablation, no pre-registered test |
| AniFA + Kılıç | 90.2 ± 4.1 | 21.2 | 84% | 1.8 | +4.2, 0.79 | +0.6, 1.00 | ablation, no pre-registered test |
| AniFA + Ilhan & Serbes | 91.0 ± 3.0 | 19.4 | 91% | 2.3 | +5.0, 0.47 | +1.4, 1.00 | ablation, no pre-registered test |

**HuSHeM, AniFA's partition re-run (`x92-origA`)**

| System | Accuracy | Errors per repeat | Coverage at 95% | s per image | vs AniFA: Δ, Holm p | vs Ilhan & Serbes: Δ, Holm p | Pre-registered result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 linear pool | 91.4 ± 4.3 | 18.6 | 89% | 2.5 | +5.5, 0.47 | +0.9, 1.00 | Exploratory: vs C2 p 0.33; vs AniFA p 0.047 |
| C2: Kılıç + Ilhan & Serbes | 89.9 ± 5.1 | 21.8 | 88% | 0.9 | +4.0, 0.83 | -0.5, 1.00 | ablation, no pre-registered test |
| G1: Kılıç + shape in its SVM stage | 91.5 ± 4.4 | 18.4 | 89% | 2.5 | +5.5, 0.47 | +1.0, 1.00 | G-screen: +0.09 vs F1, Holm 1.0 |
| G2: 8-view averaging of both CNNs | 92.3 ± 3.0 | 16.6 | 94% | 6.1 | +6.4, 0.20 | +1.9, 1.00 | G-screen: +0.92 vs F1, Holm 1.0; not promoted |
| G12: G1 + G2 | 92.3 ± 3.0 | 16.6 | 94% | 6.1 | +6.4, 0.20 | +1.9, 1.00 | G-screen primary: +0.92 vs F1, p 0.58; not promoted |

**HuSHeM, confirmation set A (seeds 20251020-24)**

| System | Accuracy | Errors per repeat | Coverage at 95% | s per image | vs AniFA: Δ, Holm p | vs Ilhan & Serbes: Δ, Holm p | Pre-registered result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 linear pool | 91.5 ± 4.3 | 18.4 | 89% | 2.5 | +5.5, 0.13 | +0.6, 1.00 | **Confirmatory:** H_A vs C2 Holm 0.12 (n.s.); H_B vs AniFA Holm 0.017; 92% not met |
| C2: Kılıç + Ilhan & Serbes | 88.1 ± 3.9 | 25.8 | 86% | 0.9 | +2.1, 0.83 | -2.8, 1.00 | H_A reference |
| G2: 8-view averaging of both CNNs | 92.2 ± 3.7 | 16.8 | 94% | 6.1 | +6.3, 0.11 | +1.4, 1.00 | Pre-registered check vs F1: +0.75, p 0.63, outcome B (not shown) |

**SMIDS, original seeds (Step 2; all five Ilhan & Serbes repeats)**

| System | Accuracy | Errors per repeat | Coverage at 95% | s per image | vs AniFA: Δ, Holm p | vs Ilhan & Serbes: Δ, Holm p | Pre-registered result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 linear pool | 91.3 ± 1.3 | 257.2 | 89% | 2.5 | +3.3, < 10⁻⁴ | +0.8, 1.00 | Step 2 primary: vs AniFA Holm < 10⁻⁴; vs Kılıç (pre-registered reference) Holm 0.18 |
| F2 log-linear pool | 91.3 ± 1.3 | 256.0 | 89% | 2.5 | +3.3, < 10⁻⁴ | +0.8, 1.00 | Step 2: vs AniFA Holm < 10⁻⁴; vs Kılıç 0.18 |
| F3 majority vote | 91.1 ± 1.3 | 261.2 | 89% | 2.5 | +3.2, < 10⁻⁴ | +0.6, 1.00 | Step 2: vs AniFA Holm < 10⁻⁴; vs Kılıç 0.55 |
| F4 margin-gated | 90.7 ± 1.1 | 275.4 | 86% | 2.5 | +2.7, 0.002 | +0.1, 1.00 | Step 2: vs AniFA Holm 0.0006; vs Kılıç 1.0 |
| F5 view-gated | 90.1 ± 1.2 | 292.6 | 86% | 2.5 | +2.1, 0.006 | -0.4, 1.00 | Step 2: vs AniFA Holm 0.002; vs Kılıç 1.0 |
| C2: Kılıç + Ilhan & Serbes | 90.8 ± 1.4 | 270.2 | 89% | 0.9 | +2.9, 0.002 | +0.3, 1.00 | ablation, no pre-registered test |
| AniFA + Kılıç | 90.7 ± 1.1 | 274.2 | 86% | 1.8 | +2.7, 0.003 | +0.2, 1.00 | ablation, no pre-registered test |
| AniFA + Ilhan & Serbes | 90.6 ± 1.1 | 276.0 | 87% | 2.3 | +2.7, 0.0002 | +0.1, 1.00 | ablation, no pre-registered test |

**SMIDS, repeats 2-5 (confirmatory)**

| System | Accuracy | Errors per repeat | Coverage at 95% | s per image | vs AniFA: Δ, Holm p | vs Ilhan & Serbes: Δ, Holm p | Pre-registered result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 linear pool | 91.2 ± 1.3 | 260.0 | 89% | 2.5 | +3.3, < 10⁻⁴ | +0.7, 1.00 | **Confirmatory:** H_A vs C2 Holm 0.27 (n.s.); H_B vs AniFA Holm 4 × 10⁻⁶; 92% not met |
| C2: Kılıç + Ilhan & Serbes | 90.8 ± 1.5 | 271.0 | 89% | 0.9 | +3.0, 0.0006 | +0.4, 1.00 | H_A reference |

**The single baselines against AniFA** (Holm over the 8 comparisons):

| Fold set | Member | Accuracy | Errors per repeat | Coverage at 95% | vs AniFA: Δ, Holm p | McNemar b/c per repeat (b = only the baseline right) |
| --- | --- | --- | --- | --- | --- | --- |
| HuSHeM, original seeds | AniFA | 86.0 ± 4.8 | 30.2 | 70% | - | - |
| HuSHeM, original seeds | Kılıç full | 87.7 ± 4.9 | 26.6 | 27% | +1.7, 1.00 | 14/17, 21/13, 20/7, 19/20, 17/16 |
| HuSHeM, original seeds | Ilhan & Serbes | 89.6 ± 3.8 | 22.4 | 86% | +3.6, 1.00 | 17/11, 28/13, 21/14, 19/11, 16/13 |
| HuSHeM, `x92-origA` | AniFA | 85.9 ± 4.6 | 30.4 | 69% | - | - |
| HuSHeM, `x92-origA` | Kılıç full | 86.9 ± 6.3 | 28.4 | 6% | +0.9, 1.00 | 19/9, 22/13, 15/17, 16/19, 16/20 |
| HuSHeM, `x92-origA` | Ilhan & Serbes | 90.5 ± 4.8 | 20.6 | 87% | +4.5, 0.88 | 19/5, 22/6, 16/10, 21/6, 15/17 |
| HuSHeM, set A | AniFA | 85.9 ± 5.2 | 30.4 | 71% | - | - |
| HuSHeM, set A | Kılıç full | 85.6 ± 4.2 | 31.0 | 35% | -0.3, 1.00 | 13/22, 18/16, 20/10, 9/20, 20/15 |
| HuSHeM, set A | Ilhan & Serbes | 90.8 ± 4.0 | 19.8 | 86% | +4.9, 0.66 | 16/9, 23/7, 20/7, 14/10, 21/8 |
| SMIDS, original seeds | AniFA | 88.0 ± 1.5 | 354.4 | 77% | - | - |
| SMIDS, original seeds | Kılıç full | 90.4 ± 1.3 | 283.6 | 79% | +2.4, 0.007 | 171/103, 180/103, 193/110, 181/104, 170/121 |
| SMIDS, original seeds | Ilhan & Serbes | 90.5 ± 1.0 | 279.6 | 87% | +2.5, 0.005 | 156/88, 175/96, 172/106, 181/93, 172/99 |
| SMIDS, repeats 2-5 | AniFA | 87.9 ± 1.2 | 358.0 | 77% | - | - |
| SMIDS, repeats 2-5 | Kılıç full | 90.3 ± 1.4 | 286.5 | 80% | +2.4, 0.003 | 180/103, 193/110, 181/104, 170/121 |
| SMIDS, repeats 2-5 | Ilhan & Serbes | 90.4 ± 1.0 | 281.5 | 87% | +2.6, 0.002 | 175/96, 172/106, 181/93, 172/99 |

**Reading.**

* **On SMIDS every fusion rule beats AniFA,** and so does each fine-tuned CNN alone.
* **On HuSHeM nothing beats AniFA under this 26-row Holm family.** The pre-registered
  confirmatory test (two hypotheses) does find F1 > AniFA on set A (Holm p = 0.017). The
  difference is the size of the correction, not the data.
* **No fused system is significantly more accurate than the best single baseline on any
  fold set.** All raw p ≥ 0.096.

## 3. The best system and why it works (deliverable 2)

### 3.1 Which system is "best"

* **F1, the equal-weight linear pool.** It was pre-registered as primary before any fused
  result existed, and it is the only system confirmed better than AniFA on both datasets.
  Its advantage over the CNNs alone is not established.
* **G2** (the same pool with 8-view averaging of the CNNs) has the highest HuSHeM point
  estimate on both partitions where it was computed. Its gain over F1 (+0.75 to +0.92) is not
  shown, and it costs 2.5× more per image.
* **F2 and F3** are within 0.7 pts of F1 everywhere. The gated rules F4 and F5 are worse.

### 3.2 F1, written out

For an image x and classes c = 1, …, C, the three members output:

* **AniFA:**

  p_A(c | x) = softmax(W · [log p_deep(· | x), log p_shape(· | x)])_c

  * p_deep is a logistic regression on the frame-averaged embedding
    z(x) = Σ_k w_k f(V_k(x)), with f a frozen DINOv2 ViT-S/14 and V_k the 8 anchored views
    (`03_method_section.md`).
  * p_shape is a Platt-scaled RBF-SVM on 39 rotation- and reflection-invariant shape
    descriptors s(x).
  * W is a multinomial logistic regression fitted on inner out-of-fold log-probabilities.
* **Kılıç full:**

  p_K(c | x) = Platt(SVM_RBF(PCA_n(standardise(g(x)))))_c

  * g(x) is the 2,048-d global-average-pooled feature of a CBAM-ResNet50, fine-tuned on the
    training fold.
  * n ∈ {32, 64, 128} and C_SVM ∈ {1, 10} are selected by inner 5-fold log-loss.
* **Ilhan & Serbes:**

  p_I(c | x) = ½ [softmax(h_VGG16(x))_c + softmax(h_GoogLeNet(x))_c]

  Each network is fine-tuned first on the other dataset (stage 1), then on the training fold
  (stage 2).

**F1 combines them as:**

  p̄(c | x) = ⅓ [p_A(c | x) + p_K(c | x) + p_I(c | x)],  ŷ(x) = argmax_c p̄(c | x).

**G2** replaces p_K and p_I by their averages over the dihedral group D4 of the 8 image
symmetries (rotations by multiples of 90°, with and without a flip):

  p^{D4}(c | x) = ⅛ Σ_{g ∈ D4} p(c | g·x)

This is the Reynolds operator. It makes the CNN members exactly invariant to those 8
transformations, the discrete counterpart of AniFA's invariance by construction.

**Properties:**

1. **Nothing is fitted on top of the members,** so F1's out-of-fold estimate is exactly as
   clean as theirs. This is why F1 was chosen as primary: a learned combiner would need
   out-of-fold CNN predictions on training images, at about 5× the GPU cost (08 log, §2.4).
2. **Bounded influence.** ∂p̄(c)/∂p_j(c) = ⅓, so no member, however over-confident, moves any
   class score by more than ⅓.
   * This matters because the members' scales differ wildly: Kılıç's Platt-SVM outputs are
     often below 10⁻⁴ for the classes it rejects.
   * Under the log-linear pool (F2), one such near-zero vetoes a class whatever the other two
     members say.
3. **Two against one.** If two members' probabilities for the true class y sum to more than
   3/2, F1 is right whatever the third outputs.
   * *Proof:* their mass on any c ≠ y is at most 2 − (p₁(y) + p₂(y)), and the third adds at
     most 1. So p̄(y) > p̄(c) whenever p₁(y) + p₂(y) > 3 − (p₁(y) + p₂(y)).
   * Conversely, a single right member wins only if its mass on y outweighs the other two
     members' combined mass on their choice.
4. **So F1 is a confidence-weighted majority vote.** The decomposition below shows its
   accuracy is set almost entirely by how often at least two members are right:

   | Fold set | 0 members right | 1 right | 2 right | 3 right |
   | --- | --- | --- | --- | --- |
   | HuSHeM, original seeds | 3.5% of images → F1 0% | 4.4% → F1 21% | 17.4% → F1 95% | 74.7% → F1 100% |
   | HuSHeM, `x92-origA` | 3.7% → 0% | 4.9% → 21% | 15.8% → 94% | 75.6% → 100% |
   | HuSHeM, set A | 3.8% → 2% | 5.3% → 26% | 15.6% → 94% | 75.3% → 100% |
   | SMIDS, original seeds | 4.7% → 0% | 4.4% → 21% | 8.4% → 93% | 82.6% → 100% |
   | SMIDS, repeats 2-5 | 4.6% → 0% | 4.5% → 21% | 8.5% → 92% | 82.4% → 100% |

   * F1 loses 5-8% of the two-right images to a confident wrong member.
   * It rescues about a fifth of the one-right images.
   * **To first order, F1's accuracy is the share of images on which at least two members
     are right:** 90.9% on both HuSHeM set A and SMIDS repeats 2-5, against F1's 91.5% and
     91.2%. On SMIDS that share is low because the members' errors are so correlated (Yule's
     Q 0.91-0.96): fusion has little left to fix.

### 3.3 Ablations

**Member removal** (accuracy, with errors per repeat in brackets):

| Members | HuSHeM, original seeds | HuSHeM, `x92-origA` | HuSHeM, set A | SMIDS, original seeds | SMIDS, repeats 2-5 |
| --- | --- | --- | --- | --- | --- |
| AniFA | 86.0 (30.2) | 85.9 (30.4) | 85.9 (30.4) | 88.0 (354.4) | 87.9 (358.0) |
| Kılıç full | 87.7 (26.6) | 86.9 (28.4) | 85.6 (31.0) | 90.4 (283.6) | 90.3 (286.5) |
| Ilhan & Serbes | 89.6 (22.4) | 90.5 (20.6) | 90.8 (19.8) | 90.5 (279.6) | 90.4 (281.5) |
| AniFA + Kılıç | 90.2 (21.2) | 89.7 (22.2) | 89.5 (22.6) | 90.7 (274.2) | 90.7 (275.5) |
| AniFA + Ilhan & Serbes | 91.0 (19.4) | 91.4 (18.6) | **91.8 (17.8)** | 90.6 (276.0) | 90.7 (275.5) |
| C2: Kılıç + Ilhan & Serbes | 89.4 (23.0) | 89.9 (21.8) | 88.1 (25.8) | 90.8 (270.2) | 90.8 (271.0) |
| **F1 (all three)** | **92.2 (16.8)** | **91.4 (18.6)** | 91.5 (18.4) | **91.3 (257.2)** | **91.2 (260.0)** |

**Other ablations:**

| Variant | HuSHeM | SMIDS |
| --- | --- | --- |
| Log-linear pool (F2) instead of linear | -0.6 (original seeds) | +0.04 |
| Majority vote (F3) | +0.3 | -0.1 |
| Margin gate (F4) | -1.9 | -0.6 |
| View-agreement gate (F5) | -2.7 | -1.2 |
| Shape descriptors inside Kılıç's SVM stage (G1, `x92-origA`) | +0.1 | not run |
| 8-view averaging of both CNNs (G2) | +0.9 (`x92-origA`), +0.75 (set A) | not run (no instrumented SMIDS Kılıç run) |
| 8-view averaging, Kılıç member alone | +2.3, +4.3 pts | |
| 8-view averaging, Ilhan & Serbes member alone | +1.3, +0.7 pts | |

**Reading** (descriptive; the only inferential statements are those in §2):

* **AniFA's contribution to the pool** is +1.5 to +3.4 pts on HuSHeM and +0.4 on SMIDS. The
  pre-registered tests do not show it on either dataset.
* **Kılıç full adds nothing on the purged HuSHeM fold sets.**
  * AniFA + Ilhan & Serbes alone matches F1 on `x92-origA` (91.4 vs 91.4) and exceeds it on
    set A (91.8 vs 91.5).
  * Kılıç's probabilities also rank its own errors poorly on HuSHeM: coverage at 95% is only
    6-35%, against 86-87% for Ilhan & Serbes.
  * Its 8-view average fixes much of this (+2.3 and +4.3 pts as a member). On `x92-origA`,
    averaging Kılıç alone gives +0.6 of G2's +0.9; Ilhan & Serbes alone gives +0.3.
  * This is a post-hoc observation on two looks at the same 216 images. It was not tested.
* **Gating on AniFA's confidence or view agreement always loses.** Where AniFA is confident
  the CNNs are usually right as well, and AniFA's confident errors pass straight through.

## 4. Accuracy-coverage curves (deliverable 3)

`results/method/x92/figures/accuracy_coverage_92.png` shows AniFA, the Step 2 reference
baseline and F1, as pooled out-of-fold curves on the original seeds. It was updated with
all five SMIDS Ilhan & Serbes repeats.

**Coverage at which pooled accuracy reaches 95%:**

| | AniFA | Kılıç full | Ilhan & Serbes | F1 | G2 |
| --- | --- | --- | --- | --- | --- |
| HuSHeM, original seeds | 70% | 27% | 86% | 93% | - |
| HuSHeM, `x92-origA` | 69% | 6% | 87% | 89% | 94% |
| HuSHeM, set A | 71% | 35% | 86% | 89% | 94% |
| SMIDS, original seeds | 77% | 79% | 87% | 89% | - |
| SMIDS, repeats 2-5 | 77% | 80% | 87% | 89% | - |

These are descriptive, not certified. A certified (SGR) version needs calibration-split
predictions for the CNN members, which do not exist.

## 5. Inference time per image (CPU, AMD Ryzen 5 3450U, 4 threads)

| Model | Per image |
| --- | --- |
| Fine-tuned MobileNetV3, main study (reference) | 42 ms |
| Kılıç full (CBAM-ResNet50 + PCA-SVM) | 159 ms |
| Ilhan & Serbes (VGG16 636 ms + GoogLeNet 67 ms) | 703 ms |
| AniFA | 1,611 ms |
| **F1** (sum of the three; both datasets) | **≈ 2.5 s** |
| G2 (8-view batches: Kılıç 1.21 s, Ilhan & Serbes 3.30 s) | ≈ 6.1 s |

F1 costs about 59× the main-study MobileNetV3. AniFA alone accounts for 65% of F1's time.

## 6. Protocol findings

1. **A fold-partition mismatch nearly invalidated the first comparisons.** The Kaggle runs
   regenerated "the same" seeded folds and got a different partition for about 80% of rows,
   most likely a library-version difference.
   * Fold-paired tests across machines were therefore wrong.
   * Folds are now committed CSVs with SHA-256 checks, read and verified by every run.
2. **A configuration audit found one real difference before any GPU run:** the Ilhan &
   Serbes stage-1 seeding order. It was fixed before Session A, and the v1 code paths are now
   asserted, not assumed.
3. **Selection on a first look inflates.** Both headline numbers fell by 0.5-0.8 pts on
   held-out data. That is the size of every gain this push has left to find.
4. **The corrected t-test cannot resolve sub-1-point effects on HuSHeM.**
   * With 216 images it needs an observed gain of about 3.4 pts for p < 0.05.
   * Real effects of 1 pt or less have power below 0.1.
   * Writing down the power before computing made the G2 outcome interpretable in advance.
5. **Near-duplicates inflate unpurged SMIDS accuracy by about 0.3 pts.** This was measured
   for AniFA (+0.31), Kılıç full (+0.23) and F1 (+0.30); it was not measured for Ilhan &
   Serbes alone.

## 7. What was not run

None of these is proposed here.

* **A fourth, more diverse member** (DINOv2 ViT-B/14 fine-tuned on canonical views; G3). It
  was deferred so as not to change the pre-registered system.
* **A learned combiner.** It needs out-of-fold CNN predictions on training images: about 5×
  the GPU time (≈ 2.5-4 h for HuSHeM, ≈ 25-50 h for SMIDS).
* **G2 on confirmation set B.** Cost: ≈ 1.5-2 h on a T4, plus about 4 min of CPU for AniFA.
  * Power against F1: ≈ 0.07.
  * Chance of a point estimate ≥ 92%: ≈ 0.4-0.7.
  * Its 95% interval would still span about ±4 pts.

## 8. Documentation edits (unapplied)

`docs/method/proposals/results_92.diff` brings `README.md` and `docs/method/04_results.md` up
to date with the facts above:

* SMIDS Ilhan & Serbes (no longer "pending");
* the replication table;
* the SMIDS success criterion;
* a short factual summary of the 92% push with a pointer to this document.

It touches none of the regions changed by `held_for_adviser_review.diff`, and the two apply
independently.

Several statements in the held diff are now out of date; they are listed in
`docs/method/proposals/README.md`. The held diff itself has not been edited.
