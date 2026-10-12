# Audit before the 95b push (branch `exp/95-push`, 2026-10-13)

**Purpose.** Find what silently costs accuracy, what could inflate results, and which
mathematical gaps remain, before any new experiment. This audit feeds the pre-registration
in `docs/method/12_experiments_95b.md`.

**Internal target.** The adviser wants ≥ 95% accuracy. The target belongs only in this log
and in `12_experiments_95b.md`. It is not manuscript text.

**How the audit was done.** Everything below was read-only. No candidate system was
computed.

* **Code review.** The `bug-hunt` preset was loaded but not used: it is a web-application
  workflow (it writes a `MANIFEST.md`, adds a "Backend Dev" agent and runs an OWASP pass).
  The built-in `code-review` ran instead, at its highest local effort, on
  `src/spermtriage/method/` and the training, data, model-head and selective-prediction code
  it calls. It returned 15 findings. Those that matter here were checked by hand
  (Appendix A).
* **Multi-perspective critique.** Only the debate phase of the `five-minds` preset ran:
  innovator, pragmatist, data analyst, user advocate and devil's advocate, each as a
  read-only agent with the same dossier. The preset's other phases are web-application
  scaffolding.
* **Literature.** The `deep-research` skill ran with three researchers: HuSHeM papers,
  SMIDS papers, and transferable techniques. Each returned sourced notes as text; no
  research files were written.
* **Direct checks** on saved outputs:
  * re-deriving the early-stopping split;
  * counting near-duplicates inside held-out splits;
  * a cross-dataset near-duplicate scan;
  * design simulations of the certificates on already-analysed SMIDS out-of-fold
    predictions (Appendix B).

---

## 1. Where we are

| | HuSHeM (216 images) | SMIDS (2,947 images) |
| --- | --- | --- |
| Confirmed fused accuracy (F1) | 91.5 ± 4.3% on set A; 18.4 errors per repeat | 91.2 ± 1.3% on held-out repeats 2-5; 260 errors per repeat |
| 95% allows | at most 10.8 errors per repeat | at most 147 errors per repeat |
| Best point estimate seen, not a claim | G2 (8-view averaging) 92.2-92.3% on two partitions | F2 91.3% |
| Images that defeat all three members | 3.8% = 8.2 per repeat (set A) | 4.6% = 136 per repeat |
| Oracle (any member right) | 96.2% | 95.3% |
| Label-noise ceiling estimate (95% push) | 91-94% | 92-94% |
| Pooled accuracy reaches 95% at (descriptive) | 89% coverage | 89% coverage |
| Certified at 95% (SGR, δ = 0.05) | 0%: not certifiable | 34.5% (AniFA alone; see B1) |

---

## 2. Code that silently costs accuracy

### A1. Kılıç's SVM stage is fitted on in-sample features (largest finding)

**Where.**
* `gpu_baselines.kilic_full` and `gpu92.run_kilic` call
  `fit_predict([kilic_lite("cbam_gap")], …)` on the GAP features of the whole training fold.
* `classify.pca_svm_model` is StandardScaler → PCA → `CalibratedClassifierCV(SVC, sigmoid,
  cv=3)`.

**Mechanism.**
* The CNN was just fine-tuned on those images, so their features are more separable than
  the features of unseen images.
* The SVM's support vectors, the inner-CV choice of (PCA dimension, C), and the Platt
  sigmoid fitted on 3-fold decision values are all learned on that distribution.
* On test features the sigmoid is far too steep.

**Evidence.**
* Kılıç's probabilities for rejected classes are often below 10⁻⁴.
* It ranks its own errors badly. Coverage at which pooled accuracy reaches 95%:
  6% (`x92-origA`) and 35% (set A) on HuSHeM, against 86-87% for Ilhan & Serbes.
* 8-view averaging, which softens the sigmoid, helps Kılıç most: +2.3 and +4.3 pts as a
  member, and its fold SD falls from 6.3 to 2.9.
* The fine-tuned network's own softmax head scores 95-96% on its 85% training part, but
  only 88.5-89.2% on the held-out early-stopping split (C1). The features drift that much
  between seen and unseen images.

**Expected gain.**
* Using the head's 8-view softmax in place of the SVM: fused 0 to +1 pt on HuSHeM.
* Clearer gains in error ranking, which is what triage needs.

**GPU cost.** 0. The head softmax and the GAP features are saved for every image of both
HuSHeM partitions. SMIDS Kılıç has no saved per-image outputs, so there it can only be
done in new runs.

**Note.** The replication stays as it is. Kılıç's released code also extracts features from
the trained network. Any changed member gets a new name.

### A2. Randomly initialised CBAM inside a pretrained ResNet-50

**Where.** `gpu_baselines.cbam_resnet50` appends `CBAM(ch)` after each of the four
pretrained stages.

**Mechanism.**
* At initialisation each block multiplies the stage output by
  sigmoid(channel MLP) · sigmoid(spatial conv). Both factors are near 0.5, because the
  weights are random and there is no bias.
* So every following pretrained block sees inputs scaled by about 0.25, away from its
  BatchNorm running statistics.
* The 3-epoch head warm-up runs with BatchNorm frozen (`backbone.eval()`) on these
  distorted features. Full fine-tuning re-normalises them later.

**Evidence.**
* Kılıç is our weakest member: 85.6-87.7% on HuSHeM, against 89.6-90.8% for Ilhan & Serbes.
* *Unverified: check against the primary source before any use in the paper.* A research
  agent reported, from Kılıç (2025)'s own tables, 86.36% for ResNet-50+CBAM against 92.10%
  for plain ResNet-50 on HuSHeM. This was not read by us in the paper.

**Expected gain.** Member +0.5 to +3 pts; fused +0 to +0.5, because Kılıç is the most
redundant member (on HuSHeM, AniFA + Ilhan & Serbes alone matches F1).

**GPU cost.** About 0.7 h per HuSHeM fold set and 5-6 h for 5 SMIDS repeats.

**Not pursued**, because it changes a replicated member.

### A3. Under-training: early stopping on a 26-image NLL

**Where.**
* `training/finetune.fit_finetune` with the v1 configuration: lr 1e-4, at most 30 epochs,
  patience 6, cosine schedule over 30 epochs.
* Validation is a stratified 15% split of the training fold: about 26 images on HuSHeM,
  about 354 on SMIDS.

**Evidence.** Accuracy of the final networks on the 85% of the training fold they were
trained on, un-augmented view:

| | VGG16 | GoogLeNet | Kılıç head |
| --- | --- | --- | --- |
| HuSHeM `x92-origA` | 94.1% | 97.6% | 95.9% |
| HuSHeM set A | 93.3% | 97.2% | 94.7% |
| SMIDS (Session B) | 94.1% | 94.3% | - |

* HuSHeM labels are a three-expert consensus. A network fine-tuned on 146 images that
  misclassifies 3-7% of them is under-fitted.
* NLL on 26 images is a noisy stopping signal, and the NLL minimum usually comes before the
  accuracy plateau.

**Not proven.** The per-epoch histories were not saved.

**Expected gain.** +0.5 to +2 pts per member (uncertain).

**Action.** New members get a longer training budget. The replicated members stay as they
are. Every new run saves its training history.

### A4. Single-view inference for the CNN members

* 8-view averaging (G2) adds +0.75 and +0.92 pts to the fused system.
* It is adopted by default for every CNN member in the 95b systems.
* It costs about 2.5× the CPU time per image (F1 2.5 s → 6.1 s).

### A5. Checks that found nothing

* **Preprocessing and normalisation.** Each member preprocesses identically at training and
  test time.
  * CNNs: pad to square by edge replication, then bilinear resize to 224 px, then the
    backbone's own ImageNet statistics.
  * GoogLeNet: ImageNet statistics with torchvision's `transform_input`, which expects them.
  * AniFA: 8 anchored views by grid sampling from a 131/170-px window, with DINOv2
    normalisation.
* **Augmentation.** At training: the 8 dihedral transforms, a mild random-resized crop
  (0.8-1.0) and colour jitter. Nothing at test time.
* **Resolution.** Native images are 131 px (HuSHeM) and about 170 px (SMIDS). Higher input
  resolution cannot add information.
* **Class weights.** Not needed: HuSHeM has 52-57 images per class, SMIDS 972-1,002.

### A6. Label smoothing in the canonical-view fine-tuning

* `finetune_canon.FTConfig` uses label smoothing 0.1.
* This compresses that member's softmax, so it carries less weight in an equal-weight pool.
* It is kept as pre-registered in the 95% push, and the 95b pre-registration states it.

---

## 3. Code that could inflate results

### B1. Held-out splits are not purged against their own training part (measured)

**Where.**
* `selective95.selective_run`, line 99: the 20% calibration split.
* `gpu_baselines._finetune` and `finetune_canon`: the 15% early-stopping split.
* Each is a plain stratified split of the training fold. The near-duplicate purge removes
  twins only between training and **test** folds. Inside the training fold, a re-cropped
  pair, or a pixel-identical pair kept together by the outer grouping, can land on both
  sides of a split.

**Measured** (frozen pair lists: 89 SMIDS pairs, 3 HuSHeM pairs):

| Held-out split | Images with a near-duplicate or identical twin in its fit part, per fold |
| --- | --- |
| SMIDS, x95 SGR calibration split (20%, ≈ 467) | 18.5 (4.0%; range 9-28) |
| SMIDS, Session B early-stopping split (15%, ≈ 354) | 14.2 (4.0%; range 8-19) |
| HuSHeM, `x92-origA` early-stopping split (15%, ≈ 26) | 0.5 (range 0-2) |

**Consequence.**
* AniFA's certified SMIDS coverage of 34.5% used a calibration set in which about 4% of
  images had a near-copy in the model's training data. That makes the certificate
  optimistic.
* The realised accepted accuracy still held: 97.4% pooled, with no fold below 95%.
* But the formal guarantee does not strictly apply.

**Fix.** Remove from the fit part every near-duplicate of a calibration image, which mirrors
the test purge. Recompute the 34.5% from the saved predictions as a labelled correction,
before any new number.

### B2. The early-stopping split is not clean calibration data

* It chose the stopping epoch: the checkpoint with the lowest NLL on it, out of up to 30.
  Its scores are therefore slightly optimistic.
* The 92% log (`08_experiments_92.md`, "Instrumented training outputs …") states that
  in-sample training outputs will not be used to fit fusion weights, temperatures or a
  stacker. The early-stopping images are among the `is_train` rows.

**Rule for 95b.** Early-stopping-split outputs may be used per fold, for screening only,
under a dated amendment, and labelled **approximate**. Every certificate claim uses a
calibration split that no training or stopping step has touched.

### B3. In-sample members on the held-out split

AniFA and Kılıç's SVM stage are fitted on the whole training fold, including the
early-stopping split, so their outputs there are in-sample. Before any use of that split
both must be refitted on the 85% part (CPU).

### B4. Pipeline guards

None of these changed a reported number: every reported run used a fresh tag. Each could
silently corrupt a future run.

* `finetune_canon` calls `outer_splits`, which silently regenerates folds when a pin is
  missing. It records no fold hash and no per-fold commit.
* `finetune_canon`'s `_parts` key omits the configuration, seed and purge setting, so
  finished folds of a different configuration would be reused.
* `experiment.run`'s completion marker ignores the purge setting and the seed.
* `selective95`'s checkpoint key ignores the target, δ and the inner-CV k.
* `report95.paired` pairs folds by (repeat, fold) index without checking that the test
  images are the same.
* Resumed folds carry no commit, while the run's meta file stamps the final commit.

**All are fixed, with tests, before any 95b run.**

### B5. Smaller findings

* `selective95` (H12) gives disagreements a score of −1.0 but accepts `score ≥ threshold`.
  If SGR ever certified down to −1.0, disagreeing images would be accepted. **To check**
  against the saved H12 outputs.
* `max_coverage_at_accuracy`, used for the descriptive "coverage at 95%", ignores tied
  scores. Coverage can then fall inside a block of ties that no threshold produces. **To
  check** whether any reported coverage changes.
* Not used in 95b; recorded only:
  * the `shape2` curvature seam (one-sided differences on a closed contour);
  * `concat_svm_tuned` computes γ after scaling the shape block, so λ and m are coupled;
  * the feature cache depends on the device it was built on.

### B6. Cross-dataset leakage in SMIDS→HuSHeM transfer: none found

* Ilhan & Serbes's stage 1 trains on the other dataset, and so would any new transfer
  member.
* Across all 216 × 2,947 HuSHeM-SMIDS pairs:
  * the largest DINOv2 cosine similarity is 0.902, below the near-duplicate threshold
    of 0.97;
  * three pairs have dHash Hamming distance ≤ 6, but their cosines are 0.57-0.82 and the
    labels differ in two of them: different cells.

---

## 4. Mathematical gaps

### C1. Uncalibrated pooling, and calibration data that already exist

**The problem.**
* The members' probabilities are on different scales: a near-0/1 Platt-SVM (A1), a mean of
  two softmaxes, and a logistic stack.
* F1 averages them unweighted, which is safe: no member moves a class score by more than ⅓.
  But it leaves calibration and weighting unexploited.

**The 15% early-stopping split is exactly re-derivable, so held-out predictions already
exist at 0 GPU.**
* `gpu_baselines._finetune` draws it as
  `train_test_split(tr, 0.15, stratify=y[tr], random_state=10r + k)`.
  * `tr` is the pinned, purged training fold.
  * scikit-learn 1.9.1 was asserted on Kaggle and is installed locally.
  * The split uses legacy `RandomState`, which is stable across NumPy versions.
* The saved instrumentation holds the 8-view softmax of every image for every fold model.

**Verification.** On the re-derived split the networks score 88.5-92.0%, against 93-98% on
their 85% part. A control with a wrong seed gives 92.9-93.2%, the training-part level.

**What exists, per fold:**

| Fold set | Held-out images | Networks |
| --- | --- | --- |
| HuSHeM `x92-origA` and set A | about 26 | VGG16, GoogLeNet, Kılıç head (8 views each) |
| SMIDS, Session B (`kaggle-v1`, repeats 2-5) | about 354 | VGG16, GoogLeNet (8 views each) |

* Kılıç's SVM stage and AniFA need a CPU refit on the 85% part (B3).
* SMIDS Kılıç was never instrumented.
* The code does not store these indices. New runs will.

**Limits.**
* **HuSHeM:** 26 images per fold support at most one fitted parameter.
* **Pooling across folds leaks test labels.** The early-stopping images of fold j are test
  images of another fold of the same repeat.
* **No per-member temperatures.** They make the pooled ensemble under-confident.
  *Unverified: check against the primary source before any use in the paper.* (Wu & Gales,
  2021, arXiv:2101.05397.)
* **One temperature after pooling** barely changes the ranking of scores, so it barely
  changes selective coverage.
  *Unverified: check against the primary source before any use in the paper.* (Rahaman &
  Thiery, NeurIPS 2021, arXiv:2007.08792.)
* **Learned combiner.** It needs per-fold data and can be fitted only on SMIDS (about 354
  images). It cannot also certify on the data it was fitted on.

### C2. Correlated errors: what a genuinely different member would need

* Pairwise Yule's Q of correctness: 0.91-0.96 on SMIDS (the two CNNs 0.96); 0.73-0.81 on
  HuSHeM.
* F1's accuracy is, to first order, the share of images on which at least two members are
  right.
* **Arithmetic for HuSHeM 95%** (the data-analyst agent's calculation, from the agreement
  decomposition): errors per repeat are 8.2 (0 members right) + 8.5 (1 right) + 2.0
  (2 right).
  * A fourth averaged member right on every 0-right and 1-right image, and on 90% of the
    2-right ones, still leaves about 14 errors (93.5%).
  * Reaching 10.8 needs essentially one model near 95% on its own that dominates the pool.
* **Candidate kinds of member:**

| Kind | Evidence |
| --- | --- |
| Image + mask two-stream | Strongest sperm-specific evidence. SHMC-Net's own ablation reports +3.7 pts on HuSHeM for image+mask fusion over image-only. *Unverified: check against the primary source before any use in the paper; a research agent reported that its released code ranks epochs by test-fold accuracy (below).* Our H5 (painting the background out) was −1.0 on SMIDS, but that removed context; a separate mask stream keeps it |
| Different pretraining objective | e.g. image-text (SigLIP2, CLIP, BiomedCLIP). *Unverified: check against the primary source before any use in the paper.* Gontijo-Lopes et al. (ICLR 2022) report that a different training methodology decorrelates errors; AlSaad et al. (2026) benchmark these backbones on a binary sperm task only |
| Per-fold self-supervised pretraining | Pseudo-mask and rotation prediction with automatic alignment. *Unverified: check against the primary source before any use in the paper.* Zhang et al. (ISBI 2022), 96.5% on HuSHeM |
| Shape network | Weak evidence. *Unverified: check against the primary source before any use in the paper.* Fourier descriptors + SVM reached 49% on SCIAN (Chang et al., 2017). Our own 132 extra descriptors (H2) were negative |
| Rotation-equivariant CNN | No sperm evidence; 8-view averaging already captures much of the symmetry |

### C3. Known effects

* **Anchoring and anisotropy in AniFA.** The moment-frame anchoring and anisotropy weighting
  add nothing measurable: the plain D4 average gives the same errors (95% push ablations).
  There is no accuracy to gain there. It stays, because it costs no accuracy.
* **8-view averaging** helps the CNNs most and becomes the default for CNN members (A4).

### C4. SMIDS error types and the full-coverage target

* **Error types.** About half of sampled errors are borderline Normal/Abnormal, and about a
  third show debris or several heads. This categorisation comes from a non-expert review
  of 40 AniFA errors and still needs expert review.
* **Inter-laboratory agreement is low.** *Unverified: check against the primary source
  before any use in the paper.* Agreement on WHO-5 strict morphology between laboratories
  has been reported at κ 0.05-0.15 (Baker et al., F&S Reports 2022).
* **Full-coverage 95% means fitting label noise.**
  * 136 images per repeat defeat all three members, against 147 errors allowed.
  * Four pixel-identical pairs carry conflicting labels.
  * A SMIDS full-coverage result ≥ 95% is therefore treated as a leakage alarm.
* **These are the images triage should refer,** so the triage form is the realistic SMIDS
  target.

### C5. Certification arithmetic

**Minimum error-free accepted images needed to certify 95% selective accuracy at
δ = 0.05:**

| Procedure | Calibration set n | Needed |
| --- | --- | --- |
| SGR (δ split over ⌈log₂ n⌉ binary-search steps) | 340-590 | 102-104 |
| Learn-then-Test (LTT), fixed sequence (no union bound) | any | 59 |

SGR's first step accepts about n/2 images. If that step fails, the next accepts about n/4.

**HuSHeM cannot be certified under either procedure.**
* Every held-out split per fold has at most 43 images, fewer than 59.
* A cross-fitted 172-image set fails SGR's first step: 86 accepted < 99 needed.
* LTT on 172 is valid only approximately, because the out-of-fold models are not the
  deployed model.

**SMIDS (Appendix B simulation, 565-image calibration set):**

| System | SGR | LTT, grid 0.99 → 0.50 | LTT, grid 0.95 → 0.50 |
| --- | --- | --- | --- |
| F1 | 71-72% (1-3% of draws certify nothing) | 2% (97% certify nothing) | 79% (none certify nothing; realised accuracy 96.8%) |
| AniFA | 31-34% | 56% | 57% |

(Ranges come from two simulation runs with different random draws.)

* **Why the 0.99 start fails for F1:** only 5% of F1's averaged probabilities are ≥ 0.99,
  so the first fixed-sequence test sees about 28 images and cannot reject.
* **Calibration size is the main lever.** F1 under SGR certifies 42% / 62% / 72% at
  n = 340 / 450 / 565.

### C6. Routes in the record that were never run

* Fine-tuning a strong backbone on AniFA's canonical views (H4). Code exists:
  `finetune_canon.py`, CPU-smoke-tested.
* SMIDS → HuSHeM transfer for that backbone (H6). Code exists.
* A learned combiner. It is now feasible on the SMIDS early-stopping splits (C1). It was
  previously costed at 5× GPU.

---

## 5. Literature: what others do, and under what protocol

**Provenance.** Every statement in this section about another paper's method or protocol
comes from research agents' reading of the source (links given), not from our own reading.
None is confirmed word for word. Each is therefore **unverified: check against the primary
source before any use in the paper.** Statements already sourced to a paper's sections
elsewhere in this repository keep that citation, e.g. Kılıç (2025)'s "40 classification
combinations" (`10_adviser_brief.md`).

### HuSHeM

| Paper | Headline | Method | Protocol as reported (all unverified) |
| --- | --- | --- | --- |
| Ilhan & Serbes 2022, BSPC 71:103246 | 92.13% | VGG16 + GoogLeNet, two-stage fine-tuning | Raw images, fully automated; protocol not retrieved |
| Aktas, Serbes & Ilhan 2025, PeerJ CS 11:e3173 | 93.52 ± 4.61% (BEiT-B) | ViT/BEiT/Swin/CNN sweep | One 5-fold partition reused for all models; optimizer, learning rate and augmentation level swept against the reported fold accuracy (no separate validation) |
| Zhang et al. 2022, ISBI (arXiv:2202.07191) | 96.5 ± 0.36% | DenseNet-201, 64-px input, automatic mask-based alignment, per-fold self-supervised pretraining (pseudo-mask and rotation prediction, mean teacher), soft cross-entropy | 5-fold, fixed 30-epoch schedule, test-time augmentation, no validation set, image-level split |
| Sapkota et al. 2024 (SHMC-Net, arXiv:2402.03697) | 98.2 ± 0.3% | Image + mask ShuffleNetV2 streams, mid-level fusion, Soft Mixup, 64-px input | Paper: 5-fold, mean of 5 runs. Reported from its released code (`train.py`, `utils.py`, `config.yaml`): the mean of the top-5 epochs ranked by **test-fold** accuracy |
| Kılıç 2025, PLOS ONE (doi:10.1371/journal.pone.0330914) | 96.77% | CBAM-ResNet-50 features, feature selection, SVM/kNN | Best of 40 combinations, no nested selection (sourced in `10_adviser_brief.md`). Not checked by us: the table's HuSHeM values equal 60/62 … 56/62, suggesting a single test set of about 62 images |
| Mahali et al. 2023, Sensors 23(14):6613 | 97.6% | Swin-T + MobileNetV3 fusion | Single 80/20 split. Its text reportedly says augmentations were applied "both for testing and training", i.e. augmented test images |
| Thamil Selvi et al. 2026, Traitement du Signal 43(2) | 96% | Conditional GAN, attention network, feature selection | Reportedly splits after GAN augmentation, so synthetic images are in the test set |
| Spencer et al. 2022; Riordon et al. 2019 | 98.2%; 94.0% | Stacked CNN ensemble; VGG16 | Reported by Aktas et al. (2025) to rely on manual rotation and cropping |
| Asghari Varzaneh et al. 2026 (arXiv:2606.20438) | 93.94% | EfficientNet-B0 + CBAM | Single 70/15/15 split; 31 of 33 test images |
| Guo et al. 2024, Applied Sciences 14:11303; Yang et al. 2025 (MADRNet, IEEE JBHI); Cansız et al. 2025 | 97.5%; 96.3%; 95.37% | Pose correction; reversible attention network; GAN ensemble | Protocols not retrieved |

**Reading (unverified).**
* No HuSHeM result found uses group-aware splits, nested selection or de-duplication.
* The credible fully automatic range is about 92-93.5%. Zhang et al. (96.5%) is the
  cleanest high figure.
* With 216 images, a single 92% result has a binomial 95% interval of about 88-95%.

### SMIDS

| Paper | Headline | Protocol as reported (all unverified) |
| --- | --- | --- |
| Yüzkat, Ilhan & Aydin 2021, CBM 137:104790 | 90.73% | Six CNNs, soft voting; "five sub-sets" |
| Ilhan & Serbes 2022 | 90.87% | Protocol not retrieved (our replication: 90.4-90.5%) |
| Aktas et al. 2025 | 92.50% (BEiT-B) | As for HuSHeM: tuned on the reported folds |
| Asghari Varzaneh et al. 2026 | 90.2% | Single 70/15/15 split |
| Mahali et al. 2023 | 91.65% | Augmented test images (above) |
| Kılıç 2025 | 96.08% | Best of 40 combinations (sourced) |
| Ibadullah et al. 2025 (Xception-CBAM) | 96.2% | Protocol not stated. A research agent judged its accuracy inconsistent with its reported macro recall on a balanced set |
| AlSaad et al. 2026, Front. Reprod. Health | - | Binary normal/abnormal only; not comparable |

**Reading (unverified).**
* No SMIDS paper found mentions the dataset's duplicates or conflicting labels.
* None uses group-aware splits or nested selection.
* None reports selective classification, a reject option or certified coverage on any
  sperm-morphology dataset. The only hit was this project's public repository.

### Methods others use that this project has not tried

| Method | Reported by (unverified) |
| --- | --- |
| End-to-end fine-tuned ViTs (BEiT, SigLIP2, DINOv2) | Aktas et al. 2025; AlSaad et al. 2026 |
| Image + mask fusion | SHMC-Net |
| Per-fold self-supervision with alignment | Zhang et al. 2022 |
| Loss-side noise handling: Soft Mixup, soft cross-entropy, mixup with label smoothing | Several of the papers above |
| Hierarchical sperm/non-sperm then normal/abnormal classification | Turkoglu et al. 2025 |
| Linear-probe-then-fine-tune and LoRA for small data | Dutt et al., MIDL 2024: LoRA beat full fine-tuning on a 584-image medical set |

---

## 6. Ceiling and honest expectations for 95b

| Target | Expectation | Basis |
| --- | --- | --- |
| HuSHeM, full coverage ≥ 95% (point estimate on set B) | ≈ 5% (1-15%); realistic 92-94% | C2 arithmetic; literature range; the first look has overshot by 0.5-0.8 pts every time |
| SMIDS, full coverage ≥ 95% | ≈ 1% | C4; above every ceiling estimate |
| SMIDS, certified 95% (LTT) | ≈ 70-80% of cells, against ≈ 57% for AniFA | Appendix B |
| HuSHeM, certified 95% | 0%, by arithmetic | C5 |

---

## 7. Candidates

The ranked list, the single primary test of each, power estimates and GPU hours are fixed
in `12_experiments_95b.md`. In short:

* **Zero-GPU, on analysed folds:**
  * Z1: Kılıç's head instead of its SVM;
  * Z2: the SMIDS score form;
  * Z3: a learned combiner;
  * C0: corrections B1/B5.
* **GPU screen** of two new HuSHeM members on `x92-origA` (≈ 2.6-3.5 h):
  * N2: DINOv2 ViT-B/14 on canonical views after SMIDS stage 1;
  * N3: a mask-guided two-stream CNN.
* **Confirmations on unused pins:**
  * SMIDS certified triage with a 25% calibration split (≈ 8.3 h);
  * HuSHeM set B only if a new member passes the screen (≈ 3.3 h).

---

## 8. Other observations

**The public README's "84.4% on SMIDS".** A search engine indexed an old README version
(commit `819cf68`, 2026-10-06).
* **What it was:** SMIDS accuracy 84.4 ± 1.6% [83.1, 85.7] (5-fold mean ± SD, pooled
  bootstrap CI) of the main study's interim best model by macro-F1, a DINOv2 ViT-S/14
  linear probe, written while SMIDS fine-tuning was still running.
* **What replaced it:** commit `488eb51` (2026-10-07) replaced it with 87.8 ± 1.8%
  (MobileNetV3-L fine-tuned, same main-study protocol). That is what `origin/master` shows,
  next to 79.2% on HuSHeM.
* **No conflict with the method study.** Different models, a different 5-fold protocol and
  different splits. The method-study figures (AniFA 88.0%, F1 91.2%, the replications) are
  not in the README; `proposals/results_92.diff` would add them.
* **Not changed.**

**The user-facing model is not the paper's system.** The desktop application deploys the
main study's MobileNetV3 (fold 0), not AniFA or F1. Any triage claim must name the system
it belongs to.

---

## Appendix A. Code-review findings and their status

| Finding | Status |
| --- | --- |
| Calibration split not purged against its fit part (`selective95` l. 99) | Measured (B1); fixed before 95b; the 34.5% is recomputed as a correction |
| `finetune_canon` checkpoint key omits configuration, seed, purge and screen mode | Fixed before 95b |
| `finetune_canon` regenerates folds when no pin exists; no fold hash or commit in its meta | Fixed before 95b |
| `experiment.run` completion marker not keyed by seed or purge | Fixed before 95b |
| `selective95` checkpoint key omits target, δ and inner_k | Fixed before 95b |
| Resumed folds carry no commit | New 95b runs record a commit per fold |
| H8 ensemble weight fitted on the early-stopping split, which also chose that model's epoch | Recorded. H8 was never run; 95b uses that split only under B2's rule |
| `requirements()` parses backbone names from learner names | Recorded; not used by 95b |
| `report95.paired` does not check the test images | Fixed before 95b |
| `concat_svm_tuned`: λ also rescales the deep block's bandwidth | Recorded (documentation of a 95% push result; descriptive) |
| H12 accepts score −1 if certified down to it | To check on the saved outputs (C0) |
| `shape2` curvature seam breaks exact rotation invariance | Recorded; H2 was negative and is not used |
| `extended_shape` cache checks only the row count | Recorded; not used by 95b |
| `max_coverage_at_accuracy` ignores ties | To check on the reported coverages (C0) |
| `view_features` uses CUDA when available | Recorded; caches were built on the CPU and are reused |

## Appendix B. Design simulations (planning only; computed on 2026-10-13, before the pre-registration)

**Data.**
* F1's and AniFA's out-of-fold SMIDS predictions on the original seeds, all five repeats,
  members unpurged.
* This fold set was already analysed in the 92% push.

**Method.**
* For each draw, n images of one repeat were taken as a stand-in calibration set and the
  rest as a stand-in test set.
* The certificate was fitted on the calibration part and applied to the rest; 150-200
  draws.
* SGR used `evaluation.selective.guaranteed_threshold`.
* LTT used fixed-sequence testing on a grid from its start down to 0.50 in steps of 0.01:
  p = BinomCDF(errors; n(λ), 0.05), reject if p ≤ 0.05, stop at the first non-rejection.

**Caveats.** These are pooled predictions of five fold models, trained on 100% of their
training folds. The confirmation's members will train on 75%. The numbers are for choosing
the design only.

**Error rate among each fold's most confident predictions:**

| System | Top 25% | Top 50% | Top 75% |
| --- | --- | --- | --- |
| F1 | 0.27% | 1.03% | 2.42% |
| AniFA | 0.54% | 2.00% | 4.51% |

**Share of SMIDS images whose top averaged probability (F1) reaches λ:**

| λ | 0.99 | 0.98 | 0.97 | 0.96 | 0.95 | 0.93 | 0.90 | 0.85 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Share | 5% | 21% | 30% | 38% | 45% | 56% | 65% | 75% |

For AniFA, 22% of images reach ≥ 0.99 and 62% reach ≥ 0.90.

**SGR certified coverage by calibration size:**

| n | F1 (share of draws certifying nothing) | AniFA (share certifying nothing) |
| --- | --- | --- |
| 340 | 41.7% (42%) | 8.2% (86%) |
| 450 | 62.0% (10%) | 29.5% (39%) |
| 565 | 72.2% (1%) | 34.1% (33%) |

**LTT at n = 565, F1, by grid start:**

| Grid start | Mean certified coverage | Draws certifying nothing |
| --- | --- | --- |
| 0.99 | 2.3% | 97% |
| 0.97, 0.96, 0.95 or 0.93 | 78.9-79.2% | 0% |
| 0.90 | 78.8% | 1% |

Realised accepted accuracy was 96.8%.

**LTT, grid 0.95 → 0.50, n = 565:**
* AniFA 56.8% (SD 18.9 pts; 8% of draws certify nothing).
* F1 79.4% (SD 5.7 pts; 0% certify nothing).
* Paired difference: +22.6 pts (SD 16.9 pts).
* Power of a two-sided corrected repeated-CV t-test on 15 folds:
  * 0.50 at +22.6 pts;
  * 0.17 at +11.3 pts.
