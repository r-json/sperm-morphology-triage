# Reviewer & Reproducibility FAQ

## 1. Does "certified" mean clinical or regulatory certification?

**No.** Throughout the paper and software, *certified* is used strictly in the finite-sample
statistical sense (Learn-then-Test / Selection with Guaranteed Risk): under exchangeability
between the calibration split and unseen test images drawn from the same distribution, the
threshold controls the accepted error rate at or below `alpha = 0.05` with probability at least
`1 - delta = 0.95`. It is not a clinical validation or medical-device clearance.

## 2. Why does HuSHeM certify 0% of images?

By finite-sample arithmetic, not because the HuSHeM classifier is unusable. At target accepted
accuracy `>= 95%` (`alpha = delta = 0.05`), Learn-then-Test requires at least **59** error-free
accepted calibration images (SGR requires **94--104**). Inside a 5-fold cross-validation split
of HuSHeM (216 total images), each calibration fold holds only **24--26** images (or 34--35 in
the main study). No threshold can ever pass the Clopper--Pearson upper bound at that sample
size, so a valid certificate must refer every image.

## 3. Why does the desktop app / web demo run MobileNetV3 instead of the paper's T\*?

The paper's fused classifier `T*` combines GPU-trained members (Kilic CBAM-ResNet50 + SVM and
Ilhan & Serbes VGG16 + GoogLeNet 8-view) with AniFA (DINOv2). Individual member `.pt` weights
from Kaggle Session E were not archived, whereas the per-image calibration and test
probabilities (`results/paper-v1/smidsB_member_probs.csv.gz` and `x95b_session_e.zip`) *were*
saved so every certificate can be refitted on CPU in seconds. For interactive single-image
demonstration on CPU, the desktop app and web demo ship verified fold-0 `MobileNetV3-Large`
weights (`models/registry.yaml`), explicitly labeled as a separate demo model.

## 4. Can I reproduce every paper number without a GPU?

**Yes.** Run `make reproduce-paper-fast` (< 5 minutes on CPU). All 189 LaTeX macros, all
tables, and all paper figures rebuild directly from committed files in `results/`, verified
against SHA-256 digests in `paper/generated/MANIFEST.csv`. To refit all 30 Session E
certificates from per-image member probabilities, run `python scripts/paper_revision_d.py`.

## 5. Why is the guarantee on SMIDS described as "approximate"?

Because the fused system `T*` was selected on earlier partitions of the same 2,947 SMIDS
images before being evaluated on fresh held-out Session E partitions. We quantify the
multiplicity cost directly: splitting `delta` across all three fused forms considered drops
mean coverage from 81.7% to 74.2% (1/15 fold certifying nothing), and starting the LTT grid at
0.99 instead of 0.95 drops coverage to 16.5%.

## 6. Why are raw HuSHeM and SMIDS images not stored in this repository?

Both datasets are published under CC BY 4.0 on Mendeley Data. Rather than redistributing
copies, `spermtriage data` downloads the official archives directly from Mendeley Data and
verifies their published SHA-256 checksums.
