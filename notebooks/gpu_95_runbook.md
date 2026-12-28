# GPU runbook: the 95% push (Colab or any CUDA machine)

These steps belong to the experiments pre-registered in `docs/method/06_experiments_95.md`:

* **H1-SMIDS:** large-backbone canonical views for SMIDS.
* **H4:** fine-tuning on canonical views.
* **H6:** SMIDS → HuSHeM transfer.
* **H8:** the ensemble's fine-tuned member.

Every run uses the same group-aware folds as AniFA. Each training fold is purged of
near-duplicates of its test images; the frozen pair lists are committed under
`results/method/x95/*/near_duplicate_pairs.csv`. Predictions are paired per image with the
laptop runs.

Use Runtime → Change runtime type → **GPU** (a T4 is enough; an A100/L4 is about 3× faster).
Each step resumes where it stopped if the session dies: finished folds are kept under
`results/method/<tag>/<dataset>/_parts/`, so re-running the same cell continues.

## 0. Get the code onto the GPU machine

The branch `exp/95-push` is **not on GitHub yet**. Choose one:

* **(a) No push needed (recommended).** Upload the small bundle `x95.bundle` (≈ 1 MB, in the
  repository root on the laptop) to Colab's Files pane. It holds only the branch's commits on
  top of the public `master`. If you make new commits, regenerate it on the laptop with
  `git bundle create x95.bundle origin/master..exp/95-push`. `x95-full.bundle` (≈ 110 MB)
  holds the full history, if cloning from GitHub is not possible.
* **(b)** Push the branch first (only after you approve the push), then clone it.

```bash
# (a) public master + the branch from the bundle
!git clone https://github.com/r-json/sperm-morphology-triage.git
%cd sperm-morphology-triage
!git fetch /content/x95.bundle exp/95-push:exp/95-push && git checkout exp/95-push
# (b) once pushed: !git clone -b exp/95-push https://github.com/r-json/sperm-morphology-triage.git
!pip install -q -e ".[data]"
!spermtriage data          # official datasets, SHA-256 verified; manifests
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

The folds depend on the manifests, so check that this machine has the same images, order and
labels as the laptop. The expected fingerprints are **hushem 216 34cbd048f684f1c7** and
**smids 2947 9ceed12f0a5c3cc9**. If they differ, stop: the folds would not be paired.

```python
import hashlib
from spermtriage.data.integrity import load_manifest
for ds in ("hushem", "smids"):
    m = load_manifest(ds)
    h = hashlib.sha256(m[["image_id", "label_idx", "dhash"]].to_csv(index=False).encode())
    print(ds, len(m), h.hexdigest()[:16])
```

## 1. Smoke test (about 2 minutes)

```python
import logging; logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from spermtriage.method.finetune_canon import FTConfig, finetune_canon
finetune_canon("hushem", tag="smoke", cfg=FTConfig(max_epochs=2, warmup_epochs=1),
               repeats=1, folds=1, device="cuda")
```

The log should show two warm-up/fine-tune epochs and a `test_acc`. Delete `results/method/smoke`
afterwards.

## 2. H1-SMIDS: DINOv2 ViT-B/14 and ViT-L/14 canonical views (about 10 + 25 min on a T4, estimated)

```bash
!python -m spermtriage.method.run_95 features --dataset smids --backbone dinov2_vitb14
!python -m spermtriage.method.run_95 features --dataset smids --backbone dinov2_vitl14
!ls -la results/cache/method/ | grep smids__dinov2_vit
```

These two files are the only outputs, about 72 MB and 97 MB. Download them and put them in the
same folder on the laptop (`results/cache/method/`). The laptop then runs the H1 screen and
the outer folds on CPU in minutes:

```python
from google.colab import files
for b in ("vitb14", "vitl14"):
    files.download(f"results/cache/method/smids__dinov2_{b}__canon.npy")
```

## 3. H4 screen: validation-split only, repeat 0 (no test fold touched)

The configuration is fixed in `FTConfig`:

* stage 1: 3 head-only epochs;
* stage 2: up to 30 epochs with AdamW, layer-wise LR decay 0.75, top LR 5e-5 (head 10×),
  weight decay 0.05, label smoothing 0.1 and cosine decay;
* early stopping on the NLL of a 15% validation split, inside the training fold;
* test prediction = softmax averaged over the 8 anchored views.

```python
from spermtriage.method.finetune_canon import FTConfig, finetune_canon
for bk in ("dinov2_vitb14", "dinov2_vitl14"):
    finetune_canon("hushem", tag="x95-screen", cfg=FTConfig(backbone=bk), repeats=1,
                   screen=True, device="cuda")
```

**Promotion rule (pre-registered).** Promote if the mean validation accuracy over the 5
folds is at least 1 pt above AniFA's inner accuracy on the same folds. For HuSHeM that is
82.4% + 1 = 83.4%; the comparison is made on the laptop. A HuSHeM validation split is only
about 26 images, so this is a coarse gate against a broken run, not a precise ranking.

## 4. H4 outer folds (only for configurations the screen promoted)

| Run | Estimated T4 time |
| --- | --- |
| HuSHeM, 25 folds, ViT-B | about 1.5 min/fold, about 40 min in total |
| HuSHeM, 25 folds, ViT-L | about 2.5 h |
| SMIDS, 25 folds, ViT-B | about 10-12 min/fold, about 5 h; start with `repeats=1` |

```python
finetune_canon("hushem", tag="x95", cfg=FTConfig(backbone="dinov2_vitb14"), repeats=5, device="cuda")
# SMIDS: run one repeat first, then the rest (the cell resumes from the finished folds)
finetune_canon("smids", tag="x95", cfg=FTConfig(backbone="dinov2_vitb14"), repeats=1, device="cuda")
```

## 5. H6: SMIDS → HuSHeM transfer (HuSHeM only)

Stage 1 fine-tunes on all of SMIDS, a different dataset, so there is no HuSHeM leakage. Its
backbone weights are cached at `results/cache/method/smids__<backbone>__ft_backbone.pt`.
Stage 2 is the H4 procedure on each HuSHeM training fold, starting from those weights.

```python
finetune_canon("hushem", tag="x95-screen", cfg=FTConfig(backbone="dinov2_vitb14"),
               repeats=1, screen=True, init_from="smids", device="cuda")
# if promoted by the same rule:
finetune_canon("hushem", tag="x95", cfg=FTConfig(backbone="dinov2_vitb14"),
               repeats=5, init_from="smids", device="cuda")
```

## 6. Bring the results back

The ensemble (H8), Holm-adjusted comparisons and the fresh-seed confirmation run on the
laptop. They need the test predictions, the validation-split probabilities (used to choose
the ensemble weight inside each training fold) and the meta files:

```bash
!zip -r x95_gpu_results.zip results/method/x95 results/method/x95-screen -x "*/_parts/*"
```

```python
from google.colab import files; files.download("x95_gpu_results.zip")
```

Unzip the archive at the repository root on the laptop. Do not commit model weights; they are
ignored by `.gitignore`.

## 7. On the laptop: H8 ensemble (CPU, minutes)

After unzipping, the ensemble of the CPU winner and each fine-tuned model is formed per fold.
The weight is chosen on the fine-tuning run's own validation split, which lies inside the
training fold:

```bash
python -c "from spermtriage.method.ensemble95 import h8_ensemble; \
print(h8_ensemble('hushem', 'concat_svm', 'ft_canon_dinov2_vitb14', inner_k=5))"
```

## Notes

* **GPU memory.** ViT-L/14 fine-tuning at batch 32 with mixed precision needs about 12-14 GB.
  On a 16 GB T4, use `FTConfig(backbone="dinov2_vitl14", batch_size=16)` if it runs out of
  memory, and say so when bringing results back: batch size is part of the configuration.

* **Inference cost.** Measure it on the laptop CPU for the final table (`scripts/latency_anifa.py`
  pattern). As a rough guide, one ViT-B/14 view takes about 0.9 s on this CPU, so the 8-view
  fine-tuned model takes about 7 s per image. A single-view variant is reported too.
* **Fresh-seed confirmation.** The final winner is confirmed with the same calls and
  `tag="x95-confirm", split_seed=20251010`. Run this only once the winner is fixed.
