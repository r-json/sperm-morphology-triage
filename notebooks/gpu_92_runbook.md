# GPU runbook: the 92% push (Kaggle)

These runs belong to the analysis pre-registered in `docs/method/08_experiments_92.md`. The
CONFIRMATORY ANALYSIS section there was committed before any of them.

**What changed since the first Kaggle run.**

* **Reported predictions** are computed by the first run's code (`gpu_baselines.py`)
  verbatim: same seeding order, training settings, augmentation, early stopping and PCA-SVM
  stage. The configuration audit is in the 08 log.
* **Folds** are read from committed CSVs (`results/method/folds/`); nothing is regenerated.
  The notebook stops before training if a manifest fingerprint or a fold hash differs.
* **scikit-learn is pinned to 1.9.1,** the laptop's version.
* **Training folds are purged** of near-duplicates of their test images. Session B is not
  purged, to match repeat 1.
* **Every fold model also saves,** for training and test images:
  * the softmax of the 8 dihedral views;
  * penultimate embeddings.

  Training-image outputs are in-sample, and are not to be used to fit fusion weights,
  temperatures or a stacker.

## Session A: HuSHeM (≈ 3-4 h on a T4)

1. Upload `x92.bundle` (in the repository root) as a Kaggle dataset; any name works.
2. Create a notebook from `notebooks/kaggle_92_session_a.ipynb` with:
   * Accelerator: GPU T4;
   * Internet: on;
   * input: the bundle dataset.
3. In the first code cell, set `EXPECTED_COMMIT` to the commit hash you were given. The run
   stops if HEAD differs, if no bundle or more than one is found, or if any manifest or fold
   hash differs.
4. **Save & Run All.** The run does:

   | Step | Folds | Tag |
   | --- | --- | --- |
   | Kılıç full and Ilhan & Serbes | set A, `seeds20251020-20251024` | `x92-confirmA` |
   | The same two baselines | AniFA's partition, `seeds20251005-20251009` | `x92-origA` |

   * Ilhan & Serbes's stage 1 on SMIDS trains once (`results/method/x92-stage1/`) and is
     shared by both tags.
   * Data is downloaded with the first notebook's fetch-and-verify code: browser User-Agent,
     wget fallback, RAR tools.
   * It is checked against the committed manifests and never rebuilt.
   * Images live in `/tmp`, so they are not saved with the version.
5. **If the run stops early,** every finished fold and the stage-1 networks are in the
   output. Add that output as an input of a new run and Save & Run All again; it continues
   where it stopped.
6. **Download** `x92_session_a.zip` (predictions, meta, instrumentation; no weights) and unzip
   it at the repository root on the laptop.

## On the laptop after Session A

```bash
python scripts/confirm_92.py       # the pre-registered confirmatory analysis, unchanged
```

AniFA on set A is already computed (`results/method/x92-confirmA/hushem/anifa__*`); its
accuracy stays unopened until this script runs on the complete Session A outputs.

## Session B: SMIDS (≈ 9-10 h)

**What it runs:** Ilhan & Serbes repeats 2-5 (0-based 1-4) on the pinned `kaggle-v1`
partition, which was reconstructed from the first run's Kılıç SMIDS predictions and is shared
with repeat 1. Unpurged, like repeat 1.

1. Upload the new `x92.bundle` as a new version of the same bundle dataset (keep exactly one
   bundle).
2. Create a notebook from `notebooks/kaggle_92_session_b.ipynb` with:
   * Accelerator: GPU T4;
   * Internet: on;
   * inputs: the bundle dataset **and the first Kaggle run's output** (Add Input → Your Work).
3. Set `EXPECTED_COMMIT` in the first code cell.
4. **Save & Run All.** The run stops before training if any of these fail:
   * exactly one bundle;
   * the first run's `spermtriage-results/stage1/` exists, with `hushem__vgg16.pt` and
     `hushem__googlenet.pt`;
   * HEAD = `EXPECTED_COMMIT`;
   * the manifests and the `kaggle-v1` fold hash;
   * repeat 1's predictions sit on `kaggle-v1`.

   Stage 1 is loaded (backbone weights only) and never retrained.
5. **If it stops at the time limit,** add its output as a further input and run again; it
   continues where it stopped.
6. **Download** `x92_session_b.zip` and unzip it **at the repository root**: its paths start
   with `results/` and `gpu_baseline_predictions/`, so the files land in place.
   * It includes repeat 1's `ilhan_serbes__r0.csv`, copied from the first run's output.
