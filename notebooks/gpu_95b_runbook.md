# GPU runbook - 95b push (Sessions C, D, E)

Pre-registration: `docs/method/12_experiments_95b.md`.

| Session | Notebook | What | T4 hours | Runs when |
| --- | --- | --- | --- | --- |
| C | `kaggle_95b_session_c.ipynb` | N2 (stage 1 on SMIDS + HuSHeM folds) and N3 on `x92-origA` | ≈ 2.6 (budget 3.5) | After the "systems fixed" and mask-decision commits |
| E | `kaggle_95b_session_e.ipynb` | SMIDS set B, repeats 0-2, 25% calibration split | ≈ 8.3 | After the "systems fixed" commit (independent of C) |
| D | `kaggle_95b_session_d.ipynb` | HuSHeM set B: Kılıç, Ilhan & Serbes, promoted member | ≈ 3.3 | Only if the N screen promoted a member |

Total ≈ 15 T4 hours with D, ≈ 11.6 without. Budget: 16.

## Before any session

1. **Make the bundle on the laptop**, at the commit you were given:

   ```
   git bundle create x95b.bundle exp/95-push
   git rev-parse HEAD     # this is EXPECTED_COMMIT
   ```

2. **Upload it** as a Kaggle dataset named, for example, `spermtriage-x95b-bundle`. Each notebook
   finds exactly one `x95b.bundle` under `/kaggle/input`.
3. **Open the notebook** (File → Import Notebook). In cell 1, set `EXPECTED_COMMIT`; for
   Session D, also set `MEMBER`.
4. **Settings:** Accelerator **GPU T4**, Internet **on**. Then **Save & Run All** (commit
   mode), not interactive.

## Inputs to attach

| Session | Inputs |
| --- | --- |
| C | The bundle dataset only |
| D | The bundle dataset; **Session A's notebook output** (`results/method/x92-stage1/smids__{vgg16,googlenet}.pt`); if `MEMBER = "n2"`, also **Session C's output** (`results/cache/method/smids__dinov2_vitb14__<hash>__ft_backbone.pt`) |
| E | The bundle dataset; **the first Kaggle run's output** (`spermtriage-results/stage1/hushem__{vgg16,googlenet}.pt`, as in Session B) |

**If a stage-1 network cannot be found, the notebook stops before any training.** Do not
retrain it silently. Tell me first: retraining changes the member and costs about 0.6 h.

## What the notebooks check before training

* HEAD equals `EXPECTED_COMMIT`.
* scikit-learn is 1.9.1, and a GPU is present.
* Every image matches the committed manifests, and the manifest fingerprints match.
* The pinned folds re-derive to their committed SHA-256.
* The required decisions are committed:
  * C: `results/method/x95b/mask_qa.json`;
  * D: `results/method/x95b/nscreen/promotion.json`, equal to `MEMBER`;
  * E: `results/method/x95b/systems_fixed.json`.
* Session E re-checks every fold's fit part, calibration split and early-stopping split
  against the saved indices when the outputs are analysed.

## If a session stops

* Kaggle stops at 12 h of machine time. No new fold starts after 11 h.
* **To resume:** run the same notebook again, attaching the stopped version's output as an
  extra input. Finished folds are copied back and only the missing ones run.
* **Never** change the code, the configuration or `EXPECTED_COMMIT` between a run and its
  resume.

## After each session

1. **Download** `/kaggle/working/x95b_session_{c,d,e}.zip`, plus the notebook log (Output →
   Log) if you can.
2. **Unzip it into the repository root.** It contains:
   * C: `results/method/x95b-origA/hushem/`, plus the N2 stage-1 JSON sidecar;
   * D: `results/method/x95b-setB/hushem/`;
   * E: `results/method/x95b-smidsB/smids/`.
3. **Tell me.** I verify completeness and provenance (fold hashes, commit, folds done,
   view-0 assertions, saved indices), then run the pre-registered analysis unchanged:

   | Session | Command |
   | --- | --- |
   | C | `python scripts/nscreen_95b.py`; writes `promotion.json`, which is committed before D |
   | D | `python scripts/confirm_95b.py setb` |
   | E | `python scripts/confirm_95b.py smids` |
