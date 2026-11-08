# Reorganization plan (Phase 2)

Date: 2026-11-08, branch `paper/conference-2026`. Input: `docs/review/CODE_REVIEW.md`
section 6. Constraints: the CLI commands and `scripts/run_pipeline.sh` keep working; outputs
stay at their paths; nothing under `results/runs/` or `results/method/v1/` moves; deleting
tracked files needs the user's approval.

**Principle:** this repository is weeks from a submission, and its results are
reproducible today. Every move must earn its risk. Docs and scripts cite paths in about 30
files (`docs/method/06`-`14` cite script and results paths verbatim), so moving them breaks
the lab notebook. The plan therefore adds structure (an index, a paper directory, one build
command) instead of moving things.

## Current tree (abridged)

```
configs/            datasets/, experiments/main.yaml, models/ (empty), published_results.yaml
data/               manifests, splits/*_v1.csv, INTEGRITY.md (raw/ not tracked)
docs/               adr/ data_card model_card architecture legacy/ (8 files) manuscript/ (5 Markdown chapters, no Ch. 2)
                    method/ (01-14 + proposals/) research/ (01, 02, 04, 05) img/
gpu_baseline_predictions/results/method/v1/   4 tracked CSVs (Kaggle GPU baselines), read by fusion92
models/             registry.yaml (+ untracked weights/)
notebooks/
results/            runs/main/ (append-only) main/ main-v2/ method/{v1, v1-inner, v1-kaggle, dev-smoke, folds,
                    heldout, x92, x92-confirmA, x92-origA, x95, x95-screen, x95-ablations, x95-confirm,
                    x95-selective, x95b, x95b-origA, x95b-setB, x95b-smidsB} logs/ cache/
scripts/            30 files: run_pipeline.sh, results_numbers.py, leakage_simulation.py, *_92.py, *_95.py,
                    *_95b.py, x95_queue_1-6.sh, annotate_provenance_2026_10_05.py, ...
src/spermtriage/    app data evaluation explain inference method (30 modules) models reporting training
tests/              unit/ integration/ gui/
```

## Proposed tree (additions only)

```
docs/paper/         PLAN.md DECISION.md NOVELTY_SEARCH.md READINESS.md REVIEW_RESPONSE.md
docs/review/        CODE_REVIEW.md REORG_PLAN.md
paper/              main.tex chapters/ generated/ figures/ refs.bib latexmkrc Makefile   (Phases 5-6)
results/INDEX.md    every results directory -> generator -> doc -> status            (now)
scripts/check_paper.sh                                                                  (Phase 7)
```

## Candidates

| # | Candidate | Verdict | Reason | Risk | When |
| --- | --- | --- | --- | --- | --- |
| 1 | Archive or remove `docs/legacy/` (8 files, in history at `fa4ada5`) | **Propose removal; ask first** | Nothing in code, tests or CI reads it. Only CHANGELOG.md mentions it (keep that line and point it to `fa4ada5`). It holds Windows auto-commit scripts and stale guides that confuse a reviewer opening the repo | Deletes tracked files (reversible from git history) | After approval at the Phase 3 stop |
| 2 | Shared utilities between the studies (6 paired-test copies, 3 threshold-application copies, 2 split systems, 3 popcount copies) | **Defer; do the minimum in Phase 5** | Those copies produced every published number. Merging them before submission risks a silent change, and today there is no golden test that would catch it (CODE_REVIEW test gaps 1, 3, 4). Phase 5 adds the golden tests (MANIFEST re-check). Only then does the exporter call one paired-test helper for *new* numbers | High if done now; low after golden tests | Phase 5 (exporter only); the rest is post-submission |
| 3 | One `paper/` directory for the LaTeX source | **Accept** | Required by the workflow | None (new directory) | Phases 5-6 |
| 4 | One command that rebuilds every paper artefact: `make -C paper` | **Accept** | `numbers` -> `results_numbers.py --latex paper/generated`; `pdf` -> latexmk; `check` -> `scripts/check_paper.sh` + `results_numbers.py --check` | None | Phases 5 and 7 |
| 5 | `results/INDEX.md` mapping every results directory to its generator and source | **Accept** | 18 result directories under `results/method/` with no map; reviewer R2 traces numbers through it | None (new file) | **Now** |
| 6 | Mark `docs/manuscript/` and `docs/method/` as superseded once LaTeX is the source of truth | **Accept for `docs/manuscript/`** (banner at the top of each chapter). **Reject for `docs/method/`** | `docs/manuscript/` becomes a stale duplicate of `paper/`. `docs/method/` is the dated lab notebook and pre-registration record; superseding it would weaken provenance | None | Phase 6, after the chapters exist |
| 7 | Move historical scripts (`x95_queue_*.sh`, `annotate_provenance_2026_10_05.py`, `progress.sh`) to `scripts/archive/` | **Reject** | `docs/method/06`, `07` and `11` cite these paths. Moving them breaks the notebook's commands for a cosmetic gain. INDEX.md marks them historical instead | Breaks cited paths | - |
| 8 | Move `gpu_baseline_predictions/` under `results/method/` | **Reject** | `fusion92.py` and `scripts/fusion_92.py` read the current path. It mirrors the `results/` layout on purpose (Kaggle output). INDEX.md lists it | Breaks a reader | - |
| 9 | Move the frozen near-duplicate pair lists to `data/` | **Reject** | Read by 6 modules at their current path. INDEX.md names them as data-level artefacts | Breaks readers | - |
| 10 | Ignore large local archives (`*.tar.gz`) | **Accept** | The 190 MB weights tarball at the root is one `git add -A` from being committed (R-16) | None | **Now** |
| 11 | Collect method-study constants (seeds, delta, targets) into a config | **Defer** | Phase 5 macros can read them from the modules' constants directly; moving 66 constants risks drift | Medium | Post-submission |

## Execution log

| Step | Commit | CI |
| --- | --- | --- |
| `results/INDEX.md` (5), `.gitignore` `*.tar.gz` (10) | see `git log -- results/INDEX.md` | ruff, format, mypy green; no code changed, so pytest was not rerun |
| Remove `docs/legacy/` (1), approved by the user 2026-11-08 | see `git log -- docs/legacy` | no code changed |
