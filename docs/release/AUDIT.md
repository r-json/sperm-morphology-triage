# Publication-readiness audit (Phase 1)

Date: 2026-12-26. Branch: `paper/conference-2026` at `6b6d36b`. Scope: the GitHub
repository, frontend/demo, and experiment presentation. **This phase changed nothing.** The
only side effect was a throw-away Python 3.13 environment, `.venv313/` (ignored by git), used
to run the checks.

Severity scale: **B** = blocker for publication, **M** = major, **m** = minor.

## 1. Measured state

| Check | Result |
| --- | --- |
| `ruff check` / `ruff format --check` | pass |
| `mypy` (latest deps) | **2 errors**, `src/spermtriage/method/canonical.py:52` (numpy 2.5 stubs) |
| `pytest --cov` (latest deps, Py 3.13) | **154 passed, 1 failed**, coverage 80.90% (gate 80%), wall **12 min** |
| Failing test | `test_heldout_split_refits_and_zero_gpu_screens_on_synthetic_runs`: `scikit-learn 1.9.1 is required` (installed: 1.10.0) |
| `make -C paper check` | builds; 55 s |
| Paper figures after rebuild | the 3 PDFs in `paper/figures/` change bytes under matplotlib 3.11.2 (restored with `git checkout`) |
| Fresh env install (uv, CPU torch) | 1 min 28 s |
| Local `.venv` | **broken**: built on Python 3.14, but the system Python is now 3.15. pytest/mypy are missing |
| GitHub repo | **public**, default branch `master` |
| Last CI run on GitHub | 2026-10-07 (green). Nothing pushed since |
| Commits not on GitHub | `paper/conference-2026` is **90 commits ahead** of `origin/master` (the whole paper, P1-P9 and phases 4-8) |
| Secrets / absolute paths / personal e-mails in tracked files | none found by pattern grep. gitleaks/trufflehog are not installed, so there is **no full-history scan yet** |
| Large blobs in git history | largest is 2.3 MB (`results/method/heldout/smids__v1-kaggle.csv`). Packed history 105 MB; 3,248 image objects (old dataset copies, CC BY 4.0) |

## 2. Findings

### A. Repository and GitHub

| # | Sev | Finding | Proposed fix |
| --- | --- | --- | --- |
| A1 | **B** | The public repo does not contain the paper version: 90 commits are local only. A reviewer who opens the link sees the October state, and its README does not match paper D | After Phase 2 cleanup, push `paper/conference-2026` and open a PR into the default branch. **Needs your explicit OK to push** (CLAUDE.md rule 9) |
| A2 | **B** | Branch confusion. Default `master` (Oct), `origin/main` (2025 pre-refactor project, merged PR #1 "Interface"), `origin/Interface` (`Application_Modern.py`). NOTICE.md says the code adapted from the unlicensed omertortumlu project was "removed from the default branch", but it is still **publicly browsable on `main` and `Interface`** | Pick one default branch (recommend `main` = paper state). Move the legacy code to a tag such as `legacy-2025` or delete the remote branches `Interface` and the old `main` after tagging. Your decision: licence/attribution risk vs keeping history visible |
| A3 | **B** | The dependency drift breaks reproducibility. `pyproject.toml` has only lower bounds. `requirements-lock.txt` exists but CI does not use it. Today's latest deps fail mypy (2 errors) and 1 test (exact sklearn 1.9.1 pin in `heldout95b.py`). CI on push would be red | CI installs from the lock (`pip install -r requirements-lock.txt` + `-e . --no-deps`), or uses `uv.lock`. Add a separate weekly "latest deps" job that may fail without blocking. Fix the 2 mypy errors with a cast. Document the "use the lock" requirement in the README |
| A4 | M | Figure PDFs are not byte-reproducible across matplotlib versions. The freshness test may fail for reviewers | Pin matplotlib in the lock (A3), set `svg.hashsalt`/`pdf` metadata `CreationDate=None`. Compare figure *data* (CSV) in the test, not the PDF bytes |
| A5 | M | Untracked: `PAPER_PROMPT.md`, `research_notes/` (claim verification), `sperm-triage-drafts/` (class-conditional prereg DRAFT), `.github/hooks/`, `.github/instructions/`, `.github/copilot-instructions.md` | Proposal: commit `PAPER_PROMPT.md` under `docs/paper/` (it documents the AI-assisted workflow, which supports the AI-use disclosure). Move `research_notes/` + `sperm-triage-drafts/` out of the repo (private). Add `.github/hooks`, `.github/instructions` and `copilot-instructions.md` to `.gitignore`. **Your call; nothing will be deleted** |
| A6 | M | Root clutter (ignored, but ~700 MB in the working tree): `x92.bundle`, `x95*.bundle`, `sperm-triage-backup-*.bundle`, `sperm-triage-weights-2026-10-12.tar.gz`, `.coverage`, `gpu_baseline_predictions/` | Move them to `~/Archives/spermtriage/`. The weights tarball becomes a release asset (A9) |
| A7 | M | Agent tooling is tracked or visible in a public research repo: `.claude/`, `.cursor/`, `.kiro/`, and the auto-generated skills table at the top of `CLAUDE.md` | Keep `CLAUDE.md`'s hard rules (they evidence research discipline), but drop the skills table. Either ignore `.cursor/` and `.kiro/`, or explain them in `docs/ai_assistance.md` |
| A8 | M | README is stale relative to paper D. Its headline is MobileNetV3 + SGR (42.7% coverage, 4/5 folds). The paper's headline is the fused T\* + LTT: 81.7% coverage, all folds certified, 96.5% pooled accepted accuracy, min-n 59 (LTT) vs 94 (SGR). It never mentions the approximate-guarantee caveats (δ/3 → 74.2%, grid sensitivity) or the 94.2% accepted-Abnormal accuracy. README numbers are hand-typed (rule 2) | Rewrite the README around paper D. Generate its results block from `paper/generated/numbers.tex` / `results/**`, and add a freshness test |
| A9 | **B** | Weights and the 373 MB `_parts/*.npz` member archive are not published. There is no Zenodo DOI, and the paper still has `\verify` markers for the repo URL and DOI (READINESS §1-2). T\* member weights may not all exist (READINESS §4) | Phase 2: inventory which weights exist, publish a GitHub Release + Zenodo, and add a checksum-verifying `spermtriage fetch-weights` |
| A10 | M | Docs sprawl: `REPORT.md`, `docs/manuscript/` (pre-paper drafts), `docs/method/01-14`, `docs/research/`, `results/main-v2`, and 17 `*_92/_95/_95b.py` scripts with no index saying which ones back the paper | Classify each as paper-supporting / AniFA method study / archived. Add `scripts/README.md` and `docs/README.md`. Move archived items rather than deleting them |
| A11 | m | Missing community/archival files: `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue/PR templates, `.zenodo.json`. `CITATION.cff` has not been checked against the paper title/authors | Phase 2 |
| A12 | m | CI covers only Ubuntu, has no paper build, no link check, no secret scan, actions are not SHA-pinned, and there is no Dependabot | Phase 2 |
| A13 | m | Tests take 12 min on 4 cores, which is slow for reviewers and CI | Mark the slow method tests `@pytest.mark.slow`. Default CI runs the fast set; nightly runs everything |

### B. Frontend

| # | Sev | Finding | Proposed fix |
| --- | --- | --- | --- |
| B1 | M | The PySide6 app is in reasonable shape. It already handles a model-load failure, invalid images (`ImageValidationError`) and per-file batch errors, and it shows "No certified threshold: every image is referred" when uncertified. **But it ships MobileNetV3 fold-0 weights, not the paper's T\*** | Keep it and state clearly in the UI and README: "demo model = MobileNetV3 fold 0, not the certified T\* system of the paper" (the paper already says this) |
| B2 | M | No packaged binaries. Reviewers must install Qt + torch | PyInstaller builds in CI on 3 OSes, attached to the release |
| B3 | M | No web demo | Gradio app on Hugging Face Spaces reusing `spermtriage.inference` (Phase 3b). Use example images only with CC BY 4.0 attribution |
| B4 | m | The screenshot `docs/img/gui_hushem.png` is from 2026-10-05 and was taken by hand | Generate screenshots with a pytest-qt script |
| B5 | m | No usability evaluation (reviewer simulation item 2.4) | Keep it as a stated limitation. Out of scope |

### C. Experiment presentation

| # | Sev | Finding | Proposed fix |
| --- | --- | --- | --- |
| C1 | M | `EXPERIMENTS.md` (184 lines) and `results/INDEX.md` (50 lines) exist, but there is no single registry that links each experiment to its question, prereg, config, script, result and paper status | Generated `docs/experiments/INDEX.md` (Phase 4) |
| C2 | M | No supplementary material document. Per-fold tables, reliability diagrams, the leakage simulation and the near-duplicate audit are scattered | `make supplementary` from `results/**` |
| C3 | M | No slide deck or graphical abstract | Beamer deck built from the same generated numbers and figures |
| C4 | m | 3 vector figures in the paper; the reliability-diagram and per-fold figures exist only in `results/main/figures` | Shared figure style plus a gallery page |

### D. Venue (journal) readiness

| # | Sev | Finding |
| --- | --- | --- |
| D1 | **B** | The paper is a 6-page IEEEtran conference paper. All 7 shortlisted journals need a full-length article in their own template (elsarticle / Springer sn-jnl / PJS). READINESS blockers remain open: adviser sign-off, human novelty search in Scopus/IEEE Xplore/Scholar, venue choice, the AI-use policy wording, author e-mails, and the second-hand Ilhan & Serbes number |

## 3. Decisions needed before Phase 2

1. **Push permission (A1).** May I push `paper/conference-2026` to GitHub and open a PR? Which
   branch should be the default (`main` recommended)?
2. **Legacy branches (A2).** Tag and delete `origin/Interface` and the old `origin/main`, or
   keep them?
3. **Untracked files (A5).** Is the proposal OK: commit `PAPER_PROMPT.md`, move `research_notes/`
   and `sperm-triage-drafts/` out, and ignore the `.github` agent files?
4. **Clutter (A6).** May I move the bundles and tarball to `~/Archives/spermtriage/`?
5. **Agent dirs (A7).** Keep or ignore `.claude/`, `.cursor/`, `.kiro/`?
6. **Weights (A9).** Do you have the T\* member weights anywhere (Kaggle outputs)? Or do we
   publish only the MobileNetV3 weights plus the per-image prediction archives?
7. **Hosting.** Hugging Face account for Spaces/Hub? Zenodo linked to the `r-json` GitHub
   account?
