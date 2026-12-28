# PROMPT: Review → reorganize → decide → improve results → write Chapters 1–5 in LaTeX

You are working in my repository `r-json/sperm-morphology-triage` (package `spermtriage`).
Turn it into a conference-ready paper whose five chapters are written in LaTeX, with every
number traceable to a results file. First review and improve the code, organization,
research decision and results.

Read `CLAUDE.md` first. Its hard rules override anything here that conflicts. Keep
`docs/paper/PLAN.md` up to date as the running state (phase, decisions, open items, next
step), so that a fresh session can resume from it after `/compact` or `/clear`.

---

## Skills to use

The project skills are in `.claude/skills/`. Confirm with `/skills` that they are loaded,
and use each one in the phase named:

| Skill | Use in |
| --- | --- |
| `research-code-audit` | Phase 1 (and to re-verify fixes) |
| `paper-numbers` | Phases 4–6 (every number, table and figure) |
| `citation-verifier` | Phase 6 (refs.bib, related work, novelty search) |
| `latex-conference-paper` | Phases 6–7 (structure, build, checks) |
| `reviewer-panel` | Phase 8 |

If Anthropic's `pdf` skill is installed (document-skills plugin), use it in Phase 7 to
inspect the compiled PDF.

## What already exists (read it before changing anything)

- `README.md`, `REPORT.md` (disclosures, open items), `EXPERIMENTS.md` (lab notebook),
  `CHANGELOG.md`
- `docs/research/01_audit.md`, `02_decision_memo.md` (RQ1–RQ5, venue options),
  `04_reviewer_simulation.md` (limitations L1–L10), `05_questions_for_adviser.md`
- `docs/manuscript/00_abstract.md`, `01_statement_of_the_problem.md`, `03_methodology.md`,
  `04_results.md`, `05_discussion_limitations.md`. **There is no Chapter 2.**
- `docs/method/01–05` (AniFA study), `docs/adr/0001–0005`, `docs/data_card.md`,
  `docs/model_card.md`
- `results/main/` (reliability study) and `results/method/v1/` (AniFA study: per-fold
  predictions with class probabilities)
- `scripts/results_numbers.py`. Extend it; do not write a parallel exporter.

## Known tensions (verify each one; trust the repo over me)

1. **Two studies, two protocols.**
   - Reliability study: stratified 5-fold CV, one seed, pixel-identical deduplication,
     separate validation and calibration subsets.
   - AniFA study: group-aware (dHash) stratified 5-fold CV × 5 repeats, nested selection,
     no calibration subset.

   Their accuracies are not directly comparable (for example, HuSHeM 79.2% for fine-tuned
   MobileNetV3 vs 86.0% for AniFA).
2. **One story.** A conference paper has room for one main story. Today the repo tells two.
3. **HuSHeM cannot be certified.** SGR certifies nothing on HuSHeM, because each fold has
   only 34–35 calibration images.
4. **Temperature fitting is biased.** The temperature is fitted on the same validation split
   used for early stopping (reviewer item 1.3). On HuSHeM, pooled ECE rose from 0.068 to
   0.080 after scaling.
5. **One seed per fold** in the reliability study.
6. **Novelty is unchecked.** Scopus, IEEE Xplore and Google Scholar have not been searched.
7. **Open placeholders.** `[FILL]` and `[VERIFY]` items remain in `docs/manuscript/`. The
   model weights are not released yet (Zenodo DOI pending).

---

## Phase 0: Set up, then ask me once

1. `git switch -c paper/conference-2026` (or continue on it if it exists). Commit at the end
   of every phase as `paper(phase N): <summary>`.
2. Record the baseline by running the CI checks from `CLAUDE.md` (ruff check, ruff format
   --check, mypy, pytest with coverage). Note any failures before you change anything.
3. Check LaTeX:
   - `latexmk -v`, `pdfinfo -v`, `chktex --version`
   - `kpsewhich IEEEtran.cls llncs.cls siunitx.sty booktabs.sty cleveref.sty`

   Tell me what is missing and the `dnf` command to install it. Do not run sudo yourself.
4. Ask me these questions in **one** message (use AskUserQuestion), putting your
   recommendation first:
   - **Venue and template:**
     - (a) IEEE conference, `IEEEtran` (for example an IEEE Region 10 conference such as
       TENCON)
     - (b) Springer LNCS (for example the MICCAI UNSURE workshop; check whether it is
       double-blind)
     - (c) other
     
     Also ask for the page limit and whether references count toward it.
   - **Authors:** author order, affiliations, emails, and whether the supervisor is a
     co-author or acknowledged.
   - **Compute:** how many CPU hours I allow for new experiments. Default: ≤ 3 h in total,
     and no single run over 1 h without asking.

   If I tell you to use the defaults, use: IEEEtran conference, 6 pages plus references,
   authors in `pyproject.toml` order, supervisor in the acknowledgments, ≤ 3 h of compute.
   Write the assumptions at the top of `docs/paper/PLAN.md`.

## Phase 1: Review all the code (skill: `research-code-audit`)

**Scope:** `src/spermtriage/**` (about 5.8k lines), `scripts/`, `tests/`, `configs/`,
`.github/workflows/ci.yml`, `pyproject.toml`.

1. Fan out to parallel subagents, one per area. Each returns findings only; you
   consolidate them and remove duplicates.
   1. data, splits, integrity, download
   2. models, training, repro
   3. evaluation: calibration, selective (SGR), conformal, stats, posthoc, metrics
   4. method (AniFA: canonical, features, shape, classify, experiment, analysis)
   5. inference, app, explain (does the GUI use exactly the evaluated predictor and
      thresholds?)
   6. reporting, scripts, cli, config, tests, CI
2. Write the output to `docs/review/CODE_REVIEW.md`, in the format the skill defines. It
   must include a **verified-correct list** for every statistical procedure the paper
   relies on.
3. For each Critical or Major correctness bug: write a failing test, fix the bug, then rerun
   only the affected post-hoc stage into a **new** results version. If any reported number
   changes, log old → new in `CHANGELOG.md` and `EXPERIMENTS.md`, and flag it to me.
4. Style cleanups must not change behaviour.

## Phase 2: Better organization

**Propose before you act.** Write `docs/review/REORG_PLAN.md`: the current tree, the
proposed tree, and the reason and risk for each move. Then carry out the plan in small
commits, with the CI checks green after each one.

**Constraints:**
- The CLI commands and `scripts/run_pipeline.sh` keep working. Outputs stay at the same
  paths, unless the plan says otherwise and every reference to them is updated (README,
  REPORT, tests, provenance readers).
- Nothing under `results/runs/` or `results/method/v1/` moves.

**Candidates.** Evaluate each one, and accept or reject it with a reason:
- archive or remove `docs/legacy/` (it stays in git history)
- shared utilities between the two studies, where code is duplicated
- one `paper/` directory for the LaTeX source
- one command that rebuilds every paper artefact (`make -C paper`)
- `results/INDEX.md`, mapping every table and figure to its generator and source files
- once LaTeX becomes the source of truth, mark `docs/manuscript/` and `docs/method/` as
  superseded drafts

## Phase 3: Decide the paper (stop and wait for my approval)

Write `docs/paper/DECISION.md` (at most 2 pages).

**Options.** Cover at least these:
- **A. Reliability paper:** calibration, SGR-certified referral and conformal sets, plus
  the SMIDS duplicate and leakage finding (the current manuscript, RQ1–RQ5).
- **B. Method paper:** AniFA, a training-free representation invariant to rotation and
  reflection.
- **C. Unified paper:** AniFA as the classifier inside the certified-triage layer. AniFA's
  per-fold probabilities already exist. Check whether a valid calibration subset can be
  carved out without touching outer test folds, and estimate the CPU cost. Address the
  protocol mismatch in tension 1.
- **D.** Anything better that Phase 1 revealed.

**Scoring.** Score each option on novelty (as far as can be verified), soundness, fit to
the chosen venue and page limit, CPU cost to finish, and reviewer risk. Recommend one, and
say what goes to future work or to a second paper.

**For the recommended option, specify:**
- the final title (≤ 15 words)
- 3–4 contribution bullets
- the RQs
- the headline table and 3–4 figures
- the exact experiments still missing, with runtime estimates

**Stop here and ask me to choose.** Do not start Phase 4 until I reply.

## Phase 4: Improve the results (only what the chosen paper needs)

- **Pre-register** each new experiment in `EXPERIMENTS.md` before running it: hypothesis,
  metric, protocol, stopping rule, expected runtime.
- **Select only on inner, validation or calibration data.** Each frozen version touches the
  outer folds once.
- **Prefer post-hoc analyses of existing predictions.** Evaluate these candidates; do not
  assume them:
  - a reliability layer on AniFA
  - a temperature fitted on a split separate from early stopping, or an explicit
    quantification of the bias
  - a minimum-n curve for SGR certification (target accuracy × δ × calibration size), so
    the HuSHeM result becomes a contribution
  - extra seeds for a subset, if the budget allows
  - every compared model on the same folds, so that paired tests are valid
- **Time one fold first.** Ask me before exceeding the budget.
- **Keep failures and nulls.**

## Phase 5: Numbers, tables and figures from files (skill: `paper-numbers`)

- `scripts/results_numbers.py --latex paper/generated` writes:
  - `numbers.tex` (one macro per quoted number)
  - `tab_*.tex` (booktabs tables)
  - `MANIFEST.csv`
  - `paper/figures/*.pdf` (vector figures, Okabe–Ito palette, sized for the column width)
- Add `tests/unit/test_paper_numbers.py`, as the skill specifies: every macro is defined,
  every value matches its source, the generated files are not stale, and no result is
  hand-typed in the chapters.

## Phase 6: Write Chapters 1–5 in LaTeX (skills: `latex-conference-paper`, `citation-verifier`)

**Layout:**

```
paper/
  main.tex            # template chosen in Phase 0: title, authors, abstract, keywords,
                      # \input of the chapters, data/code availability, AI-use statement,
                      # acknowledgments, bibliography
  chapters/ch1_introduction.tex
  chapters/ch2_related_work.tex
  chapters/ch3_methodology.tex
  chapters/ch4_results_discussion.tex
  chapters/ch5_conclusion.tex
  generated/          # Phase 5 output; never edit by hand
  figures/
  refs.bib
  latexmkrc
  Makefile
```

In a conference paper, each chapter is one numbered `\section`.

**Page budget for 6 IEEE pages** (scale it to the real limit):

| Part | Pages |
| --- | --- |
| Chapter 1 | 0.75 |
| Chapter 2 | 0.6 |
| Chapter 3 | 1.6 |
| Chapter 4 | 2.2 |
| Chapter 5 | 0.35 |
| Abstract and front matter | the rest |

**Content of each chapter:**

- **Chapter 1, Introduction.**
  - Clinical context, citing WHO 2021 exactly (verify the page).
  - The problem: published work reports accuracy only, so nobody knows which predictions
    to trust.
  - The gap.
  - Contributions as bullets, each pointing to a section, table or figure.
  - RQs, if the venue style allows them.
- **Chapter 2, Related Work.**
  - (a) Deep learning for sperm morphology on HuSHeM and SMIDS, with the protocols behind
    the reported accuracies.
  - (b) Calibration and temperature scaling.
  - (c) Selective prediction and SGR.
  - (d) Conformal prediction in medical imaging.
  - (e) Invariance, canonicalization and frame averaging, if AniFA is in scope.
  - Close with how this work differs.
- **Chapter 3, Methodology.**
  - Datasets and integrity: duplicates, label conflicts, leakage simulation.
  - Protocol: folds, validation and calibration subsets, nesting.
  - Models.
  - Reliability layer: temperature scaling; SGR with its bound written out; LAC and APS
    sets with the quantile rule.
  - Statistics: bootstrap, corrected resampled t-test, Wilcoxon, McNemar, Holm.
  - Implementation and reproducibility.
- **Chapter 4, Results and Discussion.**
  - Answer the RQs in order, each with its table or figure.
  - State null results plainly.
  - Compare with published state of the art only alongside a caveat about protocols.
  - Explain why the results came out as they did.
- **Chapter 5, Conclusion.**
  - Findings, with no new numbers.
  - Condensed limitations (L1–L10).
  - Future work.

**Sources.** Use `docs/manuscript/*.md` and `docs/method/*.md`. Condense and rewrite them
for a conference reader; do not paste the Markdown.

**Writing rules** (on top of `CLAUDE.md`):
- Every number comes from a macro or a generated table.
- Every claim is cited, backed by our own results, or deleted.
- Only verified references go in `refs.bib` (`citation-verifier`). Anything unresolved
  gets `\verify{}` and is listed in READINESS.
- Use plain, precise academic English. Use past tense for what we did and present tense for
  what results show.
- Define "refer to expert", "coverage", "selective accuracy" and "set size" once, and use
  them consistently.

**Drafting order:** Chapter 3 → 4 → 2 → 1 → 5, then the abstract last. Commit after each
chapter.

## Phase 7: Build and check (skill: `latex-conference-paper`)

`make -C paper check` must pass:
- 0 errors
- 0 undefined references or citations
- no overfull hbox over 1 pt
- within the page limit
- all fonts embedded and no Type 3 fonts
- no `\verify` left in the submission build

Render every page to PNG and look at each one. If the venue is double-blind, anonymize the
paper: no names, a placeholder for the repository link, empty PDF metadata, and
self-citations in the third person.

## Phase 8: Independent review and revision (skill: `reviewer-panel`)

Run the reviewers as fresh subagents that see only the paper and `results/`, never the
drafting history. Revise, rebuild, re-check, and write `docs/paper/REVIEW_RESPONSE.md`.

---

## Deliverables

1. `docs/review/CODE_REVIEW.md` and `docs/review/REORG_PLAN.md`
2. `docs/paper/DECISION.md`, `docs/paper/PLAN.md`, `docs/paper/NOVELTY_SEARCH.md` and
   `docs/paper/REVIEW_RESPONSE.md`
3. `paper/`, which compiles with `make -C paper`, and `paper/main.pdf`
4. `docs/paper/READINESS.md`, a submission checklist:
   - every remaining `\verify` or `[FILL]`, with who must resolve it (me, my adviser, the
     ethics office)
   - Scopus and IEEE Xplore query strings for me to run by hand
   - the venue's policy on disclosing AI use
   - the steps for releasing the weights and getting a Zenodo DOI
5. A short final message to me:
   - what changed in the code
   - which numbers changed (old → new)
   - the decision taken
   - the page count
   - the top open items

## Working style

- Use plan mode for Phases 0–3. Keep updates short and prefer tables to narration.
- If something I wrote here is wrong about the repo, tell me and follow the evidence.
- Ask before anything irreversible or expensive: deleting tracked files, long runs,
  changing the evaluation protocol, or changing a number already reported.
