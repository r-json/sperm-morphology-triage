# Paper workflow: running state

Resume a fresh session with: "Resume PAPER_PROMPT.md from docs/paper/PLAN.md."
`PAPER_PROMPT.md` (repo root, untracked) and the rules appended to `CLAUDE.md` (gitignored)
came from the paper kit (`~/Downloads/paper-kit`). The five skills are in `.claude/skills/`.

## Assumptions (Phase 0, answered 2026-11-08)

| Item | Decision |
| --- | --- |
| Venue and template | IEEE conference, `IEEEtran` (`\documentclass[conference]{IEEEtran}`), e.g. an IEEE Region 10 conference |
| Page limit | 6 pages of body; references do not count (`PAGE_LIMIT_BODY=6`, check the reference start page by hand) |
| Authors | Arjay N. Rosel, Lawrence Ivan P. Agarin, Aaliyah Reign T. Sanchez (PUP College of Computer and Information Sciences). Emails not given: `\verify{}` |
| Supervisor | Regine Criseno, in the Acknowledgment (not a co-author) |
| Compute | At most 8 CPU hours in total for new experiments; no single run over 1 h without asking; time one fold first; `systemd-inhibit` for long runs |
| Blind review | Not assumed double-blind (IEEE conference); re-check against the chosen venue's call |

## Where the kit disagrees with the repo (repo wins)

1. The kit assumed no `CLAUDE.md` or `.claude/` existed. Both existed and are gitignored.
   The kit's rules were appended to the existing `CLAUDE.md`; nothing was overwritten.
2. The kit describes `master`. The paper branch was cut from `exp/95-push`, which is 75
   commits ahead of `master` (rounds x92, x95, x95b: `docs/method/06`-`14`,
   `results/method/` beyond v1). The kit's "known tensions" do not cover these rounds.
3. The x95b round already holds a confirmed SMIDS certified-triage result (Learn-then-Test,
   system T\*, 81.7% accepted at the 95% target, all 15 folds certified;
   `docs/method/13_results_95b.md`, `14_adviser_update_95b.md`). Its four adviser
   decisions are still pending sign-off. Phase 3 must treat it as an option.
4. `docs/method/14` states that the 95% target appears only in method notes, never in
   manuscript text. Decide in Phase 3 whether the paper keeps that convention.
5. Some x95b results came from GPU runs (`gpu_baseline_predictions/`); the kit assumes
   CPU only. New experiments here stay on CPU.

## Baseline (Phase 0, before any change; commit 5f5a351)

| Check | Result |
| --- | --- |
| `ruff check src tests scripts` | pass |
| `ruff format --check src tests scripts` | pass (98 files) |
| `mypy` | pass (60 source files) |
| `pytest --cov --cov-fail-under=80` | 116 passed, 2 warnings, coverage 83.78%, 8 min 33 s |
| Python | 3.14.8 (`.venv`) |

LaTeX toolchain: **not installed** (`latexmk`, `pdflatex`, `bibtex`, `chktex`, IEEEtran.cls,
llncs.cls, siunitx, booktabs, cleveref all missing; poppler `pdfinfo`/`pdffonts`/`pdftoppm`
present). To install (user runs this; no sudo from the agent):

```bash
sudo dnf install texlive-scheme-medium latexmk texlive-chktex texlive-cm-super
# if IEEEtran.cls or another class is still missing:
sudo dnf install texlive-ieeetran   # or texlive-scheme-full
```

## Phase status

| Phase | Status |
| --- | --- |
| 0 Set up | done |
| 1 Code review | done (`docs/review/CODE_REVIEW.md`; fixes in 6ad6a81) |
| 2 Reorganization | done (`docs/review/REORG_PLAN.md`, `results/INDEX.md`) |
| 3 Decision (stop for user) | **D chosen** 2026-11-08 (`docs/paper/DECISION.md`); adviser sign-off pending |
| 4 Results | done: P1-P5 post-hoc (`results/paper-v1/`, EXPERIMENTS.md); 81 s of CPU, no training |
| 5 Numbers | done: `paper/generated/` (registry in `reporting/numbers.py`), 3 vector figures, `tests/unit/test_paper_numbers.py` |
| 6 Chapters | done: `paper/` (5 chapters, abstract, 29 verified references, novelty search) |
| 7 Build and check | done 2026-11-09: IEEEtran build, `make -C paper check` passes (0 undefined refs, 0 overfull boxes, all fonts embedded, no Type 3); 6 pages in total, references start on page 5 (body limit 6); every page rendered and inspected; `make submission` refuses while 5 `\verify` markers remain |
| 8 Review | done 2026-11-10: R1 3/5, R2 3/5, R3 2/5 on the draft; P6-P9 post-hoc (16 s); revision; R4 weak accept (4/5, 0 fatal, 3 major: 2 fixed in text, 1 author-supplied); R4 round 2 on the final version: **accept** conditional on placeholders, 0 fatal / 0 major (`docs/paper/reviews/`, `REVIEW_RESPONSE.md`) |

## Open items

- Author emails (user).
- Pending adviser sign-off on the four x95b decisions (`docs/method/14` section 4).

## Carried from Phase 1 into Phases 3-5 (depending on the chosen paper)

| ID | Item | Where it lands |
| --- | --- | --- |
| C1 | TS result: cite the paired t on the mean; state that TS raised per-image NLL on most SMIDS FT images | Ch. 4 RQ2 |
| C2 | SGR coverage with both denominators (5 folds / certified folds) | Ch. 4, abstract |
| C3 | "free of pixel-identical duplicates", near-duplicate count and re-scored sensitivity (post-hoc, no training) | Ch. 3, 4; Phase 4 |
| M1 | One corrected-t convention for the whole paper; report the other as sensitivity (x95b primary p 0.033 -> 0.054) | DECISION.md |
| M2 | T fitted on the early-stopping split: sensitivity row (T on calib / cross-fitted) | Phase 4 |
| M3, M4 | AniFA v1 unpurged; canonicalization vs shape attribution (paired test on existing predictions) | Only if AniFA is in scope |
| M5 | HuSHeM cross-fitted SGR is descriptive only | Ch. 4 |
| M6 | Released app ships MobileNetV3 fold 0 + SGR, not T*/LTT | Data and code availability |
| m1, m2 | x95b grid conditional; delta split over forms (14/15 folds) | Ch. 4 |
| m3 | Emit the x95b CIs from code | Phase 5 |

## Phase 4 outcomes that shape the text

- The primary T\* vs AniFA p (0.033) rests on the pre-registered ratio 1/4; it is 0.054-0.056 under the
  fit-set ratios, and the grid start can reverse its direction. Lead with the certificate itself
  (81.7%, 15/15 folds; 75.4%, 14/15 at delta/2), not with the comparison.
- HuSHeM: certification needs >= 59 error-free accepted images; folds have 24-26; subsampled SMIDS
  calibration certifies nothing at <= 100 images, so HuSHeM's 0% is structural.
- T\* vs its best member: +1.6 pt, p = 0.42 (exploratory). No fusion-advantage claim.

## Deviations from the kit

- No pipeline diagram (DECISION listed 4 figures): 3 data figures only, to save space;
  the protocol is described in Ch. 3. Add a TikZ figure if the build leaves room.
- MANIFEST.csv pins sources by SHA-256 instead of a git commit, so the output is
  byte-deterministic.
- Chapters were drafted in one sitting (3 -> 4 -> 2 -> 1 -> 5) and committed together.

## Phase 7 notes

- Fixes from the real build: Clopper-Pearson bib entry was in capitals (casing only);
  title broken by hand into three balanced lines; `scripts/check_paper.sh` missed the
  references page (pdftotext prints `R EFERENCES`, and `grep -q` under `pipefail` failed
  the pipeline on SIGPIPE).
- Harmless warning: Fedora's `array` package requests LaTeX release 2026/06/01, the kernel
  is 2025-11-01. Output unaffected.
- About one page of body space is unused (pipeline diagram could go there).

## Phase 8 notes

- Two factual errors in the draft, found by two reviewers independently and confirmed in
  the files: HuSHeM's certificates use the 15% early-stopping split (approximate), not a 25%
  split; T\* contains Ilhan-plain, so Ilhan-8 is not "its best member". Both corrected.
- No reported number changed. New numbers come from P6-P9 (`results/paper-v1/paper_d_revision.json`)
  and existing files, all as macros.
- The PDF is 7 pages: body on pages 1-6, references from page 6 to 7.

## Literature refresh (2026-12-29, branch `paper/literature-refresh`)

- Three 2026 works changed the positioning: Zayman & İnceoğlu's conformal experiment, Neuro-CASA,
  and Priye et al. on certificate availability. Chapters 1, 2 and 5 now claim less.
- Two descriptions were corrected: HuSHeM labels are a three-specialist consensus, and our SMIDS
  re-implementation of Ilhan & Serbes adds a HuSHeM stage that the published value does not have.
- No experiment was run and no result changed.

## Next step

Authors: resolve `docs/paper/READINESS.md` (release and URL, DOI, e-mails, AI-use wording,
Ilhan & Serbes values, adviser sign-off, human novelty search, venue). Then `make -C paper
submission`.
