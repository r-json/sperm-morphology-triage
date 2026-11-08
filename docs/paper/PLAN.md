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
| 1 Code review | next |
| 2 Reorganization | - |
| 3 Decision (stop for user) | - |
| 4 Results | - |
| 5 Numbers | - |
| 6 Chapters | - |
| 7 Build and check | blocked on LaTeX install |
| 8 Review | - |

## Open items

- LaTeX install (user).
- Author emails (user).
- Pending adviser sign-off on the four x95b decisions (`docs/method/14` section 4).

## Next step

Phase 1: research-code-audit with parallel subagents over the six areas, scoped to the
current tree (including the x92/x95/x95b modules in `src/spermtriage/method/`).
