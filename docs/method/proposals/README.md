# Proposed documentation edits (not applied)

| File | Status |
| --- | --- |
| `results_92.diff` | **New (2026-10-12).** Factual updates from the 92% push to `README.md` and `docs/method/04_results.md`: SMIDS Ilhan & Serbes (90.5 ± 1.0%, no longer "pending"), the replication table, the SMIDS success criterion, and a short summary of the pre-registered fusion results with a pointer to `09_results_92.md`. It touches none of the regions changed by the held diff. Both diffs apply alone and in either order (checked). Apply with `git apply docs/method/proposals/results_92.diff`. |
| `classcond_preregistration_DRAFT.md` | **Not in the repository, and unregistered.** Moved on 2026-10-16 to `~/Documents/sperm-triage-drafts/` on the researcher's laptop, so that it cannot be committed by accident. It is a draft class-conditional SMIDS certificate on repeats 3-4 of `smids/seeds20251030-34`; nothing has been run from it. It would become a pre-registration only if committed, with one variant chosen, before any computation on those folds. The researcher's suggested default is not to run it (`14_adviser_update_95b.md` §4). |
| `held_for_adviser_review.diff` | **Held for adviser review**, not edited since 2026-10-09. It contains: AniFA's contribution / remaining-case rewrite (`04_results.md` §9, README); the fusion claim; the `03_method_section.md` contribution statement; and the 95-push follow-up note and §10 summary. Apply with `git apply docs/method/proposals/held_for_adviser_review.diff`. |

## Statements in the held diff that the 92% push has overtaken

These are listed here only; the held diff has not been changed. They are to be revised
together.

| Held diff says | Now known (`09_results_92.md`) |
| --- | --- |
| README: fusion "reaches 92.2% (HuSHeM) and 90.7% (SMIDS). Fresh-seed confirmation is pending." | **Confirmed below 92%:** HuSHeM 91.5% on fresh seeds (set A); SMIDS 91.2% (three members, held-out repeats 2-5). `results_92.diff` adds a factual fusion bullet, so this one would duplicate it |
| README: AniFA's errors "complement the CNNs" | The pre-registered test of whether AniFA adds to the two CNNs is not significant on either dataset: HuSHeM +3.4 pts, Holm p = 0.12; SMIDS +0.4 pts, Holm p = 0.27 |
| `04_results.md` §9: adding AniFA raises HuSHeM "from 89.4% to 92.2% (… confirmation pending)" | On set A: 88.1% → 91.5% (H_A not significant). On AniFA's own partition: 89.9% → 91.4% |
| `04_results.md` §9: "Kılıç full is level on SMIDS (79% vs 77%)" coverage | Ilhan & Serbes now covers 87% of SMIDS at 95% pooled accuracy, against AniFA's 77% |
| `03_method_section.md`: fine-tuned pipelines listed without SMIDS Ilhan & Serbes | Ilhan & Serbes reached 90.5% on SMIDS: 2.5 pts above AniFA, Holm p = 0.003 |
| `04_results.md` §9: fine-tuning on canonical views "still pending" | Unchanged: still not run |

Earlier proposals were superseded and deleted on 2026-10-09; they remain in git history.
Their factual parts were applied:

* Kılıç published vs replicated numbers;
* "CPU re-implementations" wording;
* GPU baselines run;
* success criteria;
* risk R5.
