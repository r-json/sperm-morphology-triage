# Submission readiness: Paper D & Journal Conversion

Updated: 2026-12-28. Conference paper (`paper/main.tex`, IEEEtran) compiles cleanly
(`make -C paper check`: 0 undefined refs, 0 overfull boxes, embedded fonts, 6-page body).
Supplementary material (`paper/supplementary.pdf`), Beamer presentation (`presentation/slides.pdf`),
graphical abstract (`presentation/graphical_abstract.pdf`), master experiment registry
(`docs/experiments/INDEX.md`), web demo (`demo/app.py`), and hardened desktop app are all built
and freshness-checked from `results/**`.

Primary journal target selected: **Computer Methods and Programs in Biomedicine (CMPB, Elsevier,
Hybrid $0 Subscription route)**, with **Biomedical Signal Processing and Control (BSPC, Elsevier)**
as Backup #1 and **Philippine Journal of Science (PJS, DOST-STII, Diamond OA)** as Backup #2
(`docs/paper/venues/RECOMMENDATION.md`). The expanded full-length journal manuscript lives on
branch `paper/journal-cmpb`.

## 1. Remaining human / external blockers

| # | Item | Who | Status / How |
| --- | --- | --- | --- |
| 1 | Zenodo DOI activation | Arjay | Enable `r-json/sperm-morphology-triage` on zenodo.org, upload `x95b_session_e.zip` (370 MB) + `sperm-triage-weights-2026-10-12.tar.gz` (190 MB) to draft/release `v1.0.0-paper`, and replace `[VERIFY: DOI after Zenodo release]` in `CITATION.cff`, `README.md`, `models/release_manifest.json`, and `paper/main.tex` |
| 2 | Adviser sign-off on Paper D & CMPB target | Adviser (Regine Criseno) | `docs/paper/DECISION.md` & `docs/paper/venues/RECOMMENDATION.md` |
| 3 | Human novelty search in Scopus, IEEE Xplore, and Google Scholar | Arjay | Query strings in `docs/paper/NOVELTY_SEARCH.md`; keep "to our knowledge" until completed |
| 4 | Confirm live CMPB Editorial Manager portal details | Arjay | Confirm `[VERIFY]` items in `docs/paper/venues/cmpb.md`: single- vs double-anonymized review, abstract word cap, and latest Elsevier AI-use phrasing |

## 2. Open `\verify` / `[VERIFY]` markers (hard error under `make submission`)

| Location | Marker | Who resolves |
| --- | --- | --- |
| `paper/main.tex` author block | author e-mail addresses | Arjay |
| `paper/main.tex` Data and Code Availability | Zenodo DOI for weights & Session E archive | Arjay (after Zenodo activation) |
| `paper/main.tex` Use of AI Tools | final wording checked against live CMPB Editorial Manager portal | Arjay |
| `paper/chapters/ch4_results_discussion.tex` Table I caption | Ilhan & Serbes published 92.13 / 90.87 verified against original BSPC paper (currently via Aktas et al. Table 7) | Arjay (with full-text BSPC access) |
| `docs/paper/venues/*.md` | exact live portal word/page caps and single- vs double-blind confirmation | Arjay before portal upload |

## 3. Citations to strengthen before submission

All 32 entries in `paper/refs.bib` were verified against doi.org, Crossref, DataCite, OpenAlex,
PMLR, or NeurIPS (`paper/CITATION_LOG.csv`). Remaining items to tighten:

- `ilhan2022sperm`: published accuracies verified second-hand (see Table I `\verify`).
- `lu2022fair`: verify exact subgroup-coverage claim in the paper's subgroup section.
- `who2021laboratory`: locate exact manual section/page for the 200-cell normal-forms count.
- `angelopoulos2022conformalrisk`: verify final published venue (ICLR 2024) vs arXiv preprint.

## 4. Weights & archival inventory (resolved)

- **Paper D fused classifier `T*`:** individual GPU member `.pt` weights from Kaggle Session E
  were **not** retained (`~/Downloads/x95b_session_e.zip` contains 96 files of per-image view
  predictions, 390 MB, zero `.pt` files). Every Paper D certificate refits on CPU from
  `results/paper-v1/smidsB_member_probs.csv.gz` (committed in git) and `x95b_session_e.zip`
  (to be attached to Zenodo / Release `v1.0.0-paper`), and models can be retrained with
  `notebooks/kaggle_95b_session_e.ipynb`.
- **Desktop & web demo weights:** 2 registered fold-0 MobileNetV3-Large checkpoints plus all
  10 main-study MobileNetV3 fold weights (`sperm-triage-weights-2026-10-12.tar.gz`) are hashed
  in `models/release_manifest.json` and fetched/verified via `spermtriage fetch-weights`. Both
  UIs explicitly label these as the CPU MobileNetV3 fold-0 prototype, distinct from `T*`.

## 5. Checks passing automatically in CI

- `ruff check`, `ruff format --check`, `mypy`, `pytest --cov --cov-fail-under=80`
- `tests/unit/test_paper_numbers.py`: 189 macros fresh, SHA-256-matched to `MANIFEST.csv`, zero
  hand-typed results in chapters, deterministic vector figures
- `tests/unit/test_docs_freshness.py`: `README.md`, `REPRODUCE.md`, `docs/results/index.md`,
  and `docs/experiments/INDEX.md` never drift from `results/**`
- `tests/gui/test_gui.py` (offscreen PySide6) and `tests/unit/test_demo.py` (Gradio wrapper)
- `make -C paper check`, `make supplementary`, `make slides`, and `lychee` local link check

## 6. Remaining author-owned items from `docs/paper/REVIEW_RESPONSE.md`

- Licence holder in `LICENSE` is a project name rather than the authors/university (R2-W12).
- Dataset labelling protocol details (annotator count, inter-observer agreement, staining and
  acquisition hardware) verified directly from Shaker et al. (2017) and Ilhan et al. (2020)
  (R3-W3, R3-W5).
- Training metadata beyond Sec. III-C (optimiser, learning rate, augmentation, GPU type, library
  versions) is recorded in `results/method/x95b-smidsB/smids/*__meta.json` (linked in `REPRODUCE.md`).
