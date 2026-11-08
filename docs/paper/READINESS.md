# Submission readiness: paper D

State on 2026-11-08 (branch `paper/conference-2026`). The paper has **not been compiled
yet**: LaTeX is not installed on this machine (`docs/paper/PLAN.md`). Phases 7 (build and
check) and 8 (independent review) are still to run.

## 1. Blockers

| # | Item | Who | How |
| --- | --- | --- | --- |
| 1 | Install LaTeX, then `make -C paper check` | Arjay | `sudo dnf install texlive-scheme-medium latexmk texlive-chktex texlive-cm-super` (if IEEEtran.cls is missing: `texlive-scheme-full`); then resume Phase 7 |
| 2 | Adviser sign-off on paper D (decision 3 of `docs/method/14`) | Adviser (Regine Criseno) | `docs/paper/DECISION.md` |
| 3 | Human novelty search in Scopus, IEEE Xplore and Google Scholar | Arjay | Query strings in `docs/paper/NOVELTY_SEARCH.md`; record the hits there. Keep "to our knowledge" until done |
| 4 | Choose the venue, and confirm its page limit, whether it is double-blind, and its AI-use policy | Arjay + adviser | If it is double-blind: anonymize (no names, repository link withheld, empty PDF metadata, self-citations in the third person) |

## 2. Open `\verify` markers (the `make submission` build fails while any remain)

| Location | Marker | Who resolves |
| --- | --- | --- |
| `paper/main.tex` author block | author e-mail addresses | Arjay |
| `paper/main.tex` Data and Code Availability | public repository URL | Arjay (decide what is public; see section 4) |
| `paper/main.tex` Data and Code Availability | Zenodo DOI for the weights | Arjay (section 4) |
| `paper/main.tex` Use of AI Tools | wording against the venue's AI-use policy | Arjay, once the venue is chosen |
| `paper/chapters/ch4_results_discussion.tex` Table II caption | Ilhan & Serbes published 92.13 / 90.87 against their own table (now second-hand, via Aktas et al. Table 7) | Arjay or agent with access to the BSPC paper |

## 3. Citations

All 29 entries in `paper/refs.bib` were fetched from doi.org, Crossref, DataCite, OpenAlex,
PMLR or NeurIPS pages on 2026-11-08 (`paper/CITATION_LOG.csv`). Entries to strengthen
before submission:

- `ilhan2022sperm`: published accuracies verified second-hand (the `\verify` above).
- `lu2022fair`: the subgroup-coverage claim is supported by the title only; read its
  subgroup section.
- `who2021laboratory`: cited for scope only; no page number is quoted. If a reviewer asks
  for a specific criterion, add the page from the manual itself.
- `holm1979simple`: no DOI (the one OpenAlex lists does not resolve); this is normal for
  this journal issue.

## 4. Weights and Zenodo DOI

1. Decide which weights back the paper. The certified system T\* has GPU-trained members
   (Kılıç and Ilhan & Serbes re-implementations, per fold, Session E); per
   `docs/method/14`, N2's fold weights were not kept. Check which T\* member weights exist
   (`results/method/x95b-smidsB/smids/_parts/` holds predictions, not weights).
2. Package them with `models/registry.yaml`-style metadata: SHA-256 per file, fold, code
   commit, training config and licence.
3. Create a Zenodo upload (draft), attach the archive and README, choose a licence that is
   compatible with both datasets' licences (SMIDS: CC BY 4.0; HuSHeM: check its Mendeley
   page), and reserve the DOI.
4. Put the DOI in `paper/main.tex` and `CITATION.cff`, and link the Zenodo record from the
   README.
5. The desktop app ships MobileNetV3 weights (`models/registry.yaml`), not T\*. The paper
   says so; keep that sentence unless T\* is ported.

## 5. Venue AI-use policy

To fill in once the venue is chosen, from the conference's call for papers and the
publisher's author guidelines (not checked yet; no policy is quoted here). The current text
discloses that an AI assistant reviewed code, wrote analysis scripts and drafted text, and
that the authors checked everything.

## 6. Checks already passing

- `tests/unit/test_paper_numbers.py`: every number is generated (`paper/generated/`), fresh,
  traced to a source hash in `MANIFEST.csv`, and no result is hand-typed in the chapters.
- Every `\cite` key exists in `refs.bib`, and every entry is cited.
- Claim discipline: no "outperforms" or "better" without a Holm-significant test; the
  comparison with the best member is labelled exploratory; "to our knowledge" for novelty;
  "research decision support, not a diagnostic device".
