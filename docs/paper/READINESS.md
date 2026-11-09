# Submission readiness: paper D

State on 2026-11-10 (branch `paper/conference-2026`). The paper compiles with IEEEtran:
`make -C paper check` passes (0 undefined references, 0 overfull boxes, fonts embedded, no
Type 3); 7 pages, body on pages 1-6, references from page 6. The reviewer panel (Phase 8)
ran: R1 3/5, R2 3/5, R3 2/5 on the first draft; area chair R4 weak accept (4/5) on the
revision (`docs/paper/REVIEW_RESPONSE.md`, `docs/paper/reviews/`). `make submission` fails
until the markers in section 2 are resolved.

## 1. Blockers

| # | Item | Who | How |
| --- | --- | --- | --- |
| 1 | Public release: repository URL, a Zenodo snapshot of the code at the pre-registration commit 571fb52 (time-stamps it independently), the `_parts/*.npz` member archive (373 MB; the P1-P3 subsampling scripts need it) and the weights | Arjay | Section 4; reviewers R1-W16, R2-W1/W2/W8 |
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
| `paper/chapters/ch4_results_discussion.tex` Table I caption | Ilhan & Serbes published 92.13 / 90.87 against their own table (now second-hand, via Aktas et al. Table 7) | Arjay or agent with access to the BSPC paper |

## 3. Citations

All 32 entries in `paper/refs.bib` were fetched from doi.org, Crossref, DataCite, OpenAlex,
PMLR or NeurIPS pages on 2026-11-08 and 2026-11-10 (`paper/CITATION_LOG.csv`). Entries to strengthen
before submission:

- `ilhan2022sperm`: published accuracies verified second-hand (the `\verify` above).
- `lu2022fair`: the subgroup-coverage claim is supported by the title only; read its
  subgroup section.
- `who2021laboratory`: cited for scope only; no page number is quoted. If a reviewer asks
  for a specific criterion, add the page from the manual itself.
- `who2021laboratory`, second claim (Sec. I, added 2026-11-10): "a laboratory reports the
  share of normal forms in a sample, counted over many cells". Standard practice, but the
  section of the manual has not been located; add it (`CITATION_LOG.csv`, verified = N).
- `angelopoulos2022conformalrisk`: cited as the arXiv preprint; a later venue was not
  checked.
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

## 7. Reviewer items left to the authors (from `docs/paper/REVIEW_RESPONSE.md`)

- Licence holder in `LICENSE` is a project name, not the authors or the university (R2-W12).
- The desktop app labels its MobileNetV3 threshold `certified: true` (`models/registry.yaml`);
  relabel it with protocol, fold and n_cal in the app and README (R2-W11, R3-W7).
- Labelling protocol of the datasets (criteria, number of annotators, agreement), and stain
  and acquisition details, from the dataset papers (R3-W3, R3-W5).
- Training details beyond the macros in Sec. III-C (optimiser, learning rate, augmentation,
  GPU type, framework versions): they are in `results/method/x95b-smidsB/smids/*__meta.json`;
  point to them from the README (R2-W7, R4-8).

