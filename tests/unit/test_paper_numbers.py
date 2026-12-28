"""Paper numbers come from files (skill ``paper-numbers``; CLAUDE.md rule 2).

1. Formatting rules (round once, p-values, counts, NaN).
2. Fresh: a re-render equals the committed ``paper/generated/``.
3. Correct: every MANIFEST row matches its source's current SHA-256 and re-formatted value,
   and anchor values equal the numbers already reported in docs/method/13-14.
4. Defined: every macro the paper uses is defined in numbers.tex or is a known command.
5. No hand-typed results in ``paper/chapters/*.tex`` (allowlist with reasons).
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

from spermtriage.config import project_root
from spermtriage.reporting import numbers as nb

PAPER = project_root() / "paper"
GEN = PAPER / "generated"


# ------------------------------------------------------------------------------ 1
@pytest.mark.parametrize(
    ("value", "kind", "text"),
    [
        (0.81688, "pct1", "81.7"),
        (29.3864, "pct", "29.4"),
        (-40.385, "pct", "\\ensuremath{-}40.4"),
        (2947, "int", "2{,}947"),
        (0.0329088, "p", "\\ensuremath{p = 0.033}"),
        (0.18426, "p", "\\ensuremath{p = 0.18}"),
        (3.3e-6, "p", "\\ensuremath{p < 0.001}"),
        (0.41446, "dec2", "0.41"),
        (96.77, "asis", "96.77"),
    ],
)
def test_format(value: float, kind: str, text: str) -> None:
    assert nb.fmt(value, kind) == text


def test_format_refuses_nan_and_non_integers() -> None:
    with pytest.raises(ValueError):
        nb.fmt(math.nan, "pct")
    with pytest.raises(ValueError):
        nb.fmt(2.5, "int")
    with pytest.raises(ValueError):
        nb.fmt(1.5, "p")


# ------------------------------------------------------------------------------ 2
def test_generated_files_are_fresh() -> None:
    assert nb.check(GEN) == [], "run: python scripts/results_numbers.py --latex paper/generated"


# ------------------------------------------------------------------------------ 3
def test_manifest_matches_sources() -> None:
    reg = {n.macro: n for n in nb.registry()}
    with open(GEN / "MANIFEST.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["macro"] for r in rows} == set(reg)
    for r in rows:
        n = reg[r["macro"]]
        assert r["source"] == n.source
        assert r["source_sha256"] == nb.sha256(n.source), f"{n.source} changed"
        assert r["value"] == nb.fmt(n.value(), n.kind)


ANCHORS = {  # values already reported in docs/method/13-14 and README (rounded as quoted)
    "CertTstarLttCovMean": "81.7",
    "CertTstarLttFoldsEmpty": "0",
    "CertAnifaLttCovMean": "52.3",
    "CertPrimaryP": "\\ensuremath{p = 0.033}",
    "CertTstarLttAccPooled": "96.5",
    "CertAbnormalAccMean": "94.2",
    "CertAbnormalAsNormal": "110",
    "CertWorstFoldErrors": "26",
    "MinnLtt": "59",
    "MinnSgrThirtyFive": "94",
    "DataSmidsKept": "2{,}947",
    "LeakSmidsMeanPerFold": "15.7",
    "HushemSstarAcc": "94.0",
    "ExpIlhanCov": "80.1",
}


@pytest.mark.parametrize(("macro", "text"), sorted(ANCHORS.items()))
def test_anchor_values(macro: str, text: str) -> None:
    reg = {n.macro: n for n in nb.registry()}
    assert reg[macro].text() == text


# ------------------------------------------------------------------------------ 4, 5
def _tex_files() -> list[Path]:
    return sorted([*PAPER.glob("main.tex"), *PAPER.glob("chapters/*.tex")])


def _strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


KNOWN_PREFIXES = (
    "Cert",
    "Proto",
    "Data",
    "Leak",
    "NearDup",
    "Pub",
    "Rep",
    "Sens",
    "Exp",
    "Minn",
    "Hushem",
)


def test_every_result_macro_is_defined() -> None:
    files = _tex_files()
    if not files:
        pytest.skip("paper/ has no LaTeX sources yet")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (GEN / "numbers.tex").read_text()))
    used = set()
    for f in files:
        used |= set(re.findall(r"\\([A-Z][A-Za-z]+)", _strip_comments(f.read_text())))
    missing = {m for m in used if m.startswith(KNOWN_PREFIXES) and m not in defined}
    assert not missing, f"undefined result macros: {sorted(missing)}"


HAND_TYPED = [
    re.compile(r"\d(?:\.\d+)?\s*\\%"),  # 12.3\%
    re.compile(r"\d\s*(?:\\pm|±)|(?:\\pm|±)\s*\d"),  # 1.2 \pm 0.3
    re.compile(r"\bp\s*[=<>]\s*\d"),  # p = 0.03
    re.compile(r"accuracy[^.;]{0,15}?\b\d+\.\d"),  # accuracy of 91.2
]


def _allowlist() -> list[str]:
    path = GEN / "ALLOWLIST.txt"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            pattern, _, reason = line.partition("\t")
            assert reason.strip(), f"allowlist entry without a reason: {line!r}"
            out.append(pattern)
    return out


def test_no_hand_typed_results_in_chapters() -> None:
    files = sorted(PAPER.glob("chapters/*.tex"))
    if not files:
        pytest.skip("paper/chapters does not exist yet")
    allowed = _allowlist()
    bad = []
    for f in files:
        for i, line in enumerate(_strip_comments(f.read_text()).splitlines(), 1):
            clean = re.sub(r"\\(?:cite|ref|Cref|cref|label|eqref)\{[^}]*\}", "", line)
            if any(a in clean for a in allowed):
                continue
            if any(p.search(clean) for p in HAND_TYPED):
                bad.append(f"{f.name}:{i}: {line.strip()}")
            if re.search(r"\\begin\{tabular\}", clean):
                bad.append(f"{f.name}:{i}: tabular in a chapter (use paper/generated/tab_*.tex)")
    assert not bad, "hand-typed results:\n" + "\n".join(bad)


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("T* auto-classified 81.7\\% of images.", True),
        ("accuracy of 91.2 on SMIDS", True),
        ("a difference of $3.5 \\pm 1.2$ points", True),
        ("the primary test gave p = 0.03", True),
        ("T* auto-classified \\CertTstarLttCovMean\\% of images.", False),
        ("Ilhan and Serbes~\\cite{ilhan2022} in 2022 used 5 folds.", False),
    ],
)
def test_hand_typed_detector(line: str, flagged: bool) -> None:
    assert any(p.search(line) for p in HAND_TYPED) is flagged


def test_figures_are_fresh(tmp_path: Path) -> None:
    from spermtriage.reporting.paper_figures import make_paper_figures

    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    built1 = make_paper_figures(run1)
    built2 = make_paper_figures(run2)
    assert [p.name for p in built1] == [p.name for p in built2]
    for p1, p2 in zip(built1, built2, strict=True):
        b1 = p1.read_bytes()
        assert b1.startswith(b"%PDF-") and b1.rstrip().endswith(b"%%EOF")
        assert len(b1) > 5_000, f"unexpectedly small figure {p1.name}"
        # Same-environment builds must be byte-identical (no timestamp/rcParams drift).
        assert b1 == p2.read_bytes(), f"non-deterministic figure build {p1.name}"
        committed = PAPER / "figures" / p1.name
        assert committed.exists(), f"missing {committed}"
        cb = committed.read_bytes()
        assert cb.startswith(b"%PDF-") and cb.rstrip().endswith(b"%%EOF")
        # Allow minor cross-OS/matplotlib-patch zlib stream differences (within 35%).
        assert abs(len(cb) - len(b1)) / max(len(b1), 1) < 0.35, f"stale figure {p1.name}"
