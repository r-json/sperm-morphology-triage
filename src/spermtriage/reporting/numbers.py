"""Every number quoted in the paper, generated from results files (skill ``paper-numbers``).

A declarative registry maps each LaTeX macro to one source file, a selector, a transform and
a precision. :func:`export` writes ``numbers.tex`` (one ``\\newcommand`` per number),
``tab_*.tex`` (booktabs tabular bodies) and ``MANIFEST.csv``; :func:`check` regenerates in
memory and reports drift. Rounding happens here and only here.

MANIFEST pins each source by SHA-256 instead of a git commit, so the output is
byte-deterministic and becomes stale exactly when a source's content changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spermtriage.config import project_root

X95B = "results/method/x95b"
PV1 = "results/paper-v1"
CONF = f"{X95B}/smidsB_confirmatory.json"
SETB = f"{X95B}/setB_confirmatory.json"
POST = f"{PV1}/paper_d_posthoc.json"
SCORES = f"{PV1}/smidsB_test_scores.csv.gz"
BASE = "results/method/x92/report/baselines_vs_anifa.csv"
PUB = "configs/published_results.yaml"
MAN_SMIDS = "data/manifests/smids_manifest.csv"
MAN_HUSHEM = "data/manifests/hushem_manifest.csv"
LEAK = "results/main/leakage_simulation.csv"
PAIRS = "results/method/x95/{}/near_duplicate_pairs.csv"
SELECTIVE = "src/spermtriage/evaluation/selective.py"
SCREEN = "src/spermtriage/method/screen95b.py"
CLASSES_SMIDS = ("Normal", "Abnormal", "NonSperm")
CLASSCOND = f"{X95B}/classcond/classcond_summary.json"
CC_UNION = "class-conditional LTT, δ/3 per class (union bound)"
HELDOUT = "src/spermtriage/method/heldout95b.py"
REV = f"{PV1}/paper_d_revision.json"
ANALYTIC = f"{PV1}/p1_min_n_analytic.csv"
MEMBERS = f"{X95B}/smidsB_members.csv"
TRAIN_META = "results/method/x95b-smidsB/smids/kilic_full__meta.json"


# --------------------------------------------------------------------------- formatting
def _num(v: float, decimals: int) -> str:
    s = f"{abs(v):,.{decimals}f}".replace(",", "{,}")
    return ("\\ensuremath{-}" if v < 0 and float(s.replace("{,}", "")) != 0 else "") + s


def fmt(value: float, kind: str) -> str:
    """Format once. Kinds: pct1 (fraction -> %), pct (already %), dec2, dec3, int, p, asis."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("NaN cannot be quoted")
    v = float(value)
    if kind == "asis":  # a number quoted from another paper, at its published precision
        return f"{v:g}"
    if kind == "pct1":
        return _num(100 * v, 1)
    if kind == "pct":
        return _num(v, 1)
    if kind == "dec2":
        return _num(v, 2)
    if kind == "dec3":
        return _num(v, 3)
    if kind == "int":
        if v != round(v):
            raise ValueError(f"not an integer: {v}")
        return _num(v, 0)
    if kind == "p":
        if not 0 <= v <= 1:
            raise ValueError(f"not a p-value: {v}")
        if v < 0.001:
            return "\\ensuremath{p < 0.001}"
        return f"\\ensuremath{{p = {float(f'{v:.2g}'):g}}}"
    raise ValueError(kind)


# --------------------------------------------------------------------------- sources
def _path(rel: str) -> Path:
    return project_root() / rel


@cache
def load(rel: str) -> Any:
    p = _path(rel)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if p.name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(p)
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(p.read_text())
    return p.read_text()


TEXT_SUFFIXES = {".py", ".csv", ".json", ".yaml", ".yml", ".tex", ".md", ".txt"}


def sha256(rel: str) -> str:
    p = _path(rel)
    data = p.read_bytes()
    if p.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def jget(obj: Any, dotted: str) -> Any:
    for k in dotted.split("|"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def _protocol(name: str, module: str = "screen95b") -> float:
    """A protocol constant (TARGET, DELTA, CAL_FRACTION, ES_FRACTION), imported from the
    module that applied it, so the paper cannot drift from the code."""
    import importlib

    return float(getattr(importlib.import_module(f"spermtriage.method.{module}"), name))


def _grid() -> tuple[float, float, float]:
    m = re.search(
        r"round\(([0-9.]+) - ([0-9.]+) \* i, 2\) for i in range\((\d+)\)", load(SELECTIVE)
    )
    assert m, "LTT_GRID definition changed"
    start, step, n = float(m.group(1)), float(m.group(2)), int(m.group(3))
    return start, round(start - step * (n - 1), 2), step


def _sub(what: str) -> Callable[[dict[str, Any]], float]:
    """Properties of the P1b subsampling design and curve."""

    def f(d: dict[str, Any]) -> float:
        rows = [r for r in d["P1_min_calibration_size"]["curve"] if r["n_cal"] != "all"]
        sizes = [int(r["n_cal"]) for r in rows]
        if what == "min":
            return float(min(sizes))
        if what == "max":
            return float(max(sizes))
        if what == "draws":
            folds = d["P2b_delta_split"]["delta_over_2"]["folds"]
            return float(rows[0]["runs"] / folds)
        if what == "zero_max":  # largest size at which no draw certifies anything
            return float(max(int(r["n_cal"]) for r in rows if r["share_certifying_anything"] == 0))
        raise KeyError(what)

    return f


def _key_number(prefix: str, which: int = 0) -> Callable[[dict[str, Any]], float]:
    """A setting encoded in a results key, e.g. 'dhash_le_8' -> 8, 'P2c_grid_start_0.99'."""

    def f(d: dict[str, Any]) -> float:
        keys = sorted(
            (k for k in _walk_keys(d) if k.startswith(prefix)),
            key=lambda k: float(k[len(prefix) :]),
        )
        return float(keys[which][len(prefix) :])

    return f


def _walk_keys(d: Any) -> list[str]:
    out: list[str] = []
    if isinstance(d, dict):
        for k, v in d.items():
            out.append(str(k))
            out += _walk_keys(v)
    return out


def _analytic(target: float, col: str) -> Callable[[pd.DataFrame], float]:
    def f(t: pd.DataFrame) -> float:
        row = t[(t.target_accuracy == target) & (t.delta == 0.05)]
        assert len(row) == 1
        return float(row[col].iloc[0])

    return f


def _member(system: str, what: str) -> Callable[[pd.DataFrame], float]:
    def f(m: pd.DataFrame) -> float:
        v = m[m.system == system]
        assert len(v) == 15, system
        if what == "cov":
            return float(v.ltt_coverage.mean())
        return float((v.ltt_coverage == 0).sum())

    return f


def _shift(pi: float, col: str) -> Callable[[dict[str, Any]], float]:
    def f(d: dict[str, Any]) -> float:
        rows = [r for r in d["P7_label_shift_model_based"]["rows"] if r["pi_normal"] == pi]
        assert len(rows) == 1
        return float(rows[0][col])

    return f


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Num:
    macro: str
    source: str
    selector: str
    get: Callable[[Any], float]
    kind: str

    def value(self) -> float:
        return float(self.get(load(self.source)))

    def text(self) -> str:
        return fmt(self.value(), self.kind)


def _j(macro: str, source: str, path: str, kind: str) -> Num:
    return Num(macro, source, path, lambda d: jget(d, path), kind)


def _scores_class(c: int, what: str) -> Callable[[pd.DataFrame], float]:
    def f(s: pd.DataFrame) -> float:
        t = s[(s.system == "T*") & (s.y == c)]
        if what == "referral":
            return float(1 - t.accepted.mean())
        a = t[t.accepted]
        return float((a.pred == c).mean())

    return f


def _confusion(true: int, pred: int) -> Callable[[pd.DataFrame], float]:
    return lambda s: float(
        ((s.system == "T*") & s.accepted & (s.y == true) & (s.pred == pred)).sum()
    )


def _base_range(dataset: str, system: str, agg: str) -> Callable[[pd.DataFrame], float]:
    def f(b: pd.DataFrame) -> float:
        v = b[b.set.str.startswith(dataset) & (b.system == system)]["acc_mean"]
        assert len(v) >= 2, (dataset, system)
        return float(v.min() if agg == "min" else v.max())

    return f


def _pub(citation_start: str, ds: str) -> Callable[[list[dict[str, Any]]], float]:
    def f(rows: list[dict[str, Any]]) -> float:
        hit = [r for r in rows if str(r["citation"]).startswith(citation_start)]
        assert len(hit) == 1, citation_start
        return float(hit[0][ds])

    return f


def _manifest(what: str) -> Callable[[pd.DataFrame], float]:
    def f(m: pd.DataFrame) -> float:
        if what == "files":
            return float(len(m))
        if what == "kept":
            return float((m.status == "ok").sum())
        g = m.groupby("pixel_sha256").agg(n=("label", "size"), nl=("label", "nunique"))
        if what == "groups":
            return float((g.n > 1).sum())
        if what == "conflict_groups":
            return float(((g.n > 1) & (g.nl > 1)).sum())
        if what == "conflict_images":
            return float((m.status == "label_conflict").sum())
        raise KeyError(what)

    return f


def _curve(n_cal: str, col: str) -> Callable[[dict[str, Any]], float]:
    def f(d: dict[str, Any]) -> float:
        rows = [r for r in d["P1_min_calibration_size"]["curve"] if str(r["n_cal"]) == n_cal]
        assert len(rows) == 1
        return float(rows[0][col])

    return f


def registry() -> list[Num]:
    c = "certificates"
    nums = [
        # protocol parameters
        Num(
            "ProtoTargetAcc", SCREEN, "TARGET", lambda t: round(100 * _protocol("TARGET"), 6), "int"
        ),
        Num("ProtoDelta", SCREEN, "DELTA", lambda t: _protocol("DELTA"), "dec2"),
        Num("ProtoAlpha", SCREEN, "1 - TARGET", lambda t: 1 - _protocol("TARGET"), "dec2"),
        Num("ProtoGridStart", SELECTIVE, "LTT_GRID[0]", lambda t: _grid()[0], "dec2"),
        Num("ProtoGridEnd", SELECTIVE, "LTT_GRID[-1]", lambda t: _grid()[1], "dec2"),
        Num("ProtoGridStep", SELECTIVE, "LTT_GRID step", lambda t: _grid()[2], "dec2"),
        Num(
            "ProtoCalFraction",
            HELDOUT,
            "CAL_FRACTION",
            lambda t: 100 * _protocol("CAL_FRACTION", "heldout95b"),
            "int",
        ),
        Num(
            "ProtoEsFraction",
            HELDOUT,
            "ES_FRACTION",
            lambda t: 100 * _protocol("ES_FRACTION", "heldout95b"),
            "int",
        ),
        _j("CcAbnormalCov", CLASSCOND, f"{CC_UNION}|predicted Abnormal|coverage_mean", "pct1"),
        _j(
            "CcAbnormalFoldsEmpty",
            CLASSCOND,
            f"{CC_UNION}|predicted Abnormal|folds_certifying_nothing",
            "int",
        ),
        _j("CcCovMean", CLASSCOND, f"{CC_UNION}|coverage_mean", "pct1"),
        _j("ProtoSmidsFolds", CONF, "primary_ltt_coverage_T_vs_AniFA|n_folds", "int"),
        _j("ProtoSmidsRepeats", CONF, "primary_ltt_coverage_T_vs_AniFA|repeats", "int"),
        _j("ProtoHushemFolds", SETB, "H1_S_vs_F1|n_folds", "int"),
        _j("ProtoHushemRepeats", SETB, "H1_S_vs_F1|repeats", "int"),
        # data integrity
        Num("DataSmidsFiles", MAN_SMIDS, "rows", _manifest("files"), "int"),
        Num("DataSmidsKept", MAN_SMIDS, "status == ok", _manifest("kept"), "int"),
        Num("DataSmidsDupGroups", MAN_SMIDS, "pixel_sha256 groups > 1", _manifest("groups"), "int"),
        Num(
            "DataSmidsConflictGroups",
            MAN_SMIDS,
            "groups, > 1 label",
            _manifest("conflict_groups"),
            "int",
        ),
        Num(
            "DataSmidsConflictImages",
            MAN_SMIDS,
            "status == label_conflict",
            _manifest("conflict_images"),
            "int",
        ),
        Num("DataHushemImages", MAN_HUSHEM, "status == ok", _manifest("kept"), "int"),
        Num(
            "LeakSmidsMeanPerFold",
            LEAK,
            "mean test_images_with_identical_train_image",
            lambda d: d["test_images_with_identical_train_image"].mean(),
            "pct",
        ),
        Num(
            "LeakSmidsSdPerFold",
            LEAK,
            "sd test_images_with_identical_train_image",
            lambda d: d["test_images_with_identical_train_image"].std(ddof=1),
            "pct",
        ),
        Num("LeakSmidsSeeds", LEAK, "unique seed", lambda d: d["seed"].nunique(), "int"),
        Num("NearDupSmidsPairs", PAIRS.format("smids"), "rows", len, "int"),
        Num("NearDupHushemPairs", PAIRS.format("hushem"), "rows", len, "int"),
        # replication (published vs this protocol)
        Num("PubKilicHushem", PUB, "Kilic (2025) hushem", _pub("Kilic", "hushem"), "asis"),
        Num("PubKilicSmids", PUB, "Kilic (2025) smids", _pub("Kilic", "smids"), "asis"),
        Num(
            "PubIlhanHushem", PUB, "Ilhan & Serbes hushem", _pub("Ilhan & Serbes", "hushem"), "asis"
        ),
        Num("PubIlhanSmids", PUB, "Ilhan & Serbes smids", _pub("Ilhan & Serbes", "smids"), "asis"),
    ]
    for ds, key in (("HuSHeM", "Hushem"), ("SMIDS", "Smids")):
        for sysname, skey in (("Kılıç full", "Kilic"), ("Ilhan & Serbes", "Ilhan")):
            for agg in ("min", "max"):
                nums.append(
                    Num(
                        f"Rep{skey}{key}Acc{agg.capitalize()}",
                        BASE,
                        f"set startswith {ds}, system {sysname}, {agg} acc_mean",
                        _base_range(ds, sysname, agg),
                        "pct",
                    )
                )
    # SMIDS confirmatory certificate
    for sysname, skey in (
        ("T*", "Tstar"),
        ("AniFA", "Anifa"),
        ("F1 form (descriptive)", "Fone"),
        ("G2 form (descriptive)", "Gtwo"),
    ):
        nums += [
            _j(f"Cert{skey}LttCovMean", CONF, f"{c}|{sysname}|ltt|coverage_mean", "pct1"),
            _j(f"Cert{skey}LttCovSd", CONF, f"{c}|{sysname}|ltt|coverage_sd", "pct1"),
            _j(
                f"Cert{skey}LttFoldsEmpty",
                CONF,
                f"{c}|{sysname}|ltt|folds_certifying_nothing",
                "int",
            ),
            _j(
                f"Cert{skey}LttAccPooled",
                CONF,
                f"{c}|{sysname}|ltt|pooled_accepted_accuracy",
                "pct1",
            ),
            _j(f"Cert{skey}SgrCovMean", CONF, f"{c}|{sysname}|sgr|coverage_mean", "pct1"),
            _j(
                f"Cert{skey}SgrFoldsEmpty",
                CONF,
                f"{c}|{sysname}|sgr|folds_certifying_nothing",
                "int",
            ),
            _j(f"Cert{skey}FullAcc", CONF, f"full_coverage_acc_mean|{sysname}", "pct1"),
        ]
    nums += [
        _j("CertTstarLttCovMin", CONF, f"{c}|T*|ltt|coverage_min", "pct1"),
        _j("CertTstarLttCovMax", CONF, f"{c}|T*|ltt|coverage_max", "pct1"),
        _j("CertTstarFullAccCiLo", CONF, "full_coverage_interval_T|ci95|0", "pct"),
        _j("CertTstarFullAccCiHi", CONF, "full_coverage_interval_T|ci95|1", "pct"),
        _j("CertPrimaryDiff", CONF, "primary_ltt_coverage_T_vs_AniFA|diff_pts", "pct"),
        _j("CertPrimaryP", CONF, "primary_ltt_coverage_T_vs_AniFA|p", "p"),
        _j(
            "CertSecFullAccDiff",
            CONF,
            "secondary|full-coverage accuracy, T* vs AniFA|diff_pts",
            "pct",
        ),
        _j("CertSecFullAccP", CONF, "secondary|full-coverage accuracy, T* vs AniFA|p_holm", "p"),
        _j("CertSecSgrDiff", CONF, "secondary|SGR coverage, T* vs AniFA|diff_pts", "pct"),
        _j("CertSecSgrP", CONF, "secondary|SGR coverage, T* vs AniFA|p_holm", "p"),
        # intervals from code (P4)
        _j("CertPrimaryDiffCiLo", POST, "P4_intervals|diff_T_minus_AniFA_pts|ci95|0", "pct"),
        _j("CertPrimaryDiffCiHi", POST, "P4_intervals|diff_T_minus_AniFA_pts|ci95|1", "pct"),
        _j("CertTstarLttCovCiLo", POST, "P4_intervals|coverage_T|ci95|0", "pct"),
        _j("CertTstarLttCovCiHi", POST, "P4_intervals|coverage_T|ci95|1", "pct"),
        _j("CertWorstFoldAccepted", POST, "P4_intervals|worst_fold|n_accepted", "int"),
        _j("CertWorstFoldErrors", POST, "P4_intervals|worst_fold|errors", "int"),
        _j(
            "CertWorstFoldTailP",
            POST,
            "P4_intervals|worst_fold|P_binom_errors_ge_observed_at_risk_0.05",
            "dec2",
        ),
    ]
    for i, name in enumerate(CLASSES_SMIDS):
        base = f"P4_intervals|per_true_class_accepted_accuracy|class{i}"
        nums += [
            _j(f"Cert{name}AccMean", POST, f"{base}|mean", "pct"),
            _j(f"Cert{name}AccCiLo", POST, f"{base}|ci95|0", "pct"),
            _j(f"Cert{name}AccCiHi", POST, f"{base}|ci95|1", "pct"),
            Num(
                f"Cert{name}Referral",
                SCORES,
                f"T*, y == {i}: 1 - mean(accepted)",
                _scores_class(i, "referral"),
                "pct1",
            ),
            Num(
                f"Cert{name}AccPooled",
                SCORES,
                f"T*, y == {i}, accepted: mean(pred == y)",
                _scores_class(i, "acc"),
                "pct1",
            ),
        ]
    nums += [
        Num(
            "CertAbnormalAsNormal",
            SCORES,
            "T*, accepted, y == 1, pred == 0",
            _confusion(1, 0),
            "int",
        ),
        Num(
            "CertAbnormalAsNonSperm",
            SCORES,
            "T*, accepted, y == 1, pred == 2",
            _confusion(1, 2),
            "int",
        ),
        Num(
            "CertAcceptedErrors",
            SCORES,
            "T*, accepted, pred != y",
            lambda s: float(((s.system == "T*") & s.accepted & (s.y != s.pred)).sum()),
            "int",
        ),
        # sensitivities (P2, P3) and exploratory (P5)
        _j("SensPRatioThird", POST, "P2a_corrected_t_conventions|1|p", "p"),
        _j("SensPRatioActual", POST, "P2a_corrected_t_conventions|2|p", "p"),
        _j("SensRatioActual", POST, "P2a_corrected_t_conventions|2|ratio_test_over_train", "dec2"),
        _j("SensDeltaHalfCov", POST, "P2b_delta_split|delta_over_2|coverage_mean_pct", "pct"),
        _j(
            "SensDeltaHalfEmpty",
            POST,
            "P2b_delta_split|delta_over_2|folds_certifying_nothing",
            "int",
        ),
        _j(
            "SensDeltaHalfAcc",
            POST,
            "P2b_delta_split|delta_over_2|pooled_accepted_accuracy_pct",
            "pct",
        ),
        _j("SensDeltaThirdCov", POST, "P2b_delta_split|delta_over_3|coverage_mean_pct", "pct"),
        _j(
            "SensDeltaThirdEmpty",
            POST,
            "P2b_delta_split|delta_over_3|folds_certifying_nothing",
            "int",
        ),
        _j("SensGridTstarCov", POST, "P2c_grid_start_0.99|T*|coverage_mean_pct", "pct"),
        _j("SensGridTstarEmpty", POST, "P2c_grid_start_0.99|T*|folds_certifying_nothing", "int"),
        _j("SensGridAnifaCov", POST, "P2c_grid_start_0.99|AniFA|coverage_mean_pct", "pct"),
        _j("SensGridAnifaEmpty", POST, "P2c_grid_start_0.99|AniFA|folds_certifying_nothing", "int"),
        _j(
            "SensDupEightTwins",
            POST,
            "P3_near_duplicates_dhash|dhash_le_8|calib_images_with_twin_in_F_per_fold_mean",
            "pct",
        ),
        _j(
            "SensDupEightEmpty",
            POST,
            "P3_near_duplicates_dhash|dhash_le_8|T*_after_removal|folds_certifying_nothing",
            "int",
        ),
        _j(
            "SensDupEightCov",
            POST,
            "P3_near_duplicates_dhash|dhash_le_8|T*_after_removal|coverage_mean_pct",
            "pct",
        ),
        _j(
            "SensDupTenTwins",
            POST,
            "P3_near_duplicates_dhash|dhash_le_10|calib_images_with_twin_in_F_per_fold_mean",
            "pct",
        ),
        _j(
            "SensDupTenCov",
            POST,
            "P3_near_duplicates_dhash|dhash_le_10|T*_after_removal|coverage_mean_pct",
            "pct",
        ),
        _j(
            "SensDupTenEmpty",
            POST,
            "P3_near_duplicates_dhash|dhash_le_10|T*_after_removal|folds_certifying_nothing",
            "int",
        ),
        _j("ExpIlhanCov", POST, "P5_T_vs_best_member|Ilhan-8|coverage_mean_pct", "pct"),
        _j("ExpIlhanDiff", POST, "P5_T_vs_best_member|T*_minus_Ilhan8_ratio_1_4|diff_pts", "pct"),
        _j("ExpIlhanP", POST, "P5_T_vs_best_member|T*_minus_Ilhan8_ratio_1_4|p", "p"),
        _j("ExpIlhanFoldsAhead", POST, "P5_T_vs_best_member|folds_T_ahead", "int"),
        # minimum calibration size (P1)
        _j(
            "MinnLtt",
            POST,
            "P1_min_calibration_size|analytic_at_target_0.95_delta_0.05|ltt_min_error_free",
            "int",
        ),
        _j(
            "MinnSgrThirtyFive",
            POST,
            "P1_min_calibration_size|analytic_at_target_0.95_delta_0.05|sgr_min_error_free_ncal35",
            "int",
        ),
        _j(
            "MinnSgrFiveEighty",
            POST,
            "P1_min_calibration_size|analytic_at_target_0.95_delta_0.05|sgr_min_error_free_ncal580",
            "int",
        ),
        _j("MinnHushemNcalLo", POST, "P1_min_calibration_size|hushem_setB_n_calib_range|0", "int"),
        _j("MinnHushemNcalHi", POST, "P1_min_calibration_size|hushem_setB_n_calib_range|1", "int"),
        _j(
            "MinnSmidsNcalLo", POST, "P1_min_calibration_size|smids_sessionE_n_calib_range|0", "int"
        ),
        _j(
            "MinnSmidsNcalHi", POST, "P1_min_calibration_size|smids_sessionE_n_calib_range|1", "int"
        ),
        Num(
            "MinnSubHundredShare",
            POST,
            "curve n_cal=100 share_certifying_anything",
            _curve("100", "share_certifying_anything"),
            "pct1",
        ),
        Num(
            "MinnSubOneFiftyShare",
            POST,
            "curve n_cal=150 share_certifying_anything",
            _curve("150", "share_certifying_anything"),
            "pct1",
        ),
        Num(
            "MinnSubOneFiftyCov",
            POST,
            "curve n_cal=150 coverage_mean_pct",
            _curve("150", "coverage_mean_pct"),
            "pct",
        ),
        Num(
            "MinnSubFourHundredShare",
            POST,
            "curve n_cal=400 share_certifying_anything",
            _curve("400", "share_certifying_anything"),
            "pct1",
        ),
        Num(
            "MinnSubFourHundredCov",
            POST,
            "curve n_cal=400 coverage_mean_pct",
            _curve("400", "coverage_mean_pct"),
            "pct",
        ),
        # HuSHeM set B (full coverage; certificate)
        _j("HushemSstarAcc", SETB, "systems_acc_mean|S*", "pct1"),
        _j("HushemSstarAccCiLo", SETB, "check_95|ci95|0", "pct"),
        _j("HushemSstarAccCiHi", SETB, "check_95|ci95|1", "pct"),
        _j("HushemSstarErrors", SETB, "check_95|errors_per_repeat", "pct"),
        _j("HushemFoneAcc", SETB, "systems_acc_mean|F1", "pct1"),
        _j("HushemAnifaAcc", SETB, "systems_acc_mean|AniFA", "pct1"),
        _j("HushemHOneDiff", SETB, "H1_S_vs_F1|diff_pts", "pct"),
        _j("HushemHOneP", SETB, "H1_S_vs_F1|p", "p"),
        _j(
            "HushemSstarLttCov", SETB, "certificates_approximate|S* (85%)|ltt|coverage_mean", "pct1"
        ),
        _j(
            "HushemSstarLttEmpty",
            SETB,
            "certificates_approximate|S* (85%)|ltt|folds_certifying_nothing",
            "int",
        ),
        _j("SensDeltaHalfSd", POST, "P2b_delta_split|delta_over_2|coverage_sd_pct", "pct"),
        _j("SensDeltaThirdSd", POST, "P2b_delta_split|delta_over_3|coverage_sd_pct", "pct"),
        _j("SensGridTstarSd", POST, "P2c_grid_start_0.99|T*|coverage_sd_pct", "pct"),
        _j(
            "SensDupEightSd",
            POST,
            "P3_near_duplicates_dhash|dhash_le_8|T*_after_removal|coverage_sd_pct",
            "pct",
        ),
        _j(
            "SensDupTenSd",
            POST,
            "P3_near_duplicates_dhash|dhash_le_10|T*_after_removal|coverage_sd_pct",
            "pct",
        ),
        # revision analyses P6-P9 (post-hoc, registered 2026-11-10)
        _j("RevSpermCov", REV, "P6_sperm_and_errors|sperm_only|coverage", "pct1"),
        _j("RevSpermAcc", REV, "P6_sperm_and_errors|sperm_only|accepted_accuracy_pooled", "pct1"),
        _j(
            "RevNormalAsAbnormal",
            REV,
            "P6_sperm_and_errors|accepted_errors_by_direction|Normal->Abnormal",
            "int",
        ),
        _j(
            "RevPrecAbnormal",
            REV,
            "P6_sperm_and_errors|precision_by_predicted_class|Abnormal|pooled",
            "pct1",
        ),
        _j(
            "RevPrecAbnormalFoldsBelow",
            REV,
            "P6_sperm_and_errors|precision_by_predicted_class|Abnormal|folds_below_target",
            "int",
        ),
        _j(
            "RevReferPerTwoHundred", REV, "P6_sperm_and_errors|referred_sperm_per_200|pooled", "pct"
        ),
        _j("RevReferMin", REV, "P6_sperm_and_errors|referred_sperm_per_200|fold_min", "pct"),
        _j("RevReferMax", REV, "P6_sperm_and_errors|referred_sperm_per_200|fold_max", "pct"),
        Num("RevShiftPiLo", REV, "P7 pi=0.05", lambda d: 100 * _shift(0.05, "pi_normal")(d), "int"),
        Num(
            "RevShiftPiMid", REV, "P7 pi=0.10", lambda d: 100 * _shift(0.10, "pi_normal")(d), "int"
        ),
        Num("RevShiftPiQ", REV, "P7 pi=0.25", lambda d: 100 * _shift(0.25, "pi_normal")(d), "int"),
        Num(
            "RevShiftAccLo",
            REV,
            "P7 pi=0.05 accepted_accuracy",
            _shift(0.05, "accepted_accuracy"),
            "pct1",
        ),
        Num(
            "RevShiftAccQ",
            REV,
            "P7 pi=0.25 accepted_accuracy",
            _shift(0.25, "accepted_accuracy"),
            "pct1",
        ),
        Num(
            "RevShiftShareLo",
            REV,
            "P7 pi=0.05 normal_share_accepted_only",
            _shift(0.05, "normal_share_accepted_only"),
            "pct1",
        ),
        Num(
            "RevShiftHybridLo",
            REV,
            "P7 pi=0.05 normal_share_hybrid",
            _shift(0.05, "normal_share_hybrid"),
            "pct1",
        ),
        Num(
            "RevShiftShareMid",
            REV,
            "P7 pi=0.10 normal_share_accepted_only",
            _shift(0.10, "normal_share_accepted_only"),
            "pct1",
        ),
        Num(
            "RevShiftHybridMid",
            REV,
            "P7 pi=0.10 normal_share_hybrid",
            _shift(0.10, "normal_share_hybrid"),
            "pct1",
        ),
        _j(
            "RevTestTwinsEight",
            REV,
            "P8_test_twins_dhash|dhash_le_8|test_images_with_twin_in_F_per_fold_mean",
            "pct",
        ),
        _j(
            "RevTestTwinsTen",
            REV,
            "P8_test_twins_dhash|dhash_le_10|test_images_with_twin_in_F_per_fold_mean",
            "pct",
        ),
        _j(
            "RevTestTwinsTenCov",
            REV,
            "P8_test_twins_dhash|dhash_le_10|T*_after_removal|coverage_mean_pct",
            "pct",
        ),
        _j(
            "RevTestTwinsTenAcc",
            REV,
            "P8_test_twins_dhash|dhash_le_10|T*_after_removal|pooled_accepted_accuracy_pct",
            "pct",
        ),
        _j("RevExportCertificates", REV, "P9_export|certificates_reproduced_from_export", "int"),
        # members of T* alone, same folds and rule (results/method/x95b/smidsB_members.csv)
        Num(
            "MemberKilicCov",
            MEMBERS,
            "kilic_svm_8 mean ltt_coverage",
            _member("kilic_svm_8", "cov"),
            "pct1",
        ),
        Num(
            "MemberIlhanPlainCov",
            MEMBERS,
            "ilhan_plain mean ltt_coverage",
            _member("ilhan_plain", "cov"),
            "pct1",
        ),
        # analytic floors and design settings (P1, P2, P3)
        Num(
            "MinnLttNinety",
            ANALYTIC,
            "target 0.90, delta 0.05, ltt",
            _analytic(0.90, "ltt_min_error_free"),
            "int",
        ),
        Num(
            "MinnTargetNinety",
            ANALYTIC,
            "target_accuracy 0.90 row",
            lambda t: 100 * float(t.target_accuracy[t.target_accuracy < 0.95].max()),
            "int",
        ),
        Num(
            "MinnSgrTwentyFive",
            ANALYTIC,
            "target 0.95, delta 0.05, sgr n_cal 25",
            _analytic(0.95, "sgr_min_error_free_ncal25"),
            "int",
        ),
        Num("MinnSubSizeMin", POST, "P1b smallest n_cal", _sub("min"), "int"),
        Num("MinnSubSizeMax", POST, "P1b largest n_cal", _sub("max"), "int"),
        Num("MinnSubDraws", POST, "P1b runs / folds", _sub("draws"), "int"),
        Num(
            "MinnSubZeroMax", POST, "P1b largest n_cal with no certificate", _sub("zero_max"), "int"
        ),
        Num(
            "SensDupThrLo", POST, "P3 key dhash_le_<n>, smaller", _key_number("dhash_le_", 0), "int"
        ),
        Num(
            "SensDupThrHi", POST, "P3 key dhash_le_<n>, larger", _key_number("dhash_le_", 1), "int"
        ),
        Num("SensGridAltStart", POST, "P2c key grid start", _key_number("P2c_grid_start_"), "dec2"),
        # deep members' training settings (run metadata)
        _j("TrainImageSize", TRAIN_META, "train_config|image_size", "int"),
        _j("TrainBatch", TRAIN_META, "train_config|batch_size", "int"),
        _j("TrainMaxEpochs", TRAIN_META, "train_config|max_epochs", "int"),
        _j("TrainPatience", TRAIN_META, "train_config|patience", "int"),
        _j("TrainWarmup", TRAIN_META, "train_config|warmup_epochs", "int"),
    ]
    names = [n.macro for n in nums]
    assert len(names) == len(set(names)), "duplicate macro"
    for n in names:
        assert re.fullmatch(r"[A-Za-z]+", n), f"macro names must be letters only: {n}"
    return nums


# --------------------------------------------------------------------------- tables
def _row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


def table_certified() -> str:
    """SMIDS confirmatory certificate (Table I): one row per system, macros only."""
    rows = [
        (r"$T^\ast$ (fused, confirmed)", "Tstar"),
        ("AniFA (comparator)", "Anifa"),
        ("F1 form (descriptive)", "Fone"),
        ("G2 form (descriptive)", "Gtwo"),
    ]
    body = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        _row(
            "System",
            r"Acc.\ (\%)",
            r"LTT cov.\ (\%)",
            r"Folds empty",
            r"Acc.\ acc.\ (\%)",
            r"SGR cov.\ (\%)",
        ),
        r"\midrule",
    ]
    for label, k in rows:
        body.append(
            _row(
                label,
                f"\\Cert{k}FullAcc",
                f"\\meansd{{\\Cert{k}LttCovMean}}{{\\Cert{k}LttCovSd}}",
                f"\\Cert{k}LttFoldsEmpty",
                f"\\Cert{k}LttAccPooled",
                f"\\Cert{k}SgrCovMean",
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(body) + "\n"


def table_replication() -> str:
    """Published accuracies vs the same pipelines under this protocol (Table II)."""
    body = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{HuSHeM (\%)} & \multicolumn{2}{c}{SMIDS (\%)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        _row("Pipeline", "Published", "Ours", "Published", "Ours"),
        r"\midrule",
    ]
    for label, k in (("Kılıç (2025)", "Kilic"), ("Ilhan \\& Serbes (2022)", "Ilhan")):
        label_tex = label.replace("ı", "{\\i}").replace("ç", "\\c{c}")
        body.append(
            _row(
                label_tex,
                f"\\Pub{k}Hushem",
                f"\\Rep{k}HushemAccMin--\\Rep{k}HushemAccMax",
                f"\\Pub{k}Smids",
                f"\\Rep{k}SmidsAccMin--\\Rep{k}SmidsAccMax",
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(body) + "\n"


def _msd(prefix: str) -> str:
    return f"\\meansd{{\\{prefix}Cov}}{{\\{prefix}Sd}}"


def table_sensitivity() -> str:
    """How the SMIDS certificate and its primary test move under other conventions (Table III).
    Row labels are short; the chapter's caption explains them."""
    body = [
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        _row("Variation", r"Cov.\ (\%)", "Empty", r"vs AniFA"),
        r"\midrule",
        _row(
            "Confirmatory",
            r"\meansd{\CertTstarLttCovMean}{\CertTstarLttCovSd}",
            r"\CertTstarLttFoldsEmpty",
            r"\CertPrimaryP",
        ),
        _row(r"$t$ ratio $1/3$", "--", "--", r"\SensPRatioThird"),
        _row(r"$t$ ratio, fit set", "--", "--", r"\SensPRatioActual"),
        _row(r"$\delta/2$", _msd("SensDeltaHalf"), r"\SensDeltaHalfEmpty", "--"),
        _row(r"$\delta/3$", _msd("SensDeltaThird"), r"\SensDeltaThirdEmpty", "--"),
        _row(r"Grid from \SensGridAltStart", _msd("SensGridTstar"), r"\SensGridTstarEmpty", "--"),
        _row(
            r"Twins, dHash $\le \SensDupThrLo$", _msd("SensDupEight"), r"\SensDupEightEmpty", "--"
        ),
        _row(r"Twins, dHash $\le \SensDupThrHi$", _msd("SensDupTen"), r"\SensDupTenEmpty", "--"),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(body) + "\n"


TABLES: dict[str, Callable[[], str]] = {
    "tab_certified": table_certified,
    "tab_replication": table_replication,
    "tab_sensitivity": table_sensitivity,
}


# --------------------------------------------------------------------------- export
HEADER = "% Generated by scripts/results_numbers.py --latex. Do not edit by hand.\n"


def render() -> dict[str, str]:
    nums = registry()
    lines = [HEADER]
    man_rows = ["macro,value,source,selector,kind,source_sha256"]
    for n in nums:
        text = n.text()
        lines.append(f"\\newcommand{{\\{n.macro}}}{{{text}}}")
        sel = n.selector.replace('"', "'")
        man_rows.append(f'{n.macro},"{text}",{n.source},"{sel}",{n.kind},{sha256(n.source)}')
    files = {"numbers.tex": "\n".join(lines) + "\n", "MANIFEST.csv": "\n".join(man_rows) + "\n"}
    for name, fn in TABLES.items():
        files[f"{name}.tex"] = HEADER + fn()
    return files


def export(out_dir: Path) -> list[Path]:
    load.cache_clear()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in render().items():
        p = out_dir / name
        p.write_text(text, encoding="utf-8", newline="\n")
        written.append(p)
    return written


def check(out_dir: Path) -> list[str]:
    """Names of generated files that are missing or differ from a fresh render."""
    load.cache_clear()
    stale = []
    for name, text in render().items():
        p = out_dir / name
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            stale.append(name)
    return stale


def values() -> dict[str, float]:
    """Raw (unrounded) value of every macro, for tests."""
    return {n.macro: n.value() for n in registry()}


__all__ = ["Num", "check", "export", "fmt", "registry", "render", "values"]
