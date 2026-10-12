"""Session C's N screen, exactly as pre-registered (``docs/method/12_experiments_95b.md`` §6).

    python scripts/nscreen_95b.py

Checks the session's outputs first (both members complete, on the pinned ``x92-origA`` folds,
purged, the committed mask decision), then writes ``results/method/x95b/nscreen/nscreen.json``
and ``promotion.json``.
"""

from __future__ import annotations

import json

from spermtriage.config import project_root
from spermtriage.method import confirm95b
from spermtriage.method.folds import fold_hash, load_splits, table_from_splits


def check_session_c() -> None:
    root = project_root() / "results" / "method" / "x95b-origA" / "hushem"
    pin = fold_hash(table_from_splits("hushem", load_splits("hushem", "seeds20251005-20251009")))
    n2 = json.loads((root / f"{confirm95b.N_FILES['n2']}__outer_meta.json").read_text())
    n3 = json.loads((root / "mask2s__meta.json").read_text())
    mask = json.loads((project_root() / "results/method/x95b/mask_qa.json").read_text())
    checks = {
        "N2 folds pin": n2["folds_sha256"] == pin,
        "N2 25 folds": len(n2["fold_results"]) == 25,
        "N2 purged": n2["purge_near_duplicates"] is True,
        "N2 from SMIDS": n2["init_from"] == "smids",
        "N3 folds pin": n3["folds_sha256"] == pin,
        "N3 25 folds": n3["folds_done"] == 25,
        "N3 purged": n3["purge_near_duplicates"] is True,
        "N3 mask decision": n3["mask_dilated"] == bool(mask["dilate"]),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"Session C output check failed: {failed}")
    print("Session C outputs verified:", ", ".join(checks))


if __name__ == "__main__":
    check_session_c()
    res = confirm95b.nscreen()
    print(json.dumps({k: res[k] for k in ("base", "best", "promoted", "rule")}, indent=1))
    for n, c in res["candidates"].items():
        t = c["test_S_vs_B"]
        print(
            f"{n}: member {100 * c['member_acc_mean']:.1f}%  S {100 * c['S_acc_mean']:.2f}%  "
            f"Δ {t['diff_pts']:+.2f} pts  p {t['p']:.3f}  Holm {t['p_holm']:.3f}  "
            f"repeats better {t['repeats_better']}/5"
        )
