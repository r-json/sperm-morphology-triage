## Summary

- What does this PR change and why?

## Research & Provenance Checklist

- [ ] No fabricated numbers, citations, DOIs, or claims.
- [ ] All paper/README/docs numbers are regenerated from `results/**` (not hand-typed).
- [ ] Append-only directories (`results/runs/`, `results/method/v1/`) are untouched.
- [ ] Outer test folds were not used for tuning or model selection.
- [ ] Null/negative results and the non-medical-device disclaimer remain intact.

## Verification

- [ ] `ruff check src tests scripts && ruff format --check src tests scripts`
- [ ] `mypy`
- [ ] `QT_QPA_PLATFORM=offscreen pytest --cov --cov-fail-under=80`
- [ ] `python scripts/sync_pub_docs.py --check`
- [ ] `make -C paper check` (if paper/numbers changed)
