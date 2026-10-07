"""H8: log-linear pool of a CPU method (frozen features) and a GPU fine-tuned model.

Per outer fold, with the purged training fold ``T`` and the fine-tuning run's validation
split ``V ⊂ T`` (the same seeded split ``finetune_canon`` used, read back from its
``__val.csv``):

1. The CPU method is refitted on ``T \\ V`` (all of its nested selection included) and
   predicts ``V``; the fine-tuned model's ``V`` probabilities come from the GPU run.
2. The pool weight ``w`` (grid 0, 0.05, ..., 1) minimises log-loss on ``V``.
3. Test probabilities: ``softmax(w log p_cpu + (1 - w) log p_ft)``. ``p_cpu`` comes from the
   CPU method's outer run (fitted on all of ``T``), ``p_ft`` from the GPU run's test output.

Nothing outside the training fold is used to choose ``w``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.method.classify import fit_predict
from spermtriage.method.experiment import (
    METHODS,
    SPLIT_SEED,
    load_inputs,
    outer_splits,
    requirements,
)
from spermtriage.method.finetune_canon import ensemble_weight, pool
from spermtriage.method.leakage import near_duplicate_pairs, purge_train


def _probs(df: pd.DataFrame) -> np.ndarray:
    return df.filter(like="prob_").to_numpy()


def h8_ensemble(
    dataset: str,
    cpu_method: str,
    ft_name: str,
    inner_k: int,
    tag: str = "x95",
    repeats: int = 5,
    split_seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    out = project_root() / "results" / "method" / tag / dataset
    ft_test = pd.read_csv(out / f"{ft_name}__predictions.csv")
    ft_val = pd.read_csv(out / f"{ft_name}__val.csv")
    cpu_test = pd.read_csv(out / f"{cpu_method}__predictions.csv")
    manifest = load_manifest(dataset)
    row_of = pd.Series(np.arange(len(manifest)), index=manifest["image_id"].to_numpy())
    inp = load_inputs(dataset, "dinov2_vits14", *requirements([cpu_method]))
    pairs = near_duplicate_pairs(dataset)
    rows, weights = [], []
    for r, k, tr, te in outer_splits(dataset, repeats, split_seed):
        tr = purge_train(tr, te, pairs)
        fv = ft_val[(ft_val.repeat == r) & (ft_val.fold == k)]
        val = row_of[fv["image_id"]].to_numpy()
        assert set(val) <= set(tr), "validation split must lie inside the training fold"
        fit = np.setdiff1d(tr, val)
        res = fit_predict(METHODS[cpu_method](), inp, fit, val, inner_k, seed=r * 10 + k)
        w = ensemble_weight(res.proba, _probs(fv), inp.y[val])
        ct = cpu_test[(cpu_test.repeat == r) & (cpu_test.fold == k)].set_index("image_id")
        ftt = ft_test[(ft_test.repeat == r) & (ft_test.fold == k)].set_index("image_id")
        ids = manifest["image_id"].to_numpy()[te]
        p_cpu, p_ft = _probs(ct.loc[ids]), _probs(ftt.loc[ids])
        p = pool(np.log(np.clip(p_cpu, 1e-12, 1)), np.log(np.clip(p_ft, 1e-12, 1)), w)
        weights.append({"repeat": r, "fold": k, "w_cpu": w, "n_val": len(val)})
        rows.append(
            pd.DataFrame(
                {
                    "image_id": ids,
                    "repeat": r,
                    "fold": k,
                    "label_idx": inp.y[te],
                    "pred": p.argmax(1),
                    **{f"prob_{c}": p[:, c] for c in range(p.shape[1])},
                }
            )
        )
    name = f"ens_{cpu_method}__{ft_name}"
    pd.concat(rows).to_csv(out / f"{name}__predictions.csv", index=False, float_format="%.6f")
    wdf = pd.DataFrame(weights)
    (out / f"{name}__outer_meta.json").write_text(
        json.dumps(
            {"method": name, "dataset": dataset, "weights": weights, "split_seed": split_seed},
            indent=1,
        )
    )
    return wdf
