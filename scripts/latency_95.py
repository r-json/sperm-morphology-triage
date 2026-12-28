"""CPU latency per image for the 95%-push methods (run on an idle machine, after the queues).

Feature pipelines (median over 20 HuSHeM images, after warm-up, 4 threads):
  * AniFA / joint SVM features: mask + moments + shape + 8 ViT-S/14 views;
  * the same with ViT-B/14 and ViT-L/14 views (H1/H11b);
  * extended shape descriptors (H2).
Classifier stages (median over 200 single-image calls): AniFA's stack (deep LR + shape SVM +
meta LR) and the joint SVM (`concat_svm_tuned`, hyperparameters from x95 fold r0f0).

Writes results/method/x95/latency.csv.
Usage: python scripts/latency_95.py
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from spermtriage.config import load_dataset_spec, project_root
from spermtriage.data.images import read_rgb
from spermtriage.data.integrity import load_manifest
from spermtriage.method.canonical import head_mask, moment_frame, sample_views
from spermtriage.method.classify import Inputs, deep_lr, shape_svm
from spermtriage.method.experiment import METHODS, load_inputs, outer_splits, requirements
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.method.shape import shape_features
from spermtriage.method.shape2 import extended_shape_features
from spermtriage.models.heads import Classifier


def median_ms(fn: Callable[[], object], n: int, warmup: int = 3) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    q = np.percentile(ts, [50, 25, 75])
    return float(q[0]), float(q[1]), float(q[2])


def pipelines(n: int = 20) -> list[dict]:
    spec, manifest = load_dataset_spec("hushem"), load_manifest("hushem")
    imgs = [read_rgb(spec.extracted_dir / p) for p in manifest["relpath"][:n]]
    rows = []
    for backbone in ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"):
        net = Classifier.build(backbone, 4, 224, dropout=0.0).eval()
        it = iter(range(10**9))

        def run(net: Classifier = net, it: object = it) -> None:
            img = imgs[next(it) % n]  # type: ignore[call-overload]
            mask = head_mask(img)
            fr = moment_frame(mask)
            shape_features(img, mask)
            with torch.no_grad():
                net.features(sample_views(img, fr, 131.0, 224))

        m, lo, hi = median_ms(run, n if backbone != "dinov2_vitl14" else 8, warmup=2)
        rows.append(
            {
                "stage": f"features: mask + shape + 8 {backbone} views",
                "median_ms": m,
                "q25_ms": lo,
                "q75_ms": hi,
            }
        )
    it2 = iter(range(10**9))

    def shape2() -> None:
        img = imgs[next(it2) % n]
        extended_shape_features(img, head_mask(img))

    m, lo, hi = median_ms(shape2, 50)
    rows.append(
        {
            "stage": "features: mask + extended shape descriptors (H2)",
            "median_ms": m,
            "q25_ms": lo,
            "q75_ms": hi,
        }
    )
    return rows


def classifiers(reps: int = 200) -> list[dict]:
    inp = load_inputs("hushem", "dinov2_vits14", *requirements(["concat_svm_tuned"]))
    _r, _k, tr, te = outer_splits("hushem", 1)[0]
    tr = purge_train(tr, te, near_duplicate_pairs("hushem"))
    root = project_root() / "results" / "method" / "x95" / "hushem"
    rows = []
    sel = json.loads((root / "concat_svm_tuned__outer_meta.json").read_text())["folds"][0][
        "selected"
    ]
    learner = METHODS["concat_svm_tuned"]()[0]
    hp = sel[learner.name]
    model = learner.model(hp, 0).fit(learner.features(inp, tr, hp), inp.y[tr])
    x = learner.features(inp, te[:1], hp)
    m, lo, hi = median_ms(lambda: model.predict_proba(x), reps)
    rows.append(
        {
            "stage": "classifier: joint SVM (concat_svm_tuned)",
            "median_ms": m,
            "q25_ms": lo,
            "q75_ms": hi,
        }
    )
    sel_a = json.loads((root / "anifa__outer_meta.json").read_text())["folds"][0]["selected"]
    members = []
    for lrn in (deep_lr("canon"), shape_svm()):
        hpa = sel_a[lrn.name]
        members.append((lrn, hpa, lrn.model(hpa, 0).fit(lrn.features(inp, tr, hpa), inp.y[tr])))
    from sklearn.linear_model import LogisticRegression

    # The meta-learner's cost does not depend on its weights: a stand-in of the right shape.
    z = np.random.default_rng(0).normal(size=(len(tr), 8))
    meta = LogisticRegression(max_iter=1000).fit(z, inp.y[tr])

    def anifa_stage(one: Inputs = inp) -> None:
        zs = [
            np.log(np.clip(mdl.predict_proba(lrn.features(one, te[:1], h)), 1e-6, 1))
            for lrn, h, mdl in members
        ]
        meta.predict_proba(np.concatenate(zs, axis=1))

    m, lo, hi = median_ms(anifa_stage, reps)
    rows.append(
        {
            "stage": "classifier: AniFA stack (deep LR + shape SVM + meta LR)",
            "median_ms": m,
            "q25_ms": lo,
            "q75_ms": hi,
        }
    )
    return rows


def main() -> None:
    torch.set_num_threads(4)
    rows = pipelines() + classifiers()
    df = pd.DataFrame(rows).assign(threads=4, cpu=platform.processor() or platform.machine())
    out = project_root() / "results" / "method" / "x95" / "latency.csv"
    df.to_csv(out, index=False, float_format="%.2f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
