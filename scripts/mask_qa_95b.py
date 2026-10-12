"""N3 mask quality check (``docs/method/12_experiments_95b.md`` §6), before any N3 training.

    python scripts/mask_qa_95b.py

Renders 24 HuSHeM heads, 6 per class chosen by ``numpy.random.default_rng(20251013)`` within
each class, with the AniFA head mask's outline (red) and the outline of the mask dilated by
``features.MASK_DILATION`` (cyan, dashed). Writes ``results/method/x95b/figures/mask_qa.png``
and the list of images. The decision (dilate iff the pale acrosome lies outside the mask in
more than 4 of the 24) is recorded by hand in ``results/method/x95b/mask_qa.json``.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from spermtriage.config import load_dataset_spec, project_root
from spermtriage.data.images import read_rgb
from spermtriage.data.integrity import load_manifest
from spermtriage.method.canonical import head_mask
from spermtriage.method.features import MASK_DILATION


def main() -> None:
    spec, m = load_dataset_spec("hushem"), load_manifest("hushem")
    rng = np.random.default_rng(20251013)
    chosen = []
    for c in sorted(m["label_idx"].unique()):
        idx = np.flatnonzero(m["label_idx"].to_numpy() == c)
        chosen += sorted(rng.choice(idx, 6, replace=False).tolist())
    fig, axes = plt.subplots(4, 6, figsize=(15, 10.5))
    rows = []
    for ax, i in zip(axes.ravel(), chosen, strict=True):
        img = read_rgb(spec.extracted_dir / m["relpath"].iloc[i])
        mask = head_mask(img)
        r = max(1, round(MASK_DILATION * min(img.shape[:2])))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        dil = ndimage.binary_dilation(mask, structure=xx**2 + yy**2 <= r * r)
        ax.imshow(img)
        ax.contour(mask, levels=[0.5], colors="red", linewidths=1.2)
        ax.contour(dil, levels=[0.5], colors="cyan", linewidths=0.8, linestyles="dashed")
        ax.set_title(f"{m['label'].iloc[i]} {m['image_id'].iloc[i].split('/')[-1]}", fontsize=8)
        ax.axis("off")
        rows.append({"image_id": m["image_id"].iloc[i], "label": m["label"].iloc[i]})
    fig.suptitle("N3 mask check: head mask (red), dilated mask (cyan dashed)")
    fig.tight_layout()
    out = project_root() / "results" / "method" / "x95b" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "mask_qa.png", dpi=110)
    (out / "mask_qa_images.json").write_text(json.dumps(rows, indent=1))
    print(out / "mask_qa.png")


if __name__ == "__main__":
    main()
