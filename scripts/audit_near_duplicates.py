"""Leakage audit: near-duplicate image pairs that straddle train/test in the AniFA folds.

Two independent similarity signals for every pair of (deduplicated) images:
  * dHash Hamming distance (64-bit difference hash), small = visually near-identical;
  * cosine similarity of frozen DINOv2 ViT-S/14 features (single un-canonicalised view).
A pair "straddles" when the two images fall on opposite sides of train/test in at least one
outer fold of the group-aware splits (repeat 0..4).

Usage: python scripts/audit_near_duplicates.py
Output: results/method/v1/<ds>/near_duplicates.csv, figures/near_duplicate_pairs.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from spermtriage.config import load_dataset_spec, project_root
from spermtriage.data.images import read_rgb, square_resize
from spermtriage.data.integrity import load_manifest
from spermtriage.method.experiment import outer_splits

TOP = 24


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x.astype(np.uint64)).astype(np.int64)


def audit(ds: str) -> pd.DataFrame:
    root = project_root()
    m = load_manifest(ds)
    feats = np.load(root / "results" / "cache" / "features" / f"{ds}__dinov2_vits14__224.npy")
    f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    sim = f @ f.T
    np.fill_diagonal(sim, -1)
    h = np.array([int(x, 16) for x in m["dhash"]], dtype=np.uint64)
    n = len(m)
    # test-fold id per (repeat, image)
    test_of = np.full((5, n), -1)
    for r, k, _tr, te in outer_splits(ds, 5):
        test_of[r, te] = k
    rows = []
    for i in range(n):
        ham = popcount64(np.bitwise_xor(h, h[i]))
        cand = np.flatnonzero((np.arange(n) > i) & ((sim[i] >= 0.95) | (ham <= 6)))
        for j in cand:
            straddle = int(np.sum(test_of[:, i] != test_of[:, j]))
            rows.append(
                {
                    "a": m["image_id"].iloc[i],
                    "b": m["image_id"].iloc[j],
                    "label_a": m["label"].iloc[i],
                    "label_b": m["label"].iloc[j],
                    "cosine": float(sim[i, j]),
                    "dhash_hamming": int(ham[j]),
                    "repeats_straddling": straddle,
                }
            )
    out = pd.DataFrame(rows).sort_values("cosine", ascending=False)
    path = root / "results" / "method" / "v1" / ds / "near_duplicates.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    # Figure of the most similar straddling pairs, for visual inspection.
    top = out[out["repeats_straddling"] > 0].head(TOP)
    spec = load_dataset_spec(ds)
    rel = m.set_index("image_id")["relpath"]
    S = 110
    canvas = Image.new("RGB", (S * 2 * 6, (S + 14) * ((len(top) + 5) // 6)), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (_, r) in enumerate(top.iterrows()):
        x, y = (idx % 6) * 2 * S, (idx // 6) * (S + 14)
        for k, key in enumerate(("a", "b")):
            img = square_resize(read_rgb(spec.extracted_dir / rel[r[key]]), S)
            canvas.paste(Image.fromarray(img), (x + k * S, y))
        draw.text(
            (x + 2, y + S),
            f"cos {r.cosine:.3f} h{r.dhash_hamming} {r.label_a[:4]}/{r.label_b[:4]}",
            fill=(0, 0, 0),
        )
    fig = root / "results" / "method" / "v1" / ds / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    canvas.save(fig / "near_duplicate_pairs.png")
    return out


if __name__ == "__main__":
    for ds in ("hushem", "smids"):
        df = audit(ds)
        s = df[df["repeats_straddling"] > 0]
        print(
            f"{ds}: candidate pairs {len(df)}; straddling {len(s)}; "
            f"cos>=0.98 straddling {int((s.cosine >= 0.98).sum())}; "
            f"dhash<=4 straddling {int((s.dhash_hamming <= 4).sum())}; "
            f"cross-label among straddling {int((s.label_a != s.label_b).sum())}"
        )
        print(
            s.head(8)[
                ["cosine", "dhash_hamming", "label_a", "label_b", "repeats_straddling"]
            ].to_string(index=False)
        )
