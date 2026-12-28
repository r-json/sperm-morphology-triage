---
title: SpermTriage
emoji: 🔬
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
short_description: Calibrated sperm morphology triage with certified expert referral
---

# SpermTriage Web Demo (Gradio / Hugging Face Spaces)

> **Research decision support only. Not a medical device.** Uploaded images are processed
> strictly in memory and are never stored.

This web demo wraps `spermtriage.inference` directly—the exact same preprocessing,
temperature scaling, SGR certified referral rule, split-conformal prediction sets, and
Grad-CAM saliency used by `spermtriage predict` and `spermtriage gui`.

## Run locally (CPU-only)

```bash
pip install gradio
spermtriage fetch-weights
python demo/app.py
```

## Notes for reviewers

- **Demo model vs. Paper D:** runs the CPU-feasible `MobileNetV3-Large` fold-0 models from
  `models/registry.yaml`, not the multi-member GPU ensemble `T*` reported in Paper D.
- **HuSHeM behavior:** HuSHeM has no certified threshold (`threshold: null`), so the demo
  explicitly labels it **UNCERTIFIED** and refers every uploaded image rather than silently
  falling back to an uncertified plug-in threshold.
- **Example images:** raw HuSHeM and SMIDS microscopy images (CC BY 4.0) are not redistributed
  in git. Download official patches via `spermtriage data` or directly from Mendeley Data
  (`10.17632/tt3yj2pf38.3`, `10.17632/6xvdhc9fyb.1`) to test with real microscopy patches.
