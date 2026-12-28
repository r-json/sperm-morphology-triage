---
title: SpermTriage
emoji: 🔬
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Enterprise calibrated sperm morphology triage workbench with certified expert referral
---

# SpermTriage Enterprise Web Workbench (Next.js + FastAPI)

> **Research decision support only. Not a medical device.** Uploaded images are processed
> strictly in memory and are never stored, logged, or redistributed.

This enterprise web workbench wraps `spermtriage.inference` directly through a strictly
in-memory **FastAPI** backend (`demo/api/`) and a **Next.js + TypeScript** clinical-research
UI (`demo/web/`) sharing the same **Precision Clinical-Editorial** design tokens
(`design/tokens.json`) as the PySide6 desktop app (`spermtriage gui`).

## Features

- **3-Pane Clinical Triage Workbench:** Batch queue (files or folder drag-and-drop), optical
  darkroom specimen stage, and statistical decision rail.
- **Confidence-vs-Threshold Gauge:** Plots calibrated maximum softmax probability (MSP)
  directly against the finite-sample certified SGR threshold (and displays an explicit
  uncertified hatched track on HuSHeM with zero silent plug-in fallback).
- **Interactive Grad-CAM Inspector:** `Original`, `Grad-CAM Overlay` (live 0–100% `magma`
  opacity slider), and interactive `Split Compare` curtain wipe with `Fit / 1× / 2× / 4×` zoom.
- **Audit-Ready Exports:** Shared canonical CSV, print-ready HTML/PDF audit report (with
  optional local session reviewer notes), and machine-readable JSON bundle.
- **Zero-Friction Pipeline Check:** Optional procedural synthetic phantom patches (explicitly
  badged `SYNTHETIC PHANTOM · NOT REAL MICROSCOPY`) so reviewers without local SMIDS/HuSHeM
  files can verify the pipeline immediately.

## Run locally (single process — production static build)

```bash
pip install -e ".[demo]"
spermtriage fetch-weights
cd demo/web && npm install && npm run build:export && cd ../..
SPERMTRIAGE_STATIC_DIR=demo/web/out uvicorn demo.api.main:app --host 127.0.0.1 --port 7860
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Run locally (hot-reload development)

```bash
# Terminal 1: FastAPI backend on :8000
uvicorn demo.api.main:app --reload --port 8000

# Terminal 2: Next.js dev server on :3000 (proxies /api/* to :8000)
cd demo/web && npm run dev
```

## Run with Docker / Hugging Face Spaces (Docker SDK)

```bash
docker compose -f demo/docker-compose.yml up --build
```

## Legacy Gradio fallback

The original single-image Gradio script remains available at `demo/app.py` (`python demo/app.py`).

## Notes for reviewers

- **Demo model vs. Paper D:** runs the CPU-feasible `MobileNetV3-Large` fold-0 models from
  `models/registry.yaml`, not the multi-member GPU ensemble `T*` reported in Paper D.
- **HuSHeM behavior:** HuSHeM has no certified threshold (`threshold: null`), so the workbench
  explicitly labels it **UNCERTIFIED** and refers every image rather than silently falling back
  to an uncertified plug-in threshold.
- **Official datasets (CC BY 4.0):** raw HuSHeM and SMIDS microscopy images are not
  redistributed in git. Download official patches via `spermtriage data` or Mendeley Data
  (`10.17632/tt3yj2pf38.3`, `10.17632/6xvdhc9fyb.1`).
