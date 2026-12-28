"""FastAPI backend for the SpermTriage enterprise web workbench.

Reuses ``spermtriage.inference`` verbatim (preprocessing, temperature scaling, SGR certified
referral, split-conformal LAC prediction sets, Grad-CAM, CSV and HTML audit reports).
All uploaded images are processed strictly in memory and are never written to disk.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from spermtriage import __version__
from spermtriage.data.images import MAX_SIDE, MIN_SIDE, ImageValidationError, square_resize
from spermtriage.inference.fetch import fetch_model_weights
from spermtriage.inference.model_registry import INTENDED_USE, ModelRegistry, RegisteredModel
from spermtriage.inference.predictor import AUTO, REFER, Prediction, Predictor

from .phantom import PHANTOM_PRESETS, generate_phantom
from .schemas import (
    ConformalPolicyOut,
    ExportRequest,
    GradcamResponse,
    ModelsResponse,
    ModelSummaryOut,
    PredictionPayload,
    SelectivePolicyOut,
)

log = logging.getLogger(__name__)

PRIVACY_NOTICE = (
    "Uploaded images are processed strictly in memory for the current request and are "
    "never stored, logged, or redistributed."
)
DEMO_PROVENANCE_NOTICE = (
    "Demo model: CPU-feasible MobileNetV3-Large (fold 0) from the main reliability study "
    "(models/registry.yaml) — NOT the multi-member GPU ensemble T* evaluated in Paper D."
)
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_BATCH_FILES = 200


def default_registry_path() -> Path:
    env = os.environ.get("SPERMTRIAGE_REGISTRY")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / "registry.yaml"


def _load_registry(registry_path: Path | None = None) -> ModelRegistry:
    return ModelRegistry.load(registry_path or default_registry_path())


@lru_cache(maxsize=6)
def get_predictor(model_id: str, registry_path_str: str | None = None) -> Predictor:
    reg = _load_registry(Path(registry_path_str) if registry_path_str else None)
    entry = reg.get(model_id)
    if not entry.resolved_weights().exists():
        fetch_model_weights(entry)
    return Predictor.from_registry(reg, model_id, pretrained_backbone=False)


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    if arr.ndim == 2:
        Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    else:
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_upload_bytes(raw: bytes, filename: str) -> tuple[np.ndarray, int, int]:
    if len(raw) > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"{filename}: file size exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit"
        )
    if not raw:
        raise ImageValidationError(f"{filename}: empty file")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
                raise ImageValidationError(
                    f"Image size {w}x{h} is outside {MIN_SIDE}-{MAX_SIDE} px"
                )
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Cannot decode image '{filename}': {exc}") from exc
    return arr, w, h


def _predict_array(
    predictor: Predictor,
    arr: np.ndarray,
    filename: str,
    *,
    include_gradcam: bool = False,
    width: int | None = None,
    height: int | None = None,
    synthetic_phantom: bool = False,
) -> PredictionPayload:
    t0 = time.perf_counter()
    res = predictor.predict(arr, explain=include_gradcam)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    pre_b64: str | None = None
    cam_b64: str | None = None
    if not res.error:
        try:
            rgb = Predictor._normalize_array(arr)
            pre = square_resize(rgb, predictor.entry.image_size)
            pre_b64 = _encode_png_b64(pre)
            if include_gradcam and res.explanation is not None:
                cam_u8 = np.clip(np.asarray(res.explanation) * 255.0, 0, 255).astype(np.uint8)
                cam_b64 = _encode_png_b64(cam_u8)
        except ImageValidationError:
            pass

    return PredictionPayload(
        id=uuid.uuid4().hex[:12],
        filename=filename,
        model_id=res.model_id,
        model_version=res.model_version,
        software_version=__version__,
        label=res.label,
        probabilities=dict(res.probabilities),
        calibrated_confidence=res.calibrated_confidence,
        prediction_set=list(res.prediction_set),
        defer=res.defer,
        decision=res.decision,
        reason=res.reason,
        error=res.error,
        latency_ms=latency_ms,
        image_width=width or int(arr.shape[1]),
        image_height=height or int(arr.shape[0]),
        preprocessed_png_b64=pre_b64,
        gradcam_png_b64=cam_b64,
        synthetic_phantom=synthetic_phantom,
    )


def _error_payload(entry: RegisteredModel, filename: str, message: str) -> PredictionPayload:
    return PredictionPayload(
        id=uuid.uuid4().hex[:12],
        filename=filename,
        model_id=entry.id,
        model_version=entry.version,
        software_version=__version__,
        defer=True,
        decision="Error",
        reason="Invalid input",
        error=message,
    )


def _model_summary(entry: RegisteredModel) -> ModelSummaryOut:
    return ModelSummaryOut(
        id=entry.id,
        display_name=entry.display_name,
        version=entry.version,
        dataset=entry.dataset,
        classes=list(entry.classes),
        backbone=entry.backbone,
        timm_name=entry.timm_name,
        mode=entry.mode,
        image_size=entry.image_size,
        preprocessing=entry.preprocessing,
        temperature=entry.temperature,
        selective=SelectivePolicyOut(
            score=entry.selective.score,
            threshold=entry.selective.threshold,
            target_accuracy=entry.selective.target_accuracy,
            delta=entry.selective.delta,
            method=entry.selective.method,
            certified=entry.selective.certified,
        ),
        conformal=ConformalPolicyOut(
            method=entry.conformal.method,
            alpha=entry.conformal.alpha,
            threshold=list(entry.conformal.threshold),
        ),
        weights_sha256=entry.weights_sha256,
        weights_available=entry.resolved_weights().exists(),
        source_run=entry.source_run,
        source_commit=entry.source_commit,
        metrics=dict(entry.metrics),
        intended_use=entry.intended_use,
    )


def _resolve_predictor(
    model_id: str,
    predictor_override: dict[str, Predictor] | None = None,
    registry_path: Path | None = None,
) -> Predictor:
    if predictor_override and model_id in predictor_override:
        return predictor_override[model_id]
    try:
        return get_predictor(model_id, str(registry_path) if registry_path else None)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_id}' unavailable: {exc}. Run `spermtriage fetch-weights`.",
        ) from exc


def create_app(
    *,
    registry_path: Path | None = None,
    predictor_override: dict[str, Predictor] | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="SpermTriage Enterprise Workbench API",
        version=__version__,
        description=(
            "In-memory calibrated sperm morphology classification with SGR certified referral "
            "and split-conformal prediction sets. Research decision support only."
        ),
    )

    cors_origins = os.environ.get(
        "SPERMTRIAGE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cors_origins if o.strip()],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def no_store_api_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["X-SpermTriage-Privacy"] = "in-memory-only"
        return response

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        reg = _load_registry(registry_path)
        return {
            "status": "ok",
            "software_version": __version__,
            "models_registered": len(reg.models),
            "in_memory_only": True,
        }

    @app.get("/api/models", response_model=ModelsResponse)
    async def list_models() -> ModelsResponse:
        if predictor_override:
            models = [_model_summary(p.entry) for p in predictor_override.values()]
        else:
            reg = _load_registry(registry_path)
            models = [_model_summary(m) for m in reg.models]
        return ModelsResponse(
            software_version=__version__,
            intended_use=INTENDED_USE,
            privacy_notice=PRIVACY_NOTICE,
            provenance_notice=DEMO_PROVENANCE_NOTICE,
            models=models,
        )

    @app.get("/api/phantoms")
    async def list_phantoms() -> dict[str, Any]:
        return {
            "notice": (
                "Procedural synthetic phantoms for pipeline verification only "
                "— NOT real microscopy."
            ),
            "presets": [{"id": k, **v} for k, v in PHANTOM_PRESETS.items()],
        }

    @app.post("/api/phantom/{preset}", response_model=PredictionPayload)
    async def predict_phantom(
        preset: str,
        model_id: Annotated[str, Form()],
        include_gradcam: Annotated[bool, Form()] = True,
    ) -> PredictionPayload:
        if preset not in PHANTOM_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown phantom preset '{preset}'")
        predictor = _resolve_predictor(model_id, predictor_override, registry_path)
        arr = generate_phantom(preset, size=predictor.entry.image_size)
        return _predict_array(
            predictor,
            arr,
            PHANTOM_PRESETS[preset]["filename"],
            include_gradcam=include_gradcam,
            synthetic_phantom=True,
        )

    @app.post("/api/predict", response_model=PredictionPayload)
    async def predict_single(
        file: Annotated[UploadFile, File()],
        model_id: Annotated[str, Form()],
        include_gradcam: Annotated[bool, Form()] = False,
    ) -> PredictionPayload:
        predictor = _resolve_predictor(model_id, predictor_override, registry_path)
        filename = Path(file.filename or "upload.png").name
        raw = await file.read()
        try:
            arr, w, h = _decode_upload_bytes(raw, filename)
        except ImageValidationError as exc:
            return _error_payload(predictor.entry, filename, str(exc))
        return _predict_array(
            predictor,
            arr,
            filename,
            include_gradcam=include_gradcam,
            width=w,
            height=h,
        )

    @app.post("/api/predict/batch")
    async def predict_batch(
        files: Annotated[list[UploadFile], File()],
        model_id: Annotated[str, Form()],
        include_gradcam: Annotated[bool, Form()] = False,
    ) -> StreamingResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No image files provided")
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds maximum of {MAX_BATCH_FILES} files per request",
            )
        predictor = _resolve_predictor(model_id, predictor_override, registry_path)
        # Read bytes into memory up front before closing request upload handles.
        buffered: list[tuple[str, bytes]] = [
            (Path(f.filename or f"cell_{idx + 1}.png").name, await f.read())
            for idx, f in enumerate(files)
        ]
        total = len(buffered)

        async def event_stream() -> AsyncIterator[bytes]:
            yield (json.dumps({"type": "start", "total": total}) + "\n").encode("utf-8")
            n_auto = 0
            n_refer = 0
            n_err = 0
            for idx, (filename, raw) in enumerate(buffered):
                try:
                    arr, w, h = _decode_upload_bytes(raw, filename)
                    payload = _predict_array(
                        predictor,
                        arr,
                        filename,
                        include_gradcam=include_gradcam,
                        width=w,
                        height=h,
                    )
                except ImageValidationError as exc:
                    payload = _error_payload(predictor.entry, filename, str(exc))
                if payload.decision == AUTO:
                    n_auto += 1
                elif payload.decision == REFER:
                    n_refer += 1
                else:
                    n_err += 1
                evt = {
                    "type": "item",
                    "index": idx,
                    "total": total,
                    "payload": payload.model_dump(),
                }
                yield (json.dumps(evt) + "\n").encode("utf-8")
            done = {
                "type": "done",
                "summary": {
                    "total": total,
                    "auto": n_auto,
                    "refer": n_refer,
                    "errors": n_err,
                },
            }
            yield (json.dumps(done) + "\n").encode("utf-8")

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @app.post("/api/gradcam", response_model=GradcamResponse)
    async def compute_gradcam(
        file: Annotated[UploadFile, File()],
        model_id: Annotated[str, Form()],
    ) -> GradcamResponse:
        predictor = _resolve_predictor(model_id, predictor_override, registry_path)
        filename = Path(file.filename or "cell.png").name
        raw = await file.read()
        try:
            arr, _, _ = _decode_upload_bytes(raw, filename)
        except ImageValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        t0 = time.perf_counter()
        res = predictor.predict(arr, explain=True)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res.error or res.explanation is None:
            raise HTTPException(status_code=422, detail=res.error or "Grad-CAM unavailable")
        cam_u8 = np.clip(np.asarray(res.explanation) * 255.0, 0, 255).astype(np.uint8)
        return GradcamResponse(
            model_id=res.model_id,
            label=res.label,
            gradcam_png_b64=_encode_png_b64(cam_u8),
            latency_ms=latency_ms,
        )

    def _to_predictions(req: ExportRequest) -> list[Prediction]:
        return [
            Prediction(
                source=r.filename,
                model_id=r.model_id,
                model_version=r.model_version,
                label=r.label,
                probabilities=dict(r.probabilities),
                calibrated_confidence=r.calibrated_confidence,
                prediction_set=list(r.prediction_set),
                defer=r.defer,
                reason=r.reason,
                error=r.error,
            )
            for r in req.rows
        ]

    @app.post("/api/export/csv")
    async def export_csv(req: ExportRequest) -> Response:
        predictor = _resolve_predictor(req.model_id, predictor_override, registry_path)
        csv_text = predictor.render_csv(
            _to_predictions(req),
            reviewer_notes=req.reviewer_notes or None,
            reviewed_flags=req.reviewed_flags or None,
        )
        disp = f'attachment; filename="spermtriage_{req.model_id}.csv"'
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": disp},
        )

    @app.post("/api/export/report")
    async def export_report(req: ExportRequest) -> Response:
        predictor = _resolve_predictor(req.model_id, predictor_override, registry_path)
        html_text = predictor.render_html_report(
            _to_predictions(req),
            reviewer_notes=req.reviewer_notes or None,
            reviewed_flags=req.reviewed_flags or None,
        )
        disp = f'attachment; filename="spermtriage_report_{req.model_id}.html"'
        return Response(
            content=html_text,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": disp},
        )

    resolved_static = static_dir or (
        Path(os.environ["SPERMTRIAGE_STATIC_DIR"])
        if os.environ.get("SPERMTRIAGE_STATIC_DIR")
        else None
    )
    if resolved_static and resolved_static.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="static")

    return app


app = create_app()
