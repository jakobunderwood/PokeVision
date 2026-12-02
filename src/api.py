"""FastAPI backend for PokéVision standalone web demo."""

from __future__ import annotations

from contextlib import asynccontextmanager
import importlib.util
import os
from pathlib import Path
import time
from typing import Any, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from starlette.concurrency import run_in_threadpool

from src.detector import CARD_HEIGHT, CARD_WIDTH
from src.eval import DEFAULT_EVAL_DIR, append_eval_sample
from src.matcher import (
    DEFAULT_DINOV2_INT8_ONNX_PATH,
    DEFAULT_DINOV2_ONNX_PATH,
    DEFAULT_EMBEDDINGS_DIR,
    CardMatcher,
    apply_clahe_lab,
    evaluate_match_acceptance,
)

DEFAULT_IMAGES_DIR = Path("data/images")
DEFAULT_WEB_DIR = Path("web")


def _parse_allowed_origins(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _card_image_url(card: dict[str, Any], images_dir: Path) -> Optional[str]:
    raw_path = card.get("image_path")
    if not raw_path:
        return None
    p = Path(str(raw_path))
    try:
        rel = p.resolve().relative_to(images_dir.resolve()).as_posix()
        return f"/cards/{rel}"
    except Exception:
        posix = p.as_posix()
        marker = "data/images/"
        if marker in posix:
            return f"/cards/{posix.split(marker, 1)[1]}"
        return f"/cards/{p.name}"


def _run_identify_sync(
    matcher: CardMatcher,
    images_dir: Path,
    raw_bytes: bytes,
    use_clahe: bool,
    use_ocr: bool,
    use_inner_crop: bool,
    check_flipped: bool,
    top_k: int,
) -> dict[str, Any]:
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Uploaded file could not be decoded as an image.")

    t0 = time.perf_counter()
    if bgr.shape[0] != CARD_HEIGHT or bgr.shape[1] != CARD_WIDTH:
        bgr = cv2.resize(
            bgr, (CARD_WIDTH, CARD_HEIGHT), interpolation=cv2.INTER_AREA
        )
    if use_clahe:
        bgr = apply_clahe_lab(bgr)

    k = max(1, min(5, int(top_k)))
    matches = matcher.search(
        bgr,
        top_k=k,
        check_flipped=check_flipped,
        use_inner_crop=use_inner_crop,
        use_ocr=use_ocr,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    acceptance = evaluate_match_acceptance(matches)

    ocr_triggered = any(m.ocr_triggered for m in matches)
    ocr_matched = any(m.ocr_matched for m in matches)
    ocr_numbers = matches[0].ocr_numbers if matches else []

    candidates = []
    for m in matches:
        c = m.card
        candidates.append(
            {
                "rank": m.rank,
                "id": str(c.get("id", "")),
                "name": str(c.get("name", "Unknown")),
                "set_id": str(c.get("set_id", "")),
                "set_name": str(c.get("set_name", "")),
                "number": str(c.get("number", "")),
                "rarity": str(c.get("rarity", "")),
                "supertype": str(c.get("supertype", "")),
                "hp": str(c.get("hp", "")),
                "types": list(c.get("types") or []),
                "artist": str(c.get("artist", "")),
                "image_url": _card_image_url(c, images_dir),
                "score": round(float(m.score), 5),
                "orientation": int(m.orientation),
                "ocr_triggered": bool(m.ocr_triggered),
                "ocr_matched": bool(m.ocr_matched),
            }
        )

    return {
        "status": acceptance.status,
        "accepted": acceptance.accepted,
        "status_label": acceptance.status_label,
        "score_type": "cosine_similarity",
        "inference_ms": inference_ms,
        "margin": round(acceptance.margin, 5),
        "ocr_triggered": ocr_triggered,
        "ocr_matched": ocr_matched,
        "ocr_numbers": list(ocr_numbers),
        "candidates": candidates,
    }


def create_app(
    model: Optional[str] = None,
    backend: Optional[str] = None,
    embeddings_dir: Optional[Path] = None,
    onnx_path: Optional[Path] = None,
    onnx_int8_path: Optional[Path] = None,
    images_dir: Optional[Path] = None,
    web_dir: Optional[Path] = None,
    eval_dir: Optional[Path] = None,
    allowed_origins: Optional[list[str]] = None,
    dev_eval_enabled: Optional[bool] = None,
) -> FastAPI:
    """Create the FastAPI application with lifespan-managed DINOv2/FAISS resources."""
    cfg_model = model or os.getenv("POKEVISION_MODEL", "dinov2")
    cfg_backend = (
        backend
        or os.getenv("MODEL_BACKEND")
        or os.getenv("POKEVISION_BACKEND", "onnx-int8")
    )
    cfg_embeddings_dir = embeddings_dir or Path(
        os.getenv("POKEVISION_EMBEDDINGS_DIR", str(DEFAULT_EMBEDDINGS_DIR))
    )
    cfg_onnx_path = onnx_path or Path(
        os.getenv("POKEVISION_ONNX_PATH", str(DEFAULT_DINOV2_ONNX_PATH))
    )
    cfg_onnx_int8_path = onnx_int8_path or Path(
        os.getenv("POKEVISION_ONNX_INT8_PATH", str(DEFAULT_DINOV2_INT8_ONNX_PATH))
    )
    cfg_images_dir = images_dir or Path(
        os.getenv("POKEVISION_IMAGES_DIR", str(DEFAULT_IMAGES_DIR))
    )
    cfg_web_dir = web_dir or Path(
        os.getenv("POKEVISION_WEB_DIR", str(DEFAULT_WEB_DIR))
    )
    cfg_eval_dir = eval_dir or Path(
        os.getenv("POKEVISION_EVAL_DIR", str(DEFAULT_EVAL_DIR))
    )
    cfg_dev_eval = (
        dev_eval_enabled
        if dev_eval_enabled is not None
        else os.getenv("POKEVISION_DEV_EVAL", "1").strip() not in ("0", "false", "no")
    )
    cfg_origins = (
        allowed_origins
        if allowed_origins is not None
        else _parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        matcher = CardMatcher.from_index(
            embeddings_dir=cfg_embeddings_dir,
            model=cfg_model,
            backend=cfg_backend,
            onnx_path=cfg_onnx_path,
            onnx_int8_path=cfg_onnx_int8_path,
        )
        app.state.matcher = matcher
        app.state.images_dir = cfg_images_dir
        app.state.web_index_path = cfg_web_dir / "index.html"
        app.state.eval_dir = cfg_eval_dir
        app.state.dev_eval_enabled = cfg_dev_eval
        app.state.ocr_available = importlib.util.find_spec("rapidocr") is not None
        try:
            yield
        finally:
            app.state.matcher = None

    app = FastAPI(
        title="Pokémon Card Scanner API",
        version="0.6.0",
        lifespan=lifespan,
    )

    if cfg_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    if cfg_images_dir.exists():
        app.mount(
            "/cards",
            StaticFiles(directory=str(cfg_images_dir)),
            name="cards",
        )

    samples_dir = cfg_web_dir / "samples"
    if samples_dir.exists():
        app.mount(
            "/samples",
            StaticFiles(directory=str(samples_dir)),
            name="samples",
        )

    @app.get("/", include_in_schema=False)
    async def serve_index():
        index_path: Path = app.state.web_index_path
        if not index_path.exists():
            raise HTTPException(
                status_code=404, detail=f"Frontend not found at {index_path}"
            )
        return FileResponse(index_path)

    @app.get("/health")
    async def health():
        matcher: Optional[CardMatcher] = getattr(app.state, "matcher", None)
        if matcher is None:
            raise HTTPException(status_code=503, detail="Matcher not initialized.")
        return {
            "status": "ok",
            "model": matcher.model_name,
            "encoder_type": matcher.encoder_type,
            "backend": matcher.backend,
            "indexed_cards": len(matcher.cards),
            "faiss_ntotal": int(matcher.faiss_index.ntotal),
            "ocr_available": bool(getattr(app.state, "ocr_available", False)),
            "dev_eval_enabled": bool(getattr(app.state, "dev_eval_enabled", False)),
            "score_type": "cosine_similarity",
        }

    @app.post("/identify")
    async def identify(
        file: UploadFile = File(...),
        use_clahe: bool = Form(True),
        use_ocr: bool = Form(True),
        use_inner_crop: bool = Form(True),
        check_flipped: bool = Form(False),
        top_k: int = Form(3),
    ):
        matcher: Optional[CardMatcher] = getattr(app.state, "matcher", None)
        if matcher is None:
            raise HTTPException(status_code=503, detail="Matcher not initialized.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        try:
            return await run_in_threadpool(
                _run_identify_sync,
                matcher,
                app.state.images_dir,
                raw_bytes,
                use_clahe,
                use_ocr,
                use_inner_crop,
                check_flipped,
                top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/dev/eval-capture")
    async def dev_eval_capture(
        file: UploadFile = File(...),
        card_id: str = Form(""),
        condition: str = Form("clean"),
    ):
        if not getattr(app.state, "dev_eval_enabled", False):
            raise HTTPException(status_code=404, detail="Not found")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise HTTPException(status_code=400, detail="Invalid image upload.")

        entry = await run_in_threadpool(
            append_eval_sample,
            bgr,
            card_id or None,
            condition,
            app.state.eval_dir,
        )
        return {"saved": True, "entry": entry}

    return app


app = create_app()
