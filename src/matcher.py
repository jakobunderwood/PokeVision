"""Stage 3: Multi-encoder (OpenCLIP / DINOv2), FAISS indexing, ONNX backend & OCR tie-breaker."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Optional, Union

import cv2
import faiss
import numpy as np
from PIL import Image, ImageOps

from src.ocr import CornerOCR, matches_candidate_number

DEFAULT_MODEL_KEY = "clip"
DEFAULT_MODEL_NAME = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"
DINOV2_TIMM_MODEL = "vit_small_patch14_dinov2"
DEFAULT_CATALOG_PATH = Path("data/catalog.json")
DEFAULT_EMBEDDINGS_DIR = Path("data/embeddings")
DEFAULT_DINOV2_ONNX_PATH = Path("data/models/dinov2_vits14.onnx")
DEFAULT_DINOV2_INT8_ONNX_PATH = Path("data/models/dinov2_vits14.int8.onnx")

_DINOV2_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DINOV2_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ImageInput = Union[Image.Image, np.ndarray]


@dataclass
class MatchResult:
    """Single nearest-neighbor retrieval result."""

    rank: int
    score: float
    card: dict[str, Any]
    orientation: int = 0
    ocr_triggered: bool = False
    ocr_matched: bool = False
    ocr_numbers: list[str] = field(default_factory=list)


def normalize_model_key(model: Optional[str]) -> str:
    """Normalize user model flag ('clip' or 'dinov2')."""
    if not model:
        return DEFAULT_MODEL_KEY
    key = model.strip().lower()
    if key in ("dinov2", "dinov2_vits14", "vit_small_patch14_dinov2"):
        return "dinov2"
    return "clip"


def resolve_embedding_paths(
    embeddings_dir: Path, model: Optional[str] = None
) -> tuple[Path, Path, Path, str]:
    """Return (embeddings_npy_path, index_json_path, faiss_index_path, encoder_type)."""
    enc = normalize_model_key(model)
    if enc == "dinov2":
        return (
            embeddings_dir / "embeddings_dinov2.npy",
            embeddings_dir / "index_dinov2.json",
            embeddings_dir / "dinov2.index",
            "dinov2",
        )
    return (
        embeddings_dir / "embeddings.npy",
        embeddings_dir / "index.json",
        embeddings_dir / "clip.index",
        "clip",
    )


def resolve_backend(
    encoder_type: str,
    backend: str = "auto",
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
) -> str:
    """Select 'onnx', 'onnx-int8', or 'pytorch' based on model support and files."""
    choice = (backend or "auto").strip().lower()
    if choice not in ("auto", "pytorch", "onnx", "onnx-int8"):
        raise ValueError(
            f"Unknown backend '{backend}'. Choose auto, pytorch, onnx, or onnx-int8."
        )

    if encoder_type == "dinov2":
        if choice == "onnx-int8":
            if not onnx_int8_path.exists():
                raise FileNotFoundError(
                    f"INT8 ONNX model not found at {onnx_int8_path}. "
                    "Run `python main.py quantize-onnx` first."
                )
            return "onnx-int8"
        if choice == "onnx":
            if not onnx_path.exists():
                raise FileNotFoundError(
                    f"ONNX model not found at {onnx_path}. "
                    "Run `python main.py export-onnx` first."
                )
            return "onnx"
        if choice == "auto":
            if onnx_path.exists():
                return "onnx"
            if onnx_int8_path.exists():
                return "onnx-int8"
        return "pytorch"

    if choice in ("onnx", "onnx-int8"):
        raise ValueError(
            f"Backend '{choice}' is currently supported only for --model dinov2."
        )
    return "pytorch"


def select_device(preferred: Optional[str] = None) -> str:
    """Auto-detect CUDA, Apple MPS, or CPU without requiring torch at import time."""
    if preferred:
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def to_pil_rgb(image: ImageInput) -> Image.Image:
    """Convert a PIL Image or OpenCV BGR ndarray into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image, mode="L").convert("RGB")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def pad_to_square(
    image: Image.Image, fill: tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """Letterbox-pad a portrait card image to square before ViT center-cropping."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    return ImageOps.pad(image, (side, side), color=fill, centering=(0.5, 0.5))


def make_inner_crop(image: Image.Image, trim_frac: float = 0.065) -> Image.Image:
    """Trim outer edges (~6.5%) to reduce fingers/background peeking inside guide borders."""
    w, h = image.size
    dx = max(1, int(round(w * trim_frac)))
    dy = max(1, int(round(h * trim_frac)))
    if (w - 2 * dx) < 32 or (h - 2 * dy) < 32:
        return image
    return image.crop((dx, dy, w - dx, h - dy))


def apply_clahe_lab(
    bgr_crop: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply gentle CLAHE on the LAB L-channel to mitigate glare and uneven lighting."""
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


STRONG_LOCK_SCORE = 0.60
STRONG_LOCK_MARGIN = 0.035
MIN_CANDIDATE_SCORE = 0.58


@dataclass
class MatchAcceptance:
    """Acceptance classification derived from Milestone 4 thresholds."""

    status: str  # "LOCKED" | "BEST_MATCH" | "SCANNING"
    accepted: bool
    status_label: str
    margin: float


def evaluate_match_acceptance(matches: list[MatchResult]) -> MatchAcceptance:
    """Apply Milestone 4's score/margin threshold without fabricating calibrated probabilities."""
    if not matches:
        return MatchAcceptance(
            status="SCANNING",
            accepted=False,
            status_label="No matches found",
            margin=0.0,
        )

    top1 = matches[0]
    top2_score = matches[1].score if len(matches) > 1 else 0.0
    margin = float(top1.score - top2_score)

    if top1.score >= STRONG_LOCK_SCORE and margin >= STRONG_LOCK_MARGIN:
        return MatchAcceptance(
            status="LOCKED",
            accepted=True,
            status_label="Locked match",
            margin=margin,
        )
    if top1.score >= MIN_CANDIDATE_SCORE:
        return MatchAcceptance(
            status="BEST_MATCH",
            accepted=False,
            status_label="Best match — confirm or tilt to reduce glare",
            margin=margin,
        )
    return MatchAcceptance(
        status="SCANNING",
        accepted=False,
        status_label="Scanning — center card inside 5:7 guide",
        margin=margin,
    )


def _preprocess_dinov2_batch(images: list[Image.Image]) -> np.ndarray:
    """Pure Pillow+NumPy 224x224 bicubic ImageNet normalization (torch-free)."""
    batch = np.empty((len(images), 3, 224, 224), dtype=np.float32)
    for idx, im in enumerate(images):
        sq = pad_to_square(im)
        resized = sq.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - _DINOV2_MEAN) / _DINOV2_STD
        batch[idx] = np.transpose(arr, (2, 0, 1))
    return batch


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def load_vision_encoder(
    model: str = DEFAULT_MODEL_KEY,
    pretrained: Optional[str] = None,
    device: Optional[str] = None,
    backend: str = "auto",
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
) -> tuple[
    Callable[[list[Image.Image]], np.ndarray],
    str,
    dict[str, str],
]:
    """Load OpenCLIP or DINOv2 (PyTorch or ONNX/INT8 Runtime) and return batch encoder."""
    enc_type = normalize_model_key(model)
    resolved_backend = resolve_backend(
        enc_type,
        backend=backend,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
    )

    if enc_type == "dinov2" and resolved_backend in ("onnx", "onnx-int8"):
        import onnxruntime as ort

        dev = str(device or "cpu")
        if device is None and "CUDAExecutionProvider" in ort.get_available_providers():
            dev = "cuda"

        active_onnx_path = (
            onnx_int8_path if resolved_backend == "onnx-int8" else onnx_path
        )
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if dev.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        session = ort.InferenceSession(
            str(active_onnx_path), sess_options=sess_opts, providers=providers
        )
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        def encode_images_onnx(images: list[Image.Image]) -> np.ndarray:
            batch_np = _preprocess_dinov2_batch(images)
            feats = session.run([output_name], {input_name: batch_np})[0]
            return _l2_normalize_rows(np.asarray(feats, dtype=np.float32))

        meta = {
            "encoder_type": "dinov2",
            "model_name": "dinov2_vits14",
            "pretrained": f"{resolved_backend}:{active_onnx_path.as_posix()}",
            "backend": resolved_backend,
        }
        return encode_images_onnx, dev, meta

    dev = str(device or select_device())
    if enc_type == "dinov2":
        import timm
        import torch

        torch_dev = torch.device(dev)
        dino_model = timm.create_model(
            DINOV2_TIMM_MODEL, pretrained=True, num_classes=0, img_size=224
        )
        dino_model = dino_model.to(torch_dev).eval()

        def encode_images_dino_pt(images: list[Image.Image]) -> np.ndarray:
            batch_np = _preprocess_dinov2_batch(images)
            batch = torch.from_numpy(batch_np).to(torch_dev)
            with torch.inference_mode():
                feats = dino_model(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.cpu().numpy().astype(np.float32)

        meta = {
            "encoder_type": "dinov2",
            "model_name": "dinov2_vits14",
            "pretrained": f"timm:{DINOV2_TIMM_MODEL}",
            "backend": "pytorch",
        }
        return encode_images_dino_pt, dev, meta

    import open_clip
    import torch

    torch_dev = torch.device(dev)
    clip_arch = (
        DEFAULT_MODEL_NAME
        if model.strip().lower() in ("clip", "openclip", "vit-b-32", "vit-b/32")
        else model
    )
    clip_pretrained = pretrained or DEFAULT_PRETRAINED
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        clip_arch, pretrained=clip_pretrained
    )
    clip_model = clip_model.to(torch_dev).eval()

    def encode_images_clip(images: list[Image.Image]) -> np.ndarray:
        tensors = [preprocess(pad_to_square(im)) for im in images]
        batch = torch.stack(tensors).to(torch_dev)
        with torch.inference_mode():
            feats = clip_model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    meta = {
        "encoder_type": "clip",
        "model_name": clip_arch,
        "pretrained": clip_pretrained,
        "backend": "pytorch",
    }
    return encode_images_clip, dev, meta


def export_dinov2_onnx(
    output_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    opset: int = 17,
) -> Path:
    """Export DINOv2-small (dinov2_vits14, 224x224) to a self-contained ONNX file."""
    import onnx
    import onnxruntime as ort
    import timm
    import torch

    print(f"[export-onnx] Loading {DINOV2_TIMM_MODEL} (img_size=224) on CPU...")
    model = timm.create_model(
        DINOV2_TIMM_MODEL, pretrained=True, num_classes=0, img_size=224
    )
    model = model.to("cpu").eval()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.onnx")

    print(f"[export-onnx] Exporting ONNX opset={opset} -> {output_path}...")
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(tmp_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["embeddings"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "embeddings": {0: "batch_size"},
            },
            dynamo=False,
        )

    # Inline weights cleanly into one self-contained .onnx file
    onnx_model = onnx.load(str(tmp_path))
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(output_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    tmp_data = Path(f"{tmp_path}.data")
    tmp_data.unlink(missing_ok=True)

    # Numerical parity check against PyTorch
    test_batch = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    with torch.inference_mode():
        pt_out = model(test_batch).numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["embeddings"], {"pixel_values": test_batch.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"[export-onnx] Verified {output_path} ({size_mb:.1f} MB, batch=2 max_abs_diff={max_diff:.2e})"
    )
    return output_path


def quantize_dinov2_onnx(
    input_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    output_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    weight_type: str = "quint8",
    op_types: Optional[list[str]] = None,
) -> Path:
    """Dynamically quantize DINOv2 ONNX weights to INT8 (defaulting to MatMul/Gemm for ViT)."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"FP32 ONNX model not found at {input_path}. "
            "Run `python main.py export-onnx` first."
        )

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    qtype = QuantType.QInt8 if weight_type.lower() == "qint8" else QuantType.QUInt8
    target_ops = ["MatMul", "Gemm"] if op_types is None else op_types

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pre_path = output_path.with_suffix(".pre.onnx")

    print(f"[quantize-onnx] Running quant_pre_process on {input_path}...")
    try:
        quant_pre_process(
            input_model=str(input_path),
            output_model_path=str(pre_path),
            skip_symbolic_shape=False,
        )
    except Exception as exc:
        print(f"[quantize-onnx] Symbolic shape pass fallback ({exc}); retrying with skip_symbolic_shape=True...")
        quant_pre_process(
            input_model=str(input_path),
            output_model_path=str(pre_path),
            skip_symbolic_shape=True,
        )

    print(
        f"[quantize-onnx] Quantizing ({qtype.name}, ops={target_ops or 'ALL'}) -> {output_path}..."
    )
    quantize_dynamic(
        model_input=str(pre_path),
        model_output=str(output_path),
        weight_type=qtype,
        op_types_to_quantize=target_ops if target_ops else None,
    )
    pre_path.unlink(missing_ok=True)

    # Parity & runtime sanity check against FP32 ONNX
    test_np = np.random.default_rng(42).normal(size=(2, 3, 224, 224)).astype(np.float32)
    sess_fp32 = ort.InferenceSession(str(input_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    in_name = sess_fp32.get_inputs()[0].name
    out_name = sess_fp32.get_outputs()[0].name
    fp32_out = _l2_normalize_rows(sess_fp32.run([out_name], {in_name: test_np})[0])
    int8_out = _l2_normalize_rows(sess_int8.run([out_name], {in_name: test_np})[0])
    cos_sim = float(np.mean(np.sum(fp32_out * int8_out, axis=-1)))

    fp32_mb = input_path.stat().st_size / (1024 * 1024)
    int8_mb = output_path.stat().st_size / (1024 * 1024)
    reduction_pct = (1.0 - (int8_mb / max(fp32_mb, 1e-6))) * 100.0
    print(
        f"[quantize-onnx] Size comparison: FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB "
        f"({reduction_pct:.1f}% smaller, FP32-vs-INT8 cosine={cos_sim:.5f})"
    )
    return output_path


def _build_and_save_faiss_index(
    matrix: np.ndarray, faiss_path: Path
) -> faiss.IndexFlatIP:
    """Build an L2-normalized inner-product (cosine) FAISS index and persist to disk."""
    vecs = np.ascontiguousarray(matrix, dtype=np.float32)
    dim = int(vecs.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_path))
    return index


def build_embeddings(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    model_name: str = DEFAULT_MODEL_KEY,
    pretrained: Optional[str] = None,
    batch_size: int = 32,
    device_name: Optional[str] = None,
    backend: str = "auto",
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    force: bool = False,
) -> Path:
    """Encode catalog images, reuse cached vectors when adding sets, and save FAISS index."""
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catalog not found at {catalog_path}. Run `python main.py download` first."
        )

    catalog: list[dict[str, Any]] = json.loads(
        catalog_path.read_text(encoding="utf-8")
    )
    valid_cards = [
        c for c in catalog if c.get("image_path") and Path(c["image_path"]).exists()
    ]
    if not valid_cards:
        raise RuntimeError(f"No valid local card images found in {catalog_path}.")

    emb_path, index_path, faiss_path, enc_key = resolve_embedding_paths(
        embeddings_dir, model_name
    )
    device = select_device(device_name)
    encode_fn, device, meta = load_vision_encoder(
        model=model_name,
        pretrained=pretrained,
        device=device,
        backend=backend,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
    )
    print(
        f"[matcher] Device={device} | Encoder={meta['encoder_type']} ({meta['model_name']}, backend={meta['backend']})"
    )

    # Incremental reuse when adding new sets unless --force is passed
    cached_vecs_by_id: dict[str, np.ndarray] = {}
    if not force and emb_path.exists() and index_path.exists():
        try:
            old_payload = json.loads(index_path.read_text(encoding="utf-8"))
            if old_payload.get("model_name") == meta["model_name"]:
                old_matrix = np.load(emb_path)
                old_cards = old_payload.get("cards", [])
                if len(old_matrix) == len(old_cards):
                    for row_idx, old_card in enumerate(old_cards):
                        cid = str(old_card.get("id", ""))
                        if cid:
                            cached_vecs_by_id[cid] = old_matrix[row_idx]
        except Exception as exc:
            print(f"[matcher] WARN: could not reuse cached embeddings ({exc}); rebuilding.")
            cached_vecs_by_id.clear()

    to_encode: list[dict[str, Any]] = []
    reused_count = 0
    for card in valid_cards:
        if str(card.get("id", "")) in cached_vecs_by_id:
            reused_count += 1
        else:
            to_encode.append(card)

    if reused_count > 0:
        print(
            f"[matcher] Incremental embed ({enc_key}): reusing {reused_count} cached cards, "
            f"encoding {len(to_encode)} new cards..."
        )

    new_vecs_by_id: dict[str, np.ndarray] = {}
    total_new = len(to_encode)
    t0 = time.perf_counter()

    for start in range(0, total_new, batch_size):
        batch_cards = to_encode[start : start + batch_size]
        pil_batch: list[Image.Image] = []
        kept_cards: list[dict[str, Any]] = []
        for card in batch_cards:
            img_path = Path(card["image_path"])
            try:
                with Image.open(img_path) as im:
                    pil_batch.append(im.convert("RGB"))
                    kept_cards.append(card)
            except Exception as exc:
                print(f"[matcher] WARN: skipping {img_path}: {exc}")

        if not pil_batch:
            continue

        feats = encode_fn(pil_batch)
        for card, vec in zip(kept_cards, feats):
            new_vecs_by_id[str(card["id"])] = vec

        done = min(start + batch_size, total_new)
        if done % (batch_size * 4) == 0 or done == total_new:
            print(f"[matcher] Embedded {done}/{total_new} new cards...")

    # Assemble aligned matrix + metadata rows in exact catalog order
    ordered_vectors: list[np.ndarray] = []
    indexed_cards: list[dict[str, Any]] = []
    for card in valid_cards:
        cid = str(card["id"])
        vec = new_vecs_by_id.get(cid)
        if vec is None:
            vec = cached_vecs_by_id.get(cid)
        if vec is not None:
            ordered_vectors.append(vec)
            indexed_cards.append(card)

    if not ordered_vectors:
        raise RuntimeError("Failed to compute embeddings for any card images.")

    matrix = np.ascontiguousarray(np.stack(ordered_vectors, axis=0), dtype=np.float32)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, matrix)
    _build_and_save_faiss_index(matrix, faiss_path)

    index_payload = {
        "encoder_type": meta["encoder_type"],
        "model_name": meta["model_name"],
        "pretrained": meta["pretrained"],
        "embedding_dim": int(matrix.shape[1]),
        "count": len(indexed_cards),
        "faiss_index": faiss_path.as_posix(),
        "cards": indexed_cards,
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(
        f"[matcher] Saved {matrix.shape} embeddings -> {emb_path} & FAISS -> {faiss_path} "
        f"({elapsed:.2f}s, {len(indexed_cards)} cards)"
    )
    return faiss_path


class CardMatcher:
    """FAISS-backed card retriever with OpenCLIP / DINOv2 (PyTorch or ONNX) + Corner OCR."""

    def __init__(
        self,
        embeddings: np.ndarray,
        cards: list[dict[str, Any]],
        faiss_index: Optional[faiss.IndexFlatIP] = None,
        model_name: str = DEFAULT_MODEL_KEY,
        pretrained: Optional[str] = None,
        device: Optional[str] = None,
        backend: str = "auto",
        onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
        onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    ) -> None:
        if len(embeddings) != len(cards):
            raise ValueError(
                f"Embeddings rows ({len(embeddings)}) != card count ({len(cards)})."
            )
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.cards = cards
        if faiss_index is not None:
            self.faiss_index = faiss_index
        else:
            idx = faiss.IndexFlatIP(int(self.embeddings.shape[1]))
            idx.add(self.embeddings)
            self.faiss_index = idx

        self.encode_fn, self.device, meta = load_vision_encoder(
            model=model_name,
            pretrained=pretrained,
            device=device,
            backend=backend,
            onnx_path=onnx_path,
            onnx_int8_path=onnx_int8_path,
        )
        self.encoder_type = meta["encoder_type"]
        self.model_name = meta["model_name"]
        self.pretrained = meta["pretrained"]
        self.backend = meta["backend"]
        self._ocr: Optional[CornerOCR] = None
        self._ocr_lock = threading.Lock()

    def _get_ocr(self) -> CornerOCR:
        with self._ocr_lock:
            if self._ocr is None:
                self._ocr = CornerOCR()
            return self._ocr

    @classmethod
    def from_index(
        cls,
        embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
        model: Optional[str] = None,
        device_name: Optional[str] = None,
        backend: str = "auto",
        onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
        onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    ) -> "CardMatcher":
        emb_path, index_path, faiss_path, enc_key = resolve_embedding_paths(
            embeddings_dir, model
        )
        if not emb_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"Embedding index for '{enc_key}' not found at {emb_path}. "
                f"Run `python main.py embed --model {enc_key}` first."
            )
        embeddings = np.load(emb_path)
        payload = json.loads(index_path.read_text(encoding="utf-8"))

        if faiss_path.exists():
            faiss_index = faiss.read_index(str(faiss_path))
            if faiss_index.ntotal != len(payload["cards"]):
                faiss_index = _build_and_save_faiss_index(embeddings, faiss_path)
        else:
            faiss_index = _build_and_save_faiss_index(embeddings, faiss_path)

        encoder_hint = payload.get("encoder_type") or payload.get(
            "model_name", enc_key
        )
        return cls(
            embeddings=embeddings,
            cards=payload["cards"],
            faiss_index=faiss_index,
            model_name=encoder_hint,
            pretrained=payload.get("pretrained"),
            device=device_name,
            backend=backend,
            onnx_path=onnx_path,
            onnx_int8_path=onnx_int8_path,
        )

    def embed_images(self, images: list[ImageInput]) -> np.ndarray:
        """Encode one or more images into L2-normalized float32 embeddings."""
        pil_images = [to_pil_rgb(im) for im in images]
        return self.encode_fn(pil_images)

    def search(
        self,
        image: ImageInput,
        top_k: int = 3,
        check_flipped: bool = False,
        use_inner_crop: bool = False,
        trim_frac: float = 0.065,
        use_ocr: bool = True,
        force_ocr: bool = False,
        ocr_margin_threshold: float = 0.05,
        ocr_min_score: float = MIN_CANDIDATE_SCORE,
        ocr_boost: float = 0.15,
    ) -> list[MatchResult]:
        """Return top-k nearest cards via FAISS, with conditional Corner OCR tie-breaking."""
        pil_img = to_pil_rgb(image)
        base_views = [(0, pil_img)]
        if check_flipped:
            base_views.append((180, pil_img.rotate(180)))

        if use_inner_crop:
            queries: list[ImageInput] = []
            for _, view in base_views:
                queries.append(view)
                queries.append(make_inner_crop(view, trim_frac=trim_frac))
            raw_vecs = self.embed_images(queries)
            blended = []
            for idx in range(len(base_views)):
                avg = 0.5 * (raw_vecs[2 * idx] + raw_vecs[2 * idx + 1])
                norm = float(np.linalg.norm(avg))
                blended.append(avg / max(norm, 1e-12))
            query_vecs = np.ascontiguousarray(np.stack(blended, axis=0), dtype=np.float32)
        else:
            query_vecs = np.ascontiguousarray(
                self.embed_images([v for _, v in base_views]), dtype=np.float32
            )

        orientations = [deg for deg, _ in base_views]
        k_fetch = min(max(top_k, 5), len(self.cards))

        scores_mat, ids_mat = self.faiss_index.search(query_vecs, k_fetch)
        best_by_card_idx: dict[int, tuple[float, int]] = {}
        for q_idx, orient in enumerate(orientations):
            for score, card_idx in zip(scores_mat[q_idx], ids_mat[q_idx]):
                c_idx = int(card_idx)
                if c_idx < 0:
                    continue
                sc = float(score)
                prev = best_by_card_idx.get(c_idx)
                if prev is None or sc > prev[0]:
                    best_by_card_idx[c_idx] = (sc, orient)

        ranked_raw = sorted(
            best_by_card_idx.items(), key=lambda kv: kv[1][0], reverse=True
        )[:k_fetch]

        candidates = [
            MatchResult(
                rank=i + 1,
                score=sc,
                card=self.cards[c_idx],
                orientation=orient,
            )
            for i, (c_idx, (sc, orient)) in enumerate(ranked_raw)
        ]

        # Conditional Corner OCR Tie-Breaker (never run on rejected/empty frames)
        margin = (
            candidates[0].score - candidates[1].score
            if len(candidates) >= 2
            else 1.0
        )
        should_ocr = force_ocr or (
            use_ocr
            and self.encoder_type == "dinov2"
            and len(candidates) >= 2
            and candidates[0].score >= ocr_min_score
            and margin < ocr_margin_threshold
        )

        if should_ocr and candidates:
            ocr_res = self._get_ocr().read_card_numbers(image)
            for cand in candidates[:5]:
                cand.ocr_triggered = True
                cand.ocr_numbers = ocr_res.numbers
                if matches_candidate_number(
                    ocr_res.numbers, str(cand.card.get("number", ""))
                ):
                    cand.score += ocr_boost
                    cand.ocr_matched = True

            candidates.sort(key=lambda m: m.score, reverse=True)
            for rank, cand in enumerate(candidates, start=1):
                cand.rank = rank

        return candidates[:top_k]


def _simulate_webcam_crop(image_path: Path) -> np.ndarray:
    """Create a 250x350 BGR image with mild blur & brightness shift to mimic webcam input."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    resized = cv2.resize(bgr, (250, 350), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0.7)
    jittered = cv2.convertScaleAbs(blurred, alpha=0.92, beta=12)
    return jittered


def benchmark_dinov2_cpu(
    sample_image: ImageInput,
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    runs: int = 5,
) -> Optional[dict[str, float]]:
    """Compare single-image CPU latency across available DINOv2 backends."""
    if not onnx_path.exists() and not onnx_int8_path.exists():
        return None
    pil_im = to_pil_rgb(sample_image)
    timings: dict[str, float] = {}

    candidates: list[tuple[str, str]] = []
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401

        candidates.append(("PyTorch", "pytorch"))
    except ImportError:
        pass
    if onnx_path.exists():
        candidates.append(("ONNX-FP32", "onnx"))
    if onnx_int8_path.exists():
        candidates.append(("ONNX-INT8", "onnx-int8"))

    for label, b_name in candidates:
        encode_fn, _, _ = load_vision_encoder(
            model="dinov2",
            device="cpu",
            backend=b_name,
            onnx_path=onnx_path,
            onnx_int8_path=onnx_int8_path,
        )
        encode_fn([pil_im])
        t0 = time.perf_counter()
        for _ in range(runs):
            encode_fn([pil_im])
        timings[label] = ((time.perf_counter() - t0) / runs) * 1000.0

    parts = [f"{k}={v:.1f} ms" for k, v in timings.items()]
    if "PyTorch" in timings and "ONNX-FP32" in timings:
        spd = timings["PyTorch"] / max(timings["ONNX-FP32"], 1e-6)
        parts.append(f"ONNX speedup={spd:.2f}x")
    if "PyTorch" in timings and "ONNX-INT8" in timings:
        spd_i8 = timings["PyTorch"] / max(timings["ONNX-INT8"], 1e-6)
        parts.append(f"INT8 speedup={spd_i8:.2f}x")
    print(f"\n[benchmark] DINOv2 CPU ({runs}-run avg, 1 image): " + " | ".join(parts))
    return timings


def _format_match_tags(m: MatchResult) -> str:
    tags = []
    if m.ocr_matched:
        tags.append("OCR BOOST")
    elif m.ocr_triggered:
        nums = ",".join(m.ocr_numbers) if m.ocr_numbers else "none"
        tags.append(f"OCR({nums})")
    return f" [{' | '.join(tags)}]" if tags else ""


def verify_index(
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    model: Optional[str] = None,
    image_path: Optional[Path] = None,
    card_id: Optional[str] = None,
    top_k: int = 3,
    device_name: Optional[str] = None,
    use_inner_crop: bool = False,
    backend: str = "auto",
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    force_ocr: bool = False,
) -> None:
    """Run a nearest-neighbor sanity check, OCR check, and CPU backend benchmark."""
    matcher = CardMatcher.from_index(
        embeddings_dir=embeddings_dir,
        model=model,
        device_name=device_name,
        backend=backend,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
    )
    print(
        f"[verify] Loaded {matcher.encoder_type} ({matcher.model_name}, backend={matcher.backend}): "
        f"{len(matcher.cards)} cards, FAISS ntotal={matcher.faiss_index.ntotal}, "
        f"dim={matcher.embeddings.shape[1]}, device={matcher.device}"
    )

    if image_path is not None:
        with Image.open(image_path) as im:
            rgb_im = im.convert("RGB")
            t0 = time.perf_counter()
            matches = matcher.search(
                rgb_im,
                top_k=top_k,
                check_flipped=True,
                use_inner_crop=use_inner_crop,
                force_ocr=force_ocr,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[verify] Query image: {image_path} ({dt_ms:.1f} ms)")
        for m in matches:
            c = m.card
            print(
                f"  #{m.rank}  score={m.score:.4f}  {c['name']} "
                f"({c['set_name']} {c['set_id']} #{c['number']}, id={c['id']}, rot={m.orientation}°)"
                f"{_format_match_tags(m)}"
            )
        if matcher.encoder_type == "dinov2":
            benchmark_dinov2_cpu(
                rgb_im, onnx_path=onnx_path, onnx_int8_path=onnx_int8_path
            )
        return

    if card_id is not None:
        samples = [c for c in matcher.cards if c["id"] == card_id]
        if not samples:
            raise ValueError(f"Card ID '{card_id}' not found in index.")
    else:
        by_set: dict[str, list[dict[str, Any]]] = {}
        for c in matcher.cards:
            by_set.setdefault(c["set_id"], []).append(c)
        rng = random.Random(42)
        samples = [rng.choice(cards) for cards in by_set.values()]

    bench_sample_path: Optional[Path] = None
    for sample in samples:
        sample_path = Path(sample["image_path"])
        bench_sample_path = bench_sample_path or sample_path
        print(
            f"\n[verify] Ground truth: {sample['name']} "
            f"({sample['set_name']} | {sample['id']} #{sample['number']})"
        )

        with Image.open(sample_path) as im:
            t0 = time.perf_counter()
            clean_matches = matcher.search(
                im,
                top_k=top_k,
                use_inner_crop=use_inner_crop,
                force_ocr=force_ocr,
            )
            clean_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [Clean Reference] ({clean_ms:.1f} ms)")
        for m in clean_matches:
            c = m.card
            marker = " <-- MATCH" if c["id"] == sample["id"] else ""
            print(
                f"    #{m.rank}  score={m.score:.4f}  {c['name']} "
                f"({c['set_id']} #{c['number']}){_format_match_tags(m)}{marker}"
            )

        sim_crop = _simulate_webcam_crop(sample_path)
        t0 = time.perf_counter()
        sim_matches = matcher.search(
            sim_crop,
            top_k=top_k,
            check_flipped=False,
            use_inner_crop=use_inner_crop,
            force_ocr=force_ocr,
        )
        sim_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [Simulated 250x350 Webcam Crop] ({sim_ms:.1f} ms)")
        for m in sim_matches:
            c = m.card
            marker = " <-- MATCH" if c["id"] == sample["id"] else ""
            print(
                f"    #{m.rank}  score={m.score:.4f}  {c['name']} "
                f"({c['set_id']} #{c['number']}){_format_match_tags(m)}{marker}"
            )

    if matcher.encoder_type == "dinov2" and bench_sample_path is not None:
        with Image.open(bench_sample_path) as im:
            benchmark_dinov2_cpu(
                im.convert("RGB"), onnx_path=onnx_path, onnx_int8_path=onnx_int8_path
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build, export, quantize, and verify OpenCLIP or DINOv2 card embeddings."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Precompute embeddings and FAISS index.")
    p_build.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    p_build.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    p_build.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Encoder preset: 'clip' or 'dinov2'.",
    )
    p_build.add_argument("--pretrained", default=None)
    p_build.add_argument("--batch-size", type=int, default=32)
    p_build.add_argument("--device", default=None)
    p_build.add_argument(
        "--backend",
        choices=["auto", "pytorch", "onnx", "onnx-int8"],
        default="auto",
    )
    p_build.add_argument("--force", action="store_true")

    p_export = sub.add_parser("export-onnx", help="Export DINOv2-small to ONNX.")
    p_export.add_argument("--output", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_export.add_argument("--opset", type=int, default=17)

    p_quant = sub.add_parser(
        "quantize-onnx", help="Quantize DINOv2 FP32 ONNX weights to INT8."
    )
    p_quant.add_argument("--input", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_quant.add_argument("--output", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH)
    p_quant.add_argument(
        "--weight-type", choices=["quint8", "qint8"], default="quint8"
    )
    p_quant.add_argument(
        "--full-model",
        action="store_true",
        help="Quantize all supported ops instead of MatMul/Gemm only.",
    )

    p_verify = sub.add_parser("verify", help="Run nearest-neighbor lookup sanity check.")
    p_verify.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    p_verify.add_argument("--model", default=DEFAULT_MODEL_KEY)
    p_verify.add_argument(
        "--backend",
        choices=["auto", "pytorch", "onnx", "onnx-int8"],
        default="auto",
    )
    p_verify.add_argument("--image", type=Path, default=None)
    p_verify.add_argument("--card-id", default=None)
    p_verify.add_argument("--top-k", type=int, default=3)
    p_verify.add_argument("--device", default=None)
    p_verify.add_argument("--inner-crop", action="store_true")
    p_verify.add_argument("--force-ocr", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build":
        build_embeddings(
            catalog_path=args.catalog,
            embeddings_dir=args.embeddings_dir,
            model_name=args.model,
            pretrained=args.pretrained,
            batch_size=args.batch_size,
            device_name=args.device,
            backend=args.backend,
            force=args.force,
        )
    elif args.command == "export-onnx":
        export_dinov2_onnx(output_path=args.output, opset=args.opset)
    elif args.command == "quantize-onnx":
        quantize_dinov2_onnx(
            input_path=args.input,
            output_path=args.output,
            weight_type=args.weight_type,
            op_types=[] if args.full_model else None,
        )
    elif args.command == "verify":
        verify_index(
            embeddings_dir=args.embeddings_dir,
            model=args.model,
            image_path=args.image,
            card_id=args.card_id,
            top_k=args.top_k,
            device_name=args.device,
            use_inner_crop=args.inner_crop,
            backend=args.backend,
            force_ocr=args.force_ocr,
        )


if __name__ == "__main__":
    main()
