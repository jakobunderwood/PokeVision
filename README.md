# PokéVision

Real-time Pokémon TCG card identifier built for CPU inference: **5:7 camera framing → LAB CLAHE glare mitigation → DINOv2-small INT8 ONNX Runtime → FAISS cosine retrieval → score-gated RapidOCR corner tie-breaking**, served behind a FastAPI backend and standalone web scanner.

## Architecture

```mermaid
flowchart LR
    A["Webcam / Upload Crop<br/>(5:7 Guide Box → 250×350)"] --> B["LAB L-Channel CLAHE<br/>(glare mitigation)"]
    B --> C["DINOv2 ViT-S/14 INT8 ONNX<br/>(21.9 MB, +6.5% inner-crop blend)"]
    C --> D["FAISS IndexFlatIP<br/>(547 L2-normalized cards)"]
    D --> E{"top1 ≥ 0.58<br/>& margin < 0.05?"}
    E -- "Yes (single upload)" --> F["RapidOCR Corner Number<br/>Tie-Breaker"]
    E -- "No / Live Loop" --> G["Confidence Gating<br/>(LOCKED / BEST_MATCH / SCANNING)"]
    F --> G
```

- **Decoupled core (`src/matcher.py`):** OpenCLIP and DINOv2 (PyTorch, FP32 ONNX, and INT8 ONNX) + FAISS `IndexFlatIP` with optional 180° flip check, 6.5% inner-crop border trim, and **score-gated OCR** (never runs OCR on rejected/empty frames `< 0.58`).
- **Web scanner (`src/api.py`, `web/index.html`):** Single-worker FastAPI service defaulting to `MODEL_BACKEND=onnx-int8`. Live webcam frames poll with `use_ocr=false` (~58 ms median CPU latency), while single-photo uploads and one-click **Try sample** buttons (`web/samples/`) enable gated `use_ocr=true`.

---

## Milestone 6 Benchmark (37 Real Webcam Frames)

Evaluated across `data/eval/manifest.json` (`22` positive: `11` clean, `11` glare; `15` negative: `8` unindexed cards, `7` empty background frames) on CPU with `clahe=True` and `inner_crop=True`:

| Backend | Model Size | Top-1 Acc | Clean Top-1 | Glare Top-1 | Top-3 Acc | Neg Reject | Suggested Thresh | p50 (`--no-ocr`) | p95 (`--no-ocr`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openclip` (ViT-B-32) | PyTorch | 50.0% | 45.5% | 54.5% | 72.7% | 100.0% | 0.550 | 73.8 ms | 101.2 ms |
| `dinov2-pytorch` (ViT-S/14) | PyTorch | 77.3% | 90.9% | 63.6% | 86.4% | 93.3% | 0.628 | 86.7 ms | 99.6 ms |
| `dinov2-onnx` (FP32) | 82.6 MB | 77.3% | 90.9% | 63.6% | 86.4% | 93.3% | 0.628 | 68.1 ms | 70.9 ms |
| **`dinov2-onnx-int8`** | **21.9 MB (3.8× smaller)** | **77.3%** | **100.0%** | 54.5% | **86.4%** | **100.0%** | **0.580** | **58.4 ms** | **63.3 ms** |

**Conditional OCR (`main.py eval`) latency profile:**
- Score gating (`top1_score >= 0.58` and `margin < 0.05`) skips RapidOCR on **7/7 empty frames**, **5/8 unindexed frames**, and confident high-margin matches (`54–119 ms`), running OCR only on close in-catalog candidates (overall 37-sample mixed `p50 = 789.6 ms`, `p95 = 965.4 ms`).

---

## Quickstart

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Windows desktop webcam GUI note: `rapidocr` pulls in `opencv-python-headless`. If running `main.py detect` or `main.py live`, replace it with standard OpenCV: `pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python`.)*

### 2. Data, Embeddings & INT8 Export

The repository already ships the slim DINOv2 INT8 ONNX weights (`21.9 MB`), `catalog.json`, FAISS indexes, and evaluation set. To download the card reference artwork locally (`data/images/`, ~381 MB / 547 PNGs) or rebuild artifacts from scratch:

```powershell
# Download card metadata + reference images (required for local /cards/ thumbnails)
python main.py download

# Build DINOv2 embeddings & FAISS index (incremental when adding sets)
python main.py embed --model dinov2

# Export FP32 ONNX (data/models/dinov2_vits14.onnx) & quantize to INT8 (dinov2_vits14.int8.onnx)
python main.py export-onnx
python main.py quantize-onnx
```

### 3. Evaluate, Serve Web UI, or Run Live CLI

```powershell
# Verify benchmark latency & accuracy across backends
python main.py eval --no-ocr   # Continuous live-scan profile (~58 ms p50 on INT8)
python main.py eval            # Single-photo profile with score-gated RapidOCR

# Start FastAPI web demo (defaults to MODEL_BACKEND=onnx-int8)
python main.py serve
# Open http://localhost:8000 — click "Try sample", upload a photo, or Start camera

# Optional: desktop OpenCV live webcam window
python main.py live --camera 0 --model dinov2 --backend onnx-int8
```

### 4. Slim Inference Container (Docker)

Builds using `requirements-serve.txt` (no PyTorch or desktop GUI dependencies; defaults to `MODEL_BACKEND=onnx-int8`):

```powershell
docker build -t pokevision-serve .
docker run --rm -p 8000:8000 -v "${PWD}/data:/app/data" pokevision-serve
```

Optional environment variables:
- `MODEL_BACKEND=onnx-int8` (or `onnx` / `pytorch`)
- `ALLOWED_ORIGINS=https://jakobunderwood.dev` (CORS allowlist for portfolio hosting)
- `POKEVISION_DEV_EVAL=0` (disables `/dev/eval-capture` in production; default `0` in `Dockerfile`)

---

## Project Structure

```text
pokevision/
├── main.py                 # CLI entry point (download, embed, export-onnx, quantize-onnx, verify, eval, detect, live, serve)
├── requirements.txt        # Full dev / export / evaluation dependencies
├── requirements-serve.txt  # Slim CPU inference dependencies (FastAPI + ONNX Runtime + FAISS + RapidOCR)
├── Dockerfile              # Non-root python:3.12-slim serving container
├── web/
│   ├── index.html          # Portfolio-styled scanner UI, live Guide Box & collection log
│   └── samples/            # 3 real webcam crops for one-click "Try sample" testing
├── src/
│   ├── api.py              # FastAPI endpoints (/health, /identify, /cards, /samples)
│   ├── data.py             # Card metadata & image downloader (pokemon-tcg-data + TCGdex)
│   ├── detector.py         # Classical OpenCV detector & 250×350 perspective warp
│   ├── eval.py             # Evaluation harness & data/eval/manifest.json manager
│   ├── matcher.py          # OpenCLIP / DINOv2 (PyTorch, ONNX, INT8) + FAISS retriever
│   └── ocr.py              # Conditional RapidOCR bottom-corner collector number parser
└── data/
    ├── catalog.json        # Indexed card metadata aligned with FAISS rows
    ├── embeddings/         # Precomputed FAISS IndexFlatIP & .npy embeddings
    ├── models/             # Quantized dinov2_vits14.int8.onnx (FP32 .onnx gitignored)
    └── eval/               # 37-sample real-world benchmark manifest, crops & results.json
```
