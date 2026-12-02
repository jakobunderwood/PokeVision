"""Real-world evaluation suite and dataset capture helpers."""

from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import time
from typing import Any, Optional

import cv2
import numpy as np

from src.detector import CARD_HEIGHT, CARD_WIDTH
from src.matcher import (
    DEFAULT_DINOV2_INT8_ONNX_PATH,
    DEFAULT_DINOV2_ONNX_PATH,
    DEFAULT_EMBEDDINGS_DIR,
    MIN_CANDIDATE_SCORE,
    STRONG_LOCK_MARGIN,
    STRONG_LOCK_SCORE,
    CardMatcher,
    apply_clahe_lab,
    evaluate_match_acceptance,
    resolve_embedding_paths,
)

DEFAULT_EVAL_DIR = Path("data/eval")
DEFAULT_MANIFEST_PATH = DEFAULT_EVAL_DIR / "manifest.json"
DEFAULT_RESULTS_PATH = DEFAULT_EVAL_DIR / "results.json"

ALL_EVAL_BACKENDS = (
    "openclip",
    "dinov2-pytorch",
    "dinov2-onnx",
    "dinov2-onnx-int8",
)


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> list[dict[str, Any]]:
    """Load evaluation manifest entries from JSON."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Evaluation manifest not found at {manifest_path}. "
            "Capture samples via `POST /dev/eval-capture` (web UI) or "
            "`python main.py eval --add-image <path> --card-id <id> --condition <tag>`."
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "samples" in raw:
        raw = raw["samples"]
    if not isinstance(raw, list):
        raise ValueError(f"Expected list in {manifest_path}, got {type(raw).__name__}")
    return raw


def append_eval_sample(
    image_bgr: np.ndarray,
    card_id: Optional[str],
    condition: str = "clean",
    eval_dir: Path = DEFAULT_EVAL_DIR,
) -> dict[str, Any]:
    """Save a 250x350 BGR crop to data/eval/images/ and append its entry to manifest.json."""
    images_dir = eval_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = eval_dir / "manifest.json"

    norm_id = card_id.strip() if isinstance(card_id, str) and card_id.strip() else None
    cond_clean = (condition or "untagged").strip() or "untagged"

    if image_bgr.shape[0] != CARD_HEIGHT or image_bgr.shape[1] != CARD_WIDTH:
        crop = cv2.resize(
            image_bgr, (CARD_WIDTH, CARD_HEIGHT), interpolation=cv2.INTER_AREA
        )
    else:
        crop = image_bgr

    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    id_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", norm_id or "negative")
    img_path = images_dir / f"{ts_slug}_{id_slug}.jpg"
    cv2.imwrite(str(img_path), crop)

    entry = {
        "image_path": img_path.as_posix(),
        "card_id": norm_id,
        "condition": cond_clean,
    }

    existing: list[dict[str, Any]] = []
    if manifest_path.exists():
        existing = load_manifest(manifest_path)
    existing.append(entry)
    manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return entry


def _suggest_threshold(
    pos_scores: list[float], neg_scores: list[float]
) -> Optional[float]:
    """Suggest an optimal Top-1 cosine threshold separating positives from negatives."""
    if not pos_scores or not neg_scores:
        return None
    max_neg = max(neg_scores)
    min_pos = min(pos_scores)
    if min_pos > max_neg:
        return round(0.5 * (min_pos + max_neg), 4)

    # Search midpoints of sorted unique scores maximizing balanced accuracy (TPR + TNR)/2
    candidates = sorted(set(pos_scores + neg_scores))
    best_thresh = STRONG_LOCK_SCORE
    best_bal = -1.0
    for i in range(len(candidates) - 1):
        t = 0.5 * (candidates[i] + candidates[i + 1])
        tpr = sum(1 for s in pos_scores if s >= t) / len(pos_scores)
        tnr = sum(1 for s in neg_scores if s < t) / len(neg_scores)
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal = bal
            best_thresh = t
    return round(best_thresh, 4)


def _detect_available_backends(
    embeddings_dir: Path,
    onnx_path: Path,
    onnx_int8_path: Path,
    requested: Optional[list[str]] = None,
) -> list[tuple[str, str, str, Optional[float]]]:
    """Return list of (label, model_key, backend_name, disk_size_mb)."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_clip = has_torch and importlib.util.find_spec("open_clip") is not None
    has_timm = has_torch and importlib.util.find_spec("timm") is not None

    clip_emb, _, _, _ = resolve_embedding_paths(embeddings_dir, "clip")
    dino_emb, _, _, _ = resolve_embedding_paths(embeddings_dir, "dinov2")

    available: list[tuple[str, str, str, Optional[float]]] = []
    if clip_emb.exists() and has_clip:
        available.append(("openclip", "clip", "pytorch", None))
    if dino_emb.exists() and has_timm:
        available.append(("dinov2-pytorch", "dinov2", "pytorch", None))
    if dino_emb.exists() and onnx_path.exists():
        mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        available.append(("dinov2-onnx", "dinov2", "onnx", mb))
    if dino_emb.exists() and onnx_int8_path.exists():
        mb_i8 = round(onnx_int8_path.stat().st_size / (1024 * 1024), 2)
        available.append(("dinov2-onnx-int8", "dinov2", "onnx-int8", mb_i8))

    if requested:
        req_set = {r.strip().lower() for r in requested}
        available = [item for item in available if item[0] in req_set]
    return available


def _evaluate_single_backend(
    label: str,
    model_key: str,
    backend_name: str,
    disk_size_mb: Optional[float],
    samples: list[dict[str, Any]],
    embeddings_dir: Path,
    onnx_path: Path,
    onnx_int8_path: Path,
    device_name: str,
    use_clahe: bool,
    use_inner_crop: bool,
    use_ocr: bool,
) -> dict[str, Any]:
    matcher = CardMatcher.from_index(
        embeddings_dir=embeddings_dir,
        model=model_key,
        device_name=device_name,
        backend=backend_name,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
    )

    loaded_crops: list[tuple[dict[str, Any], np.ndarray]] = []
    for entry in samples:
        img_path = Path(entry["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Eval image missing/unreadable: {img_path}")
        if bgr.shape[0] != CARD_HEIGHT or bgr.shape[1] != CARD_WIDTH:
            bgr = cv2.resize(
                bgr, (CARD_WIDTH, CARD_HEIGHT), interpolation=cv2.INTER_AREA
            )
        if use_clahe:
            bgr = apply_clahe_lab(bgr)
        loaded_crops.append((entry, bgr))

    # Warmup pass so one-time initialization does not skew p50/p95
    if loaded_crops:
        matcher.search(
            loaded_crops[0][1],
            top_k=3,
            use_inner_crop=use_inner_crop,
            use_ocr=use_ocr,
        )

    latencies_ms: list[float] = []
    pos_top1_hits = 0
    pos_top3_hits = 0
    pos_locked = 0
    pos_scores: list[float] = []
    pos_margins: list[float] = []
    by_condition: dict[str, dict[str, int]] = {}

    neg_count = 0
    neg_rejected_lock = 0
    neg_rejected_floor = 0
    neg_scores: list[float] = []

    sample_records: list[dict[str, Any]] = []

    for entry, crop in loaded_crops:
        t0 = time.perf_counter()
        matches = matcher.search(
            crop,
            top_k=3,
            use_inner_crop=use_inner_crop,
            use_ocr=use_ocr,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        acc = evaluate_match_acceptance(matches)
        top1 = matches[0] if matches else None
        top1_id = top1.card["id"] if top1 else None
        top1_score = float(top1.score) if top1 else 0.0
        top3_ids = [m.card["id"] for m in matches[:3]]

        gt_id = entry.get("card_id")
        cond = str(entry.get("condition") or "untagged")

        if gt_id is not None:
            is_top1 = top1_id == gt_id
            is_top3 = gt_id in top3_ids
            pos_top1_hits += int(is_top1)
            pos_top3_hits += int(is_top3)
            pos_locked += int(acc.accepted and is_top1)
            pos_scores.append(top1_score)
            pos_margins.append(acc.margin)

            bucket = by_condition.setdefault(
                cond, {"count": 0, "top1": 0, "top3": 0}
            )
            bucket["count"] += 1
            bucket["top1"] += int(is_top1)
            bucket["top3"] += int(is_top3)
        else:
            neg_count += 1
            neg_rejected_lock += int(not acc.accepted)
            neg_rejected_floor += int(top1_score < MIN_CANDIDATE_SCORE)
            neg_scores.append(top1_score)

        sample_records.append(
            {
                "image_path": entry["image_path"],
                "condition": cond,
                "ground_truth_id": gt_id,
                "pred_top1_id": top1_id,
                "pred_top3_ids": top3_ids,
                "top1_score": round(top1_score, 5),
                "margin": round(acc.margin, 5),
                "status": acc.status,
                "latency_ms": round(dt_ms, 2),
            }
        )

    pos_count = len(pos_scores)
    cond_summary = {
        k: {
            "count": v["count"],
            "top1_accuracy": round(v["top1"] / v["count"], 4),
            "top3_accuracy": round(v["top3"] / v["count"], 4),
        }
        for k, v in sorted(by_condition.items())
    }

    p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    suggested_thresh = _suggest_threshold(pos_scores, neg_scores)

    return {
        "backend_label": label,
        "encoder": matcher.model_name,
        "backend": matcher.backend,
        "model_size_mb": disk_size_mb,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "top1_accuracy": round(pos_top1_hits / pos_count, 4) if pos_count else None,
        "top3_accuracy": round(pos_top3_hits / pos_count, 4) if pos_count else None,
        "positive_lock_rate": round(pos_locked / pos_count, 4) if pos_count else None,
        "mean_top1_score": round(float(np.mean(pos_scores)), 4) if pos_scores else None,
        "mean_margin": round(float(np.mean(pos_margins)), 4) if pos_margins else None,
        "min_positive_score": round(min(pos_scores), 4) if pos_scores else None,
        "negative_rejection_rate": (
            round(neg_rejected_lock / neg_count, 4) if neg_count else None
        ),
        "negative_floor_rejection_rate": (
            round(neg_rejected_floor / neg_count, 4) if neg_count else None
        ),
        "max_negative_score": round(max(neg_scores), 4) if neg_scores else None,
        "suggested_threshold": suggested_thresh,
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "by_condition": cond_summary,
        "samples": sample_records,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def format_markdown_report(summary_rows: list[dict[str, Any]]) -> str:
    """Format benchmark summary and per-condition accuracy as Markdown tables."""
    lines = [
        "### PokéVision Evaluation Benchmark",
        "",
        "| Backend | Size (MB) | Top-1 Acc | Top-3 Acc | Mean Score | Mean Margin | Neg Reject | Suggested Thresh | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        size_str = f"{r['model_size_mb']:.1f}" if r["model_size_mb"] is not None else "N/A (PyTorch)"
        lines.append(
            "| "
            + " | ".join(
                [
                    r["backend_label"],
                    size_str,
                    _fmt_pct(r["top1_accuracy"]),
                    _fmt_pct(r["top3_accuracy"]),
                    _fmt_num(r["mean_top1_score"], 3),
                    _fmt_num(r["mean_margin"], 3),
                    _fmt_pct(r["negative_rejection_rate"]),
                    _fmt_num(r["suggested_threshold"], 3),
                    f"{r['latency_p50_ms']:.1f}",
                    f"{r['latency_p95_ms']:.1f}",
                ]
            )
            + " |"
        )

    all_conditions = sorted(
        {c for r in summary_rows for c in r.get("by_condition", {}).keys()}
    )
    if all_conditions:
        lines.extend(
            [
                "",
                "#### Positive Accuracy by Condition",
                "",
                "| Backend | Condition | Samples | Top-1 Acc | Top-3 Acc |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for r in summary_rows:
            for cond in all_conditions:
                b = r["by_condition"].get(cond)
                if b:
                    lines.append(
                        f"| {r['backend_label']} | {cond} | {b['count']} | "
                        f"{_fmt_pct(b['top1_accuracy'])} | {_fmt_pct(b['top3_accuracy'])} |"
                    )

    return "\n".join(lines)


def run_evaluation(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_path: Path = DEFAULT_RESULTS_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    backends: Optional[list[str]] = None,
    device_name: str = "cpu",
    use_clahe: bool = True,
    use_inner_crop: bool = True,
    use_ocr: bool = True,
) -> dict[str, Any]:
    """Run all available backends on manifest.json, print Markdown, and save results.json."""
    samples = load_manifest(manifest_path)
    if not samples:
        raise ValueError(f"Evaluation manifest {manifest_path} contains 0 samples.")

    available = _detect_available_backends(
        embeddings_dir=embeddings_dir,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
        requested=backends,
    )
    if not available:
        raise RuntimeError(
            "No runnable backends found. Build embeddings (`python main.py embed --model dinov2`) "
            "or check `--backends`."
        )

    print(
        f"[eval] Benchmarking {len(available)} backend(s) on {len(samples)} sample(s) "
        f"(device={device_name}, clahe={use_clahe}, inner_crop={use_inner_crop}, ocr={use_ocr})..."
    )

    results_list: list[dict[str, Any]] = []
    for label, model_key, backend_name, disk_mb in available:
        print(f"[eval] Running {label}...")
        res = _evaluate_single_backend(
            label=label,
            model_key=model_key,
            backend_name=backend_name,
            disk_size_mb=disk_mb,
            samples=samples,
            embeddings_dir=embeddings_dir,
            onnx_path=onnx_path,
            onnx_int8_path=onnx_int8_path,
            device_name=device_name,
            use_clahe=use_clahe,
            use_inner_crop=use_inner_crop,
            use_ocr=use_ocr,
        )
        results_list.append(res)

    markdown = format_markdown_report(results_list)
    print("\n" + markdown + "\n")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "manifest_path": manifest_path.as_posix(),
        "sample_count": len(samples),
        "config": {
            "device": device_name,
            "clahe": use_clahe,
            "inner_crop": use_inner_crop,
            "ocr": use_ocr,
            "active_lock_score": STRONG_LOCK_SCORE,
            "active_lock_margin": STRONG_LOCK_MARGIN,
            "active_min_candidate_score": MIN_CANDIDATE_SCORE,
        },
        "backends": results_list,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval] Saved structured benchmark results -> {output_path}")
    return payload
