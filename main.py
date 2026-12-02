"""PokéVision CLI entry point."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from src.data import DEFAULT_DATA_DIR, DEFAULT_SETS, download_sets
from src.detector import (
    CARD_HEIGHT,
    CARD_WIDTH,
    MODE_NAMES,
    MODE_OTSU,
    CardDetector,
    DetectionResult,
    QuadStabilizer,
    auto_canny_thresholds,
)
from src.eval import (
    DEFAULT_EVAL_DIR,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RESULTS_PATH,
    append_eval_sample,
    run_evaluation,
)
from src.matcher import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_DINOV2_INT8_ONNX_PATH,
    DEFAULT_DINOV2_ONNX_PATH,
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_MODEL_KEY,
    MIN_CANDIDATE_SCORE,
    STRONG_LOCK_MARGIN,
    STRONG_LOCK_SCORE,
    CardMatcher,
    MatchResult,
    apply_clahe_lab,
    build_embeddings,
    export_dinov2_onnx,
    quantize_dinov2_onnx,
    verify_index,
)

DEBUG_WINDOW_NAME = "PokeVision - Stage 1 Detector"
LIVE_WINDOW_NAME = "PokeVision - Live Identifier"


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target_h / float(h)
    target_w = max(1, int(round(w * scale)))
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _draw_panel_header(panel: np.ndarray, text: str, color=(235, 235, 235)) -> None:
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 30), (24, 24, 28), -1)
    cv2.putText(
        panel,
        text,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        color,
        1,
        cv2.LINE_AA,
    )


def _compute_center_roi(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for an optional central card target zone."""
    h, w = frame_shape[:2]
    rw = int(w * 0.58)
    rh = int(h * 0.84)
    x1 = (w - rw) // 2
    y1 = (h - rh) // 2
    return x1, y1, x1 + rw, y1 + rh


def _compute_guide_box(
    frame_shape: tuple[int, ...], height_frac: float = 0.70
) -> tuple[int, int, int, int]:
    """Return centered 2.5:3.5 (x1, y1, x2, y2) guide rectangle (~70% frame height)."""
    h, w = frame_shape[:2]
    card_ratio = CARD_WIDTH / float(CARD_HEIGHT)
    gh = max(1, int(round(h * height_frac)))
    gw = max(1, int(round(gh * card_ratio)))
    if gw > int(w * 0.90):
        gw = max(1, int(round(w * 0.90)))
        gh = max(1, int(round(gw / card_ratio)))
    x1 = (w - gw) // 2
    y1 = (h - gh) // 2
    return x1, y1, x1 + gw, y1 + gh


def crop_guide_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop the guide box and resize it cleanly to 250x350 BGR."""
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    return cv2.resize(crop, (CARD_WIDTH, CARD_HEIGHT), interpolation=cv2.INTER_AREA)


def _draw_guide_box(
    canvas: np.ndarray, box: tuple[int, int, int, int], is_locked: bool
) -> None:
    """Draw centered 2.5:3.5 guide box with crisp corner brackets."""
    x1, y1, x2, y2 = box
    color = (0, 230, 90) if is_locked else (0, 220, 255)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    b = max(14, min((x2 - x1), (y2 - y1)) // 6)
    t = 3
    for (cx, cy), (dx, dy) in [
        ((x1, y1), (1, 1)),
        ((x2, y1), (-1, 1)),
        ((x2, y2), (-1, -1)),
        ((x1, y2), (1, -1)),
    ]:
        cv2.line(canvas, (cx, cy), (cx + dx * b, cy), color, t, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * b), color, t, cv2.LINE_AA)


def _open_camera(camera_index: int, width: Optional[int], height: Optional[int]) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Check camera permissions or try a different --camera index."
        )
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def _draw_quad_overlay(
    canvas: np.ndarray,
    result: Optional[DetectionResult],
    best_contour: Optional[np.ndarray],
    reason: str,
) -> tuple[str, tuple[int, int, int]]:
    if result is not None:
        pts = result.quad_points.astype(np.int32).reshape((-1, 1, 2))
        poly_color = (0, 200, 255) if result.is_held else (0, 230, 80)
        cv2.polylines(canvas, [pts], True, poly_color, 3, cv2.LINE_AA)
        for idx, (px, py) in enumerate(result.quad_points.astype(np.int32)):
            cv2.circle(canvas, (int(px), int(py)), 5, (0, 255, 255), -1)
            cv2.putText(
                canvas,
                str(idx),
                (int(px) + 6, int(py) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return ("CARD HOLD" if result.is_held else "CARD LOCKED"), poly_color

    if best_contour is not None:
        cv2.polylines(
            canvas,
            [best_contour.reshape((-1, 1, 2))],
            True,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    return f"NO CARD ({reason})", (60, 80, 240)


def _build_right_panel(
    panel_h: int,
    result: Optional[DetectionResult],
    save_banner_until: float,
    save_path: Path,
) -> np.ndarray:
    panel_w = 300
    panel = np.full((panel_h, panel_w, 3), 28, dtype=np.uint8)
    _draw_panel_header(panel, f"Warped Crop ({CARD_WIDTH}x{CARD_HEIGHT})")

    x_off = (panel_w - CARD_WIDTH) // 2
    y_off = 40

    if result is not None:
        panel[y_off : y_off + CARD_HEIGHT, x_off : x_off + CARD_WIDTH] = result.warped
        border_color = (0, 200, 255) if result.is_held else (0, 220, 90)
        cv2.rectangle(
            panel,
            (x_off - 1, y_off - 1),
            (x_off + CARD_WIDTH, y_off + CARD_HEIGHT),
            border_color,
            1,
        )
        orient = "Landscape->Upright" if result.is_landscape else "Portrait"
        meta = (
            f"Aspect: {result.aspect_ratio:.2f} | Area: {result.area_ratio * 100:.1f}%"
        )
        cv2.putText(
            panel,
            meta,
            (12, y_off + CARD_HEIGHT + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (160, 240, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Orient: {orient}",
            (12, y_off + CARD_HEIGHT + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (190, 190, 200),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.rectangle(
            panel,
            (x_off, y_off),
            (x_off + CARD_WIDTH, y_off + CARD_HEIGHT),
            (70, 70, 80),
            1,
        )
        cv2.putText(
            panel,
            "No card locked",
            (x_off + 58, y_off + CARD_HEIGHT // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (130, 130, 145),
            1,
            cv2.LINE_AA,
        )

    if time.monotonic() < save_banner_until:
        cv2.putText(
            panel,
            f"Saved: {save_path.as_posix()}",
            (12, panel_h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 230, 110),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "[m] mode [r] ROI [a] auto [s] save [q] quit",
        (6, panel_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (180, 180, 190),
        1,
        cv2.LINE_AA,
    )
    return panel


def run_detect_debug(
    camera_index: int = 0,
    width: Optional[int] = None,
    height: Optional[int] = None,
    save_path: Path = Path("data/debug_crop.jpg"),
    use_roi: bool = False,
) -> None:
    """Open live 3-panel OpenCV debug window for Stage 1 card detection."""
    cap = _open_camera(camera_index, width, height)
    detector = CardDetector()
    stabilizer = QuadStabilizer()

    cv2.namedWindow(DEBUG_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.createTrackbar(
        "Mode 0C/1A/2O", DEBUG_WINDOW_NAME, detector.mode, 2, lambda _v: None
    )
    cv2.createTrackbar(
        "Canny Low", DEBUG_WINDOW_NAME, detector.canny_low, 255, lambda _v: None
    )
    cv2.createTrackbar(
        "Canny High", DEBUG_WINDOW_NAME, detector.canny_high, 255, lambda _v: None
    )
    cv2.createTrackbar(
        "Min Area %", DEBUG_WINDOW_NAME, int(detector.min_area_pct), 60, lambda _v: None
    )

    panel_h = 460
    save_banner_until = 0.0
    roi_enabled = use_roi
    print(
        f"[detect] Webcam {camera_index} opened (default mode: {MODE_NAMES[detector.mode]}). "
        "Hotkeys: [m] mode, [r] center ROI, [a] auto-Canny, [s] save crop, [q] quit."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[detect] WARN: Failed to read frame from camera.")
                break

            mode = cv2.getTrackbarPos("Mode 0C/1A/2O", DEBUG_WINDOW_NAME)
            c_low = cv2.getTrackbarPos("Canny Low", DEBUG_WINDOW_NAME)
            c_high = cv2.getTrackbarPos("Canny High", DEBUG_WINDOW_NAME)
            min_pct = max(1, cv2.getTrackbarPos("Min Area %", DEBUG_WINDOW_NAME))

            detector.mode = mode
            detector.canny_low = c_low
            detector.canny_high = max(c_low + 1, c_high)
            detector.min_area_pct = float(min_pct)

            if roi_enabled:
                x1, y1, x2, y2 = _compute_center_roi(frame.shape)
                detect_input = frame[y1:y2, x1:x2]
                offset = np.array([x1, y1], dtype=np.float32)
            else:
                x1 = y1 = x2 = y2 = 0
                detect_input = frame
                offset = np.zeros(2, dtype=np.float32)

            raw_result, debug_info = detector.detect_with_debug(detect_input)
            if raw_result is not None and roi_enabled:
                raw_result.quad_points = raw_result.quad_points + offset
            if debug_info.best_contour is not None and roi_enabled:
                debug_info.best_contour = (
                    debug_info.best_contour.astype(np.float32) + offset
                ).astype(np.int32)

            result = stabilizer.update(frame, raw_result)

            left = frame.copy()
            if roi_enabled:
                cv2.rectangle(left, (x1, y1), (x2, y2), (180, 180, 60), 2)
            status_text, status_color = _draw_quad_overlay(
                left, result, debug_info.best_contour, debug_info.reason
            )
            left_resized = _resize_to_height(left, panel_h)
            roi_tag = " [ROI]" if roi_enabled else ""
            _draw_panel_header(
                left_resized, f"Webcam{roi_tag} | {status_text}", color=status_color
            )

            mask_bgr = cv2.cvtColor(debug_info.mask, cv2.COLOR_GRAY2BGR)
            mid_resized = _resize_to_height(mask_bgr, panel_h)
            mode_label = MODE_NAMES.get(detector.mode, "Mask")
            if detector.mode == MODE_OTSU:
                mid_title = f"{mode_label} (Auto) | Min {min_pct}%"
            else:
                mid_title = (
                    f"{mode_label} ({detector.canny_low}/{detector.canny_high}) | Min {min_pct}%"
                )
            _draw_panel_header(mid_resized, mid_title)

            right_panel = _build_right_panel(
                panel_h, result, save_banner_until, save_path
            )

            combined = np.hstack([left_resized, mid_resized, right_panel])
            cv2.imshow(DEBUG_WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                next_mode = (detector.mode + 1) % 3
                cv2.setTrackbarPos("Mode 0C/1A/2O", DEBUG_WINDOW_NAME, next_mode)
                stabilizer.reset()
            if key in (ord("r"), ord("R")):
                roi_enabled = not roi_enabled
                stabilizer.reset()
                print(f"[detect] Center ROI: {'ON' if roi_enabled else 'OFF'}")
            if key in (ord("a"), ord("A")):
                auto_low, auto_high = auto_canny_thresholds(detect_input)
                cv2.setTrackbarPos("Canny Low", DEBUG_WINDOW_NAME, auto_low)
                cv2.setTrackbarPos("Canny High", DEBUG_WINDOW_NAME, auto_high)
                print(f"[detect] Auto-Canny -> low={auto_low}, high={auto_high}")
            if key in (ord("s"), ord("S")):
                if result is not None:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_path), result.warped)
                    save_banner_until = time.monotonic() + 1.5
                    print(f"[detect] Saved warped crop -> {save_path}")
                else:
                    print("[detect] No card detected; nothing saved.")

            if cv2.getWindowProperty(DEBUG_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


class AsyncMatcherWorker:
    """Runs OpenCLIP/DINOv2 card matching on a background thread without blocking video."""

    def __init__(
        self, matcher: CardMatcher, top_k: int = 3, use_ocr: bool = True
    ) -> None:
        self._matcher = matcher
        self._top_k = top_k
        self._use_ocr = use_ocr
        self._lock = threading.Lock()
        self._job_event = threading.Event()
        self._stop = False
        self._busy = False
        self._pending_image: Optional[np.ndarray] = None
        self._pending_flip = False
        self._pending_inner_crop = False
        self._latest_result: Optional[tuple[list[MatchResult], float]] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(
        self,
        warped_bgr: np.ndarray,
        check_flipped: bool = False,
        use_inner_crop: bool = False,
    ) -> bool:
        """Queue a crop if the worker is idle; returns False if already running."""
        with self._lock:
            if self._busy or self._stop:
                return False
            self._pending_image = warped_bgr.copy()
            self._pending_flip = check_flipped
            self._pending_inner_crop = use_inner_crop
            self._busy = True
        self._job_event.set()
        return True

    def poll(self) -> Optional[tuple[list[MatchResult], float]]:
        """Consume the newest completed (matches, latency_ms), if any."""
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def _run(self) -> None:
        while True:
            self._job_event.wait()
            self._job_event.clear()
            with self._lock:
                if self._stop:
                    return
                img = self._pending_image
                flip = self._pending_flip
                inner_crop = self._pending_inner_crop
                self._pending_image = None
            if img is None:
                with self._lock:
                    self._busy = False
                continue

            t0 = time.perf_counter()
            matches = self._matcher.search(
                img,
                top_k=self._top_k,
                check_flipped=flip,
                use_inner_crop=inner_crop,
                use_ocr=self._use_ocr,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._latest_result = (matches, dt_ms)
                self._busy = False

    def stop(self) -> None:
        with self._lock:
            self._stop = True
        self._job_event.set()
        self._thread.join(timeout=2.0)


class MatchSmoother:
    """Margin + voting confidence gate for stable, glare-resilient card locks."""

    def __init__(
        self,
        confirm_frames: int = 2,
        strong_score: float = STRONG_LOCK_SCORE,
        strong_margin: float = STRONG_LOCK_MARGIN,
        vote_min_score: float = MIN_CANDIDATE_SCORE,
        unlock_miss_cycles: int = 2,
    ) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.strong_score = strong_score
        self.strong_margin = strong_margin
        self.vote_min_score = vote_min_score
        self.unlock_miss_cycles = max(1, unlock_miss_cycles)
        self.confirmed_card: Optional[dict[str, Any]] = None
        self.confirmed_score: float = 0.0
        self.confirmed_margin: float = 0.0
        self.latest_matches: list[MatchResult] = []
        self.last_latency_ms: float = 0.0
        self._candidate_id: Optional[str] = None
        self._streak: int = 0
        self._low_score_cycles: int = 0

    def reset(self) -> None:
        self.confirmed_card = None
        self.confirmed_score = 0.0
        self.confirmed_margin = 0.0
        self.latest_matches = []
        self._candidate_id = None
        self._streak = 0
        self._low_score_cycles = 0

    @property
    def is_locked(self) -> bool:
        return self.confirmed_card is not None

    @property
    def status_label(self) -> str:
        if self.confirmed_card is not None:
            return "LOCKED"
        return "SCANNING / TILT FOR GLARE"

    def update(self, matches: list[MatchResult], latency_ms: float) -> None:
        self.latest_matches = matches
        self.last_latency_ms = latency_ms
        if not matches:
            return

        top1 = matches[0]
        top2_score = matches[1].score if len(matches) > 1 else 0.0
        margin = top1.score - top2_score

        if top1.score < self.vote_min_score:
            self._candidate_id = None
            self._streak = 0
            self._low_score_cycles += 1
            if self._low_score_cycles >= self.unlock_miss_cycles:
                self.confirmed_card = None
                self.confirmed_score = 0.0
                self.confirmed_margin = 0.0
            return

        self._low_score_cycles = 0
        cid = str(top1.card["id"])
        if cid == self._candidate_id:
            self._streak += 1
        else:
            self._candidate_id = cid
            self._streak = 1

        strong_lock = (
            top1.score >= self.strong_score and margin >= self.strong_margin
        )
        vote_lock = self._streak >= self.confirm_frames

        if strong_lock or vote_lock:
            self.confirmed_card = top1.card
            self.confirmed_score = top1.score
            self.confirmed_margin = margin


def _load_ref_card_cached(
    cache: dict[str, np.ndarray], card: dict[str, Any]
) -> Optional[np.ndarray]:
    cid = str(card["id"])
    if cid in cache:
        return cache[cid]
    img_path = card.get("image_path")
    if not img_path or not Path(img_path).exists():
        return None
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    resized = cv2.resize(img, (CARD_WIDTH, CARD_HEIGHT), interpolation=cv2.INTER_AREA)
    cache[cid] = resized
    return resized


def _truncate_text(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _build_card_slot_panel(
    panel_h: int,
    title: str,
    image: Optional[np.ndarray],
    border_color: tuple[int, int, int],
    placeholder: str,
    footer_lines: list[str],
) -> np.ndarray:
    panel_w = 276
    panel = np.full((panel_h, panel_w, 3), 26, dtype=np.uint8)
    _draw_panel_header(panel, title)

    x_off = (panel_w - CARD_WIDTH) // 2
    y_off = 40
    if image is not None:
        panel[y_off : y_off + CARD_HEIGHT, x_off : x_off + CARD_WIDTH] = image
        cv2.rectangle(
            panel,
            (x_off - 1, y_off - 1),
            (x_off + CARD_WIDTH, y_off + CARD_HEIGHT),
            border_color,
            1,
        )
    else:
        cv2.rectangle(
            panel,
            (x_off, y_off),
            (x_off + CARD_WIDTH, y_off + CARD_HEIGHT),
            (65, 65, 75),
            1,
        )
        cv2.putText(
            panel,
            placeholder,
            (x_off + 36, y_off + CARD_HEIGHT // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (130, 130, 145),
            1,
            cv2.LINE_AA,
        )

    for i, line in enumerate(footer_lines[:3]):
        cv2.putText(
            panel,
            line,
            (12, y_off + CARD_HEIGHT + 22 + i * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (190, 195, 205),
            1,
            cv2.LINE_AA,
        )
    return panel


def log_mismatch_sample(
    crop_bgr: np.ndarray,
    matches: list[MatchResult],
    errors_dir: Path,
    encoder_label: str,
    capture_mode: str,
    clahe_enabled: bool,
    inner_crop_enabled: bool,
    check_flipped: bool,
    status_label: str,
) -> tuple[Path, Path]:
    """Save the exact 250x350 matcher input and Top-3 prediction JSON into data/errors/."""
    errors_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    ts_slug = ts.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    top1_raw = str(matches[0].card["id"]) if matches else "no_match"
    top1_safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", top1_raw)

    stem = f"{ts_slug}_{top1_safe}"
    img_path = errors_dir / f"{stem}.jpg"
    json_path = errors_dir / f"{stem}.json"

    cv2.imwrite(str(img_path), crop_bgr)
    payload = {
        "timestamp": ts.isoformat(timespec="milliseconds"),
        "image_file": img_path.as_posix(),
        "encoder": encoder_label,
        "capture_mode": capture_mode,
        "clahe_enabled": clahe_enabled,
        "inner_crop_enabled": inner_crop_enabled,
        "check_flipped": check_flipped,
        "status": status_label,
        "top3": [
            {
                "rank": m.rank,
                "id": m.card.get("id", ""),
                "name": m.card.get("name", ""),
                "set_id": m.card.get("set_id", ""),
                "set_name": m.card.get("set_name", ""),
                "number": m.card.get("number", ""),
                "score": round(float(m.score), 5),
                "orientation": m.orientation,
            }
            for m in matches
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return img_path, json_path


def _build_info_panel(
    panel_h: int,
    smoother: MatchSmoother,
    encoder_label: str,
    guide_mode: bool,
    clahe_enabled: bool,
    check_flipped: bool,
    banner_text: str,
    banner_until: float,
    banner_color: tuple[int, int, int],
) -> np.ndarray:
    panel_w = 365
    panel = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
    _draw_panel_header(panel, f"Card Match [{encoder_label}]")

    # Prominent status badge pill
    if smoother.is_locked:
        badge_bg = (30, 145, 55)
        badge_fg = (255, 255, 255)
        badge_text = f"LOCKED  ({smoother.confirmed_score:.3f} | +{smoother.confirmed_margin:.3f})"
    else:
        badge_bg = (0, 175, 215)
        badge_fg = (15, 15, 20)
        badge_text = "SCANNING / TILT FOR GLARE"

    cv2.rectangle(panel, (12, 38), (panel_w - 12, 66), badge_bg, -1)
    cv2.putText(
        panel,
        badge_text,
        (20, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        badge_fg,
        2 if smoother.is_locked else 1,
        cv2.LINE_AA,
    )

    y = 90
    card = smoother.confirmed_card
    if card is not None:
        cv2.putText(
            panel,
            _truncate_text(str(card.get("name", "Unknown")), 24),
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 24
        set_line = f"{card.get('set_name', '')} ({card.get('set_id', '')}) #{card.get('number', '')}"
        cv2.putText(
            panel,
            _truncate_text(set_line, 38),
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (140, 225, 255),
            1,
            cv2.LINE_AA,
        )
        y += 20
        rarity = card.get("rarity") or "N/A"
        stype = card.get("supertype") or ""
        hp = f"HP {card['hp']}" if card.get("hp") else ""
        types = "/".join(card.get("types") or [])
        meta_parts = [p for p in (rarity, stype, hp, types) if p]
        cv2.putText(
            panel,
            _truncate_text(" | ".join(meta_parts), 40),
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 205, 215),
            1,
            cv2.LINE_AA,
        )
        y += 18
        artist = card.get("artist") or "Unknown"
        cv2.putText(
            panel,
            _truncate_text(f"Artist: {artist}", 40),
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (165, 170, 180),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            panel,
            "Hold card inside guide box",
            (14, y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (165, 170, 185),
            1,
            cv2.LINE_AA,
        )

    # Top-3 match candidates with confidence bars
    top3_y = 192
    cv2.line(panel, (12, top3_y - 14), (panel_w - 12, top3_y - 14), (55, 55, 65), 1)
    lat_str = f" ({smoother.last_latency_ms:.0f} ms)" if smoother.last_latency_ms > 0 else ""
    cv2.putText(
        panel,
        f"Top-3 Candidates{lat_str}",
        (14, top3_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (230, 230, 240),
        1,
        cv2.LINE_AA,
    )

    for idx in range(3):
        row_y = top3_y + 24 + idx * 66
        if idx < len(smoother.latest_matches):
            m = smoother.latest_matches[idx]
            c = m.card
            is_conf = (
                idx == 0
                and smoother.confirmed_card is not None
                and smoother.confirmed_card["id"] == c["id"]
            )
            bar_color = (
                (0, 220, 90)
                if is_conf
                else ((0, 210, 255) if idx == 0 else (110, 140, 200))
            )
            title = f"#{m.rank} {c['name']}"
            ocr_tag = " [OCR]" if m.ocr_matched else ""
            sub = f"{c['set_id']} #{c['number']} | {m.score:.3f}{ocr_tag}"
            cv2.putText(
                panel,
                _truncate_text(title, 30),
                (14, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (245, 245, 250) if idx == 0 else (195, 200, 210),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                sub,
                (14, row_y + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (165, 175, 190),
                1,
                cv2.LINE_AA,
            )
            bar_w = panel_w - 28
            fill_w = max(2, int(bar_w * max(0.0, min(1.0, m.score))))
            cv2.rectangle(panel, (14, row_y + 24), (14 + bar_w, row_y + 34), (48, 48, 58), -1)
            cv2.rectangle(panel, (14, row_y + 24), (14 + fill_w, row_y + 34), bar_color, -1)
        else:
            cv2.putText(
                panel,
                f"#{idx + 1} ---",
                (14, row_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (90, 95, 105),
                1,
                cv2.LINE_AA,
            )

    if time.monotonic() < banner_until and banner_text:
        cv2.putText(
            panel,
            _truncate_text(banner_text, 44),
            (12, panel_h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            banner_color,
            1,
            cv2.LINE_AA,
        )

    g_tag = "GUIDE" if guide_mode else "AUTO"
    c_tag = "ON" if clahe_enabled else "OFF"
    f_tag = "ON" if check_flipped else "OFF"
    cv2.putText(
        panel,
        f"[g] {g_tag}  [c] CLAHE:{c_tag}  [f] flip:{f_tag}",
        (10, panel_h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (185, 195, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "[e] log err  [m] mask  [r] ROI  [s] save  [q] quit",
        (10, panel_h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (165, 170, 180),
        1,
        cv2.LINE_AA,
    )
    return panel


def run_live_identifier(
    camera_index: int = 0,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    model_key: str = DEFAULT_MODEL_KEY,
    backend: str = "auto",
    onnx_path: Path = DEFAULT_DINOV2_ONNX_PATH,
    onnx_int8_path: Path = DEFAULT_DINOV2_INT8_ONNX_PATH,
    device_name: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    mode: int = MODE_OTSU,
    use_guide: bool = True,
    use_clahe: bool = True,
    use_inner_crop: bool = True,
    use_ocr: bool = True,
    use_roi: bool = False,
    confirm_frames: int = 2,
    check_flipped: bool = False,
    min_area_pct: float = 3.0,
    save_path: Path = Path("data/debug_crop.jpg"),
    errors_dir: Path = Path("data/errors"),
) -> None:
    """Milestone 3/4: Full-speed webcam card pipeline + async FAISS/ONNX/OCR matcher."""
    print(f"[live] Loading matcher index (model={model_key}, backend={backend})...")
    matcher = CardMatcher.from_index(
        embeddings_dir=embeddings_dir,
        model=model_key,
        device_name=device_name,
        backend=backend,
        onnx_path=onnx_path,
        onnx_int8_path=onnx_int8_path,
    )
    if matcher.encoder_type == "dinov2":
        if matcher.backend == "onnx-int8":
            encoder_label = "DINOv2-INT8"
        elif matcher.backend == "onnx":
            encoder_label = "DINOv2-ONNX"
        else:
            encoder_label = "DINOv2-PT"
    else:
        encoder_label = "CLIP"
    print(
        f"[live] Ready ({encoder_label}: {len(matcher.cards)} cards, "
        f"FAISS ntotal={matcher.faiss_index.ntotal}, device={matcher.device}). "
        f"Opening webcam {camera_index}..."
    )

    cap = _open_camera(camera_index, width, height)
    detector = CardDetector(mode=mode, min_area_pct=min_area_pct)
    stabilizer = QuadStabilizer(max_missed_frames=5)
    worker = AsyncMatcherWorker(matcher=matcher, top_k=3, use_ocr=use_ocr)
    smoother = MatchSmoother(confirm_frames=confirm_frames)
    ref_cache: dict[str, np.ndarray] = {}

    cv2.namedWindow(LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)

    panel_h = 460
    guide_mode = use_guide
    clahe_enabled = use_clahe
    inner_crop_enabled = use_inner_crop
    roi_enabled = use_roi
    flip_enabled = check_flipped
    banner_text = ""
    banner_until = 0.0
    banner_color = (0, 230, 110)
    last_submit_time = 0.0
    last_submit_quad: Optional[np.ndarray] = None
    last_submitted_crop: Optional[np.ndarray] = None
    fps_ema = 0.0
    prev_t = time.perf_counter()

    print(
        f"[live] Running in Guide Box mode (encoder={encoder_label}, CLAHE=ON, inner_crop={inner_crop_enabled}). "
        "Hotkeys: [g] Guide/Auto, [c] CLAHE, [e] log error, [f] flip180, [m] mask, [r] ROI, [s] save, [q] quit."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[live] WARN: Failed to read frame from camera.")
                break

            now_t = time.perf_counter()
            dt = max(now_t - prev_t, 1e-6)
            prev_t = now_t
            fps_ema = (0.9 * fps_ema + 0.1 * (1.0 / dt)) if fps_ema > 0 else (1.0 / dt)

            # 1. Non-blocking check for finished async inference
            completed = worker.poll()
            if completed is not None:
                matches, latency_ms = completed
                smoother.update(matches, latency_ms)

            left = frame.copy()
            active_crop: Optional[np.ndarray] = None
            crop_footer: list[str]
            crop_border_color: tuple[int, int, int]

            if guide_mode:
                guide_box = _compute_guide_box(frame.shape, height_frac=0.70)
                raw_crop = crop_guide_box(frame, guide_box)
                active_crop = apply_clahe_lab(raw_crop) if clahe_enabled else raw_crop

                _draw_guide_box(left, guide_box, is_locked=smoother.is_locked)
                status_text = smoother.status_label
                status_color = (0, 230, 90) if smoother.is_locked else (0, 220, 255)
                crop_border_color = status_color
                inner_tag = " + 6.5% Inner" if inner_crop_enabled else ""
                crop_footer = [
                    f"Guide Box{inner_tag}",
                    f"CLAHE (LAB-L): {'ON' if clahe_enabled else 'OFF'}",
                ]

                if not worker.is_busy:
                    now_mono = time.monotonic()
                    if now_mono - last_submit_time >= 0.12:
                        if worker.submit(
                            active_crop,
                            check_flipped=flip_enabled,
                            use_inner_crop=inner_crop_enabled,
                        ):
                            last_submit_time = now_mono
                            last_submitted_crop = active_crop.copy()
            else:
                if roi_enabled:
                    x1, y1, x2, y2 = _compute_center_roi(frame.shape)
                    detect_input = frame[y1:y2, x1:x2]
                    offset = np.array([x1, y1], dtype=np.float32)
                    cv2.rectangle(left, (x1, y1), (x2, y2), (180, 180, 60), 2)
                else:
                    detect_input = frame
                    offset = np.zeros(2, dtype=np.float32)

                raw_result, debug_info = detector.detect_with_debug(detect_input)
                if raw_result is not None and roi_enabled:
                    raw_result.quad_points = raw_result.quad_points + offset
                if debug_info.best_contour is not None and roi_enabled:
                    debug_info.best_contour = (
                        debug_info.best_contour.astype(np.float32) + offset
                    ).astype(np.int32)

                result = stabilizer.update(frame, raw_result)
                status_text, status_color = _draw_quad_overlay(
                    left, result, debug_info.best_contour, debug_info.reason
                )

                if result is None:
                    smoother.reset()
                    last_submit_quad = None
                    last_submitted_crop = None
                    crop_border_color = (0, 220, 255)
                    crop_footer = ["Waiting for card..."]
                else:
                    active_crop = (
                        apply_clahe_lab(result.warped)
                        if clahe_enabled
                        else result.warped
                    )
                    crop_border_color = (
                        (0, 200, 255) if result.is_held else (0, 220, 90)
                    )
                    crop_footer = [
                        f"Aspect: {result.aspect_ratio:.2f} | Area: {result.area_ratio * 100:.1f}%",
                        f"CLAHE: {'ON' if clahe_enabled else 'OFF'} | "
                        + ("Land->Up" if result.is_landscape else "Portrait"),
                    ]

                    if not worker.is_busy and not result.is_held:
                        now_mono = time.monotonic()
                        corners_settled = True
                        if last_submit_quad is not None:
                            shift = float(
                                np.linalg.norm(
                                    result.quad_points - last_submit_quad, axis=1
                                ).mean()
                            )
                            corners_settled = shift < 25.0

                        elapsed_since_last = now_mono - last_submit_time
                        if (not smoother.is_locked and elapsed_since_last >= 0.08) or (
                            corners_settled and elapsed_since_last >= 0.25
                        ):
                            if worker.submit(
                                active_crop,
                                check_flipped=flip_enabled,
                                use_inner_crop=False,
                            ):
                                last_submit_time = now_mono
                                last_submit_quad = result.quad_points.copy()
                                last_submitted_crop = active_crop.copy()

            # Compose 4-panel dashboard
            left_resized = _resize_to_height(left, panel_h)
            if guide_mode:
                mode_badge = "Guide Box"
            else:
                roi_tag = "+ROI" if roi_enabled else ""
                mode_badge = f"Auto:{MODE_NAMES.get(detector.mode, 'Otsu')}{roi_tag}"
            _draw_panel_header(
                left_resized,
                f"Cam [{mode_badge}] {fps_ema:.0f} FPS | {status_text}",
                color=status_color,
            )

            crop_title = (
                f"{'Guide' if guide_mode else 'Warped'} Crop"
                + (" +CLAHE" if clahe_enabled else "")
            )
            crop_panel = _build_card_slot_panel(
                panel_h=panel_h,
                title=crop_title,
                image=active_crop,
                border_color=crop_border_color,
                placeholder="No card locked",
                footer_lines=crop_footer,
            )

            ref_img = (
                _load_ref_card_cached(ref_cache, smoother.confirmed_card)
                if smoother.confirmed_card is not None
                else None
            )
            ref_footer = (
                [
                    f"ID: {smoother.confirmed_card['id']}",
                    f"Score: {smoother.confirmed_score:.3f} (margin +{smoother.confirmed_margin:.3f})",
                ]
                if smoother.confirmed_card is not None
                else ["Tilt slightly to reduce glare"]
            )
            ref_panel = _build_card_slot_panel(
                panel_h=panel_h,
                title="Matched Reference",
                image=ref_img,
                border_color=(0, 230, 90),
                placeholder="Scanning...",
                footer_lines=ref_footer,
            )

            info_panel = _build_info_panel(
                panel_h=panel_h,
                smoother=smoother,
                encoder_label=encoder_label,
                guide_mode=guide_mode,
                clahe_enabled=clahe_enabled,
                check_flipped=flip_enabled,
                banner_text=banner_text,
                banner_until=banner_until,
                banner_color=banner_color,
            )

            combined = np.hstack([left_resized, crop_panel, ref_panel, info_panel])
            cv2.imshow(LIVE_WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("g"), ord("G")):
                guide_mode = not guide_mode
                stabilizer.reset()
                smoother.reset()
                last_submit_quad = None
                last_submitted_crop = None
                print(
                    f"[live] Mode -> {'Guide Box' if guide_mode else 'Auto-Detect'}"
                )
            if key in (ord("c"), ord("C")):
                clahe_enabled = not clahe_enabled
                print(f"[live] CLAHE (LAB L-channel): {'ON' if clahe_enabled else 'OFF'}")
            if key in (ord("m"), ord("M")):
                detector.mode = (detector.mode + 1) % 3
                stabilizer.reset()
                print(f"[live] Auto-Detect mask -> {MODE_NAMES[detector.mode]}")
            if key in (ord("r"), ord("R")):
                roi_enabled = not roi_enabled
                stabilizer.reset()
                print(f"[live] Center ROI: {'ON' if roi_enabled else 'OFF'}")
            if key in (ord("f"), ord("F")):
                flip_enabled = not flip_enabled
                print(f"[live] 180-deg flip check: {'ON' if flip_enabled else 'OFF'}")
            if key in (ord("e"), ord("E")):
                crop_to_log = (
                    last_submitted_crop
                    if last_submitted_crop is not None
                    else active_crop
                )
                if crop_to_log is not None:
                    img_p, json_p = log_mismatch_sample(
                        crop_bgr=crop_to_log,
                        matches=smoother.latest_matches,
                        errors_dir=errors_dir,
                        encoder_label=encoder_label,
                        capture_mode="guide_box" if guide_mode else "auto_detect",
                        clahe_enabled=clahe_enabled,
                        inner_crop_enabled=guide_mode and inner_crop_enabled,
                        check_flipped=flip_enabled,
                        status_label=smoother.status_label,
                    )
                    banner_text = f"Logged: {img_p.name}"
                    banner_color = (60, 140, 255)
                    banner_until = time.monotonic() + 2.0
                    top3_summary = [
                        f"{m.card['name']} ({m.score:.3f})"
                        for m in smoother.latest_matches
                    ]
                    print(
                        f"[live] Logged mismatch -> {img_p} & {json_p} | Top-3: {top3_summary}"
                    )
                else:
                    print("[live] No active crop to log.")
            if key in (ord("s"), ord("S")):
                if active_crop is not None:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_path), active_crop)
                    banner_text = f"Saved: {save_path.as_posix()}"
                    banner_color = (0, 230, 110)
                    banner_until = time.monotonic() + 1.5
                    print(f"[live] Saved crop -> {save_path}")

            if cv2.getWindowProperty(LIVE_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        worker.stop()
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PokéVision: Webcam Pokémon card identifier."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Milestone 1: data download
    p_dl = sub.add_parser(
        "download", help="Download card metadata and images into data/."
    )
    p_dl.add_argument(
        "--sets",
        nargs="+",
        default=DEFAULT_SETS,
        help='Set names or IDs (default: "surging sparks" "ascended heroes").',
    )
    p_dl.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_dl.add_argument("--quality", choices=["large", "small"], default="large")
    p_dl.add_argument("--workers", type=int, default=8)
    p_dl.add_argument("--force", action="store_true")

    # Milestone 1 / 4: build embeddings + FAISS index
    p_emb = sub.add_parser(
        "embed", help="Precompute OpenCLIP or DINOv2 embeddings and FAISS index."
    )
    p_emb.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    p_emb.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    p_emb.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Encoder: 'clip' (OpenCLIP ViT-B-32) or 'dinov2' (dinov2_vits14).",
    )
    p_emb.add_argument("--pretrained", default=None)
    p_emb.add_argument("--batch-size", type=int, default=32)
    p_emb.add_argument("--device", default=None)
    p_emb.add_argument(
        "--backend",
        choices=["auto", "pytorch", "onnx", "onnx-int8"],
        default="auto",
        help="Inference backend (default: auto, uses ONNX if exported for DINOv2).",
    )
    p_emb.add_argument("--onnx-path", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_emb.add_argument(
        "--onnx-int8-path", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH
    )
    p_emb.add_argument(
        "--force",
        action="store_true",
        help="Re-encode all cards instead of reusing cached embeddings.",
    )

    # Milestone 4: ONNX export utility
    p_exp = sub.add_parser(
        "export-onnx", help="Export DINOv2-small to data/models/dinov2_vits14.onnx."
    )
    p_exp.add_argument("--output", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_exp.add_argument("--opset", type=int, default=17)

    # Milestone 6: ONNX INT8 dynamic quantization
    p_quant = sub.add_parser(
        "quantize-onnx",
        help="Quantize DINOv2 FP32 ONNX weights to INT8 (dinov2_vits14.int8.onnx).",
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

    # Milestone 1 / 4 / 6: nearest-neighbor sanity check + ONNX benchmark + OCR test
    p_ver = sub.add_parser(
        "verify", help="Run nearest-neighbor sanity check, OCR test & ONNX benchmark."
    )
    p_ver.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    p_ver.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Encoder index to verify: 'clip' or 'dinov2'.",
    )
    p_ver.add_argument(
        "--backend",
        choices=["auto", "pytorch", "onnx", "onnx-int8"],
        default="auto",
        help="Inference backend (default: auto).",
    )
    p_ver.add_argument("--onnx-path", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_ver.add_argument(
        "--onnx-int8-path", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH
    )
    p_ver.add_argument("--image", type=Path, default=None)
    p_ver.add_argument("--card-id", default=None)
    p_ver.add_argument("--top-k", type=int, default=3)
    p_ver.add_argument("--device", default=None)
    p_ver.add_argument(
        "--inner-crop",
        action="store_true",
        help="Blend full image + 6.5%% inner-cropped embedding.",
    )
    p_ver.add_argument(
        "--force-ocr",
        action="store_true",
        help="Force RapidOCR corner tie-breaker regardless of score margin.",
    )

    # Milestone 2: live card detection & perspective warp debug window
    p_det = sub.add_parser(
        "detect", help="Run 3-panel OpenCV debug window for card detection & warp."
    )
    p_det.add_argument(
        "--camera", type=int, default=0, help="Webcam index (default: 0)."
    )
    p_det.add_argument(
        "--width", type=int, default=None, help="Optional capture width."
    )
    p_det.add_argument(
        "--height", type=int, default=None, help="Optional capture height."
    )
    p_det.add_argument(
        "--roi",
        action="store_true",
        help="Start with center target ROI enabled (toggle anytime with 'r').",
    )
    p_det.add_argument(
        "--output",
        type=Path,
        default=Path("data/debug_crop.jpg"),
        help="Path used when pressing 's' to save a warped crop.",
    )

    # Milestone 3: full live card identification (`live`, with `webcam` alias)
    for cmd_name in ("live", "webcam"):
        p_live = sub.add_parser(
            cmd_name,
            help="Launch real-time webcam card detection + OpenCLIP identification.",
        )
        p_live.add_argument(
            "--camera", type=int, default=0, help="Webcam index (default: 0)."
        )
        p_live.add_argument(
            "--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR
        )
        p_live.add_argument(
            "--model",
            default=DEFAULT_MODEL_KEY,
            help="Encoder: 'clip' (OpenCLIP ViT-B-32) or 'dinov2' (dinov2_vits14).",
        )
        p_live.add_argument(
            "--backend",
            choices=["auto", "pytorch", "onnx", "onnx-int8"],
            default="auto",
            help="Inference backend (default: auto).",
        )
        p_live.add_argument("--onnx-path", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
        p_live.add_argument(
            "--onnx-int8-path", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH
        )
        p_live.add_argument("--device", default=None)
        p_live.add_argument("--width", type=int, default=None)
        p_live.add_argument("--height", type=int, default=None)
        p_live.add_argument(
            "--auto-detect",
            action="store_true",
            help="Start in Auto-Detect contour mode instead of Guide Box (toggle with 'g').",
        )
        p_live.add_argument(
            "--no-clahe",
            action="store_true",
            help="Disable LAB L-channel CLAHE glare mitigation (toggle with 'c').",
        )
        p_live.add_argument(
            "--no-inner-crop",
            action="store_true",
            help="Disable 6.5%% inner-crop embedding blend in Guide Box mode.",
        )
        p_live.add_argument(
            "--no-ocr",
            action="store_true",
            help="Disable conditional RapidOCR corner tie-breaker.",
        )
        p_live.add_argument(
            "--mode",
            type=int,
            choices=[0, 1, 2],
            default=MODE_OTSU,
            help="Auto-Detect mask mode: 0=Canny, 1=Adaptive, 2=Otsu (default: 2).",
        )
        p_live.add_argument(
            "--roi",
            action="store_true",
            help="Start with center target ROI enabled (toggle anytime with 'r').",
        )
        p_live.add_argument(
            "--confirm-frames",
            type=int,
            default=2,
            help="Consecutive matching Top-1 predictions before confirming (default: 2).",
        )
        p_live.add_argument(
            "--check-flipped",
            action="store_true",
            help="Also check 180-deg rotated cards (toggle anytime with 'f').",
        )
        p_live.add_argument(
            "--min-area",
            type=float,
            default=3.0,
            help="Minimum card area %% of frame (default: 3.0).",
        )
        p_live.add_argument(
            "--output",
            type=Path,
            default=Path("data/debug_crop.jpg"),
            help="Path used when pressing 's' to save a warped crop.",
        )

    # Milestone 5: FastAPI web server
    p_srv = sub.add_parser(
        "serve",
        help="Start standalone FastAPI web demo on http://localhost:8000.",
    )
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--model", default="dinov2")
    p_srv.add_argument(
        "--backend",
        choices=["auto", "pytorch", "onnx", "onnx-int8"],
        default="onnx-int8",
    )
    p_srv.add_argument(
        "--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR
    )
    p_srv.add_argument("--onnx-path", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_srv.add_argument(
        "--onnx-int8-path", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH
    )

    # Milestone 6: Evaluation benchmark + manifest sample capture helper
    p_eval = sub.add_parser(
        "eval",
        help="Benchmark available backends on data/eval/manifest.json (or add a sample).",
    )
    p_eval.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_eval.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    p_eval.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    p_eval.add_argument("--onnx-path", type=Path, default=DEFAULT_DINOV2_ONNX_PATH)
    p_eval.add_argument(
        "--onnx-int8-path", type=Path, default=DEFAULT_DINOV2_INT8_ONNX_PATH
    )
    p_eval.add_argument(
        "--backends",
        nargs="+",
        default=None,
        help="Optional subset: openclip dinov2-pytorch dinov2-onnx dinov2-onnx-int8",
    )
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--no-clahe", action="store_true")
    p_eval.add_argument("--no-inner-crop", action="store_true")
    p_eval.add_argument("--no-ocr", action="store_true")
    p_eval.add_argument(
        "--add-image",
        type=Path,
        default=None,
        help="Add an existing image into data/eval/images/ and manifest.json, then exit.",
    )
    p_eval.add_argument(
        "--card-id",
        default=None,
        help="Ground-truth card ID for --add-image (omit for negative/empty sample).",
    )
    p_eval.add_argument(
        "--condition",
        default="clean",
        help="Condition tag for --add-image (e.g., clean, glare, tilted, empty).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "download":
        download_sets(
            set_queries=args.sets,
            data_dir=args.data_dir,
            image_quality=args.quality,
            max_workers=args.workers,
            force=args.force,
        )
    elif args.command == "embed":
        build_embeddings(
            catalog_path=args.catalog,
            embeddings_dir=args.embeddings_dir,
            model_name=args.model,
            pretrained=args.pretrained,
            batch_size=args.batch_size,
            device_name=args.device,
            backend=args.backend,
            onnx_path=args.onnx_path,
            onnx_int8_path=args.onnx_int8_path,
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
            onnx_path=args.onnx_path,
            onnx_int8_path=args.onnx_int8_path,
            force_ocr=args.force_ocr,
        )
    elif args.command == "detect":
        run_detect_debug(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            save_path=args.output,
            use_roi=args.roi,
        )
    elif args.command in ("live", "webcam"):
        run_live_identifier(
            camera_index=args.camera,
            embeddings_dir=args.embeddings_dir,
            model_key=args.model,
            backend=args.backend,
            onnx_path=args.onnx_path,
            onnx_int8_path=args.onnx_int8_path,
            device_name=args.device,
            width=args.width,
            height=args.height,
            mode=args.mode,
            use_guide=not args.auto_detect,
            use_clahe=not args.no_clahe,
            use_inner_crop=not args.no_inner_crop,
            use_ocr=not args.no_ocr,
            use_roi=args.roi,
            confirm_frames=args.confirm_frames,
            check_flipped=args.check_flipped,
            min_area_pct=args.min_area,
            save_path=args.output,
        )
    elif args.command == "serve":
        import uvicorn

        from src.api import create_app

        web_app = create_app(
            model=args.model,
            backend=args.backend,
            embeddings_dir=args.embeddings_dir,
            onnx_path=args.onnx_path,
            onnx_int8_path=args.onnx_int8_path,
        )
        print(f"[serve] Starting PokéVision web demo at http://{args.host}:{args.port}")
        uvicorn.run(web_app, host=args.host, port=args.port, workers=1)
    elif args.command == "eval":
        if args.add_image is not None:
            bgr = cv2.imread(str(args.add_image))
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {args.add_image}")
            eval_dir = args.manifest.parent if args.manifest else DEFAULT_EVAL_DIR
            entry = append_eval_sample(
                image_bgr=bgr,
                card_id=args.card_id,
                condition=args.condition,
                eval_dir=eval_dir,
            )
            print(f"[eval] Added sample -> {entry}")
        else:
            run_evaluation(
                manifest_path=args.manifest,
                output_path=args.output,
                embeddings_dir=args.embeddings_dir,
                onnx_path=args.onnx_path,
                onnx_int8_path=args.onnx_int8_path,
                backends=args.backends,
                device_name=args.device,
                use_clahe=not args.no_clahe,
                use_inner_crop=not args.no_inner_crop,
                use_ocr=not args.no_ocr,
            )


if __name__ == "__main__":
    main()
