"""Stage 1: Classical CV card detection and perspective rectification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

# Canonical rectified card dimensions (2.5 : 3.5 aspect ratio)
CARD_WIDTH = 250
CARD_HEIGHT = 350
CARD_ASPECT_RATIO = CARD_HEIGHT / CARD_WIDTH  # 1.40

MODE_CANNY = 0
MODE_ADAPTIVE = 1
MODE_OTSU = 2
MODE_NAMES = {
    MODE_CANNY: "Canny",
    MODE_ADAPTIVE: "Adaptive",
    MODE_OTSU: "Otsu",
}


@dataclass
class DetectionResult:
    """Output from Stage 1 card detection on a single camera frame."""

    warped: np.ndarray
    quad_points: np.ndarray
    area_ratio: float
    aspect_ratio: float
    is_landscape: bool = False
    is_held: bool = False


@dataclass
class DetectionDebugInfo:
    """Diagnostic metadata for tuning Stage 1 when no card locks."""

    mask: np.ndarray
    best_contour: Optional[np.ndarray] = None
    reason: str = "no contours"


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise starting from top-left: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    cw_pts = pts[np.argsort(angles)]

    # Rotate cyclic ordering so the top-left-most point (smallest x + y) is index 0.
    tl_idx = int(np.argmin(cw_pts[:, 0] + cw_pts[:, 1]))
    return np.roll(cw_pts, -tl_idx, axis=0)


def auto_canny_thresholds(frame: np.ndarray, sigma: float = 0.33) -> tuple[int, int]:
    """Estimate median-based Canny thresholds for a frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    low = int(max(15, (1.0 - sigma) * med))
    high = int(min(255, max(low + 25, (1.0 + sigma) * med)))
    return low, high


def _min_max_corner_angles_deg(quad: np.ndarray) -> tuple[float, float]:
    """Compute min and max interior angles (degrees) of an ordered 4-gon."""
    angles: list[float] = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0, 180.0
        cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_theta))))
    return min(angles), max(angles)


def warp_card_quad(
    frame: np.ndarray,
    ordered_pts: np.ndarray,
    output_width: int = CARD_WIDTH,
    output_height: int = CARD_HEIGHT,
) -> tuple[np.ndarray, float, bool]:
    """Warp an ordered quad to an upright output_width x output_height BGR image."""
    top_w = float(np.linalg.norm(ordered_pts[1] - ordered_pts[0]))
    bot_w = float(np.linalg.norm(ordered_pts[2] - ordered_pts[3]))
    left_h = float(np.linalg.norm(ordered_pts[3] - ordered_pts[0]))
    right_h = float(np.linalg.norm(ordered_pts[2] - ordered_pts[1]))
    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)
    is_landscape = avg_w > avg_h
    aspect_ratio = max(avg_w, avg_h) / max(min(avg_w, avg_h), 1e-6)

    w, h = output_width, output_height
    if not is_landscape:
        dst = np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered_pts, dst)
        warped = cv2.warpPerspective(frame, matrix, (w, h), flags=cv2.INTER_LINEAR)
        return warped, aspect_ratio, False

    dst = np.array(
        [[0, 0], [h - 1, 0], [h - 1, w - 1], [0, w - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered_pts, dst)
    warped_landscape = cv2.warpPerspective(
        frame, matrix, (h, w), flags=cv2.INTER_LINEAR
    )
    return cv2.rotate(warped_landscape, cv2.ROTATE_90_COUNTERCLOCKWISE), aspect_ratio, True


class CardDetector:
    """Classical OpenCV card detector and perspective rectifier."""

    def __init__(
        self,
        output_width: int = CARD_WIDTH,
        output_height: int = CARD_HEIGHT,
        detect_width: int = 640,
        mode: int = MODE_OTSU,
        canny_low: int = 50,
        canny_high: int = 140,
        min_area_pct: float = 3.0,
        max_area_pct: float = 88.0,
        min_aspect_ratio: float = 1.12,
        max_aspect_ratio: float = 1.78,
        min_solidity: float = 0.78,
        min_rect_fill: float = 0.83,
        min_corner_angle: float = 58.0,
        max_corner_angle: float = 122.0,
    ) -> None:
        self.output_width = output_width
        self.output_height = output_height
        self.detect_width = detect_width
        self.mode = mode
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_area_pct = min_area_pct
        self.max_area_pct = max_area_pct
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_solidity = min_solidity
        self.min_rect_fill = min_rect_fill
        self.min_corner_angle = min_corner_angle
        self.max_corner_angle = max_corner_angle

    def _downscale(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        if w <= self.detect_width:
            return frame, 1.0
        scale = w / float(self.detect_width)
        new_h = max(1, int(round(h / scale)))
        small = cv2.resize(
            frame, (self.detect_width, new_h), interpolation=cv2.INTER_AREA
        )
        return small, scale

    def compute_mask(self, small_bgr: np.ndarray) -> np.ndarray:
        """Compute clean binary edge or foreground mask on a downscaled BGR frame."""
        if self.mode == MODE_ADAPTIVE:
            gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            c_val = 2 + int((self.canny_low / 255.0) * 13)
            mask = cv2.adaptiveThreshold(
                blur,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                21,
                c_val,
            )
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        if self.mode == MODE_OTSU:
            gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 0)
            _, binary = cv2.threshold(
                blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
            return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)

        # MODE_CANNY: smooth texture noise, preserve crisp 3-channel card edges
        blurred = cv2.GaussianBlur(small_bgr, (5, 5), 0)
        low = max(0, min(self.canny_low, self.canny_high - 1))
        high = max(low + 1, self.canny_high)
        edges = cv2.Canny(blurred, low, high)

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_close)

    def _fit_validated_quad(
        self, hull: np.ndarray, hull_area: float
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """Try strict approxPolyDP first, then fall back to minAreaRect on the hull."""
        peri = cv2.arcLength(hull, True)
        if peri <= 0:
            return None, None, "zero perimeter"

        last_quad: Optional[np.ndarray] = None
        last_reason = "no 4-gon"

        # 1. Straight-edge polygon fit across tight epsilons
        for eps in (0.015, 0.022, 0.030, 0.038):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = order_quad_points(approx)
                quad_area = cv2.contourArea(quad)
                if quad_area <= 0:
                    continue
                area_match = min(hull_area, quad_area) / max(hull_area, quad_area)
                if area_match < 0.84:
                    last_quad = quad
                    last_reason = f"curved edge (fit={area_match:.2f})"
                    continue
                ok, _, _, val_note = self._validate_quad(quad)
                if ok:
                    return quad, None, "poly4"
                last_quad = quad
                last_reason = f"{val_note} (poly4)"

        # 2. Fallback: cv2.convexHull + cv2.minAreaRect (resilient to rounded corners/glare)
        rect = cv2.minAreaRect(hull)
        rw, rh = rect[1]
        rect_area = float(rw * rh)
        if rect_area <= 0:
            return None, last_quad, "empty rect"
        fill = hull_area / rect_area
        if fill < self.min_rect_fill:
            reason = last_reason if last_quad is not None else f"oval/non-rect (fill={fill:.2f})"
            return None, last_quad, reason

        box_quad = order_quad_points(cv2.boxPoints(rect))
        ok, _, _, val_note = self._validate_quad(box_quad)
        if ok:
            return box_quad, None, f"rect_fit (fill={fill:.2f})"
        return None, box_quad, f"{val_note} (rect_fit)"

    def _validate_quad(
        self, ordered: np.ndarray
    ) -> tuple[bool, float, bool, str]:
        top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
        bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
        left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
        right_h = float(np.linalg.norm(ordered[2] - ordered[1]))

        avg_w = 0.5 * (top_w + bot_w)
        avg_h = 0.5 * (left_h + right_h)
        short_side = min(avg_w, avg_h)
        long_side = max(avg_w, avg_h)

        if short_side < 30.0:
            return False, 0.0, False, "too small"

        aspect = long_side / short_side
        if not (self.min_aspect_ratio <= aspect <= self.max_aspect_ratio):
            return False, aspect, False, f"aspect={aspect:.2f}"

        min_ang, max_ang = _min_max_corner_angles_deg(ordered)
        if min_ang < self.min_corner_angle or max_ang > self.max_corner_angle:
            return False, aspect, False, f"skewed ({min_ang:.0f}-{max_ang:.0f}deg)"

        return True, aspect, (avg_w > avg_h), "ok"

    def _find_contours_for_mask(self, mask: np.ndarray):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        if self.mode == MODE_OTSU:
            inv_contours, _ = cv2.findContours(
                255 - mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = list(contours) + list(inv_contours)
        return sorted(contours, key=cv2.contourArea, reverse=True)[:25]

    def detect_with_debug(
        self, frame: np.ndarray
    ) -> tuple[Optional[DetectionResult], DetectionDebugInfo]:
        """Detect card quad and return (result, debug_info)."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        small, scale = self._downscale(frame)
        mask = self.compute_mask(small)
        small_area = float(small.shape[0] * small.shape[1])

        min_area = (self.min_area_pct / 100.0) * small_area
        max_area = (self.max_area_pct / 100.0) * small_area

        contours_sorted = self._find_contours_for_mask(mask)

        best_rejected: Optional[np.ndarray] = None
        best_reason = "no contours"

        for contour in contours_sorted:
            area = cv2.contourArea(contour)
            if area > max_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue

            area_pct = (hull_area / small_area) * 100.0
            if hull_area < min_area:
                if best_rejected is None and hull_area > 0.005 * small_area:
                    best_rejected = (hull.astype(np.float32) * scale).astype(np.int32)
                    best_reason = f"too small ({area_pct:.1f}% < {self.min_area_pct:.0f}%)"
                continue

            solidity = area / hull_area
            if solidity < self.min_solidity:
                if best_rejected is None:
                    best_rejected = (hull.astype(np.float32) * scale).astype(np.int32)
                    best_reason = f"irregular (sol={solidity:.2f})"
                continue

            quad_small, rejected_quad, fit_note = self._fit_validated_quad(
                hull, hull_area
            )
            if quad_small is None:
                if best_rejected is None:
                    rej = rejected_quad if rejected_quad is not None else hull
                    best_rejected = (rej.astype(np.float32) * scale).astype(np.int32)
                    best_reason = fit_note
                continue

            quad_full = quad_small * scale
            warped, aspect_full, is_landscape_full = warp_card_quad(
                frame, quad_full, self.output_width, self.output_height
            )
            return (
                DetectionResult(
                    warped=warped,
                    quad_points=quad_full,
                    area_ratio=float(hull_area / small_area),
                    aspect_ratio=float(aspect_full),
                    is_landscape=is_landscape_full,
                ),
                DetectionDebugInfo(mask=mask),
            )

        return None, DetectionDebugInfo(
            mask=mask, best_contour=best_rejected, reason=best_reason
        )

    def detect_with_mask(
        self, frame: np.ndarray
    ) -> tuple[Optional[DetectionResult], np.ndarray]:
        """Backward-compatible helper returning (result, mask)."""
        result, debug_info = self.detect_with_debug(frame)
        return result, debug_info.mask

    def detect(self, frame: np.ndarray) -> Optional[DetectionResult]:
        """Detect a card in a BGR frame and return a rectified crop."""
        result, _ = self.detect_with_debug(frame)
        return result


class QuadStabilizer:
    """Smooths detected corners and bridges brief detection drops."""

    def __init__(
        self,
        ema_alpha: float = 0.45,
        snap_distance_px: float = 45.0,
        max_missed_frames: int = 5,
        output_width: int = CARD_WIDTH,
        output_height: int = CARD_HEIGHT,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.snap_distance_px = snap_distance_px
        self.max_missed_frames = max_missed_frames
        self.output_width = output_width
        self.output_height = output_height
        self._last_result: Optional[DetectionResult] = None
        self._missed = 0

    def reset(self) -> None:
        self._last_result = None
        self._missed = 0

    def update(
        self, frame: np.ndarray, raw_result: Optional[DetectionResult]
    ) -> Optional[DetectionResult]:
        """Apply temporal smoothing + short hold-over on raw frame detections."""
        if raw_result is not None:
            self._missed = 0
            if self._last_result is not None:
                prev_pts = self._last_result.quad_points
                curr_pts = raw_result.quad_points
                mean_shift = float(np.linalg.norm(curr_pts - prev_pts, axis=1).mean())
                if mean_shift < self.snap_distance_px:
                    smoothed_pts = (
                        self.ema_alpha * curr_pts
                        + (1.0 - self.ema_alpha) * prev_pts
                    ).astype(np.float32)
                    warped, aspect, is_landscape = warp_card_quad(
                        frame, smoothed_pts, self.output_width, self.output_height
                    )
                    smoothed = DetectionResult(
                        warped=warped,
                        quad_points=smoothed_pts,
                        area_ratio=raw_result.area_ratio,
                        aspect_ratio=aspect,
                        is_landscape=is_landscape,
                        is_held=False,
                    )
                    self._last_result = smoothed
                    return smoothed

            self._last_result = raw_result
            return raw_result

        if self._last_result is not None and self._missed < self.max_missed_frames:
            self._missed += 1
            held_pts = self._last_result.quad_points
            warped, aspect, is_landscape = warp_card_quad(
                frame, held_pts, self.output_width, self.output_height
            )
            return DetectionResult(
                warped=warped,
                quad_points=held_pts,
                area_ratio=self._last_result.area_ratio,
                aspect_ratio=aspect,
                is_landscape=is_landscape,
                is_held=True,
            )

        self._last_result = None
        return None
