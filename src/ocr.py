"""Conditional corner OCR tie-breaker for card number disambiguation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time
from typing import Any, Optional, Union

import cv2
import numpy as np
from PIL import Image

ImageInput = Union[Image.Image, np.ndarray]

_FRACTION_RE = re.compile(r"\b([A-Za-z]{0,4}\d{1,4})\s*/\s*([A-Za-z]{0,4}\d{1,4})\b")
_ALNUM_TOKEN_RE = re.compile(r"\b([A-Za-z]{1,3}\d{1,4})\b")
_DIGITS_RE = re.compile(r"\b(\d{2,4})\b")
_YEAR_TOKENS = {"2020", "2021", "2022", "2023", "2024", "2025", "2026", "2027"}


@dataclass
class OCRResult:
    """Extracted card number candidates from bottom corners."""

    numbers: list[str]
    raw_texts: list[str]
    latency_ms: float


def normalize_card_number(raw: str) -> str:
    """Normalize card numbers ('047' -> '47', 'tg05' -> 'TG05') to match catalog.json."""
    cleaned = raw.strip().upper()
    if not cleaned:
        return ""
    if cleaned.isdigit():
        return cleaned.lstrip("0") or "0"
    m = re.match(r"^([A-Z]+)(0*\d+)$", cleaned)
    if m:
        prefix, digits = m.groups()
        return f"{prefix}{digits.lstrip('0') or '0'}"
    return cleaned


def extract_card_numbers(raw_texts: list[str]) -> list[str]:
    """Extract normalized card numbers from OCR text lines."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        norm = normalize_card_number(val)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)

    # 1. Prioritize fraction formats like '047/191', '001/217', 'SC001/217', or 'TG05/TG30'
    cleaned_texts: list[str] = []
    for text in raw_texts:
        for num_part, _total_part in _FRACTION_RE.findall(text):
            # If set code merged with number (e.g. 'SC001/217'), extract digits ('1') first
            m_digits = re.search(r"(\d+)$", num_part)
            if m_digits:
                _add(m_digits.group(1))
            _add(num_part)
        # Strip '/<total>' denominators before scanning standalone tokens so set totals
        # (e.g. '217' in '001/217') never match card #217.
        cleaned_texts.append(re.sub(r"/\s*[A-Za-z]{0,4}\d{1,4}", "", text))

    # 2. Alphanumeric promo/subset tokens (e.g., 'SVP123', 'TG05', 'GG12')
    for text in cleaned_texts:
        for tok in _ALNUM_TOKEN_RE.findall(text):
            if not tok.upper().startswith("HP"):
                _add(tok)

    # 3. Standalone 2-4 digit numbers (e.g., '150', '047') excluding copyright years
    for text in cleaned_texts:
        for digits in _DIGITS_RE.findall(text):
            if digits not in _YEAR_TOKENS:
                _add(digits)

    return found


def matches_candidate_number(ocr_numbers: list[str], candidate_number: str) -> bool:
    """Return True if any OCR-extracted number matches the candidate card's number."""
    cand_norm = normalize_card_number(str(candidate_number))
    if not cand_norm:
        return False
    return cand_norm in ocr_numbers


def _to_bgr_250x350(image: ImageInput) -> np.ndarray:
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            bgr = image
    else:
        raise TypeError(f"Unsupported image type for OCR: {type(image)!r}")

    if bgr.shape[0] != 350 or bgr.shape[1] != 250:
        bgr = cv2.resize(bgr, (250, 350), interpolation=cv2.INTER_AREA)
    return bgr


def crop_bottom_corners(
    image: ImageInput, upscale: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Extract upscaled bottom-left and bottom-right card-number regions from 250x350."""
    bgr = _to_bgr_250x350(image)
    bl_raw = bgr[298:349, 0:132]
    br_raw = bgr[298:349, 118:250]

    bl = cv2.resize(
        bl_raw, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC
    )
    br = cv2.resize(
        br_raw, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC
    )
    return bl, br


def _parse_rapidocr_texts(output: Any) -> list[str]:
    """Normalize RapidOCR 2.x/3.x (RapidOCROutput) and 1.x (tuple) return shapes."""
    if output is None:
        return []
    if hasattr(output, "txts"):
        txts = getattr(output, "txts")
        return [str(t) for t in txts] if txts else []
    if isinstance(output, tuple) and len(output) >= 1:
        output = output[0]
    if isinstance(output, (list, tuple)):
        texts: list[str] = []
        for item in output:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                texts.append(str(item[1]))
            elif isinstance(item, str):
                texts.append(item)
        return texts
    return []


class CornerOCR:
    """Lazy-loaded RapidOCR corner reader for Pokémon card numbers."""

    def __init__(self, upscale: float = 3.0) -> None:
        self.upscale = upscale
        self._engine: Optional[Any] = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            from rapidocr import RapidOCR

            self._engine = RapidOCR(params={"Global.log_level": "error"})
        return self._engine

    def read_card_numbers(self, image: ImageInput) -> OCRResult:
        """Run RapidOCR on bottom-left and bottom-right corners and extract card numbers."""
        t0 = time.perf_counter()
        engine = self._get_engine()
        bl, br = crop_bottom_corners(image, upscale=self.upscale)
        spacer = np.full((bl.shape[0], 16, 3), 24, dtype=np.uint8)
        combined = np.hstack([bl, spacer, br])

        out = engine(combined)
        raw_texts = _parse_rapidocr_texts(out)
        numbers = extract_card_numbers(raw_texts)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return OCRResult(numbers=numbers, raw_texts=raw_texts, latency_ms=dt_ms)
