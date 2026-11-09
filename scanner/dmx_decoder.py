# Copyright (c) 2026 Alexandros Kremidas
"""
DataMatrix-Dekodierung mit zxing-cpp: Rohausschnitte der YOLO-Boxen und gefundenen DMX-Regionen,
Dot-Peen-Varianten je Region und Varianten des Gesamtbilds.
"""

import logging
from itertools import islice

import cv2
import numpy as np

from .code_format import dmx_text_to_code
from .image_ops import clahe, crop_with_margin, disk, otsu, rect_kernel

logger = logging.getLogger(__name__)

# --- Lazy-Loading von zxing-cpp ---
_zxing_module = None
_zxing_checked = False


def _zxing():
    """zxing-cpp-Modul oder None (einmalig geprüft)."""
    global _zxing_module, _zxing_checked
    if not _zxing_checked:
        try:
            import zxingcpp
            _zxing_module = zxingcpp
            logger.info("zxing-cpp (C++20 High-Speed Reader) erfolgreich geladen.")
        except ImportError:
            logger.info("zxing-cpp nicht verfügbar — DataMatrix nur über den Modul-Decoder.")
        _zxing_checked = True
    return _zxing_module


# --------------------------------------------------------------------------- #
#  zxing-cpp                                                                   #
# --------------------------------------------------------------------------- #

def _zxing_decode_strict(zx, gray: np.ndarray) -> str | None:
    """Ein zxing-cpp-Versuch mit zwei Binarisierern und strikter Formatprüfung."""
    img = np.ascontiguousarray(gray)
    for binarizer in (zx.Binarizer.LocalAverage, zx.Binarizer.GlobalHistogram):
        res = zx.read_barcode(img, formats=zx.BarcodeFormat.DataMatrix, try_rotate=True,
                              try_downscale=True, binarizer=binarizer)
        if res and res.valid:
            code = dmx_text_to_code(res.text)
            if code:
                return code
    return None


def _dotpeen_variants(gray: np.ndarray):
    """Vorverarbeitungen für Punkt-DataMatrix (genadelt/gelasert), die Einzelpunkte zu vollen Modulen verbinden."""
    for scale in (1.0, 0.75, 0.5, 0.35):
        base = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        yield f"s{scale}", base
        for k in (3, 5, 7):
            yield f"s{scale}_median{k}", cv2.medianBlur(base, k)
            yield f"s{scale}_erode{k}", cv2.erode(base, disk(k))
        yield f"s{scale}_clahe_median5", cv2.medianBlur(clahe(base, 3.0, tile=4), 5)
    for k in (7, 9, 11, 13):
        merged = cv2.dilate(cv2.erode(gray, disk(k)), disk(k // 2))
        for scale in (0.5, 0.35):
            small = cv2.resize(merged, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield f"merge{k}_s{scale}", small
            yield f"merge{k}_s{scale}_adaptive", cv2.adaptiveThreshold(
                small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 5)


def _fullframe_variants(gray: np.ndarray):
    def half(img):
        return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    yield "full_raw", gray
    yield "full_s0.5", half(gray)
    for k in (5, 9):
        yield f"full_median{k}_s0.5", half(cv2.medianBlur(gray, k))
    for k in (5, 7):
        yield f"full_erode{k}_s0.5", half(cv2.erode(gray, disk(k)))


def locate_dmx_regions(gray: np.ndarray, max_regions: int = 3) -> list[tuple[int, int, int, int]]:
    """YOLO-unabhängige DMX-Suche: kompakte, annähernd quadratische Häufung dunkler Punkte."""
    scale = 360.0 / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blackhat = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, rect_kernel(21))
    mask = cv2.morphologyEx(otsu(blackhat), cv2.MORPH_CLOSE, rect_kernel(7))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (15 <= bw <= 120 and 15 <= bh <= 120 and 0.7 < bw / bh < 1.4):
            continue
        fill = cv2.contourArea(contour) / float(bw * bh)
        if fill > 0.5:
            box = (int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale))
            scored.append((fill * bw * bh, box))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored[:max_regions]]


def zxing_dmx_stream(frame: np.ndarray, dmx_boxes=()):
    """
    Alle zxing-Versuche in fester Reihenfolge (lazy) → (Detail, Bild): Rohausschnitte der YOLO-Boxen und
    gefundenen DMX-Regionen, Dot-Peen-Varianten je Region, zuletzt Varianten des Gesamtbilds.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    regions = [("yolo", crop_with_margin(gray, box, 0.15)) for box in list(dmx_boxes)[:2]]
    regions += [("locator", crop_with_margin(gray, box, 0.5)) for box in locate_dmx_regions(gray)]
    regions = [(name, crop) for name, crop in regions if min(crop.shape[:2]) >= 20]
    for name, crop in regions:
        yield f"{name}_raw", crop
    for name, crop in regions:
        for variant_name, variant in _dotpeen_variants(crop):
            yield f"{name}_{variant_name}", variant
    for variant_name, variant in _fullframe_variants(gray):
        yield variant_name, variant


def decode_zxing_stream(stream, limit: int | None = None) -> tuple[str | None, str | None]:
    """Prüft die nächsten `limit` Versuche eines zxing_dmx_stream (alle bei None) → (Code, Detail)."""
    zx = _zxing()
    if zx is None:
        return None, None
    try:
        for detail, image in islice(stream, limit):
            code = _zxing_decode_strict(zx, image)
            if code:
                return code, detail
    except Exception as e:
        logger.warning(f"Dot-Peen DMX-Dekodierung Fehler: {e}")
    return None, None
