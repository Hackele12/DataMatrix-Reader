# Copyright (c) 2026 Alexandros Kremidas
"""
Modul-Decoder für schwer lesbare 10x10-DataMatrix (gesprenkelte Lasermarkierung, Scherung, Bewegungsunschärfe).

Statt zu binarisieren und auf den zxing-Detektor zu hoffen, wird die bekannte Symbolstruktur genutzt:
Kandidatensuche → Homographie-Fit am festen Rahmen (L-Finder, Timing-Muster, Quiet Zone) →
Modul-Sampling auf einem sprenkelrobusten Merkmalsbild → Reed-Solomon (mit Löschungen) und
Korrelationsabgleich gegen alle gültigen Codes.

Stufen des Ergebnisses:
    "rs"          Reed-Solomon-Decode (≤ 2 Fehler) stimmt mit dem Codebuch-Abgleich überein
    "rs_erasure"  Reed-Solomon mit Löschungen (Restredundanz ≥ 1) + Codebuch-Abgleich
    "soft"        nur Codebuch-Abgleich mit kalibrierten Schwellen (config.SOFT_*)
    "soft_text"   unscharfes Symbol: Codebuch mit Unschärfemodell (blur_candidates) und Klarschrift (Bewertung der
                  Kandidaten durch den OCR-Erkenner, confirm_with_text) nennen denselben Code – vergibt die Pipeline
"""

import logging
import math
import time
from functools import lru_cache

import cv2
import numpy as np

from . import config
from .code_format import dmx_text_to_code
from .dmx_codec import (GRID_SIZE, all_code_grids, codebook_data_patterns, codewords_from_dark_modules,
                        data_module_codewords, decode_ascii_codewords, rs_decode)
from .image_ops import rect_kernel

logger = logging.getLogger(__name__)

_N = GRID_SIZE
TARGET_MODULE_PX = 16.0          # Modulgröße, für die Merkmal und Fit parametriert sind
_NATIVE_MODULE_RANGE = (10.0, 24.0)  # innerhalb dieses Bereichs wird nicht umskaliert
_SEARCH_MODULE_PX = 16           # Modulgröße, für die die Blob-Suche parametriert ist (je Suchskala)
_BLOB_SIDE_PER_MODULE = 11.0     # Blob = 10 Module + Aufweitung durch Glättung und Closing
_SEARCH_SCALES = (1.0, 0.5)      # 0.5 findet Codes mit sehr großen Modulen
MAX_CANDIDATES = 6               # Blob-Kandidaten, die grob geprüft werden
MAX_FULL_FITS = 3                # davon vollständig gefittet (nach Grobprüfung sortiert)
_MIN_SCREEN_T = 2.0              # Kandidaten mit schwächerem Rahmen nach der Grobprüfung werden nicht gefittet
_EAGER_SCREEN_T = 3.3            # so deutlicher Rahmen wird sofort gefittet (echte Codes 3.7-4.4, Fremdes ≤ 2.2)

# Mindest-Rahmengüte je Stufe (t-Statistik dunkle vs. helle Rahmen-/Quiet-Zone-Module)
_RS_MIN_FRAME_T = 2.0
_ERASURE_MIN_FRAME_T = 2.5
_ERASURE_MIN_NCC = 0.50
_ERASURE_MIN_MARGIN = 0.10
_MAX_ERASURES = 3

# Unscharfe Symbole: Codebuch, dessen Vorlagen wie das Symbol geglättet sind. Allein nicht sicher genug → der
# beste Kandidat gilt nur, wenn die Klarschrift ihn bestätigt (Kalibrierung: 657 Benchmark- und Feldbilder, 17.700
# verwackelte Gitter mit und ohne richtigen Code im Codebuch: 0 Fehlannahmen).
_BLUR_SIGMAS = (5 / 16, 7 / 16, 9 / 16, 11 / 16)  # Gauß-Unschärfe der Vorlagen in Modulen (je Symbol die passendste)
_BLUR_MIN_NCC = 0.65          # Standardstufe, Rahmen t ≥ config.SOFT_MIN_FRAME_T
_BLUR_MIN_MARGIN = 0.10
_TEXT_CANDIDATES = 8          # so viele Kandidaten bewertet die Klarschrift
_TEXT_DMX_LEAD = 0.15         # Vorsprung im Codebuch, ab dem ein Konkurrent ohne Klarschrift ausscheidet
_TEXT_MIN_LEAD = 4.0          # sonst muss die Klarschrift ihn um ≥ 4 (log. Wahrscheinlichkeit) ausschließen
_TEXT_MAX_CONTRA = 4.0        # bevorzugt die Klarschrift einen Konkurrenten so deutlich, gilt keiner
# Strenge Stufe für schwächere Belege (stark defokussiert: Rahmen t 2.5-3.0, Fremdes ≤ 2.2; NCC 0.60-0.65): nur mit
# deutlichem Abstand zu allen Konkurrenten. Belastungstest (774 Benchmark- und Feldbilder, 30.186 echte, verwackelte
# und zusätzlich geglättete Symbole), Fehlannahmen des Codebuchs vor der Klarschrift-Prüfung: mit richtigem Code 0
# (Standardstufe 1), ohne richtigen Code 1 (Standardstufe 124, darunter dieser); beide Stufen zusammen nehmen nur
# richtige Codes zusätzlich an.
BLUR_MIN_FRAME_T = 2.5        # Rahmengüte, ab der der Unschärfepfad prüft (Standardstufe ab config.SOFT_MIN_FRAME_T)
_BLUR_STRICT_MIN_NCC = 0.60
_BLUR_STRICT_MIN_MARGIN = 0.15
_BLUR_STRICT_DMX_LEAD = 0.20

# --- Rahmenmodell: L-Finder + Timing-Muster (36 Module) und Quiet Zone (44 Module, hell) ---
_frame = []
for _r in range(_N):
    for _c in range(_N):
        if _c == 0 or _r == _N - 1:
            _frame.append((_r, _c, True))
        elif _r == 0:
            _frame.append((_r, _c, _c % 2 == 0))
        elif _c == _N - 1:
            _frame.append((_r, _c, _r % 2 == 1))
for _r in range(-1, _N + 1):
    for _c in range(-1, _N + 1):
        if _r in (-1, _N) or _c in (-1, _N):
            _frame.append((_r, _c, False))
_FRAME_RC = np.array([(r, c) for r, c, _ in _frame], dtype=np.float32)
_FRAME_DARK = np.array([dark for _, _, dark in _frame], dtype=bool)
_FRAME_DARK_IDX = np.flatnonzero(_FRAME_DARK)
_FRAME_LIGHT_IDX = np.flatnonzero(~_FRAME_DARK)
_DATA_RC = np.array([(r, c) for r in range(1, _N - 1) for c in range(1, _N - 1)], dtype=np.float32)


def _sub_offsets(n: int, inner: float) -> np.ndarray:
    """n×n Abtastpunkte im inneren Anteil eines Moduls, als (x, y) in Moduleinheiten."""
    o = 0.5 + ((np.arange(n) + 0.5) / n - 0.5) * inner
    xx, yy = np.meshgrid(o, o)
    return np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)


def _grid_points(rc: np.ndarray, sub: np.ndarray) -> np.ndarray:
    """Homogene Gitterpunkte (x = Spalte, y = Zeile) aller Module × Abtastpunkte."""
    pts = (rc[:, None, ::-1] + sub[None, :, :]).reshape(-1, 2)
    return np.concatenate([pts, np.ones((len(pts), 1), np.float32)], axis=1)


_SUB_FIT = _sub_offsets(3, 0.6)
_SUB_DATA = _sub_offsets(5, 0.6)
_FIT_POINTS = _grid_points(_FRAME_RC, _SUB_FIT)
_DATA_POINTS = _grid_points(_DATA_RC, _SUB_DATA)


# --------------------------------------------------------------------------- #
#  Merkmalsbild, Sampling, Rahmen-Fit                                          #
# --------------------------------------------------------------------------- #

def speckle_feature(gray: np.ndarray) -> np.ndarray:
    """
    Helligkeit ohne Sprenkel: Erosion schließt die hellen Poren gelaserter Module, die lokale Streuung
    markiert texturierte (= markierte) Flächen zusätzlich als dunkel.
    """
    f = gray.astype(np.float32)
    eroded = cv2.GaussianBlur(cv2.erode(f, rect_kernel(3)), (0, 0), 1.0)
    mean = cv2.GaussianBlur(f, (0, 0), 2.0)
    sq_mean = cv2.GaussianBlur(f * f, (0, 0), 2.0)
    return eroded - np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))


def _homographies(quads: np.ndarray) -> np.ndarray:
    """Projektive Abbildungen Gitter [0, N]² → Viereck (TL, TR, BR, BL) für K Vierecke (Heckbert, geschlossen)."""
    q = quads.astype(np.float64)
    x0, y0, x1, y1 = q[:, 0, 0], q[:, 0, 1], q[:, 1, 0], q[:, 1, 1]
    x2, y2, x3, y3 = q[:, 2, 0], q[:, 2, 1], q[:, 3, 0], q[:, 3, 1]
    sx, sy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
    dx1, dx2, dy1, dy2 = x1 - x2, x3 - x2, y1 - y2, y3 - y2
    den = dx1 * dy2 - dx2 * dy1
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    g = (sx * dy2 - dx2 * sy) / den
    h = (dx1 * sy - sx * dy1) / den
    homographies = np.empty((len(q), 3, 3))
    homographies[:, 0, 0] = (x1 - x0 + g * x1) / _N
    homographies[:, 0, 1] = (x3 - x0 + h * x3) / _N
    homographies[:, 0, 2] = x0
    homographies[:, 1, 0] = (y1 - y0 + g * y1) / _N
    homographies[:, 1, 1] = (y3 - y0 + h * y3) / _N
    homographies[:, 1, 2] = y0
    homographies[:, 2, 0] = g / _N
    homographies[:, 2, 1] = h / _N
    homographies[:, 2, 2] = 1.0
    return homographies


def _module_means(feature: np.ndarray, quads: np.ndarray, points: np.ndarray, n_sub: int) -> np.ndarray:
    """Mittlere Merkmalswerte je Modul für K Vierecke → (K, Module)."""
    proj = np.einsum("kij,pj->kpi", _homographies(quads), points)
    w = proj[..., 2]
    w = np.where(np.abs(w) < 1e-6, 1e-6, w)
    map_x = (proj[..., 0] / w).astype(np.float32)
    map_y = (proj[..., 1] / w).astype(np.float32)
    values = cv2.remap(feature, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return values.reshape(len(quads), -1, n_sub).mean(axis=2)


def _homography_single(quad: np.ndarray) -> np.ndarray:
    """Wie _homographies für ein Viereck, mit Python-Skalaren (deutlich schneller in der Fit-Schleife)."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad.tolist()
    sx, sy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
    dx1, dx2, dy1, dy2 = x1 - x2, x3 - x2, y1 - y2, y3 - y2
    den = dx1 * dy2 - dx2 * dy1
    if abs(den) < 1e-9:
        den = 1e-9
    g = (sx * dy2 - dx2 * sy) / den
    h = (dx1 * sy - sx * dy1) / den
    return np.array([[(x1 - x0 + g * x1) / _N, (x3 - x0 + h * x3) / _N, x0],
                     [(y1 - y0 + g * y1) / _N, (y3 - y0 + h * y3) / _N, y0],
                     [g / _N, h / _N, 1.0]])


def _frame_t_single(feature: np.ndarray, quad: np.ndarray) -> float:
    """
    Trennschärfe dunkle vs. helle Rahmen-/Quiet-Zone-Module (t-Statistik mit gleich gewichteten Klassen;
    eine gepoolte Varianz würde das Viereck nach außen in den gleichmäßigen Hintergrund ziehen).
    """
    proj = _FIT_POINTS @ _homography_single(quad).T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-6):
        return -1e9
    map_x = (proj[:, 0] / w).astype(np.float32).reshape(1, -1)
    map_y = (proj[:, 1] / w).astype(np.float32).reshape(1, -1)
    values = cv2.remap(feature, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    modules = values.reshape(-1, len(_SUB_FIT)).mean(axis=1)
    dark = modules[_FRAME_DARK_IDX]
    light = modules[_FRAME_LIGHT_IDX]
    return float((light.mean() - dark.mean()) / np.sqrt((light.var() + dark.var()) / 2 + 1e-6))


def _fit_frame(feature: np.ndarray, quad: np.ndarray, steps) -> tuple[np.ndarray, float]:
    """Koordinatensuche über die 8 Eckkoordinaten; jeder verbessernde Einzelschritt wird sofort übernommen."""
    q = quad.astype(np.float32).copy()
    best_t = _frame_t_single(feature, q)
    for step in steps:
        improved = True
        while improved:
            improved = False
            for corner in range(4):
                for axis in range(2):
                    for sign in (-1.0, 1.0):
                        q[corner, axis] += sign * step
                        t = _frame_t_single(feature, q)
                        if t > best_t:
                            best_t = t
                            improved = True
                        else:
                            q[corner, axis] -= sign * step
    return q, best_t


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Ecken im Uhrzeigersinn ab links oben (Bildkoordinaten)."""
    pts = np.float32(pts)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def _contour_quad(contour: np.ndarray) -> np.ndarray:
    """Viereck aus der konvexen Hülle einer Kontur (sonst minAreaRect)."""
    hull = cv2.convexHull(contour)
    for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return _order_quad(approx.reshape(-1, 2))
    return _order_quad(cv2.boxPoints(cv2.minAreaRect(contour)))


def _initial_quad(roi: np.ndarray) -> np.ndarray | None:
    """Grobes Symbolviereck: größter dunkler Blob nach Glättung und Closing auf Modulgröße."""
    blur = cv2.GaussianBlur(roi, (0, 0), TARGET_MODULE_PX * 0.35)
    _, binary = cv2.threshold(blur.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, rect_kernel(int(TARGET_MODULE_PX) | 1))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > (TARGET_MODULE_PX * 5) ** 2]
    if not contours:
        return None
    return _contour_quad(max(contours, key=cv2.contourArea))


def _plausible_quad(quad: np.ndarray) -> bool:
    """Konvex, nicht entartet, Seitenverhältnis und Winkel im Rahmen einer (perspektivisch) gesehenen Fläche."""
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.float32)):
        return False
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    return bool(sides.min() > TARGET_MODULE_PX * 4 and sides.max() / sides.min() < 2.0)


def _fit_symbol(feature: np.ndarray, quad0: np.ndarray, screened: list, deadline: float | None
                ) -> tuple[np.ndarray | None, float]:
    """
    Orientierung und Skalierung per grobem Multistart (4 Rotationen × 3 Skalen), danach Feinfit bis 0,5 px.
    screened: die 4 Rotations-Fits der Grobprüfung (Schritt 4 px), die hier nur fortgesetzt werden.
    """
    center = quad0.mean(axis=0)
    fits = [_fit_frame(feature, quad, (2.0,)) for quad, _ in screened]
    for scale in (0.94, 1.06):
        if deadline is not None and time.perf_counter() > deadline:
            break
        for rotation in range(4):
            start = center + (np.roll(quad0, rotation, axis=0) - center) * scale
            fits.append(_fit_frame(feature, start, (4.0, 2.0)))
    quad, _ = max(fits, key=lambda f: f[1])
    quad, frame_t = _fit_frame(feature, quad, (1.0, 0.5))
    if not _plausible_quad(quad):
        return None, frame_t
    return quad, frame_t


# --------------------------------------------------------------------------- #
#  Dekodierung der Datenmodule                                                 #
# --------------------------------------------------------------------------- #

def _otsu_threshold(values: np.ndarray) -> float:
    s = np.sort(values)
    n = len(s)
    cumsum = np.cumsum(s)
    best, threshold = -1.0, float(s[n // 2])
    for i in range(4, n - 4):
        mean_a = cumsum[i - 1] / i
        mean_b = (cumsum[-1] - cumsum[i - 1]) / (n - i)
        between = i * (n - i) * (mean_a - mean_b) ** 2
        if between > best:
            best, threshold = between, float((s[i - 1] + s[i]) / 2)
    return threshold


def _rs_text(codewords: list[int], erasures=(), max_errors: int | None = None) -> tuple[str | None, int | None]:
    """Reed-Solomon-korrigierter Inhalt (auch Fremdinhalt, dann ggf. '') und Fehlerzahl; (None, None) ohne Decode."""
    decoded = rs_decode(codewords, erasures, max_errors)
    if decoded is None:
        return None, None
    return decode_ascii_codewords(decoded[0][:3]) or "", decoded[1]


@lru_cache(maxsize=1)
def _trend_basis() -> np.ndarray:
    """Orthonormalbasis für Mittelwert und linearen Helligkeitsverlauf über die 8x8 Datenmodule."""
    rows, cols = np.divmod(np.arange(64), 8)
    q, _ = np.linalg.qr(np.stack([np.ones(64), rows - 3.5, cols - 3.5], axis=1))
    return q


def _without_trend(vectors: np.ndarray) -> np.ndarray:
    """Zeilenweise ohne Mittelwert und linearen Verlauf, auf Länge 1 normiert (Nullvektor bleibt 0)."""
    q = _trend_basis()
    v = vectors - (vectors @ q) @ q.T
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _blur_spread(sigma: float) -> np.ndarray:
    """
    Anteil von Modul j (Gitterspalte -1..10) am Abtastwert von Datenmodul i (1..8), wenn das Bild mit einer
    Gauß-Unschärfe sigma (in Modulen) aufgenommen wurde; abgetastet wie im Modul-Sampling (_SUB_DATA).
    """
    offsets = np.unique(_SUB_DATA[:, 0])
    spread = np.zeros((_N - 2, _N + 2))
    for i in range(1, _N - 1):
        for col, j in enumerate(range(-1, _N + 1)):
            spread[i - 1, col] = np.mean([0.5 * (math.erf((i + o - j) / (sigma * math.sqrt(2)))
                                                 - math.erf((i + o - j - 1) / (sigma * math.sqrt(2))))
                                          for o in offsets])
    return spread


@lru_cache(maxsize=1)
def _blur_codebooks() -> tuple[list[str], list[np.ndarray]]:
    """
    Codebücher für unscharfe Aufnahmen (je _BLUR_SIGMAS): Datenmodule aller Codes, wie sie geglättet erscheinen –
    Nachbarmodule, Rahmen und Quiet Zone strahlen ein –, ohne Mittelwert und linearen Verlauf, normiert.
    """
    codes, grids = all_code_grids()
    full = np.ones((len(codes), _N + 2, _N + 2), np.float32)  # 1 = hell; Quiet Zone als äußerer Ring
    full[:, 1:-1, 1:-1] = grids.reshape(-1, _N, _N)
    books = []
    for sigma in _BLUR_SIGMAS:
        spread = _blur_spread(sigma).astype(np.float32)
        inside = spread.sum(axis=1)
        outside = 1.0 - np.outer(inside, inside)  # außerhalb des 12x12-Gitters: helles Etikett
        pred = np.einsum("ij,njk,lk->nil", spread, full, spread) + outside
        books.append(_without_trend(pred.reshape(len(codes), -1)).astype(np.float32))
    return codes, books


@lru_cache(maxsize=1)
def _rect_data_maps() -> tuple[np.ndarray, np.ndarray]:
    """Abtastpunkte (je 5x5) der 8x8 Datenmodule im entzerrten Symbol (_SYMBOL_REGION, _RECT_PX)."""
    offsets = np.unique(_SUB_DATA[:, 0])
    pos = ((np.arange(1, _N - 1)[:, None] - _SYMBOL_REGION[0] + offsets[None, :]) * _RECT_PX).ravel()
    map_x, map_y = np.meshgrid(pos.astype(np.float32), pos.astype(np.float32))
    return map_x, map_y


def blur_candidates(gray: np.ndarray, quad, frame_t: float) -> tuple[list[tuple[str, float]], bool] | None:
    """
    Unscharfes Symbol: die _TEXT_CANDIDATES besten Codes im Codebuch mit Unschärfemodell (das Codebuch der
    Unschärfestufe mit der höchsten besten Korrelation) → ([(Code, NCC), ...] bester zuerst, nur strenge Stufe);
    None, wenn der beste Code weder nach der Standard- noch nach der strengen Stufe eindeutig genug führt
    (frame_t: Rahmengüte des Fits) oder das scharfe Codebuch einen anderen nennt.
    Abgetastet wird das aus dem Kamerabild entzerrte Symbol (wie in der Kalibrierung).
    """
    if frame_t < BLUR_MIN_FRAME_T:
        return None
    feature = speckle_feature(_rectify(gray, quad, _SYMBOL_REGION, _RECT_PX))
    map_x, map_y = _rect_data_maps()
    values = cv2.remap(feature, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    values = values.reshape(_N - 2, len(map_x) // (_N - 2), _N - 2, -1).mean(axis=(1, 3)).ravel()

    sharp_codes, sharp_book = codebook_data_patterns()
    centered = values - values.mean()
    sharp_best = sharp_codes[int(np.argmax(sharp_book @ (centered / max(np.linalg.norm(centered), 1e-9))))]

    codes, books = _blur_codebooks()
    obs = _without_trend(values[None].astype(np.float64))[0].astype(np.float32)
    scores = max((book @ obs for book in books), key=lambda s: float(s.max()))
    top = np.argpartition(scores, -(_TEXT_CANDIDATES + 1))[-(_TEXT_CANDIDATES + 1):]
    top = top[np.argsort(scores[top])[::-1]]
    ranked = [(codes[i], float(scores[i])) for i in top]
    best, ncc1 = ranked[0]
    margin, lead = ncc1 - ranked[1][1], ncc1 - ranked[-1][1]
    standard = frame_t >= config.SOFT_MIN_FRAME_T and ncc1 >= _BLUR_MIN_NCC and margin >= _BLUR_MIN_MARGIN \
        and lead >= _TEXT_DMX_LEAD
    strict = ncc1 >= _BLUR_STRICT_MIN_NCC and margin >= _BLUR_STRICT_MIN_MARGIN and lead >= _BLUR_STRICT_DMX_LEAD
    if best != sharp_best or not (standard or strict):
        return None
    return ranked[:_TEXT_CANDIDATES], not standard


def confirm_with_text(candidates: list[tuple[str, float]], text_scores: dict[str, float],
                      strict: bool = False) -> tuple[bool, float]:
    """
    Gemeinsame Regel für blur_candidates() und die Klarschrift (log. Wahrscheinlichkeit je Kandidat): jeder
    Konkurrent muss im Codebuch um _TEXT_DMX_LEAD zurückliegen oder von der Klarschrift um _TEXT_MIN_LEAD
    ausgeschlossen werden; bevorzugt die Klarschrift einen Konkurrenten deutlich, gilt keiner. Hat nur die strenge
    Stufe den Kandidaten zugelassen (strict), muss die Klarschrift jeden Konkurrenten selbst ausschließen.
    → (angenommen, kleinster Klarschrift-Abstand des besten Kandidaten zu den Konkurrenten, auch negativ)
    """
    best, ncc1 = candidates[0]
    if not math.isfinite(text_scores[best]):
        return False, float("-inf")
    min_lead = float("inf")
    for code, ncc in candidates[1:]:
        lead = text_scores[best] - text_scores[code]
        min_lead = min(min_lead, lead)
        if lead <= -_TEXT_MAX_CONTRA or ((strict or ncc1 - ncc < _TEXT_DMX_LEAD) and lead < _TEXT_MIN_LEAD):
            return False, min_lead
    return True, min_lead


def decode_data_modules(values: np.ndarray, frame_t: float) -> dict:
    """
    64 Datenmodul-Werte (hell = groß) → Code mit Stufe.
    Reed-Solomon und Codebuch-Korrelation müssen übereinstimmen; ein Widerspruch verwirft das Symbol.
    Ein fehlerfrei RS-dekodierbarer Fremdinhalt (kein Horden-Code) wird nie per Korrelation umgedeutet.
    """
    codes, book = codebook_data_patterns()
    out = {"code": None, "tier": None, "ncc": 0.0, "margin": 0.0, "frame_t": float(frame_t),
           "rs_errors": None, "erasures": 0, "best": None, "conflict": False}
    centered = values - values.mean()
    norm = float(np.linalg.norm(centered))
    if norm < 1e-6:
        return out
    scores = book @ (centered / norm).astype(np.float32)
    top2 = np.argpartition(scores, -2)[-2:]
    best_idx, second_idx = top2[np.argsort(scores[top2])[::-1]]
    best = codes[best_idx]
    out.update(ncc=float(scores[best_idx]), margin=float(scores[best_idx] - scores[second_idx]), best=best)

    threshold = _otsu_threshold(values)
    dark = values < threshold
    codewords = codewords_from_dark_modules(dark)

    rs_text, rs_errors = _rs_text(codewords)
    if rs_text is not None:
        rs_code = dmx_text_to_code(rs_text)
        if rs_code != best:
            logger.warning(f"[MODUL] Reed-Solomon liefert '{rs_text}', Codebuch '{best}' → verworfen.")
            out["conflict"] = True
            return out
        if frame_t >= _RS_MIN_FRAME_T:
            out.update(code=rs_code, tier="rs", rs_errors=rs_errors)
            return out

    spread = max(float(values[~dark].mean() - values[dark].mean()) if dark.any() and (~dark).any() else 0.0, 1e-6)
    reliability = np.abs(values - threshold) / spread
    cw_index, _ = data_module_codewords()
    cw_reliability = np.array([reliability[cw_index == i].min() for i in range(len(codewords))])
    unreliable = [int(i) for i in np.argsort(cw_reliability)]
    for n_erasures in range(1, _MAX_ERASURES + 1):
        # 2·Fehler + Löschungen ≤ 4: mindestens ein Prüfsymbol bleibt zur Fehlererkennung übrig
        text, rs_errors = _rs_text(codewords, unreliable[:n_erasures], max_errors=(4 - n_erasures) // 2)
        code = dmx_text_to_code(text)
        if code is None:
            continue  # kein Decode oder Fehlkorrektur in Fremdinhalt
        if code != best:
            logger.warning(f"[MODUL] RS mit Löschungen liefert '{code}', Codebuch '{best}' → verworfen.")
            out["conflict"] = True
            return out
        if frame_t >= _ERASURE_MIN_FRAME_T and out["ncc"] >= _ERASURE_MIN_NCC and out["margin"] >= _ERASURE_MIN_MARGIN:
            out.update(code=code, tier="rs_erasure", rs_errors=rs_errors, erasures=n_erasures)
            return out
        break

    if frame_t >= config.SOFT_MIN_FRAME_T and out["ncc"] >= config.SOFT_MIN_NCC \
            and out["margin"] >= config.SOFT_MIN_MARGIN:
        out.update(code=best, tier="soft")
    return out


# --------------------------------------------------------------------------- #
#  Kandidatensuche                                                             #
# --------------------------------------------------------------------------- #

def _dark_blobs(gray: np.ndarray, module_px: int) -> list[tuple[int, int, int, int, float, np.ndarray]]:
    """
    Kompakte dunkle Flächen in Symbolgröße (4,5-14 Module) nach lokaler Hintergrundsubtraktion
    → (x, y, w, h, Score, Hüllviereck). Mehrere Schwellen, weil Lüftungsschlitze und Kanten die
    Otsu-Schwelle verschieben und den Code zerteilen oder mit der Klarschrift verschmelzen.
    """
    f = gray.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), module_px * 0.35)
    background = cv2.GaussianBlur(cv2.dilate(blur, rect_kernel(2 * module_px - 1)), (0, 0), module_px * 0.6)
    darkness = np.clip(background - blur, 0, 255).astype(np.uint8)
    otsu_threshold, _ = cv2.threshold(darkness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blobs = []
    for factor in (0.35, 0.5, 0.75, 1.0):
        _, binary = cv2.threshold(darkness, max(2.0, otsu_threshold * factor), 255, cv2.THRESH_BINARY)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, rect_kernel(module_px | 1))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / h
            fill = cv2.contourArea(contour) / float(w * h)
            if 0.7 < aspect < 1.4:
                side = max(w, h)
                if module_px * 4.5 <= side <= module_px * 14 and fill >= 0.35:
                    blobs.append((x, y, w, h, fill * min(w, h) / side, _contour_quad(contour)))
            elif 0.45 < aspect <= 0.7 or 1.4 <= aspect < 2.2:
                # Code und Klarschrift zu einem Blob verschmolzen: beide quadratischen Enden als Kandidaten
                s = min(w, h)
                if not module_px * 4.5 <= s <= module_px * 14:
                    continue
                ends = [(x, y), (x, y + h - s)] if h > w else [(x, y), (x + w - s, y)]
                for ex, ey in ends:
                    square = np.float32([[ex, ey], [ex + s, ey], [ex + s, ey + s], [ex, ey + s]])
                    blobs.append((ex, ey, s, s, 0.8 * fill, square))
    return blobs


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_symbol_candidates(gray: np.ndarray, search_boxes=(), max_candidates: int = MAX_CANDIDATES) -> list[dict]:
    """
    Symbolkandidaten in den Suchbereichen (YOLO-DMX-Boxen mit Rand, sonst Gesamtbild).

    Returns:
        [{"box": (x1, y1, x2, y2) Blob, "module_px": geschätzte Modulgröße, "score": float,
          "quad": Hüllviereck des Blobs im Bild}, ...]
    """
    h_img, w_img = gray.shape[:2]
    regions = []
    for box in list(search_boxes)[:2]:
        x1, y1, x2, y2 = (int(v) for v in box)
        pad = max(32, int(max(x2 - x1, y2 - y1) * 0.12))
        regions.append((max(0, x1 - pad), max(0, y1 - pad), min(w_img, x2 + pad), min(h_img, y2 + pad)))
    if not regions:
        regions.append((0, 0, w_img, h_img))

    candidates = []
    for rx1, ry1, rx2, ry2 in regions:
        region = gray[ry1:ry2, rx1:rx2]
        if min(region.shape[:2]) < _SEARCH_MODULE_PX * 5:
            continue
        for scale in _SEARCH_SCALES:
            img = region if scale == 1.0 else cv2.resize(region, None, fx=scale, fy=scale,
                                                         interpolation=cv2.INTER_AREA)
            for x, y, w, h, score, quad in _dark_blobs(img, _SEARCH_MODULE_PX):
                box = (rx1 + x / scale, ry1 + y / scale, rx1 + (x + w) / scale, ry1 + (y + h) / scale)
                candidates.append({"box": box, "module_px": max(w, h) / scale / _BLOB_SIDE_PER_MODULE,
                                   "score": score, "quad": quad / scale + np.float32([rx1, ry1])})

    candidates.sort(key=lambda c: -c["score"])
    kept = []
    for cand in candidates:
        # nur echte Dubletten verwerfen: Code-Blob und Code+Text-Blob überlappen stark, beide bleiben Kandidaten
        if all(_iou(cand["box"], k["box"]) < 0.8 for k in kept):
            kept.append(cand)
    return kept[:max_candidates]


def _box_candidate(box) -> dict | None:
    """
    Symbolkandidat direkt aus einer YOLO-DataMatrix-Box. Trainiert ist die Box als Code + Rand von
    max(10 px, 10 % der Codeseite) (prepare_dataset_v2.boxes_from_corners); ohne diesen Rand ergibt sie ein
    achsparalleles Startviereck. Hilft, wenn die Blob-Suche den Code nicht sauber abgrenzt, z. B. bei frontaler
    Kamera, wenn die nahe Klarschrift mit dem Code zu einem fast quadratischen Blob verschmilzt.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    pad = max(10.0, max(x2 - x1, y2 - y1) / 12.0)
    x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 - pad, y2 - pad
    if min(x2 - x1, y2 - y1) < 2 * _N:
        return None
    return {"box": (x1, y1, x2, y2), "module_px": max(x2 - x1, y2 - y1) / _N, "score": 0.0,
            "quad": np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])}


# --------------------------------------------------------------------------- #
#  Öffentliche Schnittstelle                                                   #
# --------------------------------------------------------------------------- #

# Klarschrift unter dem Symbol in Moduleinheiten (0-2 Module Abstand, ~4-5 Module hoch, leicht nach rechts versetzt)
_TEXT_REGION = (0.0, _N + 1.2, _N + 0.15, _N + 7.0)
# Klarschriftzeile für die Kandidatenbewertung: breiter (das erste Zeichen ragt teils über den Code hinaus) und ohne
# die dunkle Etikettkante darunter
_TEXT_LINE_REGION = (-1.5, _N + 1.5, _N + 1.0, _N + 6.6)
_SYMBOL_REGION = (-1.0, _N + 1.0, -1.0, _N + 1.0)  # Symbol mit Quiet-Zone-Ring
_RECT_PX = 16  # Pixel je Modul der entzerrten Ausschnitte für Unschärfemodell und Klarschriftzeile


def _rectify(image: np.ndarray, quad, region, px_per_module: float) -> np.ndarray:
    """Entzerrter, aufrechter Bildausschnitt region = (x0, x1, y0, y1) in Moduleinheiten des Symbolgitters."""
    x0, x1, y0, y1 = region
    s = float(px_per_module)
    to_grid = np.array([[1.0 / s, 0.0, x0], [0.0, 1.0 / s, y0], [0.0, 0.0, 1.0]])
    matrix = _homographies(np.float32(quad)[None])[0] @ to_grid
    size = (int((x1 - x0) * s), int((y1 - y0) * s))
    return cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def text_crop_from_quad(frame: np.ndarray, quad, px_per_module: int = 16) -> np.ndarray:
    """Entzerrter, aufrechter Ausschnitt der Klarschrift unter dem Code (unabhängig von Drehung und Perspektive)."""
    return _rectify(frame, quad, _TEXT_REGION, px_per_module)


def text_line_from_quad(gray: np.ndarray, quad) -> np.ndarray:
    """Klarschriftzeile für die Kandidatenbewertung (confirm_with_text), entzerrt wie text_crop_from_quad()."""
    return _rectify(gray, quad, _TEXT_LINE_REGION, _RECT_PX)


def _rank(result: dict) -> tuple:
    """Reed-Solomon vor Soft (nach Marge) vor nicht angenommenen Kandidaten (nur fürs Log, nach Korrelation)."""
    if result["tier"] in ("rs", "rs_erasure"):
        return (2, result["ncc"])
    return (1, result["margin"]) if result["tier"] == "soft" else (0, result["ncc"])


def _better(result: dict | None, best: dict | None) -> dict | None:
    """Das nach _rank bessere Ergebnis; ein fehlgeschlagener Fit (None) ändert nichts."""
    if result is not None and (best is None or _rank(result) > _rank(best)):
        return result
    return best


def _accepted(result: dict | None) -> bool:
    return result is not None and result["tier"] is not None


def _prepare_candidate(gray: np.ndarray, cand: dict) -> dict | None:
    """ROI (Blob + 20 %), ggf. auf die Ziel-Modulgröße skaliert, Merkmalsbild, Startviereck und Grobprüfung."""
    x1, y1, x2, y2 = cand["box"]
    side = max(x2 - x1, y2 - y1)
    margin = side * 0.2
    h_img, w_img = gray.shape[:2]
    rx1, ry1 = int(max(0, x1 - margin)), int(max(0, y1 - margin))
    rx2, ry2 = int(min(w_img, x2 + margin)), int(min(h_img, y2 + margin))
    roi = gray[ry1:ry2, rx1:rx2]
    module_px = cand["module_px"]
    lo, hi = _NATIVE_MODULE_RANGE
    scale = 1.0 if lo <= module_px <= hi else float(np.clip(TARGET_MODULE_PX / max(module_px, 1e-3), 0.25, 3.0))
    if scale == 1.0:
        roi_scaled = roi.astype(np.float32)
    else:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        roi_scaled = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=interpolation).astype(np.float32)

    quad0 = (cand["quad"] - np.float32([rx1, ry1])) * scale if cand.get("quad") is not None \
        else _initial_quad(roi_scaled)
    if quad0 is None:
        return None
    feature = speckle_feature(roi_scaled)
    screened = [_fit_frame(feature, np.roll(quad0, rotation, axis=0), (4.0,)) for rotation in range(4)]
    return {"feature": feature, "quad0": quad0, "scale": scale, "offset": np.float32([rx1, ry1]),
            "screened": screened, "screen_t": max(t for _, t in screened)}


def _try_prepare(gray: np.ndarray, cand: dict) -> dict | None:
    try:
        return _prepare_candidate(gray, cand)
    except cv2.error as e:
        logger.debug(f"[MODUL] Kandidat {cand['box']} Fehler: {e}")
        return None


def _read_prepared(prep: dict, deadline: float | None) -> dict | None:
    quad, frame_t = _fit_symbol(prep["feature"], prep["quad0"], prep["screened"], deadline)
    if quad is None:
        return None
    values = _module_means(prep["feature"], quad[None], _DATA_POINTS, len(_SUB_DATA))[0]
    result = decode_data_modules(values, frame_t)
    result["quad"] = quad / prep["scale"] + prep["offset"]
    return result


def read_dmx_modules(frame: np.ndarray, search_boxes=(), deadline: float | None = None) -> dict:
    """
    Liest eine 10x10-DataMatrix über den Modul-Decoder.

    Args:
        frame: Kamerabild (BGR oder Graustufen).
        search_boxes: YOLO-DataMatrix-Boxen (x1, y1, x2, y2), beste zuerst; leer = Gesamtbild. Treffen die
                      Blob-Kandidaten das Symbol nicht, dient die Box selbst als Startviereck.
        deadline: time.perf_counter()-Zeitpunkt, nach dem keine weiteren Kandidaten mehr geprüft werden.

    Returns:
        dict mit code, tier ("rs" | "rs_erasure" | "soft" | None), ncc, margin, frame_t, rs_errors,
        erasures, quad (4 Ecken im Bild, L-Finder-Ecke links unten = Index 3), candidates, ms.
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    empty = {"code": None, "tier": None, "ncc": 0.0, "margin": 0.0, "frame_t": 0.0, "rs_errors": None,
             "erasures": 0, "best": None, "quad": None}
    best = None
    fits = 0
    candidates = find_symbol_candidates(gray, search_boxes)
    pending = []
    for index, cand in enumerate(candidates):
        if deadline is not None and index > 0 and time.perf_counter() > deadline:
            break
        prep = _try_prepare(gray, cand)
        if prep is None:
            continue
        if prep["screen_t"] < _EAGER_SCREEN_T:
            pending.append(prep)
            continue
        # Deutlicher Rahmen: sofort fitten; Reed-Solomon oder Soft beendet die Suche
        fits += 1
        best = _better(_read_prepared(prep, deadline), best)
        if _accepted(best):
            break

    if not _accepted(best):
        pending.sort(key=lambda p: -p["screen_t"])
        for prep in pending:
            if fits >= MAX_FULL_FITS or prep["screen_t"] < _MIN_SCREEN_T:
                break
            if deadline is not None and fits > 0 and time.perf_counter() > deadline:
                break
            fits += 1
            best = _better(_read_prepared(prep, deadline), best)
            if _accepted(best):
                break

    # Kein Blob-Kandidat traf das Symbol (kein Code, Rahmen unter der Soft-Schwelle, ab der Unschärfemodell und
    # Klarschrift-Abgleich ihn nutzen): Startviereck aus der YOLO-Box selbst (ohne den Rand des Trainings). Ein
    # Widerspruch zwischen Reed-Solomon und Codebuch bleibt bestehen und wird nicht durch einen Neufit überstimmt.
    n_candidates = len(candidates)
    box_cands = []
    if best is None or (best["tier"] is None and not best["conflict"] and best["frame_t"] < config.SOFT_MIN_FRAME_T):
        box_cands = [c for c in map(_box_candidate, list(search_boxes)[:2]) if c is not None]
    for cand in box_cands:
        if deadline is not None and fits > 0 and time.perf_counter() > deadline:
            break
        n_candidates += 1
        prep = _try_prepare(gray, cand)
        if prep is None or prep["screen_t"] < _MIN_SCREEN_T:
            continue
        fits += 1
        best = _better(_read_prepared(prep, deadline), best)
        if _accepted(best):
            break

    out = dict(best or empty)
    out["candidates"] = n_candidates
    out["ms"] = int((time.perf_counter() - t0) * 1000)
    if out["tier"]:
        logger.info(f"[MODUL] '{out['code']}' ({out['tier']}, NCC={out['ncc']:.2f}, Marge={out['margin']:.2f}, "
                    f"Rahmen t={out['frame_t']:.2f}, RS-Fehler={out['rs_errors']}, Löschungen={out['erasures']}, "
                    f"{out['candidates']} Kandidaten, {out['ms']}ms)")
    else:
        logger.info(f"[MODUL] Kein Code (bester Kandidat '{out['best']}' NCC={out['ncc']:.2f}, "
                    f"Marge={out['margin']:.2f}, t={out['frame_t']:.2f}, {out['candidates']} Kandidaten, {out['ms']}ms)")
    return out
