# Copyright (c) 2026 Alexandros Kremidas
"""YOLO-Etikettdetektion: Modellauswahl und Umwandlung der Detektionen für scanner.scan_2class()."""

import logging
import os
import sys

logger = logging.getLogger(__name__)

APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))

# Trainierte Modelle in Prioritätsreihenfolge: 2-Klassen (datamatrix + text), dann 1-Klassen (Etikett)
MODEL_2CLASS = os.path.join("runs", "detect", "training_runs_v2", "horde_2class", "weights", "best.pt")
MODEL_1CLASS = os.path.join("runs", "detect", "training_runs", "horde_model", "weights", "best.pt")
BASE_MODEL = "yolov10n.pt"

# Vorhersage-Schwelle aller Aufrufer (Anzeige, Scan, Benchmark)
PREDICT_CONF = 0.15


def find_model_path(app_dir: str = APP_DIR) -> tuple[str, bool]:
    """Bestes verfügbares Modell → (Pfad, is_2class). Fallback ist das untrainierte Basismodell."""
    path_2class = os.path.join(app_dir, MODEL_2CLASS)
    if os.path.exists(path_2class):
        return path_2class, True
    path_1class = os.path.join(app_dir, MODEL_1CLASS)
    if os.path.exists(path_1class):
        return path_1class, False
    base_dir = sys._MEIPASS if getattr(sys, "frozen", False) else app_dir
    return os.path.join(base_dir, BASE_MODEL), False


def load_model(app_dir: str = APP_DIR):
    """Lädt das beste verfügbare YOLO-Modell → (Modell, is_2class)."""
    from ultralytics import YOLO

    path, is_2class = find_model_path(app_dir)
    if path.endswith(BASE_MODEL):
        logger.warning(f"Kein trainiertes Modell gefunden, nutze Basismodell: {path}")
    else:
        logger.info(f"{'2-Klassen' if is_2class else '1-Klassen'} YOLO-Modell geladen: {path}")
    return YOLO(path), is_2class


def extract_detections(result, min_conf: float | None = None) -> list[dict]:
    """Ultralytics-Ergebnis → [{"cls", "conf", "box": (x1, y1, x2, y2)}]; optional nur conf > min_conf."""
    detections = []
    for box in result.boxes:
        conf = float(box.conf[0])
        if min_conf is not None and conf <= min_conf:
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        detections.append({"cls": int(box.cls[0]), "conf": conf, "box": (x1, y1, x2, y2)})
    return detections


def box_overlap(a, b) -> float:
    """Schnittfläche zweier Boxen (x1, y1, x2, y2) relativ zur kleineren: 0 = getrennt, 1 = eine in der anderen."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def label_regions(detections: list[dict], dmx_min_conf: float = 0.70, txt_min_conf: float = 0.35) -> list[tuple]:
    """
    Etiketten für den Auto-Scan: jede sichere DataMatrix- (Klasse 0) oder Text-Detektion (Klasse 1) samt aller
    Detektionen, die sie überlappen (Code und Klarschrift eines Etiketts) → Hüllboxen (x1, y1, x2, y2),
    sicherste zuerst.
    """
    min_conf = {0: dmx_min_conf, 1: txt_min_conf}
    regions = []
    for sure in sorted(detections, key=lambda d: -d["conf"]):
        if sure["conf"] < min_conf.get(sure["cls"], float("inf")):
            continue
        if any(box_overlap(sure["box"], region) > 0 for region in regions):
            continue
        boxes = [d["box"] for d in detections if box_overlap(d["box"], sure["box"]) > 0]
        regions.append((min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes)))
    return regions
