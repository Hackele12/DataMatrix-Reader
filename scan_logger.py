# Copyright (c) 2026 Alexandros Kremidas
"""
scan_logger.py — Strukturiertes Scan-Logging für DataDetector

Schreibt für jeden Scan-Vorgang einen kompakten, maschinenlesbaren JSON-Lines Record
in eine .jsonl-Datei und speichert das zugehörige Kamerabild. Designed für nachgelagerte
Auswertung durch externe Programme.

Features:
- JSON-Lines Format (.jsonl): Ein JSON-Record pro Zeile, streambar und verarbeitbar
- Qualitäts-Grading (A/B/C/D) mit diagnostischen Flags
- Bildspeicherung bei Fehlschlägen (optional für alle Scans)
- Festplattenschutz: Bei weniger als 2 GB freiem Speicher wird NICHTS mehr gespeichert
- Aufbewahrungsdauer der Bilder (30/50/75/100 Tage, Standard 100, im Log Analyzer einstellbar): Bilder älterer Scans
  werden gelöscht, die Scan-Datensätze bleiben erhalten
- Session-Statistiken (im RAM + Zusammenfassung bei Shutdown)
- Scan-IDs mit Anlage/Kamera und laufender Nummer pro Tag (z.B. SCN-20261006-001413-APS4-Front-0001)
- Scans je Horde: jede Anlage zählt in ihrer Datei horde_scans.json, im Scan-Datensatz steht die Summe aller Anlagen
- Alte Tages-Logdateien (scans_*.jsonl) werden in scans.jsonl zusammengeführt
- Logs früherer Einzelkamera-Versionen (direkt im Log-Verzeichnis) kommen in den Ordner der ersten Kamera
"""

import json
import logging
import os
import re
import shutil
import time
import threading
from datetime import datetime

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Konstanten & Hilfsfunktionen                                                #
# --------------------------------------------------------------------------- #
_MIN_FREE_GB = 2.0                # Weniger freier Speicher → Logging pausiert
_DISK_CHECK_INTERVAL_S = 30.0     # Alle 30s erneut prüfen
_IMAGE_JPEG_QUALITY = 85          # JPEG-Qualität für gespeicherte Bilder
_COUNTER_TAIL_BYTES = 1 << 20     # Ende der Log-Datei, in dem nach einem Neustart die letzte Nummer des Tages steht
SLOW_SCAN_MS = 2000               # längere Scans bekommen das Flag SLOW_SCAN (Zeitbudget 3 s, Abbruch nach 5 s)

DEFAULT_PLANT = "APS4"                     # Anlage, wenn config.json keinen Anlagennamen ("plant") enthält
DEFAULT_CAMERA_NAMES = ("Front", "Back")   # Kamera 1 und 2 einer Anlage (TCP-Port 9500 bzw. 9501)
DEFAULT_PLANTS_DIR = r"U:\WET-APS"         # ein Unterordner pro Anlage (config.json: "plants_dir")
PLANT_LOG_SUBDIR = "DataMatrixReader"      # Scan-Logs und Bilder: <Anlagen-Ordner>\<Anlage>\DataMatrixReader
DEFAULT_LOG_DIR = os.path.join(DEFAULT_PLANTS_DIR, DEFAULT_PLANT, PLANT_LOG_SUBDIR)
HORDE_SCANS_FILE = "horde_scans.json"      # im Log-Verzeichnis jeder Anlage: Scans je Horde, {"W039": 12, ...}
HORDE_SCAN_LIMIT = 10_000                  # mehr Scans einer Horde: der Reader zeigt die Zahl rot mit ⚠
_OTHER_PLANTS_TTL_S = 60.0                 # Zähldateien der anderen Anlagen höchstens einmal pro Minute lesen
IMAGE_RETENTION_FILE = "image_retention.json"  # im Log-Verzeichnis jeder Anlage: {"days": 100}
IMAGE_RETENTION_CHOICES = (30, 50, 75, 100)    # im Log Analyzer wählbare Aufbewahrungsdauer der Bilder in Tagen
DEFAULT_IMAGE_RETENTION_DAYS = 100             # Bilder älterer Scans werden gelöscht, die Scan-Datensätze bleiben
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
_SCAN_ID_TIME = re.compile(r"^SCN-(\d{8}-\d{6})")


def plant_name(config: dict) -> str:
    """Anlagenname aus config.json, z.B. APS4 (jede Anlage hat einen eigenen Rechner mit eigener Config)."""
    plant = config.get("plant")
    return DEFAULT_PLANT if plant is None else str(plant).strip()


def plants_dir(config: dict) -> str:
    return str(config.get("plants_dir") or DEFAULT_PLANTS_DIR)


def plant_log_dir(config: dict) -> str:
    """Log-Verzeichnis der eingestellten Anlage, z.B. U:\\WET-APS\\APS4\\DataMatrixReader."""
    return os.path.join(plants_dir(config), plant_name(config), PLANT_LOG_SUBDIR)


def list_plants(config: dict) -> list[str]:
    """Anlagen zur Auswahl = Unterordner des Anlagen-Ordners (leer, wenn er nicht erreichbar ist)."""
    try:
        names = [e.name for e in os.scandir(plants_dir(config)) if e.is_dir() and not e.name.startswith((".", "$"))]
    except OSError:
        return []
    return sorted(names, key=lambda n: [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", n)])


def camera_name(camera: dict, number: int) -> str:
    """Kameraname aus config.json; fehlt er oder ist es der frühere Standardname „Kamera N“: Front, Back, Cam3, ..."""
    name = str(camera.get("name") or "").strip()
    if not name or re.fullmatch(rf"kamera\s*{number}", name, re.IGNORECASE):
        return DEFAULT_CAMERA_NAMES[number - 1] if number <= len(DEFAULT_CAMERA_NAMES) else f"Cam{number}"
    return name


def camera_full_name(plant: str, name: str) -> str:
    """Anlage und Kamera, z.B. APS4-Front (Oberfläche: „Kamera APS4-Front“; auch Teil der Scan-ID)."""
    return f"{plant}-{name}" if plant else name


# --------------------------------------------------------------------------- #
#  Scans je Horde                                                              #
# --------------------------------------------------------------------------- #
_horde_lock = threading.Lock()
_other_plants = {"own": None, "time": 0.0, "counts": {}}  # Zähldatei einer anderen Anlage → {Code: Scans}


def _read_horde_counts(path: str) -> dict[str, int]:
    """Zähldatei → {Code: Scans}; fehlt sie, wurde dort noch nichts gezählt."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("keine Zählerstände")
    return {str(code): int(count) for code, count in data.items()}


def _write_json_atomic(path: str, data) -> None:
    """Temporäre Datei + Austausch: ein Absturz oder Netzwerkfehler hinterlässt nie eine halbe Datei."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    for _attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # der Rechner einer anderen Anlage liest die Datei gerade
            time.sleep(0.05)
    os.replace(tmp, path)


def _other_plants_horde_counts(own_dir: str, config: dict) -> dict[str, dict[str, int]]:
    """Zählerstände der anderen Anlagen (Zähldatei → {Code: Scans}), höchstens einmal pro Minute neu gelesen."""
    cache = _other_plants
    if cache["own"] == own_dir and time.monotonic() - cache["time"] < _OTHER_PLANTS_TTL_S:
        return cache["counts"]
    plants = list_plants(config)
    if plants or cache["own"] != own_dir:  # Anlagen-Ordner nicht erreichbar: letzten Stand behalten
        counts = {}
        for plant in plants:
            path = os.path.join(plant_log_dir({**config, "plant": plant}), HORDE_SCANS_FILE)
            if os.path.normcase(os.path.normpath(os.path.dirname(path))) == own_dir:
                continue
            try:
                counts[path] = _read_horde_counts(path)
            except (OSError, ValueError) as e:
                logger.warning(f"Horden-Zähler: {path} nicht lesbar, letzter Stand gilt weiter: {e}")
                if path in cache["counts"]:
                    counts[path] = cache["counts"][path]
        cache["counts"] = counts
    cache["own"], cache["time"] = own_dir, time.monotonic()
    return cache["counts"]


def count_horde_scan(plant_dir: str, config: dict, code: str) -> int | None:
    """
    Zählt einen Scan der Horde in der Zähldatei dieser Anlage (plant_dir = ihr Log-Verzeichnis) → Scans der Horde
    über alle Anlagen; die Dateien der anderen Anlagen werden nur gelesen. None, wenn nicht gezählt werden konnte.
    Dauert auf dem Netzlaufwerk einige 100 ms.
    """
    path = os.path.join(plant_dir, HORDE_SCANS_FILE)
    with _horde_lock:
        try:
            counts = _read_horde_counts(path)
            counts[code] = counts.get(code, 0) + 1
            _write_json_atomic(path, counts)
        except (OSError, ValueError) as e:  # Datei bleibt unverändert, sonst gingen alle Zählerstände verloren
            logger.error(f"Horden-Zähler: Scan von {code} nicht gezählt ({path}): {e}")
            return None
        others = _other_plants_horde_counts(os.path.normcase(os.path.normpath(plant_dir)), config)
        return counts[code] + sum(plant_counts.get(code, 0) for plant_counts in others.values())


# --------------------------------------------------------------------------- #
#  Aufbewahrungsdauer der Bilder                                               #
# --------------------------------------------------------------------------- #
def read_image_retention_days(log_dir: str) -> int:
    """
    Aufbewahrungsdauer der Bilder dieser Anlage in Tagen (eingestellt im Log Analyzer). Fehlt die Datei oder ist sie
    nicht lesbar, gilt die längste Dauer: lieber ein Bild zu lange behalten als zu früh löschen.
    """
    try:
        with open(os.path.join(log_dir, IMAGE_RETENTION_FILE), encoding="utf-8") as f:
            days = int(json.load(f)["days"])
    except FileNotFoundError:
        return DEFAULT_IMAGE_RETENTION_DAYS
    except (OSError, ValueError, TypeError, KeyError) as e:
        logger.warning(f"Aufbewahrungsdauer der Bilder in '{log_dir}' nicht lesbar, es gelten "
                       f"{DEFAULT_IMAGE_RETENTION_DAYS} Tage: {e}")
        return DEFAULT_IMAGE_RETENTION_DAYS
    return days if days > 0 else DEFAULT_IMAGE_RETENTION_DAYS


def write_image_retention_days(log_dir: str, days: int) -> None:
    if int(days) <= 0:
        raise ValueError(f"Ungültige Aufbewahrungsdauer: {days} Tage")
    _write_json_atomic(os.path.join(log_dir, IMAGE_RETENTION_FILE), {"days": int(days)})


def _image_time(entry: os.DirEntry) -> float:
    """Zeitpunkt des Scans aus dem Dateinamen (Scan-ID), sonst Änderungszeit der Datei."""
    match = _SCAN_ID_TIME.match(entry.name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d-%H%M%S").timestamp()
        except ValueError:
            pass
    return entry.stat().st_mtime


def purge_old_images(log_dir: str, days: int, now: float | None = None) -> int:
    """
    Löscht die Bilder aller Scans, die länger als days Tage her sind (images-Ordner der Kameras und des
    Hauptverzeichnisses). Die Scan-Datensätze in scans.jsonl bleiben unverändert. → Anzahl gelöschter Bilder
    """
    cutoff = (time.time() if now is None else now) - days * 86400
    image_dirs = [os.path.join(log_dir, "images")]
    try:
        image_dirs += [os.path.join(e.path, "images") for e in os.scandir(log_dir)
                       if e.is_dir() and e.name.lower() != "images" and not e.name.startswith((".", "$"))]
    except OSError as e:
        logger.warning(f"Bilder-Aufräumen: '{log_dir}' nicht lesbar: {e}")
        return 0
    deleted = 0
    for image_dir in image_dirs:
        try:
            entries = list(os.scandir(image_dir))
        except OSError:
            continue  # Kamera ohne gespeicherte Bilder
        for entry in entries:
            try:
                if (entry.name.lower().endswith(_IMAGE_EXTENSIONS) and entry.is_file()
                        and _image_time(entry) < cutoff):
                    os.remove(entry.path)
                    deleted += 1
            except OSError as e:
                logger.warning(f"Bilder-Aufräumen: '{entry.path}' konnte nicht gelöscht werden: {e}")
    if deleted:
        logger.info(f"Bilder-Aufräumen: {deleted} Bilder von Scans älter als {days} Tage in '{log_dir}' gelöscht "
                    f"(Scan-Datensätze bleiben erhalten).")
    return deleted


def resolve_log_directory(preferred_path: str = DEFAULT_LOG_DIR) -> str:
    """
    Sucht dynamisch nach dem Log-Verzeichnis:
    1. Wenn das bevorzugte Laufwerk (z.B. U:) existiert, erstelle/nutze den Pfad.
    2. Wenn U: nicht existiert, suche denselben Pfad (ohne Laufwerk) auf anderen Laufwerken (D:, E:, F:, C:).
    3. Versuche den Ordner auf einem verfügbaren Laufwerk zu erstellen.
    4. Fallback: Lokaler Ordner './scan_logs'.
    """
    if not preferred_path:
        preferred_path = DEFAULT_LOG_DIR
        
    drive_letter = os.path.splitdrive(preferred_path)[0]
    if drive_letter and os.path.exists(drive_letter):
        try:
            os.makedirs(preferred_path, exist_ok=True)
            return preferred_path
        except Exception:
            pass

    rel_subpath = preferred_path[2:] if preferred_path[1:2] == ":" else preferred_path
    rel_subpath = rel_subpath.lstrip("\\/")

    # Suche auf existierenden Laufwerken
    for letter in ["U", "D", "E", "F", "Z", "X", "C"]:
        alt_drive = f"{letter}:\\"
        if os.path.exists(alt_drive):
            candidate = os.path.join(alt_drive, rel_subpath)
            if os.path.exists(candidate):
                return candidate

    # Erstelle auf erstbestem verfügbaren Laufwerk
    for letter in ["D", "E", "F", "Z", "X", "C"]:
        alt_drive = f"{letter}:\\"
        if os.path.exists(alt_drive):
            candidate = os.path.join(alt_drive, rel_subpath)
            try:
                os.makedirs(candidate, exist_ok=True)
                return candidate
            except Exception:
                continue

    local_dir = os.path.abspath("scan_logs")
    os.makedirs(local_dir, exist_ok=True)
    return local_dir


def cleanup_nested_image_folders(base_dir: str):
    """Sucht und entfernt versehentlich rekursiv erstellte 'images/images' Ordner."""
    if not base_dir or not os.path.exists(base_dir):
        return
    try:
        for root, dirs, _ in os.walk(base_dir, topdown=False):
            for d in dirs:
                if d.lower() == "images" and os.path.basename(root).lower() == "images":
                    full_d = os.path.join(root, d)
                    try:
                        shutil.rmtree(full_d, ignore_errors=True)
                        logger.info(f"ScanLogger: Verschachtelten Ordner entfernt: {full_d}")
                    except Exception:
                        pass
    except Exception:
        pass


def _collect_jsonl_records(path: str, records_by_id: dict, ordered_records: list):
    """Liest JSONL-Records und übernimmt jede Scan-ID (bzw. jeden Zeitstempel) nur einmal."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            try:
                rec = json.loads(line_str)
                sid = rec.get("scan_id") or rec.get("ts")
                if sid and sid not in records_by_id:
                    records_by_id[sid] = line_str
                    ordered_records.append(line_str)
            except Exception:
                pass


def consolidate_logs_in_dir(log_dir: str):
    """
    Führt alte Tages-Logdateien (scans_*.jsonl) in die primäre Gesamtdatei scans.jsonl zusammen,
    OHNE ein ScanLogger-Objekt zu erzeugen oder neue Ordner anzulegen.
    """
    if not log_dir or not os.path.exists(log_dir) or not os.path.isdir(log_dir):
        return
    try:
        cleanup_nested_image_folders(log_dir)
        target_single_log = os.path.join(log_dir, "scans.jsonl")
        daily_files = sorted(
            [f for f in os.listdir(log_dir) if f.startswith("scans_") and f.endswith(".jsonl")]
        )
        if not daily_files:
            return

        records_by_id = {}
        ordered_records = []

        if os.path.exists(target_single_log):
            _collect_jsonl_records(target_single_log, records_by_id, ordered_records)

        for df in daily_files:
            try:
                _collect_jsonl_records(os.path.join(log_dir, df), records_by_id, ordered_records)
            except Exception as e:
                logger.warning(f"ScanLogger: Fehler beim Lesen von {df}: {e}")

        with open(target_single_log, "w", encoding="utf-8") as f:
            for l_str in ordered_records:
                f.write(l_str + "\n")

        for df in daily_files:
            df_path = os.path.join(log_dir, df)
            try:
                os.remove(df_path)
            except Exception:
                pass
    except Exception as e:
        logger.error(f"ScanLogger: Log-Konsolidierungsfehler in '{log_dir}': {e}")


def _free_name(directory: str, name: str) -> str:
    """name bzw. name_2, name_3 ..., falls der Name in directory schon vergeben ist."""
    stem, ext = os.path.splitext(name)
    candidate, number = name, 1
    while os.path.exists(os.path.join(directory, candidate)):
        number += 1
        candidate = f"{stem}_{number}{ext}"
    return candidate


def _move_tree(src: str, dst: str) -> int:
    """Verschiebt den Inhalt von src nach dst, ohne vorhandene Dateien zu überschreiben → Anzahl verschoben."""
    os.makedirs(dst, exist_ok=True)
    moved = 0
    for entry in list(os.scandir(src)):
        target = os.path.join(dst, entry.name)
        try:
            if entry.name.lower() == "thumbs.db":
                os.remove(entry.path)  # Miniaturansichten-Cache des Explorers, wird bei Bedarf neu erzeugt
            elif entry.is_dir() and os.path.isdir(target):
                moved += _move_tree(entry.path, target)
            elif os.path.exists(target):
                logger.warning(f"ScanLogger: '{target}' existiert bereits, '{entry.path}' bleibt liegen.")
            else:
                shutil.move(entry.path, target)
                moved += 1
        except OSError as e:
            logger.warning(f"ScanLogger: '{entry.path}' konnte nicht verschoben werden: {e}")
    try:
        os.rmdir(src)  # nur wenn jetzt leer
    except OSError:
        pass
    return moved


def move_legacy_logs(log_dir: str, cam_dir: str) -> int:
    """
    Frühere Einzelkamera-Versionen schrieben direkt ins Log-Verzeichnis (im Log Analyzer „Hauptverzeichnis").
    Deren Scan-Logs, Bilder und Session-Zusammenfassungen kommen in den Kamera-Ordner cam_dir, damit es pro
    Kamera genau einen Ordner gibt. → Anzahl verschobener Dateien und Ordner
    """
    try:
        entries = list(os.scandir(log_dir))
    except OSError:
        return 0
    moved = 0
    for entry in entries:
        name = entry.name
        try:
            if entry.is_dir():
                if name.lower() == "images":
                    moved += _move_tree(entry.path, os.path.join(cam_dir, "images"))
                continue
            if name.endswith(".jsonl"):
                # wird wie eine alte Tages-Datei in die scans.jsonl der Kamera übernommen
                target = "scans_alt.jsonl" if name == "scans.jsonl" else name
            elif name.startswith("session_") and name.endswith(".json"):
                target = name
            else:
                continue
            os.makedirs(cam_dir, exist_ok=True)
            shutil.move(entry.path, os.path.join(cam_dir, _free_name(cam_dir, target)))
            moved += 1
        except OSError as e:
            logger.warning(f"ScanLogger: '{entry.path}' konnte nicht verschoben werden: {e}")
    if moved:
        consolidate_logs_in_dir(cam_dir)
        logger.info(f"ScanLogger: {moved} Einträge aus dem Hauptverzeichnis '{log_dir}' nach '{cam_dir}' verschoben.")
    return moved


def _now_iso() -> str:
    """Gibt den aktuellen Zeitstempel im ISO-8601-Format mit Zeitzonen-Offset zurück."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _make_scan_id(now: time.struct_time, camera: str, number: int) -> str:
    """Scan-ID aus Datum, Uhrzeit, Kamera und laufender Nummer des Tages, z.B. SCN-20261006-001413-APS4-Front-0001."""
    camera_part = f"{camera}-" if camera else ""
    return f"SCN-{time.strftime('%Y%m%d-%H%M%S', now)}-{camera_part}{number:04d}"


def _last_number_of_day(log_path: str, day: str) -> int:
    """Höchste laufende Nummer der Scan-IDs vom Tag day (JJJJMMTT) am Ende der Log-Datei, 0 = noch kein Scan."""
    try:
        with open(log_path, "rb") as f:
            start = max(0, f.seek(0, os.SEEK_END) - _COUNTER_TAIL_BYTES)
            f.seek(start)
            lines = f.read().split(b"\n")
    except OSError:
        return 0
    if start:
        lines = lines[1:]  # beginnt vor dem gelesenen Bereich
    prefix = f"SCN-{day}-"
    last = 0
    for raw in lines:
        if prefix.encode() not in raw:
            continue
        try:
            scan_id = str(json.loads(raw).get("scan_id") or "")
        except (ValueError, AttributeError):
            continue
        number = scan_id.rsplit("-", 1)[-1]
        if scan_id.startswith(prefix) and number.isdigit():
            last = max(last, int(number))
    return last


def _compute_grade(result: dict) -> str:
    """
    Berechnet ein Qualitäts-Grade basierend auf dem Scan-Ergebnis.

    A = Perfekt (verifiziert, hohe Konfidenz)
    B = Gut (Erfolg, gute Konfidenz)
    C = Grenzwertig (Rekonstruiert oder niedrige Konfidenz)
    D = Problematisch (Fehlgeschlagen)
    """
    if not result.get("success", False):
        return "D"

    confidence = result.get("confidence", 0.0)
    if result.get("verified", False) and confidence >= 0.95:
        return "A"
    if confidence >= 0.70 and result.get("method", "") != "Rekonstruiert":
        return "B"
    return "C"


def _compute_flags(result: dict, detection_info: dict, timing: dict) -> list[str]:
    """Berechnet diagnostische Flags für den Scan."""
    if result.get("error_flag"):
        # Abbruch (TIMEOUT), kein Kamerabild (NO_FRAME) oder Ausnahme (SCAN_ERROR): die übrigen Flags wären irreführend
        return [result["error_flag"]]

    flags = []

    # YOLO / Detektion
    yolo_conf = detection_info.get("yolo_conf", 0.0)
    if not detection_info.get("label_detected", True):
        flags.append("NO_LABEL")
    elif yolo_conf > 0 and yolo_conf < 0.50:
        flags.append("LOW_YOLO_CONF")

    # Ergebnis
    success = result.get("success", False)
    method = result.get("method", "")
    confidence = result.get("confidence", 0.0)

    if not success:
        # DataMatrix-Status prüfen
        dmtx_result = result.get("dmtx_result")
        ocr_result = result.get("ocr_result")
        if dmtx_result is None:
            flags.append("DMTX_BLOCKED")
        if ocr_result is None:
            flags.append("OCR_FAILED")

    if method == "Rekonstruiert":
        flags.append("RECONSTRUCTED")
    if method == "Modulabgleich":
        flags.append("SOFT_DMX")
    if result.get("frames_used", 1) > 1:
        flags.append("MULTI_FRAME")

    if result.get("ocr_partial_display") and not result.get("ocr_result"):
        flags.append("OCR_PARTIAL")

    if confidence > 0 and confidence < 0.50:
        flags.append("OCR_LOW_CONF")

    total_ms = timing.get("total_ms", result.get("duration_ms", 0))
    if total_ms > SLOW_SCAN_MS:
        flags.append("SLOW_SCAN")

    return flags


class ScanLogger:
    """
    Strukturierter Scan-Logger für industriellen 24/7-Betrieb.

    Schreibt jeden Scan als JSON-Lines Record und speichert bei Bedarf das Kamerabild.
    Pausiert, solange weniger als 2 GB Speicher frei sind.
    """

    def __init__(self, log_dir: str = DEFAULT_LOG_DIR, save_all_scans: bool = False,
                 camera_name: str = ""):
        """
        Args:
            log_dir: Basisverzeichnis für Logs und Bilder (wird dynamisch aufgelöst).
            save_all_scans: Wenn True, werden Kamerabilder für ALLE Scans (auch erfolgreiche) gespeichert.
            camera_name: Anlage und Kamera (z.B. APS4-Front) für Scan-IDs und Bild-Dateinamen.
        """
        self._log_dir = resolve_log_directory(log_dir)
        self._images_dir = os.path.join(self._log_dir, "images")
        self.save_all_scans = save_all_scans
        self._lock = threading.Lock()
        self._camera = re.sub(r"[^\w-]+", "_", camera_name).strip("_")  # nur Zeichen, die in Dateinamen erlaubt sind

        # Session-ID
        self._session_id = f"SES-{time.strftime('%Y%m%d-%H%M%S')}"

        # Session-Statistiken
        self._stats = {
            "session_id": self._session_id,
            "start_time": _now_iso(),
            "total_scans": 0,
            "successful": 0,
            "failed": 0,
            "grade_distribution": {"A": 0, "B": 0, "C": 0, "D": 0},
            "total_duration_ms": 0,
            "methods": {},
            "images_saved": 0,
        }

        # Festplattenschutz: Cache
        self._disk_ok = True
        self._last_disk_check = 0.0

        # Verzeichnisse erstellen
        try:
            os.makedirs(self._log_dir, exist_ok=True)
            os.makedirs(self._images_dir, exist_ok=True)
        except Exception as e:
            logger.error(f"ScanLogger: Verzeichnis erstellen fehlgeschlagen: {e}")

        # Alte Log-Dateien in Haupt-Logdatei scans.jsonl zusammenführen & aufräumen
        self._consolidate_and_rotate_logs()

        # Laufende Nummer des Tages; nach einem Neustart am selben Tag wird weitergezählt
        self._counter_day = time.strftime("%Y%m%d")
        self._scan_counter = _last_number_of_day(self._get_log_filepath(), self._counter_day)

        logger.info(
            f"ScanLogger initialisiert: log_dir='{log_dir}', "
            f"session='{self._session_id}'"
        )

    # ------------------------------------------------------------------ #
    #  Festplattenschutz                                                   #
    # ------------------------------------------------------------------ #
    def _check_disk_usage(self) -> bool:
        """
        Prüft die Festplattenauslastung. Ergebnis wird 30s gecacht.

        Returns:
            True wenn mindestens _MIN_FREE_GB freier Speicherplatz vorhanden ist, False sonst.
        """
        now = time.time()
        if now - self._last_disk_check < _DISK_CHECK_INTERVAL_S:
            return self._disk_ok

        self._last_disk_check = now
        try:
            path = os.path.abspath(self._log_dir)
            usage = shutil.disk_usage(path)
            free_gb = usage.free / (1024**3)

            if free_gb < _MIN_FREE_GB:
                if self._disk_ok:
                    logger.warning(
                        f"ScanLogger: FESTPLATTENSCHUTZ AKTIV! "
                        f"Weniger als {_MIN_FREE_GB:.1f} GB Speicherplatz frei: {free_gb:.1f} GB. "
                        f"Speicherung pausiert bis Platz frei wird."
                    )
                self._disk_ok = False
            else:
                if not self._disk_ok:
                    logger.info(f"ScanLogger: Festplattenschutz aufgehoben ({free_gb:.1f} GB frei).")
                self._disk_ok = True
        except Exception as e:
            logger.warning(f"ScanLogger: Festplattenprüfung fehlgeschlagen: {e}")
            self._disk_ok = True

        return self._disk_ok

    # ------------------------------------------------------------------ #
    #  Log-Rotation & Konsolidierung                                      #
    # ------------------------------------------------------------------ #
    def _consolidate_and_rotate_logs(self):
        """
        Führt alte Tages-Logdateien (scans_*.jsonl) automatisch in die primäre
        Gesamtdatei `scans.jsonl` zusammen und entfernt alte Tages-Dateien.
        """
        consolidate_logs_in_dir(self._log_dir)

    def _get_log_filepath(self) -> str:
        """Gibt den Pfad zur primären Gesamt-Logdatei (scans.jsonl) zurück."""
        return os.path.join(self._log_dir, "scans.jsonl")

    def _get_image_dir(self) -> str:
        """Gibt den Pfad zum Bild-Ordner zurück."""
        os.makedirs(self._images_dir, exist_ok=True)
        return self._images_dir

    # ------------------------------------------------------------------ #
    #  Bild speichern                                                      #
    # ------------------------------------------------------------------ #
    def _save_image(self, frame: np.ndarray, scan_id: str) -> str | None:
        """
        Speichert das Kamerabild als JPEG.

        Args:
            frame: Das Kamerabild (BGR).
            scan_id: Die Scan-ID für den Dateinamen.

        Returns:
            Relativer Pfad zum gespeicherten Bild oder None bei Fehler.
        """
        try:
            img_dir = self._get_image_dir()
            filename = f"{scan_id}.jpg"
            filepath = os.path.join(img_dir, filename)

            cv2.imwrite(
                filepath, frame,
                [cv2.IMWRITE_JPEG_QUALITY, _IMAGE_JPEG_QUALITY]
            )
            self._stats["images_saved"] += 1

            # Relativen Pfad zurückgeben (ab log_dir)
            return os.path.relpath(filepath, self._log_dir)
        except Exception as e:
            logger.error(f"ScanLogger: Bild speichern fehlgeschlagen: {e}")
            return None

    # ------------------------------------------------------------------ #
    #  Haupt-Log-Methode                                                   #
    # ------------------------------------------------------------------ #
    def log_scan(
        self,
        scan_result: dict,
        frame: np.ndarray | None,
        timing: dict | None = None,
        detection_info: dict | None = None,
        meta: dict | None = None,
    ) -> dict | None:
        """
        Loggt einen Scan-Vorgang als JSONL-Record und speichert das Bild.

        Args:
            scan_result: Das Ergebnis von scanner.scan() bzw. _update_result().
            frame: Das Kamerabild (BGR numpy array). None = kein Bild speichern.
            timing: {"total_ms": int, "scan_ms": int, "<Stufe>_ms": int, ...} (Stufen siehe scanner.timing.STAGES)
            detection_info: {"yolo_conf": float, "crop_size": [w, h], "label_detected": bool}
            meta: {"camera_model": str, "camera_serial": str, "exposure_us": float,
                    "gain": float, "app_version": str, "port": int}

        Returns:
            Der geschriebene Record als dict, oder None bei Festplattenschutz.
        """
        # Festplattenschutz
        if not self._check_disk_usage():
            return None

        with self._lock:
            now = time.localtime()
            day = time.strftime("%Y%m%d", now)
            if day != self._counter_day:  # neuer Tag: Nummerierung beginnt wieder bei 0001
                self._counter_day, self._scan_counter = day, 0
            self._scan_counter += 1
            scan_id = _make_scan_id(now, self._camera, self._scan_counter)

        if timing is None:
            timing = {}
        if detection_info is None:
            detection_info = {}
        if meta is None:
            meta = {}

        # Flags und Grade berechnen
        flags = _compute_flags(scan_result, detection_info, timing)
        grade = _compute_grade(scan_result)

        # Bild nur bei Fehlschlag speichern (oder für alle Scans, wenn save_all_scans aktiv ist)
        image_path = None
        resolution = None
        should_save_image = (not scan_result.get("success", False)) or self.save_all_scans

        if frame is not None and should_save_image:
            h, w = frame.shape[:2]
            resolution = [w, h]
            image_path = self._save_image(frame, scan_id)
            if image_path:
                flags.append("IMAGE_SAVED")

        # Internes Timing aus dem scanner-Paket extrahieren
        internal_timing = scan_result.get("_internal_timing", {})

        # JSONL-Record zusammenbauen
        record = {
            "ts": _now_iso(),
            "scan_id": scan_id,
            "session_id": self._session_id,
            "result": {
                "success": scan_result.get("success", False),
                "code": scan_result.get("result"),
                "horde_scans": scan_result.get("horde_scans"),
                "method": scan_result.get("method"),
                "detail": scan_result.get("method_detail"),
                "confidence": round(scan_result.get("confidence", 0.0), 4),
                "verified": scan_result.get("verified", False),
                "frames": scan_result.get("frames_used", 1),
                "module": scan_result.get("_module"),
            },
            "timing": {
                "total_ms": timing.get("total_ms", scan_result.get("duration_ms", 0)),
                "yolo_ms": timing.get("yolo_ms", 0),
                "scan_ms": timing.get("scan_ms", 0),
                "ocr_ms": internal_timing.get("ocr_ms", 0),
                "dmtx_ms": internal_timing.get("dmtx_ms", 0),
                **timing,  # vom Reader gemessene Dauer pro Stufe (YOLO, zxing, Modul-Decoder, OCR, ...)
            },
            "dmtx": {
                "text": scan_result.get("dmtx_result"),
            },
            "ocr": {
                "text": scan_result.get("ocr_result"),
                "partial": scan_result.get("ocr_partial_display"),
            },
            "detection": {
                "yolo_conf": round(detection_info.get("yolo_conf", 0.0), 4),
                "crop_size": detection_info.get("crop_size"),
                "label_detected": detection_info.get("label_detected", True),
            },
            "image": {
                "resolution": resolution,
                "path": image_path,
            },
            "quality": {
                "grade": grade,
                "flags": flags,
            },
            "meta": meta,
        }

        # In JSONL-Datei schreiben
        try:
            log_path = self._get_log_filepath()
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:
            logger.error(f"ScanLogger: JSONL schreiben fehlgeschlagen: {e}")

        # Session-Statistiken aktualisieren
        self._update_stats(scan_result, grade, timing)

        return record

    # ------------------------------------------------------------------ #
    #  Session-Statistiken                                                 #
    # ------------------------------------------------------------------ #
    def _update_stats(self, scan_result: dict, grade: str, timing: dict):
        """Aktualisiert die Session-Statistiken im RAM."""
        self._stats["total_scans"] += 1

        if scan_result.get("success", False):
            self._stats["successful"] += 1
        else:
            self._stats["failed"] += 1

        self._stats["grade_distribution"][grade] = (
            self._stats["grade_distribution"].get(grade, 0) + 1
        )

        duration = timing.get("total_ms", scan_result.get("duration_ms", 0))
        self._stats["total_duration_ms"] += duration

        method = scan_result.get("method", "Unbekannt")
        self._stats["methods"][method] = self._stats["methods"].get(method, 0) + 1

    def get_session_stats(self) -> dict:
        """
        Gibt die aktuellen Session-Statistiken zurück.

        Returns:
            dict mit allen Session-Metriken.
        """
        stats = self._stats.copy()
        total = stats["total_scans"]
        if total > 0:
            stats["success_rate"] = round(stats["successful"] / total, 4)
            stats["avg_scan_ms"] = round(stats["total_duration_ms"] / total, 1)
        else:
            stats["success_rate"] = 0.0
            stats["avg_scan_ms"] = 0.0
        stats["end_time"] = _now_iso()
        return stats

    def save_session_summary(self):
        """
        Schreibt eine Session-Zusammenfassung als JSON-Datei.
        Wird typischerweise beim App-Shutdown aufgerufen.
        """
        if not self._check_disk_usage():
            logger.warning("ScanLogger: Session-Summary nicht gespeichert (Festplattenschutz).")
            return

        stats = self.get_session_stats()

        try:
            summary_path = os.path.join(
                self._log_dir, f"session_{self._session_id}.json"
            )
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            logger.info(
                f"ScanLogger: Session-Summary gespeichert: {summary_path} "
                f"(Scans: {stats['total_scans']}, "
                f"Erfolg: {stats.get('success_rate', 0):.1%})"
            )
        except Exception as e:
            logger.error(f"ScanLogger: Session-Summary fehlgeschlagen: {e}")

        # Auch als letzten JSONL-Record loggen
        try:
            log_path = self._get_log_filepath()
            session_record = {
                "ts": _now_iso(),
                "type": "SESSION_END",
                "session_id": self._session_id,
                "stats": stats,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(session_record, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass
