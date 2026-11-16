# Copyright (c) 2026 Alexandros Kremidas
"""
log_analyzer_app.py — Analyse- und Diagnose-App für die Scan-Logs des DataMatrixReaders.

Alle Dateizugriffe laufen in einem Hintergrund-Thread; beim Live-Update werden nur neu angehängte Zeilen
gelesen. Die Oberfläche arbeitet auf kompakten ScanRecord-Objekten und bekommt Kennzahlen fertig berechnet,
vollständige Datensätze und Bilder werden erst bei Auswahl nachgeladen.
Der Reiter „Tray Statistics“ zeigt die Scans je Horde. Fehlschläge enthalten keinen Code: sie zählen für eine
Horde, sobald sie im Log-Explorer manuell zugeordnet sind (horde_assignments.json im Log-Verzeichnis).
Im Anlagen-Ordner (z.B. U:\\WET-APS) sind die Logs aller Anlagen geladen: die Seitenleiste zeigt jede Anlage mit
ihren Kameras zum Aufklappen; die Logs der gewählten Anlage werden zuerst gelesen, die der übrigen danach in Schritten.
Beim Wechsel der Auswahl erscheinen die schon gelesenen Logs sofort; das Einlesen für die vorige Auswahl bricht ab.
Auch ein Ordner darüber (z.B. U:\\) geht: die Anlagen-Ordner darin werden gesucht und als eigene Ebene angezeigt.
"""

import bisect
import csv
import heapq
import itertools
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageTk

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# --- UI Styling (Light Theme) ---
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

ACCENT   = "#2563EB"  # Blue
SUCCESS  = "#16A34A"  # Green
WARN     = "#D97706"  # Orange
DANGER   = "#DC2626"  # Red
BG_SIDE  = "#F1F5F9"  # Light gray sidebar
BG_CARD  = "#FFFFFF"  # White card background
BG_MAIN  = "#E2E8F0"  # Gray main background
BORDER   = "#CBD5E1"  # Border gray
TXT_DARK = "#1E293B"  # Text dark slate
TXT_MID  = "#475569"  # Text medium gray
TXT_LIGHT= "#94A3B8"  # Text light gray
HOVER_ROW = "#F1F5F9"  # Subtle row hover (Fluent Design)
SELECT_ROW= "#DBEAFE"  # Selected row highlight
HOVER_CARD= "#F8FAFC"  # KPI card hover

GRADE_COLORS = {"A": SUCCESS, "B": ACCENT, "C": WARN, "D": DANGER}
METHOD_COLORS = {"Verifiziert": SUCCESS, "Modulabgleich": "#0891B2", "OCR": ACCENT, "Rekonstruiert": WARN,
                 "Fehler": DANGER, "Timeout": DANGER}

APP_VERSION = "30.0"  # DataDetector-Version wie APP_VERSION in vision_app.py
APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(APP_DIR, "config.json")
# Eigene Datei statt config.json: der Reader schreibt config.json aus seinem Speicherstand neu
SETTINGS_FILE = os.path.join(APP_DIR, "log_analyzer_settings.json")
ALL_SOURCES = "__ALL__"
TIME_RANGES = ("Heute", "7 Tage", "30 Tage", "Alle")
GRADE_FILTERS = ("Alle Grades", "Grade A", "Grade B", "Grade C", "Grade D")
STATUS_FILTERS = ("Alle Status", "Erfolg", "Fehlgeschlagen", "Ohne Horde", "Verifiziert", "Unbestätigt",
                  "Modulabgleich", "OCR", "Rekonstruiert", "Fehler", "Timeout")
TRAY_TAB = "Tray Statistics"  # Reiter mit den Scans je Horde (engl. tray)
ASSIGNMENTS_FILE = "horde_assignments.json"  # im Log-Verzeichnis: manuell zugeordnete Fehlschläge {Scan-ID: Horde}
HORDE_PATTERN = re.compile(r"^[ABPW][0-9]{3}$")  # wie scanner.config.HORDEN_PATTERN
POLL_MS = 2000
PAGE_SIZE = 500
SLOW_SCAN_MS = 2000         # wie das Flag SLOW_SCAN des ScanLoggers
CHART_INTERVAL_S = 2.0      # Diagramme höchstens alle 2 s neu zeichnen (außer nach einer neuen Auswahl)
MIN_BAR_PT = 9              # anklickbare Balken mindestens so lang zeichnen (≈ 12 Pixel), auch bei 1 Scan
DISK_INTERVAL_S = 30.0
DETAIL_IMAGE_SIZE = (340, 190)
DIALOG_IMAGE_SIZE = (520, 390)  # Bild beim Zuordnen: groß genug, um die Horden-ID auf dem Etikett zu lesen
COPY_ICON = "⧉"
IMAGE_RETENTION_CHOICES = (30, 50, 75, 100)  # wie scan_logger.IMAGE_RETENTION_CHOICES
DEFAULT_IMAGE_RETENTION_DAYS = 100           # wie scan_logger.DEFAULT_IMAGE_RETENTION_DAYS
PLANT_LOG_SUBDIR = "DataMatrixReader"         # wie scan_logger.PLANT_LOG_SUBDIR: <Anlagen-Ordner>\<Anlage>\DataMatrixReader
LOAD_STEP_S = 1.0        # Anlagen-Ordner: Logs der nicht gewählten Anlagen höchstens so lange am Stück lesen
FIRST_LOAD_STEP_S = 3.0  # beim Öffnen länger: ein kleiner Anlagen-Ordner erscheint gleich vollständig
SEARCH_DEPTH = 5           # Anlagen höchstens so viele Ordnerebenen unter dem gewählten Ordner suchen
SEARCH_BUDGET_S = 20.0     # tiefere Ebenen nur so lange durchsuchen (großes Netzlaufwerk ohne Reader-Logs)
SEARCH_INTERVAL_S = 120.0  # so oft nach neuen Anlagen-Ordnern suchen; neue Anlagen darin erscheinen sofort
SEARCH_THREADS = 16        # Ordner parallel auflisten: auf dem Netzlaufwerk dauert jeder Zugriff
SKIP_DIRS = {"images", "system volume information"}  # nie Anlagen; auch Namen mit . $ ~ (z.B. ~snapshot)
_RECORD_KEYS = itertools.count()

# Tabellenspalten: (id, Überschrift, Breite, dehnbar)
COLUMNS = (
    ("time", "Zeit", 118, False),
    ("camera", "Kamera", 130, False),
    ("code", "Ergebnis", 74, False),
    ("method", "Methode", 100, False),
    ("conf", "Konf.", 58, False),
    ("duration", "Dauer", 80, False),
    ("flags", "Flags", 200, True),
    ("scan_id", "Scan-ID", 190, False),
)
SORT_KEYS = {
    "#0": lambda r: r.grade,
    "time": lambda r: r.epoch,
    "camera": lambda r: r.source,
    "code": lambda r: r.code,
    "method": lambda r: r.method,
    "conf": lambda r: r.confidence,
    "duration": lambda r: r.total_ms,
    "flags": lambda r: len(r.flags),
    "scan_id": lambda r: r.scan_id,
}
DESCENDING_FIRST = {"time", "conf", "duration", "flags"}
DETAIL_FIELDS = ("Scan-ID", "Zeitstempel", "Kamera", "Endergebnis", "Horde", "Methode", "Konfidenz", "DMTX",
                 "OCR", "YOLO Conf", "Dauer", "Trigger", "Kamera-Modell", "Belichtung/Gain", "Version", "Flags")
# Dauer pro Stufe im Scan-Log (scanner.timing.STAGES) in der Reihenfolge des Ablaufs
STAGE_LABELS = (("yolo_wait_ms", "Warten auf YOLO"), ("yolo_ms", "YOLO"), ("zxing_ms", "zxing"),
                ("module_ms", "Modul-Decoder"), ("frame_wait_ms", "Warten auf Kamerabild"), ("ocr_ms", "OCR"))


def _load_config() -> dict:
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _saved_log_dirs() -> list[str | None]:
    """Geladene Log-Ordner vom letzten Mal (None = Log-Verzeichnis der Anlage aus config.json, so auch ohne Datei)."""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return [None]
    if not isinstance(data, dict):
        return [None]
    dirs = data.get("log_dirs")
    if not isinstance(dirs, list):
        dirs = [data.get("log_dir")]  # bis v29: ein Ordner
    result = []
    for path in dirs:
        entry = os.path.normpath(path) if isinstance(path, str) and path.strip() else None
        if entry not in result:
            result.append(entry)
    return result


def _save_log_dirs(dirs: list[str | None]):
    try:
        _write_json_atomic(SETTINGS_FILE, {"log_dirs": dirs})
    except OSError as e:
        print(f"Log-Ordner nicht gespeichert ({SETTINGS_FILE}): {e}", file=sys.stderr)


def _natural_key(text: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


# Schlüssel von Quellen und Auswahl beginnen mit dem geladenen Log-Ordner und „|“ (kommt in Pfaden nicht vor).
# Quellen: „U:\WET-APS|APS4/cam1“ (Anlage/Kameraordner) bzw. „D:\Logs|cam1“ (Log-Verzeichnis ohne Anlagen);
# „U:\WET-APS|APS4/*“ wählt alle Kameras der Anlage, „U:\|WET-APS\*“ alle Anlagen eines Anlagen-Ordners unter dem
# Log-Ordner (die Anlagen heißen dann „U:\|WET-APS\APS4“) und „U:\WET-APS|*“ alles aus dem Log-Ordner.
def _plant_key(plant: str) -> str:
    return f"{plant}/*"


def _is_plant_key(key: str) -> bool:
    return key.endswith("/*")


def _group_key(group: str) -> str:
    return f"{group}\\*"


def _is_group_key(key: str) -> bool:
    return key.endswith("\\*")


def _root_key(root: str) -> str:
    return f"{root}|*"


def _is_root_key(key: str) -> bool:
    return key.endswith("|*")


def _root_of(key: str) -> str:
    """Geladener Log-Ordner einer Quelle oder Auswahl ("" für alle)."""
    root, sep, _rest = key.partition("|")
    return root if sep else ""


def _plant_of(key: str) -> str:
    """Anlage einer Quelle oder Auswahl ("" außerhalb eines Anlagen-Ordners)."""
    plant, sep, _rest = key.partition("/")
    return plant if sep else ""


def _plant_name(plant: str) -> str:
    """Anlage ohne die Ordner darüber, z.B. APS4 für U:\\|WET-APS\\APS4."""
    return plant.partition("|")[2].rpartition("\\")[2]


def _group_label(group: str) -> str:
    return group.replace("\\", " › ")


def _selection_prefix(key: str) -> str | None:
    """Anfang der Quellen einer Auswahl, z.B. „…|APS4/“ oder „…|WET-APS\\“ (None: alle bzw. eine Quelle außerhalb
    eines Anlagen-Ordners)."""
    if _is_group_key(key) or _is_root_key(key):
        return key[:-1]
    plant = _plant_of(key)
    return f"{plant}/" if plant else None


def _unit_of(key: str) -> str:
    """Log-Verzeichnis einer Quelle mit eigener Aufbewahrungsdauer und Zuordnungsdatei: ihre Anlage bzw. ihr
    Log-Ordner („D:\\Logs|“), "" für alle."""
    return _plant_of(key) or (f"{_root_of(key)}|" if _root_of(key) else "")


def _source_folder(source: str) -> str:
    """Kameraordner einer Quelle ("" = JSONL-Dateien direkt im Log-Verzeichnis)."""
    plant = _plant_of(source)
    return source[len(plant) + 1:] if plant else source.partition("|")[2]


def _source_order(source: str) -> tuple:
    folder = _source_folder(source)
    return _natural_key(_plant_of(source)), folder == "", _natural_key(folder)


def _same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _is_inside(path: str, folder: str) -> bool:
    """path liegt (tiefer) im Ordner folder."""
    return os.path.normcase(os.path.abspath(path)).startswith(
        os.path.normcase(os.path.abspath(folder)).rstrip("\\") + "\\")


def _folder_name(path: str) -> str:
    return os.path.basename(os.path.normpath(path)) or os.path.splitdrive(path)[0] or path


def _subdirs(path: str, deadline: float | None = None) -> list[tuple[str, str]]:
    """Unterordner (Name, Pfad) ohne versteckte, System-, Snapshot- und Bildordner; nach deadline keine mehr."""
    if deadline is not None and time.monotonic() > deadline:
        return []
    with os.scandir(path) as entries:
        return [(e.name, e.path) for e in entries
                if not e.name.startswith((".", "$", "~")) and e.name.lower() not in SKIP_DIRS and e.is_dir()]


def _find_plant_folders(root: str, progress=None) -> dict[str, str]:
    """
    Anlagen-Ordner unter root (relativer Pfad, "" = root selbst → Ordner): Ordner, deren Anlagen Reader-Logs haben
    (<Anlage>\\DataMatrixReader). Gesucht wird Ebene für Ebene bis zur ersten mit solchen Anlagen, höchstens
    SEARCH_DEPTH Ebenen tief und SEARCH_BUDGET_S lang. Ist root nicht lesbar: OSError.
    """
    deadline = time.monotonic() + SEARCH_BUDGET_S
    level = {"": root}
    with ThreadPoolExecutor(SEARCH_THREADS) as pool:
        for depth in range(1, SEARCH_DEPTH + 1):
            limit = None if depth == 1 else deadline  # den gewählten Ordner und seine Unterordner immer ganz

            def listing(path: str, limit: float | None = limit) -> list[tuple[str, str]]:
                try:
                    return _subdirs(path, limit)
                except OSError:
                    if limit is None:
                        raise
                    return []

            def has_logs(item: tuple[str, str], limit: float | None = limit) -> bool:
                return ((limit is None or time.monotonic() <= limit)
                        and os.path.isdir(os.path.join(item[1], PLANT_LOG_SUBDIR)))

            children: dict[str, tuple[str, str]] = {}  # relativer Pfad → (Elternordner, Ordner)
            for parent, subdirs in zip(level, pool.map(listing, level.values())):
                for name, path in subdirs:
                    children[os.path.join(parent, name)] = (parent, path)
            if progress is not None:
                progress(f"Suche Anlagen ...  Ebene {depth}: {_fmt_int(len(children))} Ordner")
            hits = pool.map(has_logs, children.values())
            folders = {parent: level[parent] for (parent, _path), hit in zip(children.values(), hits) if hit}
            if folders or not children or time.monotonic() > deadline:
                return folders
            level = {rel: path for rel, (_parent, path) in children.items()}
    return {}


def _folder_label(folder: str, several: bool) -> str:
    """Name eines Kameraordners ohne Namen in config.json oder in den Logs, z.B. cam2 → Kamera 2."""
    if folder == "":
        return "Hauptverzeichnis" if several else "Standard-Kamera"
    match = re.match(r"^(?:cam|camera)[_\s]*(\d+)$", folder, re.IGNORECASE)
    return f"Kamera {match.group(1)}" if match else folder.capitalize()


def _image_cutoffs(sources, retention: dict[str, int], now: float) -> dict[str, float]:
    """Quelle → Zeitpunkt, vor dem ihre Bilder wegen der Aufbewahrungsdauer ihrer Anlage gelöscht sind."""
    return {s: now - retention.get(_unit_of(s), DEFAULT_IMAGE_RETENTION_DAYS) * 86400 for s in sources}


def _fmt_int(value: float) -> str:
    return f"{int(value):,}".replace(",", ".")


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " %"


def _fmt_duration(timing: dict) -> str:
    """Gesamtdauer und Dauer pro Stufe; der Rest (Bildkopie, Zuschnitte, Auswertung ...) steht unter Sonstiges."""
    total = int(timing.get("total_ms") or 0)
    if "zxing_ms" not in timing:
        return f"{_fmt_int(total)} ms\n(ohne Aufteilung, ältere Version)"
    lines = [f"{_fmt_int(total)} ms"]
    for key, label in STAGE_LABELS:
        ms = int(timing.get(key) or 0)
        if ms > 0:
            lines.append(f"{label}: {_fmt_int(ms)} ms")
    rest = total - sum(int(timing.get(key) or 0) for key, _label in STAGE_LABELS)
    if rest > 0:
        lines.append(f"Sonstiges: {_fmt_int(rest)} ms")
    return "\n".join(lines)


def _fmt_ocr(data: dict) -> str:
    """OCR-Lesung eines Scans; ohne Lesung der Grund: nach gelesener DataMatrix läuft keine OCR."""
    ocr = data.get("ocr") or {}
    if ocr.get("text") or ocr.get("partial"):
        return ocr.get("text") or ocr.get("partial")
    result, timing = data.get("result") or {}, data.get("timing") or {}
    module = result.get("module") or {}
    if result.get("success") and module.get("tier") == "soft_text":
        # Unscharfe DataMatrix: die Klarschrift wurde nur mit den Codebuch-Kandidaten verglichen
        reading = module.get("text_reading")
        return f"Klarschrift-Abgleich (frei gelesen: {reading})" if reading else "Klarschrift-Abgleich"
    if result.get("success"):
        return "Übersprungen (DataMatrix gelesen)"
    if "zxing_ms" in timing and not timing.get("ocr_ms"):  # Dauer je Stufe geloggt: die OCR-Stufe lief nie
        return "Nicht ausgeführt"
    if result.get("method") == "Timeout":
        return "Abgebrochen (Zeitlimit)"
    return "Nicht lesbar"


def _fmt_days(days: int) -> str:
    return f"{days} Tage"


def _fmt_ago(seconds: float) -> str:
    if seconds < 60:
        return f"vor {max(0, int(seconds))} s"
    if seconds < 3600:
        return f"vor {int(seconds // 60)} min"
    if seconds < 86400:
        return f"vor {int(seconds // 3600)} h"
    return f"vor {int(seconds // 86400)} Tagen"


def _range_start(range_key: str, now: float) -> float | None:
    if range_key == "Heute":
        return datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    if range_key == "7 Tage":
        return now - 7 * 86400
    if range_key == "30 Tage":
        return now - 30 * 86400
    return None


def _disk_usage(path: str) -> tuple[float, float] | None:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    return usage.used / usage.total * 100, usage.free / 2**30


def _disk_usages(paths: list[str]) -> list[tuple[str, float, float]]:
    """Belegung der Laufwerke der geladenen Log-Ordner → [(Laufwerk, % belegt, GB frei)]."""
    usages, seen = [], set()
    for path in paths:
        drive = os.path.splitdrive(path)[0] or path
        if drive.lower() not in seen:
            seen.add(drive.lower())
            usage = _disk_usage(path)
            if usage is not None:
                usages.append((drive, *usage))
    return usages


def _thumbnail(path: str, size: tuple[int, int]) -> Image.Image | None:
    """Verkleinertes Bild (None, wenn es nicht lesbar ist)."""
    try:
        with Image.open(path) as source:
            source.draft("RGB", (size[0] * 2, size[1] * 2))  # JPEG direkt verkleinert dekodieren
            image = source.convert("RGB")
        image.thumbnail(size)
        return image
    except (OSError, ValueError):
        return None


def _short_path(path: str, limit: int = 44) -> str:
    """Langer Pfad auf Laufwerk und letzte Ordner gekürzt, z.B. U:\\…\\Temp\\DataMatrixReader.logFiles."""
    if len(path) <= limit:
        return path
    drive, rest = os.path.splitdrive(path)
    parts = [part for part in re.split(r"[\\/]", rest) if part]
    tail = parts[-1] if parts else ""
    for part in reversed(parts[:-1]):
        if len(drive) + len(part) + len(tail) + 4 > limit:
            break
        tail = f"{part}\\{tail}"
    return f"{drive}\\…\\{tail}"


# --------------------------------------------------------------------------- #
#  Daten                                                                       #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class ScanRecord:
    """Kompakter Tabellen-Datensatz; der vollständige JSON-Datensatz steht ab `offset` in `path`."""
    key: str           # eindeutig über alle geladenen Log-Ordner (Zeile der Tabelle)
    source: str        # Kameraordner mit Log-Ordner und Anlage davor, siehe _plant_key
    path: str
    offset: int
    epoch: float
    scan_id: str
    code: str
    success: bool
    method: str
    confidence: float
    grade: str
    flags: tuple
    total_ms: int
    has_image: bool
    search: str


@dataclass(slots=True)
class HordeStats:
    """Scans einer Horde; Fehlschläge zählen nur, wenn sie ihr manuell zugeordnet wurden."""
    code: str
    verified: int = 0
    unverified: int = 0  # gelesen, aber nicht verifiziert (Modulabgleich, OCR, ...)
    failed: int = 0

    @property
    def scans(self) -> int:
        return self.verified + self.unverified + self.failed


@dataclass
class Trend:
    labels: list
    ok: list
    fail: list
    unit: str


@dataclass
class Stats:
    total: int = 0
    success: int = 0
    avg_ms: float = 0.0
    median_ms: int = 0
    p95_ms: int = 0
    images: int = 0
    grades: Counter = field(default_factory=Counter)
    methods: Counter = field(default_factory=Counter)
    flags: Counter = field(default_factory=Counter)
    trend: Trend | None = None
    last: ScanRecord | None = None


@dataclass(frozen=True)
class Root:
    """Ein geladener Log-Ordner, wie er gewählt wurde."""
    entry: str | None      # None = Log-Verzeichnis der Anlage aus config.json
    path: str = ""         # aufgelöster Ordner (leer, solange er nicht erreichbar ist)
    error: str = ""
    plants_mode: bool = False


@dataclass
class View:
    """Ausschnitt für Auswahl + Zeitraum mit fertig berechneten Kennzahlen (wird im Hintergrund erstellt)."""
    params: tuple
    records: list      # neueste zuerst
    stats: Stats
    sources: list
    labels: dict
    source_stats: dict  # Quelle, Anlage, Anlagen-Ordner, Log-Ordner bzw. alle → (Scans, Erfolge) im Zeitraum
    total_loaded: int
    roots: list         # Root je geladenem Log-Ordner, auch nicht erreichbare
    load_s: float
    hordes: list        # HordeStats der Auswahl im Zeitraum
    unassigned: int     # Fehlschläge ohne zugeordnete Horde
    assignments: dict   # Scan-ID → manuell zugeordnete Horde (wird ersetzt, nie verändert)
    retention: dict     # Log-Verzeichnis (_unit_of) → Aufbewahrungsdauer der Bilder in Tagen
    retention_dir: str | None  # Log-Verzeichnis, für das „Bilder löschen nach“ gilt (None: keins gewählt)
    rows: list = field(default_factory=list)    # Seitenleiste: (Schlüssel, Schlüssel der Zeilen darüber)
    plants_mode: bool = False
    plants: dict = field(default_factory=dict)         # Anlage → ihre Quellen
    groups: dict = field(default_factory=dict)         # Anlagen-Ordner (Log-Ordner|relativer Pfad) → Anlagen
    plant_dirs: dict = field(default_factory=dict)     # Anlage → ihr Ordner
    camera_labels: dict = field(default_factory=dict)  # Quelle einer Anlage → Kameraname unter der Anlage
    pending: frozenset = frozenset()  # Anlagen, deren Logs noch gelesen werden
    loaded: float = 1.0               # Anteil der gelesenen Log-Daten

    @property
    def retention_days(self) -> int:
        """Aufbewahrungsdauer der Bilder der gewählten Anlage bzw. des Log-Verzeichnisses."""
        return self.retention_of(self.params[1])

    @property
    def selection_pending(self) -> bool:
        """Logs der Auswahl werden noch gelesen (bei allen bzw. ohne Anlage: die Logs irgendeiner Anlage)."""
        prefix = _selection_prefix(self.params[1])
        return any(prefix is None or f"{plant}/".startswith(prefix) for plant in self.pending)

    def retention_of(self, source: str) -> int:
        return self.retention.get(_unit_of(source), DEFAULT_IMAGE_RETENTION_DAYS)

    def image_kept(self, record: ScanRecord) -> bool:
        return _image_kept(record, time.time() - self.retention_of(record.source) * 86400)


def _image_kept(record: ScanRecord, cutoff: float) -> bool:
    """Bild gespeichert und noch nicht wegen der Aufbewahrungsdauer gelöscht (Scan jünger als cutoff)."""
    return record.has_image and record.epoch >= cutoff


def _record_log_dir(record: ScanRecord) -> str:
    """Log-Verzeichnis (der Anlage), zu dem der Datensatz gehört."""
    folder = os.path.dirname(record.path)
    return os.path.dirname(folder) if _source_folder(record.source) else folder


def _read_assignments(path: str) -> dict[str, str]:
    """Zuordnungsdatei → {Scan-ID: Horde}; fehlt sie, wurde noch nichts zugeordnet."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} enthält keine Zuordnungen")
    return {str(scan_id): str(code) for scan_id, code in data.items()}


def _write_json_atomic(path: str, data):
    """Temporäre Datei + Austausch: ein Absturz oder Netzwerkfehler hinterlässt nie eine halbe Datei."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    for _attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # ein anderer Log Analyzer liest die Datei gerade
            time.sleep(0.05)
    os.replace(tmp, path)


def _rewrite_jsonl(path: str, lines: list[bytes], read_until: int):
    """Schreibt die Datei neu; Zeilen, die der Reader währenddessen anhängt, bleiben erhalten."""
    tmp = path + ".tmp"
    for _attempt in range(20):
        with open(path, "rb") as f:
            f.seek(read_until)
            tail = f.read()
        with open(tmp, "wb") as f:
            f.writelines(lines)
            f.write(tail)
        try:
            if os.path.getsize(path) == read_until + len(tail):
                os.replace(tmp, path)
                return
        except PermissionError:
            pass  # Reader schreibt gerade
        time.sleep(0.05)
    os.remove(tmp)
    raise OSError(f"{path} ist dauerhaft gesperrt")


class LogStore:
    """
    JSONL-Logs eines Log-Verzeichnisses (ein Unterordner pro Kamera) oder eines Anlagen-Ordners
    (<Anlage>\\DataMatrixReader\\<Kamera>, Quellen wie U:\\WET-APS|APS4/cam1); refresh() liest nur neue Zeilen.
    Liegen die Anlagen-Ordner tiefer als log_dir, heißen die Anlagen nach ihrem Pfad darunter (U:\\|WET-APS\\APS4).
    """

    def __init__(self, log_dir: str, camera_names: dict[str, str], plants_mode: bool = False,
                 folders: dict[str, str] | None = None, search: bool = False, root_plant: bool = False):
        """folders: Anlagen-Ordner (relativer Pfad → Ordner); search: später erneut danach suchen;
        root_plant: log_dir ist selbst eine Anlage."""
        self.log_dir = log_dir
        self.prefix = f"{log_dir}|"           # Anfang aller Schlüssel dieses Log-Ordners
        self.plants_mode = plants_mode
        self.records: list[ScanRecord] = []   # neueste zuerst; wird bei Änderungen ersetzt, nie verändert
        self.sources: list[str] = []
        self.plants: list[str] = []           # alle Unterordner der Anlagen-Ordner, auch ohne Logs
        self.groups: dict[str, list[str]] = {}  # Anlagen-Ordner (relativer Pfad) → seine Anlagen
        self.plant_dirs: dict[str, str] = {}  # Anlage → ihr Ordner
        self.pending: set[str] = set()        # Anlagen, deren Logs noch nicht fertig gelesen sind
        self.loaded = 1.0                     # Anteil der gelesenen Log-Daten
        self.bytes_total = self.bytes_read = 0
        self._camera_names = camera_names     # Quelle → Kameraname laut config.json (nur die eigene Anlage)
        self._log_names: dict[str, str] = {}  # Quelle → Kameraname aus dem neuesten Datensatz
        self._files: dict[str, str] = {}      # JSONL-Datei → Quelle (letzte Suche)
        self._read_until: dict[str, int] = {}
        self._by_file: dict[str, list[ScanRecord]] = {}
        self._dirty = False
        self._folders = dict(folders or {})
        self._root_plant = self.prefix + _folder_name(log_dir) if root_plant else None
        self._next_search = time.monotonic() + SEARCH_INTERVAL_S if search else float("inf")

    def dir_of(self, plant: str) -> str:
        """Log-Verzeichnis einer Anlage ("" = log_dir außerhalb eines Anlagen-Ordners)."""
        if not plant:
            return self.log_dir
        return os.path.join(self.plant_dirs.get(plant) or self.log_dir, PLANT_LOG_SUBDIR)

    def label(self, key: str) -> str:
        """Name einer Quelle oder Auswahl für Tabelle, Details und Export, z.B. Kamera APS4-Front."""
        if key == ALL_SOURCES:
            return "Alle Anlagen" if self.plants_mode else "Alle Kameras"
        if _is_root_key(key):
            return _short_path(self.log_dir)
        if _is_group_key(key):
            return f"Ordner {_group_label(key[len(self.prefix):-2])}"
        if _is_plant_key(key):
            return f"Anlage {_plant_name(_plant_of(key))}"
        name = self._camera_names.get(key.lower()) or self._log_names.get(key)
        if name:
            return f"Kamera {name}"
        plant = _plant_of(key)
        if plant:
            return f"{_plant_name(plant)} · {self.camera_label(key)}"
        return _folder_label(_source_folder(key), len(self.sources) > 1)

    def camera_label(self, source: str) -> str:
        """Kameraname unter seiner Anlage in der Seitenleiste, z.B. Front für APS4-Front."""
        name = self._camera_names.get(source.lower()) or self._log_names.get(source)
        if name:
            prefix = f"{_plant_name(_plant_of(source))}-".lower()
            return name[len(prefix):] if name.lower().startswith(prefix) and len(name) > len(prefix) else name
        return _folder_label(_source_folder(source), True)

    def _search(self, progress=None):
        """Neue Anlagen-Ordner aufnehmen; bekannte bleiben (ein kurz nicht lesbarer Ordner verschwindet nicht)."""
        started = time.monotonic()
        try:
            self._folders.update(_find_plant_folders(self.log_dir, progress))
        except OSError:
            pass  # gewählter Ordner kurz nicht lesbar: nächstes Mal
        self._next_search = time.monotonic() + max(SEARCH_INTERVAL_S, 10 * (time.monotonic() - started))

    def _list_plants(self) -> bool:
        """Anlagen = Unterordner der Anlagen-Ordner (wie im Reader) → False, wenn keiner lesbar war."""
        if self._root_plant is not None:
            self.groups, self.plant_dirs = {"": [self._root_plant]}, {self._root_plant: self.log_dir}
            self.plants = [self._root_plant]
            return True
        groups, plant_dirs, readable = {}, {}, False
        for group in sorted(self._folders, key=_natural_key):
            try:
                subdirs = _subdirs(self._folders[group])
                readable = True
            except FileNotFoundError:
                if os.path.isdir(self.log_dir):
                    continue  # Anlagen-Ordner gelöscht
                subdirs = None
            except OSError:  # Netzlaufwerk kurz weg: letzter Stand gilt
                subdirs = None
            if subdirs is None:
                groups[group] = self.groups.get(group, [])
                plant_dirs.update({plant: self.plant_dirs[plant] for plant in groups[group]})
                continue
            plants = {self.prefix + os.path.join(group, name): path for name, path in subdirs}
            plant_dirs.update(plants)
            groups[group] = sorted(plants, key=_natural_key)
        if not readable and self._folders:
            return False
        self.groups, self.plant_dirs = groups, plant_dirs
        self.plants = [plant for plants in groups.values() for plant in plants]
        return True

    def _discover(self, progress=None, cancelled=lambda: False) -> dict[str, str] | None:
        """JSONL-Dateien → Quelle; im Anlagen-Ordner sind alle Unterordner Anlagen (wie im Reader).
        None: abgebrochen (cancelled), Dateien und Quellen bleiben beim letzten Stand."""
        if self.plants_mode:
            if time.monotonic() >= self._next_search:
                self._search(progress)
            if not self._list_plants():  # Netzlaufwerk kurz weg: letzter Stand gilt
                return self._files
            found = []
            for plant in self.plants:  # je Anlage Zugriffe aufs Netzlaufwerk: dazwischen abbrechen
                if cancelled():
                    return None
                found.append(self._discover_dir(self.dir_of(plant), f"{plant}/"))
        else:
            found = [self._discover_dir(self.log_dir, self.prefix)]
        self._files = {path: source for files, _sources in found for path, source in files.items()}
        self.sources = sorted({source for _files, sources in found for source in sources}, key=_source_order)
        return self._files

    def _discover_dir(self, path: str, prefix: str) -> tuple[dict[str, str], set[str]]:
        """JSONL-Dateien → Quelle und Quellen eines Log-Verzeichnisses; nur Hauptordner und Kameraordner, nie die
        Bildordner. Ist das Verzeichnis kurz nicht lesbar, gilt dort der letzte Stand."""
        files: dict[str, str] = {}
        sources = set()
        try:
            entries = list(os.scandir(path))
        except FileNotFoundError:
            return files, sources
        except OSError:
            return ({p: s for p, s in self._files.items() if s.startswith(prefix)},
                    {s for s in self.sources if s.startswith(prefix)})
        for entry in entries:
            try:
                if entry.is_file():
                    if entry.name.endswith(".jsonl"):
                        files[entry.path] = prefix
                        sources.add(prefix)
                elif entry.is_dir() and entry.name.lower() != "images":
                    source = prefix + entry.name
                    found = False
                    for sub in os.scandir(entry.path):
                        if sub.name.endswith(".jsonl") and sub.is_file():
                            files[sub.path] = source
                            found = True
                    if found or entry.name.lower().startswith("cam"):
                        sources.add(source)
            except OSError:
                continue
        return files, sources

    def refresh(self, progress=None, priority: str | None = None, step_s: float = LOAD_STEP_S,
                cancelled=lambda: False) -> bool:
        """
        Liest neue und geänderte Dateien ein → True, wenn sich Datensätze oder Quellen geändert haben.
        Im Anlagen-Ordner werden die Logs der Quellen, die mit `priority` beginnen (gewählte Anlage bzw. gewählter
        Anlagen-Ordner, siehe _selection_prefix), vollständig gelesen, die der übrigen Anlagen höchstens step_s lang;
        den Rest (self.pending) liest der nächste Aufruf weiter. Wird cancelled() wahr (andere Auswahl gewünscht),
        endet es vorzeitig → False; der nächste Aufruf liest weiter und meldet die bis dahin gelesenen Änderungen.
        """
        old = (self.sources, self.plants)
        files = self._discover(progress, cancelled)
        changed = self._dirty or (self.sources, self.plants) != old
        self._dirty = False
        if files is None:
            self._dirty = changed
            return False
        for path in list(self._read_until):
            if path not in files:
                del self._read_until[path]
                self._by_file.pop(path, None)
                changed = True

        work, sizes = [], {}
        for path, source in files.items():
            if cancelled():
                self._dirty = changed
                return False
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            sizes[path] = size
            done = self._read_until.get(path)
            if done is None or size < done:  # neu oder gekürzt (z.B. nach dem Löschen) → komplett lesen
                changed = changed or done is not None
                self._by_file[path] = []
                self._read_until[path] = done = 0
            if size > done:
                work.append((path, source, done, size))

        def selected(source: str) -> bool:
            return priority is not None and source.startswith(priority)

        if self.plants_mode:
            work.sort(key=lambda item: not selected(item[1]))  # gewählte Anlage(n) zuerst

        total_bytes = sum(size - start for _, _, start, size in work) or 1
        read_bytes = 0
        deadline = None
        pending = set()
        for path, source, start, size in work:
            if cancelled():
                self._dirty = changed  # self.records führt der nächste Aufruf zusammen
                return False
            background = self.plants_mode and not selected(source)
            if background:
                if deadline is None:
                    deadline = time.monotonic() + step_s
                elif time.monotonic() >= deadline:
                    pending.add(_plant_of(source))
                    continue

            def report(done_in_file, base=read_bytes):
                if progress is not None:
                    progress(min(1.0, (base + done_in_file) / total_bytes))
            new_records, complete = self._read(path, source, start, report, deadline if background else None,
                                               cancelled)
            if not complete:
                pending.add(_plant_of(source))
            read_bytes += size - start
            if new_records:
                self._by_file[path].extend(new_records)
                changed = True
        self.pending = pending
        self.bytes_total = sum(sizes.values())
        self.bytes_read = sum(min(self._read_until.get(p, 0), s) for p, s in sizes.items())
        self.loaded = self.bytes_read / (self.bytes_total or 1)

        if changed and cancelled():  # zusammenführen erst beim nächsten Aufruf: die neue Auswahl hat Vorrang
            self._dirty = True
            return False
        if changed:
            merged = [record for records in self._by_file.values() for record in records]
            merged.sort(key=lambda r: r.epoch, reverse=True)
            self.records = merged
        return changed

    def _read(self, path: str, source: str, start: int, report, deadline: float | None = None,
              cancelled=lambda: False) -> tuple[list[ScanRecord], bool]:
        """→ (neue Datensätze, bis zum Ende gelesen); nach deadline (time.monotonic) bzw. sobald cancelled() wahr ist,
        endet es an einer Zeilengrenze."""
        records = []
        offset = start
        label = self.label(source)
        next_report = start + 4 * 2**20
        next_check = start + 2**18
        complete = True
        try:
            with open(path, "rb") as f:
                f.seek(start)
                for raw in f:
                    if not raw.endswith(b"\n"):
                        break  # Zeile wird gerade geschrieben → beim nächsten Durchlauf lesen
                    record = self._parse(raw, source, label, path, offset)
                    if record is not None:
                        records.append(record)
                    offset += len(raw)
                    if offset >= next_report:
                        report(offset - start)
                        next_report = offset + 4 * 2**20
                    if offset >= next_check:
                        if (deadline is not None and time.monotonic() >= deadline) or cancelled():
                            complete = False
                            break
                        next_check = offset + 2**18
        except OSError:
            pass
        self._read_until[path] = offset
        return records, complete

    def _parse(self, raw: bytes, source: str, label: str, path: str, offset: int) -> ScanRecord | None:
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("type") == "SESSION_END":
            return None
        result = data.get("result") or {}
        quality = data.get("quality") or {}
        timing = data.get("timing") or {}
        try:
            epoch = datetime.fromisoformat(data.get("ts") or "").timestamp()
        except (TypeError, ValueError):
            epoch = 0.0
        try:
            total_ms = int(timing.get("total_ms") or data.get("duration_ms") or 0)
            confidence = float(result.get("confidence") or 0.0)
        except (TypeError, ValueError):
            total_ms, confidence = 0, 0.0
        code = str(result.get("code") or "")
        scan_id = str(data.get("scan_id") or "")
        method = sys.intern(str(result.get("method") or "Fehler"))
        flags = tuple(sys.intern(str(flag)) for flag in quality.get("flags") or ())
        camera = (data.get("meta") or {}).get("camera_name")
        if camera:
            self._log_names[source] = str(camera)
        return ScanRecord(
            key=str(next(_RECORD_KEYS)), source=source, path=path, offset=offset, epoch=epoch,
            scan_id=scan_id, code=code, success=bool(result.get("success")), method=method,
            confidence=confidence, grade=sys.intern(str(quality.get("grade") or "D")), flags=flags,
            total_ms=total_ms, has_image=bool((data.get("image") or {}).get("path")),
            search=f"{code} {scan_id} {method} {label} {' '.join(flags)}".lower(),
        )

    @staticmethod
    def read_full(record: ScanRecord) -> dict | None:
        """Vollständiger JSON-Datensatz (None, wenn die Datei inzwischen umgeschrieben wurde)."""
        try:
            with open(record.path, "rb") as f:
                f.seek(record.offset)
                data = json.loads(f.readline())
        except (OSError, ValueError):
            return None
        if isinstance(data, dict) and str(data.get("scan_id") or "") == record.scan_id:
            return data
        return None

    @staticmethod
    def load_full_many(records: list[ScanRecord]) -> dict[tuple[str, int], dict]:
        """Vollständige Datensätze vieler Records, pro Datei in einem Durchlauf gelesen."""
        wanted: dict[str, set[int]] = {}
        for record in records:
            wanted.setdefault(record.path, set()).add(record.offset)
        result = {}
        for path, offsets in wanted.items():
            try:
                with open(path, "rb") as f:
                    offset = 0
                    for raw in f:
                        if offset in offsets:
                            try:
                                result[(path, offset)] = json.loads(raw)
                            except ValueError:
                                pass
                        offset += len(raw)
            except OSError:
                continue
        return result

    def delete(self, records: list[ScanRecord]) -> tuple[int, int]:
        """Entfernt Datensätze samt gespeicherten Bildern aus den JSONL-Dateien → (Datensätze, Bilder)."""
        targets: dict[str, dict[int, str]] = {}
        log_dirs: dict[str, str] = {}
        for record in records:
            targets.setdefault(record.path, {})[record.offset] = record.scan_id
            log_dirs[record.path] = _record_log_dir(record)
        removed = images = 0
        for path, by_offset in targets.items():
            keep = []
            offset = 0
            with open(path, "rb") as f:
                for raw in f:
                    scan_id = by_offset.get(offset)
                    offset += len(raw)
                    if scan_id is not None and raw.endswith(b"\n"):
                        try:
                            data = json.loads(raw)
                        except ValueError:
                            data = None
                        if isinstance(data, dict) and str(data.get("scan_id") or "") == scan_id:
                            removed += 1
                            images += self._delete_image(path, data, log_dirs[path])
                            continue
                    keep.append(raw)
            _rewrite_jsonl(path, keep, offset)
            self._read_until.pop(path, None)  # beim nächsten refresh() komplett neu einlesen
            self._by_file.pop(path, None)
            self._dirty = True
        return removed, images

    @staticmethod
    def _delete_image(jsonl_path: str, data: dict, log_dir: str) -> int:
        relative = (data.get("image") or {}).get("path")
        if not relative:
            return 0
        for candidate in (os.path.join(os.path.dirname(jsonl_path), relative), os.path.join(log_dir, relative)):
            if os.path.isfile(candidate):
                try:
                    os.remove(candidate)
                    return 1
                except OSError:
                    return 0
        return 0


def _trend(records: list[ScanRecord], range_key: str, start: float | None, now: float) -> Trend | None:
    """Erfolge/Fehler pro Stunde, Tag oder Woche (je nach Zeitspanne), lückenlos bis jetzt. Tage und Wochen beginnen
    um 0 Uhr Ortszeit, auch über die Zeitumstellung hinweg (Tage mit 23 bzw. 25 Stunden)."""
    oldest = next((r.epoch for r in reversed(records) if r.epoch > 0), None)
    if oldest is None:
        return None
    first = start if start is not None else oldest
    span = now - first
    begin = datetime.fromtimestamp(first)
    edges, labels = [], []  # Beginn und Beschriftung der Balken
    if range_key == "Heute" or span <= 2 * 86400:
        unit = "pro Stunde"
        edge = begin.replace(minute=0, second=0, microsecond=0).timestamp()
        while edge <= now:  # Stunden sind immer 3600 s lang; die Beschriftung folgt der Zeitumstellung
            edges.append(edge)
            labels.append(datetime.fromtimestamp(edge).strftime("%H:00"))
            edge += 3600
    else:
        weekly = span > 120 * 86400
        unit, fmt, days = ("pro Woche", "KW %V", 7) if weekly else ("pro Tag", "%d.%m.", 1)
        day = begin.date() - timedelta(days=begin.weekday() if weekly else 0)
        while (edge := datetime.combine(day, datetime.min.time()).timestamp()) <= now:
            edges.append(edge)
            labels.append(day.strftime(fmt))
            day += timedelta(days=days)
    if not edges:  # nur Scans mit Zeitstempel in der Zukunft
        return None
    end = edge  # Ende des letzten Balkens
    edges, labels = edges[-1000:], labels[-1000:]
    ok, fail = [0] * len(edges), [0] * len(edges)
    for record in records:
        index = bisect.bisect_right(edges, record.epoch) - 1
        if index >= 0 and record.epoch < end:
            if record.success:
                ok[index] += 1
            else:
                fail[index] += 1
    return Trend(labels, ok, fail, unit)


def compute_stats(records: list[ScanRecord], range_key: str, start: float | None, now: float,
                  image_cutoffs: dict[str, float] | None = None) -> Stats:
    """image_cutoffs: Quelle → Zeitpunkt, vor dem ihre Bilder gelöscht sind (sonst Standard-Aufbewahrungsdauer)."""
    stats = Stats()
    if not records:
        return stats
    total = len(records)
    durations = sorted(r.total_ms for r in records)
    stats.total = total
    stats.success = sum(1 for r in records if r.success)
    stats.avg_ms = sum(durations) / total
    stats.median_ms = durations[total // 2]
    stats.p95_ms = durations[min(total - 1, int(total * 0.95))]
    cutoffs = image_cutoffs or {}
    default_cutoff = now - DEFAULT_IMAGE_RETENTION_DAYS * 86400
    stats.images = sum(1 for r in records if _image_kept(r, cutoffs.get(r.source, default_cutoff)))
    stats.grades = Counter(r.grade for r in records)
    stats.methods = Counter(r.method for r in records)
    stats.flags = Counter(flag for r in records for flag in r.flags if flag != "IMAGE_SAVED")
    stats.last = records[0]
    stats.trend = _trend(records, range_key, start, now)
    return stats


def compute_hordes(records: list[ScanRecord], assignments: dict[str, str]) -> tuple[list[HordeStats], int]:
    """Scans je Horde → (Horden, Fehlschläge ohne zugeordnete Horde)."""
    hordes: dict[str, HordeStats] = {}
    unassigned = 0
    for record in records:
        code = record.code if record.success else assignments.get(record.scan_id)
        if not code:
            unassigned += not record.success
            continue
        horde = hordes.get(code)
        if horde is None:
            horde = hordes[code] = HordeStats(code)
        if not record.success:
            horde.failed += 1
        elif record.method == "Verifiziert":
            horde.verified += 1
        else:
            horde.unverified += 1
    return list(hordes.values()), unassigned


def _sidebar_rows(stores: list[LogStore], plants: dict[str, list[str]]) -> list[tuple[str, tuple[str, ...]]]:
    """Zeilen der Seitenleiste mit den Zeilen darüber: Log-Ordner (ab zwei), Anlagen-Ordner (wenn tiefer als der
    Log-Ordner), Anlagen und Kameras."""
    rows = [(ALL_SOURCES, ())]
    for store in stores:
        top = (_root_key(store.log_dir),) if len(stores) > 1 else ()
        rows += [(key, ()) for key in top]
        if not store.plants_mode:
            rows += [(source, top) for source in store.sources]
            continue
        for group, members in store.groups.items():
            above = top
            if "" not in store.groups:
                above = (*top, _group_key(store.prefix + group))
                rows.append((above[-1], top))
            for plant in members:
                rows.append((_plant_key(plant), above))
                rows += [(source, (*above, _plant_key(plant))) for source in plants[plant]]
    return rows


def build_view(stores: list[LogStore], records: list[ScanRecord], params: tuple, load_s: float,
               assignments: dict[str, str], retention: dict[str, int] | None = None, roots: list | None = None) -> View:
    """
    params = (Log-Ordner, Auswahl, Zeitraum); Auswahl: alle, ein Log-Ordner (_root_key), ein Anlagen-Ordner
    (_group_key), eine Anlage (_plant_key) oder eine Quelle. records: Datensätze aller Log-Ordner, neueste zuerst.
    """
    _dirs, source, range_key = params
    retention = retention or {}
    now = time.time()
    start = _range_start(range_key, now)
    total_loaded = len(records)
    if start is not None:
        records = records[:bisect.bisect_right(records, -start, key=lambda r: -r.epoch)]

    counts, successes = Counter(), Counter()
    for record in records:
        counts[record.source] += 1
        if record.success:
            successes[record.source] += 1
    source_stats = {s: (counts[s], successes[s]) for s in counts}
    source_stats[ALL_SOURCES] = (len(records), sum(successes.values()))

    def total(key: str, sources):
        source_stats[key] = (sum(counts[s] for s in sources), sum(successes[s] for s in sources))

    sources = [s for store in stores for s in store.sources]
    plants = {plant: [s for s in store.sources if _plant_of(s) == plant] for store in stores for plant in store.plants}
    groups = {store.prefix + group: list(members) for store in stores for group, members in store.groups.items()}
    for plant, members in plants.items():
        total(_plant_key(plant), members)
    for group, members in groups.items():
        if not group.endswith("|"):
            total(_group_key(group), [s for plant in members for s in plants[plant]])
    for store in stores:
        total(_root_key(store.log_dir), store.sources)

    if _is_plant_key(source) or _is_group_key(source) or _is_root_key(source):
        prefix = _selection_prefix(source)  # „…|APS4/“, „…|WET-APS\“ bzw. „…|“
        records = [r for r in records if r.source.startswith(prefix)]
    elif source != ALL_SOURCES:
        records = [r for r in records if r.source == source]
    rows = _sidebar_rows(stores, plants)
    by_root = {store.log_dir: store for store in stores}
    labels = {key: by_root[_root_of(key)].label(key) for key, _parents in rows if key != ALL_SOURCES}
    labels[ALL_SOURCES] = stores[0].label(ALL_SOURCES) if len(stores) == 1 else (
        "Alle Log-Ordner" if stores else "Alle Kameras")
    # „Bilder löschen nach“ gilt je Anlage bzw. je Log-Ordner ohne Anlagen
    units = {plant: store.dir_of(plant) for store in stores for plant in store.plants if plants[plant]}
    units.update({store.prefix: store.log_dir for store in stores if not store.plants_mode})
    if source == ALL_SOURCES:
        retention_dir = units.get(stores[0].prefix) if len(stores) == 1 else None
    else:
        retention_dir = units.get(_unit_of(source))
    cutoffs = _image_cutoffs(sources, retention, now)
    hordes, unassigned = compute_hordes(records, assignments)
    return View(
        params=params, records=records, stats=compute_stats(records, range_key, start, now, cutoffs),
        sources=sources, labels=labels, source_stats=source_stats, total_loaded=total_loaded,
        roots=list(roots or []), load_s=load_s, hordes=hordes, unassigned=unassigned, assignments=assignments,
        retention=retention, retention_dir=retention_dir, rows=rows,
        plants_mode=any(store.plants_mode for store in stores), plants=plants, groups=groups,
        plant_dirs={plant: path for store in stores for plant, path in store.plant_dirs.items()},
        camera_labels={s: store.camera_label(s) for store in stores if store.plants_mode for s in store.sources},
        pending=frozenset(plant for store in stores for plant in store.pending),
        loaded=sum(store.bytes_read for store in stores) / (sum(store.bytes_total for store in stores) or 1),
    )


def _open_store(log_dir: str | None, progress=None) -> LogStore:
    """
    Logs aus log_dir (None = Log-Verzeichnis der Anlage aus config.json). Der Ordner kann eine Anlage, ein
    Anlagen-Ordner (z.B. U:\\WET-APS), ein Ordner darüber (Anlagen-Ordner werden gesucht, siehe _find_plant_folders),
    ein Reader-Log-Verzeichnis oder ein Kameraordner sein.
    """
    import scan_logger  # lädt OpenCV, daher erst hier im Hintergrund-Thread
    config = _load_config()
    plant = scan_logger.plant_name(config)
    if log_dir is None and not plant:
        log_dir = scan_logger.plants_dir(config)  # keine Anlage eingetragen (z.B. Büro-PC): alle Anlagen
    if log_dir is None:
        log_dir = configured = scan_logger.resolve_log_directory(scan_logger.plant_log_dir(config))
    elif not os.path.isdir(log_dir):
        raise FileNotFoundError(f"Ordner nicht erreichbar: {_short_path(log_dir)}")
    else:
        # nicht auflösen: ohne Laufwerk U: legt resolve_log_directory Ausweichordner auf anderen Laufwerken an
        configured = scan_logger.plant_log_dir(config)
    log_dir = os.path.normpath(log_dir)  # „/“ würde die Schlüssel zerlegen (siehe _plant_key)
    prefix = f"{log_dir}|"
    names = {}  # Kameraordner der eigenen Anlage → Name laut config.json
    cameras = [c for c in config.get("cameras") or [] if isinstance(c, dict)]
    for number, camera in enumerate(cameras, start=1):
        cam_id = str(camera.get("id") or f"cam{number}").lower()
        names[cam_id] = scan_logger.camera_full_name(plant, scan_logger.camera_name(camera, number))
    # Die Kameranamen der Config gelten nur für die eigene Anlage (andere Ordner und Anlagen: Namen aus den Logs)
    plants_dir = scan_logger.plants_dir(config)
    own = None  # eigene Anlage, benannt wie im gewählten Ordner (z.B. APS4 oder WET-APS\APS4)
    if plant:
        own_dir = os.path.join(plants_dir, plant)
        try:
            own = _folder_name(log_dir) if _same_path(own_dir, log_dir) else os.path.relpath(own_dir, log_dir)
        except ValueError:  # anderes Laufwerk
            own = None
        if own and (own == ".." or own.startswith("..\\")):
            own = None
    plant_names = {f"{prefix}{own}/{cam_id}".lower(): name for cam_id, name in names.items()} if own else {}

    if os.path.isdir(os.path.join(log_dir, PLANT_LOG_SUBDIR)):  # der Ordner einer Anlage
        return LogStore(log_dir, plant_names, plants_mode=True, root_plant=True)
    if _same_path(log_dir, plants_dir):  # eingestellter Anlagen-Ordner: alle Unterordner, auch ohne Logs
        return LogStore(log_dir, plant_names, plants_mode=True, folders={"": log_dir})
    folders = _find_plant_folders(log_dir, progress)
    if not folders:
        own_names = {f"{prefix}{cam_id}".lower(): name for cam_id, name in names.items()}
        single = LogStore(log_dir, own_names if _same_path(log_dir, configured) else {})
        if single._discover_dir(log_dir, prefix)[1]:  # Reader-Log-Verzeichnis oder Kameraordner
            return single
    # Anlagen-Ordner darunter (oder noch keiner: die Suche läuft regelmäßig weiter)
    return LogStore(log_dir, plant_names, plants_mode=True, folders=folders, search=True)


class LogService:
    """Wird nur im Hintergrund-Thread benutzt: Einlesen, Kennzahlen, Löschen und Export."""

    def __init__(self):
        self.stores: dict[str | None, LogStore] = {}  # gewählter Log-Ordner (None = aus config.json) → seine Logs
        self.errors: dict[str | None, str] = {}       # nicht erreichbare Log-Ordner → Meldung
        self._params = None
        self._disk_checked = -DISK_INTERVAL_S
        self._assignments: dict[str, str] = {}
        # Zuordnungsdatei je Log-Verzeichnis → ((mtime, Größe) beim Lesen, {Scan-ID: Horde})
        self._assignment_files: dict[str, tuple] = {}
        self.retention: dict[str, int] = {}  # Log-Verzeichnis (_unit_of) → Aufbewahrungsdauer der Bilder
        self._merged: tuple[tuple, list] = ((), [])  # (Datensatzlisten der Log-Ordner, zusammengeführt)
        self._changed = False  # eingelesene Änderungen, die noch keine Ansicht zeigt (Einlesen abgebrochen)

    def refresh(self, params: tuple, progress, cancelled=lambda: False) -> tuple[View | None, list | None, bool]:
        """→ (neue Ansicht oder None, Laufwerksbelegung oder None, gleich erneut aufrufen: Logs weiterer Anlagen noch
        zu lesen bzw. Ansicht nur aus den geladenen Logs).
        params[0]: gewählte Log-Ordner; neue werden geöffnet, nicht mehr gewählte verworfen. Nach einer neuen Auswahl
        bzw. einem neuen Zeitraum kommt die Ansicht sofort aus den geladenen Logs, ohne Zugriff aufs Netzlaufwerk.
        Wird cancelled() wahr (inzwischen andere Auswahl gewünscht), endet das Einlesen vorzeitig ohne Ansicht."""
        started = time.perf_counter()
        if cancelled():
            return None, None, False
        dirs, source, _range_key = params
        removed = [entry for entry in self.stores if entry not in dirs]
        for entry in removed:
            del self.stores[entry]
        self.errors = {entry: error for entry, error in self.errors.items() if entry in dirs}
        opened = set()
        for entry in dirs:
            if entry in self.stores:
                continue
            try:
                store = _open_store(entry, progress)
            except OSError as e:  # z.B. Laufwerk nicht verbunden: beim nächsten Mal erneut versuchen
                self.errors[entry] = str(e)
                continue
            if any(_same_path(store.log_dir, other.log_dir) for other in self.stores.values()):
                self.errors[entry] = f"Bereits geladen: {_short_path(store.log_dir)}"
                continue
            self.stores[entry], opened = store, opened | {entry}
            self.errors.pop(entry, None)
        if opened or removed:
            self._params = None
            self._disk_checked = -DISK_INTERVAL_S
        stores = [self.stores[entry] for entry in dirs if entry in self.stores]
        if self._params is not None and params != self._params:
            return self._build_view(stores, params, started), None, True
        was_loading = any(store.pending for store in stores)
        for entry in dirs:
            if entry in self.stores:
                step = FIRST_LOAD_STEP_S if entry in opened else LOAD_STEP_S
                self._changed = self.stores[entry].refresh(
                    progress, _selection_prefix(source), step, cancelled) or self._changed
                if cancelled():
                    return None, None, False
        self._changed = self._reload_assignments() or self._changed
        disk = None
        if time.monotonic() - self._disk_checked >= DISK_INTERVAL_S or self.retention.keys() != self._log_dirs().keys():
            self._disk_checked = time.monotonic()
            disk = _disk_usages([store.log_dir for store in stores])
            self._changed = self._reload_retention() or self._changed  # auch von einem anderen Rechner geändert
        loading = any(store.pending for store in stores)
        view = None
        if (self._changed or loading or was_loading or params != self._params) and not cancelled():
            view = self._build_view(stores, params, started)
        return view, disk, loading

    def _build_view(self, stores: list[LogStore], params: tuple, started: float) -> View:
        self._params, self._changed = params, False
        roots = [Root(entry, self.stores[entry].log_dir, plants_mode=self.stores[entry].plants_mode)
                 if entry in self.stores else Root(entry, error=self.errors.get(entry, "")) for entry in params[0]]
        return build_view(stores, self._records(stores), params, time.perf_counter() - started,
                          self._assignments, self.retention, roots)

    def _records(self, stores: list[LogStore]) -> list[ScanRecord]:
        """Datensätze aller Log-Ordner, neueste zuerst (nur neu zusammengeführt, wenn sich einer geändert hat)."""
        lists = tuple(store.records for store in stores)
        if len(lists) == 1:
            return lists[0]
        cached, merged = self._merged
        if len(cached) != len(lists) or any(a is not b for a, b in zip(cached, lists)):
            merged = list(heapq.merge(*lists, key=lambda r: -r.epoch))
            self._merged = (lists, merged)
        return merged

    def _log_dirs(self) -> dict[str, str]:
        """Log-Verzeichnis (_unit_of) → Ordner: jede Anlage bzw. jeder Log-Ordner ohne Anlagen."""
        dirs = {}
        for store in self.stores.values():
            if store.plants_mode:
                dirs.update({plant: store.dir_of(plant) for plant in store.plants})
            else:
                dirs[store.prefix] = store.log_dir
        return dirs

    def _reload_retention(self) -> bool:
        import scan_logger
        retention = {unit: scan_logger.read_image_retention_days(log_dir) for unit, log_dir in self._log_dirs().items()}
        changed = retention != self.retention
        self.retention = retention
        return changed

    def set_retention(self, log_dir: str, days: int) -> tuple[int, int]:
        """Speichert die Aufbewahrungsdauer der Bilder und löscht sofort ältere Bilder → (Tage, gelöschte Bilder)."""
        import scan_logger
        unit = next((unit for unit, unit_dir in self._log_dirs().items() if _same_path(unit_dir, log_dir)), None)
        if unit is None:
            raise RuntimeError("Der Log-Ordner wurde inzwischen entfernt, bitte erneut auswählen.")
        scan_logger.write_image_retention_days(log_dir, days)
        self.retention[unit] = days
        self._params = None  # nächster refresh() liefert eine neue Ansicht (Bilder im Speicher)
        return days, scan_logger.purge_old_images(log_dir, days)

    def _reload_assignments(self) -> bool:
        """Zuordnungen neu lesen, wenn eine Datei geändert wurde (auch von anderen Rechnern) → True bei Änderung."""
        files = {}
        for log_dir in self._log_dirs().values():
            path = os.path.join(log_dir, ASSIGNMENTS_FILE)
            old = self._assignment_files.get(path)
            try:
                stat = os.stat(path)
                signature = (stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                signature = None
            except OSError:  # Netzlaufwerk kurz weg: letzter Stand gilt
                if old is not None:
                    files[path] = old
                continue
            if old is not None and old[0] == signature:
                files[path] = old
                continue
            try:
                files[path] = (signature, _read_assignments(path) if signature else {})
            except (OSError, ValueError):  # wird gerade ersetzt oder ist beschädigt: letzter Stand gilt
                if old is not None:
                    files[path] = old
        if files == self._assignment_files:
            return False
        self._assignment_files = files
        return self._merge_assignments()

    def _merge_assignments(self) -> bool:
        """Zuordnungen aller Anlagen zusammenführen (Scan-IDs enthalten die Anlage) → True bei Änderung."""
        merged = {}
        for _signature, assignments in self._assignment_files.values():
            merged.update(assignments)
        changed = merged != self._assignments
        self._assignments = merged
        return changed

    def assign(self, records: list[ScanRecord], code: str | None) -> tuple[int, str | None]:
        """Ordnet Fehlschläge einer Horde zu (None = Zuordnung entfernen) → (Anzahl, Horde); jede Anlage hat ihre
        eigene Zuordnungsdatei."""
        by_path: dict[str, list[str]] = {}
        for record in records:
            by_path.setdefault(os.path.join(_record_log_dir(record), ASSIGNMENTS_FILE), []).append(record.scan_id)
        for path, scan_ids in by_path.items():
            assignments = _read_assignments(path)  # neuester Stand: ein anderer Rechner kann zugeordnet haben
            for scan_id in scan_ids:
                if code:
                    assignments[scan_id] = code
                else:
                    assignments.pop(scan_id, None)
            _write_json_atomic(path, assignments)
            self._assignment_files[path] = (None, assignments)  # nächster refresh() liest die Datei neu
        self._merge_assignments()
        self._params = None  # nächster refresh() liefert eine neue Ansicht
        return len(records), code

    def delete(self, records: list[ScanRecord]) -> tuple[int, int]:
        removed = images = 0
        for store in self.stores.values():
            mine = [r for r in records if r.source.startswith(store.prefix)]
            if mine:
                counts = store.delete(mine)
                removed, images = removed + counts[0], images + counts[1]
        self._params = None  # nächster refresh() liest neu ein, auch bei neuer Auswahl (nicht aus dem Speicher)
        return removed, images

    def export(self, records: list[ScanRecord], path: str) -> tuple[int, str]:
        by_root = {store.log_dir: store for store in self.stores.values()}

        def label(source: str) -> str:
            store = by_root.get(_root_of(source))
            return store.label(source) if store is not None else source

        full = LogStore.load_full_many(records)
        if path.lower().endswith(".json"):
            data = [full[(r.path, r.offset)] for r in records if (r.path, r.offset) in full]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return len(data), path
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["Scan-ID", "Zeitstempel", "Kamera", "Code", "Erfolg", "Methode", "Konfidenz", "Grade",
                             "Flags", "Dauer_ms", "DMTX", "OCR", "YOLO_Konfidenz", "Kamera-Modell", "Seriennummer",
                             "Trigger", "Port", "Bild"])
            for r in records:
                data = full.get((r.path, r.offset)) or {}
                meta = data.get("meta") or {}
                writer.writerow([
                    r.scan_id, data.get("ts", ""), label(r.source), r.code, "JA" if r.success else "NEIN",
                    r.method, f"{r.confidence * 100:.1f}%", r.grade, ", ".join(r.flags), r.total_ms,
                    (data.get("dmtx") or {}).get("text") or "", (data.get("ocr") or {}).get("text") or "",
                    (data.get("detection") or {}).get("yolo_conf", ""), meta.get("camera_model", ""),
                    meta.get("camera_serial", ""), meta.get("trigger", ""), meta.get("port", ""),
                    (data.get("image") or {}).get("path") or "",
                ])
        return len(records), path


# --------------------------------------------------------------------------- #
#  Oberfläche                                                                  #
# --------------------------------------------------------------------------- #
class HordeTable(ctk.CTkFrame):
    """
    Scans je Horde als Tabelle mit Balken: Fehler links der Mittellinie, gelesene Scans (verifiziert, unbestätigt)
    rechts davon, alle Zeilen im selben Maßstab nach der größten Horde. Gezeichnet werden nur die sichtbaren Zeilen,
    damit auch Tausende Horden sofort erscheinen.
    """

    COLUMNS = (("code", "Horden-ID"), ("scans", "Scans"), ("verified", "Verifiziert"), ("unverified", "Unbestätigt"),
               ("failed", "Fehler"))
    COLORS = {"failed": DANGER, "verified": SUCCESS, "unverified": WARN}
    LEFT_TITLE, RIGHT_TITLE = "◀ Fehler", "Gelesen ▶"

    def __init__(self, master, on_click):
        super().__init__(master, fg_color=BG_CARD, border_width=1, border_color=BORDER, corner_radius=8)
        self._on_click = on_click  # (Horde, Kategorie des angeklickten Balkens oder None)
        self._font = tkfont.Font(family="Segoe UI", size=10)
        self._bold = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self._bar_font = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self._row_h = self._font.metrics("linespace") + 12  # wie die Zeilen im Log-Explorer
        self._pad = round(8 * ctk.ScalingTracker.get_widget_scaling(self))
        self._marker = round(self._bold.metrics("ascent") * 0.55)  # Farbfeld vor den Überschriften = Legende
        # Zahlenspalten so schmal wie ihre Überschrift (mit Sortierpfeil), der Rest der Breite gehört den Balken
        self._widths = []
        for key, title in self.COLUMNS:
            width = self._bold.measure(f"{title} ▼") + 2 * self._pad
            if key in self.COLORS:
                width += self._marker + round(self._marker * 0.7)
            self._widths.append(max(width, self._font.measure("000.000") + 2 * self._pad))
        self._rows: list[HordeStats] = []
        self._max_failed = self._max_read = 0
        self._sort_key, self._sort_desc = "code", False
        self._top = 0  # Bildlauf in Pixeln
        self._scroll_range = None  # zuletzt an die Bildlaufleiste gemeldeter Ausschnitt
        self._hover = -1
        self._hover_column: str | None = None
        self._empty_text = ""

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.header = tk.Canvas(self, height=self._row_h + 2, bg=BG_SIDE, highlightthickness=0, bd=0)
        self.header.grid(row=0, column=0, sticky="ew", padx=(6, 0), pady=(6, 0))
        self.body = tk.Canvas(self, bg=BG_CARD, highlightthickness=0, bd=0)
        self.body.grid(row=1, column=0, sticky="nsew", padx=(6, 0), pady=(0, 6))
        self.scrollbar = ctk.CTkScrollbar(self, command=self._yview)
        self.scrollbar.grid(row=0, column=1, rowspan=2, sticky="ns", padx=(0, 4), pady=6)
        self.header.bind("<Configure>", lambda _e: self._draw_header())
        self.header.bind("<Motion>", lambda e: self._set_header_hover(self._column_at(e.x)))
        self.header.bind("<Leave>", lambda _e: self._set_header_hover(None))
        self.header.bind("<Button-1>", self._on_header_click)
        self.body.bind("<Configure>", lambda _e: self._draw_rows())
        self.body.bind("<MouseWheel>", self._on_wheel)
        self.body.bind("<Motion>", lambda e: self._set_hover(self._row_at(e.y)))
        self.body.bind("<Leave>", lambda _e: self._set_hover(-1))
        self.body.bind("<Button-1>", self._on_body_click)

    def set_rows(self, rows: list[HordeStats], empty_text: str, to_top: bool = False):
        self._rows = self._sorted(rows)
        self._max_failed = max((h.failed for h in rows), default=0)
        self._max_read = max((h.verified + h.unverified for h in rows), default=0)
        self._empty_text = empty_text
        if to_top:
            self._top = 0
        self._draw_header()
        self._draw_rows()

    def _sorted(self, rows: list[HordeStats]) -> list[HordeStats]:
        """Nach der gewählten Spalte, gleiche Werte nach Horden-ID (die Sortierung ist stabil)."""
        by_code = self._sort_key == "code"
        rows = sorted(rows, key=lambda h: _natural_key(h.code), reverse=by_code and self._sort_desc)
        if not by_code:
            rows.sort(key=lambda h: getattr(h, self._sort_key), reverse=self._sort_desc)
        return rows

    def _layout(self, width: int) -> tuple[list[int], float, float]:
        """
        → (Spaltenanfänge, x der Mittellinie, Pixel pro Scan). Fehler und gelesene Scans haben denselben Maßstab;
        an beiden Enden bleibt Platz für die Zahl neben einem Balken, in den sie nicht hineinpasst.
        """
        starts, x = [], 0
        for column_width in self._widths:
            starts.append(x)
            x += column_width
        left, right = x + 2 * self._pad, width - 2 * self._pad
        failed, read = self._max_failed, self._max_read
        room_left = (max(self._bar_font.measure(_fmt_int(failed)), self._bold.measure(self.LEFT_TITLE)) + self._pad
                     if failed else 0)
        room_right = self._bar_font.measure(_fmt_int(read)) + self._pad if read else 0
        span = right - left - room_left - room_right
        scale = span / (failed + read) if failed + read and span > 0 else 0.0
        return starts, left + room_left + failed * scale, scale

    @staticmethod
    def _segments(horde: HordeStats, center: float, scale: float) -> list[tuple[float, float, str, int]]:
        """Balkenstücke (x0, x1, Kategorie, Anzahl): Fehler links der Mitte, gelesene Scans rechts davon."""
        segments = []
        if horde.failed:
            segments.append((center - max(3.0, horde.failed * scale), center, "failed", horde.failed))
        x = center
        for key, value in (("verified", horde.verified), ("unverified", horde.unverified)):
            if value:
                width = max(3.0, value * scale)
                segments.append((x, x + width, key, value))
                x += width
        return segments

    def _draw_rows(self):
        canvas = self.body
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        rows, row_h = self._rows, self._row_h
        total = len(rows) * row_h
        self._top = max(0, min(self._top, total - height))
        scroll_range = (self._top / total, min(1.0, (self._top + height) / total)) if total else (0.0, 1.0)
        if scroll_range != self._scroll_range:  # CTkScrollbar.set() zeichnet neu und wartet auf das ganze Fenster
            self._scroll_range = scroll_range
            self.scrollbar.set(*scroll_range)
        if not rows:
            canvas.create_text(width / 2, height * 0.4, text=self._empty_text, fill=TXT_LIGHT, font=self._font)
            return
        starts, center, scale = self._layout(width)
        first, last = self._top // row_h, min(len(rows), (self._top + height) // row_h + 1)
        if first <= self._hover < last:
            y = self._hover * row_h - self._top
            canvas.create_rectangle(0, y, width, y + row_h, fill=HOVER_ROW, width=0)
        canvas.create_line(center, 0, center, min(height, total - self._top), fill=BORDER)
        bar_h = round(row_h * 0.62)
        for index in range(first, last):
            horde = rows[index]
            mid = index * row_h - self._top + row_h / 2
            for (key, _title), column_width, x in zip(self.COLUMNS, self._widths, starts):
                value = getattr(horde, key)
                if key == "code":
                    canvas.create_text(x + self._pad, mid, text=value, anchor="w", font=self._font, fill=TXT_DARK)
                else:
                    canvas.create_text(x + column_width - self._pad, mid, text=_fmt_int(value), anchor="e",
                                       font=self._font, fill=TXT_DARK if value else TXT_LIGHT)
            segments = self._segments(horde, center, scale)
            for number, (x0, x1, key, value) in enumerate(segments):
                color = self.COLORS[key]
                # 1 px Abstand zur Mittellinie und zwischen den Balkenstücken
                canvas.create_rectangle(x0 if key == "failed" else x0 + 1, mid - bar_h / 2,
                                        x1 - 1 if key == "failed" else x1, mid + bar_h / 2, fill=color, width=0)
                text = _fmt_int(value)
                if x1 - x0 >= self._bar_font.measure(text) + 8:
                    canvas.create_text((x0 + x1) / 2, mid, text=text, fill="white", font=self._bar_font)
                elif key == "failed":
                    canvas.create_text(x0 - 4, mid, text=text, anchor="e", fill=color, font=self._bar_font)
                elif number == len(segments) - 1:
                    canvas.create_text(x1 + 4, mid, text=text, anchor="w", fill=color, font=self._bar_font)

    def _draw_header(self):
        canvas = self.header
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        mid = height / 2
        starts, center, _scale = self._layout(width)
        marker = self._marker
        for (key, title), column_width, x in zip(self.COLUMNS, self._widths, starts):
            if key == self._hover_column:
                canvas.create_rectangle(x, 0, x + column_width, height, fill=BORDER, width=0)
            if key == self._sort_key:
                title += " ▼" if self._sort_desc else " ▲"
            if key == "code":
                canvas.create_text(x + self._pad, mid, text=title, anchor="w", font=self._bold, fill=TXT_MID)
                continue
            right = x + column_width - self._pad
            canvas.create_text(right, mid, text=title, anchor="e", font=self._bold, fill=TXT_MID)
            if key in self.COLORS:
                x1 = right - self._bold.measure(title) - round(marker * 0.7)
                canvas.create_rectangle(x1 - marker, mid - marker / 2, x1, mid + marker / 2, fill=self.COLORS[key],
                                        width=0)
        if self._max_failed:
            canvas.create_text(center - self._pad, mid, text=self.LEFT_TITLE, anchor="e", font=self._bold, fill=TXT_MID)
        if self._max_read and center + self._pad + self._bold.measure(self.RIGHT_TITLE) <= width:
            canvas.create_text(center + self._pad, mid, text=self.RIGHT_TITLE, anchor="w", font=self._bold,
                               fill=TXT_MID)

    def _column_at(self, x: int) -> str | None:
        starts, _center, _scale = self._layout(self.header.winfo_width())
        return next((key for (key, _title), width, start in zip(self.COLUMNS, self._widths, starts)
                     if start <= x < start + width), None)

    def _set_header_hover(self, key: str | None):
        if key != self._hover_column:
            self._hover_column = key
            self.header.configure(cursor="hand2" if key else "")
            self._draw_header()

    def _on_header_click(self, event):
        key = self._column_at(event.x)
        if key is None:
            return
        if key == self._sort_key:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_key, self._sort_desc = key, key != "code"
        self._rows = self._sorted(self._rows)
        self._top = 0
        self._draw_header()
        self._draw_rows()

    def _row_at(self, y: int) -> int:
        index = (self._top + y) // self._row_h
        return index if y >= 0 and index < len(self._rows) else -1

    def _set_hover(self, index: int):
        if index != self._hover:
            self._hover = index
            self.body.configure(cursor="hand2" if index >= 0 else "")
            self._draw_rows()

    def _on_body_click(self, event):
        index = self._row_at(event.y)
        if index < 0:
            return
        horde = self._rows[index]
        _starts, center, scale = self._layout(self.body.winfo_width())
        category = next((key for x0, x1, key, _value in self._segments(horde, center, scale) if x0 <= event.x <= x1),
                        None)
        self._on_click(horde.code, category)

    def _on_wheel(self, event):
        self._scroll_to(self._top - event.delta / 120 * 3 * self._row_h)
        self._set_hover(self._row_at(event.y))

    def _yview(self, action: str, value, unit: str | None = None):
        """Befehl der Bildlaufleiste: ('moveto', Anteil) oder ('scroll', Anzahl, 'units'/'pages')."""
        if action == "moveto":
            self._scroll_to(float(value) * len(self._rows) * self._row_h)
        else:
            step = self.body.winfo_height() if unit == "pages" else self._row_h
            self._scroll_to(self._top + int(value) * step)

    def _scroll_to(self, top: float):
        top = max(0, min(int(top), len(self._rows) * self._row_h - self.body.winfo_height()))
        if top != self._top:
            self._top = top
            self._draw_rows()


class HordeDialog(ctk.CTkToplevel):
    """
    Fragt die Horde für Fehlschläge ab; die Horden-ID wird vom Etikett im Bild des Scans abgelesen.
    → result: Horden-ID, "" (Zuordnung entfernen) oder None (abgebrochen).
    """

    def __init__(self, master, text: str, initial: str, can_remove: bool, image: Image.Image | None,
                 image_path: str | None):
        super().__init__(master, fg_color=BG_CARD)
        self.title("Horde zuordnen")
        self.resizable(False, False)
        self.transient(master)
        self.result: str | None = None
        bold = ctk.CTkFont(size=12, weight="bold")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=22, pady=(18, 14))
        ctk.CTkLabel(body, text=text, anchor="w", justify="left", font=ctk.CTkFont(size=12),
                     text_color=TXT_DARK).pack(fill="x")
        if image is not None:
            scaling = ctk.ScalingTracker.get_widget_scaling(master)
            self._image = ctk.CTkImage(light_image=image, dark_image=image,
                                       size=(round(image.width / scaling), round(image.height / scaling)))
            picture = ctk.CTkLabel(body, text="", image=self._image, cursor="hand2")
            picture.pack(anchor="w", pady=(10, 0))
            picture.bind("<Button-1>", lambda _e: os.path.isfile(image_path) and os.startfile(image_path))
            hint = "Horden-ID vom Etikett im Bild ablesen. Klick aufs Bild öffnet es in voller Größe."
        else:
            hint = "Zu diesem Scan wurde kein Bild gefunden."
        ctk.CTkLabel(body, text="Horden-ID:", anchor="w", font=bold, text_color=TXT_MID).pack(fill="x", pady=(12, 2))
        self.entry = ctk.CTkEntry(body, width=170, height=38, font=ctk.CTkFont(size=18, weight="bold"))
        self.entry.insert(0, initial)
        self.entry.pack(anchor="w")
        self.hint = ctk.CTkLabel(body, text=hint, anchor="w", justify="left", wraplength=420,
                                 font=ctk.CTkFont(size=11), text_color=TXT_MID)
        self.hint.pack(fill="x", pady=(6, 0))

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=22, pady=(0, 18))
        ctk.CTkButton(buttons, text="Zuordnen", width=110, fg_color=ACCENT, hover_color="#1D4ED8", font=bold,
                      command=self._submit).pack(side="right")
        ctk.CTkButton(buttons, text="Abbrechen", width=100, fg_color=BG_SIDE, text_color=TXT_DARK, hover_color=BORDER,
                      border_width=1, border_color=BORDER, font=bold, command=self.destroy).pack(side="right",
                                                                                                 padx=(0, 8))
        if can_remove:
            ctk.CTkButton(buttons, text="Zuordnung entfernen", width=150, fg_color="transparent", text_color=DANGER,
                          hover_color=BORDER, font=bold, command=lambda: self._close("")).pack(side="left")
        self.bind("<Return>", lambda _e: self._submit())
        self.bind("<Escape>", lambda _e: self.destroy())

        self.update_idletasks()
        x = master.winfo_rootx() + (master.winfo_width() - self.winfo_reqwidth()) // 2
        y = master.winfo_rooty() + (master.winfo_height() - self.winfo_reqheight()) // 3
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.lift()
        self.grab_set()
        self.after(150, self._focus_entry)  # sofort gesetzt geht der Fokus beim CTkToplevel wieder verloren

    def _focus_entry(self):
        self.entry.focus_set()
        self.entry.select_range(0, "end")

    def _submit(self):
        code = self.entry.get().strip().upper()
        if not code:
            self.hint.configure(text="Bitte eine Horden-ID eingeben.", text_color=DANGER)
            return
        if not HORDE_PATTERN.match(code) and not messagebox.askyesno(
                "Horde zuordnen", f"„{code}“ hat nicht das Format einer Horden-ID (z. B. W039).\n\nTrotzdem zuordnen?",
                parent=self):
            return
        self._close(code)

    def _close(self, result: str):
        self.result = result
        self.destroy()


class LogAnalyzerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"Scan Log Analyzer  —  DataDetector v{APP_VERSION}")
        self.geometry("1400x850")
        self.minsize(1100, 700)
        self.configure(fg_color=BG_MAIN)

        # Alle Dateizugriffe im Hintergrund-Thread; Ergebnisse kommen über _results in den UI-Thread
        self._tasks: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._service = LogService()
        self._wanted: tuple | None = None  # zuletzt angeforderte Ansicht: das Einlesen für eine ältere bricht ab
        threading.Thread(target=self._worker_loop, daemon=True).start()

        self._view: View | None = None
        # geladene Log-Ordner in der gewählten Reihenfolge; None = Log-Verzeichnis der Anlage aus config.json
        self._log_dirs: list[str | None] = _saved_log_dirs()
        self._dir_rows_shown: list | None = None
        self._source = ALL_SOURCES
        self._range = "Alle"
        self._live = True
        self._refresh_pending = False
        self._refresh_again = False
        self._source_rows: dict[str, tuple] = {}
        self._row_parents_map: dict[str, tuple] = {}  # Zeile der Seitenleiste → Zeilen darüber
        self._row_children: set[str] = set()          # Zeilen mit Zeilen darunter (bekommen einen Pfeil)
        self._expanded: set[str] = set()   # Anlagen, deren Kameras in der Seitenleiste aufgeklappt sind
        self._collapsed: set[str] = set()  # Log- und Anlagen-Ordner, deren Inhalt zugeklappt ist (sonst offen)

        # Log-Explorer
        self._filtered: list[ScanRecord] = []
        self._rows: dict[str, ScanRecord] = {}
        self._page_limit = PAGE_SIZE
        self._sort_column: str | None = None
        self._sort_desc = True
        self._all_filtered_selected = False
        self._hover_iid = ""
        self._search_job = None
        self._table_dirty = True

        # Dashboard
        self._charts_dirty = True
        self._charts_urgent = False  # sofort zeichnen statt erst nach CHART_INTERVAL_S (neue Auswahl)
        self._charts_shown = None    # gezeichnete Daten: unverändert → nicht neu zeichnen
        self._chart_job = None
        self._last_chart_draw = 0.0
        self._chart_background = None
        self._chart_actions: dict = {}
        self._hover_artist = None

        # Tray Statistics
        self._trays_dirty = True
        self._detail_hidden = False  # Scan-Details für den Reiter Tray Statistics ausgeblendet

        # Detailansicht
        self._detail_key: str | None = None
        self._detail_record: ScanRecord | None = None
        self._detail_scan_id = ""
        self._detail_request = 0
        self._detail_loaded = False
        self._detail_image = None
        self._detail_image_path: str | None = None
        self._open_image_key: str | None = None  # Doppelklick: Bild öffnen, sobald die Details geladen sind
        self._copy_reset_job = None
        self._retention_saving = False  # Aufbewahrungsdauer wird gerade gespeichert, alte Bilder gelöscht

        self._setup_table_style()
        self._build_ui()
        self._update_dir_list()

        self._request_refresh()
        self.after(50, self._drain_results)
        self.after(POLL_MS, self._poll)
        self.after(1000, self._tick)

    # ------------------------------------------------------------------ #
    #  Hintergrund-Thread                                                  #
    # ------------------------------------------------------------------ #
    def _worker_loop(self):
        while True:
            kind, payload = self._tasks.get()
            try:
                if kind == "refresh":
                    result = self._service.refresh(payload, lambda p: self._results.put(("progress", p)),
                                                   lambda: self._wanted != payload)
                elif kind == "delete":
                    result = self._service.delete(payload)
                elif kind == "assign":
                    result = self._service.assign(*payload)
                elif kind == "retention":
                    result = self._service.set_retention(*payload)
                else:
                    result = self._service.export(*payload)
                self._results.put((kind, result))
            except Exception as e:  # Fehler anzeigen statt den Thread zu beenden
                self._results.put(("error", (kind, e)))

    def _drain_results(self):
        try:
            for _ in range(100):
                kind, payload = self._results.get_nowait()
                try:
                    getattr(self, f"_on_{kind}")(payload)
                except Exception:  # ein fehlerhafter Handler darf die Verarbeitung nicht dauerhaft stoppen
                    traceback.print_exc()
        except queue.Empty:
            pass
        self.after(50, self._drain_results)

    def _refresh_params(self) -> tuple:
        return tuple(self._log_dirs), self._source, self._range

    def _request_refresh(self):
        self._wanted = self._refresh_params()  # beendet das Einlesen für eine andere Auswahl (schnelles Umschalten)
        if self._refresh_pending:
            self._refresh_again = True
            return
        self._refresh_pending = True
        self._tasks.put(("refresh", self._wanted))

    def _poll(self):
        if self._live:
            self._request_refresh()
        self.after(POLL_MS, self._poll)

    def _tick(self):
        last = self._view.stats.last if self._view else None
        if last is not None and last.epoch:
            self.kpi_last.configure(text=_fmt_ago(time.time() - last.epoch))
        self.after(1000, self._tick)

    def _on_progress(self, progress: float | str):
        if self._view is None:
            text = progress if isinstance(progress, str) else f"Lade Logs ...  {progress * 100:.0f} %"
            self.loading_label.configure(text=text)
        elif isinstance(progress, str):  # Suche in einem weiteren Log-Ordner
            self.status_label.configure(text=progress, text_color=TXT_MID)

    def _on_refresh(self, result: tuple):
        self._refresh_pending = False
        view, disk, again = result
        if disk is not None:
            color = DANGER if any(used > 70 for _d, used, _f in disk) else (
                WARN if any(used > 50 for _d, used, _f in disk) else TXT_MID)
            if len(disk) == 1:
                text = f"Laufwerk: {_fmt_pct(disk[0][1])} belegt\n({disk[0][2]:.1f} GB frei)"
            else:
                text = "\n".join(f"{drive}  {_fmt_pct(used)} belegt ({free:.1f} GB frei)"
                                 for drive, used, free in disk) or "Laufwerk: —"
            self.disk_label.configure(text=text, text_color=color)
        if view is not None and view.params == self._refresh_params():
            self._apply_view(view)
        # again: Logs weiterer Anlagen gleich weiterlesen bzw. nach der Ansicht aus den geladenen Logs neue Zeilen
        # lesen, auch ohne Live-Update
        if self._refresh_again or again:
            self._refresh_again = False
            self._request_refresh()

    def _on_error(self, payload: tuple):
        kind, error = payload
        if kind == "refresh":
            self._refresh_pending = False
            self.status_label.configure(text=f"Fehler beim Laden:\n{error}", text_color=DANGER)
            self.loading_label.configure(text=f"Logs konnten nicht geladen werden:\n{error}")
        else:
            action = {"delete": "Löschen", "assign": "Zuordnen", "retention": "Aufbewahrungsdauer ändern"}.get(
                kind, "Export")
            if kind == "retention":
                self._retention_saving = False
                self._update_retention_menu()
            messagebox.showerror(action, f"{action} fehlgeschlagen:\n{error}")

    def _apply_view(self, view: View):
        old = self._view
        # Neue Auswahl, neuer Zeitraum oder die Logs der Auswahl sind fertig gelesen: Diagramme sofort zeichnen
        if old is None or view.params != old.params or (old.selection_pending and not view.selection_pending):
            self._charts_urgent = True
        self._view = view
        if self._source not in {key for key, _parents in view.rows}:
            self._source = ALL_SOURCES  # Kamera, Anlage oder Log-Ordner gibt es nicht mehr
            self._request_refresh()
        loaded = tuple(f"{root.path}|" for root in view.roots if root.path)
        if self._detail_record is not None and not self._detail_record.source.startswith(loaded):
            self._close_details()  # sein Log-Ordner wurde entfernt
        self._update_sources(view)
        self._update_kpis()
        self._update_retention_menu()
        self._update_dir_list()
        errors = [root for root in view.roots if root.error]
        if not view.roots:
            self.loading_label.configure(text="Kein Log-Ordner geladen.\nBitte links „Log-Ordner auswählen“.")
            self.loading_label.place(relx=0.5, rely=0.5, anchor="center")
        elif len(errors) == len(view.roots):
            self.loading_label.configure(text="Logs konnten nicht geladen werden:\n" +
                                              "\n".join(root.error for root in errors))
            self.loading_label.place(relx=0.5, rely=0.5, anchor="center")
        else:
            self.loading_label.place_forget()
        if errors:
            status, color = "\n".join(root.error for root in errors), DANGER
        elif view.pending:
            others = " weiterer Anlagen" if _plant_of(view.params[1]) else ""
            status, color = f"Lade Logs{others} ... {view.loaded * 100:.0f} %", TXT_MID
        elif view.sources:
            status, color = f"{_fmt_int(view.total_loaded)} Datensätze geladen", TXT_MID
        elif not view.roots:
            status, color = "Kein Log-Ordner geladen", WARN
        else:
            status, color = f"Keine Scan-Logs in {'diesen Ordnern' if len(view.roots) > 1 else 'diesem Ordner'}", WARN
        self.status_label.configure(
            text=f"{status}\nAktualisiert {datetime.now():%H:%M:%S} ({view.load_s:.2f} s)", text_color=color)
        self._table_dirty = self._charts_dirty = self._trays_dirty = True
        self._update_detail_horde()
        self._update_visible_tab()

    # ------------------------------------------------------------------ #
    #  UI Aufbau                                                           #
    # ------------------------------------------------------------------ #
    def _setup_table_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        self._table_font = tkfont.Font(family="Segoe UI", size=10)
        row_height = self._table_font.metrics("linespace") + 12
        style.configure("Log.Treeview", background=BG_CARD, fieldbackground=BG_CARD, foreground=TXT_DARK,
                        rowheight=row_height, font=self._table_font, borderwidth=0, relief="flat")
        style.configure("Log.Treeview.Heading", background=BG_SIDE, foreground=TXT_MID, relief="flat",
                        borderwidth=0, font=("Segoe UI", 10, "bold"), padding=(6, 6))
        style.map("Log.Treeview", background=[("selected", SELECT_ROW)], foreground=[("selected", TXT_DARK)])
        style.map("Log.Treeview.Heading", background=[("active", BORDER)])
        style.layout("Log.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.layout("Log.Treeview.Item", [("Treeitem.padding", {"sticky": "nswe", "children": [
            ("Treeitem.image", {"side": "left", "sticky": ""}),
            ("Treeitem.text", {"side": "left", "sticky": ""}),
        ]})])
        self._badges = self._make_badges(max(14, row_height - 12))

    @staticmethod
    def _make_badges(height: int) -> dict:
        """Farbige Grade-Plaketten für die Tabelle (4-fach gerendert und verkleinert für glatte Kanten)."""
        scale, width = 4, int(height * 1.7)
        try:
            font = ImageFont.truetype("segoeuib.ttf", int(height * 0.7 * scale))
        except OSError:
            font = ImageFont.load_default()
        badges = {}
        for grade, color in GRADE_COLORS.items():
            image = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((0, 0, width * scale - 1, height * scale - 1), radius=height * scale // 4, fill=color)
            try:
                draw.text((width * scale / 2, height * scale / 2), grade, fill="white", font=font, anchor="mm")
            except (TypeError, ValueError):
                draw.text((width * scale / 3, 0), grade, fill="white", font=font)
            badges[grade] = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS))
        return badges

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()

        self.tabview = ctk.CTkTabview(self, fg_color=BG_CARD, segmented_button_selected_color=ACCENT,
                                      command=self._update_visible_tab)
        self.tabview.grid(row=0, column=1, padx=16, pady=16, sticky="nsew")
        self.tab_dashboard = self.tabview.add("Dashboard")
        self.tab_explorer = self.tabview.add("Log-Explorer")
        self.tab_trays = self.tabview.add(TRAY_TAB)
        self._build_dashboard()
        self._build_explorer()
        self._build_trays()

        self.loading_label = ctk.CTkLabel(self.tabview, text="Lade Logs ...", fg_color=BG_CARD,
                                          font=ctk.CTkFont(size=15, weight="bold"), text_color=TXT_MID)
        self.loading_label.place(relx=0.5, rely=0.5, anchor="center")

        self.btn_open_sidebar = ctk.CTkButton(
            self, text=">", width=36, height=36, corner_radius=8,
            fg_color=ACCENT, text_color="#FFFFFF", hover_color="#1D4ED8",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), command=self._toggle_sidebar
        )
        self._build_detail_panel()

    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color=BG_SIDE,
                                    border_width=1, border_color=BORDER)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_columnconfigure(0, weight=1)
        self.sidebar.grid_rowconfigure(5, weight=1)

        header = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        header.grid(row=0, column=0, padx=(20, 10), pady=(18, 2), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Log Analyzer", text_color=ACCENT,
                     font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold")).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            header, text="<", width=32, height=32, corner_radius=6,
            fg_color="transparent", text_color=TXT_DARK, hover_color=BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"), command=self._toggle_sidebar
        ).grid(row=0, column=1, sticky="e")
        ctk.CTkLabel(self.sidebar, text=f"Statistiken & Diagnose v{APP_VERSION}",
                     font=ctk.CTkFont(size=11), text_color=TXT_LIGHT).grid(row=1, column=0, padx=20, pady=(0, 14), sticky="w")

        ctk.CTkLabel(self.sidebar, text="Zeitraum:", font=ctk.CTkFont(weight="bold", size=13),
                     text_color=TXT_DARK).grid(row=2, column=0, padx=20, pady=(0, 2), sticky="w")
        self.range_selector = ctk.CTkSegmentedButton(
            self.sidebar, values=list(TIME_RANGES), command=self._on_range_changed,
            selected_color=ACCENT, selected_hover_color="#1D4ED8"
        )
        self.range_selector.set(self._range)
        self.range_selector.grid(row=3, column=0, padx=16, pady=(2, 12), sticky="ew")

        self.sources_title = ctk.CTkLabel(self.sidebar, text="Kamera / Log-Quelle:",
                                          font=ctk.CTkFont(weight="bold", size=13), text_color=TXT_DARK)
        self.sources_title.grid(row=4, column=0, padx=20, pady=(0, 2), sticky="w")
        self.sources_frame = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent", label_text="Verfügbare Kameras")
        self.sources_frame.grid(row=5, column=0, padx=12, pady=(4, 10), sticky="nsew")

        live_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        live_row.grid(row=6, column=0, padx=20, pady=(0, 4), sticky="ew")
        self.live_switch = ctk.CTkSwitch(live_row, text="Live Auto-Update (2s)", text_color=SUCCESS,
                                         font=ctk.CTkFont(size=12, weight="bold"), command=self._toggle_live)
        self.live_switch.select()
        self.live_switch.pack(side="left")
        ctk.CTkButton(live_row, text="⟳", width=30, height=28, fg_color=TXT_MID, hover_color="#64748B",
                      command=self._request_refresh).pack(side="right")

        self.dir_button = ctk.CTkButton(
            self.sidebar, text="📂  Log-Ordner auswählen", height=30, fg_color="transparent",
            border_width=1, border_color=BORDER, text_color=TXT_DARK, hover_color=BORDER, command=self._add_log_dir
        )
        self.dir_button.grid(row=7, column=0, padx=20, pady=(6, 2), sticky="ew")
        self.dirs_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")  # geladene Log-Ordner, je mit „−“
        self.dirs_frame.grid(row=8, column=0, padx=(20, 14), pady=(0, 2), sticky="ew")
        self.dirs_frame.grid_columnconfigure(0, weight=1)

        retention_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        retention_row.grid(row=9, column=0, padx=20, pady=(6, 2), sticky="ew")
        ctk.CTkLabel(retention_row, text="Bilder löschen nach:", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color=TXT_DARK).pack(side="left")
        self.retention_menu = ctk.CTkOptionMenu(
            retention_row, values=[_fmt_days(days) for days in IMAGE_RETENTION_CHOICES], width=100, height=28,
            dynamic_resizing=False, command=self._on_retention_selected, state="disabled")
        self.retention_menu.set(_fmt_days(DEFAULT_IMAGE_RETENTION_DAYS))
        self.retention_menu.pack(side="right")

        self.status_label = ctk.CTkLabel(self.sidebar, text="Lade Logs ...", font=ctk.CTkFont(size=11),
                                         text_color=TXT_MID, justify="left", wraplength=270)
        self.status_label.grid(row=10, column=0, padx=20, pady=(4, 0), sticky="w")
        self.disk_label = ctk.CTkLabel(self.sidebar, text="Laufwerk: Prüfe...", font=ctk.CTkFont(size=11),
                                       text_color=TXT_MID, justify="left")
        self.disk_label.grid(row=11, column=0, padx=20, pady=(2, 4), sticky="w")
        ctk.CTkLabel(self.sidebar, text="© 2026 Alexandros Kremidas", font=ctk.CTkFont(size=10),
                     text_color=TXT_LIGHT, height=14).grid(row=12, column=0, padx=20, pady=(0, 10), sticky="w")

    def _build_dashboard(self):
        tab = self.tab_dashboard
        for column in range(5):
            tab.grid_columnconfigure(column, weight=1, uniform="kpi")
        tab.grid_rowconfigure(1, weight=1)

        self.kpi_total, self.kpi_total_sub = self._kpi_card(0, "Scans gesamt", TXT_DARK)
        self.kpi_rate, rate_sub = self._kpi_card(1, "Erfolgsrate", SUCCESS, plain_sub=False)
        self.lbl_success = ctk.CTkLabel(rate_sub, text="", text_color=SUCCESS, font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_success.pack(side="left", padx=(0, 10))
        self.lbl_fail = ctk.CTkLabel(rate_sub, text="", text_color=DANGER, font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_fail.pack(side="left")
        self.kpi_duration, self.kpi_duration_sub = self._kpi_card(2, "Ø Scandauer", ACCENT)
        self.kpi_last, self.kpi_last_sub = self._kpi_card(3, "Letzter Scan", TXT_DARK)
        self.kpi_images, self.kpi_images_sub = self._kpi_card(4, "Bilder im Speicher", WARN)

        chart_frame = ctk.CTkFrame(tab, fg_color="transparent")
        chart_frame.grid(row=1, column=0, columnspan=5, sticky="nsew", padx=4, pady=(0, 4))
        self._fig = Figure(figsize=(10, 5.4), dpi=100, facecolor=BG_CARD)
        self._fig.subplots_adjust(left=0.08, right=0.95, top=0.91, bottom=0.08, wspace=0.45, hspace=0.62)
        self.ax_grades = self._fig.add_subplot(221)
        self.ax_methods = self._fig.add_subplot(222)
        self.ax_trend = self._fig.add_subplot(223)
        self.ax_trend_rate = self.ax_trend.twinx()
        self.ax_flags = self._fig.add_subplot(224)
        self._chart_canvas = FigureCanvasTkAgg(self._fig, master=chart_frame)
        chart_widget = self._chart_canvas.get_tk_widget()
        chart_widget.configure(highlightthickness=0, background=BG_CARD)
        chart_widget.pack(fill="both", expand=True)
        self._chart_canvas.mpl_connect("draw_event", self._on_chart_drawn)
        self._chart_canvas.mpl_connect("motion_notify_event", self._on_chart_motion)
        self._chart_canvas.mpl_connect("figure_leave_event", lambda _e: self._set_chart_hover(None))
        self._chart_canvas.mpl_connect("button_press_event", self._on_chart_click)

    def _kpi_card(self, column: int, title: str, color: str, plain_sub: bool = True):
        card = ctk.CTkFrame(self.tab_dashboard, fg_color=BG_SIDE, border_width=1, border_color=BORDER, corner_radius=8)
        card.grid(row=0, column=column, padx=6, pady=(10, 12), sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure((0, 4), weight=1)  # gleich hohe Karten, Inhalt mittig
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color=TXT_MID).grid(
            row=1, column=0, pady=(10, 0))
        value = ctk.CTkLabel(card, text="—", font=ctk.CTkFont(size=22, weight="bold"), text_color=color)
        value.grid(row=2, column=0)
        if plain_sub:
            sub = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=10), text_color=TXT_MID)
        else:
            sub = ctk.CTkFrame(card, fg_color="transparent")
        sub.grid(row=3, column=0, pady=(0, 10))
        self._bind_hover(card, BG_SIDE, HOVER_CARD)
        return value, sub

    @staticmethod
    def _bind_hover(widget, normal: str, hover: str, is_active=lambda: False):
        """Hover-Farbe, die beim Überfahren der enthaltenen Labels nicht flackert."""
        def enter(_event):
            if not is_active():
                widget.configure(fg_color=hover)

        def leave(_event):
            inside = widget.winfo_containing(*widget.winfo_pointerxy())
            if (inside is None or not str(inside).startswith(str(widget))) and not is_active():
                widget.configure(fg_color=normal)
        widget.bind("<Enter>", enter)
        widget.bind("<Leave>", leave)

    def _build_explorer(self):
        tab = self.tab_explorer
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)
        button_font = ctk.CTkFont(size=12, weight="bold")

        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, padx=10, pady=(8, 6), sticky="ew")
        row1 = ctk.CTkFrame(toolbar, fg_color="transparent")
        row1.pack(fill="x", pady=(0, 6))
        row1.grid_columnconfigure(0, weight=1)
        self.search_entry = ctk.CTkEntry(row1, placeholder_text="Suche nach Code, ID, Kamera, Flags...")
        self.search_entry.grid(row=0, column=0, padx=(0, 8), sticky="ew")
        self.search_entry.bind("<KeyRelease>", self._on_search_key)
        ctk.CTkButton(row1, text="☑ Alle auswählen", width=120, fg_color=BG_SIDE, text_color=TXT_DARK,
                      hover_color=BORDER, border_width=1, border_color=BORDER, font=button_font,
                      command=self._select_all).grid(row=0, column=1, padx=4)
        ctk.CTkButton(row1, text="🗑️ Löschen", width=100, fg_color=DANGER, hover_color="#991B1B",
                      font=button_font, command=self._delete_selected).grid(row=0, column=2, padx=4)
        ctk.CTkButton(row1, text="📥 Exportieren", width=110, fg_color=ACCENT, hover_color="#1D4ED8",
                      font=button_font, command=self._export).grid(row=0, column=3, padx=(4, 0))

        row2 = ctk.CTkFrame(toolbar, fg_color="transparent")
        row2.pack(fill="x")
        ctk.CTkButton(row2, text="Filter zurücksetzen", width=120, fg_color="transparent", text_color=ACCENT,
                      hover_color=BORDER, command=self._reset_filters).pack(side="right", padx=(4, 0))
        ctk.CTkLabel(row2, text="Filter:", font=ctk.CTkFont(size=11, weight="bold"), text_color=TXT_MID).pack(side="left", padx=(0, 6))
        menu_style = {"fg_color": BG_SIDE, "text_color": TXT_DARK, "button_color": BORDER, "button_hover_color": TXT_LIGHT}
        self.filter_grade = ctk.CTkOptionMenu(row2, values=list(GRADE_FILTERS), width=112,
                                              command=self._on_filters_changed, **menu_style)
        self.filter_grade.pack(side="left", padx=4)
        self.filter_status = ctk.CTkOptionMenu(row2, values=list(STATUS_FILTERS), width=132,
                                               command=self._on_filters_changed, **menu_style)
        self.filter_status.pack(side="left", padx=4)
        self.filter_slow = ctk.CTkCheckBox(row2, text=f"Langsam (>{SLOW_SCAN_MS / 1000:g} s)",
                                           command=self._on_filters_changed,
                                           text_color=TXT_DARK, fg_color=ACCENT, hover_color=ACCENT)
        self.filter_slow.pack(side="left", padx=(10, 4))
        self.filter_images = ctk.CTkCheckBox(row2, text="Mit Bild", command=self._on_filters_changed,
                                             text_color=TXT_DARK, fg_color=ACCENT, hover_color=ACCENT)
        self.filter_images.pack(side="left", padx=4)

        table = ctk.CTkFrame(tab, fg_color=BG_CARD, border_width=1, border_color=BORDER, corner_radius=8)
        table.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="nsew")
        table.grid_columnconfigure(0, weight=1)
        table.grid_rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, style="Log.Treeview", columns=[c[0] for c in COLUMNS],
                                 show=("tree", "headings"), selectmode="extended")
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=(6, 0))
        scrollbar = ctk.CTkScrollbar(table, command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=6)
        x_scrollbar = ctk.CTkScrollbar(table, orientation="horizontal", command=self.tree.xview)
        x_scrollbar.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 4))
        self.tree.configure(yscrollcommand=scrollbar.set, xscrollcommand=x_scrollbar.set)
        # Spaltenbreiten sind Pixel: an die Windows-Skalierung anpassen
        scaling = ctk.ScalingTracker.get_widget_scaling(self)
        self.tree.column("#0", width=int(58 * scaling), minwidth=int(58 * scaling), stretch=False, anchor="center")
        for column, _title, width, stretch in COLUMNS:
            self.tree.column(column, width=int(width * scaling), minwidth=int(50 * scaling), stretch=stretch, anchor="w")
        self._update_headings()
        self.tree.tag_configure("fail", foreground=DANGER)
        self.tree.tag_configure("hover", background=HOVER_ROW)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.tree.bind("<Double-Button-1>", self._on_tree_double_click)
        self.tree.bind("<Motion>", self._on_tree_motion)
        self.tree.bind("<Leave>", lambda _e: self._set_row_hover(""))
        self.tree.bind("<Control-a>", self._select_all)
        self.tree.bind("<Escape>", lambda _e: self.tree.selection_set([]))
        self.tree.bind("<Delete>", self._delete_selected)

        self.empty_label = ctk.CTkLabel(table, text="", fg_color=BG_CARD, text_color=TXT_LIGHT, font=ctk.CTkFont(size=13))
        footer = ctk.CTkFrame(tab, fg_color="transparent")
        footer.grid(row=2, column=0, padx=12, pady=(0, 6), sticky="ew")
        self.count_label = ctk.CTkLabel(footer, text="0 Einträge", font=ctk.CTkFont(size=11, weight="bold"), text_color=TXT_MID)
        self.count_label.pack(side="left")
        self.more_button = ctk.CTkButton(footer, text="", fg_color="transparent", text_color=ACCENT, hover_color=BORDER,
                                         font=ctk.CTkFont(size=12, weight="bold"), command=self._load_more)

    def _build_trays(self):
        tab = self.tab_trays
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, padx=10, pady=(8, 6), sticky="ew")
        self.tray_search = ctk.CTkEntry(toolbar, width=220, placeholder_text="Horde suchen ...")
        self.tray_search.pack(side="left")
        self.tray_search.bind("<KeyRelease>", lambda _e: self._render_trays(to_top=True))
        self.tray_summary = ctk.CTkLabel(toolbar, text="", font=ctk.CTkFont(size=12, weight="bold"), text_color=TXT_MID)
        self.tray_summary.pack(side="left", padx=14)
        self.tray_unassigned = ctk.CTkButton(toolbar, text="", fg_color="transparent", text_color=WARN,
                                             hover_color=BORDER, font=ctk.CTkFont(size=12, weight="bold"),
                                             command=self._show_unassigned)

        self.tray_table = HordeTable(tab, self._on_tray_click)
        self.tray_table.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="nsew")
        ctk.CTkLabel(tab, text="Klick auf eine Horde oder einen Balken zeigt die passenden Scans im Log-Explorer.",
                     font=ctk.CTkFont(size=11), text_color=TXT_LIGHT, anchor="w").grid(
            row=2, column=0, padx=12, pady=(0, 6), sticky="ew")

    def _build_detail_panel(self):
        self.detail_panel = ctk.CTkFrame(self, width=380, corner_radius=12, fg_color=BG_CARD,
                                         border_width=1, border_color=BORDER)
        self.detail_panel.grid(row=0, column=2, padx=(0, 16), pady=16, sticky="nsew")
        self.detail_panel.grid_propagate(False)
        self.detail_panel.grid_rowconfigure(2, weight=1)
        self.detail_panel.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self.detail_panel, fg_color="transparent")
        header.grid(row=0, column=0, padx=16, pady=(12, 4), sticky="ew")
        ctk.CTkLabel(header, text="SCAN-DETAILS", font=ctk.CTkFont(size=12, weight="bold"), text_color=TXT_LIGHT).pack(side="left")
        ctk.CTkButton(header, text="✕", width=26, height=24, fg_color="transparent", text_color=TXT_MID,
                      hover_color=BORDER, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self.detail_panel.grid_remove).pack(side="right")

        self.image_container = ctk.CTkFrame(self.detail_panel, height=DETAIL_IMAGE_SIZE[1] + 10, fg_color=BG_MAIN, corner_radius=8)
        self.image_container.grid_propagate(False)
        self.image_label = ctk.CTkLabel(self.image_container, text="", cursor="hand2")
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")
        self.image_label.bind("<Button-1>", self._open_detail_image)

        details = ctk.CTkScrollableFrame(self.detail_panel, fg_color="transparent")
        details.grid(row=2, column=0, padx=8, pady=(6, 12), sticky="nsew")
        self.detail_labels = {}
        self._detail_rows = {}
        for key in DETAIL_FIELDS:
            row = ctk.CTkFrame(details, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=f"{key}:", font=ctk.CTkFont(size=11, weight="bold"), text_color=TXT_MID,
                         anchor="nw", width=104).pack(side="left", anchor="nw")
            value = ctk.CTkLabel(row, text="—", font=ctk.CTkFont(size=11), text_color=TXT_DARK, anchor="nw",
                                 justify="left", wraplength=220)
            if key == "Scan-ID":  # Klick auf die ID oder das Symbol daneben kopiert sie
                value.configure(cursor="hand2")
                value.bind("<Button-1>", self._copy_scan_id)
                value.pack(side="left")
                self.copy_button = ctk.CTkButton(row, text=COPY_ICON, width=24, height=22, fg_color="transparent",
                                                 text_color=ACCENT, hover_color=BORDER, font=ctk.CTkFont(size=15),
                                                 command=self._copy_scan_id)
                self.copy_button.pack(side="left", padx=(4, 0), anchor="n")
            elif key == "Horde":  # nur bei Fehlschlägen: manuell zugeordnete Horde
                value.configure(font=ctk.CTkFont(size=11, weight="bold"))
                value.pack(side="left")
                self.assign_button = ctk.CTkButton(row, text="", width=24, height=22, fg_color="transparent",
                                                   text_color=ACCENT, hover_color=BORDER,
                                                   font=ctk.CTkFont(size=11, weight="bold"), command=self._assign_horde)
                self.assign_button.pack(side="left", padx=(8, 0), anchor="n")
            else:
                value.pack(side="left", fill="x", expand=True)
            self.detail_labels[key] = value
            self._detail_rows[key] = row
        self._detail_rows["Horde"].pack_forget()

    # ------------------------------------------------------------------ #
    #  Seitenleiste                                                        #
    # ------------------------------------------------------------------ #
    def _toggle_sidebar(self):
        if self.sidebar.winfo_ismapped():
            self.sidebar.grid_remove()
            self.btn_open_sidebar.place(x=12, y=24)
            self.btn_open_sidebar.lift()
        else:
            self.btn_open_sidebar.place_forget()
            self.sidebar.grid()

    def _toggle_live(self):
        self._live = bool(self.live_switch.get())
        if self._live:
            self.live_switch.configure(text_color=SUCCESS, text="Live Auto-Update (2s)")
            self._request_refresh()
        else:
            self.live_switch.configure(text_color=TXT_MID, text="Live Auto-Update (PAUSIERT)")

    def _on_range_changed(self, value: str):
        self._range = value
        self._request_refresh()

    def _select_source(self, key: str):
        """Klick auf eine Zeile: alles, ein Log-Ordner, die Anlagen eines Ordners, eine Anlage oder eine Kamera."""
        if key == self._source:
            return
        self._source = key
        self._style_source_rows()
        self._request_refresh()

    def _toggle_row(self, key: str):
        """Nur der Pfeil klappt den Inhalt eines Ordners bzw. die Kameras einer Anlage ein oder aus; die Daten bleiben."""
        if _is_plant_key(key):
            self._expanded ^= {key}
        else:
            self._collapsed ^= {key}
        self._layout_source_rows()
        self._style_source_rows()

    def _row_open(self, key: str) -> bool:
        return key in self._expanded if _is_plant_key(key) else key not in self._collapsed

    def _row_parents(self, key: str) -> tuple:
        return self._row_parents_map.get(key, ())

    @staticmethod
    def _set_text(label, text: str):
        if label.cget("text") != text:  # unveränderte Texte nicht neu zeichnen (viele Zeilen im Anlagen-Ordner)
            label.configure(text=text)

    def _update_sources(self, view: View):
        keys = [key for key, _parents in view.rows]
        self._row_parents_map = dict(view.rows)
        self._row_children = {parents[-1] for _key, parents in view.rows if parents}
        if list(self._source_rows) != keys:
            for row, *_widgets in self._source_rows.values():
                row.destroy()
            self._source_rows = {key: self._make_source_row(key) for key in keys}
            self._layout_source_rows()
        if len(view.roots) > 1:
            title = "Log-Ordner / Anlage / Kamera:"
        elif not view.plants_mode:
            title = "Kamera / Log-Quelle:"
        else:
            title = "Ordner / Anlage / Kamera:" if any(_is_group_key(key) for key in keys) else "Anlage / Kamera:"
        if self.sources_title.cget("text") != title:
            self.sources_title.configure(text=title)
            self.sources_frame.configure(label_text="Anlagen" if view.plants_mode else "Verfügbare Kameras")
        for key, (_row, name, info, _arrow) in self._source_rows.items():
            count, ok = view.source_stats.get(key, (0, 0))
            if key == ALL_SOURCES:
                text = f"★  {view.labels[key]}"
            elif _is_root_key(key):
                text = f"📂  {_short_path(_root_of(key), 26)}"
            elif _is_group_key(key):
                text = f"📁  {_group_label(key.partition('|')[2][:-2])}"
            elif _is_plant_key(key):
                text = _plant_name(_plant_of(key))
            else:
                text = f"📷  {view.camera_labels.get(key) or view.labels.get(key, key)}"
            detail = f"{_fmt_int(count)} Scans"
            prefix = _selection_prefix(key)
            if prefix and any(f"{plant}/".startswith(prefix) for plant in view.pending):
                detail += "  ·  lädt …"
            elif count:
                detail += f"  ·  {_fmt_pct(ok / count * 100)} Erfolg"
            self._set_text(name, text)
            self._set_text(info, detail)
        self._style_source_rows()

    def _make_source_row(self, key: str) -> tuple:
        row = ctk.CTkFrame(self.sources_frame, fg_color="transparent", corner_radius=6)
        row.grid_columnconfigure(1, weight=1)
        arrow = None
        if _is_plant_key(key) or _is_group_key(key) or _is_root_key(key):
            arrow = ctk.CTkButton(row, text="", width=22, height=20, corner_radius=4, fg_color="transparent",
                                  text_color=TXT_DARK, hover_color=BORDER, font=ctk.CTkFont(size=14),
                                  command=lambda k=key: self._toggle_row(k))
            arrow.grid(row=0, column=0, padx=(4, 0), pady=(5, 0))
        pad = (2, 10) if arrow else 10
        name = ctk.CTkLabel(row, text="", anchor="w", height=20, font=ctk.CTkFont(size=12, weight="bold"),
                            text_color=ACCENT if key == ALL_SOURCES or _is_root_key(key) else TXT_DARK)
        name.grid(row=0, column=1, sticky="ew", padx=pad, pady=(5, 0))
        info = ctk.CTkLabel(row, text="", anchor="w", height=16, font=ctk.CTkFont(size=10), text_color=TXT_MID)
        info.grid(row=1, column=1, sticky="ew", padx=pad, pady=(0, 5))
        for widget in (row, name, info):
            widget.bind("<Button-1>", lambda _e, k=key: self._select_source(k))
            widget.bind("<Double-Button-1>", lambda _e, k=key: self._open_source_dir(k))
        self._bind_hover(row, "transparent", BG_MAIN, is_active=lambda k=key: self._source_row_active(k))
        return row, name, info, arrow

    def _layout_source_rows(self):
        """Zeilen der Reihe nach anordnen, je Ebene eingerückt; darunterliegende nur, wenn alles darüber offen ist."""
        for row, *_widgets in self._source_rows.values():
            row.pack_forget()
        for key, (row, *_widgets) in self._source_rows.items():
            parents = self._row_parents(key)
            if all(self._row_open(parent) for parent in parents):
                row.pack(fill="x", pady=2, padx=(22 * len(parents), 0))

    def _source_row_active(self, key: str) -> bool:
        """Ausgewählte Zeile; ist die Auswahl eingeklappt, steht die Zeile darüber (Anlage, Ordner) für sie."""
        if key == self._source:
            return True
        return key != ALL_SOURCES and not self._row_open(key) and key in self._row_parents(self._source)

    def _style_source_rows(self):
        for key, (row, _name, _info, arrow) in self._source_rows.items():
            color = BORDER if self._source_row_active(key) else "transparent"
            if row.cget("fg_color") != color:
                row.configure(fg_color=color)
            if arrow is not None:
                text = ("▼" if self._row_open(key) else "▶") if key in self._row_children else ""  # ohne Inhalt kein Pfeil
                state = "normal" if text else "disabled"
                if arrow.cget("text") != text or arrow.cget("state") != state:
                    arrow.configure(text=text, state=state)

    def _open_source_dir(self, key: str):
        """Doppelklick öffnet den Ordner im Explorer: Log-Ordner, Anlagen-Ordner, Anlage oder Kamera."""
        view = self._view
        if view is None:
            return
        root, plant = _root_of(key), _plant_of(key)
        if key == ALL_SOURCES:
            paths = [r.path for r in view.roots if r.path]
            path = paths[0] if len(paths) == 1 else ""
        elif _is_root_key(key):
            path = root
        elif _is_group_key(key):
            path = os.path.join(root, key.partition("|")[2][:-2])
        elif not plant:
            path = os.path.join(root, _source_folder(key))  # Kameraordner eines Log-Ordners ohne Anlagen
        else:
            plant_dir = view.plant_dirs.get(plant) or root
            folder = "" if _is_plant_key(key) else _source_folder(key)
            path = os.path.join(plant_dir, PLANT_LOG_SUBDIR, folder)
            if _is_plant_key(key) and not os.path.isdir(path):
                path = plant_dir  # Anlage noch ohne Reader-Logs
        if path and os.path.isdir(path):
            os.startfile(os.path.normpath(path))

    # ------------------------------------------------------------------ #
    #  Geladene Log-Ordner                                                 #
    # ------------------------------------------------------------------ #
    def _loaded_paths(self) -> list[str | None]:
        """Aufgelöster Ordner je geladenem Log-Ordner (None, solange er noch nicht geladen ist)."""
        roots = {root.entry: root.path for root in self._view.roots} if self._view is not None else {}
        return [roots.get(entry) or entry for entry in self._log_dirs]

    def _update_dir_list(self):
        """Geladene Log-Ordner unter dem Knopf, jeder mit „−“ zum Entfernen aus der Ansicht."""
        roots = {root.entry: root for root in self._view.roots} if self._view is not None else {}
        rows = []
        for entry in self._log_dirs:
            root = roots.get(entry)
            name = _short_path((root.path if root else "") or entry or "Log-Ordner aus config.json", 36)
            if root is None:
                rows.append((entry, f"{name}  ·  lädt …", TXT_LIGHT))
            elif root.error:
                rows.append((entry, f"⚠ {name}", DANGER))
            else:
                rows.append((entry, name, TXT_MID))
        self.dir_button.configure(text="📂  Weiteren Log-Ordner auswählen" if self._log_dirs
                                  else "📂  Log-Ordner auswählen")
        if rows == self._dir_rows_shown:
            return
        self._dir_rows_shown = rows
        for widget in self.dirs_frame.winfo_children():
            widget.destroy()
        for index, (entry, text, color) in enumerate(rows):
            ctk.CTkLabel(self.dirs_frame, text=text, font=ctk.CTkFont(size=10), text_color=color, height=18,
                         anchor="w").grid(row=index, column=0, sticky="w")
            ctk.CTkButton(self.dirs_frame, text="−", width=22, height=18, corner_radius=4, fg_color="transparent",
                          text_color=TXT_MID, hover_color=BORDER, font=ctk.CTkFont(size=14, weight="bold"),
                          command=lambda e=entry: self._remove_log_dir(e)).grid(row=index, column=1, sticky="e")

    def _add_log_dir(self):
        """Weiteren Log-Ordner laden, z.B. von einer anderen Festplatte; er erscheint zusätzlich in der Ansicht."""
        loaded = self._loaded_paths()
        current = next((path for path in reversed(loaded) if path), None)
        path = filedialog.askdirectory(parent=self, title="Log-Ordner auswählen", initialdir=current, mustexist=True)
        if not path:
            return
        path = os.path.normpath(path)
        for other in filter(None, loaded):
            if _same_path(path, other) or _is_inside(path, other):
                messagebox.showinfo("Log-Ordner", f"Dieser Ordner ist bereits geladen:\n{other}", parent=self)
                return
        contained = [entry for entry, other in zip(self._log_dirs, loaded) if other and _is_inside(other, path)]
        if contained and not messagebox.askyesno(
                "Log-Ordner", f"{path} enthält bereits geladene Log-Ordner:\n\n" +
                "\n".join(other for other in loaded if other and _is_inside(other, path)) +
                "\n\nDiese durch den neuen Ordner ersetzen?", parent=self):
            return
        self._log_dirs = [entry for entry in self._log_dirs if entry not in contained] + [path]
        self._on_log_dirs_changed()

    def _remove_log_dir(self, entry: str | None):
        """„−“: Log-Ordner aus der Ansicht entfernen (seine Dateien bleiben unverändert)."""
        if entry in self._log_dirs:
            self._log_dirs.remove(entry)
            self._on_log_dirs_changed()

    def _on_log_dirs_changed(self):
        kept = set(filter(None, self._loaded_paths()))  # Auf-/Zuklappzustand entfernter Log-Ordner vergessen
        self._expanded = {key for key in self._expanded if _root_of(key) in kept}
        self._collapsed = {key for key in self._collapsed if _root_of(key) in kept}
        _save_log_dirs(self._log_dirs)
        self._update_dir_list()
        self.status_label.configure(text="Lade Logs ...", text_color=TXT_MID)
        self._request_refresh()

    def _close_details(self):
        self._detail_key = None
        self._detail_record = None
        self._detail_request += 1  # noch laufendes Laden der Details verwerfen
        self.detail_panel.grid_remove()

    # ------------------------------------------------------------------ #
    #  Aufbewahrungsdauer der Bilder                                       #
    # ------------------------------------------------------------------ #
    def _update_retention_menu(self):
        if self._retention_saving:
            return
        view = self._view
        if view is None or view.retention_dir is None:
            self.retention_menu.configure(state="disabled")
            if view is not None:  # Anlagen-Ordner: gilt je Anlage, einstellbar nach Auswahl einer Anlage
                self.retention_menu.set("je Anlage")
            return
        self.retention_menu.configure(state="normal")
        self.retention_menu.set(_fmt_days(view.retention_days))

    def _on_retention_selected(self, choice: str):
        view = self._view
        if view is None or view.retention_dir is None or self._retention_saving:
            return
        days, current = int(choice.split()[0]), view.retention_days
        if days == current:
            return
        if days < current:
            question = (f"Möchten Sie die Aufbewahrungsdauer wirklich auf {days} Tage reduzieren?\n\n"
                        f"Die Bilder aller Scans, die länger als {days} Tage her sind, werden sofort und dauerhaft "
                        f"gelöscht. Alle anderen Scan-Daten bleiben erhalten.")
        else:
            question = (f"Möchten Sie die Aufbewahrungsdauer wirklich auf {days} Tage erhöhen?\n\n"
                        f"Bereits gelöschte Bilder können nicht wiederhergestellt werden.")
        plant = _plant_name(_plant_of(view.params[1]))
        owner = f"der Anlage {plant} " if plant else ""
        question += f"\n\nGilt für alle Kameras {owner}in:\n{view.retention_dir}"
        if not messagebox.askyesno("Aufbewahrungsdauer der Bilder", question, parent=self,
                                   icon=messagebox.WARNING if days < current else messagebox.QUESTION):
            self.retention_menu.set(_fmt_days(current))
            return
        self._retention_saving = True
        self.retention_menu.configure(state="disabled")
        self.status_label.configure(text=f"Lösche Bilder älter als {days} Tage ...", text_color=TXT_MID)
        self._tasks.put(("retention", (view.retention_dir, days)))

    def _on_retention(self, result: tuple):
        days, deleted = result
        self._retention_saving = False
        self.retention_menu.configure(state="normal")
        self.retention_menu.set(_fmt_days(days))
        self._request_refresh()
        messagebox.showinfo("Aufbewahrungsdauer der Bilder",
                            f"Bilder werden jetzt nach {days} Tagen gelöscht.\n\n{_fmt_int(deleted)} Bild(er) älterer "
                            f"Scans gelöscht, alle anderen Scan-Daten bleiben erhalten.", parent=self)

    # ------------------------------------------------------------------ #
    #  Dashboard                                                           #
    # ------------------------------------------------------------------ #
    def _update_visible_tab(self):
        tab = self.tabview.get()
        self._fit_detail_panel(tab)
        if tab == "Dashboard":
            if self._charts_dirty:
                self._schedule_charts()
        elif tab == TRAY_TAB:
            if self._trays_dirty:
                self._render_trays()
        elif self._table_dirty:
            self._apply_filters()

    def _update_kpis(self):
        stats = self._view.stats
        if not stats.total:
            for label in (self.kpi_total, self.kpi_rate, self.kpi_duration, self.kpi_last, self.kpi_images):
                label.configure(text="—")
            for label in (self.kpi_total_sub, self.kpi_duration_sub, self.kpi_last_sub, self.kpi_images_sub,
                          self.lbl_success, self.lbl_fail):
                label.configure(text="")
            return
        labels = self._view.labels
        self.kpi_total.configure(text=_fmt_int(stats.total))
        self.kpi_total_sub.configure(text=f"{labels.get(self._source, '')}  ·  {self._range}")
        self.kpi_rate.configure(text=_fmt_pct(stats.success / stats.total * 100))
        self.lbl_success.configure(text=f"✓ {_fmt_int(stats.success)}")
        self.lbl_fail.configure(text=f"✗ {_fmt_int(stats.total - stats.success)}")
        self.kpi_duration.configure(text=f"{_fmt_int(round(stats.avg_ms))} ms")
        self.kpi_duration_sub.configure(text=f"50 % ≤ {_fmt_int(stats.median_ms)} ms\n"
                                             f"95 % ≤ {_fmt_int(stats.p95_ms)} ms")
        last = stats.last
        self.kpi_last.configure(text=_fmt_ago(time.time() - last.epoch) if last.epoch else "—")
        self.kpi_last_sub.configure(text=f"{last.code or 'Fehlgeschlagen'}  ·  {labels.get(last.source, last.source)}",
                                    text_color=SUCCESS if last.success else DANGER)
        self.kpi_images.configure(text=_fmt_int(stats.images))
        self.kpi_images_sub.configure(text=f"{_fmt_pct(stats.images / stats.total * 100)} der Scans")

    def _schedule_charts(self):
        if self._chart_job is not None:
            if not self._charts_urgent:
                return
            self.after_cancel(self._chart_job)
        wait = 0.0 if self._charts_urgent else max(0.0, CHART_INTERVAL_S - (time.monotonic() - self._last_chart_draw))
        self._chart_job = self.after(int(wait * 1000), self._draw_charts)

    def _draw_charts(self):
        self._chart_job = None
        if self.tabview.get() != "Dashboard":
            return
        self._charts_dirty = self._charts_urgent = False
        stats = self._view.stats if self._view else Stats()
        # Unverändert (z.B. Live-Update oder Logs anderer Anlagen gelesen): nicht neu zeichnen, das blockiert sonst
        # die Oberfläche; mit der Größe, weil die Mindestlänge der Balken (_min_bar) davon abhängt
        shown = (tuple(self._fig.bbox.size), stats.total, stats.grades, stats.methods, stats.flags, stats.trend)
        if shown == self._charts_shown:
            return
        self._charts_shown = shown
        self._last_chart_draw = time.monotonic()
        self._chart_background = None  # bis zum Neuzeichnen keine Hover-Hervorhebung auf dem alten Bild
        self._set_chart_hover(None)
        self._chart_actions = {}
        self._draw_grades(stats)
        self._draw_methods(stats)
        self._draw_trend(stats)
        self._draw_flags(stats)
        self._chart_canvas.draw_idle()

    @staticmethod
    def _style_axis(ax, grid_axis: str = "y"):
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TXT_MID, labelsize=9)
        (ax.yaxis if grid_axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _p: _fmt_int(v)))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BORDER)

    @staticmethod
    def _no_data(ax, text: str = "Keine Daten"):
        ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color=TXT_LIGHT, fontsize=10)
        ax.set_axis_off()

    @staticmethod
    def _min_bar(ax, limit: float, longest: float, horizontal: bool = False) -> float:
        """Kleinste Balkenlänge, die auf einer Achse von 0 bis limit MIN_BAR_PT lang ist (höchstens longest)."""
        box = ax.get_window_extent()
        pixels = MIN_BAR_PT * ax.figure.dpi / 72
        return min(longest, limit * pixels / max(box.width if horizontal else box.height, 1.0))

    def _new_chart(self, ax, title: str):
        ax.clear()
        ax.set_axis_on()
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TXT_DARK)

    def _draw_grades(self, stats: Stats):
        ax = self.ax_grades
        self._new_chart(ax, "Qualitäts-Verteilung (Grades)")
        grades = [(grade, count) for grade, count in sorted(stats.grades.items()) if count]
        if not grades:
            self._no_data(ax)
            return
        wedges, _labels, percents = ax.pie(
            [count for _, count in grades], labels=[f"Grade {grade}" for grade, _ in grades],
            colors=[GRADE_COLORS.get(grade, TXT_LIGHT) for grade, _ in grades], startangle=90, counterclock=False,
            autopct=lambda p: f"{p:.0f}%" if p >= 4 else "", pctdistance=0.78,
            wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 1.5},
            textprops={"color": TXT_DARK, "fontsize": 9},
        )
        for text in percents:
            text.set_color("white")
            text.set_fontweight("bold")
            text.set_fontsize(8)
        ax.text(0, 0, f"{_fmt_int(stats.total)}\nScans", ha="center", va="center", fontsize=10,
                fontweight="bold", color=TXT_DARK)
        for wedge, (grade, _count) in zip(wedges, grades):
            self._chart_actions[wedge] = ("grade", grade)

    def _draw_methods(self, stats: Stats):
        ax = self.ax_methods
        self._new_chart(ax, "Erfolgsmethoden")
        items = stats.methods.most_common()
        if not items:
            self._no_data(ax)
            return
        names = [name for name, _ in items]
        counts = [count for _, count in items]
        limit = max(counts) * 1.18  # oben Platz für die Zahlen
        floor = self._min_bar(ax, limit, max(counts))
        # kleine Balken (z.B. 1 neben 2.000) anklickbar groß zeichnen; die Zahl darüber bleibt die echte Anzahl
        bars = ax.bar(names, [max(count, floor) for count in counts],
                      color=[METHOD_COLORS.get(name, TXT_LIGHT) for name in names], width=0.55)
        ax.bar_label(bars, labels=[_fmt_int(c) for c in counts], padding=3, fontsize=9, color=TXT_MID)
        ax.set_ylim(0, limit)
        self._style_axis(ax)
        for bar, name in zip(bars, names):
            self._chart_actions[bar] = ("method", name)

    def _draw_trend(self, stats: Stats):
        ax, rate_ax = self.ax_trend, self.ax_trend_rate
        trend = stats.trend
        self._new_chart(ax, f"Verlauf ({trend.unit})" if trend else "Verlauf")
        rate_ax.clear()
        rate_ax.patch.set_visible(False)
        if trend is None:
            self._no_data(ax)
            rate_ax.set_axis_off()
            return
        rate_ax.set_axis_on()
        x = list(range(len(trend.labels)))
        ok_bars = ax.bar(x, trend.ok, color=SUCCESS, width=0.8, label="Erfolg")
        fail_bars = ax.bar(x, trend.fail, bottom=trend.ok, color=DANGER, width=0.8, label="Fehler")
        rates = [ok / (ok + fail) * 100 if ok + fail else float("nan") for ok, fail in zip(trend.ok, trend.fail)]
        (rate_line,) = rate_ax.plot(x, rates, color=ACCENT, linewidth=1.4, marker="o", markersize=2.5, label="Erfolgsrate")
        # Oberes Viertel frei für die Legende: Balken und Erfolgsrate enden bei ~75 % der Höhe
        ax.set_ylim(0, max(max(o + f for o, f in zip(trend.ok, trend.fail)), 1) * 1.33)
        rate_ax.set_ylim(0, 133)
        rate_ax.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
        rate_ax.yaxis.tick_right()
        rate_ax.tick_params(colors=ACCENT, labelsize=8)
        for side in ("top", "left", "bottom"):
            rate_ax.spines[side].set_visible(False)
        rate_ax.spines["right"].set_color(BORDER)
        step = max(1, -(-len(x) // 6))
        ticks = x[(len(x) - 1) % step::step]  # vom letzten Balken (jetzt) aus beschriften
        ax.set_xticks(ticks, [trend.labels[i] for i in ticks])
        self._style_axis(ax)
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(handles=[ok_bars, fail_bars, rate_line], loc="upper left", ncols=3, fontsize=8, frameon=False,
                  handlelength=1.2, columnspacing=0.8, borderaxespad=0.2)

    def _draw_flags(self, stats: Stats):
        ax = self.ax_flags
        self._new_chart(ax, "Häufigste Diagnose-Flags")
        items = stats.flags.most_common(7)
        if not items:
            self._no_data(ax, "Keine Auffälligkeiten")
            return
        names = [name for name, _ in reversed(items)]
        counts = [count for _, count in reversed(items)]
        limit = max(counts) * 1.2  # rechts Platz für die Zahlen
        floor = self._min_bar(ax, limit, max(counts), horizontal=True)
        bars = ax.barh(names, [max(count, floor) for count in counts], color=WARN, height=0.55)
        ax.bar_label(bars, labels=[_fmt_int(c) for c in counts], padding=3, fontsize=8, color=TXT_MID)
        ax.set_xlim(0, limit)
        self._style_axis(ax, grid_axis="x")
        ax.tick_params(axis="y", labelsize=8)
        for bar, name in zip(bars, names):
            self._chart_actions[bar] = ("flag", name)

    def _on_chart_drawn(self, _event):
        self._chart_background = self._chart_canvas.copy_from_bbox(self._fig.bbox)
        self._hover_artist = None

    def _on_chart_motion(self, event):
        artist = None
        if event.inaxes is not None:
            artist = next((a for a in self._chart_actions if a.contains(event)[0]), None)
        self._set_chart_hover(artist)

    def _set_chart_hover(self, artist):
        """Hover-Hervorhebung per Blitting: nur das Element wird übermalt, das Diagramm nicht neu gezeichnet."""
        if artist is self._hover_artist:
            return
        self._hover_artist = artist
        self._chart_canvas.get_tk_widget().configure(cursor="hand2" if artist is not None else "")
        if self._chart_background is None:
            return
        self._chart_canvas.restore_region(self._chart_background)
        if artist is not None:
            saved = (artist.get_alpha(), artist.get_linewidth(), artist.get_edgecolor())
            radius = artist.r if isinstance(artist, Wedge) else None
            if radius is not None:
                artist.set_radius(radius * 1.06)
            artist.set_alpha(0.85)
            artist.set_linewidth(2)
            artist.set_edgecolor(TXT_DARK)
            artist.axes.draw_artist(artist)
            artist.set_alpha(saved[0])
            artist.set_linewidth(saved[1])
            artist.set_edgecolor(saved[2])
            if radius is not None:
                artist.set_radius(radius)
        self._chart_canvas.blit(self._fig.bbox)

    def _on_chart_click(self, event):
        if event.button != 1 or self._hover_artist is None:
            return
        kind, value = self._chart_actions.get(self._hover_artist, (None, None))
        if kind is None:
            return
        self._reset_filters(apply=False)
        if kind == "grade":
            self.filter_grade.set(f"Grade {value}")
        elif kind == "method" and value in STATUS_FILTERS:
            self.filter_status.set(value)
        else:
            self.search_entry.insert(0, value)
        self._set_chart_hover(None)
        self.tabview.set("Log-Explorer")
        self._on_filters_changed()

    # ------------------------------------------------------------------ #
    #  Tray Statistics                                                     #
    # ------------------------------------------------------------------ #
    def _fit_detail_panel(self, tab: str):
        """Die Scan-Details gehören zur Tabelle der Scans: neben den Horden ausgeblendet, danach wieder da."""
        if tab == TRAY_TAB:
            if self.detail_panel.winfo_manager():
                self.detail_panel.grid_remove()
                self._detail_hidden = True
        elif self._detail_hidden:
            self._detail_hidden = False
            self.detail_panel.grid()

    def _open_explorer(self):
        self.tabview.set("Log-Explorer")
        self._fit_detail_panel("Log-Explorer")
        self._on_filters_changed()

    def _render_trays(self, to_top: bool = False):
        self._trays_dirty = False
        view = self._view
        hordes = view.hordes if view else []
        query = self.tray_search.get().strip().upper()
        shown = [h for h in hordes if query in h.code.upper()] if query else hordes
        if hordes:
            empty = "Keine Horde gefunden."
        else:
            empty = "Keine gelesenen Horden im gewählten Zeitraum."
        self.tray_table.set_rows(shown, empty, to_top)
        count = len(shown)
        self.tray_summary.configure(text=f"{_fmt_int(count)} {'Horde' if count == 1 else 'Horden'}  ·  "
                                         f"{_fmt_int(sum(h.scans for h in shown))} Scans" if hordes else "")
        unassigned = view.unassigned if view else 0
        if unassigned:
            noun = "Fehlschlag" if unassigned == 1 else "Fehlschläge"
            text = f"⚠ {_fmt_int(unassigned)} {noun} ohne Horde – zuordnen ›"
            if self.tray_unassigned.cget("text") != text:
                self.tray_unassigned.configure(text=text)
            self.tray_unassigned.pack(side="right")
        else:
            self.tray_unassigned.pack_forget()

    def _on_tray_click(self, code: str, category: str | None):
        """Klick auf eine Horde zeigt ihre Scans im Log-Explorer, Klick auf einen Balken nur die dieser Kategorie."""
        self._reset_filters(apply=False)
        self.search_entry.insert(0, code)
        status = {"verified": "Verifiziert", "unverified": "Unbestätigt", "failed": "Fehlgeschlagen"}.get(category)
        if status:
            self.filter_status.set(status)
        self._open_explorer()

    def _show_unassigned(self):
        self._reset_filters(apply=False)
        self.filter_status.set("Ohne Horde")
        self._open_explorer()

    # ------------------------------------------------------------------ #
    #  Log-Explorer                                                        #
    # ------------------------------------------------------------------ #
    def _on_search_key(self, _event=None):
        if self._search_job is not None:
            self.after_cancel(self._search_job)
        self._search_job = self.after(200, self._on_filters_changed)

    def _on_filters_changed(self, *_args):
        self._search_job = None
        self._all_filtered_selected = False
        self._apply_filters(reset_page=True)

    def _reset_filters(self, apply: bool = True):
        self.search_entry.delete(0, "end")
        self.filter_grade.set(GRADE_FILTERS[0])
        self.filter_status.set(STATUS_FILTERS[0])
        self.filter_slow.deselect()
        self.filter_images.deselect()
        if apply:
            self._on_filters_changed()

    def _apply_filters(self, reset_page: bool = False):
        self._table_dirty = False
        if reset_page:
            self._page_limit = PAGE_SIZE
        records = self._view.records if self._view else []
        assigned = self._view.assignments if self._view else {}
        query = self.search_entry.get().strip().lower()
        if query:
            records = [r for r in records if query in r.search
                       or (r.scan_id in assigned and query in assigned[r.scan_id].lower())]
        grade = self.filter_grade.get()
        if grade != GRADE_FILTERS[0]:
            grade = grade[-1]
            records = [r for r in records if r.grade == grade]
        status = self.filter_status.get()
        if status == "Erfolg":
            records = [r for r in records if r.success]
        elif status == "Fehlgeschlagen":
            records = [r for r in records if not r.success]
        elif status == "Ohne Horde":
            records = [r for r in records if not r.success and r.scan_id not in assigned]
        elif status == "Unbestätigt":
            records = [r for r in records if r.success and r.method != "Verifiziert"]
        elif status != STATUS_FILTERS[0]:
            records = [r for r in records if r.method == status]
        if self.filter_slow.get():
            records = [r for r in records if r.total_ms > SLOW_SCAN_MS]
        if self.filter_images.get() and self._view is not None:
            now = time.time()
            cutoffs = _image_cutoffs(self._view.sources, self._view.retention, now)
            records = [r for r in records if _image_kept(r, cutoffs.get(r.source, now))]
        if self._sort_column is not None:
            records = sorted(records, key=SORT_KEYS[self._sort_column], reverse=self._sort_desc)
        self._filtered = records
        self._render_table()

    def _render_table(self):
        tree = self.tree
        selected = set(tree.selection())
        anchor = ""  # oberste sichtbare Zeile bleibt beim Live-Update stehen
        if self._rows:
            keys = list(self._rows)
            top = min(len(keys) - 1, round(tree.yview()[0] * len(keys)))
            anchor = keys[top] if top > 0 else ""
        rows = self._filtered[:self._page_limit]
        labels = self._view.labels if self._view else {}
        assigned = self._view.assignments if self._view else {}

        self._hover_iid = ""
        tree.delete(*tree.get_children())
        self._rows = {}
        for record in rows:
            self._rows[record.key] = record
            when = datetime.fromtimestamp(record.epoch).strftime("%d.%m. %H:%M:%S") if record.epoch else "—"
            code = record.code or "—"
            if not record.success and record.scan_id in assigned:
                code = f"→ {assigned[record.scan_id]}"
            tree.insert("", "end", iid=record.key, image=self._badges.get(record.grade, ""),
                        tags=() if record.success else ("fail",),
                        values=(when, labels.get(record.source, record.source), code, record.method,
                                f"{record.confidence * 100:.0f} %", f"{_fmt_int(record.total_ms)} ms",
                                ", ".join(record.flags), record.scan_id))
        keep = [iid for iid in selected if iid in self._rows]
        if keep:
            tree.selection_set(keep)
        if anchor in self._rows:
            tree.yview_moveto(tree.index(anchor) / max(1, len(rows)))

        if rows or (self._view is not None and not self._view.roots):  # ohne Log-Ordner: nur der Hinweis darüber
            self.empty_label.place_forget()
        else:
            has_data = bool(self._view and self._view.records)
            self.empty_label.configure(text="Keine Einträge für diese Filter." if has_data else "Keine Scans im gewählten Zeitraum.")
            self.empty_label.place(relx=0.5, rely=0.4, anchor="center")
        remaining = len(self._filtered) - len(rows)
        if remaining > 0:
            self.more_button.configure(
                text=f"▼  Weitere {_fmt_int(min(PAGE_SIZE, remaining))} von {_fmt_int(remaining)} Einträgen anzeigen")
            self.more_button.pack(side="right")
        else:
            self.more_button.pack_forget()
        self._update_count_label()

    def _load_more(self):
        self._page_limit += PAGE_SIZE
        self._render_table()

    def _sort_by(self, column: str):
        if self._sort_column == column:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_column, self._sort_desc = column, column in DESCENDING_FIRST
        self._update_headings()
        self._apply_filters(reset_page=True)

    def _update_headings(self):
        def title(column: str, text: str) -> str:
            if column != self._sort_column:
                return text
            return f"{text} {'▼' if self._sort_desc else '▲'}"
        self.tree.heading("#0", text=title("#0", "Grade"), command=lambda: self._sort_by("#0"))
        for column, text, _width, _stretch in COLUMNS:
            self.tree.heading(column, text=title(column, text), anchor="w", command=lambda c=column: self._sort_by(c))

    def _update_count_label(self):
        text = f"{_fmt_int(len(self._filtered))} Einträge"
        if self._all_filtered_selected:
            text += f"  ·  alle {_fmt_int(len(self._filtered))} ausgewählt"
        elif self.tree.selection():
            text += f"  ·  {_fmt_int(len(self.tree.selection()))} ausgewählt"
        self.count_label.configure(text=text)

    def _on_tree_select(self, _event=None):
        selection = self.tree.selection()
        if self._all_filtered_selected and len(selection) != len(self._rows):
            self._all_filtered_selected = False
        self._update_count_label()
        focus = self.tree.focus()
        key = focus if focus in selection else (selection[0] if selection else None)
        if key in self._rows and key != self._detail_key:
            if key == self._hover_iid:
                self._set_row_hover("")
            self._show_details(self._rows[key])

    def _on_tree_double_click(self, event):
        """Doppelklick auf einen Scan öffnet sein Bild, sobald die Details geladen sind."""
        if self.tree.identify_region(event.x, event.y) not in ("tree", "cell"):
            return
        record = self._rows.get(self.tree.identify_row(event.y))
        if record is None:
            return
        if not record.has_image:
            messagebox.showinfo("Kein Bild", "Zu diesem Scan wurde kein Bild gespeichert.\n\nBilder erfolgreicher Scans "
                                             "speichert der DataMatrixReader nur mit „Bilder aller Codes speich.“.")
            return
        if record.key != self._detail_key:
            self._show_details(record)
        self._open_image_key = record.key
        if self._detail_loaded:
            self._open_detail_image()

    def _on_tree_motion(self, event):
        iid = self.tree.identify_row(event.y)
        self._set_row_hover("" if iid in self.tree.selection() else iid)

    def _set_row_hover(self, iid: str):
        if iid == self._hover_iid:
            return
        tree = self.tree
        if self._hover_iid and tree.exists(self._hover_iid):
            tree.item(self._hover_iid, tags=[t for t in tree.item(self._hover_iid, "tags") or () if t != "hover"])
        if iid:
            tree.item(iid, tags=[*(tree.item(iid, "tags") or ()), "hover"])
        self._hover_iid = iid

    def _select_all(self, _event=None):
        if self._rows:
            self._all_filtered_selected = len(self._filtered) > len(self._rows)
            self.tree.selection_set(list(self._rows))
            self._update_count_label()
        return "break"

    def _selected_records(self) -> list[ScanRecord]:
        if self._all_filtered_selected:
            return list(self._filtered)
        return [self._rows[iid] for iid in self.tree.selection() if iid in self._rows]

    def _delete_selected(self, _event=None):
        records = self._selected_records()
        if not records:
            messagebox.showinfo("Löschen", "Bitte wähle mindestens einen Scan in der Tabelle aus "
                                           "(Klick, Strg/Umschalt + Klick oder „Alle auswählen“).")
            return
        if not messagebox.askyesno("Scans löschen", f"Möchtest du wirklich {_fmt_int(len(records))} Scan(s) samt "
                                                    "gespeicherten Bildern dauerhaft aus den Log-Dateien löschen?"):
            return
        self.status_label.configure(text=f"Lösche {_fmt_int(len(records))} Scans ...", text_color=TXT_MID)
        self._tasks.put(("delete", records))

    def _on_delete(self, result: tuple):
        removed, images = result
        self._all_filtered_selected = False
        self._detail_key = None
        self._detail_record = None
        self._request_refresh()
        messagebox.showinfo("Gelöscht", f"{_fmt_int(removed)} Scan(s) und {_fmt_int(images)} Bild(er) gelöscht.")

    def _export(self):
        records = self._selected_records() or list(self._filtered)
        if not records:
            messagebox.showinfo("Export", "Keine Einträge zum Exportieren vorhanden.")
            return
        path = filedialog.asksaveasfilename(title="Scan-Logs exportieren", defaultextension=".csv",
                                            filetypes=[("CSV Datei", "*.csv"), ("JSON Datei", "*.json")])
        if not path:
            return
        self.status_label.configure(text=f"Exportiere {_fmt_int(len(records))} Einträge ...", text_color=TXT_MID)
        self._tasks.put(("export", (records, path)))

    def _on_export(self, result: tuple):
        count, path = result
        messagebox.showinfo("Export erfolgreich", f"{_fmt_int(count)} Datensätze exportiert nach:\n{path}")

    # ------------------------------------------------------------------ #
    #  Detailansicht                                                       #
    # ------------------------------------------------------------------ #
    def _set_detail(self, key: str, text: str, color: str = TXT_DARK):
        self.detail_labels[key].configure(text=text, text_color=color)

    def _show_details(self, record: ScanRecord):
        self._detail_key = record.key
        self._detail_record = record
        self._detail_scan_id = record.scan_id
        self._detail_request += 1
        self._detail_loaded = False
        self._detail_image_path = None
        self._open_image_key = None
        if not self.detail_panel.winfo_ismapped():
            self.detail_panel.grid()
        labels = self._view.labels if self._view else {}
        when = datetime.fromtimestamp(record.epoch).strftime("%d.%m.%Y  %H:%M:%S") if record.epoch else "—"
        self._set_detail("Scan-ID", record.scan_id or "—")
        self._set_detail("Zeitstempel", when)
        self._set_detail("Kamera", labels.get(record.source, record.source))
        self._set_detail("Endergebnis", record.code or "Fehlgeschlagen", SUCCESS if record.success else DANGER)
        self._update_detail_horde()
        self._set_detail("Methode", record.method)
        self._set_detail("Konfidenz", _fmt_pct(record.confidence * 100))
        self._set_detail("Dauer", f"{_fmt_int(record.total_ms)} ms")
        self._set_detail("Flags", ", ".join(record.flags) or "Keine")
        for key in ("DMTX", "OCR", "YOLO Conf", "Trigger", "Kamera-Modell", "Belichtung/Gain", "Version"):
            self._set_detail(key, "…", TXT_LIGHT)
        self.image_container.grid_remove()
        scaling = ctk.ScalingTracker.get_widget_scaling(self)
        size = (int(DETAIL_IMAGE_SIZE[0] * scaling), int(DETAIL_IMAGE_SIZE[1] * scaling))
        threading.Thread(target=self._load_details, args=(self._detail_request, record, size), daemon=True).start()

    def _load_details(self, request: int, record: ScanRecord, size: tuple):
        """Hintergrund: vollständigen Datensatz und verkleinertes Bild laden."""
        data = LogStore.read_full(record)
        image = image_path = None
        relative = ((data or {}).get("image") or {}).get("path")
        if relative:
            for candidate in (os.path.join(os.path.dirname(record.path), relative),
                              os.path.join(_record_log_dir(record), relative)):
                if os.path.isfile(candidate):
                    image_path = candidate
                    break
        if image_path:
            image = _thumbnail(image_path, size)
        self._results.put(("detail", (request, data, image, image_path)))

    def _on_detail(self, payload: tuple):
        request, data, image, image_path = payload
        if request != self._detail_request:
            return
        data = data or {}
        dmtx = data.get("dmtx") or {}
        timing, meta = data.get("timing") or {}, data.get("meta") or {}
        yolo = (data.get("detection") or {}).get("yolo_conf")
        missing = "—" if data else "Datensatz nicht lesbar"
        self._set_detail("DMTX", dmtx.get("text") or ("Nicht lesbar" if data else missing))
        self._set_detail("OCR", _fmt_ocr(data) if data else missing)
        self._set_detail("YOLO Conf", _fmt_pct(float(yolo) * 100) if yolo else missing)
        if timing:
            self._set_detail("Dauer", _fmt_duration(timing))
        trigger, port = meta.get("trigger"), meta.get("port")
        self._set_detail("Trigger", f"{trigger or '—'}  (Port {port})" if port else (trigger or missing))
        model, serial = meta.get("camera_model"), meta.get("camera_serial")
        self._set_detail("Kamera-Modell", f"{model or '—'}\nS/N {serial}" if serial else (model or missing))
        exposure, gain = meta.get("exposure_us"), meta.get("gain")
        self._set_detail("Belichtung/Gain", f"Exp: {float(exposure) / 1000:.1f} ms  |  Gain: {float(gain):.2f}"
                         if exposure and gain is not None else missing)
        version = meta.get("app_version")
        auto_exposure = "  ·  Auto-Belichtung" if meta.get("auto_exposure") else ""
        self._set_detail("Version", f"v{version}{auto_exposure}" if version else missing)

        self._detail_image_path = image_path
        self._detail_loaded = True
        if image is None:
            self.image_container.grid_remove()
        else:
            scaling = ctk.ScalingTracker.get_widget_scaling(self)
            self._detail_image = ctk.CTkImage(light_image=image, dark_image=image,
                                              size=(int(image.width / scaling), int(image.height / scaling)))
            self.image_label.configure(image=self._detail_image)
            self.image_container.grid(row=1, column=0, padx=16, pady=4, sticky="ew")
        if self._open_image_key is not None and self._open_image_key == self._detail_key:
            self._open_detail_image()

    def _open_detail_image(self, _event=None):
        self._open_image_key = None
        if self._detail_image_path and os.path.isfile(self._detail_image_path):
            os.startfile(self._detail_image_path)
        elif self._view is not None and self._detail_record is not None \
                and not self._view.image_kept(self._detail_record):
            messagebox.showinfo("Bild gelöscht", self._expired_image_text(self._detail_record))
        else:
            messagebox.showinfo("Bild nicht gefunden", "Das gespeicherte Bild zu diesem Scan wurde nicht gefunden "
                                                      "(verschoben oder gelöscht).")

    def _expired_image_text(self, record: ScanRecord) -> str:
        days = self._view.retention_of(record.source) if self._view else DEFAULT_IMAGE_RETENTION_DAYS
        return (f"Das Bild zu diesem Scan wurde gelöscht, weil der Scan länger als {days} Tage her ist "
                f"(Aufbewahrungsdauer, einstellbar unter „Bilder löschen nach“).\n\nAlle anderen Daten des Scans "
                f"bleiben erhalten.")

    def _copy_scan_id(self, _event=None):
        if not self._detail_scan_id:
            return
        self.clipboard_clear()
        self.clipboard_append(self._detail_scan_id)
        self.copy_button.configure(text="✓", text_color=SUCCESS)
        if self._copy_reset_job is not None:
            self.after_cancel(self._copy_reset_job)
        self._copy_reset_job = self.after(1500, self._reset_copy_button)

    def _reset_copy_button(self):
        self._copy_reset_job = None
        self.copy_button.configure(text=COPY_ICON, text_color=ACCENT)

    # ------------------------------------------------------------------ #
    #  Fehlschläge einer Horde zuordnen                                    #
    # ------------------------------------------------------------------ #
    def _update_detail_horde(self):
        """Zeile „Horde“ in den Details, nur bei Fehlschlägen: zugeordnete Horde oder „Nicht zugeordnet“."""
        record, row = self._detail_record, self._detail_rows["Horde"]
        if record is None or record.success:
            row.pack_forget()
            return
        code = (self._view.assignments if self._view else {}).get(record.scan_id)
        self._set_detail("Horde", code or "Nicht zugeordnet", TXT_DARK if code else WARN)
        self.assign_button.configure(text="Ändern" if code else "Zuordnen")
        if not row.winfo_manager():
            row.pack(fill="x", pady=2, after=self._detail_rows["Endergebnis"])

    def _assign_horde(self):
        """Ausgewählte Fehlschläge (sonst den angezeigten) einer Horde zuordnen."""
        record, view = self._detail_record, self._view
        if record is None or view is None:
            return
        targets = [r for r in self._selected_records() if not r.success and r.scan_id]
        if not any(r is record for r in targets):
            targets = [record] if record.scan_id else []
        if not targets:
            messagebox.showinfo("Horde zuordnen",
                                "Dieser Scan hat keine Scan-ID und kann keiner Horde zugeordnet werden.")
            return

        current = {view.assignments.get(r.scan_id) for r in targets}
        initial = next(iter(current)) if len(current) == 1 and None not in current else ""

        first = datetime.fromtimestamp(min(r.epoch for r in targets))
        last = datetime.fromtimestamp(max(r.epoch for r in targets))
        when = f"{first:%d.%m.%Y %H:%M:%S}"
        if last != first:
            when += f" – {last:%H:%M:%S}" if last.date() == first.date() else f" – {last:%d.%m.%Y %H:%M:%S}"
        cameras = ", ".join(sorted({view.labels.get(r.source, r.source) for r in targets}))
        what = (f"Fehlschlag {targets[0].scan_id}" if len(targets) == 1
                else f"{_fmt_int(len(targets))} ausgewählte Fehlschläge (Bild: angezeigter Scan)")
        image_path = self._detail_image_path if self._detail_loaded else None  # Pfad schon für die Details gesucht
        image = None
        if image_path:
            scaling = ctk.ScalingTracker.get_widget_scaling(self)
            width, height = DIALOG_IMAGE_SIZE
            image = _thumbnail(image_path, (int(width * scaling), int(height * scaling)))
        dialog = HordeDialog(self, f"{what}\n{cameras}  ·  {when}", initial, current != {None}, image, image_path)
        self.wait_window(dialog)
        if dialog.result is not None:
            self._tasks.put(("assign", (targets, dialog.result or None)))

    def _on_assign(self, _result: tuple):
        self._request_refresh()


if __name__ == "__main__":
    app = LogAnalyzerApp()
    app.mainloop()
