# Copyright (c) 2026 Alexandros Kremidas
"""Zentrale Konfiguration des Scanners: Feature-Schalter, Code-Format und Pfade."""

import os
import re
import sys

# --- Feature-Schalter (zur Laufzeit über scanner.config.<NAME> änderbar) ---

# PACC-Char-Classifier: überkonfident und meist falsch (Benchmark 57/172) → erst nach Neutraining wieder aktivieren.
USE_PACC = False

# Gitter-Rekonstruktion gegen Referenzgitter: im Benchmark ohne Treffer, verursacht aber bis zu Minuten Rechenzeit.
USE_GRID_RECONSTRUCTION = False

# Modul-Decoder (dmx_module_reader) für gesprenkelte, gescherte oder unscharfe Codes nach dem zxing-Schnellpfad.
USE_MODULE_READER = True

# Annahme eines Modul-Decoder-Ergebnisses ohne Reed-Solomon-Bestätigung (Korrelation mit dem Codebuch).
# Kalibrierung: echte schwere Codes NCC ≥ 0.72 / Marge ≥ 0.24; Zufallsdaten mit perfektem Rahmen passieren
# 0.70/0.20 mit 4e-6 (1 Mio. Muster), fremde 10x10-Codes mit Horden-Präfix 0 von 200.000.
SOFT_MIN_NCC = 0.70
SOFT_MIN_MARGIN = 0.20
SOFT_MIN_FRAME_T = 3.0

# Unscharfe Symbole unter den Soft-Schwellen: Codebuch mit Unschärfemodell nennt Kandidaten, die Klarschrift
# (EasyOCR-Erkenner bewertet nur diese Kandidaten) muss den besten bestätigen. Ergebnis als Modulabgleich, als
# Verifiziert nur, wenn die freie Lesung der Klarschriftzeile genau dieser Code ist.
USE_TEXT_CONFIRMATION = True

# Zeitbudget eines Scans: schnelle DMX-Stufen laufen immer, danach starten optionale Stufen
# (Gesamtbild-Fallback, Gamma-OCR) nur noch, solange Budget übrig ist. Die OCR-Gegenprobe läuft immer.
SCAN_TIME_BUDGET_S = 3.0

# --- Horden-Code-Format: [A|B|P|W] + 3 Ziffern ---
ALLOWED_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
REQUIRED_LENGTH = 4
VALID_PREFIXES = frozenset("ABPW")
HORDEN_PATTERN = re.compile(r"^[ABPW][0-9]{3}$")

# --- Pfade ---
# Projektordner (Elternordner des Pakets); enthält models/ mit den ONNX-Modellen.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Anwendungsordner für Laufzeitdaten (EasyOCR-Modelle); bei PyInstaller der EXE-Ordner.
APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else PROJECT_DIR
