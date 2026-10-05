@echo off
:: Copyright (c) 2026 Alexandros Kremidas
title DataDetector - KI Training (YOLOv10)
cd /d "%~dp0"

echo ============================================================
echo  Starte Training der YOLOv10-KI...
echo ============================================================
echo.

:: Virtuelle Umgebung aktivieren
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

python train_v2.py %*

echo.
echo Training abgeschlossen!
pause
