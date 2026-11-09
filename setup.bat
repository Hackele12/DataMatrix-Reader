@echo off
:: Copyright (c) 2026 Alexandros Kremidas
setlocal EnableExtensions
title DataDetector v30 - Setup
cd /d "%~dp0"
set "PYTHONUTF8=1"

echo ============================================================
echo  DataDetector v30 - Einrichtung
echo  (c) 2026 Alexandros Kremidas
echo ============================================================
echo.

if not exist "scanner\__init__.py" (
    echo [FEHLER] Programmdateien nicht gefunden.
    echo Bitte die ZIP-Datei zuerst vollstaendig entpacken ^(Rechtsklick - Alle extrahieren^)
    echo und setup.bat im entpackten Ordner starten.
    echo.
    pause
    exit /b 1
)

set "CUR_DIR=%CD%\"
if /i not "%CUR_DIR:\AppData\Local\Temp\=%"=="%CUR_DIR%" (
    echo [HINWEIS] Der Ordner liegt in einem temporaeren Verzeichnis.
    echo           Empfehlung: nach z.B. C:\DataDetector verschieben und setup.bat dort starten.
    echo.
)

:: Python-Laufzeit: mitgelieferte Version bevorzugen (die Offline-Pakete sind fuer Python 3.14 gebaut)
set "BASE_PY="
if exist "python_runtime\python.exe" set "BASE_PY=python_runtime\python.exe"
if not defined BASE_PY py -3.14 -c "import sys" >nul 2>&1 && set "BASE_PY=py -3.14"
if not defined BASE_PY python -c "import sys; sys.exit(sys.version_info[:2] != (3, 14))" >nul 2>&1 && set "BASE_PY=python"
if not defined BASE_PY (
    echo [FEHLER] Keine Python-Laufzeit gefunden.
    echo Der Ordner "python_runtime" fehlt - bitte die ZIP-Datei vollstaendig entpacken.
    echo.
    pause
    exit /b 1
)
echo [INFO] Python-Laufzeit: %BASE_PY%

:: Microsoft Visual C++ v14 Laufzeitbibliothek x64 fuer PyTorch, OpenCV, ONNX Runtime u.a.,
:: auf frisch installierten PCs nicht vorhanden
set "VC14_URL=https://aka.ms/vc14/vc_redist.x64.exe"
set "SYS_DIR=%SystemRoot%\System32"
:: Eine 32-Bit-cmd.exe sieht unter System32 nur die 32-Bit-DLLs, die 64-Bit-DLLs liegen fuer sie unter Sysnative
if exist "%SystemRoot%\Sysnative\kernel32.dll" set "SYS_DIR=%SystemRoot%\Sysnative"
set "VC14_MISSING="
for %%D in (msvcp140 msvcp140_1 msvcp140_atomic_wait vcruntime140 vcruntime140_1) do if not exist "%SYS_DIR%\%%D.dll" set "VC14_MISSING=1"
if defined VC14_MISSING (
    echo [FEHLER] Auf diesem PC fehlt die Microsoft Visual C++ Laufzeitbibliothek v14 ^(x64^).
    echo Bitte herunterladen, installieren und setup.bat danach erneut starten:
    echo   %VC14_URL%
    echo.
    pause
    exit /b 1
)

:: 1. Virtuelle Umgebung (defekte oder falsche Version, z.B. nach Verschieben des Ordners, wird neu erstellt)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 14))" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] Vorhandene .venv ist nicht lauffaehig - wird neu erstellt.
        rmdir /s /q ".venv"
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Erstelle virtuelle Umgebung .venv ...
    %BASE_PY% -m venv .venv
    if errorlevel 1 (
        echo [FEHLER] Virtuelle Umgebung konnte nicht erstellt werden.
        echo.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtuelle Umgebung .venv ist vorhanden.
)
set "VENV_PY=.venv\Scripts\python.exe"

:: 2. Bibliotheken installieren
set "OFFLINE=0"
if exist "requirements_lock.txt" if exist "packages\" set "OFFLINE=1"
if "%OFFLINE%"=="1" (
    echo [2/4] Installiere Bibliotheken offline aus "packages" - das dauert einige Minuten ...
    "%VENV_PY%" -m pip install --no-index --find-links packages -r requirements_lock.txt --disable-pip-version-check --no-warn-script-location
) else (
    echo [2/4] Kein Offline-Paketordner gefunden - installiere online aus dem Internet ...
    "%VENV_PY%" -m pip install -r requirements.txt --disable-pip-version-check --no-warn-script-location
)
if errorlevel 1 (
    echo.
    echo [FEHLER] Installation der Bibliotheken fehlgeschlagen.
    echo TIPP bei Pfadlaengen-Fehler - WinError 206: Ordner in ein kurzes Verzeichnis
    echo wie C:\DataDetector verschieben und setup.bat erneut starten.
    echo.
    pause
    exit /b 1
)

:: opencv-python und opencv-python-headless liefern beide "cv2" - die Vollversion zuletzt installieren
set "OPENCV_PIN="
if "%OFFLINE%"=="1" for /f "usebackq delims=" %%L in (`findstr /b /i /c:"opencv-python==" requirements_lock.txt`) do set "OPENCV_PIN=%%L"
if defined OPENCV_PIN (
    "%VENV_PY%" -m pip install --no-index --find-links packages --force-reinstall --no-deps "%OPENCV_PIN%" --disable-pip-version-check -q
    if errorlevel 1 (
        echo [FEHLER] OpenCV konnte nicht installiert werden.
        echo.
        pause
        exit /b 1
    )
)

:: 3. Pruefung
echo [3/4] Pruefe Installation ...
"%VENV_PY%" -c "import cv2, numpy, torch, ultralytics, easyocr, zxingcpp, onnxruntime, customtkinter, tkinter; import scanner; print('      OpenCV', cv2.__version__, '/ Torch', torch.__version__, '/ Ultralytics', ultralytics.__version__)"
if errorlevel 1 (
    echo [FEHLER] Pruefung der Bibliotheken fehlgeschlagen - siehe Meldung oben.
    echo Bei einer fehlenden DLL ^(WinError 126 oder "Could not find module"^) die aktuelle
    echo Microsoft Visual C++ Laufzeitbibliothek v14 ^(x64^) installieren und setup.bat erneut starten:
    echo   %VC14_URL%
    echo.
    pause
    exit /b 1
)
"%VENV_PY%" -c "from ids_peak import ids_peak; from ids_peak_ipl import ids_peak_ipl" >nul 2>&1
if errorlevel 1 (
    echo [HINWEIS] IDS-Kamerabibliothek nicht ladbar. Fuer den Kamerabetrieb muss die
    echo           Software "IDS peak" auf diesem PC installiert sein
    echo           ^(Setup im Ordner Zusatzsoftware\IDS_peak^).
)

:: Verknuepfung mit Programmsymbol fuer genau diesen Ordner (eine .lnk enthaelt absolute Pfade)
set "DD_DIR=%~dp0"
powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $d = $env:DD_DIR; $s = (New-Object -ComObject WScript.Shell).CreateShortcut($d + 'DataDetector.lnk'); $s.TargetPath = $d + 'Start_DataDetector.bat'; $s.WorkingDirectory = $d; $s.IconLocation = $d + 'assets\DataDetector.ico,0'; $s.Description = 'DataDetector starten'; $s.Save()" >nul 2>&1
if errorlevel 1 (
    echo [HINWEIS] Verknuepfung DataDetector konnte nicht erstellt werden.
    set "START_WITH=Start_DataDetector.bat"
) else (
    set "START_WITH=der Verknuepfung DataDetector im Programmordner"
)

echo.
echo [4/4] Setup erfolgreich abgeschlossen.
echo.
echo Programm starten mit %START_WITH%
echo   Startfenster fuer DataMatrixReader, Benchmark und Log Analyzer
echo.
echo Weitere Werkzeuge:
echo   Kamera_IP_setzen.bat         feste IP-Adresse einer IDS-Kamera einschreiben ^(MAC + IP^)
echo   Zusatzsoftware\IDS_peak      Setup der Kamera-Software IDS peak
echo   Zusatzsoftware\AutoLogon     automatische Windows-Anmeldung ^(Autologon64.exe^)
echo.
pause

