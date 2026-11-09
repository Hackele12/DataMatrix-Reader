@echo off
:: Copyright (c) 2026 Alexandros Kremidas
:: Schreibt einer IDS-Kamera eine feste IP-Adresse ein: nur MAC-Adresse und neue IP angeben.
:: Optional: Kamera_IP_setzen.bat -Mac 00:1b:a2:xx:xx:xx -Ip <IP> [-Netzmaske <Maske>] [-Probelauf]
title DataDetector - Kamera-IP setzen
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kamera_ip_setzen.ps1" %*
echo.
pause
