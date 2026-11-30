# Copyright (c) 2026 Alexandros Kremidas
# Kamera_IP_setzen.bat: schreibt einer IDS-GigE-Kamera (gewaehlt ueber ihre MAC-Adresse) eine feste IP-Adresse
# ein (persistente IP, DHCP aus). Die Netzmaske kommt von der Netzwerkkarte dieses PCs, in deren Netz die IP liegt.
# -Probelauf zeigt nur den Befehl an, ohne die Kamera zu aendern.
param(
    [string]$Mac,
    [string]$Ip,
    [string]$Netzmaske,
    [switch]$Probelauf
)

$ErrorActionPreference = "Stop"

function Find-IpConfig {
    $default = Join-Path $env:ProgramFiles "IDS\ids_peak\program\ids_ipconfig.exe"
    if (Test-Path $default) { return $default }
    $idsDir = Join-Path $env:ProgramFiles "IDS"
    if (Test-Path $idsDir) {
        $found = Get-ChildItem $idsDir -Recurse -Filter "ids_ipconfig.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return $null
}

function ConvertTo-UInt32([System.Net.IPAddress]$address) {
    $bytes = $address.GetAddressBytes()
    [Array]::Reverse($bytes)
    return [BitConverter]::ToUInt32($bytes, 0)
}

function Test-Ipv4([string]$text) {
    $address = $null
    return $text -match '^\d{1,3}(\.\d{1,3}){3}$' -and [System.Net.IPAddress]::TryParse($text, [ref]$address)
}

function Get-LocalNetmask([string]$targetIp) {
    # Netzmaske der Netzwerkkarte, in deren Netz die neue Kamera-IP liegt (sonst $null)
    $target = ConvertTo-UInt32 ([System.Net.IPAddress]::Parse($targetIp))
    foreach ($entry in Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue) {
        if ($entry.IPAddress -like "127.*" -or $entry.PrefixLength -lt 8 -or $entry.PrefixLength -gt 30) { continue }
        $mask = [uint32](([uint64]1 -shl 32) - ([uint64]1 -shl (32 - $entry.PrefixLength)))
        $local = ConvertTo-UInt32 ([System.Net.IPAddress]::Parse($entry.IPAddress))
        if (($local -band $mask) -eq ($target -band $mask)) {
            if ($local -eq $target) {
                Write-Host "[WARNUNG] $targetIp ist die IP-Adresse dieses PCs ($($entry.InterfaceAlias))." -ForegroundColor Yellow
            }
            $bytes = [BitConverter]::GetBytes($mask)
            [Array]::Reverse($bytes)
            return @{ Mask = ([System.Net.IPAddress]::new($bytes)).ToString(); Adapter = $entry.InterfaceAlias }
        }
    }
    return $null
}

function Read-Value([string]$prompt, [string]$value, [scriptblock]$isValid, [string]$message) {
    while ($true) {
        if (-not $value) { $value = (Read-Host $prompt).Trim() }
        if (& $isValid $value) { return $value }
        Write-Host "[FEHLER] $message" -ForegroundColor Red
        $value = $null
    }
}

Write-Host "============================================================"
Write-Host " DataDetector - IDS-Kamera feste IP-Adresse einschreiben"
Write-Host " (c) 2026 Alexandros Kremidas"
Write-Host "============================================================"
Write-Host ""

$ipConfig = Find-IpConfig
if (-not $ipConfig) {
    Write-Host "[FEHLER] ids_ipconfig.exe nicht gefunden. Bitte zuerst IDS peak installieren" -ForegroundColor Red
    Write-Host "         (Setup im Ordner Zusatzsoftware dieses Programms)."
    exit 1
}

Write-Host "Netzwerkkarten dieses PCs (Typ I) und gefundene IDS-Kameras mit MAC- und aktueller IP-Adresse:"
& $ipConfig --list-all
Write-Host ""

$Mac = Read-Value "MAC-Adresse der Kamera (z.B. 00:1b:a2:xx:xx:xx)" $Mac `
    { param($v) $v -match '^([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}$' } `
    "Ungueltige MAC-Adresse - Format: sechs Hex-Paare, getrennt mit : oder -"
$Mac = $Mac.Replace("-", ":").ToLower()

$Ip = Read-Value "Neue IP-Adresse der Kamera" $Ip { param($v) Test-Ipv4 $v } "Ungueltige IP-Adresse"

if (-not $Netzmaske) {
    $detected = Get-LocalNetmask $Ip
    if ($detected) {
        Write-Host "Netzmaske von Netzwerkkarte '$($detected.Adapter)': $($detected.Mask)"
        $answer = (Read-Host "Enter = uebernehmen, sonst andere Netzmaske eingeben").Trim()
        $Netzmaske = if ($answer) { $answer } else { $detected.Mask }
    } else {
        Write-Host "[HINWEIS] Keine Netzwerkkarte dieses PCs liegt im Netz von $Ip." -ForegroundColor Yellow
    }
}
$Netzmaske = Read-Value "Netzmaske" $Netzmaske { param($v) Test-Ipv4 $v } "Ungueltige Netzmaske"

$arguments = @("--device-by-mac", $Mac, "--persistent-settings", "--ip", $Ip, "--netmask", $Netzmaske,
               "--enable-persistent-ip", "--disable-dhcp")
Write-Host ""
Write-Host "Kamera $Mac bekommt fest: IP $Ip, Netzmaske $Netzmaske (DHCP aus)"
Write-Host "Befehl: `"$ipConfig`" $($arguments -join ' ')"
if ($Probelauf) {
    Write-Host "[PROBELAUF] Kamera wurde nicht geaendert."
    exit 0
}
$confirm = (Read-Host "Jetzt in die Kamera schreiben? (J/N)").Trim()
if ($confirm -notmatch '^[JjYy]') {
    Write-Host "Abgebrochen - Kamera wurde nicht geaendert."
    exit 1
}

& $ipConfig @arguments
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FEHLER] ids_ipconfig meldet Fehler $LASTEXITCODE - siehe Ausgabe oben." -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host ""
Write-Host "[OK] Feste IP-Adresse eingeschrieben. Kamera kurz vom Strom trennen (oder neu starten)," -ForegroundColor Green
Write-Host "     damit sie die neue Adresse verwendet. Hat sich die IP einer im DataMatrixReader"
Write-Host "     verwendeten Kamera geaendert: camera_ip in config.json anpassen."
exit 0
