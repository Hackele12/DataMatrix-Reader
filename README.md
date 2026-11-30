# DataDetector: Headless Industrial 2D DataMatrix & OCR Scanning Pipeline

DataDetector is a high-availability, hybrid multi-modal scanning application designed for 24/7 industrial production environments. By combining state-of-the-art Deep Learning object detection (YOLO) with concurrent dual-channel barcode and optical character recognition (OCR) validation, DataDetector achieves close-to-zero false-positive rates even on damaged, dirty, or occluded physical tags.

The DataMatrixReader desktop app communicates with industrial PLC (SPS) controllers or network gateways (such as Moxa NPort) via one raw TCP socket connection per camera.

---

## Key Features

- **TCP/IP Interface per Camera**: While a camera's stream runs, its tab listens on its own port (Front: `9500`, Back: `9501`, …) for trigger signals (`+`), runs the detection and scan pipeline, and responds with `STX <code> CR LF EOT` (`\x02<code>\r\n\x04`).
- **Object Detection Pre-localization (YOLOv10)**: Fast bounding box localization of label tags to extract the exact Region of Interest (ROI) with safety padding. If YOLO finds only the plain text, the DataMatrix box is derived from it: the code sits directly above the text, square, about 1.23 text widths wide (measured on 1,236 benchmark images); a wide search area around the text remains as second search box.
- **Multi-Modal Dual-Validation**:
  - **DataMatrix (2D) Decoder**: Direct decoding via `zxing-cpp` (incl. dot-peen preprocessing).
  - **Module Reader** (`scanner/dmx_module_reader.py`) for codes that `zxing-cpp` cannot read (speckled laser marks, sheared or motion-blurred symbols): homography fit on the fixed frame (L-finder, timing pattern, quiet zone), module sampling on a speckle-robust feature image, Reed-Solomon decoding with erasures and correlation against all 4,000 valid codes. The fit starts from dark blobs in the YOLO box; if none of them hits the symbol (e.g. frontal camera, where the plain text directly below merges with the code into one blob), the YOLO box itself without its trained margin is the start quad. Results confirmed by Reed-Solomon count as *Verifiziert*; codebook-only results (*Modulabgleich*) must pass calibrated thresholds (`SOFT_*` in `scanner/config.py`). Blurry symbols below these thresholds are matched against a blur-aware codebook (templates smoothed like the symbol); a strongly defocused symbol with a weaker frame or correlation only qualifies if its best candidate leads all competitors clearly, and then the plain text must rule out every competitor on its own. The best candidate is only accepted if the plain text under the code confirms it: the EasyOCR recognizer scores the codebook candidates on the rectified text line (constrained OCR via CTC likelihood) and must clearly rule out every close competitor (`USE_TEXT_CONFIRMATION`). If the recognizer's free reading of the line is exactly that code, the result counts as *Verifiziert* (two independent sources, like "Modulabgleich + OCR übereinstimmend"), otherwise as *Modulabgleich*.
  - **OCR (Optical Character Recognition)**: High-precision text reading using local EasyOCR models; when the module reader found the symbol, the text crop is rectified from the symbol geometry.
- **Time Budget**: Fast DataMatrix stages always run; slower fallbacks (OCR, full-frame scan, gamma OCR) only within `SCAN_TIME_BUDGET_S` (default 3 s, overridable via `scan_time_budget_s` in `config.json`). A scan still running `SCAN_TIMEOUT_S` after the trigger (default 5 s, `scan_timeout_s`) is aborted, answered with `ERROR` and logged as *Timeout* with its image.
- **Multi-Frame Reading in the Field**: If the first camera frame yields no Reed-Solomon-verified code, up to `scan_extra_frames` further frames are evaluated; a *Modulabgleich* result is confirmed by a second frame, conflicting frames yield no code (`soft_require_confirmation` makes confirmation mandatory).
- **Mathematical Matrix Reconstruction**:
  - Homography correction using perspective warping.
  - Cell sampling of the $10\times 10$ DataMatrix grid.
  - Galois Field $GF(256)$ arithmetic and Reed-Solomon Error Correction parity checking.
  - Template matching based on Hamming-distance voting against a preset list of valid codes.
- **Active Learning Loop**: Automatic collection and labeling (in YOLO format) of edge-case frames during runtime to continuously train and improve the detection model.
- **Industrial-Grade Reliability**: A watchdog without console window restarts the DataMatrixReader after a crash (and shows a notice if it keeps crashing right after its start), the start window can register the DataMatrixReader in the Windows autostart, streams that were running start again and wait for their camera without a retry limit (also after a connection loss, including a lost control connection while images still arrive, IDS: *Remote device is detached!*), exposure and gain errors are logged once (then a summary every 10 minutes at most) instead of with every frame so that they cannot overwrite `app_debug.log`, `config.json` is written atomically, and Win32 error mode overrides suppress blocking system dialogs.

---

## Repository Structure

- `launcher.py` & `Start_DataDetector.bat`: Start window for DataMatrixReader, Benchmark and Log Analyzer; all programs run without a console window (output in `vision_app.log`, `benchmark_gui.log` and `log_analyzer_app.log`), the DataMatrixReader under a crash watchdog. The switch *Beim Windows-Start automatisch starten* adds the DataMatrixReader with watchdog to the Windows autostart of the current user (via `pythonw.exe`, so no console window opens). `setup.bat` creates the shortcut `DataDetector` with the program icon (`assets/DataDetector.ico`) for the folder it runs in; shortcuts store absolute paths and are therefore not part of the release package.
- `vision_app.py`: DataMatrixReader, one tab per camera with live view, scan and its own TCP port while the stream runs. Closing the window asks for a password so that nobody closes it by accident.
- `config.json`: `plants_dir` (default `U:\WET-APS`, one subfolder per plant) and `plant` (such as `APS4`; every plant has its own PC, selectable at the top right of the DataMatrixReader from the subfolders of `plants_dir`) plus one entry per camera in `cameras` (`id`, `name` such as `Front`/`Back`, `camera_ip`, `port`, selected camera, exposure settings, switches). Scan logs and images go to `<plants_dir>\<plant>\DataMatrixReader`, one subfolder per camera such as `cam1/`. Cameras are shown as *Kamera APS4-Front*. On start, the DataMatrixReader converts files of older versions (global camera settings, logs directly in the log folder, default names *Kamera 1/2* → *Front/Back*, the former `log_dir`); the previous config is kept as `config_backup.json`.
- `scanner/`: Core scan pipeline (DataMatrix decoding, OCR, fusion). Entry points `scanner.scan_2class()` and `scanner.scan()`; feature switches in `scanner/config.py`.
- `yolo_detector.py`: YOLO model selection and conversion of detections for the scanner.
- `scan_logger.py` & `log_analyzer_app.py`: Structured scan logging (JSONL, one subfolder per camera; scan IDs such as `SCN-20261006-001413-APS4-Front-0001` with a per-camera number that starts at `0001` every day; duration per stage such as YOLO, zxing, module reader and OCR, measured via `scanner/timing.py`) and log analysis GUI (any log folder can be selected; further folders, e.g. from other drives, are added with *Weiteren Log-Ordner auswählen* and shown together, each as its own top level in the sidebar; the list under the button shows every loaded folder (⚠ = not reachable) with a *−* button that removes it from the view, its files stay untouched; a folder inside a loaded one is refused, a folder containing loaded ones replaces them after a question; the folders are stored as `{"log_dirs": [...]}` in `log_analyzer_settings.json` and opened again at the next start; the plants folder such as `U:\WET-APS` lists every plant in the sidebar: the arrow opens or closes a plant's cameras, a click on the plant shows all its cameras, a click on a camera only that one, *Alle Anlagen* shows all plants together; the selected plant's logs are read first, the other plants follow in steps of at most one second; switching to another plant or period shows the logs read so far at once and stops reading for the previous selection; a folder further up such as `U:\` works as well: the analyzer searches it level by level, up to five levels deep and for at most 20 s, for plants folders (folders with plants that contain `DataMatrixReader`; hidden, `~snapshot`, recycle bin and `images` folders are skipped), shows each one as an extra level such as *WET-APS* or *Fab1 › WET-APS* (the arrow opens or closes its plants, a click shows all of them), stops at the first level with plants and searches again every two minutes, while new plants in a known plants folder appear at once; selecting a single plant folder such as `U:\WET-APS\APS4` shows that plant; double-click opens a scan's image or a camera's folder; the tab *Tray Statistics* lists the scans per horde, verified / unverified / failed, for the selected period and camera; failed scans contain no code and count for a horde once they are assigned to it in the Log-Explorer, stored in `horde_assignments.json` in the log folder; *Bilder löschen nach* in the sidebar sets how long scan images are kept, 30 / 50 / 75 / 100 days, default 100, stored per plant in `image_retention.json` in the log folder: images of older scans are deleted after a confirmation right away and by the DataMatrixReader every hour, all other scan data stays in the logs).
- `benchmark_gui.py`: Benchmark and ground-truth tool in the same light design as the other apps (image gallery, zoomable ground-truth editor, cancellable runs, results table with CSV export, comparison with earlier runs from `benchmark_reports/`). Headless: `benchmark_gui.py --headless [--fail-on-regression]` writes a report, compares it with the previous one and can fail on regressions. The field test set runs with `--images field_data --gt ground_truth_field.json`.
- `train_v2.py` & `Start_Training.bat`: Training of the 2-class YOLOv10 model (`dataset_v2/`, prepared by `prepare_dataset_v2.py`, which labels images from the exact code corners found by `zxing-cpp` or the module reader and skips images without a code).
- `train_char_classifier.py`, `train_pacc_real.py`, `train_unet_binarizer.py`, `export_*_onnx.py`, `models/`: Training and ONNX export of the optional PACC model (switch `USE_PACC`) and of the MicroUNet binarizer, which the scanner currently does not use.
- `generate_datamatrix.py` & `batch_generate_datamatrix.py`: Reference images in `generated_codes/` (training data of the MicroUNet binarizer).
- `create_v30_release.py` & `setup.bat`: Offline release package and installation. The package contains a `config.json` with empty fields to fill in for each plant instead of the config of the build PC: `plants_dir` (empty = `U:\WET-APS`), `plant` and per camera `name`, `camera_ip` and `port` (empty = Front/Back, 9500/9501; without `camera_ip` the cameras are only found by broadcast in the PC's own network). As long as `plant` is empty, the DataMatrixReader shows *wählen …* at the top right and starts no stream, and the Log Analyzer opens the plants folder. The package also contains the folder `Zusatzsoftware` with the IDS peak setup and Sysinternals Autologon for new plant PCs (both taken from the installer ZIPs in the project folder, not part of the repository).
- `Kamera_IP_setzen.bat` (`kamera_ip_setzen.ps1`): Writes a fixed IP address into an IDS GigE camera with `ids_ipconfig` (persistent IP, DHCP off); the found cameras are listed with MAC and current IP address (`ids_ipconfig --list-all`), only the camera's MAC address and the new IP are entered, the netmask is taken from the PC's network adapter in the same subnet. `-Probelauf` only shows the command.

---

## Installation & Running

**Windows prerequisite:** A freshly installed Windows lacks the [Microsoft Visual C++ v14 Redistributable (x64)](https://aka.ms/vc14/vc_redist.x64.exe) that PyTorch, OpenCV, ONNX Runtime and other native libraries load. `setup.bat` checks for it before installing anything and shows the download link if it is missing; install it and run `setup.bat` again, the virtual environment does not need to be recreated. Without it, the library check fails with `WinError 126` or `Could not find module ... .dll`.

1. **Virtual Environment Setup**:
   Create a local virtual environment and install the required dependencies (OpenCV, PyTorch, EasyOCR, Ultralytics YOLOv10, zxing-cpp):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Start the Programs**:
   Open the start window and choose DataMatrixReader, Benchmark or Log Analyzer (after `setup.bat` also via the shortcut `DataDetector`):
   ```cmd
   Start_DataDetector.bat
   ```
   In the DataMatrixReader, select a camera per tab and press *Start Stream*; this also opens the tab's TCP port.
3. **Simulate a Scan Trigger**:
   Send `+` to the camera port (e.g. `9500`) with any TCP client; the server answers with the decoded code or `ERROR`.

---

## License

Copyright © 2026 Alexandros Kremidas

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. 

Since this project links and depends on software licensed under the AGPL-3.0 (such as the Ultralytics YOLO packages), it is distributed publicly and open-source under the AGPL-3.0 terms to ensure compliance. You are free to copy, modify, and distribute this software, provided that any modified versions run as network services make their source code available to the network users.
