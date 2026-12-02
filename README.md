# God's Eye | Sentinel AI 👁️

A real-time facial recognition and security surveillance system built with Python, OpenCV, InsightFace (ONNX Runtime / CUDA) and Flask.

## Features
* **Real-Time Detection:** Capture, recording and inference run in background workers, independent of any browser tab.
* **GPU Accelerated:** ONNX Runtime + NVIDIA CUDA. The startup log states which provider is really active and warns loudly on CPU fallback.
* **Camera On/Off:** Per-camera switch in the Live Feed (pausing releases the device and finalizes the recording).
* **Smart Dashboard:** Responsive web UI, fully offline (no CDN assets).
* **Footage Analyzer:** Upload a video; it is scanned as a background job with progress and cancel.
* **Forensic Timeline:** Sightings are logged per person and camera with a configurable cooldown.

## Installation
1. Clone the repository.
2. `pip install -r requirements.txt`
3. Install NVIDIA CUDA 12.x and cuDNN 9.x for GPU acceleration.
   **Install only `onnxruntime-gpu`**: the CPU `onnxruntime` wheel next to it shadows the CUDA provider.
4. Run: `python main.py` (server on http://127.0.0.1:5000) or `python main.py --desktop` (native window).

Press Ctrl+C to stop: workers are joined so recordings are always finalized.

## Configuration
Environment variables (all optional): `GODSEYE_CAMERAS=0,1,2`, `GODSEYE_PORT`, `GODSEYE_HOST`, `GODSEYE_THREADS`,
`GODSEYE_THRESHOLD`, `GODSEYE_DETECT_FPS`, `GODSEYE_COOLDOWN`, `GODSEYE_SEGMENT_SECONDS`,
`GODSEYE_MAX_RECORDINGS_GB`, `GODSEYE_MAX_SNAPSHOTS`, `GODSEYE_CAM_BACKEND` (auto|dshow|msmf), `GODSEYE_MODEL`, `GODSEYE_DET_SIZE`.
