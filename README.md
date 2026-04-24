# God's Eye | Sentinel AI 👁️

A real-time, GPU-accelerated facial recognition and security surveillance system built with Python, OpenCV, and Flask. 

## Features
* **Real-Time Detection:** Processes live video feeds to detect and identify targets instantly.
* **GPU Accelerated:** Optimized with ONNX Runtime and NVIDIA CUDA for zero-latency streaming on RTX hardware.
* **Smart Dashboard:** A beautiful, responsive web UI built with HTML/CSS and Flask.
* **Footage Analyzer:** Upload offline video files to scan them for known targets.
* **Forensic Timeline:** Automatically logs when and where a target was spotted.

## Installation
1. Clone the repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Make sure you have the NVIDIA CUDA Toolkit 12.x and cuDNN 9.x installed for GPU acceleration.
4. Run the system: `python main.py`