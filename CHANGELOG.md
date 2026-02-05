# Changelog

All notable changes to this project will be documented in this file.

## [1.2.0] - 2026-02-05

### Added

- 🌐 **Gradio Web Interface** (`web_app.py`)
  - Single video upscaling tab
  - Batch processing tab
  - Output files browser
- 🚀 **ONNX Runtime Support** (`onnx_upscaler.py`)
  - Works with Python 3.13+
  - Fallback when Real-ESRGAN unavailable
  - Downloads models from Hugging Face
- 📜 **Launcher Scripts**
  - `start_web.bat` for Windows
  - `start_web.ps1` for PowerShell

### Fixed

- Import path errors in source files
- Python 3.13 compatibility issues
- Optional PyTorch dependency handling

### Changed

- Made torch import optional in `frame_processor.py`
- Updated model download URLs

## [1.1.0] - Previous

### Added

- Batch processing for multiple videos
- JSON report generation
- Multiple input modes (directory, list file, multiple files)

## [1.0.0] - Initial

### Added

- Single video upscaling
- Real-ESRGAN support
- Audio preservation
- GPU acceleration
