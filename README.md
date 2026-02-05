# 🎬 Video Upscaler AI

AI-powered video upscaling using Real-ESRGAN neural network. Supports both CLI and Web Interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)

## ✨ Features

- 🚀 **AI Super Resolution** - Real-ESRGAN neural network for high-quality upscaling
- 🌐 **Web Interface** - User-friendly Gradio UI
- 📁 **Batch Processing** - Process multiple videos at once
- 🎵 **Audio Preservation** - Keep original audio track
- 🖥️ **CPU Support** - Works without GPU (NVIDIA optional)
- 📊 **Progress Tracking** - Real-time progress bar

## 🖼️ Screenshots

| Web Interface                       | CLI Output                     |
| ----------------------------------- | ------------------------------ |
| Single video upscaling with preview | Batch processing with progress |

## 📦 Installation

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/video_upscaler.git
cd video_upscaler
```

### 2. Install Dependencies

**Option A - Standard (GPU with CUDA):**

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Option B - CPU Only (No GPU):**

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnxruntime
```

### 3. Install FFmpeg

- **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **Linux:** `sudo apt install ffmpeg`
- **macOS:** `brew install ffmpeg`

## 🚀 Quick Start

### Web Interface (Recommended)

**Windows:**

```batch
start_web.bat
```

**PowerShell/Linux/macOS:**

```bash
python web_app.py
```

Then open: **http://localhost:7860**

### Command Line

```bash
# Single video (4x upscale)
python main.py video.mp4 -s 4

# 2x upscale (faster)
python main.py video.mp4 -s 2

# Anime video
python main.py anime.mp4 -m RealESRGAN_x4plus_anime_6B

# CPU mode (no GPU)
python main.py video.mp4 --no-gpu
```

## 📁 Batch Processing

```bash
# Process entire folder
python main.py --batch-dir ./videos/

# Process folder recursively
python main.py --batch-dir ./videos/ --recursive

# Process from list file
python main.py --batch-list videos.txt

# Process multiple files
python main.py --batch-files video1.mp4 video2.mp4 video3.mp4
```

## ⚙️ Options

| Option         | Description                | Default           |
| -------------- | -------------------------- | ----------------- |
| `-s, --scale`  | Upscale factor (2 or 4)    | 4                 |
| `-m, --model`  | AI model to use            | RealESRGAN_x4plus |
| `-o, --output` | Output file path           | Auto-generated    |
| `--no-gpu`     | Disable GPU, use CPU       | False             |
| `--no-audio`   | Remove audio from output   | False             |
| `--recursive`  | Process subdirectories     | False             |
| `--output-dir` | Output directory for batch | ./output/         |

## 🤖 Available Models

| Model                        | Best For               | Scale |
| ---------------------------- | ---------------------- | ----- |
| `RealESRGAN_x4plus`          | General videos, photos | 4x    |
| `RealESRGAN_x2plus`          | Fast processing        | 2x    |
| `RealESRGAN_x4plus_anime_6B` | Anime, cartoons        | 4x    |

## 📂 Project Structure

```
video_upscaler/
├── main.py              # CLI entry point
├── web_app.py           # Gradio web interface
├── config.py            # Configuration
├── start_web.bat        # Windows launcher
├── start_web.ps1        # PowerShell launcher
├── requirements.txt     # Dependencies
├── src/
│   ├── upscaler.py      # Main upscaling engine
│   ├── video_handler.py # Video I/O
│   ├── frame_processor.py # Frame processing
│   ├── audio_handler.py # Audio extraction/merging
│   ├── batch_processor.py # Batch processing
│   └── onnx_upscaler.py # ONNX-based upscaler (fallback)
├── models/              # Downloaded AI models
├── output/              # Upscaled videos
└── tests/               # Unit tests
```

## 🔧 API Usage

### Single Video

```python
from src.upscaler import VideoUpscaler

upscaler = VideoUpscaler(
    input_path='input.mp4',
    output_path='output.mp4',
    scale=4,
    model_name='RealESRGAN_x4plus',
    use_gpu=True
)
upscaler.upscale()
```

### Batch Processing

```python
from src.batch_processor import BatchProcessor

batch = BatchProcessor(scale=4, model_name='RealESRGAN_x4plus')
batch.add_directory('./videos/', recursive=True)
report = batch.process_all()
print(f"Completed: {report['summary']['completed']}")
```

## 🧪 Testing

```bash
# Run all tests
python run_tests.py

# Run with coverage
python run_tests.py --coverage

# Run specific test
python run_tests.py --file test_video_handler.py
```

## 💡 Tips

1. **GPU Memory** - Use 2x scale if running out of memory
2. **Speed** - GPU is 10-50x faster than CPU
3. **Quality** - Use anime model for cartoon content
4. **Audio** - FFmpeg required for audio preservation

## ❓ Troubleshooting

### CUDA Out of Memory

- Use `--no-gpu` flag or smaller scale factor

### FFmpeg Not Found

- Install FFmpeg and add to PATH

### Model Download Failed

- Check internet connection
- Manually download from [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases)

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang
- [Gradio](https://gradio.app/) for web interface
- [ONNX Runtime](https://onnxruntime.ai/) for CPU inference
