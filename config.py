"""Configuration for Video Upscaler"""
import os
from pathlib import Path

# Project Directories
BASE_DIR = Path(__file__).parent.absolute()
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp"
OUTPUT_DIR = BASE_DIR / "output"

# Create directories if not exist
for dir_path in [MODELS_DIR, TEMP_DIR, OUTPUT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model URLs
MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x4plus_anime_6B": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}

# Default Settings
DEFAULT_SCALE = 4
DEFAULT_MODEL = "RealESRGAN_x4plus"
DEFAULT_TILE_SIZE = 0  # 0 = no tile, use full image
DEFAULT_TILE_PAD = 10
DEFAULT_PREPAD = 0
DEFAULT_FP32 = False
DEFAULT_GFPGAN = False
DEFAULT_FACE_ENHANCE = False
DEFAULT_HALF = True  # Use half precision for faster inference

# Video Settings
DEFAULT_CODEC = "libx264"
DEFAULT_CRF = 17  # Quality (0-51, lower is better)
DEFAULT_PRESET = "slow"  # Compression speed (ultrafast to veryslow)
DEFAULT_AUDIO_CODEC = "aac"
DEFAULT_AUDIO_BITRATE = "192k"

# Processing Settings
BATCH_SIZE = 1  # Number of frames to process at once
MAX_WORKERS = 4  # Number of parallel workers
