"""Frame processing and upscaling logic"""
import cv2
import numpy as np
import sys
from pathlib import Path
from typing import Optional, Union
from tqdm import tqdm
import logging

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))

# Optional torch import - only needed for Real-ESRGAN
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FrameProcessor:
    """Process video frames with upscaling"""
    
    def __init__(self, model_name: str = "RealESRGAN_x4plus", scale: int = 4, 
                 device: str = None, half: bool = True):
        self.model_name = model_name
        self.scale = scale
        # Only check CUDA if torch is available
        if TORCH_AVAILABLE:
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = 'cpu'
        self.half = half and self.device == 'cuda'
        self.model = None
        
    def load_model(self, model_path: Optional[str] = None):
        """Load Real-ESRGAN model"""
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            
            # Model configurations
            model_configs = {
                "RealESRGAN_x4plus": {
                    "num_feat": 64,
                    "num_block": 23,
                    "num_grow_ch": 32,
                    "scale": 4
                },
                "RealESRGAN_x2plus": {
                    "num_feat": 64,
                    "num_block": 23,
                    "num_grow_ch": 32,
                    "scale": 2
                },
                "RealESRGAN_x4plus_anime_6B": {
                    "num_feat": 64,
                    "num_block": 6,
                    "num_grow_ch": 32,
                    "scale": 4
                }
            }
            
            if self.model_name not in model_configs:
                raise ValueError(f"Unknown model: {self.model_name}")
            
            config = model_configs[self.model_name]
            
            # Create model architecture
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=config["num_feat"],
                num_block=config["num_block"],
                num_grow_ch=config["num_grow_ch"],
                scale=config["scale"]
            )
            
            # Model path
            if model_path is None:
                from config import MODELS_DIR, MODEL_URLS
                model_path = MODELS_DIR / f"{self.model_name}.pth"
                
                # Download model if not exists
                if not model_path.exists():
                    self._download_model(model_path, MODEL_URLS.get(self.model_name))
            
            # Initialize upsampler
            self.model = RealESRGANer(
                scale=config["scale"],
                model_path=str(model_path),
                model=model,
                tile=0,  # No tiling for now
                tile_pad=10,
                pre_pad=0,
                half=self.half,
                gpu_id=0 if self.device == 'cuda' else None
            )
            
            logger.info(f"Model loaded: {self.model_name} on {self.device}")
            return True
            
        except ImportError as e:
            logger.error(f"Failed to import required packages: {e}")
            logger.error("Please install: pip install realesrgan basicsr")
            return False
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def _download_model(self, model_path: Path, url: str):
        """Download model weights"""
        import urllib.request
        from tqdm import tqdm
        
        logger.info(f"Downloading model from {url}")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)
        
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=model_path.name) as t:
            urllib.request.urlretrieve(url, filename=str(model_path), reporthook=t.update_to)
        
        logger.info(f"Model downloaded to: {model_path}")
    
    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Upscale a single frame"""
        if self.model is None:
            self.load_model()
        
        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Upscale
            output, _ = self.model.enhance(frame_rgb, outscale=self.scale)
            
            # Convert RGB back to BGR
            output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            
            return output_bgr
            
        except Exception as e:
            logger.error(f"Error upscaling frame: {e}")
            return frame
    
    def process_frames_batch(self, frames: list, desc: str = "Processing") -> list:
        """Process multiple frames"""
        results = []
        for frame in tqdm(frames, desc=desc):
            upscaled = self.upscale_frame(frame)
            results.append(upscaled)
        return results
    
    def get_upscaled_resolution(self, width: int, height: int) -> tuple:
        """Calculate upscaled resolution"""
        return (width * self.scale, height * self.scale)


class SimpleUpscaler:
    """Simple upscaler using OpenCV (fallback when Real-ESRGAN not available)"""
    
    def __init__(self, scale: int = 4, interpolation=cv2.INTER_CUBIC):
        self.scale = scale
        self.interpolation = interpolation
    
    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Simple bicubic upscaling"""
        height, width = frame.shape[:2]
        new_width = width * self.scale
        new_height = height * self.scale
        return cv2.resize(frame, (new_width, new_height), interpolation=self.interpolation)
    
    def get_upscaled_resolution(self, width: int, height: int) -> tuple:
        """Calculate upscaled resolution"""
        return (width * self.scale, height * self.scale)
