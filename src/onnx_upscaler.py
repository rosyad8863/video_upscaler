"""ONNX-based upscaler - alternative to Real-ESRGAN when basicsr not available"""
import cv2
import numpy as np
import sys
from pathlib import Path
from typing import Optional
import logging
import urllib.request

# Add pylibs to path if exists AND not in a virtual environment
PYLIBS_PATH = Path("D:/pylibs")
if PYLIBS_PATH.exists() and sys.prefix == sys.base_prefix:
    sys.path.insert(0, str(PYLIBS_PATH))

# Add parent directory for config
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ONNX model URLs - using AXERA-TECH Hugging Face repository (working as of 2026)
ONNX_MODEL_URLS = {
    "realesrgan-x4plus": "https://huggingface.co/AXERA-TECH/Real-ESRGAN/resolve/main/onnx/realesrgan-x4.onnx",
    "realesrgan-x4plus-anime": "https://huggingface.co/AXERA-TECH/Real-ESRGAN/resolve/main/onnx/realesrgan-x4.onnx",
    "realesrgan-x4-256": "https://huggingface.co/AXERA-TECH/Real-ESRGAN/resolve/main/onnx/realesrgan-x4-256.onnx",
}


class ONNXUpscaler:
    """Upscaler using ONNX Runtime - works without basicsr/realesrgan packages"""
    
    def __init__(self, model_name: str = "realesrgan-x4plus", scale: int = 4):
        self.model_name = model_name
        self.scale = scale
        self.session = None
        self.tile_size = 256  # Process in tiles to avoid memory issues
        self.tile_pad = 10
        
    def load_model(self, model_path: Optional[str] = None) -> bool:
        """Load ONNX model"""
        try:
            import onnxruntime as ort
            
            if model_path is None:
                from config import MODELS_DIR
                model_path = MODELS_DIR / f"{self.model_name}.onnx"
                
                # Download model if not exists
                if not model_path.exists():
                    url = ONNX_MODEL_URLS.get(self.model_name)
                    if url is None:
                        logger.error(f"Unknown model: {self.model_name}")
                        return False
                    self._download_model(model_path, url)
            
            # Create ONNX session
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(str(model_path), providers=providers)
            
            logger.info(f"ONNX model loaded: {self.model_name}")
            return True
            
        except ImportError as e:
            logger.error(f"ONNX Runtime not installed: {e}")
            return False
        except Exception as e:
            logger.error(f"Error loading ONNX model: {e}")
            return False
    
    def _download_model(self, model_path: Path, url: str):
        """Download ONNX model"""
        from tqdm import tqdm
        
        logger.info(f"Downloading ONNX model from {url}")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)
        
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=model_path.name) as t:
            urllib.request.urlretrieve(url, filename=str(model_path), reporthook=t.update_to)
        
        logger.info(f"Model downloaded to: {model_path}")
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image for ONNX model"""
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        # HWC to NCHW
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img
    
    def _postprocess(self, output: np.ndarray) -> np.ndarray:
        """Postprocess model output"""
        # Remove batch dimension and transpose
        output = np.squeeze(output, axis=0)
        output = np.transpose(output, (1, 2, 0))
        # Denormalize
        output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
        # RGB to BGR
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return output
    
    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Upscale a single frame using tile-based processing"""
        if self.session is None:
            if not self.load_model():
                # Fallback to simple upscale
                return self._simple_upscale(frame)
        
        try:
            h, w = frame.shape[:2]
            
            # For small images, process directly
            if h <= self.tile_size and w <= self.tile_size:
                input_tensor = self._preprocess(frame)
                input_name = self.session.get_inputs()[0].name
                output = self.session.run(None, {input_name: input_tensor})[0]
                return self._postprocess(output)
            
            # For larger images, use tile-based processing
            return self._process_tiles(frame)
            
        except Exception as e:
            logger.error(f"Error upscaling frame: {e}")
            return self._simple_upscale(frame)
    
    def _process_tiles(self, frame: np.ndarray) -> np.ndarray:
        """Process large image in tiles"""
        h, w = frame.shape[:2]
        out_h, out_w = h * self.scale, w * self.scale
        output = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        
        tile_size = self.tile_size
        pad = self.tile_pad
        
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                # Calculate tile boundaries with padding
                y1 = max(y - pad, 0)
                x1 = max(x - pad, 0)
                y2 = min(y + tile_size + pad, h)
                x2 = min(x + tile_size + pad, w)
                
                # Extract tile
                tile = frame[y1:y2, x1:x2]
                
                # Process tile
                input_tensor = self._preprocess(tile)
                input_name = self.session.get_inputs()[0].name
                tile_output = self.session.run(None, {input_name: input_tensor})[0]
                tile_output = self._postprocess(tile_output)
                
                # Calculate output coordinates
                out_y1 = y * self.scale
                out_x1 = x * self.scale
                out_y2 = min((y + tile_size) * self.scale, out_h)
                out_x2 = min((x + tile_size) * self.scale, out_w)
                
                # Calculate crop for padded areas
                crop_y1 = (y - y1) * self.scale
                crop_x1 = (x - x1) * self.scale
                crop_y2 = crop_y1 + (out_y2 - out_y1)
                crop_x2 = crop_x1 + (out_x2 - out_x1)
                
                # Copy to output
                output[out_y1:out_y2, out_x1:out_x2] = tile_output[crop_y1:crop_y2, crop_x1:crop_x2]
        
        return output
    
    def _simple_upscale(self, frame: np.ndarray) -> np.ndarray:
        """Fallback to simple bicubic upscale"""
        h, w = frame.shape[:2]
        return cv2.resize(frame, (w * self.scale, h * self.scale), interpolation=cv2.INTER_CUBIC)
    
    def get_upscaled_resolution(self, width: int, height: int) -> tuple:
        """Calculate upscaled resolution"""
        return (width * self.scale, height * self.scale)
