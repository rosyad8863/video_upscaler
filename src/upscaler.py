"""Main upscaling engine"""
import os
import shutil
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import logging

import sys
from pathlib import Path
# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))

from .video_handler import VideoHandler, VideoWriter
from .frame_processor import FrameProcessor, SimpleUpscaler
from .audio_handler import AudioHandler
from config import TEMP_DIR, OUTPUT_DIR, DEFAULT_CODEC, DEFAULT_CRF, DEFAULT_PRESET

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class VideoUpscaler:
    """Main class for video upscaling"""
    
    def __init__(self, input_path: str, output_path: Optional[str] = None,
                 scale: int = 4, model_name: str = "RealESRGAN_x4plus",
                 use_gpu: bool = True, temp_dir: Optional[str] = None,
                 preserve_audio: bool = True, stop_check: callable = None):
        self.input_path = Path(input_path)
        
        if output_path is None:
            # Auto-generate output path
            output_name = f"{self.input_path.stem}_upscaled_x{scale}{self.input_path.suffix}"
            self.output_path = OUTPUT_DIR / output_name
        else:
            self.output_path = Path(output_path)
        
        self.scale = scale
        self.model_name = model_name
        self.use_gpu = use_gpu and os.environ.get('CUDA_VISIBLE_DEVICES') != '-1'
        self.temp_dir = Path(temp_dir) if temp_dir else TEMP_DIR / self.input_path.stem
        self.preserve_audio = preserve_audio
        self.stop_check = stop_check  # Function to check if we should stop
        
        # Ensure temp directory exists
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.video_handler = None
        self.frame_processor = None
        self.audio_handler = AudioHandler()
        
    def initialize(self) -> bool:
        """Initialize all components"""
        try:
            # Initialize video handler
            self.video_handler = VideoHandler(str(self.input_path))
            if not self.video_handler.open_video():
                logger.error("Failed to open video")
                return False
            
            # Initialize frame processor
            device = 'cuda' if self.use_gpu and self._check_cuda() else 'cpu'
            try:
                self.frame_processor = FrameProcessor(
                    model_name=self.model_name,
                    scale=self.scale,
                    device=device,
                    half=self.use_gpu
                )
                if not self.frame_processor.load_model():
                    raise ImportError("Real-ESRGAN model failed to load")
            except ImportError:
                # Try ONNX upscaler as fallback
                try:
                    from .onnx_upscaler import ONNXUpscaler
                    onnx_model = "realesrgan-x4plus" if self.scale == 4 else "realesrgan-x4plus"
                    self.frame_processor = ONNXUpscaler(model_name=onnx_model, scale=self.scale)
                    if self.frame_processor.load_model():
                        logger.info("Using ONNX upscaler (AI-powered)")
                    else:
                        raise ImportError("ONNX model failed to load")
                except Exception as e:
                    logger.warning(f"AI upscaler not available ({e}), using bicubic upscaler")
                    self.frame_processor = SimpleUpscaler(scale=self.scale)
            
            logger.info("Initialization complete")
            return True
            
        except Exception as e:
            logger.error(f"Initialization error: {e}")
            return False
    
    def _check_cuda(self) -> bool:
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def upscale(self) -> bool:
        """Main upscaling process"""
        if not self.initialize():
            return False
        
        try:
            # Get video info
            video_info = self.video_handler.get_video_info()
            logger.info(f"Processing: {self.input_path.name}")
            logger.info(f"Resolution: {video_info['width']}x{video_info['height']}")
            logger.info(f"FPS: {video_info['fps']}")
            logger.info(f"Frames: {video_info['frame_count']}")
            logger.info(f"Duration: {video_info['duration']:.2f}s")
            
            # Calculate output resolution
            out_width, out_height = self.frame_processor.get_upscaled_resolution(
                video_info['width'], video_info['height']
            )
            logger.info(f"Output resolution: {out_width}x{out_height}")
            
            # Extract audio if needed
            audio_path = None
            if self.preserve_audio and self.audio_handler.has_audio_stream(str(self.input_path)):
                audio_path = self.temp_dir / "audio.aac"
                self.audio_handler.extract_audio(str(self.input_path), str(audio_path))
            
            # Process video frames
            temp_video_path = self.temp_dir / "temp_video.mp4"
            
            with VideoWriter(
                str(temp_video_path),
                video_info['fps'],
                out_width,
                out_height,
                codec=DEFAULT_CODEC,
                crf=DEFAULT_CRF,
                preset=DEFAULT_PRESET
            ) as writer:
                
                # Process frames with progress bar
                stopped = False
                with tqdm(total=video_info['frame_count'], desc="Upscaling") as pbar:
                    for frame_num, frame in self.video_handler.frame_generator():
                        # Check if stop was requested
                        if self.stop_check and self.stop_check():
                            logger.info("⏹️ Processing stopped by user")
                            stopped = True
                            break
                        
                        # Upscale frame
                        upscaled_frame = self.frame_processor.upscale_frame(frame)
                        
                        # Write frame
                        writer.write_frame(upscaled_frame)
                        
                        # Update progress
                        pbar.update(1)
            
            # If stopped, cleanup and return
            if stopped:
                self.cleanup()
                return False
            
            # Merge audio if available
            if audio_path and audio_path.exists():
                self.audio_handler.merge_audio_video(
                    str(temp_video_path),
                    str(audio_path),
                    str(self.output_path)
                )
            else:
                # Just rename temp video to output
                shutil.move(str(temp_video_path), str(self.output_path))
            
            logger.info(f"✓ Upscaled video saved: {self.output_path}")
            
            # Cleanup
            self.cleanup()
            
            return True
            
        except Exception as e:
            logger.error(f"Upscaling error: {e}")
            return False
        finally:
            if self.video_handler:
                self.video_handler.release()
    
    def cleanup(self):
        """Clean up temporary files"""
        try:
            if self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
                logger.info("Temporary files cleaned up")
        except Exception as e:
            logger.warning(f"Cleanup error: {e}")
