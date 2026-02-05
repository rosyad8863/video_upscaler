"""Video Upscaler Package"""
from .video_handler import VideoHandler, VideoWriter
from .frame_processor import FrameProcessor, SimpleUpscaler
from .audio_handler import AudioHandler
from .upscaler import VideoUpscaler
from .batch_processor import BatchProcessor, BatchJob

__version__ = "1.0.0"
__all__ = [
    'VideoHandler',
    'VideoWriter', 
    'FrameProcessor',
    'SimpleUpscaler',
    'AudioHandler',
    'VideoUpscaler',
    'BatchProcessor',
    'BatchJob'
]
