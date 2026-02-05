"""Video handling utilities"""
import cv2
import os
import subprocess
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoHandler:
    """Handle video I/O operations"""
    
    def __init__(self, video_path: str):
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        self.cap = None
        self.video_info = None
        
    def open_video(self) -> bool:
        """Open video file and extract information"""
        try:
            self.cap = cv2.VideoCapture(str(self.video_path))
            if not self.cap.isOpened():
                raise ValueError(f"Cannot open video: {self.video_path}")
            
            # Extract video information
            self.video_info = {
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'duration': self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.cap.get(cv2.CAP_PROP_FPS) if self.cap.get(cv2.CAP_PROP_FPS) > 0 else 0,
                'fourcc': int(self.cap.get(cv2.CAP_PROP_FOURCC)),
                'codec': self._get_codec_name()
            }
            
            logger.info(f"Video info: {self.video_info}")
            return True
            
        except Exception as e:
            logger.error(f"Error opening video: {e}")
            return False
    
    def _get_codec_name(self) -> str:
        """Get video codec name from fourcc"""
        if self.cap is None:
            return "unknown"
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        return "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
    
    def get_video_info(self) -> dict:
        """Get video metadata"""
        if self.video_info is None:
            self.open_video()
        return self.video_info
    
    def extract_frame(self, frame_number: int) -> Optional:
        """Extract specific frame by number"""
        if self.cap is None:
            self.open_video()
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def frame_generator(self):
        """Generator to yield frames one by one"""
        if self.cap is None:
            self.open_video()
        
        frame_count = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_count, frame
            frame_count += 1
    
    def release(self):
        """Release video capture"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def extract_audio(self, output_path: str) -> bool:
        """Extract audio from video using FFmpeg"""
        try:
            cmd = [
                'ffmpeg', '-y', '-i', str(self.video_path),
                '-vn', '-acodec', 'copy',
                str(output_path)
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            logger.info(f"Audio extracted to: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Error extracting audio: {e}")
            return False
    
    def __enter__(self):
        self.open_video()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoWriter:
    """Handle video writing operations"""
    
    def __init__(self, output_path: str, fps: float, width: int, height: int, 
                 codec: str = 'libx264', crf: int = 17, preset: str = 'slow'):
        self.output_path = Path(output_path)
        self.fps = fps
        self.width = width
        self.height = height
        self.codec = codec
        self.crf = crf
        self.preset = preset
        self.writer = None
        self.temp_video_path = None
        
    def open_writer(self) -> bool:
        """Initialize video writer"""
        try:
            # Use OpenCV for frame writing
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                (self.width, self.height)
            )
            
            if not self.writer.isOpened():
                raise ValueError("Failed to open video writer")
            
            logger.info(f"Video writer initialized: {self.width}x{self.height} @ {self.fps}fps")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing video writer: {e}")
            return False
    
    def write_frame(self, frame):
        """Write a frame to video"""
        if self.writer is None:
            self.open_writer()
        
        # Ensure frame size matches
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        
        self.writer.write(frame)
    
    def release(self):
        """Release video writer"""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
    
    def add_audio_to_video(self, video_path: str, audio_path: str, output_path: str) -> bool:
        """Merge audio with video using FFmpeg"""
        try:
            cmd = [
                'ffmpeg', '-y',
                '-i', str(video_path),
                '-i', str(audio_path),
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-b:a', '192k',
                '-shortest',
                str(output_path)
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            logger.info(f"Audio merged successfully: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Error merging audio: {e}")
            return False
    
    def __enter__(self):
        self.open_writer()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
