"""Audio handling utilities"""
import subprocess
import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioHandler:
    """Handle audio extraction and merging"""
    
    def __init__(self):
        self.ffmpeg_available = self._check_ffmpeg()
    
    def _check_ffmpeg(self) -> bool:
        """Check if FFmpeg is available"""
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("FFmpeg not found. Audio operations will be disabled.")
            return False
    
    def extract_audio(self, video_path: str, output_audio_path: str) -> bool:
        """Extract audio from video file"""
        if not self.ffmpeg_available:
            logger.warning("FFmpeg not available, skipping audio extraction")
            return False
        
        try:
            cmd = [
                'ffmpeg', '-y', '-i', str(video_path),
                '-vn',  # No video
                '-acodec', 'copy',  # Copy audio codec
                str(output_audio_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info(f"Audio extracted: {output_audio_path}")
                return True
            else:
                logger.error(f"FFmpeg error: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error extracting audio: {e}")
            return False
    
    def merge_audio_video(self, video_path: str, audio_path: str, output_path: str,
                          audio_codec: str = 'aac', audio_bitrate: str = '192k') -> bool:
        """Merge audio with video"""
        if not self.ffmpeg_available:
            logger.warning("FFmpeg not available, skipping audio merge")
            return False
        
        try:
            cmd = [
                'ffmpeg', '-y',
                '-i', str(video_path),
                '-i', str(audio_path),
                '-c:v', 'copy',  # Copy video
                '-c:a', audio_codec,
                '-b:a', audio_bitrate,
                '-shortest',  # End when shortest input ends
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info(f"Audio merged: {output_path}")
                return True
            else:
                logger.error(f"FFmpeg error: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error merging audio: {e}")
            return False
    
    def has_audio_stream(self, video_path: str) -> bool:
        """Check if video has audio stream"""
        if not self.ffmpeg_available:
            return False
        
        try:
            cmd = [
                'ffprobe', '-v', 'error',
                '-select_streams', 'a:0',
                '-show_entries', 'stream=codec_type',
                '-of', 'default=noprint_wrappers=1',
                str(video_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            return 'audio' in result.stdout
            
        except Exception:
            return False
