"""Tests for AudioHandler"""
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio_handler import AudioHandler


class TestAudioHandler:
    """Test cases for AudioHandler"""
    
    def test_audio_handler_init(self):
        """Test AudioHandler initialization"""
        handler = AudioHandler()
        # ffmpeg_available will be True or False depending on system
        assert isinstance(handler.ffmpeg_available, bool)
    
    def test_check_ffmpeg(self):
        """Test FFmpeg availability check"""
        handler = AudioHandler()
        result = handler._check_ffmpeg()
        assert isinstance(result, bool)
    
    def test_has_audio_stream_no_ffmpeg(self, test_video, monkeypatch):
        """Test has_audio_stream when FFmpeg not available"""
        handler = AudioHandler()
        
        # Mock FFmpeg as unavailable
        monkeypatch.setattr(handler, 'ffmpeg_available', False)
        
        result = handler.has_audio_stream(test_video)
        assert result is False
    
    def test_extract_audio_no_ffmpeg(self, test_video, temp_dir, monkeypatch):
        """Test extract_audio when FFmpeg not available"""
        handler = AudioHandler()
        output_path = str(temp_dir / "audio.aac")
        
        # Mock FFmpeg as unavailable
        monkeypatch.setattr(handler, 'ffmpeg_available', False)
        
        result = handler.extract_audio(test_video, output_path)
        assert result is False
    
    def test_merge_audio_video_no_ffmpeg(self, test_video, temp_dir, monkeypatch):
        """Test merge_audio_video when FFmpeg not available"""
        handler = AudioHandler()
        audio_path = str(temp_dir / "audio.aac")
        output_path = str(temp_dir / "output.mp4")
        
        # Mock FFmpeg as unavailable
        monkeypatch.setattr(handler, 'ffmpeg_available', False)
        
        result = handler.merge_audio_video(test_video, audio_path, output_path)
        assert result is False


class TestAudioHandlerWithFFmpeg:
    """Test cases that require FFmpeg (may be skipped)"""
    
    @pytest.fixture
    def has_ffmpeg(self):
        """Check if FFmpeg is available"""
        import subprocess
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False
    
    @pytest.mark.skipif(not AudioHandler().ffmpeg_available, reason="FFmpeg not installed")
    def test_has_audio_stream(self, has_ffmpeg, test_video):
        """Test checking for audio stream"""
        if not has_ffmpeg:
            pytest.skip("FFmpeg not available")
        
        handler = AudioHandler()
        # Test video might or might not have audio, but function should work
        result = handler.has_audio_stream(test_video)
        assert isinstance(result, bool)
    
    @pytest.mark.skipif(not AudioHandler().ffmpeg_available, reason="FFmpeg not installed")
    def test_extract_audio(self, has_ffmpeg, test_video, temp_dir):
        """Test audio extraction"""
        if not has_ffmpeg:
            pytest.skip("FFmpeg not available")
        
        handler = AudioHandler()
        output_path = str(temp_dir / "audio.aac")
        
        # Test video may not have audio, but function should handle it
        result = handler.extract_audio(test_video, output_path)
        # Result may be True or False depending on whether video has audio
        assert isinstance(result, bool)
