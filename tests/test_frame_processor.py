"""Tests for FrameProcessor"""
import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.frame_processor import SimpleUpscaler


class TestSimpleUpscaler:
    """Test cases for SimpleUpscaler (fallback upscaler)"""
    
    def test_simple_upscaler_init(self):
        """Test SimpleUpscaler initialization"""
        upscaler = SimpleUpscaler(scale=4)
        assert upscaler.scale == 4
        
        upscaler2 = SimpleUpscaler(scale=2)
        assert upscaler2.scale == 2
    
    def test_upscale_frame_2x(self):
        """Test 2x upscaling"""
        upscaler = SimpleUpscaler(scale=2)
        
        # Create test frame
        frame = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        
        # Upscale
        upscaled = upscaler.upscale_frame(frame)
        
        # Check dimensions
        assert upscaled.shape[0] == 480  # 240 * 2
        assert upscaled.shape[1] == 640  # 320 * 2
        assert upscaled.shape[2] == 3
    
    def test_upscale_frame_4x(self):
        """Test 4x upscaling"""
        upscaler = SimpleUpscaler(scale=4)
        
        # Create test frame
        frame = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        
        # Upscale
        upscaled = upscaler.upscale_frame(frame)
        
        # Check dimensions
        assert upscaled.shape[0] == 960   # 240 * 4
        assert upscaled.shape[1] == 1280  # 320 * 4
        assert upscaled.shape[2] == 3
    
    def test_upscale_preserves_color_channels(self):
        """Test that upscaling preserves BGR color channels"""
        upscaler = SimpleUpscaler(scale=2)
        
        # Create frame with specific colors
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :, 0] = 255  # Blue channel
        frame[:, :, 1] = 128  # Green channel
        frame[:, :, 2] = 64   # Red channel
        
        upscaled = upscaler.upscale_frame(frame)
        
        # Check that upscaled frame is still BGR (not RGB)
        # Blue channel should have highest values
        assert upscaled[50, 50, 0] > upscaled[50, 50, 2]
    
    def test_upscale_small_frame(self):
        """Test upscaling very small frame"""
        upscaler = SimpleUpscaler(scale=2)
        
        frame = np.random.randint(0, 256, (10, 10, 3), dtype=np.uint8)
        upscaled = upscaler.upscale_frame(frame)
        
        assert upscaled.shape == (20, 20, 3)
    
    def test_upscale_large_frame(self):
        """Test upscaling large frame"""
        upscaler = SimpleUpscaler(scale=2)
        
        frame = np.random.randint(0, 256, (1080, 1920, 3), dtype=np.uint8)
        upscaled = upscaler.upscale_frame(frame)
        
        assert upscaled.shape == (2160, 3840, 3)
    
    def test_get_upscaled_resolution(self):
        """Test resolution calculation"""
        upscaler = SimpleUpscaler(scale=4)
        
        width, height = upscaler.get_upscaled_resolution(320, 240)
        assert width == 1280
        assert height == 960
        
        width, height = upscaler.get_upscaled_resolution(1920, 1080)
        assert width == 7680
        assert height == 4320
    
    def test_different_interpolations(self):
        """Test different interpolation methods"""
        import cv2
        
        frame = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        
        # Test different interpolations
        interpolations = [
            cv2.INTER_NEAREST,
            cv2.INTER_LINEAR,
            cv2.INTER_CUBIC,
            cv2.INTER_LANCZOS4
        ]
        
        for interp in interpolations:
            upscaler = SimpleUpscaler(scale=2, interpolation=interp)
            upscaled = upscaler.upscale_frame(frame)
            assert upscaled.shape == (480, 640, 3)


class TestFrameProcessorIntegration:
    """Integration tests with Real-ESRGAN (skipped if not installed)"""
    
    @pytest.fixture
    def has_realesrgan(self):
        """Check if Real-ESRGAN is available"""
        try:
            import realesrgan
            import basicsr
            return True
        except ImportError:
            return False
    
    @pytest.mark.skip(reason="Requires Real-ESRGAN installation")
    def test_frame_processor_init(self, has_realesrgan):
        """Test FrameProcessor initialization"""
        if not has_realesrgan:
            pytest.skip("Real-ESRGAN not installed")
        
        from src.frame_processor import FrameProcessor
        
        processor = FrameProcessor(
            model_name="RealESRGAN_x4plus",
            scale=4,
            device='cpu',
            half=False
        )
        assert processor.model_name == "RealESRGAN_x4plus"
        assert processor.scale == 4
        assert processor.device == 'cpu'
        assert processor.half is False
