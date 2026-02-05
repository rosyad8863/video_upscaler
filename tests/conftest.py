"""Test utilities and fixtures"""
import pytest
import numpy as np
import cv2
import os
import tempfile
from pathlib import Path


class TestVideoCreator:
    """Helper class to create test videos"""
    
    @staticmethod
    def create_test_video(output_path, width=320, height=240, fps=30, duration=2):
        """Create a simple test video with moving color bars"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        num_frames = int(fps * duration)
        for i in range(num_frames):
            # Create gradient frame
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Add color bars
            bar_width = width // 4
            colors = [
                (255, 0, 0),    # Blue
                (0, 255, 0),    # Green
                (0, 0, 255),    # Red
                (255, 255, 0),  # Cyan
            ]
            
            for j, color in enumerate(colors):
                x_start = j * bar_width
                x_end = (j + 1) * bar_width
                frame[:, x_start:x_end] = color
            
            # Add frame number text
            cv2.putText(frame, f'Frame {i}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            writer.write(frame)
        
        writer.release()
        return output_path
    
    @staticmethod
    def create_test_frame(width=320, height=240, color=(128, 128, 128)):
        """Create a single test frame"""
        frame = np.full((height, width, 3), color, dtype=np.uint8)
        return frame


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def test_video(temp_dir):
    """Create a test video file"""
    video_path = temp_dir / "test_video.mp4"
    TestVideoCreator.create_test_video(video_path)
    return str(video_path)


@pytest.fixture
def test_frame():
    """Create a test frame"""
    return TestVideoCreator.create_test_frame()


@pytest.fixture
def sample_config():
    """Sample configuration for testing"""
    return {
        'scale': 4,
        'model': 'RealESRGAN_x4plus',
        'use_gpu': False,
        'preserve_audio': True
    }
