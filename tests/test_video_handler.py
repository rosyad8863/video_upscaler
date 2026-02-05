"""Tests for VideoHandler and VideoWriter"""
import pytest
import cv2
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.video_handler import VideoHandler, VideoWriter


class TestVideoHandler:
    """Test cases for VideoHandler class"""
    
    def test_video_handler_init(self, test_video):
        """Test VideoHandler initialization"""
        handler = VideoHandler(test_video)
        assert handler.video_path == Path(test_video)
        assert handler.cap is None
    
    def test_video_handler_init_nonexistent(self, temp_dir):
        """Test VideoHandler with non-existent file"""
        nonexistent = temp_dir / "nonexistent.mp4"
        with pytest.raises(FileNotFoundError):
            VideoHandler(str(nonexistent))
    
    def test_video_handler_open(self, test_video):
        """Test opening video file"""
        handler = VideoHandler(test_video)
        assert handler.open_video() is True
        assert handler.cap is not None
        assert handler.video_info is not None
        handler.release()
    
    def test_video_info_structure(self, test_video):
        """Test video info dictionary structure"""
        handler = VideoHandler(test_video)
        handler.open_video()
        
        info = handler.get_video_info()
        required_keys = ['fps', 'frame_count', 'width', 'height', 'duration', 'fourcc', 'codec']
        
        for key in required_keys:
            assert key in info, f"Missing key: {key}"
        
        # Check value types
        assert isinstance(info['fps'], float)
        assert isinstance(info['frame_count'], int)
        assert isinstance(info['width'], int)
        assert isinstance(info['height'], int)
        
        handler.release()
    
    def test_video_info_values(self, test_video):
        """Test video info values are reasonable"""
        handler = VideoHandler(test_video)
        handler.open_video()
        
        info = handler.get_video_info()
        
        # Check reasonable values
        assert info['fps'] > 0
        assert info['frame_count'] > 0
        assert info['width'] == 320  # Test video width
        assert info['height'] == 240  # Test video height
        assert info['duration'] > 0
        
        handler.release()
    
    def test_frame_extraction(self, test_video):
        """Test extracting specific frames"""
        handler = VideoHandler(test_video)
        handler.open_video()
        
        # Extract first frame
        frame = handler.extract_frame(0)
        assert frame is not None
        assert isinstance(frame, np.ndarray)
        assert frame.shape[0] == 240  # height
        assert frame.shape[1] == 320  # width
        assert frame.shape[2] == 3    # channels (BGR)
        
        # Extract non-existent frame
        frame = handler.extract_frame(99999)
        assert frame is None
        
        handler.release()
    
    def test_frame_generator(self, test_video):
        """Test frame generator"""
        handler = VideoHandler(test_video)
        handler.open_video()
        
        frame_count = 0
        for frame_num, frame in handler.frame_generator():
            assert isinstance(frame_num, int)
            assert isinstance(frame, np.ndarray)
            assert frame_num == frame_count
            frame_count += 1
            
            # Only check first few frames for speed
            if frame_count >= 5:
                break
        
        assert frame_count > 0
        handler.release()
    
    def test_context_manager(self, test_video):
        """Test context manager functionality"""
        with VideoHandler(test_video) as handler:
            assert handler.cap is not None
            info = handler.get_video_info()
            assert info['frame_count'] > 0
        
        # Should be released after exiting context
        assert handler.cap is None or not handler.cap.isOpened()


class TestVideoWriter:
    """Test cases for VideoWriter class"""
    
    def test_video_writer_init(self, temp_dir):
        """Test VideoWriter initialization"""
        output_path = temp_dir / "output.mp4"
        writer = VideoWriter(
            str(output_path),
            fps=30.0,
            width=640,
            height=480
        )
        assert writer.output_path == output_path
        assert writer.fps == 30.0
        assert writer.width == 640
        assert writer.height == 480
    
    def test_video_writer_open(self, temp_dir):
        """Test opening video writer"""
        output_path = temp_dir / "output.mp4"
        writer = VideoWriter(str(output_path), 30.0, 640, 480)
        
        assert writer.open_writer() is True
        assert writer.writer is not None
        
        writer.release()
    
    def test_write_single_frame(self, temp_dir):
        """Test writing a single frame"""
        output_path = temp_dir / "output.mp4"
        
        with VideoWriter(str(output_path), 30.0, 320, 240) as writer:
            # Create a simple test frame
            frame = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
            writer.write_frame(frame)
        
        # Verify file was created
        assert output_path.exists()
        assert output_path.stat().st_size > 0
    
    def test_write_multiple_frames(self, temp_dir):
        """Test writing multiple frames"""
        output_path = temp_dir / "output.mp4"
        num_frames = 10
        
        with VideoWriter(str(output_path), 30.0, 320, 240) as writer:
            for i in range(num_frames):
                # Create different colored frames
                color = (i * 25 % 256, i * 25 % 256, i * 25 % 256)
                frame = np.full((240, 320, 3), color, dtype=np.uint8)
                writer.write_frame(frame)
        
        # Verify file
        assert output_path.exists()
        
        # Verify frames can be read back
        cap = cv2.VideoCapture(str(output_path))
        count = 0
        while True:
            ret, _ = cap.read()
            if not ret:
                break
            count += 1
        cap.release()
        
        assert count == num_frames
    
    def test_write_frame_resize(self, temp_dir):
        """Test that frames are resized to target dimensions"""
        output_path = temp_dir / "output.mp4"
        
        with VideoWriter(str(output_path), 30.0, 640, 480) as writer:
            # Write frame with different size (should be resized)
            frame = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
            writer.write_frame(frame)
        
        # Verify output dimensions
        cap = cv2.VideoCapture(str(output_path))
        ret, frame = cap.read()
        assert ret is True
        assert frame.shape == (480, 640, 3)
        cap.release()
    
    def test_context_manager(self, temp_dir):
        """Test VideoWriter context manager"""
        output_path = temp_dir / "output.mp4"
        
        with VideoWriter(str(output_path), 30.0, 320, 240) as writer:
            assert writer.writer is not None
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            writer.write_frame(frame)
        
        assert output_path.exists()
