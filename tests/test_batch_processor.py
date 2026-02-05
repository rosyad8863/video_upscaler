"""Tests for BatchProcessor"""
import pytest
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.batch_processor import BatchProcessor, BatchJob


class TestBatchJob:
    """Test cases for BatchJob dataclass"""
    
    def test_batch_job_creation(self):
        """Test creating a BatchJob"""
        job = BatchJob(
            input_path="video.mp4",
            output_path="output.mp4",
            status="pending"
        )
        assert job.input_path == "video.mp4"
        assert job.output_path == "output.mp4"
        assert job.status == "pending"
        assert job.error_message is None
    
    def test_batch_job_default_values(self):
        """Test BatchJob default values"""
        job = BatchJob(input_path="video.mp4")
        assert job.output_path is None
        assert job.status == "pending"
        assert job.error_message is None
        assert job.start_time is None
        assert job.end_time is None


class TestBatchProcessor:
    """Test cases for BatchProcessor"""
    
    def test_batch_processor_init(self, temp_dir):
        """Test BatchProcessor initialization"""
        processor = BatchProcessor(
            scale=4,
            model_name="RealESRGAN_x4plus",
            use_gpu=True,
            output_dir=str(temp_dir)
        )
        assert processor.scale == 4
        assert processor.model_name == "RealESRGAN_x4plus"
        assert processor.use_gpu is True
        assert processor.output_dir == temp_dir
        assert len(processor.jobs) == 0
    
    def test_add_video(self, temp_dir):
        """Test adding a single video"""
        # Create a dummy video file
        video_path = temp_dir / "test.mp4"
        video_path.touch()
        
        processor = BatchProcessor()
        processor.add_video(str(video_path))
        
        assert len(processor.jobs) == 1
        assert processor.jobs[0].input_path == str(video_path)
        assert processor.jobs[0].status == "pending"
    
    def test_add_video_nonexistent(self, temp_dir):
        """Test adding non-existent video (should skip)"""
        processor = BatchProcessor()
        processor.add_video("/nonexistent/video.mp4")
        
        # Should not add non-existent video
        assert len(processor.jobs) == 0
    
    def test_add_video_with_output(self, temp_dir):
        """Test adding video with custom output"""
        video_path = temp_dir / "test.mp4"
        video_path.touch()
        
        processor = BatchProcessor()
        processor.add_video(str(video_path), output_path="custom.mp4")
        
        assert processor.jobs[0].output_path == "custom.mp4"
    
    def test_add_directory(self, temp_dir):
        """Test adding videos from directory"""
        # Create some video files
        (temp_dir / "video1.mp4").touch()
        (temp_dir / "video2.avi").touch()
        (temp_dir / "video3.mkv").touch()
        (temp_dir / "not_a_video.txt").touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir))
        
        # Should only add video files
        assert len(processor.jobs) == 3
    
    def test_add_directory_recursive(self, temp_dir):
        """Test adding videos recursively"""
        # Create nested directory structure
        subdir = temp_dir / "subdir"
        subdir.mkdir()
        (temp_dir / "root.mp4").touch()
        (subdir / "nested.mp4").touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir), recursive=True)
        
        assert len(processor.jobs) == 2
    
    def test_add_directory_non_recursive(self, temp_dir):
        """Test adding videos non-recursively"""
        subdir = temp_dir / "subdir"
        subdir.mkdir()
        (temp_dir / "root.mp4").touch()
        (subdir / "nested.mp4").touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir), recursive=False)
        
        # Should only add root level
        assert len(processor.jobs) == 1
    
    def test_add_directory_filter_extensions(self, temp_dir):
        """Test filtering by extensions"""
        (temp_dir / "video.mp4").touch()
        (temp_dir / "video.avi").touch()
        (temp_dir / "video.mkv").touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir), extensions=('.mp4',))
        
        assert len(processor.jobs) == 1
    
    def test_add_from_list(self, temp_dir):
        """Test adding from list file"""
        # Create video files
        (temp_dir / "video1.mp4").touch()
        (temp_dir / "video2.mp4").touch()
        
        # Create list file
        list_file = temp_dir / "videos.txt"
        list_file.write_text(f"""
# This is a comment
{temp_dir}/video1.mp4
{temp_dir}/video2.mp4
/nonexistent/video.mp4
""")
        
        processor = BatchProcessor()
        processor.add_from_list(str(list_file))
        
        # Should add existing videos only
        assert len(processor.jobs) == 2
    
    def test_add_from_list_nonexistent(self, temp_dir):
        """Test adding from non-existent list file"""
        processor = BatchProcessor()
        processor.add_from_list("/nonexistent/list.txt")
        
        assert len(processor.jobs) == 0
    
    def test_get_queue_status_empty(self):
        """Test getting queue status when empty"""
        processor = BatchProcessor()
        status = processor.get_queue_status()
        
        assert status['total'] == 0
        assert status['pending'] == 0
        assert status['processing'] == 0
        assert status['completed'] == 0
        assert status['failed'] == 0
    
    def test_get_queue_status_with_jobs(self, temp_dir):
        """Test getting queue status with jobs"""
        # Create jobs
        for i in range(5):
            video = temp_dir / f"video{i}.mp4"
            video.touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir))
        
        # Mark some as completed/failed
        processor.jobs[0].status = "completed"
        processor.jobs[1].status = "failed"
        processor.jobs[2].status = "processing"
        
        status = processor.get_queue_status()
        
        assert status['total'] == 5
        assert status['pending'] == 2
        assert status['processing'] == 1
        assert status['completed'] == 1
        assert status['failed'] == 1
    
    def test_clear_queue(self, temp_dir):
        """Test clearing queue"""
        (temp_dir / "video.mp4").touch()
        
        processor = BatchProcessor()
        processor.add_video(str(temp_dir / "video.mp4"))
        assert len(processor.jobs) == 1
        
        processor.clear_queue()
        assert len(processor.jobs) == 0
    
    def test_remove_completed(self, temp_dir):
        """Test removing completed jobs"""
        for i in range(3):
            video = temp_dir / f"video{i}.mp4"
            video.touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir))
        
        # Mark as completed
        for job in processor.jobs:
            job.status = "completed"
        
        processor.remove_completed()
        assert len(processor.jobs) == 0
    
    def test_retry_failed(self, temp_dir):
        """Test retrying failed jobs"""
        for i in range(3):
            video = temp_dir / f"video{i}.mp4"
            video.touch()
        
        processor = BatchProcessor()
        processor.add_directory(str(temp_dir))
        
        # Mark some as failed
        processor.jobs[0].status = "failed"
        processor.jobs[0].error_message = "Some error"
        processor.jobs[1].status = "completed"
        processor.jobs[2].status = "pending"
        
        processor.retry_failed()
        
        assert processor.jobs[0].status == "pending"
        assert processor.jobs[0].error_message is None
        assert processor.jobs[1].status == "completed"  # Unchanged
        assert processor.jobs[2].status == "pending"    # Unchanged
    
    def test_generate_report_empty(self):
        """Test generating report with no jobs"""
        processor = BatchProcessor()
        report = processor._generate_report()
        
        assert report['summary']['total'] == 0
        assert report['summary']['completed'] == 0
        assert report['summary']['failed'] == 0
        assert report['summary']['pending'] == 0
        assert 'config' in report
        assert 'jobs' in report
    
    def test_generate_report_with_jobs(self, temp_dir):
        """Test generating report with jobs"""
        (temp_dir / "video.mp4").touch()
        
        processor = BatchProcessor(scale=2, model_name="TestModel")
        processor.add_video(str(temp_dir / "video.mp4"))
        processor.jobs[0].status = "completed"
        
        report = processor._generate_report()
        
        assert report['config']['scale'] == 2
        assert report['config']['model'] == "TestModel"
        assert report['summary']['total'] == 1
        assert report['summary']['completed'] == 1
        assert len(report['jobs']) == 1
    
    def test_auto_output_path_generation(self, temp_dir):
        """Test automatic output path generation"""
        video = temp_dir / "my_video.mp4"
        video.touch()
        
        processor = BatchProcessor(scale=4, output_dir=str(temp_dir))
        processor.add_video(str(video))
        
        expected_output = str(temp_dir / "my_video_upscaled_x4.mp4")
        assert processor.jobs[0].output_path == expected_output
