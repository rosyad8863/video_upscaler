"""Batch processing for multiple videos"""
import os
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from tqdm import tqdm
import logging
import json
from datetime import datetime

import sys
from pathlib import Path
# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))

from .upscaler import VideoUpscaler
from config import OUTPUT_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BatchJob:
    """Represent a single video processing job"""
    input_path: str
    output_path: Optional[str] = None
    status: str = "pending"  # pending, processing, completed, failed
    error_message: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class BatchProcessor:
    """Process multiple videos in batch"""
    
    def __init__(self, scale: int = 4, model_name: str = "RealESRGAN_x4plus",
                 use_gpu: bool = True, preserve_audio: bool = True,
                 output_dir: Optional[str] = None):
        self.scale = scale
        self.model_name = model_name
        self.use_gpu = use_gpu
        self.preserve_audio = preserve_audio
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.jobs: List[BatchJob] = []
        self.results = []
        
    def add_video(self, video_path: str, output_path: Optional[str] = None):
        """Add a single video to batch queue"""
        if not os.path.exists(video_path):
            logger.warning(f"Video not found, skipping: {video_path}")
            return
        
        # Auto-generate output path if not provided
        if output_path is None:
            input_path = Path(video_path)
            output_name = f"{input_path.stem}_upscaled_x{self.scale}{input_path.suffix}"
            output_path = str(self.output_dir / output_name)
        
        job = BatchJob(
            input_path=video_path,
            output_path=output_path,
            status="pending"
        )
        self.jobs.append(job)
        logger.info(f"Added to queue: {video_path}")
    
    def add_directory(self, directory: str, recursive: bool = False,
                      extensions: tuple = ('.mp4', '.avi', '.mkv', '.mov', '.webm')):
        """Add all videos from a directory"""
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.error(f"Directory not found: {directory}")
            return
        
        video_files = []
        
        if recursive:
            for ext in extensions:
                video_files.extend(dir_path.rglob(f"*{ext}"))
                video_files.extend(dir_path.rglob(f"*{ext.upper()}"))
        else:
            for ext in extensions:
                video_files.extend(dir_path.glob(f"*{ext}"))
                video_files.extend(dir_path.glob(f"*{ext.upper()}"))
        
        # Remove duplicates and sort
        video_files = sorted(set(video_files))
        
        logger.info(f"Found {len(video_files)} videos in {directory}")
        
        for video_file in video_files:
            self.add_video(str(video_file))
    
    def add_from_list(self, video_list_file: str):
        """Add videos from a text file (one path per line)"""
        if not os.path.exists(video_list_file):
            logger.error(f"List file not found: {video_list_file}")
            return
        
        with open(video_list_file, 'r') as f:
            lines = f.readlines()
        
        added = 0
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):  # Skip empty lines and comments
                if os.path.exists(line):
                    self.add_video(line)
                    added += 1
                else:
                    logger.warning(f"Video not found: {line}")
        
        logger.info(f"Added {added} videos from list file")
    
    def process_all(self, continue_on_error: bool = True, 
                    save_report: bool = True) -> dict:
        """Process all videos in queue"""
        
        if not self.jobs:
            logger.warning("No videos in queue!")
            return {"status": "empty", "processed": 0, "failed": 0}
        
        total = len(self.jobs)
        completed = 0
        failed = 0
        
        logger.info("=" * 60)
        logger.info(f"Starting batch processing: {total} videos")
        logger.info("=" * 60)
        
        for idx, job in enumerate(self.jobs, 1):
            logger.info(f"\n[{idx}/{total}] Processing: {Path(job.input_path).name}")
            logger.info("-" * 60)
            
            job.start_time = datetime.now()
            job.status = "processing"
            
            try:
                # Create upscaler instance
                upscaler = VideoUpscaler(
                    input_path=job.input_path,
                    output_path=job.output_path,
                    scale=self.scale,
                    model_name=self.model_name,
                    use_gpu=self.use_gpu,
                    preserve_audio=self.preserve_audio
                )
                
                # Process video
                success = upscaler.upscale()
                
                if success:
                    job.status = "completed"
                    completed += 1
                    logger.info(f"✓ Completed: {Path(job.output_path).name}")
                else:
                    job.status = "failed"
                    job.error_message = "Upscaling failed"
                    failed += 1
                    logger.error(f"✗ Failed: {Path(job.input_path).name}")
                    
                    if not continue_on_error:
                        break
                
            except Exception as e:
                job.status = "failed"
                job.error_message = str(e)
                failed += 1
                logger.error(f"✗ Error processing {Path(job.input_path).name}: {e}")
                
                if not continue_on_error:
                    break
            
            finally:
                job.end_time = datetime.now()
        
        # Generate report
        report = self._generate_report()
        
        if save_report:
            self._save_report(report)
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("BATCH PROCESSING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total:    {total}")
        logger.info(f"Success:  {completed}")
        logger.info(f"Failed:   {failed}")
        logger.info("=" * 60)
        
        return report
    
    def _generate_report(self) -> dict:
        """Generate processing report"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "scale": self.scale,
                "model": self.model_name,
                "gpu": self.use_gpu,
                "preserve_audio": self.preserve_audio,
                "output_dir": str(self.output_dir)
            },
            "summary": {
                "total": len(self.jobs),
                "completed": sum(1 for job in self.jobs if job.status == "completed"),
                "failed": sum(1 for job in self.jobs if job.status == "failed"),
                "pending": sum(1 for job in self.jobs if job.status == "pending")
            },
            "jobs": []
        }
        
        for job in self.jobs:
            job_info = {
                "input": job.input_path,
                "output": job.output_path,
                "status": job.status,
                "error": job.error_message,
                "start_time": job.start_time.isoformat() if job.start_time else None,
                "end_time": job.end_time.isoformat() if job.end_time else None,
                "duration": None
            }
            
            if job.start_time and job.end_time:
                duration = (job.end_time - job.start_time).total_seconds()
                job_info["duration"] = f"{duration:.2f}s"
            
            report["jobs"].append(job_info)
        
        return report
    
    def _save_report(self, report: dict):
        """Save report to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.output_dir / f"batch_report_{timestamp}.json"
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Report saved: {report_file}")
    
    def get_queue_status(self) -> dict:
        """Get current queue status"""
        return {
            "total": len(self.jobs),
            "pending": sum(1 for job in self.jobs if job.status == "pending"),
            "processing": sum(1 for job in self.jobs if job.status == "processing"),
            "completed": sum(1 for job in self.jobs if job.status == "completed"),
            "failed": sum(1 for job in self.jobs if job.status == "failed")
        }
    
    def clear_queue(self):
        """Clear all jobs from queue"""
        self.jobs.clear()
        logger.info("Queue cleared")
    
    def remove_completed(self):
        """Remove completed jobs from queue"""
        self.jobs = [job for job in self.jobs if job.status != "completed"]
        logger.info("Completed jobs removed from queue")
    
    def retry_failed(self):
        """Reset failed jobs to pending status"""
        count = 0
        for job in self.jobs:
            if job.status == "failed":
                job.status = "pending"
                job.error_message = None
                count += 1
        
        logger.info(f"{count} failed jobs reset to pending")
