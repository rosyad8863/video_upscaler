"""
Example: Batch Processing dengan Video Upscaler

Contoh penggunaan batch processing untuk upscale multiple videos
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.batch_processor import BatchProcessor


def example_batch_directory():
    """Contoh: Process semua video dalam folder"""
    print("=" * 60)
    print("Example 1: Process Directory")
    print("=" * 60)
    
    # Create batch processor
    batch = BatchProcessor(
        scale=4,
        model_name="RealESRGAN_x4plus",
        use_gpu=True,
        preserve_audio=True
    )
    
    # Tambahkan semua video dari folder
    batch.add_directory(
        "./input_videos/",  # Path ke folder
        recursive=True,      # Include subdirectories
        extensions=('.mp4', '.mkv', '.avi')  # Filter ekstensi
    )
    
    # Process semua video
    report = batch.process_all(continue_on_error=True)
    
    print(f"\nCompleted: {report['summary']['completed']}")
    print(f"Failed: {report['summary']['failed']}")


def example_batch_files():
    """Contoh: Process multiple video files"""
    print("=" * 60)
    print("Example 2: Process Multiple Files")
    print("=" * 60)
    
    batch = BatchProcessor(scale=4)
    
    # Tambahkan video satu per satu
    batch.add_video("video1.mp4")
    batch.add_video("video2.mp4", output_path="upscaled/video2_4k.mp4")
    batch.add_video("video3.mp4")
    
    # Check status queue
    status = batch.get_queue_status()
    print(f"Total videos: {status['total']}")
    
    # Process
    batch.process_all()


def example_batch_list():
    """Contoh: Process dari list file"""
    print("=" * 60)
    print("Example 3: Process from List File")
    print("=" * 60)
    
    batch = BatchProcessor(
        scale=2,
        model_name="RealESRGAN_x2plus"
    )
    
    # Load dari file list
    batch.add_from_list("batch_list_example.txt")
    
    # Process dengan save report
    batch.process_all(save_report=True)


def example_anime_batch():
    """Contoh: Batch process anime dengan model khusus"""
    print("=" * 60)
    print("Example 4: Anime Batch Processing")
    print("=" * 60)
    
    batch = BatchProcessor(
        scale=4,
        model_name="RealESRGAN_x4plus_anime_6B",  # Model khusus anime
        use_gpu=True,
        output_dir="./anime_upscaled/"
    )
    
    # Tambahkan folder anime
    batch.add_directory("./anime/")
    
    # Process dan generate report
    batch.process_all(save_report=True)


def example_retry_failed():
    """Contoh: Retry failed jobs"""
    print("=" * 60)
    print("Example 5: Retry Failed Jobs")
    print("=" * 60)
    
    batch = BatchProcessor(scale=4)
    batch.add_from_list("videos.txt")
    
    # First attempt
    report = batch.process_all()
    
    # Check if any failed
    if report['summary']['failed'] > 0:
        print(f"\n{report['summary']['failed']} videos failed. Retrying...")
        batch.retry_failed()
        batch.process_all()


if __name__ == "__main__":
    print("Video Upscaler - Batch Processing Examples")
    print("=" * 60)
    print()
    
    # Uncomment example yang ingin dijalankan:
    
    # example_batch_directory()
    # example_batch_files()
    # example_batch_list()
    # example_anime_batch()
    # example_retry_failed()
    
    print("Silakan uncomment salah satu function di atas untuk menjalankan contoh")
    print("atau buat script sendiri menggunakan BatchProcessor class")
