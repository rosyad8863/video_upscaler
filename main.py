#!/usr/bin/env python3
"""
Video Upscaler CLI Tool
Upscale videos using Real-ESRGAN and other super-resolution models

Supports single video and batch processing modes
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.upscaler import VideoUpscaler
from src.batch_processor import BatchProcessor
from config import MODEL_URLS, OUTPUT_DIR


def process_single_video(args):
    """Process a single video"""
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Check file extension
    valid_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv']
    if not any(args.input.lower().endswith(ext) for ext in valid_extensions):
        print(f"Warning: File extension may not be supported. Supported: {', '.join(valid_extensions)}")
    
    print("=" * 60)
    print("Video Upscaler - AI Super Resolution")
    print("=" * 60)
    print(f"Mode:   Single Video")
    print(f"Input:  {args.input}")
    print(f"Scale:  {args.scale}x")
    print(f"Model:  {args.model}")
    print(f"GPU:    {'Disabled' if args.no_gpu else 'Enabled'}")
    print(f"Audio:  {'Disabled' if args.no_audio else 'Enabled'}")
    print("=" * 60)
    print()
    
    # Create upscaler instance
    upscaler = VideoUpscaler(
        input_path=args.input,
        output_path=args.output,
        scale=args.scale,
        model_name=args.model,
        use_gpu=not args.no_gpu,
        temp_dir=args.temp_dir,
        preserve_audio=not args.no_audio
    )
    
    # Start upscaling
    try:
        success = upscaler.upscale()
        
        if success:
            print()
            print("=" * 60)
            print("✓ Upscaling completed successfully!")
            if args.output:
                print(f"Output: {args.output}")
            else:
                output_name = f"{Path(args.input).stem}_upscaled_x{args.scale}{Path(args.input).suffix}"
                print(f"Output: {OUTPUT_DIR / output_name}")
            print("=" * 60)
            return True
        else:
            print()
            print("=" * 60)
            print("✗ Upscaling failed!")
            print("=" * 60)
            return False
            
    except KeyboardInterrupt:
        print()
        print("=" * 60)
        print("⚠ Upscaling interrupted by user")
        print("=" * 60)
        sys.exit(130)
    except Exception as e:
        print()
        print("=" * 60)
        print(f"✗ Error: {e}")
        print("=" * 60)
        return False


def process_batch(args):
    """Process multiple videos in batch mode"""
    
    print("=" * 60)
    print("Video Upscaler - Batch Processing")
    print("=" * 60)
    print(f"Mode:   Batch Processing")
    print(f"Scale:  {args.scale}x")
    print(f"Model:  {args.model}")
    print(f"GPU:    {'Disabled' if args.no_gpu else 'Enabled'}")
    print(f"Audio:  {'Disabled' if args.no_audio else 'Enabled'}")
    print("=" * 60)
    print()
    
    # Create batch processor
    batch = BatchProcessor(
        scale=args.scale,
        model_name=args.model,
        use_gpu=not args.no_gpu,
        preserve_audio=not args.no_audio,
        output_dir=args.output_dir
    )
    
    # Add videos based on mode
    if args.batch_dir:
        # Process directory
        if not os.path.exists(args.batch_dir):
            print(f"Error: Directory not found: {args.batch_dir}")
            sys.exit(1)
        
        print(f"Scanning directory: {args.batch_dir}")
        extensions = tuple(args.extensions.split(',')) if args.extensions else ('.mp4', '.avi', '.mkv', '.mov', '.webm')
        batch.add_directory(
            args.batch_dir,
            recursive=args.recursive,
            extensions=extensions
        )
    
    elif args.batch_list:
        # Process from list file
        if not os.path.exists(args.batch_list):
            print(f"Error: List file not found: {args.batch_list}")
            sys.exit(1)
        
        print(f"Loading video list from: {args.batch_list}")
        batch.add_from_list(args.batch_list)
    
    elif args.batch_files:
        # Process multiple files
        for video_path in args.batch_files:
            if os.path.exists(video_path):
                batch.add_video(video_path)
            else:
                print(f"Warning: Video not found, skipping: {video_path}")
    
    # Check if any videos were added
    status = batch.get_queue_status()
    if status['total'] == 0:
        print("Error: No valid videos found to process!")
        sys.exit(1)
    
    print(f"\nQueue: {status['total']} videos ready to process")
    print()
    
    # Process all videos
    report = batch.process_all(
        continue_on_error=not args.stop_on_error,
        save_report=not args.no_report
    )
    
    # Return success if all completed
    return report['summary']['failed'] == 0


def main():
    parser = argparse.ArgumentParser(
        description='Upscale videos using AI super-resolution (Single or Batch mode)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # SINGLE VIDEO MODE:
  # Upscale video 4x using default model
  python main.py input.mp4
  
  # Upscale with specific scale and model
  python main.py input.mp4 -s 2 -m RealESRGAN_x2plus
  
  # Upscale anime video
  python main.py anime.mp4 -m RealESRGAN_x4plus_anime_6B
  
  # Custom output path
  python main.py input.mp4 -o output.mp4

  # BATCH MODE:
  # Process all videos in a directory
  python main.py --batch-dir ./videos/
  
  # Process directory recursively
  python main.py --batch-dir ./videos/ --recursive
  
  # Process videos from a list file (one path per line)
  python main.py --batch-list videos.txt
  
  # Process multiple specific videos
  python main.py --batch-files video1.mp4 video2.mp4 video3.mp4
        """
    )
    
    # Input arguments (mutually exclusive groups for different modes)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('input', nargs='?', help='Input video file path (single mode)')
    input_group.add_argument('--batch-dir', help='Process all videos in directory')
    input_group.add_argument('--batch-list', help='Process videos from list file')
    input_group.add_argument('--batch-files', nargs='+', help='Process multiple video files')
    
    # Output options
    parser.add_argument('-o', '--output', help='Output video file path (single mode only)')
    parser.add_argument('--output-dir', help='Output directory for batch mode (default: ./output/)')
    
    # Processing options
    parser.add_argument('-s', '--scale', type=int, default=4, 
                       choices=[2, 4], help='Upscaling factor (default: 4)')
    parser.add_argument('-m', '--model', default='RealESRGAN_x4plus',
                       choices=list(MODEL_URLS.keys()),
                       help='AI model to use (default: RealESRGAN_x4plus)')
    parser.add_argument('--no-gpu', action='store_true',
                       help='Disable GPU acceleration')
    parser.add_argument('--no-audio', action='store_true',
                       help='Remove audio from output')
    parser.add_argument('--temp-dir', help='Custom temporary directory')
    
    # Batch options
    parser.add_argument('--recursive', action='store_true',
                       help='Process directories recursively (batch mode)')
    parser.add_argument('--extensions', default='.mp4,.avi,.mkv,.mov,.webm',
                       help='File extensions to process (comma-separated, batch mode)')
    parser.add_argument('--stop-on-error', action='store_true',
                       help='Stop batch processing if one video fails')
    parser.add_argument('--no-report', action='store_true',
                       help='Disable JSON report generation (batch mode)')
    
    parser.add_argument('-v', '--version', action='version', version='%(prog)s 1.1.0')
    
    args = parser.parse_args()
    
    # Determine mode and process
    if args.batch_dir or args.batch_list or args.batch_files:
        # Batch mode
        success = process_batch(args)
    else:
        # Single video mode
        success = process_single_video(args)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
