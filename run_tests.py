#!/usr/bin/env python3
"""
Test runner for Video Upscaler

Usage:
    # Run all tests
    python run_tests.py

    # Run with coverage
    python run_tests.py --coverage

    # Run specific test file
    python run_tests.py --file test_video_handler.py

    # Run tests matching pattern
    python run_tests.py --keyword upscale

    # Run with verbose output
    python run_tests.py --verbose

    # Run tests requiring FFmpeg
    python run_tests.py --ffmpeg

    # Run slow tests only
    python run_tests.py --slow
"""

import subprocess
import sys
import argparse
from pathlib import Path


def run_tests(args):
    """Run pytest with specified arguments"""
    
    cmd = [sys.executable, '-m', 'pytest']
    
    # Add test directory
    cmd.append('tests/')
    
    # Add verbosity
    if args.verbose:
        cmd.append('-v')
    else:
        cmd.append('-v')  # Always verbose for better output
    
    # Add coverage
    if args.coverage:
        cmd.extend(['--cov=src', '--cov-report=term-missing'])
    
    # Add specific file
    if args.file:
        cmd.append(f'tests/{args.file}')
    
    # Add keyword filter
    if args.keyword:
        cmd.extend(['-k', args.keyword])
    
    # Add markers
    markers = []
    if args.slow:
        markers.append('slow')
    if args.ffmpeg:
        markers.append('ffmpeg')
    if args.gpu:
        markers.append('gpu')
    
    if markers:
        cmd.extend(['-m', ' or '.join(markers)])
    else:
        # Skip slow and gpu tests by default
        cmd.extend(['-m', 'not slow and not gpu'])
    
    # Stop on first failure
    if args.failfast:
        cmd.append('-x')
    
    print("=" * 60)
    print("Running Video Upscaler Tests")
    print("=" * 60)
    print(f"Command: {' '.join(cmd)}")
    print("=" * 60)
    print()
    
    # Run tests
    result = subprocess.run(cmd)
    
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description='Run Video Upscaler tests',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all tests
  python run_tests.py

  # Run with coverage report
  python run_tests.py --coverage

  # Run specific test file
  python run_tests.py --file test_video_handler.py

  # Run tests matching keyword
  python run_tests.py --keyword upscale

  # Run all tests including slow ones
  python run_tests.py --slow

  # Run FFmpeg tests only
  python run_tests.py --ffmpeg

  # Run with maximum verbosity
  python run_tests.py --verbose
        """
    )
    
    parser.add_argument('--coverage', action='store_true',
                       help='Generate coverage report')
    parser.add_argument('--file', type=str,
                       help='Run specific test file')
    parser.add_argument('--keyword', '-k', type=str,
                       help='Run tests matching keyword')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--failfast', '-x', action='store_true',
                       help='Stop on first failure')
    parser.add_argument('--slow', action='store_true',
                       help='Include slow tests')
    parser.add_argument('--ffmpeg', action='store_true',
                       help='Include FFmpeg tests')
    parser.add_argument('--gpu', action='store_true',
                       help='Include GPU tests')
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path('tests').exists():
        print("Error: tests directory not found!")
        print("Please run this script from the video_upscaler directory.")
        sys.exit(1)
    
    # Run tests
    exit_code = run_tests(args)
    
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
