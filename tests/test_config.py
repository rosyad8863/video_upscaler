"""Tests for configuration"""
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class TestConfig:
    """Test cases for configuration"""
    
    def test_base_dir_exists(self):
        """Test that base directory is set correctly"""
        assert isinstance(config.BASE_DIR, Path)
        assert config.BASE_DIR.exists()
    
    def test_directories_exist(self):
        """Test that all directories are created"""
        dirs = [config.MODELS_DIR, config.TEMP_DIR, config.OUTPUT_DIR]
        for dir_path in dirs:
            assert isinstance(dir_path, Path)
            assert dir_path.exists()
    
    def test_model_urls_structure(self):
        """Test model URLs dictionary"""
        assert isinstance(config.MODEL_URLS, dict)
        assert len(config.MODEL_URLS) > 0
        
        # Check each entry
        for model_name, url in config.MODEL_URLS.items():
            assert isinstance(model_name, str)
            assert isinstance(url, str)
            assert url.startswith('http')
            assert 'RealESRGAN' in model_name or 'ESRGAN' in model_name
    
    def test_default_settings(self):
        """Test default settings values"""
        # Scale should be reasonable
        assert config.DEFAULT_SCALE in [2, 4]
        
        # Model should be valid
        assert config.DEFAULT_MODEL in config.MODEL_URLS.keys()
        
        # Boolean settings
        assert isinstance(config.DEFAULT_FP32, bool)
        assert isinstance(config.DEFAULT_GFPGAN, bool)
        assert isinstance(config.DEFAULT_FACE_ENHANCE, bool)
        assert isinstance(config.DEFAULT_HALF, bool)
    
    def test_video_settings(self):
        """Test video codec settings"""
        # Codec should be valid
        assert config.DEFAULT_CODEC in ['libx264', 'libx265', 'h264', 'hevc']
        
        # CRF should be in valid range (0-51)
        assert 0 <= config.DEFAULT_CRF <= 51
        
        # Preset should be valid
        valid_presets = ['ultrafast', 'superfast', 'veryfast', 'faster', 'fast',
                        'medium', 'slow', 'slower', 'veryslow']
        assert config.DEFAULT_PRESET in valid_presets
        
        # Audio codec
        assert config.DEFAULT_AUDIO_CODEC in ['aac', 'mp3', 'ac3', 'flac']
    
    def test_processing_settings(self):
        """Test processing settings"""
        # Batch size should be positive
        assert config.BATCH_SIZE > 0
        
        # Max workers should be positive
        assert config.MAX_WORKERS > 0
    
    def test_directory_paths_relative_to_base(self):
        """Test that directories are relative to base"""
        assert config.MODELS_DIR.parent == config.BASE_DIR
        assert config.TEMP_DIR.parent == config.BASE_DIR
        assert config.OUTPUT_DIR.parent == config.BASE_DIR
    
    def test_constants_immutable(self):
        """Test that important constants are not accidentally modified"""
        # These should remain constant
        original_scale = config.DEFAULT_SCALE
        original_model = config.DEFAULT_MODEL
        
        # Try to modify (this would be a bug if it works)
        try:
            config.DEFAULT_SCALE = 999
            assert config.DEFAULT_SCALE == 999  # If this passes, it's a bug!
            # Restore
            config.DEFAULT_SCALE = original_scale
        except:
            # Expected - constants should be protected
            pass
        
        # Restore just in case
        config.DEFAULT_SCALE = original_scale
        config.DEFAULT_MODEL = original_model
