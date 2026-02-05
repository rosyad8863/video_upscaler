#!/usr/bin/env python3
"""
Video Upscaler - Gradio Web Interface
AI-powered video upscaling using Real-ESRGAN
"""

import sys
from pathlib import Path

# Add pylibs to path ONLY if not in a virtual environment
# (venv has its own packages that should take priority)
PYLIBS_PATH = Path("D:/pylibs")
if PYLIBS_PATH.exists() and sys.prefix == sys.base_prefix:
    sys.path.insert(0, str(PYLIBS_PATH))

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
import tempfile
import shutil
import os
from datetime import datetime

from src.upscaler import VideoUpscaler
from src.batch_processor import BatchProcessor
from config import OUTPUT_DIR, MODEL_URLS

import cv2
import numpy as np
import logging
import io
from threading import Lock

# Global log storage
log_buffer = io.StringIO()
log_lock = Lock()

# Global flag for stopping process
stop_processing = False

# Custom handler to capture logs for web display
class WebLogHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            with log_lock:
                log_buffer.write(msg + "\n")
        except Exception:
            pass

# Setup logging to capture to buffer
web_handler = WebLogHandler()
web_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S'))
logging.getLogger().addHandler(web_handler)
logging.getLogger().setLevel(logging.INFO)

# Also add handler to src modules
for logger_name in ['src.upscaler', 'src.video_handler', 'src.frame_processor', 'src.onnx_upscaler', 'src.batch_processor']:
    logger = logging.getLogger(logger_name)
    logger.addHandler(web_handler)
    logger.setLevel(logging.INFO)


def get_logs():
    """Get current log buffer contents"""
    with log_lock:
        return log_buffer.getvalue()


def clear_logs():
    """Clear log buffer"""
    global log_buffer
    with log_lock:
        log_buffer = io.StringIO()
    return ""


def stop_process():
    """Signal to stop the current processing"""
    global stop_processing
    stop_processing = True
    logging.info("⏹️ Stop requested - will stop after current frame...")
    return "⏹️ Stop requested..."


def reset_stop_flag():
    """Reset the stop flag before starting a new process"""
    global stop_processing
    stop_processing = False


def extract_frame_from_video(video_path, position_percent):
    """Extract a single frame from video at given position (0-100%)"""
    if video_path is None:
        return None
    
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_frame = int((position_percent / 100) * (total_frames - 1))
        target_frame = max(0, min(target_frame, total_frames - 1))
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # Convert BGR to RGB for Gradio
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        return None
    except Exception as e:
        print(f"Error extracting frame: {e}")
        return None


def compare_frames(original_video, upscaled_video, position_percent):
    """Extract and compare frames from both videos"""
    original_frame = extract_frame_from_video(original_video, position_percent)
    upscaled_frame = extract_frame_from_video(upscaled_video, position_percent)
    
    # Get video info for display
    info_text = ""
    if original_video:
        cap = cv2.VideoCapture(str(original_video))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        info_text += f"Original: {orig_w}x{orig_h}"
    
    if upscaled_video:
        cap = cv2.VideoCapture(str(upscaled_video))
        up_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        up_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        info_text += f" → Upscaled: {up_w}x{up_h}"
    
    # Return tuple for ImageSlider: (original, upscaled)
    # Also resize original to match upscaled for fair comparison
    slider_image = None
    if original_frame is not None and upscaled_frame is not None:
        # Resize original to match upscaled dimensions for visual comparison
        h, w = upscaled_frame.shape[:2]
        original_resized = cv2.resize(original_frame, (w, h), interpolation=cv2.INTER_CUBIC)
        slider_image = (original_resized, upscaled_frame)
    elif original_frame is not None:
        slider_image = (original_frame, original_frame)
    elif upscaled_frame is not None:
        slider_image = (upscaled_frame, upscaled_frame)
    
    return slider_image, original_frame, upscaled_frame, info_text


def upscale_single_video(video_file, scale, model_name, preserve_audio, progress=gr.Progress()):
    """Upscale a single video"""
    global stop_processing
    reset_stop_flag()
    
    if video_file is None:
        return None, "❌ Please upload a video file"
    
    def check_stop():
        return stop_processing
    
    try:
        # Create output path
        input_path = Path(video_file)
        output_name = f"{input_path.stem}_upscaled_x{scale}{input_path.suffix}"
        output_path = OUTPUT_DIR / output_name
        
        progress(0.1, desc="Initializing upscaler...")
        
        # Create upscaler with stop check callback
        upscaler = VideoUpscaler(
            input_path=str(video_file),
            output_path=str(output_path),
            scale=scale,
            model_name=model_name,
            use_gpu=False,  # CPU mode for compatibility
            preserve_audio=preserve_audio,
            stop_check=check_stop
        )
        
        progress(0.2, desc="Loading AI model...")
        
        # Run upscaling
        success = upscaler.upscale()
        
        if stop_processing:
            return None, "⏹️ Processing stopped by user"
        elif success:
            progress(1.0, desc="Complete!")
            file_size = output_path.stat().st_size / (1024 * 1024)  # MB
            return str(output_path), f"✅ Success! Output: {output_name} ({file_size:.2f} MB)"
        else:
            return None, "❌ Upscaling failed. Check console for details."
            
    except Exception as e:
        return None, f"❌ Error: {str(e)}"


def upscale_batch_videos(video_files, scale, model_name, preserve_audio, progress=gr.Progress()):
    """Upscale multiple videos"""
    if not video_files:
        return None, "❌ Please upload video files"
    
    try:
        progress(0.1, desc="Initializing batch processor...")
        
        # Create batch processor
        batch = BatchProcessor(
            scale=scale,
            model_name=model_name,
            use_gpu=False,
            preserve_audio=preserve_audio,
            output_dir=str(OUTPUT_DIR)
        )
        
        # Add videos
        for video in video_files:
            batch.add_video(str(video))
        
        progress(0.2, desc=f"Processing {len(video_files)} videos...")
        
        # Process all
        report = batch.process_all(continue_on_error=True, save_report=True)
        
        progress(1.0, desc="Complete!")
        
        # Get output files
        output_files = []
        for job in batch.jobs:
            if job.status == "completed" and Path(job.output_path).exists():
                output_files.append(job.output_path)
        
        summary = f"""
✅ Batch Complete!
- Total: {report['summary']['total']}
- Success: {report['summary']['completed']}
- Failed: {report['summary']['failed']}
        """
        
        return output_files, summary.strip()
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"


def get_output_files():
    """List all output files"""
    files = list(OUTPUT_DIR.glob("*.mp4")) + list(OUTPUT_DIR.glob("*.mkv")) + list(OUTPUT_DIR.glob("*.avi"))
    return sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)


def download_selected_file(file_path):
    """Return file for download"""
    if file_path and Path(file_path).exists():
        return file_path
    return None


# Custom CSS
custom_css = """
.gradio-container {
    max-width: 1600px !important;
}
.output-video {
    max-height: 400px;
}
.log-panel textarea {
    font-family: 'Consolas', 'Monaco', monospace !important;
    font-size: 12px !important;
    background-color: #1a1a2e !important;
    color: #00ff88 !important;
}
footer {
    display: none !important;
}
"""

# Create Gradio interface
with gr.Blocks(title="Video Upscaler AI") as app:
    
    gr.Markdown("""
    # 🎬 Video Upscaler AI
    ### Upscale videos using Real-ESRGAN neural network
    """)
    
    with gr.Row():
        # Main content area (left side)
        with gr.Column(scale=3):
            with gr.Tabs():
                # Single Video Tab
                with gr.Tab("📹 Single Video"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            single_input = gr.Video(label="Upload Video", height=300)
                            
                            with gr.Row():
                                single_scale = gr.Radio(
                                    choices=[2, 4],
                                    value=4,
                                    label="Scale Factor",
                                    info="2x faster, 4x better quality"
                                )
                                single_model = gr.Dropdown(
                                    choices=list(MODEL_URLS.keys()),
                                    value="RealESRGAN_x4plus",
                                    label="AI Model",
                                    info="Use anime model for cartoons"
                                )
                            
                            single_audio = gr.Checkbox(value=True, label="Preserve Audio")
                            with gr.Row():
                                single_btn = gr.Button("🚀 Upscale Video", variant="primary", size="lg")
                                stop_btn = gr.Button("⏹️ Stop", variant="stop", size="lg")
                        
                        with gr.Column(scale=1):
                            single_output = gr.Video(label="Upscaled Video", height=300)
                            single_status = gr.Textbox(label="Status", interactive=False)
                    
                    single_btn.click(
                        fn=upscale_single_video,
                        inputs=[single_input, single_scale, single_model, single_audio],
                        outputs=[single_output, single_status]
                    )
                    stop_btn.click(
                        fn=stop_process,
                        inputs=[],
                        outputs=[single_status]
                    )
                
                # Batch Processing Tab
                with gr.Tab("📁 Batch Processing"):
                    with gr.Row():
                        with gr.Column():
                            batch_input = gr.File(
                                label="Upload Multiple Videos",
                                file_count="multiple",
                                file_types=["video"],
                                height=200
                            )
                            
                            with gr.Row():
                                batch_scale = gr.Radio(
                                    choices=[2, 4],
                                    value=4,
                                    label="Scale Factor"
                                )
                                batch_model = gr.Dropdown(
                                    choices=list(MODEL_URLS.keys()),
                                    value="RealESRGAN_x4plus",
                                    label="AI Model"
                                )
                            
                            batch_audio = gr.Checkbox(value=True, label="Preserve Audio")
                            batch_btn = gr.Button("🚀 Process All Videos", variant="primary", size="lg")
                        
                        with gr.Column():
                            batch_output = gr.File(label="Output Files", file_count="multiple")
                            batch_status = gr.Textbox(label="Status", lines=5, interactive=False)
                    
                    batch_btn.click(
                        fn=upscale_batch_videos,
                        inputs=[batch_input, batch_scale, batch_model, batch_audio],
                        outputs=[batch_output, batch_status]
                    )
                
                # Output Files Tab
                with gr.Tab("📂 Output Files"):
                    gr.Markdown("### All processed videos are saved in the `output/` folder")
                    
                    with gr.Row():
                        refresh_btn = gr.Button("🔄 Refresh List")
                        open_folder_btn = gr.Button("📁 Open Output Folder")
                    
                    output_list = gr.Dataframe(
                        headers=["Filename", "Size (MB)", "Modified"],
                        label="Output Files"
                    )
                    
                    def list_outputs():
                        files = get_output_files()
                        data = []
                        for f in files[:20]:  # Show last 20
                            size = f.stat().st_size / (1024 * 1024)
                            mtime = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                            data.append([f.name, f"{size:.2f}", mtime])
                        return data
                    
                    def open_output_folder():
                        os.startfile(str(OUTPUT_DIR))
                        return "📂 Opened output folder"
                    
                    refresh_btn.click(fn=list_outputs, outputs=[output_list])
                    open_folder_btn.click(fn=open_output_folder, outputs=[gr.Textbox(visible=False)])
                    
                    # Load on start
                    app.load(fn=list_outputs, outputs=[output_list])
                
                # Compare Tab
                with gr.Tab("🔍 Compare"):
                    gr.Markdown("### Compare Original vs Upscaled Video")
                    gr.Markdown("Upload both videos, extract frames, then drag the slider to compare quality.")
                    
                    with gr.Row():
                        with gr.Column():
                            compare_original = gr.Video(label="📹 Original Video", height=200)
                        with gr.Column():
                            compare_upscaled = gr.Video(label="✨ Upscaled Video", height=200)
                    
                    with gr.Row():
                        frame_slider = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=50,
                            step=1,
                            label="Frame Position (%)",
                            info="0% = start, 50% = middle, 100% = end"
                        )
                        compare_btn = gr.Button("📸 Extract & Compare Frames", variant="primary", size="lg")
                    
                    resolution_info = gr.Textbox(label="Resolution", interactive=False)
                    
                    gr.Markdown("### 🔀 Interactive Comparison (Drag the divider)")
                    comparison_slider = gr.ImageSlider(
                        label="← Original | Upscaled →",
                        type="numpy"
                    )
                    
                    gr.Markdown("### Individual Frames")
                    with gr.Row():
                        with gr.Column():
                            original_frame = gr.Image(label="Original Frame", height=250)
                        with gr.Column():
                            upscaled_frame = gr.Image(label="Upscaled Frame", height=250)
                    
                    compare_btn.click(
                        fn=compare_frames,
                        inputs=[compare_original, compare_upscaled, frame_slider],
                        outputs=[comparison_slider, original_frame, upscaled_frame, resolution_info]
                    )
                    
                    # Auto-extract on slider change
                    frame_slider.release(
                        fn=compare_frames,
                        inputs=[compare_original, compare_upscaled, frame_slider],
                        outputs=[comparison_slider, original_frame, upscaled_frame, resolution_info]
                    )
        
        # Log panel (right side)
        with gr.Column(scale=1, elem_classes=["log-panel"]):
            gr.Markdown("### 📋 Processing Log")
            log_display = gr.Textbox(
                label="",
                lines=25,
                max_lines=30,
                interactive=False,
                show_label=False,
                placeholder="Logs will appear here during processing..."
            )
            
            # Timer for real-time log updates (every 2 seconds)
            log_timer = gr.Timer(value=2)
            log_timer.tick(fn=get_logs, outputs=[log_display])
            
            with gr.Row():
                refresh_log_btn = gr.Button("🔄 Refresh", size="sm")
                clear_log_btn = gr.Button("🗑️ Clear", size="sm")
            
            refresh_log_btn.click(fn=get_logs, outputs=[log_display])
            clear_log_btn.click(fn=clear_logs, outputs=[log_display])
    
    gr.Markdown("""
    ---
    **Tips:**
    - Use **4x scale** for maximum quality (slower)
    - Use **2x scale** for faster processing
    - Use **RealESRGAN_x4plus_anime_6B** for anime/cartoon videos
    - Processing time depends on video length and resolution
    """)


if __name__ == "__main__":
    print("=" * 50)
    print("Video Upscaler - Web Interface")
    print("=" * 50)
    print(f"Output folder: {OUTPUT_DIR}")
    print()
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )

