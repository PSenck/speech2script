"""
Modern Audio Recorder & Whisper Transcriber
A professional-grade audio recording and transcription application
with a modern UI and robust functionality.
"""

import os
import sys
import json
import logging
import threading
import multiprocessing
import queue
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
import sounddevice as sd
import numpy as np
import soundfile as sf
from pydub import AudioSegment
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Configure logging with UTF-8 encoding for Windows emoji support
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('audio_recorder.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configure pydub and Whisper to use local ffmpeg if available
def setup_ffmpeg():
    """Configure pydub and Whisper to use local ffmpeg installation (cross-platform)."""
    from pydub import AudioSegment

    # Detect platform and set folder and executable names
    is_windows = sys.platform.startswith('win')
    platform_folder = "ffmpeg_win" if is_windows else "ffmpeg_linux"
    ffmpeg_name = "ffmpeg.exe" if is_windows else "ffmpeg"
    ffprobe_name = "ffprobe.exe" if is_windows else "ffprobe"

    # Check for platform-specific local ffmpeg in project directory
    script_dir = Path(__file__).parent
    local_ffmpeg_bin = script_dir / platform_folder / "bin"
    local_ffmpeg = local_ffmpeg_bin / ffmpeg_name
    local_ffprobe = local_ffmpeg_bin / ffprobe_name

    if local_ffmpeg.exists():
        logger.info(f"Using local ffmpeg for {sys.platform}: {local_ffmpeg}")

        # Configure pydub
        AudioSegment.converter = str(local_ffmpeg)
        if local_ffprobe.exists():
            AudioSegment.ffprobe = str(local_ffprobe)

        # Add ffmpeg to PATH for Whisper (which also needs ffmpeg)
        ffmpeg_bin_path = str(local_ffmpeg_bin.absolute())
        if ffmpeg_bin_path not in os.environ.get('PATH', ''):
            os.environ['PATH'] = ffmpeg_bin_path + os.pathsep + os.environ.get('PATH', '')
            logger.info(f"Added ffmpeg to PATH for Whisper: {ffmpeg_bin_path}")

        return True
    else:
        logger.info(f"Local ffmpeg not found in '{platform_folder}'. Will use system ffmpeg if available.")
        return False

# Setup ffmpeg
setup_ffmpeg()

# Constants
SAMPLE_RATE = 44100
CHANNELS = 1
WAVEFORM_WINDOW = 5  # seconds to display
CONFIG_FILE = "config.json"

# Default configuration
DEFAULT_CONFIG = {
    "theme": "dark",
    "whisper_model": "small",
    "audio_format": "mp3",
    "sample_rate": SAMPLE_RATE,
    "base_folder": "audio_inputs",
    "results_folder": "results"
}


class Config:
    """Configuration manager for the application."""

    def __init__(self, config_file: str = CONFIG_FILE):
        self.config_file = config_file
        self.config = self.load()

    def load(self) -> dict:
        """Load configuration from file or create default."""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    logger.info(f"Loaded configuration from {self.config_file}")
                    return {**DEFAULT_CONFIG, **config}
            except Exception as e:
                logger.error(f"Error loading config: {e}")
                return DEFAULT_CONFIG.copy()
        return DEFAULT_CONFIG.copy()

    def save(self):
        """Save configuration to file."""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            logger.info(f"Saved configuration to {self.config_file}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")

    def get(self, key: str, default=None):
        """Get configuration value."""
        return self.config.get(key, default)

    def set(self, key: str, value):
        """Set configuration value."""
        self.config[key] = value
        self.save()


class AudioRecorder:
    """Handles audio recording with proper buffering and threading."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS):
        self.sample_rate = sample_rate
        self.channels = channels
        self.stream: Optional[sd.InputStream] = None
        self.is_recording = False
        self.is_paused = False
        self.audio_buffer = np.empty((0, channels), dtype=np.float32)
        self.audio_queue = queue.Queue()
        self.lock = threading.Lock()
        self.level_callback: Optional[Callable] = None
        self.current_level = 0.0

    def audio_callback(self, indata, frames, time, status):
        """Callback for audio stream."""
        if status:
            logger.warning(f"Audio callback status: {status}")

        if self.is_recording and not self.is_paused:
            # Add to buffer
            with self.lock:
                self.audio_buffer = np.vstack((self.audio_buffer, indata.copy()))

            # Calculate audio level (RMS)
            level = np.sqrt(np.mean(indata**2))
            self.current_level = float(level)

            # Put data in queue for waveform updates
            self.audio_queue.put(indata.copy())

    def start(self) -> bool:
        """Start recording."""
        try:
            self.is_recording = True
            self.is_paused = False
            self.audio_buffer = np.empty((0, self.channels), dtype=np.float32)

            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                callback=self.audio_callback,
                blocksize=2048
            )
            self.stream.start()
            logger.info("Recording started")
            return True
        except Exception as e:
            logger.error(f"Error starting recording: {e}")
            self.is_recording = False
            return False

    def pause(self):
        """Pause recording."""
        self.is_paused = True
        logger.info("Recording paused")

    def resume(self):
        """Resume recording."""
        self.is_paused = False
        logger.info("Recording resumed")

    def stop(self):
        """Stop recording."""
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        logger.info("Recording stopped")

    def get_audio_data(self) -> np.ndarray:
        """Get the recorded audio data."""
        with self.lock:
            return self.audio_buffer.copy()

    def get_duration(self) -> float:
        """Get duration of recorded audio in seconds."""
        if self.audio_buffer.shape[0] == 0:
            return 0.0
        return self.audio_buffer.shape[0] / self.sample_rate

    def clear_buffer(self):
        """Clear the audio buffer."""
        with self.lock:
            self.audio_buffer = np.empty((0, self.channels), dtype=np.float32)
        # Clear the queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break


class WhisperTranscriber:
    """Handles Whisper model loading and transcription with lazy loading."""

    # Available Whisper models (in order of size)
    AVAILABLE_MODELS = ["tiny", "base", "small", "medium", "large"]

    def __init__(self, model_name: str = "small"):
        self.model_name = model_name
        self.model = None
        self.is_loading = False
        self.is_loaded = False

    def change_model(self, new_model_name: str):
        """Change the Whisper model (unloads current model)."""
        if new_model_name == self.model_name and self.is_loaded:
            logger.info(f"Model '{new_model_name}' is already loaded")
            return True

        logger.info(f"Changing model from '{self.model_name}' to '{new_model_name}'")
        self.model_name = new_model_name
        self.model = None
        self.is_loaded = False
        self.is_loading = False
        return True

    def load_model(self, progress_callback: Optional[Callable] = None):
        """Load Whisper model (lazy loading)."""
        if self.is_loaded:
            return True, None

        if self.is_loading:
            logger.warning("Model is already loading")
            return False, "Model is already loading"

        try:
            self.is_loading = True
            if progress_callback:
                progress_callback(f"Loading Whisper model '{self.model_name}'...")

            logger.info(f"Loading Whisper model: {self.model_name}")
            import whisper
            self.model = whisper.load_model(self.model_name)
            self.is_loaded = True
            self.is_loading = False

            if progress_callback:
                progress_callback("Model loaded successfully!")

            logger.info(f"Whisper model '{self.model_name}' loaded successfully")
            return True, None
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error loading Whisper model '{self.model_name}': {error_msg}")
            self.is_loading = False
            self.is_loaded = False
            if progress_callback:
                progress_callback(f"Error loading model: {error_msg}")
            return False, error_msg

    def transcribe(self, audio_path: str, progress_callback: Optional[Callable] = None) -> tuple[Optional[str], Optional[str]]:
        """Transcribe audio file. Returns (transcription_text, error_message)."""
        if not self.is_loaded:
            if progress_callback:
                progress_callback("Loading model first...")
            success, error_msg = self.load_model(progress_callback)
            if not success:
                return None, error_msg

        try:
            if progress_callback:
                progress_callback(f"Transcribing {Path(audio_path).name}...")

            logger.info(f"Transcribing: {audio_path}")
            result = self.model.transcribe(audio_path)

            if progress_callback:
                progress_callback("Transcription complete!")

            return result['text'], None
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error transcribing audio: {error_msg}")
            if progress_callback:
                progress_callback(f"Error: {error_msg}")
            return None, error_msg


# Standalone functions for multiprocessing
def transcribe_audio_to_buffer(audio_path: str, buffer_path: str, model_name: str) -> tuple[bool, Optional[str]]:
    """
    Standalone function to transcribe audio to buffer file.
    Used with multiprocessing for cancellable transcription.
    Returns: (success: bool, error_message: Optional[str])
    """
    try:
        import whisper

        # Load model in subprocess
        logger.info(f"[Process] Loading Whisper model '{model_name}'...")
        model = whisper.load_model(model_name)

        # Transcribe
        logger.info(f"[Process] Transcribing: {audio_path}")
        result = model.transcribe(audio_path)
        text = result['text']

        # Write to buffer
        Path(buffer_path).write_text(text, encoding='utf-8')
        logger.info(f"[Process] Transcription complete, saved to buffer")

        return True, None

    except Exception as e:
        error_msg = str(e)
        logger.error(f"[Process] Transcription error: {error_msg}")
        return False, error_msg


class ModernAudioApp(ctk.CTk):
    """Main application window with modern UI."""

    def __init__(self):
        super().__init__()

        # Configuration
        self.config = Config()

        # Initialize components
        self.recorder = AudioRecorder(
            sample_rate=self.config.get("sample_rate", SAMPLE_RATE),
            channels=CHANNELS
        )
        self.transcriber = WhisperTranscriber(
            model_name=self.config.get("whisper_model", "small")
        )

        # Paths
        self.base_folder = Path(self.config.get("base_folder", "audio_inputs"))
        self.results_folder = Path(self.config.get("results_folder", "results"))
        self.base_folder.mkdir(exist_ok=True)
        self.results_folder.mkdir(exist_ok=True)

        # UI State
        self.is_recording = False
        self.is_paused = False
        self.current_category = None

        # Buffer and filename tracking
        self.buffer_file = Path("audio_transcription.txt")
        self.current_filename = None  # Remembers loaded filename for re-save
        self.buffer_from_current_recording = False  # Track if buffer is from current recording

        # Transcription process tracking
        self.transcription_process = None  # Track active transcription process

        # Setup UI
        self.setup_window()
        self.setup_ui()

        # Start update loops
        self.update_waveform()
        self.update_recording_time()

        logger.info("Application initialized")

    def setup_window(self):
        """Configure main window."""
        self.title("Audio Recorder & Transcriber Pro")
        self.geometry("900x850")  # Increased height for scope section

        # Set theme
        ctk.set_appearance_mode(self.config.get("theme", "dark"))
        ctk.set_default_color_theme("blue")

        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)  # Waveform expands

    def setup_ui(self):
        """Setup all UI components."""
        # Top row: Category and Model sections side by side
        self.create_top_sections()

        # Waveform
        self.create_waveform()

        # Controls
        self.create_controls()

        # Scope section (transcription viewer)
        self.create_scope_section()

        # Status bar
        self.create_status_bar()

    def create_top_sections(self):
        """Create category and model sections side by side."""
        # Container frame for both sections
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        container.grid_columnconfigure(0, weight=1)
        container.grid_columnconfigure(1, weight=1)

        # LEFT: Category section
        category_frame = ctk.CTkFrame(container, corner_radius=10)
        category_frame.grid(row=0, column=0, padx=(0, 5), sticky="nsew")

        # Category label
        cat_label = ctk.CTkLabel(category_frame, text="Category:", font=ctk.CTkFont(size=14, weight="bold"))
        cat_label.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="w")

        # Category dropdown
        self.category_var = tk.StringVar()
        self.category_dropdown = ctk.CTkOptionMenu(
            category_frame,
            variable=self.category_var,
            values=self.get_categories(),
            width=180
        )
        self.category_dropdown.grid(row=0, column=1, padx=10, pady=(15, 5))

        # Set initial value
        categories = self.get_categories()
        if categories:
            self.category_var.set(categories[0])

        # Create category button
        create_btn = ctk.CTkButton(
            category_frame,
            text="➕ New",
            command=self.create_category,
            width=80
        )
        create_btn.grid(row=0, column=2, padx=5, pady=(15, 5))

        # Refresh button
        refresh_btn = ctk.CTkButton(
            category_frame,
            text="↻",
            command=self.refresh_categories,
            width=40
        )
        refresh_btn.grid(row=0, column=3, padx=(0, 15), pady=(15, 5))

        # Category info label
        cat_info = ctk.CTkLabel(
            category_frame,
            text="Organize your recordings",
            font=ctk.CTkFont(size=10),
            text_color="#888888"
        )
        cat_info.grid(row=1, column=0, columnspan=4, padx=15, pady=(0, 15))

        # RIGHT: Model selection section
        model_frame = ctk.CTkFrame(container, corner_radius=10)
        model_frame.grid(row=0, column=1, padx=(5, 0), sticky="nsew")

        # Model label
        model_label = ctk.CTkLabel(model_frame, text="Whisper Model:", font=ctk.CTkFont(size=14, weight="bold"))
        model_label.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="w")

        # Model dropdown
        self.model_var = tk.StringVar(value=self.config.get("whisper_model", "small"))
        self.model_dropdown = ctk.CTkOptionMenu(
            model_frame,
            variable=self.model_var,
            values=WhisperTranscriber.AVAILABLE_MODELS,
            command=self.on_model_changed,
            width=180
        )
        self.model_dropdown.grid(row=0, column=1, padx=10, pady=(15, 5), columnspan=2)

        # Model info label
        model_info = ctk.CTkLabel(
            model_frame,
            text="tiny: fastest • small: balanced • large: best quality",
            font=ctk.CTkFont(size=10),
            text_color="#888888"
        )
        model_info.grid(row=1, column=0, columnspan=3, padx=15, pady=(0, 15))

    def create_waveform(self):
        """Create waveform visualization."""
        frame = ctk.CTkFrame(self, corner_radius=10)
        frame.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")

        # Title
        title = ctk.CTkLabel(frame, text="Live Waveform", font=ctk.CTkFont(size=14, weight="bold"))
        title.pack(pady=(15, 5))

        # Matplotlib figure
        self.fig = Figure(figsize=(8, 3), dpi=100)
        self.fig.patch.set_facecolor('#2b2b2b' if self.config.get("theme") == "dark" else '#ffffff')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1f1f1f' if self.config.get("theme") == "dark" else '#f0f0f0')
        self.ax.set_ylim([-1, 1])
        self.ax.set_xlim([0, SAMPLE_RATE * WAVEFORM_WINDOW])
        self.ax.set_xlabel('Samples', color='white' if self.config.get("theme") == "dark" else 'black')
        self.ax.set_ylabel('Amplitude', color='white' if self.config.get("theme") == "dark" else 'black')
        self.ax.tick_params(colors='white' if self.config.get("theme") == "dark" else 'black')
        self.ax.grid(True, alpha=0.3)

        # Initial line
        self.waveform_line, = self.ax.plot([], [], color='#1f8fff', linewidth=0.5)

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def create_controls(self):
        """Create control buttons."""
        frame = ctk.CTkFrame(self, corner_radius=10)
        frame.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        # Recording controls
        rec_frame = ctk.CTkFrame(frame, fg_color="transparent")
        rec_frame.pack(pady=15)

        self.start_btn = ctk.CTkButton(
            rec_frame,
            text="⏺️ Start Recording",
            command=self.start_recording,
            width=150,
            height=40,
            fg_color="#28a745",
            hover_color="#218838"
        )
        self.start_btn.grid(row=0, column=0, padx=5)

        self.pause_btn = ctk.CTkButton(
            rec_frame,
            text="⏸️ Pause",
            command=self.pause_recording,
            width=120,
            height=40,
            state="disabled"
        )
        self.pause_btn.grid(row=0, column=1, padx=5)

        self.stop_btn = ctk.CTkButton(
            rec_frame,
            text="⏹️ Stop",
            command=self.stop_recording,
            width=120,
            height=40,
            fg_color="#dc3545",
            hover_color="#c82333",
            state="disabled"
        )
        self.stop_btn.grid(row=0, column=2, padx=5)

        # Duration display
        self.time_label = ctk.CTkLabel(
            rec_frame,
            text="Duration: 00:00",
            font=ctk.CTkFont(size=13),
            text_color="#888888"
        )
        self.time_label.grid(row=0, column=3, padx=15)

        # File operations
        file_frame = ctk.CTkFrame(frame, fg_color="transparent")
        file_frame.pack(pady=(0, 15))

        self.save_btn = ctk.CTkButton(
            file_frame,
            text="💾 Save & Transcribe",
            command=self.save_and_transcribe,
            width=200,
            height=40,
            state="disabled"
        )
        self.save_btn.grid(row=0, column=0, padx=5)

        self.load_btn = ctk.CTkButton(
            file_frame,
            text="📁 Load & Transcribe",
            command=self.load_and_transcribe,
            width=200,
            height=40
        )
        self.load_btn.grid(row=0, column=1, padx=5)

    def create_scope_section(self):
        """Create scope section for viewing transcription content."""
        frame = ctk.CTkFrame(self, corner_radius=10)
        frame.grid(row=3, column=0, padx=20, pady=10, sticky="ew")

        # Top bar with file label and buttons
        top_bar = ctk.CTkFrame(frame, fg_color="transparent")
        top_bar.pack(fill=tk.X, padx=15, pady=(15, 5))

        # Current file label
        self.scope_file_label = ctk.CTkLabel(
            top_bar,
            text="No file loaded",
            font=ctk.CTkFont(size=12),
            text_color="#888888"
        )
        self.scope_file_label.pack(side=tk.LEFT)

        # Buttons on the right
        btn_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        btn_frame.pack(side=tk.RIGHT)

        # Copy button
        self.copy_btn = ctk.CTkButton(
            btn_frame,
            text="📋 Copy",
            command=self.copy_scope_to_clipboard,
            width=100,
            height=30,
            state="disabled"
        )
        self.copy_btn.pack(side=tk.RIGHT, padx=5)

        # Save transcript button
        self.save_transcript_btn = ctk.CTkButton(
            btn_frame,
            text="💾 Save Transcript",
            command=self.save_transcript,
            width=140,
            height=30,
            state="disabled"
        )
        self.save_transcript_btn.pack(side=tk.RIGHT, padx=5)

        # Load transcript button
        load_scope_btn = ctk.CTkButton(
            btn_frame,
            text="📁 Load Transcript",
            command=self.load_file_to_scope,
            width=140,
            height=30
        )
        load_scope_btn.pack(side=tk.RIGHT, padx=5)

        # Text display area (scrollable, editable)
        self.scope_textbox = ctk.CTkTextbox(
            frame,
            height=120,
            wrap="word",
            font=ctk.CTkFont(size=12)
        )
        self.scope_textbox.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))
        # Keep editable - user can modify transcription before saving

    def create_status_bar(self):
        """Create status bar."""
        self.status_frame = ctk.CTkFrame(self, corner_radius=10, height=60)
        self.status_frame.grid(row=4, column=0, padx=20, pady=(10, 20), sticky="ew")

        self.status_label = ctk.CTkLabel(
            self.status_frame,
            text="Ready to record",
            font=ctk.CTkFont(size=12)
        )
        self.status_label.pack(side=tk.LEFT, padx=15, pady=15)

        self.progress_bar = ctk.CTkProgressBar(self.status_frame, width=200)
        self.progress_bar.pack(side=tk.RIGHT, padx=15, pady=15)
        self.progress_bar.set(0)
        self.progress_bar.pack_forget()  # Hide initially

    # Category management
    def get_categories(self) -> list:
        """Get list of categories."""
        try:
            return [d.name for d in self.base_folder.iterdir() if d.is_dir()]
        except Exception as e:
            logger.error(f"Error getting categories: {e}")
            return []

    def refresh_categories(self):
        """Refresh category dropdown."""
        categories = self.get_categories()
        self.category_dropdown.configure(values=categories)
        if categories and not self.category_var.get():
            self.category_var.set(categories[0])
        self.set_status("Categories refreshed")

    def create_category(self):
        """Create new category."""
        dialog = ctk.CTkInputDialog(
            text="Enter new category name:",
            title="Create Category"
        )
        name = dialog.get_input()

        if name:
            # Create folder in audio_inputs
            category_path = self.base_folder / name
            category_path.mkdir(exist_ok=True)

            # Also create folder in results
            results_category_path = self.results_folder / name
            results_category_path.mkdir(exist_ok=True)

            self.refresh_categories()
            self.category_var.set(name)
            self.set_status(f"Created category: {name}")
            logger.info(f"Created category: {name} in both audio_inputs and results")

    def on_model_changed(self, new_model: str):
        """Handle Whisper model selection change."""
        logger.info(f"User selected Whisper model: {new_model}")
        self.transcriber.change_model(new_model)
        self.config.set("whisper_model", new_model)
        self.set_status(f"Whisper model changed to: {new_model}")

    # Recording controls
    def stop_transcription(self):
        """Stop any running transcription process."""
        if self.transcription_process and self.transcription_process.is_alive():
            logger.info("Terminating active transcription process...")
            self.transcription_process.terminate()
            self.transcription_process.join(timeout=1.0)
            if self.transcription_process.is_alive():
                logger.warning("Process did not terminate, forcing kill...")
                self.transcription_process.kill()
                self.transcription_process.join()
            self.transcription_process = None
            logger.info("Transcription process terminated")
            self.hide_progress()

    def start_recording(self):
        """Start recording."""
        if not self.category_var.get():
            self.show_error("Please select or create a category first")
            return

        # Stop any running transcription
        self.stop_transcription()

        if self.recorder.start():
            self.is_recording = True
            self.is_paused = False
            self.start_btn.configure(state="disabled")
            self.pause_btn.configure(state="normal")
            self.stop_btn.configure(state="normal")
            self.save_btn.configure(state="disabled")
            self.set_status("🔴 Recording...")

    def pause_recording(self):
        """Pause/resume recording."""
        if self.is_paused:
            self.recorder.resume()
            self.is_paused = False
            self.pause_btn.configure(text="⏸️ Pause")
            self.set_status("🔴 Recording...")
        else:
            self.recorder.pause()
            self.is_paused = True
            self.pause_btn.configure(text="▶️ Resume")
            self.set_status("⏸️ Paused")

    def stop_recording(self):
        """Stop recording."""
        self.recorder.stop()
        self.is_recording = False
        self.is_paused = False
        self.start_btn.configure(state="normal")
        self.pause_btn.configure(state="disabled", text="⏸️ Pause")
        self.stop_btn.configure(state="disabled")
        self.save_btn.configure(state="normal")
        self.set_status(f"Recording stopped - Duration: {self.format_time(self.recorder.get_duration())}")

        # Auto-transcribe to buffer (no filename stored for new recordings)
        self.current_filename = None
        if self.recorder.get_duration() > 0:
            # Stop any running transcription first
            self.stop_transcription()

            # Save temp WAV and start transcription
            try:
                temp_wav = Path("temp_recording.wav")
                audio_data = self.recorder.get_audio_data()
                sf.write(str(temp_wav), audio_data, SAMPLE_RATE)

                # Start transcription in separate process
                self.show_progress()
                self.set_status("Transcribing audio to buffer...")

                self.transcription_process = multiprocessing.Process(
                    target=transcribe_audio_to_buffer,
                    args=(str(temp_wav), str(self.buffer_file), self.model_var.get()),
                    daemon=True
                )
                self.transcription_process.start()

                # Monitor process completion in thread
                threading.Thread(
                    target=self._monitor_auto_transcription,
                    args=(temp_wav,),
                    daemon=True
                ).start()

            except Exception as e:
                logger.error(f"Error starting auto-transcription: {e}")
                self.set_status(f"❌ Error: {e}")
                self.hide_progress()

    def _monitor_auto_transcription(self, temp_wav_path: Path):
        """Monitor auto-transcription process completion."""
        # Store local reference to process (in case it gets set to None by stop_transcription)
        process = self.transcription_process

        if not process:
            logger.warning("Auto-transcription process is None, cannot monitor")
            return

        try:
            # Wait for process to complete
            process.join()
            exit_code = process.exitcode

            # Clean up temp file
            if temp_wav_path.exists():
                temp_wav_path.unlink()

            # Check result
            if exit_code == 0 and self.buffer_file.exists():
                # Success
                self.buffer_from_current_recording = True
                logger.info(f"Auto-transcribed to buffer: {self.buffer_file}")

                # Load buffer into scope
                self.after(100, lambda: self.load_buffer_to_scope())
                self.set_status(f"✅ Transcription complete (in buffer)")
            elif exit_code == -15 or exit_code == -9:
                # Process was terminated (user started new action)
                logger.info("Auto-transcription was cancelled")
                self.set_status("Transcription cancelled")
            else:
                # Error
                error_msg = "Transcription process failed"
                logger.error(error_msg)
                self.set_status(f"❌ Auto-transcription failed")
                self.after(100, lambda: self.show_transcription_error(error_msg, None))

        except Exception as e:
            logger.error(f"Error monitoring auto-transcription: {e}")
            self.set_status(f"❌ Error: {e}")
        finally:
            self.transcription_process = None
            self.hide_progress()

    def save_and_transcribe(self):
        """Save recorded audio and transcribe."""
        if self.recorder.get_duration() == 0:
            self.show_error("No audio recorded")
            return

        # Stop any running transcription first
        self.stop_transcription()

        dialog = ctk.CTkInputDialog(
            text="Enter filename (without extension):",
            title="Save Recording"
        )
        filename = dialog.get_input()

        if not filename:
            return

        # Run in thread to avoid blocking UI
        threading.Thread(
            target=self._save_and_transcribe_thread,
            args=(filename,),
            daemon=True
        ).start()

    def _save_and_transcribe_thread(self, filename: str):
        """Thread function for saving and transcribing."""
        try:
            self.show_progress()
            self.set_status("Saving audio...")

            # Get category path
            category = self.category_var.get()
            category_path = self.base_folder / category
            category_path.mkdir(exist_ok=True)

            # Save as WAV temporarily
            wav_path = category_path / f"{filename}.wav"
            audio_data = self.recorder.get_audio_data()
            sf.write(str(wav_path), audio_data, SAMPLE_RATE)

            # Convert to MP3
            self.set_status("Converting to MP3...")
            mp3_path = category_path / f"{filename}.mp3"
            audio_segment = AudioSegment.from_wav(str(wav_path))
            audio_segment.export(str(mp3_path), format="mp3")
            wav_path.unlink()  # Delete WAV file

            logger.info(f"Saved audio: {mp3_path}")

            # Check if we can reuse buffer transcription
            text = None
            error = None
            if self.buffer_from_current_recording and self.buffer_file.exists():
                # Reuse buffer transcription (already transcribed after Stop)
                self.set_status("Using existing transcription from buffer...")
                text = self.buffer_file.read_text(encoding='utf-8')
                logger.info("Reused buffer transcription (avoiding redundant transcription)")
            else:
                # Transcribe
                self.set_status("Transcribing audio...")
                text, error = self.transcriber.transcribe(str(mp3_path), self.set_status)

            if text:
                # Save transcription in results/<category>/
                results_category_path = self.results_folder / category
                results_category_path.mkdir(exist_ok=True)
                txt_path = results_category_path / f"{filename}.txt"
                txt_path.write_text(text, encoding='utf-8')
                logger.info(f"Saved transcription: {txt_path}")

                # Also save to buffer and remember filename
                self.buffer_file.write_text(text, encoding='utf-8')
                self.current_filename = filename
                self.buffer_from_current_recording = False  # Now saved, no longer current recording

                # Load buffer into scope
                self.after(100, lambda: self.load_buffer_to_scope())

                self.set_status(f"✅ Saved: {mp3_path.name} | Transcription: {txt_path.name}")
            else:
                error_msg = error if error else "Unknown error"
                self.set_status(f"✅ Saved: {mp3_path.name} | ❌ Transcription failed: {error_msg}")
                # Show error dialog with option to change model
                self.after(100, lambda: self.show_transcription_error(error_msg, str(mp3_path)))

            # Clear buffer
            self.recorder.clear_buffer()
            self.save_btn.configure(state="disabled")

        except Exception as e:
            logger.error(f"Error in save and transcribe: {e}")
            self.set_status(f"❌ Error: {e}")
        finally:
            self.hide_progress()

    def load_and_transcribe(self):
        """Load existing audio file and transcribe."""
        category = self.category_var.get()
        if not category:
            self.show_error("Please select a category first")
            return

        initial_dir = self.base_folder / category
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            initialdir=str(initial_dir),
            filetypes=[("Audio Files", "*.mp3 *.wav *.m4a"), ("All Files", "*.*")]
        )

        if file_path:
            # Stop any running transcription first
            self.stop_transcription()

            # Start transcription in separate process
            try:
                path = Path(file_path)
                self.show_progress()
                self.set_status(f"Transcribing {path.name}...")

                self.transcription_process = multiprocessing.Process(
                    target=transcribe_audio_to_buffer,
                    args=(str(path), str(self.buffer_file), self.model_var.get()),
                    daemon=True
                )
                self.transcription_process.start()

                # Monitor process completion in thread
                threading.Thread(
                    target=self._monitor_file_transcription,
                    args=(path,),
                    daemon=True
                ).start()

            except Exception as e:
                logger.error(f"Error starting file transcription: {e}")
                self.set_status(f"❌ Error: {e}")
                self.hide_progress()

    def _monitor_file_transcription(self, file_path: Path):
        """Monitor file transcription process completion."""
        # Store local reference to process (in case it gets set to None by stop_transcription)
        process = self.transcription_process

        if not process:
            logger.warning("File transcription process is None, cannot monitor")
            return

        try:
            # Wait for process to complete
            process.join()
            exit_code = process.exitcode

            filename = file_path.stem

            # Check result
            if exit_code == 0 and self.buffer_file.exists():
                # Success
                self.buffer_from_current_recording = False  # From loaded file, not current recording
                logger.info(f"Transcribed to buffer: {filename}")

                # Remember filename for potential re-save
                self.current_filename = filename

                # Extract and set category from folder path
                category_from_path = file_path.parent.name
                if category_from_path in self.get_categories():
                    self.after(10, lambda: self.category_var.set(category_from_path))
                    logger.info(f"Auto-updated category to: {category_from_path}")

                # Load buffer into scope
                self.after(100, lambda: self.load_buffer_to_scope())
                self.set_status(f"✅ Transcription complete: {filename} (in buffer)")

            elif exit_code == -15 or exit_code == -9:
                # Process was terminated (user started new action)
                logger.info("File transcription was cancelled")
                self.set_status("Transcription cancelled")
            else:
                # Error
                error_msg = "Transcription process failed"
                logger.error(error_msg)
                self.set_status(f"❌ Transcription failed")
                self.after(100, lambda: self.show_transcription_error(error_msg, str(file_path)))

        except Exception as e:
            logger.error(f"Error monitoring file transcription: {e}")
            self.set_status(f"❌ Error: {e}")
        finally:
            self.transcription_process = None
            self.hide_progress()

    # UI updates
    def update_waveform(self):
        """Update waveform display."""
        if self.is_recording:
            audio_data = self.recorder.get_audio_data()
            if audio_data.shape[0] > 0:
                samples = min(len(audio_data), SAMPLE_RATE * WAVEFORM_WINDOW)
                recent_data = audio_data[-samples:].flatten()
                self.waveform_line.set_data(range(len(recent_data)), recent_data)
                self.ax.set_xlim([0, max(len(recent_data), SAMPLE_RATE * WAVEFORM_WINDOW)])
                self.canvas.draw_idle()

        # Schedule next update
        self.after(100, self.update_waveform)

    def update_recording_time(self):
        """Update recording time display."""
        if self.is_recording or self.recorder.get_duration() > 0:
            duration = self.recorder.get_duration()
            self.time_label.configure(text=f"Duration: {self.format_time(duration)}")

        # Schedule next update
        self.after(100, self.update_recording_time)

    # Utility methods
    def set_status(self, message: str):
        """Update status bar."""
        self.status_label.configure(text=message)
        logger.info(f"Status: {message}")

    def show_error(self, message: str):
        """Show error message."""
        self.set_status(f"❌ {message}")
        logger.error(message)

    def show_progress(self):
        """Show progress bar."""
        self.progress_bar.pack(side=tk.RIGHT, padx=15, pady=15)
        self.progress_bar.set(0.5)
        self.progress_bar.start()

    def hide_progress(self):
        """Hide progress bar."""
        self.progress_bar.stop()
        self.progress_bar.pack_forget()

    def show_transcription_error(self, error_msg: str, audio_path: str):
        """Show transcription error dialog with option to retry."""
        from tkinter import messagebox

        current_model = self.model_var.get()
        error_text = f"Transcription failed with model '{current_model}':\n\n{error_msg}\n\n"
        error_text += "Would you like to try again with a different model?\n\n"
        error_text += "Select a different model from the dropdown and click 'Retry'."

        # Show error message
        result = messagebox.askyesno(
            "Transcription Failed",
            error_text,
            icon='error'
        )

        if result:  # User clicked Yes/Retry
            logger.info("User chose to retry transcription with different model")
            # Re-run transcription in a thread
            threading.Thread(
                target=self._transcribe_file_thread,
                args=(audio_path,),
                daemon=True
            ).start()
        else:
            logger.info("User chose not to retry transcription")

    # Scope methods
    def load_to_scope(self, file_path: str):
        """Load a transcription file into the scope."""
        try:
            path = Path(file_path)
            if not path.exists():
                self.show_error(f"File not found: {path.name}")
                return False

            # Read file content
            content = path.read_text(encoding='utf-8')

            # Update scope textbox (editable)
            self.scope_textbox.delete("1.0", tk.END)
            self.scope_textbox.insert("1.0", content)

            # Update file label
            self.scope_file_label.configure(text=f"File: {path.name}")

            # Enable copy button
            self.copy_btn.configure(state="normal")

            logger.info(f"Loaded file to scope: {path}")
            return True

        except Exception as e:
            logger.error(f"Error loading file to scope: {e}")
            self.show_error(f"Failed to load file: {e}")
            return False

    def load_buffer_to_scope(self):
        """Load the buffer file into the scope."""
        try:
            if not self.buffer_file.exists():
                logger.warning("Buffer file does not exist")
                return False

            # Read buffer content
            content = self.buffer_file.read_text(encoding='utf-8')

            # Update scope textbox (editable)
            self.scope_textbox.delete("1.0", tk.END)
            self.scope_textbox.insert("1.0", content)

            # Update file label to show buffer status
            if self.current_filename:
                self.scope_file_label.configure(text=f"File: {self.current_filename} (Buffer)")
            else:
                self.scope_file_label.configure(text="File: (Buffer - not saved)")

            # Enable copy and save buttons
            self.copy_btn.configure(state="normal")
            self.save_transcript_btn.configure(state="normal")

            logger.info("Loaded buffer to scope")
            return True

        except Exception as e:
            logger.error(f"Error loading buffer to scope: {e}")
            return False

    def load_file_to_scope(self):
        """Open file dialog to load a transcription file."""
        category = self.category_var.get()
        initial_dir = self.results_folder / category if category else self.results_folder

        file_path = filedialog.askopenfilename(
            title="Select Transcription File",
            initialdir=str(initial_dir),
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
        )

        if file_path:
            # Stop any running transcription first
            self.stop_transcription()

            try:
                path = Path(file_path)
                # Read file content
                content = path.read_text(encoding='utf-8')

                # Copy to buffer
                self.buffer_file.write_text(content, encoding='utf-8')
                self.buffer_from_current_recording = False  # From loaded file, not current recording

                # Remember filename for potential re-save
                self.current_filename = path.stem

                # Extract and set category from folder path
                category_from_path = path.parent.name
                if category_from_path in self.get_categories():
                    self.category_var.set(category_from_path)
                    logger.info(f"Auto-updated category to: {category_from_path}")

                # Load buffer to scope
                self.load_buffer_to_scope()

                logger.info(f"Loaded file to buffer: {path.name}")
            except Exception as e:
                logger.error(f"Error loading file: {e}")
                self.show_error(f"Failed to load file: {e}")

    def copy_scope_to_clipboard(self):
        """Copy the content of the scope to clipboard."""
        try:
            # Get all text from scope
            content = self.scope_textbox.get("1.0", tk.END).strip()

            if not content:
                self.show_error("No content to copy")
                return

            # Copy to clipboard
            self.clipboard_clear()
            self.clipboard_append(content)
            self.update()  # Ensure clipboard is updated

            self.set_status("✅ Copied to clipboard!")
            logger.info("Copied scope content to clipboard")

        except Exception as e:
            logger.error(f"Error copying to clipboard: {e}")
            self.show_error(f"Failed to copy: {e}")

    def save_transcript(self):
        """Save transcription from UI (possibly edited) to results folder."""
        try:
            # Get content from textbox (user may have edited it)
            content = self.scope_textbox.get("1.0", tk.END).strip()
            if not content:
                self.show_error("No transcription to save")
                return

            category = self.category_var.get()
            if not category:
                self.show_error("Please select a category first")
                return

            # Determine filename
            filename = self.current_filename
            if not filename:
                # No filename stored, prompt for new one
                dialog = ctk.CTkInputDialog(
                    text="Enter filename (without extension):",
                    title="Save Transcript"
                )
                filename = dialog.get_input()

                if not filename:
                    return

            # Save to results/<category>/
            results_category_path = self.results_folder / category
            results_category_path.mkdir(exist_ok=True)
            txt_path = results_category_path / f"{filename}.txt"

            txt_path.write_text(content, encoding='utf-8')
            logger.info(f"Saved transcript: {txt_path}")

            # Also update buffer file to match saved content
            self.buffer_file.write_text(content, encoding='utf-8')

            # Update current filename (in case it was just created)
            self.current_filename = filename

            # Update UI
            self.scope_file_label.configure(text=f"File: {filename}.txt")
            self.set_status(f"✅ Saved transcript: {txt_path.name}")

        except Exception as e:
            logger.error(f"Error saving transcript: {e}")
            self.show_error(f"Failed to save transcript: {e}")

    @staticmethod
    def format_time(seconds: float) -> str:
        """Format seconds to MM:SS."""
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"


def main():
    """Main entry point."""
    # Required for multiprocessing on Windows
    multiprocessing.freeze_support()

    try:
        app = ModernAudioApp()
        app.mainloop()
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
