# main_window.py - ENHANCED VERSION WITH THREE SEPARATE MODULES
import csv, time, pathlib, os, sys, traceback, tempfile
from typing import Optional, List, Tuple
import numpy as np
import cv2

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import QAction, QKeySequence, QImage, QPixmap, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QLabel, QWidget, QVBoxLayout,
    QSplitter, QScrollArea, QToolBar, QStatusBar, QMessageBox, QProgressBar, 
    QGridLayout, QProgressDialog, QHBoxLayout, QSlider, QPushButton, QSpinBox, QTabWidget,
    QListWidget, QListWidgetItem, QTextEdit, QGroupBox, QCheckBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QComboBox
)

# Matplotlib for plotting
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
    print("Matplotlib loaded successfully")
except ImportError as e:
    print(f"Matplotlib not available: {e}")
    MATPLOTLIB_AVAILABLE = False

# Camera SDK library
try:
    import gxipy as gx
    GXIPY_AVAILABLE = True
    print("Camera SDK gxipy loaded successfully")
except ImportError as e:
    GXIPY_AVAILABLE = False
    print(f"Camera SDK gxipy not available: {e}")

# Must set camera SDK environment variables before importing any other modules
import os
sdk_root = r"C:\Program Files\Daheng Imaging\GalaxySDK"
if os.path.exists(sdk_root):
    os.environ['GALAXY_SDK_ROOT'] = sdk_root
    os.environ['GALAXY_GENICAM_ROOT'] = os.path.join(sdk_root, "GenICam")
    # Add DLL paths
    dll_paths = [
        os.path.join(sdk_root, "Development", "Win64"),
        os.path.join(sdk_root, "APIDII", "Win64"),
    ]
    current_path = os.environ.get('PATH', '')
    for dll_path in dll_paths:
        if os.path.exists(dll_path) and dll_path not in current_path:
            os.environ['PATH'] = dll_path + os.pathsep + current_path
            current_path = os.environ['PATH']

import csv, time, pathlib, sys, traceback, tempfile

# Import inference functions
import torch
from infer import load_model, predict_image, IDX2CLASS

# Ensure consistent label mapping
DISPLAY_LABELS = {
    "poly-crystalline": "poly-crystalline",
    "single-crystalline": "single-crystalline", 
    "amorphous": "amorphous"
}

# File extensions
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

def imread(path: str) -> Optional[np.ndarray]:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img

def cvimg_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    if img_bgr.ndim == 2:
        qimg = QImage(img_bgr.data, img_bgr.shape[1], img_bgr.shape[0],
                      img_bgr.strides[0], QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimg.copy())
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())

class ImageView(QScrollArea):
    def __init__(self, title: str):
        super().__init__()
        self.setWidgetResizable(True)
        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._title = QLabel(f"<b>{title}</b>")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img = QLabel("Drop or Open an image")
        self._img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img.setStyleSheet("QLabel { color: #666; }")
        self._layout.addWidget(self._title)
        self._layout.addWidget(self._img, 1)
        self.setWidget(self._container)

    def set_image(self, img: Optional[np.ndarray]):
        if img is None:
            self._img.setText("No image")
            return
        pm = cvimg_to_qpixmap(img)
        
        # Scale image to fit the available space while maintaining aspect ratio
        available_size = self._img.size()
        if available_size.width() > 50 and available_size.height() > 50:  # Ensure we have a reasonable size
            scaled_pm = pm.scaled(
                available_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self._img.setPixmap(scaled_pm)
        else:
            # Fallback: use a reasonable default size for scaling
            max_size = QSize(800, 600)
            scaled_pm = pm.scaled(
                max_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self._img.setPixmap(scaled_pm)
        
        self._img.setScaledContents(False)  # Don't stretch the image

class CameraWidget(QWidget):
    """Real-time camera capture and display widget"""
    frame_captured = pyqtSignal(np.ndarray)  # Emitted when a frame should be analyzed
    
    def __init__(self):
        super().__init__()
        
        # Camera related variables
        self.device_manager = None
        self.cam = None
        self.is_running = False
        
        # Analysis settings
        self.analysis_interval = 2000  # 2 seconds default
        self.auto_analysis = False
        self.current_frame = None
        
        # Timers
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.analysis_timer = QTimer()
        self.analysis_timer.timeout.connect(self.trigger_analysis)
        
        # Camera start time (for timeline)
        self.camera_start_time = None
        self.current_pixel_format = "Unknown"
        
        self.init_ui()
        
        if GXIPY_AVAILABLE:
            self.init_camera()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        self.title = QLabel("<b>Live Camera Feed</b>")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title)
        
        # Camera selection and controls
        controls_layout = QHBoxLayout()
        
        # Camera selection
        controls_layout.addWidget(QLabel("Camera:"))
        self.camera_combo = QComboBox()
        controls_layout.addWidget(self.camera_combo)
        
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_cameras)
        controls_layout.addWidget(self.refresh_btn)
        
        # Start/Stop camera
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.toggle_camera)
        controls_layout.addWidget(self.start_btn)
        
        # Single frame analysis
        self.capture_btn = QPushButton("Identify Current Frame")
        self.capture_btn.clicked.connect(self.capture_single_frame)
        self.capture_btn.setEnabled(False)
        controls_layout.addWidget(self.capture_btn)
        
        controls_layout.addStretch()
        layout.addLayout(controls_layout)
        
        # Auto-analysis controls
        auto_layout = QHBoxLayout()
        
        self.auto_checkbox = QCheckBox("Auto Identification")
        self.auto_checkbox.stateChanged.connect(self.toggle_auto_analysis)
        auto_layout.addWidget(self.auto_checkbox)
        
        auto_layout.addWidget(QLabel("Interval:"))
        self.interval_spinbox = QSpinBox()
        self.interval_spinbox.setRange(1, 60)
        self.interval_spinbox.setValue(2)
        self.interval_spinbox.setSuffix(" sec")
        self.interval_spinbox.valueChanged.connect(self.update_analysis_interval)
        auto_layout.addWidget(self.interval_spinbox)
        
        auto_layout.addStretch()
        layout.addLayout(auto_layout)
        
        # Camera display
        self.camera_label = QLabel("Camera not started")
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setStyleSheet("""
            QLabel { 
                color: #666; 
                border: 2px solid #ccc; 
                min-height: 400px; 
                background-color: #f9f9f9; 
            }
        """)
        layout.addWidget(self.camera_label, 1)
        
        # Camera info
        self.info_label = QLabel("Please select camera and click 'Start Camera'" if GXIPY_AVAILABLE else "Camera SDK library not available, cannot connect to camera")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)
        
    def init_camera(self):
        """Initialize camera device manager"""
        if not GXIPY_AVAILABLE:
            return
            
        try:
            self.device_manager = gx.DeviceManager()
            self.refresh_cameras()
        except Exception as e:
            print(f"Camera initialization failed: {e}")
            QMessageBox.warning(self, "Camera Initialization", f"Camera initialization failed:\n{e}")
            
    def refresh_cameras(self):
        """Detect available cameras"""
        self.camera_combo.clear()
        
        if not GXIPY_AVAILABLE:
            self.camera_combo.addItem("Camera SDK library not available")
            return
            
        try:
            # Enumerate devices
            dev_num, dev_info_list = self.device_manager.update_device_list()
            
            if dev_num == 0:
                self.camera_combo.addItem("No cameras found")
                self.info_label.setText("No cameras found, please check connection")
                return
                
            # Add found cameras to dropdown list
            for i, dev_info in enumerate(dev_info_list):
                model_name = dev_info.get("model_name", "Unknown")
                sn = dev_info.get("sn", "Unknown")
                display_name = f"{model_name} (SN: {sn})"
                self.camera_combo.addItem(display_name)
                
            self.info_label.setText(f"Found {dev_num} camera(s)")
            
        except Exception as e:
            print(f"Camera enumeration failed: {e}")
            self.camera_combo.addItem("Camera enumeration failed")
            self.info_label.setText(f"Camera enumeration failed: {e}")
            
    def toggle_camera(self):
        """Start or stop camera"""
        if self.is_running:
            self.stop_camera()
        else:
            self.start_camera()
            
    def start_camera(self):
        """Start camera"""
        if not GXIPY_AVAILABLE:
            QMessageBox.warning(self, "Camera Error", "Camera SDK library not available, please ensure SDK is properly installed")
            return
            
        try:
            # Enumerate devices
            dev_num, dev_info_list = self.device_manager.update_device_list()
            if dev_num == 0:
                QMessageBox.warning(self, "Camera Error", "No cameras found, please check connection")
                return
                
            # Get selected camera index
            camera_index = self.camera_combo.currentIndex()
            if camera_index < 0 or camera_index >= len(dev_info_list):
                QMessageBox.warning(self, "Camera Error", "Please select a valid camera")
                return
                
            # Open camera
            dev_info = dev_info_list[camera_index]
            sn = dev_info.get("sn")
            self.cam = self.device_manager.open_device_by_sn(sn)
            
            # Set camera parameters
            self.setup_camera_parameters()
            
            # Start acquisition
            self.cam.stream_on()
            
            # Start image acquisition timer
            self.timer.start(33)  # About 30 FPS
            self.is_running = True
            
            # Set start time
            self.camera_start_time = time.time()
            
            # Update UI
            self.start_btn.setText("Stop Camera")
            self.capture_btn.setEnabled(True)
            self.camera_combo.setEnabled(False)
            self.refresh_btn.setEnabled(False)
            
            model_name = dev_info.get("model_name", "Unknown")
            self.info_label.setText(f"Camera running: {model_name} (SN: {sn})")
            
            # If auto analysis is enabled, start auto analysis timer
            if self.auto_checkbox.isChecked():
                self.analysis_timer.start(self.analysis_interval)
                
            print(f"Camera started successfully: {model_name} (SN: {sn})")
            
        except Exception as e:
            print(f"Camera startup failed: {e}")
            QMessageBox.critical(self, "Camera Error", f"Camera startup failed:\n{e}")
            
    def setup_camera_parameters(self):
        """Setup camera parameters"""
        try:
            remote_device_feature = self.cam.get_remote_device_feature_control()
            
            if remote_device_feature.is_implemented("PixelFormat") and remote_device_feature.is_writable("PixelFormat"):
                pixel_format_feature = remote_device_feature.get_enum_feature("PixelFormat")
                available_formats = pixel_format_feature.get_range()
                print(f"Available pixel formats: {available_formats}")
                
                # Preferred formats to try
                preferred_formats = ["RGB8", "BGR8", "BayerRG8", "BayerGB8", "BayerGR8", "BayerBG8", "Mono8"]
                
                format_set = False
                for fmt in preferred_formats:
                    # Check if format is available in the list
                    format_available = False
                    for available_fmt in available_formats:
                        if isinstance(available_fmt, dict) and available_fmt.get('symbolic') == fmt:
                            format_available = True
                            break
                        elif isinstance(available_fmt, str) and available_fmt == fmt:
                            format_available = True
                            break
                    
                    if format_available:
                        try:
                            pixel_format_feature.set(fmt)
                            # Get current format, ensure it's in string format
                            current_format = pixel_format_feature.get()
                            if isinstance(current_format, tuple):
                                self.current_pixel_format = current_format[1]  # Take symbolic part
                            else:
                                self.current_pixel_format = current_format
                            format_set = True
                            break
                        except Exception as e:
                            print(f"Setting format {fmt} failed: {e}")
                            continue
                
                if not format_set:
                    # If unable to set, get current format
                    current_format = pixel_format_feature.get()
                    if isinstance(current_format, tuple):
                        self.current_pixel_format = current_format[1]  # Take symbolic part
                    else:
                        self.current_pixel_format = str(current_format)
                    print(f"Using current format: {self.current_pixel_format}")
            else:
                self.current_pixel_format = "Unknown"
                    
            # Set exposure time
            if remote_device_feature.is_implemented("ExposureTime") and remote_device_feature.is_writable("ExposureTime"):
                exposure_feature = remote_device_feature.get_float_feature("ExposureTime")
                exposure_feature.set(100000.0)
                print("Exposure time set to 100ms")
                    
            # Set gain
            if remote_device_feature.is_implemented("Gain") and remote_device_feature.is_writable("Gain"):
                gain_feature = remote_device_feature.get_float_feature("Gain")
                gain_feature.set(1.0)
                print("Gain set to 0dB")
            
            # Set white balance (important)
            if remote_device_feature.is_implemented("BalanceWhiteAuto") and remote_device_feature.is_writable("BalanceWhiteAuto"):
                try:
                    wb_feature = remote_device_feature.get_enum_feature("BalanceWhiteAuto")
                    wb_options = wb_feature.get_range()
                    print(f"White balance options: {wb_options}")
                    
                    # Try to set to continuous white balance
                    wb_feature.set("Continuous")
                    print("White balance set to continuous mode")
                except Exception as e:
                    print(f"White balance setting error: {e}")
                        
        except Exception as e:
            print(f"Camera parameter setting error: {e}")
            self.current_pixel_format = "BayerRG8"  # Default value

    def update_frame(self):
        """Update camera display frame"""
        if not self.is_running or not self.cam:
            return
            
        try:
            # Get image from camera
            raw_image = self.cam.data_stream[0].get_image(timeout=100)
            if raw_image is None:
                return
                
            # Check image status
            if raw_image.get_status() != gx.GxFrameStatusList.SUCCESS:
                print(f"Image status abnormal: {raw_image.get_status()}")
                return
                
            # Convert to numpy array
            numpy_image = raw_image.get_numpy_array()
            if numpy_image is None:
                print("Unable to get numpy array")
                return
                
            # Process different pixel formats
            processed_image = self.process_pixel_format(numpy_image)
            
            # Save current frame for analysis (always save processed RGB version)
            self.current_frame = processed_image.copy()
            
            # Display image
            self.display_frame(processed_image)
            
        except Exception as e:
            print(f"Getting camera frame error: {e}")

    def process_pixel_format(self, numpy_image):
        """Process different pixel formats to RGB"""
        try:
            pixel_format = getattr(self, 'current_pixel_format', 'BayerRG8')
            print(f"Processing pixel format: {pixel_format}, image size: {numpy_image.shape}")
            
            # Handle BayerRG8 format specifically
            if pixel_format == 'BayerRG8':
                if len(numpy_image.shape) == 2:
                    # Ensure correct data type
                    if numpy_image.dtype != np.uint8:
                        if numpy_image.max() <= 1.0:
                            numpy_image = (numpy_image * 255).astype(np.uint8)
                        else:
                            numpy_image = numpy_image.astype(np.uint8)
                    
                    # Bayer RG pattern to RGB
                    rgb_image = cv2.cvtColor(numpy_image, cv2.COLOR_BAYER_RG2RGB)
                    print("Successfully converted BayerRG8 to RGB")
                    
                    # Save original Bayer data for analysis (because RHEED usually analyzes original data)
                    self.raw_bayer_frame = numpy_image.copy()
                    
                    return rgb_image
                else:
                    print(f"Unexpected BayerRG8 image dimensions: {numpy_image.shape}")
                    return self.fallback_to_grayscale(numpy_image)
            
            # Handle other formats...
            elif pixel_format in ['RGB8', 'RGB8Packed']:
                if len(numpy_image.shape) == 3 and numpy_image.shape[2] == 3:
                    return numpy_image
                else:
                    return self.fallback_to_grayscale(numpy_image)
                    
            elif pixel_format in ['BGR8', 'BGR8Packed']:
                if len(numpy_image.shape) == 3 and numpy_image.shape[2] == 3:
                    return cv2.cvtColor(numpy_image, cv2.COLOR_BGR2RGB)
                else:
                    return self.fallback_to_grayscale(numpy_image)
                    
            elif pixel_format == 'Mono8':
                return self.fallback_to_grayscale(numpy_image)
                
            else:
                print(f"Unknown pixel format: {pixel_format}")
                return self.fallback_to_grayscale(numpy_image)
            
        except Exception as e:
            print(f"Processing pixel format error: {e}")
            import traceback
            traceback.print_exc()
            return self.fallback_to_grayscale(numpy_image)

    def debayer_image(self, bayer_image, bayer_pattern):
        """Convert Bayer pattern image to RGB"""
        try:
            # Map Bayer patterns to OpenCV constants
            bayer_map = {
                'BayerRG8': cv2.COLOR_BAYER_RG2RGB,
                'BayerGB8': cv2.COLOR_BAYER_GB2RGB, 
                'BayerGR8': cv2.COLOR_BAYER_GR2RGB,
                'BayerBG8': cv2.COLOR_BAYER_BG2RGB
            }
            
            if bayer_pattern in bayer_map:
                rgb_image = cv2.cvtColor(bayer_image, bayer_map[bayer_pattern])
                print(f"Successfully debayered {bayer_pattern} to RGB")
                return rgb_image
            else:
                print(f"Unknown Bayer pattern: {bayer_pattern}")
                return self.fallback_to_grayscale(bayer_image)
                
        except Exception as e:
            print(f"Debayer error: {e}")
            return self.fallback_to_grayscale(bayer_image)

    def fallback_to_grayscale(self, image):
        """Fallback to grayscale image"""
        try:
            if len(image.shape) == 2:
                # Single channel to RGB
                rgb_image = np.stack([image] * 3, axis=-1)
            elif len(image.shape) == 3:
                if image.shape[2] == 1:
                    gray = image[:, :, 0]
                    rgb_image = np.stack([gray] * 3, axis=-1)
                elif image.shape[2] == 3:
                    rgb_image = image
                else:
                    gray = image[:, :, 0]
                    rgb_image = np.stack([gray] * 3, axis=-1)
            else:
                rgb_image = np.zeros((480, 640, 3), dtype=np.uint8)
                
            return rgb_image
            
        except Exception as e:
            print(f"Fallback conversion error: {e}")
            return np.zeros((480, 640, 3), dtype=np.uint8)

    def display_frame(self, frame):
        """Display frame to label"""
        try:
            if frame is None:
                return
                
            h, w, ch = frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Scale to label size, maintain aspect ratio
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(
                self.camera_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.camera_label.setPixmap(scaled_pixmap)
            
        except Exception as e:
            print(f"Display frame error: {e}")

    def stop_camera(self):
        """Stop camera (enhanced version, ensure complete resource release)"""
        # Stop timers
        self.timer.stop()
        self.analysis_timer.stop()
        
        # Close camera
        if self.cam:
            try:
                if self.is_running:
                    self.cam.stream_off()
                self.cam.close_device()
                print("Camera closed")
            except Exception as e:
                print(f"Closing camera error: {e}")
            finally:
                self.cam = None
                
        self.is_running = False
        self.current_frame = None
        
        # Update UI
        self.start_btn.setText("Start Camera")
        self.capture_btn.setEnabled(False)
        self.camera_combo.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.camera_label.setText("Camera stopped")
        self.info_label.setText("Camera stopped")

    def capture_single_frame(self):
        """Capture and analyze current frame"""
        if self.current_frame is not None:
            self.frame_captured.emit(self.current_frame.copy())
            
    def trigger_analysis(self):
        """Trigger automatic analysis"""
        if self.auto_analysis and self.current_frame is not None:
            self.frame_captured.emit(self.current_frame.copy())
            
    def toggle_auto_analysis(self, state):
        """Toggle automatic analysis on/off"""
        self.auto_analysis = state == Qt.CheckState.Checked.value
        
        if self.is_running:
            if self.auto_analysis:
                self.analysis_timer.start(self.analysis_interval)
            else:
                self.analysis_timer.stop()
                
    def update_analysis_interval(self, seconds):
        """Update analysis interval"""
        self.analysis_interval = seconds * 1000  # Convert to milliseconds
        
        if self.auto_analysis and self.is_running:
            self.analysis_timer.start(self.analysis_interval)
            
    def closeEvent(self, event):
        """Cleanup when widget is closed"""
        self.stop_camera()
        super().closeEvent(event)

class VideoPlayerWidget(QWidget):
    frame_changed = pyqtSignal(np.ndarray, int)
    
    def __init__(self):
        super().__init__()
        self.cap = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30
        self.is_playing = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        self.title = QLabel("<b>Video Player</b>")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title)
        
        self.video_label = QLabel("Load a video file...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("QLabel { color: #666; border: 1px solid #ccc; min-height: 300px; }")
        layout.addWidget(self.video_label, 1)
        
        self.frame_info = QLabel("No video loaded")
        self.frame_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.frame_info)
        
        controls_layout = QHBoxLayout()
        
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play_pause)
        self.play_btn.setEnabled(False)
        controls_layout.addWidget(self.play_btn)
        
        self.prev_btn = QPushButton("<<")
        self.prev_btn.clicked.connect(self.prev_frame)
        self.prev_btn.setEnabled(False)
        controls_layout.addWidget(self.prev_btn)
        
        self.next_btn = QPushButton(">>")
        self.next_btn.clicked.connect(self.next_frame)
        self.next_btn.setEnabled(False)
        controls_layout.addWidget(self.next_btn)
        
        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setPrefix("Frame: ")
        self.frame_spinbox.valueChanged.connect(self.jump_to_frame)
        self.frame_spinbox.setEnabled(False)
        controls_layout.addWidget(self.frame_spinbox)
        
        # Add identify current frame button
        self.identify_frame_btn = QPushButton("Identify Current Frame")
        self.identify_frame_btn.clicked.connect(self.identify_current_frame)
        self.identify_frame_btn.setEnabled(False)
        controls_layout.addWidget(self.identify_frame_btn)
        
        layout.addLayout(controls_layout)
        
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.valueChanged.connect(self.slider_changed)
        self.frame_slider.setEnabled(False)
        layout.addWidget(self.frame_slider)
        
    def load_video(self, video_path: str) -> bool:
        if self.cap:
            self.cap.release()
            
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            return False
            
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.current_frame = 0
        
        self.frame_slider.setRange(0, self.total_frames - 1)
        self.frame_spinbox.setRange(0, self.total_frames - 1)
        self.frame_slider.setValue(0)
        self.frame_spinbox.setValue(0)
        
        self.play_btn.setEnabled(True)
        self.prev_btn.setEnabled(True)
        self.next_btn.setEnabled(True)
        self.frame_spinbox.setEnabled(True)
        self.frame_slider.setEnabled(True)
        self.identify_frame_btn.setEnabled(True)
        
        self.jump_to_frame(0)
        return True
        
    def jump_to_frame(self, frame_num: int):
        if not self.cap or frame_num < 0 or frame_num >= self.total_frames:
            return
            
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        
        if ret:
            self.current_frame = frame_num
            self.display_frame(frame)
            self.update_frame_info()
            
            self.frame_slider.blockSignals(True)
            self.frame_spinbox.blockSignals(True)
            self.frame_slider.setValue(frame_num)
            self.frame_spinbox.setValue(frame_num)
            self.frame_slider.blockSignals(False)
            self.frame_spinbox.blockSignals(False)
            
            self.frame_changed.emit(frame, frame_num)
            
    def display_frame(self, frame: np.ndarray):
        if frame is None:
            return
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
        
    def update_frame_info(self):
        if self.total_frames > 0:
            time_seconds = self.current_frame / self.fps
            mins, secs = divmod(time_seconds, 60)
            self.frame_info.setText(
                f"Frame {self.current_frame + 1}/{self.total_frames} | "
                f"Time: {int(mins):02d}:{secs:05.2f} | FPS: {self.fps:.1f}"
            )
        else:
            self.frame_info.setText("No video loaded")
            
    def toggle_play_pause(self):
        if not self.cap:
            return
            
        if self.is_playing:
            self.timer.stop()
            self.play_btn.setText("Play")
            self.is_playing = False
        else:
            interval = int(1000 / self.fps)
            self.timer.start(interval)
            self.play_btn.setText("Pause")
            self.is_playing = True
            
    def next_frame(self):
        if self.current_frame < self.total_frames - 1:
            self.jump_to_frame(self.current_frame + 1)
        else:
            if self.is_playing:
                self.toggle_play_pause()
                
    def prev_frame(self):
        if self.current_frame > 0:
            self.jump_to_frame(self.current_frame - 1)
            
    def slider_changed(self, value: int):
        self.jump_to_frame(value)
        
    def identify_current_frame(self):
        """Signal to identify current frame"""
        if hasattr(self, 'parent_window'):
            self.parent_window._run_video_frame_identification()
            
    def get_current_frame(self) -> Optional[np.ndarray]:
        if not self.cap:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()
        return frame if ret else None

class IdentificationChart(QWidget):
    def __init__(self, mode="time"):  # "time" for video/camera, "image" for image sequence
        super().__init__()
        self.mode = mode
        self.times = []
        self.values = []
        self.identifications = []
        self.image_names = []  # For image mode
        
        layout = QVBoxLayout(self)
        
        if MATPLOTLIB_AVAILABLE:
            self.figure = Figure(figsize=(10, 6), dpi=100)
            self.canvas = FigureCanvas(self.figure)
            layout.addWidget(self.canvas)
            
            self.ax = self.figure.add_subplot(111)
            self.setup_plot()
            self.canvas.draw()
        else:
            fallback = QLabel("Matplotlib not available - chart disabled")
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(fallback)
    
    def set_mode(self, mode: str):
        """Set chart mode: 'time' for video/camera, 'image' for image sequence"""
        self.mode = mode
        self.clear_plot()
            
    def setup_plot(self):
        if not MATPLOTLIB_AVAILABLE:
            return
            
        self.ax.clear()
        
        if self.mode == "time":
            title = 'Real-time Crystal Structure Identification'
            xlabel = 'Time (seconds)'
        else:
            title = 'RHEED Crystal Structure Identification by Image'
            xlabel = 'Image Sequence'
            
        self.ax.set_title(title, fontsize=16, fontweight='bold')
        self.ax.set_xlabel(xlabel, fontsize=14)
        self.ax.set_ylabel('Crystal Structure Type', fontsize=14)
        
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_yticks([-1, 0, 1])
        self.ax.set_yticklabels(['amorphous', 'poly-cryst', 'single-cryst'], fontsize=12)
        
        # Reference lines with corrected colors
        self.ax.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='single-cryst')
        self.ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='poly-cryst')
        self.ax.axhline(y=-1, color='gray', linestyle='--', alpha=0.5, label='amorphous') 
        
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc='upper right', fontsize=11)
        self.figure.tight_layout()
        
    def add_point(self, x_value, identification: str, image_name: str = ""):
        """Add a point to the chart.
        x_value: time_seconds for video/camera mode, image_index for image mode
        """
        if not MATPLOTLIB_AVAILABLE:
            return
            
        class_to_value = {'single-crystalline': 1, 'poly-crystalline': 0, 'amorphous': -1}
        value = class_to_value.get(identification, 0)
        
        self.times.append(x_value)
        self.values.append(value)
        self.identifications.append(identification)
        self.image_names.append(image_name)
        
        self.setup_plot()
        
        if len(self.times) > 0:
            colors = []
            for cls in self.identifications:
                # Corrected color mapping: green=single-crystalline, red=poly-crystalline, gray=amorphous
                if cls == 'single-crystalline':
                    colors.append('green')
                elif cls == 'poly-crystalline':
                    colors.append('red')
                else:  # amorphous
                    colors.append('gray')
            
            self.ax.scatter(self.times, self.values, c=colors, s=80, alpha=0.8, edgecolors='black', linewidth=1.5)
            
            if len(self.times) > 1:
                self.ax.plot(self.times, self.values, 'k-', alpha=0.6, linewidth=2)
            
            # Set x-axis limits and labels
            if self.mode == "image" and len(self.times) > 0:
                # For image mode, show image names on x-axis if available
                if len(self.times) <= 10:  # Only show labels if not too many
                    self.ax.set_xticks(self.times)
                    labels = [name[:15] + "..." if len(name) > 15 else name for name in self.image_names]
                    self.ax.set_xticklabels(labels, rotation=45, ha='right')
                else:
                    self.ax.set_xticks(range(0, len(self.times), max(1, len(self.times)//10)))
            
            x_min, x_max = min(self.times), max(self.times)
            if x_min == x_max:
                padding = 0.5 if self.mode == "image" else 5
                self.ax.set_xlim(x_min - padding, x_max + padding)
            else:
                padding = (x_max - x_min) * 0.1
                self.ax.set_xlim(x_min - padding, x_max + padding)
        
        self.canvas.draw()
        
    def clear_plot(self):
        if not MATPLOTLIB_AVAILABLE:
            return
        self.times.clear()
        self.values.clear() 
        self.identifications.clear()
        self.image_names.clear()
        self.setup_plot()
        self.canvas.draw()

class BatchProcessingWorker(QThread):
    progress = pyqtSignal(int, int, str)  # current, total, current_file
    finished = pyqtSignal(list)  # results: [(filename, identification, probabilities)]
    error = pyqtSignal(str)

    def __init__(self, model, device, image_paths: List[str]):
        super().__init__()
        self.model = model
        self.device = device
        self.image_paths = image_paths
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            results = []
            total = len(self.image_paths)
            
            for i, image_path in enumerate(self.image_paths):
                if self.should_stop:
                    break
                    
                filename = os.path.basename(image_path)
                self.progress.emit(i, total, filename)
                
                try:
                    pred_idx, prob = predict_image(self.model, image_path, self.device)
                    label = IDX2CLASS[pred_idx]
                    probs = [float(p) for p in prob]
                    results.append((filename, label, probs, image_path))
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                    results.append((filename, "Error", [0, 0, 0], image_path))
            
            self.progress.emit(total, total, "Complete")
            self.finished.emit(results)
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))

class SimpleBatchResultsWidget(QWidget):
    """Simplified batch results widget showing only filename and identification"""
    def __init__(self):
        super().__init__()
        self.results = []
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("<b>Batch Processing Results</b>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("QLabel { font-size: 16px; padding: 10px; }")
        layout.addWidget(title)
        
        # Results table - ONLY 2 columns: Filename and Identification
        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Filename", "Identification"])
        
        # Make table read-only and adjust columns
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        
        # Set equal column widths - filename and identification each take half
        self.table.horizontalHeader().setStretchLastSection(True)
        
        layout.addWidget(self.table)
        
        # Export buttons
        export_layout = QHBoxLayout()
        
        self.export_csv_btn = QPushButton("Export to CSV")
        self.export_csv_btn.clicked.connect(self.export_to_csv)
        self.export_csv_btn.setEnabled(False)
        export_layout.addWidget(self.export_csv_btn)
        
        self.clear_results_btn = QPushButton("Clear Results")
        self.clear_results_btn.clicked.connect(self.clear_results)
        self.clear_results_btn.setEnabled(False)
        export_layout.addWidget(self.clear_results_btn)
        
        export_layout.addStretch()
        layout.addLayout(export_layout)
        
    def update_results(self, results: List[Tuple[str, str, List[float], str]]):
        """Update table with new results - only show filename and identification"""
        self.results = results
        
        # Clear and resize table
        self.table.setRowCount(len(results))
        
        # Populate table with only 2 columns
        for row, (filename, identification, probs, filepath) in enumerate(results):
            # Column 0: Filename
            filename_item = QTableWidgetItem(filename)
            self.table.setItem(row, 0, filename_item)
            
            # Column 1: Identification with color coding
            identification_item = QTableWidgetItem(identification)
            
            # Set text color based on identification result - corrected color mapping
            color_map = {
                'single-crystalline': '#28a745',  # Green
                'poly-crystalline': '#dc3545',    # Red  
                'amorphous': '#6c757d'            # Gray
            }
            text_color = color_map.get(identification, '#333')  # Default black
            identification_item.setForeground(QColor(text_color))
            identification_item.setData(Qt.ItemDataRole.UserRole, text_color)  # Store color for reference
            
            self.table.setItem(row, 1, identification_item)
        
        self.export_csv_btn.setEnabled(True)
        self.clear_results_btn.setEnabled(True)
        
    def export_to_csv(self):
        """Export results to CSV - simple format"""
        if not self.results:
            return
            
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export Results", "batch_results.csv", "CSV Files (*.csv)")
        
        if filepath:
            try:
                with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(["Filename", "Identification", "File_Path"])
                    
                    for filename, identification, probs, file_path in self.results:
                        writer.writerow([filename, identification, file_path])
                
                QMessageBox.information(self, "Export Complete", f"Results exported to:\n{filepath}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export results:\n{str(e)}")
    
    def clear_results(self):
        """Clear all results"""
        self.results.clear()
        self.table.setRowCount(0)
        self.export_csv_btn.setEnabled(False)
        self.clear_results_btn.setEnabled(False)

class InferenceWorker(QThread):
    finished = pyqtSignal(str, list)
    error = pyqtSignal(str)

    def __init__(self, model, device, image_data):
        super().__init__()
        self.model = model
        self.device = device
        
        # Handle different input types
        if isinstance(image_data, str):
            # File path
            self.image_path = image_data
            self.image_array = None
            self.input_type = "file"
        else:
            # numpy array
            self.image_path = None
            self.image_array = image_data
            self.input_type = "array"

    def run(self):
        try:
            if self.input_type == "file":
                # Process from file path
                pred_idx, prob = predict_image(self.model, self.image_path, self.device)
            else:
                # Process from numpy array - need to save to temporary file
                temp_path = self.save_array_to_temp_file(self.image_array)
                try:
                    pred_idx, prob = predict_image(self.model, temp_path, self.device)
                finally:
                    # Clean up temporary file
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
            
            label = IDX2CLASS[pred_idx]
            probs = [float(p) for p in prob]
            self.finished.emit(label, probs)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))

    def save_array_to_temp_file(self, img_array):
        """Save numpy array to temporary file"""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                temp_path = tmp.name
            
            # Ensure correct image format
            if len(img_array.shape) == 2:
                # Grayscale image
                cv2.imwrite(temp_path, img_array)
            elif len(img_array.shape) == 3:
                if img_array.shape[2] == 3:
                    # RGB image, need to convert to BGR for saving
                    bgr_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(temp_path, bgr_image)
                elif img_array.shape[2] == 1:
                    # Single channel but has third dimension
                    gray_image = img_array[:, :, 0]
                    cv2.imwrite(temp_path, gray_image)
                else:
                    # Other cases, try to save first channel
                    cv2.imwrite(temp_path, img_array[:, :, 0])
            else:
                raise ValueError(f"Unsupported image dimensions: {img_array.shape}")
            
            return temp_path
            
        except Exception as e:
            raise Exception(f"Failed to save temporary file: {e}")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AICryst")
        self.resize(1800, 1000)
        self.setAcceptDrops(True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = "best_resnet18_diffraction_3cls.pth"
        self.model = None

        self.current_path: Optional[str] = None
        self.orig_img: Optional[np.ndarray] = None
        self.current_video_path: Optional[str] = None
        
        # Image history tracking
        self.image_history = []  # List of (filename, identification, probabilities)
        self.image_counter = 0   # Counter for image sequence
        
        # Camera history tracking
        self.camera_history = []
        self.camera_start_time = None
        
        # Batch processing
        self.batch_worker = None

        self.setup_ui()
        self._try_load_model(initial=True)

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        self.tab_widget = QTabWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.addWidget(self.tab_widget)
        
        # Tab 1: Image Processing
        self.setup_image_processing_tab()
        
        # Tab 2: Video Processing
        self.setup_video_processing_tab()
        
        # Tab 3: Live Analysis (Camera)
        self.setup_live_analysis_tab()
        
        self.setup_menus_and_toolbar()

    def setup_image_processing_tab(self):
        """Setup Image Processing tab with batch processing"""
        image_tab = QWidget()
        self.tab_widget.addTab(image_tab, "Image Processing")
        
        image_layout = QHBoxLayout(image_tab)
        image_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - image display and single processing
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Single image processing group
        single_group = QGroupBox("Single Image Processing")
        single_layout = QVBoxLayout(single_group)
        
        self.view_orig = ImageView("Original Image")
        single_layout.addWidget(self.view_orig)
        
        # Single image controls
        single_controls = QHBoxLayout()
        single_open_btn = QPushButton("Open Image")
        single_open_btn.clicked.connect(self.action_open_image)
        single_controls.addWidget(single_open_btn)
        
        single_identify_btn = QPushButton("Run Identification")
        single_identify_btn.clicked.connect(self._run_image_identification)
        single_controls.addWidget(single_identify_btn)
        
        single_controls.addStretch()
        single_layout.addLayout(single_controls)
        left_layout.addWidget(single_group,3)
        
        # Batch processing group
        batch_group = QGroupBox("Batch Processing")
        batch_layout = QVBoxLayout(batch_group)
        
        # Batch controls
        batch_controls = QHBoxLayout()
        
        batch_folder_btn = QPushButton("Select Folder")
        batch_folder_btn.clicked.connect(self.select_batch_folder)
        batch_controls.addWidget(batch_folder_btn)
        
        batch_files_btn = QPushButton("Select Files")
        batch_files_btn.clicked.connect(self.select_batch_files)
        batch_controls.addWidget(batch_files_btn)
        
        self.batch_start_btn = QPushButton("Start Batch Processing")
        self.batch_start_btn.clicked.connect(self.start_batch_processing)
        self.batch_start_btn.setEnabled(False)
        batch_controls.addWidget(self.batch_start_btn)
        
        self.batch_stop_btn = QPushButton("Stop")
        self.batch_stop_btn.clicked.connect(self.stop_batch_processing)
        self.batch_stop_btn.setEnabled(False)
        batch_controls.addWidget(self.batch_stop_btn)
        
        batch_layout.addLayout(batch_controls)
        
        # Batch progress
        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        batch_layout.addWidget(self.batch_progress)
        
        self.batch_status = QLabel("No batch job selected")
        batch_layout.addWidget(self.batch_status)
        
        # Selected files info
        self.batch_info = QTextEdit()
        self.batch_info.setMaximumHeight(60)
        self.batch_info.setPlainText("No files selected for batch processing")
        batch_layout.addWidget(self.batch_info)
        
        left_layout.addWidget(batch_group,1)
        
        # Store selected files for batch processing
        self.batch_files = []
        
        # Right panel - results and analysis
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Create tabbed right panel
        right_tabs = QTabWidget()
        
        # Single image results tab
        single_results_tab = QWidget()
        single_results_layout = QVBoxLayout(single_results_tab)
        
        # Current image prediction
        current_image_widget = QWidget()
        current_image_widget.setStyleSheet("QWidget { border: 2px solid #007acc; background-color: #f0f8ff; padding: 15px; }")
        current_image_layout = QVBoxLayout(current_image_widget)
        
        current_image_title = QLabel("<b>Current Image Identification</b>")
        current_image_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        current_image_title.setStyleSheet("QLabel { font-size: 16px; }")
        current_image_layout.addWidget(current_image_title)
        
        self.image_result_label = QLabel("No identification yet")
        self.image_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; padding: 20px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
        current_image_layout.addWidget(self.image_result_label)
        
        # Probability details with progress bars
        self.prob_details_widget = QWidget()
        self.prob_details_widget.setStyleSheet("QWidget { background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 5px; padding: 10px; }")
        prob_layout = QVBoxLayout(self.prob_details_widget)
        prob_layout.setSpacing(5)
        
        # Create progress bars for each class - corrected colors
        self.prob_bars = {}
        class_names = ['single-crystalline', 'poly-crystalline', 'amorphous']
        colors = ['#28a745', '#dc3545', '#6c757d']  # Green, Red, Gray
        
        for i, (class_name, color) in enumerate(zip(class_names, colors)):
            row_layout = QHBoxLayout()
            
            label = QLabel(f"{class_name}:")
            label.setFixedWidth(120)
            label.setStyleSheet("QLabel { font-size: 12px; color: #333; }")
            row_layout.addWidget(label)
            
            progress_bar = QProgressBar()
            progress_bar.setRange(0, 100)
            progress_bar.setValue(0)
            progress_bar.setTextVisible(True)
            progress_bar.setFixedHeight(18)
            progress_bar.setStyleSheet(f"""
                QProgressBar {{
                    border: 1px solid #ccc;
                    border-radius: 3px;
                    text-align: center;
                    font-size: 11px;
                }}
                QProgressBar::chunk {{
                    background-color: {color};
                    border-radius: 2px;
                }}
            """)
            row_layout.addWidget(progress_bar)
            
            self.prob_bars[class_name] = progress_bar
            prob_layout.addLayout(row_layout)
        
        current_image_layout.addWidget(self.prob_details_widget)
        
        single_results_layout.addWidget(current_image_widget)
        
        # Image history section
        image_history_widget = QWidget()
        image_history_widget.setStyleSheet("QWidget { border: 1px solid #ddd; background-color: #f8f9fa; padding: 5px; }")
        image_history_layout = QVBoxLayout(image_history_widget)
        
        image_history_title = QLabel("Identification History")
        image_history_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_history_title.setStyleSheet("QLabel { font-size: 12px; color: #666; }")
        image_history_layout.addWidget(image_history_title)
        
        self.image_history_list = QListWidget()
        self.image_history_list.setMaximumHeight(60)
        self.image_history_list.setStyleSheet("QListWidget { font-size: 11px; }")
        image_history_layout.addWidget(self.image_history_list)
        
        clear_image_btn = QPushButton("Clear")
        clear_image_btn.clicked.connect(self.clear_image_history)
        clear_image_btn.setStyleSheet("QPushButton { background-color: #6c757d; color: white; padding: 3px; font-size: 11px; }")
        image_history_layout.addWidget(clear_image_btn)
        
        single_results_layout.addWidget(image_history_widget)
        
        # Add stretch to push everything up
        single_results_layout.addStretch()
        
        right_tabs.addTab(single_results_tab, "Image Results")
        
        # Batch results tab with simplified widget
        self.batch_results_widget = SimpleBatchResultsWidget()
        right_tabs.addTab(self.batch_results_widget, "Batch Results")
        
        right_layout.addWidget(right_tabs)
        
        image_splitter.addWidget(left_panel)
        image_splitter.addWidget(right_panel)
        image_splitter.setSizes([900, 900])
        image_layout.addWidget(image_splitter)

    def setup_video_processing_tab(self):
        """Setup Video Processing tab with 50:50 layout - chart fills entire right panel"""
        video_tab = QWidget()
        self.tab_widget.addTab(video_tab, "Video Processing")
        
        video_layout = QHBoxLayout(video_tab)
        video_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - video player (50%) - with proper size constraints
        left_panel = QWidget()
        left_panel.setMinimumWidth(300)  # Set minimum width
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        
        self.video_player = VideoPlayerWidget()
        self.video_player.frame_changed.connect(self.on_video_frame_changed)
        self.video_player.parent_window = self  # Set parent reference for identification
        left_layout.addWidget(self.video_player)
        
        video_splitter.addWidget(left_panel)
        
        # Right panel - analysis chart (50% - chart fills entire panel)
        chart_widget = QWidget()
        chart_widget.setMinimumWidth(300)  # Set minimum width
        chart_widget.setStyleSheet("QWidget { border: 2px solid #6f42c1; background-color: #f8f4ff; padding: 10px; }")
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins
        chart_layout.setSpacing(5)  # Minimal spacing
        
        chart_title = QLabel("<b>Video Frame Identification Timeline</b>")
        chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chart_title.setStyleSheet("QLabel { font-size: 18px; padding: 10px; }")
        chart_layout.addWidget(chart_title)
        
        # Video identification chart - takes most of the space
        self.video_identification_chart = IdentificationChart(mode="time")
        chart_layout.addWidget(self.video_identification_chart, 1)
        
        # Add clear button
        clear_video_chart_btn = QPushButton("Clear Chart")
        clear_video_chart_btn.clicked.connect(self.clear_video_history)
        clear_video_chart_btn.setStyleSheet("QPushButton { background-color: #dc3545; color: white; padding: 8px; margin: 5px; }")
        chart_layout.addWidget(clear_video_chart_btn)
        
        video_splitter.addWidget(chart_widget)
        
        # Set 50:50 split for left-right panels and make splitter non-collapsible
        video_splitter.setSizes([750, 750])
        video_splitter.setChildrenCollapsible(False)
        
        video_layout.addWidget(video_splitter)

    def setup_live_analysis_tab(self):
        """Setup Live Analysis tab with 50:50 layout - chart fills entire right panel"""
        live_tab = QWidget()
        self.tab_widget.addTab(live_tab, "Live Analysis")
        
        live_layout = QHBoxLayout(live_tab)
        live_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - camera (50%) - with proper size constraints
        left_panel = QWidget()
        left_panel.setMinimumWidth(300)  # Set minimum width
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        
        self.camera_widget = CameraWidget()
        self.camera_widget.frame_captured.connect(self.on_camera_frame_captured)
        left_layout.addWidget(self.camera_widget)
        
        live_splitter.addWidget(left_panel)
        
        # Right panel - analysis chart (50% - chart fills entire panel)
        chart_widget = QWidget()
        chart_widget.setMinimumWidth(300)  # Set minimum width
        chart_widget.setStyleSheet("QWidget { border: 2px solid #28a745; background-color: #f0fff0; padding: 10px; }")
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins
        chart_layout.setSpacing(5)  # Minimal spacing
        
        chart_title = QLabel("<b>Live Camera Identification Timeline</b>")
        chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chart_title.setStyleSheet("QLabel { font-size: 18px; padding: 10px; }")
        chart_layout.addWidget(chart_title)
        
        # Live identification chart - takes most of the space
        self.live_identification_chart = IdentificationChart(mode="time")
        chart_layout.addWidget(self.live_identification_chart, 1)
        
        # Add clear button
        clear_live_chart_btn = QPushButton("Clear Chart")
        clear_live_chart_btn.clicked.connect(self.clear_live_history)
        clear_live_chart_btn.setStyleSheet("QPushButton { background-color: #dc3545; color: white; padding: 8px; margin: 5px; }")
        chart_layout.addWidget(clear_live_chart_btn)
        
        live_splitter.addWidget(chart_widget)
        
        # Set 50:50 split for left-right panels and make splitter non-collapsible
        live_splitter.setSizes([750, 750])
        live_splitter.setChildrenCollapsible(False)
        
        live_layout.addWidget(live_splitter)

    def setup_menus_and_toolbar(self):
        tb = QToolBar("Tools")
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(tb)

        act_open_img = QAction("Open Image", self)
        act_open_img.setShortcut("Ctrl+O")
        act_open_img.triggered.connect(self.action_open_image)
        tb.addAction(act_open_img)
        
        act_open_vid = QAction("Open Video", self)
        act_open_vid.setShortcut("Ctrl+Shift+O")
        act_open_vid.triggered.connect(self.action_open_video)
        tb.addAction(act_open_vid)

        act_run = QAction("Run Identification", self)
        act_run.setShortcut("Ctrl+R")
        act_run.triggered.connect(self.action_run)
        tb.addAction(act_run)
        
        tb.addSeparator()
        
        act_batch_folder = QAction("Batch Folder", self)
        act_batch_folder.setShortcut("Ctrl+B")
        act_batch_folder.triggered.connect(self.select_batch_folder)
        
        act_batch_files = QAction("Batch Files", self)
        act_batch_files.setShortcut("Ctrl+Shift+B")
        act_batch_files.triggered.connect(self.select_batch_files)

        act_w = QAction("Choose Weights", self)
        act_w.setShortcut("Ctrl+W")
        act_w.triggered.connect(self.action_choose_weights)

        menubar = self.menuBar()
        
        m_file = menubar.addMenu("&File")
        m_file.addAction(act_open_img)
        m_file.addAction(act_open_vid)
        m_file.addSeparator()
        m_file.addAction(act_batch_folder)
        m_file.addAction(act_batch_files)
        m_file.addSeparator()
        m_file.addAction(act_w)

        m_tools = menubar.addMenu("&Tools")
        m_tools.addAction(act_run)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                path = urls[0].toLocalFile()
                ext = os.path.splitext(path)[1].lower()
                if ext in IMG_EXTS or ext in VID_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls: 
            return
        path = urls[0].toLocalFile()
        ext = os.path.splitext(path)[1].lower()
        
        if ext in IMG_EXTS:
            self._load_image(path)
            self.tab_widget.setCurrentIndex(0)  # Image Processing tab
        elif ext in VID_EXTS:
            self._load_video(path)
            self.tab_widget.setCurrentIndex(1)  # Video Processing tab

    def on_camera_frame_captured(self, frame: np.ndarray):
        """Process camera captured frame for identification"""
        if not self.model:
            QMessageBox.information(self, "Model", "Model not loaded")
            return
            
        # Set start time
        if self.camera_start_time is None:
            self.camera_start_time = time.time()
            
        self.status.showMessage("Identifying camera frame...")
        
        # Ensure correct image format - for BayerRG8 format
        try:
            processed_frame = None
            
            if frame.ndim == 2:  # Single channel grayscale
                # If Bayer pattern, convert to RGB first
                if hasattr(self.camera_widget, 'current_pixel_format') and self.camera_widget.current_pixel_format == 'BayerRG8':
                    # Perform Bayer to RGB conversion
                    try:
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BAYER_RG2RGB)
                        processed_frame = rgb_frame
                        print("Camera frame: BayerRG8 converted to RGB")
                    except Exception as e:
                        print(f"Bayer conversion failed: {e}")
                        # Fallback to grayscale
                        processed_frame = np.stack([frame] * 3, axis=-1)
                else:
                    # Normal grayscale, convert to 3-channel
                    processed_frame = np.stack([frame] * 3, axis=-1)
                    
            elif frame.ndim == 3 and frame.shape[2] == 3:  # RGB image
                processed_frame = frame
            else:
                print(f"Unsupported image format: {frame.shape}")
                self.status.showMessage("Unsupported image format", 5000)
                return
            
            # Ensure correct data type
            if processed_frame.dtype != np.uint8:
                if processed_frame.max() <= 1.0:
                    processed_frame = (processed_frame * 255).astype(np.uint8)
                else:
                    processed_frame = processed_frame.astype(np.uint8)
            
            print(f"Preparing to identify image, size: {processed_frame.shape}, type: {processed_frame.dtype}")
            
            # Start inference
            self.camera_inf_worker = InferenceWorker(self.model, self.device, processed_frame)
            self.camera_inf_worker.finished.connect(self._on_camera_infer_finished)
            self.camera_inf_worker.error.connect(self._on_infer_error)
            self.camera_inf_worker.start()
            
        except Exception as e:
            print(f"Processing camera frame error: {e}")
            self.status.showMessage(f"Processing camera frame error: {e}", 5000)

    def _on_camera_infer_finished(self, label: str, probs: list):
        """Handle camera inference completion"""
        elapsed_time = time.time() - self.camera_start_time if self.camera_start_time else 0
        
        # Update chart
        self.live_identification_chart.add_point(elapsed_time, label)
        
        top_idx = int(np.argmax(probs))
        self.status.showMessage(f"Camera [{elapsed_time:.2f}s]: {label.upper()} (prob={probs[top_idx]:.3f})", 5000)

    def clear_live_history(self):
        """Clear live analysis identification history"""
        self.live_identification_chart.clear_plot()
        self.camera_start_time = None

    def clear_video_history(self):
        """Clear video identification history"""
        self.video_identification_chart.clear_plot()

    def select_batch_folder(self):
        """Select a folder for batch processing"""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder for Batch Processing")
        if folder:
            # Find all image files in the folder (recursively)
            image_files = []
            for root, dirs, files in os.walk(folder):
                for file in files:
                    if os.path.splitext(file)[1].lower() in IMG_EXTS:
                        image_files.append(os.path.join(root, file))
            
            if image_files:
                self.batch_files = sorted(image_files)
                self.update_batch_info()
                self.batch_start_btn.setEnabled(True)
                self.status.showMessage(f"Selected {len(image_files)} images from folder: {folder}")
            else:
                QMessageBox.information(self, "No Images", "No image files found in the selected folder.")

    def select_batch_files(self):
        """Select individual files for batch processing"""
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Images for Batch Processing", "", 
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        
        if files:
            self.batch_files = files
            self.update_batch_info()
            self.batch_start_btn.setEnabled(True)
            self.status.showMessage(f"Selected {len(files)} images for batch processing")

    def update_batch_info(self):
        """Update the batch info display"""
        if not self.batch_files:
            self.batch_info.setPlainText("No files selected for batch processing")
            return
        
        info_text = f"Selected {len(self.batch_files)} files:\n"
        for i, file in enumerate(self.batch_files[:10]):  # Show first 10 files
            info_text += f"{i+1}. {os.path.basename(file)}\n"
        
        if len(self.batch_files) > 10:
            info_text += f"... and {len(self.batch_files) - 10} more files"
        
        self.batch_info.setPlainText(info_text)

    def start_batch_processing(self):
        """Start batch processing of selected images"""
        if not self.model:
            QMessageBox.information(self, "Model", "Model not loaded.")
            return
        
        if not self.batch_files:
            QMessageBox.information(self, "Batch Processing", "No files selected for batch processing.")
            return
        
        # Set up UI for batch processing
        self.batch_start_btn.setEnabled(False)
        self.batch_stop_btn.setEnabled(True)
        self.batch_progress.setVisible(True)
        self.batch_progress.setRange(0, len(self.batch_files))
        self.batch_progress.setValue(0)
        
        # Start batch processing worker
        self.batch_worker = BatchProcessingWorker(self.model, self.device, self.batch_files)
        self.batch_worker.progress.connect(self.on_batch_progress)
        self.batch_worker.finished.connect(self.on_batch_finished)
        self.batch_worker.error.connect(self.on_batch_error)
        self.batch_worker.start()
        
        self.status.showMessage("Starting batch processing...")

    def stop_batch_processing(self):
        """Stop batch processing"""
        if self.batch_worker:
            self.batch_worker.stop()
            self.batch_worker.wait()
        
        self.reset_batch_ui()
        self.status.showMessage("Batch processing stopped")

    def reset_batch_ui(self):
        """Reset batch processing UI elements"""
        self.batch_start_btn.setEnabled(len(self.batch_files) > 0)
        self.batch_stop_btn.setEnabled(False)
        self.batch_progress.setVisible(False)
        self.batch_status.setText("Ready for batch processing" if self.batch_files else "No batch job selected")

    def on_batch_progress(self, current: int, total: int, filename: str):
        """Update batch processing progress"""
        self.batch_progress.setValue(current)
        self.batch_status.setText(f"Processing {current+1}/{total}: {filename}")

    def on_batch_finished(self, results: List[Tuple[str, str, List[float], str]]):
        """Handle batch processing completion"""
        self.reset_batch_ui()
        
        # Update batch results widget
        self.batch_results_widget.update_results(results)
        
        # Switch to batch results tab
        current_widget = self.tab_widget.currentWidget()
        right_tabs = current_widget.findChild(QTabWidget)
        if right_tabs:
            right_tabs.setCurrentIndex(1)  # Switch to batch results tab
        
        # Show summary
        total = len(results)
        single_count = sum(1 for _, cls, _, _ in results if cls == "single-crystalline")
        poly_count = sum(1 for _, cls, _, _ in results if cls == "poly-crystalline")
        amorphous_count = sum(1 for _, cls, _, _ in results if cls == "amorphous")
        error_count = sum(1 for _, cls, _, _ in results if cls == "Error")
        
        summary = f"Batch processing complete!\n"
        summary += f"Total: {total} images\n"
        summary += f"single-crystalline: {single_count}\n"
        summary += f"poly-crystalline: {poly_count}\n"
        summary += f"amorphous: {amorphous_count}"
        if error_count > 0:
            summary += f"\nErrors: {error_count}"
        
        QMessageBox.information(self, "Batch Processing Complete", summary)
        self.status.showMessage(f"Batch processing complete: {total} images processed")

    def on_batch_error(self, error_msg: str):
        """Handle batch processing error"""
        self.reset_batch_ui()
        QMessageBox.critical(self, "Batch Processing Error", f"Batch processing failed:\n{error_msg}")
        self.status.showMessage("Batch processing failed")

    def action_open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path:
            self._load_image(path)
            self.tab_widget.setCurrentIndex(0)  # Switch to Image Processing tab
            
    def action_open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm)")
        if path:
            self._load_video(path)
            self.tab_widget.setCurrentIndex(1)  # Switch to Video Processing tab

    def action_run(self):
        current_tab = self.tab_widget.currentIndex()
        
        if current_tab == 0:  # Image Processing
            self._run_image_identification()
        elif current_tab == 1:  # Video Processing
            self._run_video_frame_identification()
        elif current_tab == 2:  # Live Analysis
            if self.camera_widget.is_running:
                self.camera_widget.capture_single_frame()
            else:
                QMessageBox.information(self, "Camera", "Please start the camera first.")
    
    def action_choose_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Weights (.pth)", "", "PyTorch Weights (*.pth)")
        if path:
            self.weights_path = path
            self._try_load_model(initial=False)

    def _run_image_identification(self):
        if not self.model:
            QMessageBox.information(self, "Model", "Model not loaded.")
            return
        if not self.current_path:
            QMessageBox.information(self, "Run", "Please open an image first.")
            return
        self.status.showMessage("Running image identification…")
        self.image_result_label.setText("Identifying...")
        self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; color: orange; padding: 20px; background-color: #fff3cd; border: 2px solid orange; border-radius: 8px; }")
        self._start_image_infer()

    def _load_image(self, path: str):
        img = imread(path)
        if img is None:
            QMessageBox.warning(self, "Open", "Failed to open image.")
            return
        self.current_path = path
        self.orig_img = img
        self.view_orig.set_image(self.orig_img)
        self.image_result_label.setText("No identification yet")
        self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; padding: 20px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
        
        # Reset progress bars
        for progress_bar in self.prob_bars.values():
            progress_bar.setValue(0)
        self.prob_details_widget.setVisible(False)
        self.status.showMessage(f"Loaded image: {os.path.basename(path)}")
        
    def _load_video(self, path: str):
        success = self.video_player.load_video(path)
        if not success:
            QMessageBox.warning(self, "Open Video", "Failed to open video file.")
            return
        self.current_video_path = path
        self.clear_video_history()
        self.status.showMessage(f"Loaded video: {os.path.basename(path)} ({self.video_player.total_frames} frames)")

    def on_video_frame_changed(self, frame: np.ndarray, frame_num: int):
        # Don't clear result when frame changes - keep last analysis visible
        pass

    def clear_image_history(self):
        self.image_history.clear()
        self.image_counter = 0
        self.image_history_list.clear()
        self.image_result_label.setText("No identification yet")
        self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; padding: 20px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
        
        # Reset progress bars
        for progress_bar in self.prob_bars.values():
            progress_bar.setValue(0)
        self.prob_details_widget.setVisible(False)

    def _try_load_model(self, initial: bool = False):
        try:
            if not os.path.isfile(self.weights_path):
                if initial:
                    self.status.showMessage(f"Weights not found: {self.weights_path}")
                else:
                    QMessageBox.warning(self, "Weights", f"File not found:\n{self.weights_path}")
                self.model = None
                return
            self.status.showMessage(f"Loading model: {self.weights_path}")
            self.model = load_model(self.weights_path, self.device)
            self.status.showMessage(f"Model loaded ({self.device}): {os.path.basename(self.weights_path)}", 5000)
        except Exception as e:
            traceback.print_exc()
            self.model = None
            QMessageBox.critical(self, "Model Error", f"Failed to load model:\n{e}")
            self.status.showMessage("Model load failed")

    def _start_image_infer(self):
        self.image_inf_worker = InferenceWorker(self.model, self.device, self.current_path)
        self.image_inf_worker.finished.connect(self._on_image_infer_finished)
        self.image_inf_worker.error.connect(self._on_infer_error)
        self.image_inf_worker.start()
        
    def _start_video_infer(self, temp_path: str):
        self.video_inf_worker = InferenceWorker(self.model, self.device, temp_path)
        self.video_inf_worker.finished.connect(lambda label, probs: self._on_video_infer_finished(label, probs, temp_path))
        self.video_inf_worker.error.connect(self._on_infer_error)
        self.video_inf_worker.start()

    def _on_image_infer_finished(self, label: str, probs: list):
        # Corrected color mapping
        colors = {'single-crystalline': ('#28a745', '#d4edda'), 'poly-crystalline': ("#dc3545", '#f8d7da'), 'amorphous': ('#6c757d', '#e2e3e4')}
        text_color, bg_color = colors.get(label, ('#333', 'white'))
        
        # Get filename for display
        filename = os.path.basename(self.current_path) if self.current_path else "Unknown"
        
        # Update main result
        self.image_result_label.setText(f"{filename}: {label.upper()}")
        self.image_result_label.setStyleSheet(f"QLabel {{ font-size: 22px; font-weight: bold; color: {text_color}; background-color: {bg_color}; border: 3px solid {text_color}; padding: 20px; border-radius: 8px; }}")
        
        # Update probability details with progress bars
        class_names = ['poly-crystalline', 'single-crystalline', 'amorphous']  # Corrected order
        for i, class_name in enumerate(class_names):
            percentage = probs[i] * 100
            if class_name in self.prob_bars:
                self.prob_bars[class_name].setValue(int(percentage))
        
        self.prob_details_widget.setVisible(True)
        
        # Add to history
        self.image_counter += 1
        history_entry = f"#{self.image_counter} {filename}: {label.upper()}"
        self.image_history.append((filename, label, probs))
        
        item = QListWidgetItem(history_entry)
        self.image_history_list.addItem(item)
        self.image_history_list.scrollToBottom()
        
        top_idx = int(np.argmax(probs))
        self.status.showMessage(f"Image: {filename} → {label.upper()} (prob={probs[top_idx]:.3f})", 8000)

    def _on_video_infer_finished(self, label: str, probs: list, temp_path: str):
        frame_num = self.video_player.current_frame
        time_seconds = frame_num / self.video_player.fps
        
        # Update chart
        self.video_identification_chart.add_point(time_seconds, label)
        
        top_idx = int(np.argmax(probs))
        self.status.showMessage(f"Frame {frame_num} [{time_seconds:.2f}s]: {label.upper()} (prob={probs[top_idx]:.3f})", 8000)
        
        # Clean up
        try:
            os.unlink(temp_path)
        except:
            pass

    def _on_infer_error(self, msg: str):
        QMessageBox.critical(self, "Identification Error", msg)
        self.status.showMessage("Identification failed", 5000)
        # Reset result labels based on current tab
        current_tab = self.tab_widget.currentIndex()
        if current_tab == 0:  # Image Processing mode
            self.image_result_label.setText("Identification failed")
            self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; color: red; padding: 20px; background-color: #f8d7da; border: 2px solid red; border-radius: 8px; }")
            
            # Reset progress bars
            for progress_bar in self.prob_bars.values():
                progress_bar.setValue(0)
            self.prob_details_widget.setVisible(False)

    def _run_video_frame_identification(self):
        if not self.model:
            QMessageBox.information(self, "Model", "Model not loaded.")
            return
        if not self.current_video_path:
            QMessageBox.information(self, "Run", "Please open a video first.")
            return
            
        current_frame = self.video_player.get_current_frame()
        if current_frame is None:
            QMessageBox.warning(self, "Frame Error", "Could not extract current frame.")
            return
            
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            temp_path = tmp.name
            cv2.imwrite(temp_path, current_frame)
            
        self.status.showMessage("Running frame identification…")
        self._start_video_infer(temp_path)

    def closeEvent(self, event):
        """Clean up when application is closing"""
        # Stop camera if running
        if hasattr(self, 'camera_widget') and self.camera_widget.is_running:
            self.camera_widget.stop_camera()
        
        # Stop any running batch processing
        if self.batch_worker and self.batch_worker.isRunning():
            self.batch_worker.stop()
            self.batch_worker.wait()
        
        event.accept()

def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()












# # main_window.py - ENHANCED VERSION WITH THREE SEPARATE MODULES
# import csv, time, pathlib, os, sys, traceback, tempfile
# from typing import Optional, List, Tuple
# import numpy as np
# import cv2

# from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
# from PyQt6.QtGui import QAction, QKeySequence, QImage, QPixmap, QColor
# from PyQt6.QtWidgets import (
#     QApplication, QMainWindow, QFileDialog, QLabel, QWidget, QVBoxLayout,
#     QSplitter, QScrollArea, QToolBar, QStatusBar, QMessageBox, QProgressBar, 
#     QGridLayout, QProgressDialog, QHBoxLayout, QSlider, QPushButton, QSpinBox, QTabWidget,
#     QListWidget, QListWidgetItem, QTextEdit, QGroupBox, QCheckBox, QTableWidget,
#     QTableWidgetItem, QHeaderView, QComboBox
# )

# # Matplotlib for plotting
# try:
#     import matplotlib
#     matplotlib.use('Qt5Agg')
#     from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
#     from matplotlib.figure import Figure
#     MATPLOTLIB_AVAILABLE = True
#     print("Matplotlib loaded successfully")
# except ImportError as e:
#     print(f"Matplotlib not available: {e}")
#     MATPLOTLIB_AVAILABLE = False

# # Camera SDK library
# try:
#     import gxipy as gx
#     GXIPY_AVAILABLE = True
#     print("Camera SDK gxipy loaded successfully")
# except ImportError as e:
#     GXIPY_AVAILABLE = False
#     print(f"Camera SDK gxipy not available: {e}")

# # Must set camera SDK environment variables before importing any other modules
# import os
# sdk_root = r"C:\Program Files\Daheng Imaging\GalaxySDK"
# if os.path.exists(sdk_root):
#     os.environ['GALAXY_SDK_ROOT'] = sdk_root
#     os.environ['GALAXY_GENICAM_ROOT'] = os.path.join(sdk_root, "GenICam")
#     # Add DLL paths
#     dll_paths = [
#         os.path.join(sdk_root, "Development", "Win64"),
#         os.path.join(sdk_root, "APIDII", "Win64"),
#     ]
#     current_path = os.environ.get('PATH', '')
#     for dll_path in dll_paths:
#         if os.path.exists(dll_path) and dll_path not in current_path:
#             os.environ['PATH'] = dll_path + os.pathsep + current_path
#             current_path = os.environ['PATH']

# import csv, time, pathlib, sys, traceback, tempfile

# # Import inference functions
# import torch
# from infer import load_model, predict_image, IDX2CLASS

# # Ensure consistent label mapping
# DISPLAY_LABELS = {
#     "poly-crystalline": "poly-crystalline",
#     "single-crystalline": "single-crystalline", 
#     "amorphous": "amorphous"
# }

# # File extensions
# IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

# def imread(path: str) -> Optional[np.ndarray]:
#     img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
#     return img

# def cvimg_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
#     if img_bgr.ndim == 2:
#         qimg = QImage(img_bgr.data, img_bgr.shape[1], img_bgr.shape[0],
#                       img_bgr.strides[0], QImage.Format.Format_Grayscale8)
#         return QPixmap.fromImage(qimg.copy())
#     rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
#     h, w, ch = rgb.shape
#     qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
#     return QPixmap.fromImage(qimg.copy())

# class ImageView(QScrollArea):
#     def __init__(self, title: str):
#         super().__init__()
#         self.setWidgetResizable(True)
#         self._container = QWidget()
#         self._layout = QVBoxLayout(self._container)
#         self._title = QLabel(f"<b>{title}</b>")
#         self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         self._img = QLabel("Drop or Open an image")
#         self._img.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         self._img.setStyleSheet("QLabel { color: #666; }")
#         self._layout.addWidget(self._title)
#         self._layout.addWidget(self._img, 1)
#         self.setWidget(self._container)

#     def set_image(self, img: Optional[np.ndarray]):
#         if img is None:
#             self._img.setText("No image")
#             return
#         pm = cvimg_to_qpixmap(img)
        
#         # Scale image to fit the available space while maintaining aspect ratio
#         available_size = self._img.size()
#         if available_size.width() > 50 and available_size.height() > 50:  # Ensure we have a reasonable size
#             scaled_pm = pm.scaled(
#                 available_size,
#                 Qt.AspectRatioMode.KeepAspectRatio,
#                 Qt.TransformationMode.SmoothTransformation
#             )
#             self._img.setPixmap(scaled_pm)
#         else:
#             # Fallback: use a reasonable default size for scaling
#             max_size = QSize(800, 600)
#             scaled_pm = pm.scaled(
#                 max_size,
#                 Qt.AspectRatioMode.KeepAspectRatio,
#                 Qt.TransformationMode.SmoothTransformation
#             )
#             self._img.setPixmap(scaled_pm)
        
#         self._img.setScaledContents(False)  # Don't stretch the image

# class CameraWidget(QWidget):
#     """Real-time camera capture and display widget"""
#     frame_captured = pyqtSignal(np.ndarray)  # Emitted when a frame should be analyzed
    
#     def __init__(self):
#         super().__init__()
        
#         # Camera related variables
#         self.device_manager = None
#         self.cam = None
#         self.is_running = False
        
#         # Analysis settings
#         self.analysis_interval = 2000  # 2 seconds default
#         self.auto_analysis = False
#         self.current_frame = None
        
#         # Timers
#         self.timer = QTimer()
#         self.timer.timeout.connect(self.update_frame)
#         self.analysis_timer = QTimer()
#         self.analysis_timer.timeout.connect(self.trigger_analysis)
        
#         # Camera start time (for timeline)
#         self.camera_start_time = None
#         self.current_pixel_format = "Unknown"
        
#         self.init_ui()
        
#         if GXIPY_AVAILABLE:
#             self.init_camera()
        
#     def init_ui(self):
#         layout = QVBoxLayout(self)
        
#         # Title
#         self.title = QLabel("<b>Live Camera Feed</b>")
#         self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         layout.addWidget(self.title)
        
#         # Camera selection and controls
#         controls_layout = QHBoxLayout()
        
#         # Camera selection
#         controls_layout.addWidget(QLabel("Camera:"))
#         self.camera_combo = QComboBox()
#         controls_layout.addWidget(self.camera_combo)
        
#         self.refresh_btn = QPushButton("Refresh")
#         self.refresh_btn.clicked.connect(self.refresh_cameras)
#         controls_layout.addWidget(self.refresh_btn)
        
#         # Start/Stop camera
#         self.start_btn = QPushButton("Start Camera")
#         self.start_btn.clicked.connect(self.toggle_camera)
#         controls_layout.addWidget(self.start_btn)
        
#         # Single frame analysis
#         self.capture_btn = QPushButton("Identify Current Frame")
#         self.capture_btn.clicked.connect(self.capture_single_frame)
#         self.capture_btn.setEnabled(False)
#         controls_layout.addWidget(self.capture_btn)
        
#         controls_layout.addStretch()
#         layout.addLayout(controls_layout)
        
#         # Auto-analysis controls
#         auto_layout = QHBoxLayout()
        
#         self.auto_checkbox = QCheckBox("Auto Identification")
#         self.auto_checkbox.stateChanged.connect(self.toggle_auto_analysis)
#         auto_layout.addWidget(self.auto_checkbox)
        
#         auto_layout.addWidget(QLabel("Interval:"))
#         self.interval_spinbox = QSpinBox()
#         self.interval_spinbox.setRange(1, 60)
#         self.interval_spinbox.setValue(2)
#         self.interval_spinbox.setSuffix(" sec")
#         self.interval_spinbox.valueChanged.connect(self.update_analysis_interval)
#         auto_layout.addWidget(self.interval_spinbox)
        
#         auto_layout.addStretch()
#         layout.addLayout(auto_layout)
        
#         # Camera display
#         self.camera_label = QLabel("Camera not started")
#         self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         self.camera_label.setStyleSheet("""
#             QLabel { 
#                 color: #666; 
#                 border: 2px solid #ccc; 
#                 min-height: 400px; 
#                 background-color: #f9f9f9; 
#             }
#         """)
#         layout.addWidget(self.camera_label, 1)
        
#         # Camera info
#         self.info_label = QLabel("Please select camera and click 'Start Camera'" if GXIPY_AVAILABLE else "Camera SDK library not available, cannot connect to camera")
#         self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         layout.addWidget(self.info_label)
        
#     def init_camera(self):
#         """Initialize camera device manager"""
#         if not GXIPY_AVAILABLE:
#             return
            
#         try:
#             self.device_manager = gx.DeviceManager()
#             self.refresh_cameras()
#         except Exception as e:
#             print(f"Camera initialization failed: {e}")
#             QMessageBox.warning(self, "Camera Initialization", f"Camera initialization failed:\n{e}")
            
#     def refresh_cameras(self):
#         """Detect available cameras"""
#         self.camera_combo.clear()
        
#         if not GXIPY_AVAILABLE:
#             self.camera_combo.addItem("Camera SDK library not available")
#             return
            
#         try:
#             # Enumerate devices
#             dev_num, dev_info_list = self.device_manager.update_device_list()
            
#             if dev_num == 0:
#                 self.camera_combo.addItem("No cameras found")
#                 self.info_label.setText("No cameras found, please check connection")
#                 return
                
#             # Add found cameras to dropdown list
#             for i, dev_info in enumerate(dev_info_list):
#                 model_name = dev_info.get("model_name", "Unknown")
#                 sn = dev_info.get("sn", "Unknown")
#                 display_name = f"{model_name} (SN: {sn})"
#                 self.camera_combo.addItem(display_name)
                
#             self.info_label.setText(f"Found {dev_num} camera(s)")
            
#         except Exception as e:
#             print(f"Camera enumeration failed: {e}")
#             self.camera_combo.addItem("Camera enumeration failed")
#             self.info_label.setText(f"Camera enumeration failed: {e}")
            
#     def toggle_camera(self):
#         """Start or stop camera"""
#         if self.is_running:
#             self.stop_camera()
#         else:
#             self.start_camera()
            
#     def start_camera(self):
#         """Start camera"""
#         if not GXIPY_AVAILABLE:
#             QMessageBox.warning(self, "Camera Error", "Camera SDK library not available, please ensure SDK is properly installed")
#             return
            
#         try:
#             # Enumerate devices
#             dev_num, dev_info_list = self.device_manager.update_device_list()
#             if dev_num == 0:
#                 QMessageBox.warning(self, "Camera Error", "No cameras found, please check connection")
#                 return
                
#             # Get selected camera index
#             camera_index = self.camera_combo.currentIndex()
#             if camera_index < 0 or camera_index >= len(dev_info_list):
#                 QMessageBox.warning(self, "Camera Error", "Please select a valid camera")
#                 return
                
#             # Open camera
#             dev_info = dev_info_list[camera_index]
#             sn = dev_info.get("sn")
#             self.cam = self.device_manager.open_device_by_sn(sn)
            
#             # Set camera parameters
#             self.setup_camera_parameters()
            
#             # Start acquisition
#             self.cam.stream_on()
            
#             # Start image acquisition timer
#             self.timer.start(33)  # About 30 FPS
#             self.is_running = True
            
#             # Set start time
#             self.camera_start_time = time.time()
            
#             # Update UI
#             self.start_btn.setText("Stop Camera")
#             self.capture_btn.setEnabled(True)
#             self.camera_combo.setEnabled(False)
#             self.refresh_btn.setEnabled(False)
            
#             model_name = dev_info.get("model_name", "Unknown")
#             self.info_label.setText(f"Camera running: {model_name} (SN: {sn})")
            
#             # If auto analysis is enabled, start auto analysis timer
#             if self.auto_checkbox.isChecked():
#                 self.analysis_timer.start(self.analysis_interval)
                
#             print(f"Camera started successfully: {model_name} (SN: {sn})")
            
#         except Exception as e:
#             print(f"Camera startup failed: {e}")
#             QMessageBox.critical(self, "Camera Error", f"Camera startup failed:\n{e}")
            
#     def setup_camera_parameters(self):
#         """Setup camera parameters"""
#         try:
#             remote_device_feature = self.cam.get_remote_device_feature_control()
            
#             if remote_device_feature.is_implemented("PixelFormat") and remote_device_feature.is_writable("PixelFormat"):
#                 pixel_format_feature = remote_device_feature.get_enum_feature("PixelFormat")
#                 available_formats = pixel_format_feature.get_range()
#                 print(f"Available pixel formats: {available_formats}")
                
#                 # Preferred formats to try
#                 preferred_formats = ["RGB8", "BGR8", "BayerRG8", "BayerGB8", "BayerGR8", "BayerBG8", "Mono8"]
                
#                 format_set = False
#                 for fmt in preferred_formats:
#                     # Check if format is available in the list
#                     format_available = False
#                     for available_fmt in available_formats:
#                         if isinstance(available_fmt, dict) and available_fmt.get('symbolic') == fmt:
#                             format_available = True
#                             break
#                         elif isinstance(available_fmt, str) and available_fmt == fmt:
#                             format_available = True
#                             break
                    
#                     if format_available:
#                         try:
#                             pixel_format_feature.set(fmt)
#                             # Get current format, ensure it's in string format
#                             current_format = pixel_format_feature.get()
#                             if isinstance(current_format, tuple):
#                                 self.current_pixel_format = current_format[1]  # Take symbolic part
#                             else:
#                                 self.current_pixel_format = current_format
#                             format_set = True
#                             break
#                         except Exception as e:
#                             print(f"Setting format {fmt} failed: {e}")
#                             continue
                
#                 if not format_set:
#                     # If unable to set, get current format
#                     current_format = pixel_format_feature.get()
#                     if isinstance(current_format, tuple):
#                         self.current_pixel_format = current_format[1]  # Take symbolic part
#                     else:
#                         self.current_pixel_format = str(current_format)
#                     print(f"Using current format: {self.current_pixel_format}")
#             else:
#                 self.current_pixel_format = "Unknown"
                    
#             # Set exposure time
#             if remote_device_feature.is_implemented("ExposureTime") and remote_device_feature.is_writable("ExposureTime"):
#                 exposure_feature = remote_device_feature.get_float_feature("ExposureTime")
#                 exposure_feature.set(100000.0)
#                 print("Exposure time set to 100ms")
                    
#             # Set gain
#             if remote_device_feature.is_implemented("Gain") and remote_device_feature.is_writable("Gain"):
#                 gain_feature = remote_device_feature.get_float_feature("Gain")
#                 gain_feature.set(1.0)
#                 print("Gain set to 0dB")
            
#             # Set white balance (important)
#             if remote_device_feature.is_implemented("BalanceWhiteAuto") and remote_device_feature.is_writable("BalanceWhiteAuto"):
#                 try:
#                     wb_feature = remote_device_feature.get_enum_feature("BalanceWhiteAuto")
#                     wb_options = wb_feature.get_range()
#                     print(f"White balance options: {wb_options}")
                    
#                     # Try to set to continuous white balance
#                     wb_feature.set("Continuous")
#                     print("White balance set to continuous mode")
#                 except Exception as e:
#                     print(f"White balance setting error: {e}")
                        
#         except Exception as e:
#             print(f"Camera parameter setting error: {e}")
#             self.current_pixel_format = "BayerRG8"  # Default value

#     def update_frame(self):
#         """Update camera display frame"""
#         if not self.is_running or not self.cam:
#             return
            
#         try:
#             # Get image from camera
#             raw_image = self.cam.data_stream[0].get_image(timeout=100)
#             if raw_image is None:
#                 return
                
#             # Check image status
#             if raw_image.get_status() != gx.GxFrameStatusList.SUCCESS:
#                 print(f"Image status abnormal: {raw_image.get_status()}")
#                 return
                
#             # Convert to numpy array
#             numpy_image = raw_image.get_numpy_array()
#             if numpy_image is None:
#                 print("Unable to get numpy array")
#                 return
                
#             # Process different pixel formats
#             processed_image = self.process_pixel_format(numpy_image)
            
#             # Save current frame for analysis (always save processed RGB version)
#             self.current_frame = processed_image.copy()
            
#             # Display image
#             self.display_frame(processed_image)
            
#         except Exception as e:
#             print(f"Getting camera frame error: {e}")

#     def process_pixel_format(self, numpy_image):
#         """Process different pixel formats to RGB"""
#         try:
#             pixel_format = getattr(self, 'current_pixel_format', 'BayerRG8')
#             print(f"Processing pixel format: {pixel_format}, image size: {numpy_image.shape}")
            
#             # Handle BayerRG8 format specifically
#             if pixel_format == 'BayerRG8':
#                 if len(numpy_image.shape) == 2:
#                     # Ensure correct data type
#                     if numpy_image.dtype != np.uint8:
#                         if numpy_image.max() <= 1.0:
#                             numpy_image = (numpy_image * 255).astype(np.uint8)
#                         else:
#                             numpy_image = numpy_image.astype(np.uint8)
                    
#                     # Bayer RG pattern to RGB
#                     rgb_image = cv2.cvtColor(numpy_image, cv2.COLOR_BAYER_RG2RGB)
#                     print("Successfully converted BayerRG8 to RGB")
                    
#                     # Save original Bayer data for analysis (because RHEED usually analyzes original data)
#                     self.raw_bayer_frame = numpy_image.copy()
                    
#                     return rgb_image
#                 else:
#                     print(f"Unexpected BayerRG8 image dimensions: {numpy_image.shape}")
#                     return self.fallback_to_grayscale(numpy_image)
            
#             # Handle other formats...
#             elif pixel_format in ['RGB8', 'RGB8Packed']:
#                 if len(numpy_image.shape) == 3 and numpy_image.shape[2] == 3:
#                     return numpy_image
#                 else:
#                     return self.fallback_to_grayscale(numpy_image)
                    
#             elif pixel_format in ['BGR8', 'BGR8Packed']:
#                 if len(numpy_image.shape) == 3 and numpy_image.shape[2] == 3:
#                     return cv2.cvtColor(numpy_image, cv2.COLOR_BGR2RGB)
#                 else:
#                     return self.fallback_to_grayscale(numpy_image)
                    
#             elif pixel_format == 'Mono8':
#                 return self.fallback_to_grayscale(numpy_image)
                
#             else:
#                 print(f"Unknown pixel format: {pixel_format}")
#                 return self.fallback_to_grayscale(numpy_image)
            
#         except Exception as e:
#             print(f"Processing pixel format error: {e}")
#             import traceback
#             traceback.print_exc()
#             return self.fallback_to_grayscale(numpy_image)

#     def debayer_image(self, bayer_image, bayer_pattern):
#         """Convert Bayer pattern image to RGB"""
#         try:
#             # Map Bayer patterns to OpenCV constants
#             bayer_map = {
#                 'BayerRG8': cv2.COLOR_BAYER_RG2RGB,
#                 'BayerGB8': cv2.COLOR_BAYER_GB2RGB, 
#                 'BayerGR8': cv2.COLOR_BAYER_GR2RGB,
#                 'BayerBG8': cv2.COLOR_BAYER_BG2RGB
#             }
            
#             if bayer_pattern in bayer_map:
#                 rgb_image = cv2.cvtColor(bayer_image, bayer_map[bayer_pattern])
#                 print(f"Successfully debayered {bayer_pattern} to RGB")
#                 return rgb_image
#             else:
#                 print(f"Unknown Bayer pattern: {bayer_pattern}")
#                 return self.fallback_to_grayscale(bayer_image)
                
#         except Exception as e:
#             print(f"Debayer error: {e}")
#             return self.fallback_to_grayscale(bayer_image)

#     def fallback_to_grayscale(self, image):
#         """Fallback to grayscale image"""
#         try:
#             if len(image.shape) == 2:
#                 # Single channel to RGB
#                 rgb_image = np.stack([image] * 3, axis=-1)
#             elif len(image.shape) == 3:
#                 if image.shape[2] == 1:
#                     gray = image[:, :, 0]
#                     rgb_image = np.stack([gray] * 3, axis=-1)
#                 elif image.shape[2] == 3:
#                     rgb_image = image
#                 else:
#                     gray = image[:, :, 0]
#                     rgb_image = np.stack([gray] * 3, axis=-1)
#             else:
#                 rgb_image = np.zeros((480, 640, 3), dtype=np.uint8)
                
#             return rgb_image
            
#         except Exception as e:
#             print(f"Fallback conversion error: {e}")
#             return np.zeros((480, 640, 3), dtype=np.uint8)

#     def display_frame(self, frame):
#         """Display frame to label"""
#         try:
#             if frame is None:
#                 return
                
#             h, w, ch = frame.shape
#             bytes_per_line = ch * w
#             qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
#             # Scale to label size, maintain aspect ratio
#             pixmap = QPixmap.fromImage(qt_image)
#             scaled_pixmap = pixmap.scaled(
#                 self.camera_label.size(),
#                 Qt.AspectRatioMode.KeepAspectRatio,
#                 Qt.TransformationMode.SmoothTransformation
#             )
#             self.camera_label.setPixmap(scaled_pixmap)
            
#         except Exception as e:
#             print(f"Display frame error: {e}")

#     def stop_camera(self):
#         """Stop camera (enhanced version, ensure complete resource release)"""
#         # Stop timers
#         self.timer.stop()
#         self.analysis_timer.stop()
        
#         # Close camera
#         if self.cam:
#             try:
#                 if self.is_running:
#                     self.cam.stream_off()
#                 self.cam.close_device()
#                 print("Camera closed")
#             except Exception as e:
#                 print(f"Closing camera error: {e}")
#             finally:
#                 self.cam = None
                
#         self.is_running = False
#         self.current_frame = None
        
#         # Update UI
#         self.start_btn.setText("Start Camera")
#         self.capture_btn.setEnabled(False)
#         self.camera_combo.setEnabled(True)
#         self.refresh_btn.setEnabled(True)
#         self.camera_label.setText("Camera stopped")
#         self.info_label.setText("Camera stopped")

#     def capture_single_frame(self):
#         """Capture and analyze current frame"""
#         if self.current_frame is not None:
#             self.frame_captured.emit(self.current_frame.copy())
            
#     def trigger_analysis(self):
#         """Trigger automatic analysis"""
#         if self.auto_analysis and self.current_frame is not None:
#             self.frame_captured.emit(self.current_frame.copy())
            
#     def toggle_auto_analysis(self, state):
#         """Toggle automatic analysis on/off"""
#         self.auto_analysis = state == Qt.CheckState.Checked.value
        
#         if self.is_running:
#             if self.auto_analysis:
#                 self.analysis_timer.start(self.analysis_interval)
#             else:
#                 self.analysis_timer.stop()
                
#     def update_analysis_interval(self, seconds):
#         """Update analysis interval"""
#         self.analysis_interval = seconds * 1000  # Convert to milliseconds
        
#         if self.auto_analysis and self.is_running:
#             self.analysis_timer.start(self.analysis_interval)
            
#     def closeEvent(self, event):
#         """Cleanup when widget is closed"""
#         self.stop_camera()
#         super().closeEvent(event)

# class VideoPlayerWidget(QWidget):
#     frame_changed = pyqtSignal(np.ndarray, int)
    
#     def __init__(self):
#         super().__init__()
#         self.cap = None
#         self.current_frame = 0
#         self.total_frames = 0
#         self.fps = 30
#         self.is_playing = False
#         self.timer = QTimer()
#         self.timer.timeout.connect(self.next_frame)
#         self.init_ui()
        
#     def init_ui(self):
#         layout = QVBoxLayout(self)
        
#         self.title = QLabel("<b>Video Player</b>")
#         self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         layout.addWidget(self.title)
        
#         self.video_label = QLabel("Load a video file...")
#         self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         self.video_label.setStyleSheet("QLabel { color: #666; border: 1px solid #ccc; min-height: 300px; }")
#         layout.addWidget(self.video_label, 1)
        
#         self.frame_info = QLabel("No video loaded")
#         self.frame_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         layout.addWidget(self.frame_info)
        
#         controls_layout = QHBoxLayout()
        
#         self.play_btn = QPushButton("Play")
#         self.play_btn.clicked.connect(self.toggle_play_pause)
#         self.play_btn.setEnabled(False)
#         controls_layout.addWidget(self.play_btn)
        
#         self.prev_btn = QPushButton("<<")
#         self.prev_btn.clicked.connect(self.prev_frame)
#         self.prev_btn.setEnabled(False)
#         controls_layout.addWidget(self.prev_btn)
        
#         self.next_btn = QPushButton(">>")
#         self.next_btn.clicked.connect(self.next_frame)
#         self.next_btn.setEnabled(False)
#         controls_layout.addWidget(self.next_btn)
        
#         self.frame_spinbox = QSpinBox()
#         self.frame_spinbox.setPrefix("Frame: ")
#         self.frame_spinbox.valueChanged.connect(self.jump_to_frame)
#         self.frame_spinbox.setEnabled(False)
#         controls_layout.addWidget(self.frame_spinbox)
        
#         # Add identify current frame button
#         self.identify_frame_btn = QPushButton("Identify Current Frame")
#         self.identify_frame_btn.clicked.connect(self.identify_current_frame)
#         self.identify_frame_btn.setEnabled(False)
#         controls_layout.addWidget(self.identify_frame_btn)
        
#         layout.addLayout(controls_layout)
        
#         self.frame_slider = QSlider(Qt.Orientation.Horizontal)
#         self.frame_slider.valueChanged.connect(self.slider_changed)
#         self.frame_slider.setEnabled(False)
#         layout.addWidget(self.frame_slider)
        
#     def load_video(self, video_path: str) -> bool:
#         if self.cap:
#             self.cap.release()
            
#         self.cap = cv2.VideoCapture(video_path)
#         if not self.cap.isOpened():
#             return False
            
#         self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
#         self.current_frame = 0
        
#         self.frame_slider.setRange(0, self.total_frames - 1)
#         self.frame_spinbox.setRange(0, self.total_frames - 1)
#         self.frame_slider.setValue(0)
#         self.frame_spinbox.setValue(0)
        
#         self.play_btn.setEnabled(True)
#         self.prev_btn.setEnabled(True)
#         self.next_btn.setEnabled(True)
#         self.frame_spinbox.setEnabled(True)
#         self.frame_slider.setEnabled(True)
#         self.identify_frame_btn.setEnabled(True)
        
#         self.jump_to_frame(0)
#         return True
        
#     def jump_to_frame(self, frame_num: int):
#         if not self.cap or frame_num < 0 or frame_num >= self.total_frames:
#             return
            
#         self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
#         ret, frame = self.cap.read()
        
#         if ret:
#             self.current_frame = frame_num
#             self.display_frame(frame)
#             self.update_frame_info()
            
#             self.frame_slider.blockSignals(True)
#             self.frame_spinbox.blockSignals(True)
#             self.frame_slider.setValue(frame_num)
#             self.frame_spinbox.setValue(frame_num)
#             self.frame_slider.blockSignals(False)
#             self.frame_spinbox.blockSignals(False)
            
#             self.frame_changed.emit(frame, frame_num)
            
#     def display_frame(self, frame: np.ndarray):
#         if frame is None:
#             return
            
#         rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         h, w, ch = rgb_frame.shape
#         bytes_per_line = ch * w
#         qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
#         pixmap = QPixmap.fromImage(qt_image)
#         scaled_pixmap = pixmap.scaled(
#             self.video_label.size(), 
#             Qt.AspectRatioMode.KeepAspectRatio, 
#             Qt.TransformationMode.SmoothTransformation
#         )
#         self.video_label.setPixmap(scaled_pixmap)
        
#     def update_frame_info(self):
#         if self.total_frames > 0:
#             time_seconds = self.current_frame / self.fps
#             mins, secs = divmod(time_seconds, 60)
#             self.frame_info.setText(
#                 f"Frame {self.current_frame + 1}/{self.total_frames} | "
#                 f"Time: {int(mins):02d}:{secs:05.2f} | FPS: {self.fps:.1f}"
#             )
#         else:
#             self.frame_info.setText("No video loaded")
            
#     def toggle_play_pause(self):
#         if not self.cap:
#             return
            
#         if self.is_playing:
#             self.timer.stop()
#             self.play_btn.setText("Play")
#             self.is_playing = False
#         else:
#             interval = int(1000 / self.fps)
#             self.timer.start(interval)
#             self.play_btn.setText("Pause")
#             self.is_playing = True
            
#     def next_frame(self):
#         if self.current_frame < self.total_frames - 1:
#             self.jump_to_frame(self.current_frame + 1)
#         else:
#             if self.is_playing:
#                 self.toggle_play_pause()
                
#     def prev_frame(self):
#         if self.current_frame > 0:
#             self.jump_to_frame(self.current_frame - 1)
            
#     def slider_changed(self, value: int):
#         self.jump_to_frame(value)
        
#     def identify_current_frame(self):
#         """Signal to identify current frame"""
#         if hasattr(self, 'parent_window'):
#             self.parent_window._run_video_frame_identification()
            
#     def get_current_frame(self) -> Optional[np.ndarray]:
#         if not self.cap:
#             return None
#         self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
#         ret, frame = self.cap.read()
#         return frame if ret else None

# class IdentificationChart(QWidget):
#     def __init__(self, mode="time"):  # "time" for video/camera, "image" for image sequence
#         super().__init__()
#         self.mode = mode
#         self.times = []
#         self.values = []
#         self.identifications = []
#         self.image_names = []  # For image mode
        
#         layout = QVBoxLayout(self)
        
#         if MATPLOTLIB_AVAILABLE:
#             self.figure = Figure(figsize=(10, 6), dpi=100)
#             self.canvas = FigureCanvas(self.figure)
#             layout.addWidget(self.canvas)
            
#             self.ax = self.figure.add_subplot(111)
#             self.setup_plot()
#             self.canvas.draw()
#         else:
#             fallback = QLabel("Matplotlib not available - chart disabled")
#             fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
#             layout.addWidget(fallback)
    
#     def set_mode(self, mode: str):
#         """Set chart mode: 'time' for video/camera, 'image' for image sequence"""
#         self.mode = mode
#         self.clear_plot()
            
#     def setup_plot(self):
#         if not MATPLOTLIB_AVAILABLE:
#             return
            
#         self.ax.clear()
        
#         if self.mode == "time":
#             title = 'Real-time Crystal Structure Identification'
#             xlabel = 'Time (seconds)'
#         else:
#             title = 'RHEED Crystal Structure Identification by Image'
#             xlabel = 'Image Sequence'
            
#         self.ax.set_title(title, fontsize=16, fontweight='bold')
#         self.ax.set_xlabel(xlabel, fontsize=14)
#         self.ax.set_ylabel('Crystal Structure Type', fontsize=14)
        
#         self.ax.set_ylim(-1.5, 1.5)
#         self.ax.set_yticks([-1, 0, 1])
#         self.ax.set_yticklabels(['amorphous', 'poly-cryst', 'single-cryst'], fontsize=12)
        
#         # Reference lines with corrected colors
#         self.ax.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='single-cryst')
#         self.ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='poly-cryst')
#         self.ax.axhline(y=-1, color='gray', linestyle='--', alpha=0.5, label='amorphous') 
        
#         self.ax.grid(True, alpha=0.3)
#         self.ax.legend(loc='upper right', fontsize=11)
#         self.figure.tight_layout()
        
#     def add_point(self, x_value, identification: str, image_name: str = ""):
#         """Add a point to the chart.
#         x_value: time_seconds for video/camera mode, image_index for image mode
#         """
#         if not MATPLOTLIB_AVAILABLE:
#             return
            
#         class_to_value = {'single-crystalline': 1, 'poly-crystalline': 0, 'amorphous': -1}
#         value = class_to_value.get(identification, 0)
        
#         self.times.append(x_value)
#         self.values.append(value)
#         self.identifications.append(identification)
#         self.image_names.append(image_name)
        
#         self.setup_plot()
        
#         if len(self.times) > 0:
#             colors = []
#             for cls in self.identifications:
#                 # Corrected color mapping: green=single-crystalline, red=poly-crystalline, gray=amorphous
#                 if cls == 'single-crystalline':
#                     colors.append('green')
#                 elif cls == 'poly-crystalline':
#                     colors.append('red')
#                 else:  # amorphous
#                     colors.append('gray')
            
#             self.ax.scatter(self.times, self.values, c=colors, s=80, alpha=0.8, edgecolors='black', linewidth=1.5)
            
#             if len(self.times) > 1:
#                 self.ax.plot(self.times, self.values, 'k-', alpha=0.6, linewidth=2)
            
#             # Set x-axis limits and labels
#             if self.mode == "image" and len(self.times) > 0:
#                 # For image mode, show image names on x-axis if available
#                 if len(self.times) <= 10:  # Only show labels if not too many
#                     self.ax.set_xticks(self.times)
#                     labels = [name[:15] + "..." if len(name) > 15 else name for name in self.image_names]
#                     self.ax.set_xticklabels(labels, rotation=45, ha='right')
#                 else:
#                     self.ax.set_xticks(range(0, len(self.times), max(1, len(self.times)//10)))
            
#             x_min, x_max = min(self.times), max(self.times)
#             if x_min == x_max:
#                 padding = 0.5 if self.mode == "image" else 5
#                 self.ax.set_xlim(x_min - padding, x_max + padding)
#             else:
#                 padding = (x_max - x_min) * 0.1
#                 self.ax.set_xlim(x_min - padding, x_max + padding)
        
#         self.canvas.draw()
        
#     def clear_plot(self):
#         if not MATPLOTLIB_AVAILABLE:
#             return
#         self.times.clear()
#         self.values.clear() 
#         self.identifications.clear()
#         self.image_names.clear()
#         self.setup_plot()
#         self.canvas.draw()

# class BatchProcessingWorker(QThread):
#     progress = pyqtSignal(int, int, str)  # current, total, current_file
#     finished = pyqtSignal(list)  # results: [(filename, identification, probabilities)]
#     error = pyqtSignal(str)

#     def __init__(self, model, device, image_paths: List[str]):
#         super().__init__()
#         self.model = model
#         self.device = device
#         self.image_paths = image_paths
#         self.should_stop = False

#     def stop(self):
#         self.should_stop = True

#     def run(self):
#         try:
#             results = []
#             total = len(self.image_paths)
            
#             for i, image_path in enumerate(self.image_paths):
#                 if self.should_stop:
#                     break
                    
#                 filename = os.path.basename(image_path)
#                 self.progress.emit(i, total, filename)
                
#                 try:
#                     pred_idx, prob = predict_image(self.model, image_path, self.device)
#                     label = IDX2CLASS[pred_idx]
#                     probs = [float(p) for p in prob]
#                     results.append((filename, label, probs, image_path))
#                 except Exception as e:
#                     print(f"Error processing {filename}: {e}")
#                     results.append((filename, "Error", [0, 0, 0], image_path))
            
#             self.progress.emit(total, total, "Complete")
#             self.finished.emit(results)
#         except Exception as e:
#             traceback.print_exc()
#             self.error.emit(str(e))

# class SimpleBatchResultsWidget(QWidget):
#     """Simplified batch results widget showing only filename and identification"""
#     def __init__(self):
#         super().__init__()
#         self.results = []
#         self.init_ui()
        
#     def init_ui(self):
#         layout = QVBoxLayout(self)
        
#         # Title
#         title = QLabel("<b>Batch Processing Results</b>")
#         title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         title.setStyleSheet("QLabel { font-size: 16px; padding: 10px; }")
#         layout.addWidget(title)
        
#         # Results table - ONLY 2 columns: Filename and Identification
#         self.table = QTableWidget()
#         self.table.setColumnCount(2)
#         self.table.setHorizontalHeaderLabels(["Filename", "Identification"])
        
#         # Make table read-only and adjust columns
#         self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
#         self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
#         self.table.setAlternatingRowColors(True)
        
#         header = self.table.horizontalHeader()
#         header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
#         header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        
#         # Set equal column widths - filename and identification each take half
#         self.table.horizontalHeader().setStretchLastSection(True)
        
#         layout.addWidget(self.table)
        
#         # Export buttons
#         export_layout = QHBoxLayout()
        
#         self.export_csv_btn = QPushButton("Export to CSV")
#         self.export_csv_btn.clicked.connect(self.export_to_csv)
#         self.export_csv_btn.setEnabled(False)
#         export_layout.addWidget(self.export_csv_btn)
        
#         self.clear_results_btn = QPushButton("Clear Results")
#         self.clear_results_btn.clicked.connect(self.clear_results)
#         self.clear_results_btn.setEnabled(False)
#         export_layout.addWidget(self.clear_results_btn)
        
#         export_layout.addStretch()
#         layout.addLayout(export_layout)
        
#     def update_results(self, results: List[Tuple[str, str, List[float], str]]):
#         """Update table with new results - only show filename and identification"""
#         self.results = results
        
#         # Clear and resize table
#         self.table.setRowCount(len(results))
        
#         # Populate table with only 2 columns
#         for row, (filename, identification, probs, filepath) in enumerate(results):
#             # Column 0: Filename
#             filename_item = QTableWidgetItem(filename)
#             self.table.setItem(row, 0, filename_item)
            
#             # Column 1: Identification with color coding
#             identification_item = QTableWidgetItem(identification)
            
#             # Set text color based on identification result - corrected color mapping
#             color_map = {
#                 'single-crystalline': '#28a745',  # Green
#                 'poly-crystalline': '#dc3545',    # Red  
#                 'amorphous': '#6c757d'            # Gray
#             }
#             text_color = color_map.get(identification, '#333')  # Default black
#             identification_item.setForeground(QColor(text_color))
#             identification_item.setData(Qt.ItemDataRole.UserRole, text_color)  # Store color for reference
            
#             self.table.setItem(row, 1, identification_item)
        
#         self.export_csv_btn.setEnabled(True)
#         self.clear_results_btn.setEnabled(True)
        
#     def export_to_csv(self):
#         """Export results to CSV - simple format"""
#         if not self.results:
#             return
            
#         filepath, _ = QFileDialog.getSaveFileName(
#             self, "Export Results", "batch_results.csv", "CSV Files (*.csv)")
        
#         if filepath:
#             try:
#                 with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
#                     writer = csv.writer(csvfile)
#                     writer.writerow(["Filename", "Identification", "File_Path"])
                    
#                     for filename, identification, probs, file_path in self.results:
#                         writer.writerow([filename, identification, file_path])
                
#                 QMessageBox.information(self, "Export Complete", f"Results exported to:\n{filepath}")
#             except Exception as e:
#                 QMessageBox.critical(self, "Export Error", f"Failed to export results:\n{str(e)}")
    
#     def clear_results(self):
#         """Clear all results"""
#         self.results.clear()
#         self.table.setRowCount(0)
#         self.export_csv_btn.setEnabled(False)
#         self.clear_results_btn.setEnabled(False)

# class InferenceWorker(QThread):
#     finished = pyqtSignal(str, list)
#     error = pyqtSignal(str)

#     def __init__(self, model, device, image_data):
#         super().__init__()
#         self.model = model
#         self.device = device
        
#         # Handle different input types
#         if isinstance(image_data, str):
#             # File path
#             self.image_path = image_data
#             self.image_array = None
#             self.input_type = "file"
#         else:
#             # numpy array
#             self.image_path = None
#             self.image_array = image_data
#             self.input_type = "array"

#     def run(self):
#         try:
#             if self.input_type == "file":
#                 # Process from file path
#                 pred_idx, prob = predict_image(self.model, self.image_path, self.device)
#             else:
#                 # Process from numpy array - need to save to temporary file
#                 temp_path = self.save_array_to_temp_file(self.image_array)
#                 try:
#                     pred_idx, prob = predict_image(self.model, temp_path, self.device)
#                 finally:
#                     # Clean up temporary file
#                     try:
#                         os.unlink(temp_path)
#                     except:
#                         pass
            
#             label = IDX2CLASS[pred_idx]
#             probs = [float(p) for p in prob]
#             self.finished.emit(label, probs)
            
#         except Exception as e:
#             import traceback
#             traceback.print_exc()
#             self.error.emit(str(e))

#     def save_array_to_temp_file(self, img_array):
#         """Save numpy array to temporary file"""
#         try:
#             # Create temporary file
#             with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
#                 temp_path = tmp.name
            
#             # Ensure correct image format
#             if len(img_array.shape) == 2:
#                 # Grayscale image
#                 cv2.imwrite(temp_path, img_array)
#             elif len(img_array.shape) == 3:
#                 if img_array.shape[2] == 3:
#                     # RGB image, need to convert to BGR for saving
#                     bgr_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
#                     cv2.imwrite(temp_path, bgr_image)
#                 elif img_array.shape[2] == 1:
#                     # Single channel but has third dimension
#                     gray_image = img_array[:, :, 0]
#                     cv2.imwrite(temp_path, gray_image)
#                 else:
#                     # Other cases, try to save first channel
#                     cv2.imwrite(temp_path, img_array[:, :, 0])
#             else:
#                 raise ValueError(f"Unsupported image dimensions: {img_array.shape}")
            
#             return temp_path
            
#         except Exception as e:
#             raise Exception(f"Failed to save temporary file: {e}")

# class MainWindow(QMainWindow):
#     def __init__(self):
#         super().__init__()
#         self.setWindowTitle("AICryst")
#         self.resize(1800, 1000)
#         self.setAcceptDrops(True)

#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.weights_path = "best_resnet18_diffraction_3cls.pth"
#         self.model = None

#         self.current_path: Optional[str] = None
#         self.orig_img: Optional[np.ndarray] = None
#         self.current_video_path: Optional[str] = None
        
#         # Image history tracking
#         self.image_history = []  # List of (filename, identification, probabilities)
#         self.image_counter = 0   # Counter for image sequence
        
#         # Camera history tracking
#         self.camera_history = []
#         self.camera_start_time = None
        
#         # Batch processing
#         self.batch_worker = None

#         self.setup_ui()
#         self._try_load_model(initial=True)

#     def setup_ui(self):
#         main_widget = QWidget()
#         self.setCentralWidget(main_widget)
        
#         self.tab_widget = QTabWidget()
#         main_layout = QVBoxLayout(main_widget)
#         main_layout.addWidget(self.tab_widget)
        
#         # Tab 1: Image Processing
#         self.setup_image_processing_tab()
        
#         # Tab 2: Video Processing
#         self.setup_video_processing_tab()
        
#         # Tab 3: Live Analysis (Camera)
#         self.setup_live_analysis_tab()
        
#         self.setup_menus_and_toolbar()

#     def setup_image_processing_tab(self):
#         """Setup Image Processing tab with chart visualization - 50:50 layout"""
#         image_tab = QWidget()
#         self.tab_widget.addTab(image_tab, "Image Processing")
        
#         image_layout = QHBoxLayout(image_tab)
#         image_splitter = QSplitter(Qt.Orientation.Horizontal)
        
#         # Left panel - image display and processing (50%)
#         left_panel = QWidget()
#         left_panel.setMinimumWidth(300)
#         left_layout = QVBoxLayout(left_panel)
#         left_layout.setContentsMargins(5, 5, 5, 5)
        
#         # Single image processing group
#         single_group = QGroupBox("Single Image Processing")
#         single_layout = QVBoxLayout(single_group)
        
#         self.view_orig = ImageView("Original Image")
#         single_layout.addWidget(self.view_orig)
        
#         # Single image controls
#         single_controls = QHBoxLayout()
#         single_open_btn = QPushButton("Open Image")
#         single_open_btn.clicked.connect(self.action_open_image)
#         single_controls.addWidget(single_open_btn)
        
#         single_identify_btn = QPushButton("Run Identification")
#         single_identify_btn.clicked.connect(self._run_image_identification)
#         single_controls.addWidget(single_identify_btn)
        
#         single_controls.addStretch()
#         single_layout.addLayout(single_controls)
        
#         # Current image prediction
#         current_image_widget = QWidget()
#         current_image_widget.setStyleSheet("QWidget { border: 2px solid #007acc; background-color: #f0f8ff; padding: 10px; }")
#         current_image_layout = QVBoxLayout(current_image_widget)
        
#         current_image_title = QLabel("<b>Current Image Result</b>")
#         current_image_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         current_image_title.setStyleSheet("QLabel { font-size: 14px; }")
#         current_image_layout.addWidget(current_image_title)
        
#         self.image_result_label = QLabel("No identification yet")
#         self.image_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         self.image_result_label.setStyleSheet("QLabel { font-size: 18px; font-weight: bold; padding: 10px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
#         current_image_layout.addWidget(self.image_result_label)
        
#         # Probability details with progress bars
#         self.prob_details_widget = QWidget()
#         self.prob_details_widget.setStyleSheet("QWidget { background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 5px; padding: 5px; }")
#         prob_layout = QVBoxLayout(self.prob_details_widget)
#         prob_layout.setSpacing(3)
        
#         # Create progress bars for each class - corrected colors
#         self.prob_bars = {}
#         class_names = ['single-crystalline', 'poly-crystalline', 'amorphous']
#         colors = ['#28a745', '#dc3545', '#6c757d']  # Green, Red, Gray
        
#         for i, (class_name, color) in enumerate(zip(class_names, colors)):
#             row_layout = QHBoxLayout()
            
#             label = QLabel(f"{class_name}:")
#             label.setFixedWidth(100)
#             label.setStyleSheet("QLabel { font-size: 10px; color: #333; }")
#             row_layout.addWidget(label)
            
#             progress_bar = QProgressBar()
#             progress_bar.setRange(0, 100)
#             progress_bar.setValue(0)
#             progress_bar.setTextVisible(True)
#             progress_bar.setFixedHeight(15)
#             progress_bar.setStyleSheet(f"""
#                 QProgressBar {{
#                     border: 1px solid #ccc;
#                     border-radius: 3px;
#                     text-align: center;
#                     font-size: 9px;
#                 }}
#                 QProgressBar::chunk {{
#                     background-color: {color};
#                     border-radius: 2px;
#                 }}
#             """)
#             row_layout.addWidget(progress_bar)
            
#             self.prob_bars[class_name] = progress_bar
#             prob_layout.addLayout(row_layout)
        
#         current_image_layout.addWidget(self.prob_details_widget)
#         single_layout.addWidget(current_image_widget)
        
#         left_layout.addWidget(single_group, 3)
        
#         # Batch processing group (compact)
#         batch_group = QGroupBox("Batch Processing")
#         batch_layout = QVBoxLayout(batch_group)
        
#         # Batch controls
#         batch_controls = QHBoxLayout()
        
#         batch_folder_btn = QPushButton("Folder")
#         batch_folder_btn.clicked.connect(self.select_batch_folder)
#         batch_controls.addWidget(batch_folder_btn)
        
#         batch_files_btn = QPushButton("Files")
#         batch_files_btn.clicked.connect(self.select_batch_files)
#         batch_controls.addWidget(batch_files_btn)
        
#         self.batch_start_btn = QPushButton("Start")
#         self.batch_start_btn.clicked.connect(self.start_batch_processing)
#         self.batch_start_btn.setEnabled(False)
#         batch_controls.addWidget(self.batch_start_btn)
        
#         self.batch_stop_btn = QPushButton("Stop")
#         self.batch_stop_btn.clicked.connect(self.stop_batch_processing)
#         self.batch_stop_btn.setEnabled(False)
#         batch_controls.addWidget(self.batch_stop_btn)
        
#         batch_layout.addLayout(batch_controls)
        
#         # Batch progress
#         self.batch_progress = QProgressBar()
#         self.batch_progress.setVisible(False)
#         batch_layout.addWidget(self.batch_progress)
        
#         self.batch_status = QLabel("No batch job selected")
#         self.batch_status.setStyleSheet("QLabel { font-size: 11px; }")
#         batch_layout.addWidget(self.batch_status)
        
#         left_layout.addWidget(batch_group, 1)
        
#         # Store selected files for batch processing
#         self.batch_files = []
        
#         image_splitter.addWidget(left_panel)
        
#         # Right panel - Image processing chart (50% - chart fills entire panel)
#         chart_widget = QWidget()
#         chart_widget.setMinimumWidth(300)
#         chart_widget.setStyleSheet("QWidget { border: 2px solid #007acc; background-color: #f0f8ff; padding: 10px; }")
#         chart_layout = QVBoxLayout(chart_widget)
#         chart_layout.setContentsMargins(0, 0, 0, 0)
#         chart_layout.setSpacing(5)
        
#         # Chart title and controls
#         chart_header = QHBoxLayout()
#         chart_title = QLabel("<b>Image Processing Results Timeline</b>")
#         chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         chart_title.setStyleSheet("QLabel { font-size: 18px; padding: 10px; }")
#         chart_header.addWidget(chart_title)
        
#         # Toggle between single and batch results
#         self.chart_mode_combo = QComboBox()
#         self.chart_mode_combo.addItems(["Single Images", "Batch Results"])
#         self.chart_mode_combo.currentTextChanged.connect(self.on_chart_mode_changed)
#         self.chart_mode_combo.setStyleSheet("QComboBox { font-size: 12px; }")
#         chart_header.addWidget(self.chart_mode_combo)
        
#         chart_layout.addLayout(chart_header)
        
#         # Image identification chart
#         self.image_identification_chart = IdentificationChart(mode="image")
#         chart_layout.addWidget(self.image_identification_chart, 1)
        
#         # Chart control buttons
#         chart_buttons = QHBoxLayout()
        
#         clear_image_chart_btn = QPushButton("Clear Chart")
#         clear_image_chart_btn.clicked.connect(self.clear_image_chart)
#         clear_image_chart_btn.setStyleSheet("QPushButton { background-color: #dc3545; color: white; padding: 8px; margin: 5px; }")
#         chart_buttons.addWidget(clear_image_chart_btn)
        
#         # Export chart data
#         export_chart_btn = QPushButton("Export Chart Data")
#         export_chart_btn.clicked.connect(self.export_image_chart_data)
#         export_chart_btn.setStyleSheet("QPushButton { background-color: #28a745; color: white; padding: 8px; margin: 5px; }")
#         chart_buttons.addWidget(export_chart_btn)
        
#         chart_buttons.addStretch()
#         chart_layout.addLayout(chart_buttons)
        
#         # Batch results widget (now embedded in chart panel)
#         self.batch_results_widget = SimpleBatchResultsWidget()
#         self.batch_results_widget.setVisible(False)  # Initially hidden
#         chart_layout.addWidget(self.batch_results_widget)
        
#         image_splitter.addWidget(chart_widget)
        
#         # Set 50:50 split for left-right panels
#         image_splitter.setSizes([750, 750])
#         image_splitter.setChildrenCollapsible(False)
        
#         image_layout.addWidget(image_splitter)

#     def setup_video_processing_tab(self):
#         """Setup Video Processing tab with 50:50 layout - chart fills entire right panel"""
#         video_tab = QWidget()
#         self.tab_widget.addTab(video_tab, "Video Processing")
        
#         video_layout = QHBoxLayout(video_tab)
#         video_splitter = QSplitter(Qt.Orientation.Horizontal)
        
#         # Left panel - video player (50%) - with proper size constraints
#         left_panel = QWidget()
#         left_panel.setMinimumWidth(300)  # Set minimum width
#         left_layout = QVBoxLayout(left_panel)
#         left_layout.setContentsMargins(5, 5, 5, 5)
        
#         self.video_player = VideoPlayerWidget()
#         self.video_player.frame_changed.connect(self.on_video_frame_changed)
#         self.video_player.parent_window = self  # Set parent reference for identification
#         left_layout.addWidget(self.video_player)
        
#         video_splitter.addWidget(left_panel)
        
#         # Right panel - analysis chart (50% - chart fills entire panel)
#         chart_widget = QWidget()
#         chart_widget.setMinimumWidth(300)  # Set minimum width
#         chart_widget.setStyleSheet("QWidget { border: 2px solid #6f42c1; background-color: #f8f4ff; padding: 10px; }")
#         chart_layout = QVBoxLayout(chart_widget)
#         chart_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins
#         chart_layout.setSpacing(5)  # Minimal spacing
        
#         chart_title = QLabel("<b>Video Frame Identification Timeline</b>")
#         chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         chart_title.setStyleSheet("QLabel { font-size: 18px; padding: 10px; }")
#         chart_layout.addWidget(chart_title)
        
#         # Video identification chart - takes most of the space
#         self.video_identification_chart = IdentificationChart(mode="time")
#         chart_layout.addWidget(self.video_identification_chart, 1)
        
#         # Add clear button
#         clear_video_chart_btn = QPushButton("Clear Chart")
#         clear_video_chart_btn.clicked.connect(self.clear_video_history)
#         clear_video_chart_btn.setStyleSheet("QPushButton { background-color: #dc3545; color: white; padding: 8px; margin: 5px; }")
#         chart_layout.addWidget(clear_video_chart_btn)
        
#         video_splitter.addWidget(chart_widget)
        
#         # Set 50:50 split for left-right panels and make splitter non-collapsible
#         video_splitter.setSizes([750, 750])
#         video_splitter.setChildrenCollapsible(False)
        
#         video_layout.addWidget(video_splitter)

#     def setup_live_analysis_tab(self):
#         """Setup Live Analysis tab with 50:50 layout - chart fills entire right panel"""
#         live_tab = QWidget()
#         self.tab_widget.addTab(live_tab, "Live Analysis")
        
#         live_layout = QHBoxLayout(live_tab)
#         live_splitter = QSplitter(Qt.Orientation.Horizontal)
        
#         # Left panel - camera (50%) - with proper size constraints
#         left_panel = QWidget()
#         left_panel.setMinimumWidth(300)  # Set minimum width
#         left_layout = QVBoxLayout(left_panel)
#         left_layout.setContentsMargins(5, 5, 5, 5)
        
#         self.camera_widget = CameraWidget()
#         self.camera_widget.frame_captured.connect(self.on_camera_frame_captured)
#         left_layout.addWidget(self.camera_widget)
        
#         live_splitter.addWidget(left_panel)
        
#         # Right panel - analysis chart (50% - chart fills entire panel)
#         chart_widget = QWidget()
#         chart_widget.setMinimumWidth(300)  # Set minimum width
#         chart_widget.setStyleSheet("QWidget { border: 2px solid #28a745; background-color: #f0fff0; padding: 10px; }")
#         chart_layout = QVBoxLayout(chart_widget)
#         chart_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins
#         chart_layout.setSpacing(5)  # Minimal spacing
        
#         chart_title = QLabel("<b>Live Camera Identification Timeline</b>")
#         chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
#         chart_title.setStyleSheet("QLabel { font-size: 18px; padding: 10px; }")
#         chart_layout.addWidget(chart_title)
        
#         # Live identification chart - takes most of the space
#         self.live_identification_chart = IdentificationChart(mode="time")
#         chart_layout.addWidget(self.live_identification_chart, 1)
        
#         # Add clear button
#         clear_live_chart_btn = QPushButton("Clear Chart")
#         clear_live_chart_btn.clicked.connect(self.clear_live_history)
#         clear_live_chart_btn.setStyleSheet("QPushButton { background-color: #dc3545; color: white; padding: 8px; margin: 5px; }")
#         chart_layout.addWidget(clear_live_chart_btn)
        
#         live_splitter.addWidget(chart_widget)
        
#         # Set 50:50 split for left-right panels and make splitter non-collapsible
#         live_splitter.setSizes([750, 750])
#         live_splitter.setChildrenCollapsible(False)
        
#         live_layout.addWidget(live_splitter)

#     def setup_menus_and_toolbar(self):
#         tb = QToolBar("Tools")
#         tb.setIconSize(QSize(16, 16))
#         self.addToolBar(tb)

#         act_open_img = QAction("Open Image", self)
#         act_open_img.setShortcut("Ctrl+O")
#         act_open_img.triggered.connect(self.action_open_image)
#         tb.addAction(act_open_img)
        
#         act_open_vid = QAction("Open Video", self)
#         act_open_vid.setShortcut("Ctrl+Shift+O")
#         act_open_vid.triggered.connect(self.action_open_video)
#         tb.addAction(act_open_vid)

#         act_run = QAction("Run Identification", self)
#         act_run.setShortcut("Ctrl+R")
#         act_run.triggered.connect(self.action_run)
#         tb.addAction(act_run)
        
#         tb.addSeparator()
        
#         act_batch_folder = QAction("Batch Folder", self)
#         act_batch_folder.setShortcut("Ctrl+B")
#         act_batch_folder.triggered.connect(self.select_batch_folder)
        
#         act_batch_files = QAction("Batch Files", self)
#         act_batch_files.setShortcut("Ctrl+Shift+B")
#         act_batch_files.triggered.connect(self.select_batch_files)

#         act_w = QAction("Choose Weights", self)
#         act_w.setShortcut("Ctrl+W")
#         act_w.triggered.connect(self.action_choose_weights)

#         menubar = self.menuBar()
        
#         m_file = menubar.addMenu("&File")
#         m_file.addAction(act_open_img)
#         m_file.addAction(act_open_vid)
#         m_file.addSeparator()
#         m_file.addAction(act_batch_folder)
#         m_file.addAction(act_batch_files)
#         m_file.addSeparator()
#         m_file.addAction(act_w)

#         m_tools = menubar.addMenu("&Tools")
#         m_tools.addAction(act_run)

#         self.status = QStatusBar()
#         self.setStatusBar(self.status)
#         self.status.showMessage("Ready")

#     def dragEnterEvent(self, event):
#         if event.mimeData().hasUrls():
#             urls = event.mimeData().urls()
#             if urls:
#                 path = urls[0].toLocalFile()
#                 ext = os.path.splitext(path)[1].lower()
#                 if ext in IMG_EXTS or ext in VID_EXTS:
#                     event.acceptProposedAction()
#                     return
#         event.ignore()

#     def dropEvent(self, event):
#         urls = event.mimeData().urls()
#         if not urls: 
#             return
#         path = urls[0].toLocalFile()
#         ext = os.path.splitext(path)[1].lower()
        
#         if ext in IMG_EXTS:
#             self._load_image(path)
#             self.tab_widget.setCurrentIndex(0)  # Image Processing tab
#         elif ext in VID_EXTS:
#             self._load_video(path)
#             self.tab_widget.setCurrentIndex(1)  # Video Processing tab

#     def on_camera_frame_captured(self, frame: np.ndarray):
#         """Process camera captured frame for identification"""
#         if not self.model:
#             QMessageBox.information(self, "Model", "Model not loaded")
#             return
            
#         # Set start time
#         if self.camera_start_time is None:
#             self.camera_start_time = time.time()
            
#         self.status.showMessage("Identifying camera frame...")
        
#         # Ensure correct image format - for BayerRG8 format
#         try:
#             processed_frame = None
            
#             if frame.ndim == 2:  # Single channel grayscale
#                 # If Bayer pattern, convert to RGB first
#                 if hasattr(self.camera_widget, 'current_pixel_format') and self.camera_widget.current_pixel_format == 'BayerRG8':
#                     # Perform Bayer to RGB conversion
#                     try:
#                         rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BAYER_RG2RGB)
#                         processed_frame = rgb_frame
#                         print("Camera frame: BayerRG8 converted to RGB")
#                     except Exception as e:
#                         print(f"Bayer conversion failed: {e}")
#                         # Fallback to grayscale
#                         processed_frame = np.stack([frame] * 3, axis=-1)
#                 else:
#                     # Normal grayscale, convert to 3-channel
#                     processed_frame = np.stack([frame] * 3, axis=-1)
                    
#             elif frame.ndim == 3 and frame.shape[2] == 3:  # RGB image
#                 processed_frame = frame
#             else:
#                 print(f"Unsupported image format: {frame.shape}")
#                 self.status.showMessage("Unsupported image format", 5000)
#                 return
            
#             # Ensure correct data type
#             if processed_frame.dtype != np.uint8:
#                 if processed_frame.max() <= 1.0:
#                     processed_frame = (processed_frame * 255).astype(np.uint8)
#                 else:
#                     processed_frame = processed_frame.astype(np.uint8)
            
#             print(f"Preparing to identify image, size: {processed_frame.shape}, type: {processed_frame.dtype}")
            
#             # Start inference
#             self.camera_inf_worker = InferenceWorker(self.model, self.device, processed_frame)
#             self.camera_inf_worker.finished.connect(self._on_camera_infer_finished)
#             self.camera_inf_worker.error.connect(self._on_infer_error)
#             self.camera_inf_worker.start()
            
#         except Exception as e:
#             print(f"Processing camera frame error: {e}")
#             self.status.showMessage(f"Processing camera frame error: {e}", 5000)

#     def _on_camera_infer_finished(self, label: str, probs: list):
#         """Handle camera inference completion"""
#         elapsed_time = time.time() - self.camera_start_time if self.camera_start_time else 0
        
#         # Update chart
#         self.live_identification_chart.add_point(elapsed_time, label)
        
#         top_idx = int(np.argmax(probs))
#         self.status.showMessage(f"Camera [{elapsed_time:.2f}s]: {label.upper()} (prob={probs[top_idx]:.3f})", 5000)

#     def on_chart_mode_changed(self, mode: str):
#         """Handle chart mode change between single images and batch results"""
#         if mode == "Single Images":
#             self.image_identification_chart.setVisible(True)
#             self.batch_results_widget.setVisible(False)
#         else:  # "Batch Results"
#             self.image_identification_chart.setVisible(False)
#             self.batch_results_widget.setVisible(True)
    
#     def clear_image_chart(self):
#         """Clear image processing chart"""
#         self.image_identification_chart.clear_plot()
#         self.image_history.clear()
#         self.image_counter = 0
        
#     def export_image_chart_data(self):
#         """Export image chart data to CSV"""
#         if not self.image_history:
#             QMessageBox.information(self, "No Data", "No chart data to export.")
#             return
            
#         filepath, _ = QFileDialog.getSaveFileName(
#             self, "Export Chart Data", "image_chart_data.csv", "CSV Files (*.csv)")
        
#         if filepath:
#             try:
#                 with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
#                     writer = csv.writer(csvfile)
#                     writer.writerow(["Image_Index", "Filename", "Identification", "Single_Crystalline_Prob", "Poly_Crystalline_Prob", "Amorphous_Prob"])
                    
#                     for i, (filename, identification, probs) in enumerate(self.image_history):
#                         writer.writerow([i+1, filename, identification, probs[1], probs[0], probs[2]])  # Note: probs order is poly, single, amorphous
                
#                 QMessageBox.information(self, "Export Complete", f"Chart data exported to:\n{filepath}")
#             except Exception as e:
#                 QMessageBox.critical(self, "Export Error", f"Failed to export chart data:\n{str(e)}")

#     def clear_live_history(self):
#         """Clear live analysis identification history"""
#         self.live_identification_chart.clear_plot()
#         self.camera_start_time = None

#     def clear_video_history(self):
#         """Clear video identification history"""
#         self.video_identification_chart.clear_plot()

#     def select_batch_folder(self):
#         """Select a folder for batch processing"""
#         folder = QFileDialog.getExistingDirectory(self, "Select Folder for Batch Processing")
#         if folder:
#             # Find all image files in the folder (recursively)
#             image_files = []
#             for root, dirs, files in os.walk(folder):
#                 for file in files:
#                     if os.path.splitext(file)[1].lower() in IMG_EXTS:
#                         image_files.append(os.path.join(root, file))
            
#             if image_files:
#                 self.batch_files = sorted(image_files)
#                 self.update_batch_info()
#                 self.batch_start_btn.setEnabled(True)
#                 self.status.showMessage(f"Selected {len(image_files)} images from folder: {folder}")
#             else:
#                 QMessageBox.information(self, "No Images", "No image files found in the selected folder.")

#     def select_batch_files(self):
#         """Select individual files for batch processing"""
#         files, _ = QFileDialog.getOpenFileNames(
#             self, "Select Images for Batch Processing", "", 
#             "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        
#         if files:
#             self.batch_files = files
#             self.update_batch_info()
#             self.batch_start_btn.setEnabled(True)
#             self.status.showMessage(f"Selected {len(files)} images for batch processing")

#     def update_batch_info(self):
#         """Update the batch info display"""
#         if not self.batch_files:
#             self.batch_info.setPlainText("No files selected for batch processing")
#             return
        
#         info_text = f"Selected {len(self.batch_files)} files:\n"
#         for i, file in enumerate(self.batch_files[:10]):  # Show first 10 files
#             info_text += f"{i+1}. {os.path.basename(file)}\n"
        
#         if len(self.batch_files) > 10:
#             info_text += f"... and {len(self.batch_files) - 10} more files"
        
#         self.batch_info.setPlainText(info_text)

#     def start_batch_processing(self):
#         """Start batch processing of selected images"""
#         if not self.model:
#             QMessageBox.information(self, "Model", "Model not loaded.")
#             return
        
#         if not self.batch_files:
#             QMessageBox.information(self, "Batch Processing", "No files selected for batch processing.")
#             return
        
#         # Set up UI for batch processing
#         self.batch_start_btn.setEnabled(False)
#         self.batch_stop_btn.setEnabled(True)
#         self.batch_progress.setVisible(True)
#         self.batch_progress.setRange(0, len(self.batch_files))
#         self.batch_progress.setValue(0)
        
#         # Start batch processing worker
#         self.batch_worker = BatchProcessingWorker(self.model, self.device, self.batch_files)
#         self.batch_worker.progress.connect(self.on_batch_progress)
#         self.batch_worker.finished.connect(self.on_batch_finished)
#         self.batch_worker.error.connect(self.on_batch_error)
#         self.batch_worker.start()
        
#         self.status.showMessage("Starting batch processing...")

#     def stop_batch_processing(self):
#         """Stop batch processing"""
#         if self.batch_worker:
#             self.batch_worker.stop()
#             self.batch_worker.wait()
        
#         self.reset_batch_ui()
#         self.status.showMessage("Batch processing stopped")

#     def reset_batch_ui(self):
#         """Reset batch processing UI elements"""
#         self.batch_start_btn.setEnabled(len(self.batch_files) > 0)
#         self.batch_stop_btn.setEnabled(False)
#         self.batch_progress.setVisible(False)
#         self.batch_status.setText("Ready for batch processing" if self.batch_files else "No batch job selected")

#     def on_batch_progress(self, current: int, total: int, filename: str):
#         """Update batch processing progress"""
#         self.batch_progress.setValue(current)
#         self.batch_status.setText(f"Processing {current+1}/{total}: {filename}")

#     def on_batch_finished(self, results: List[Tuple[str, str, List[float], str]]):
#         """Handle batch processing completion"""
#         self.reset_batch_ui()
        
#         # Update batch results widget
#         self.batch_results_widget.update_results(results)
        
#         # Automatically switch to batch results view
#         self.chart_mode_combo.setCurrentText("Batch Results")
        
#         # Show summary
#         total = len(results)
#         single_count = sum(1 for _, cls, _, _ in results if cls == "single-crystalline")
#         poly_count = sum(1 for _, cls, _, _ in results if cls == "poly-crystalline")
#         amorphous_count = sum(1 for _, cls, _, _ in results if cls == "amorphous")
#         error_count = sum(1 for _, cls, _, _ in results if cls == "Error")
        
#         summary = f"Batch processing complete!\n"
#         summary += f"Total: {total} images\n"
#         summary += f"single-crystalline: {single_count}\n"
#         summary += f"poly-crystalline: {poly_count}\n"
#         summary += f"amorphous: {amorphous_count}"
#         if error_count > 0:
#             summary += f"\nErrors: {error_count}"
        
#         QMessageBox.information(self, "Batch Processing Complete", summary)
#         self.status.showMessage(f"Batch processing complete: {total} images processed")

#     def on_batch_error(self, error_msg: str):
#         """Handle batch processing error"""
#         self.reset_batch_ui()
#         QMessageBox.critical(self, "Batch Processing Error", f"Batch processing failed:\n{error_msg}")
#         self.status.showMessage("Batch processing failed")

#     def action_open_image(self):
#         path, _ = QFileDialog.getOpenFileName(
#             self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
#         if path:
#             self._load_image(path)
#             self.tab_widget.setCurrentIndex(0)  # Switch to Image Processing tab
            
#     def action_open_video(self):
#         path, _ = QFileDialog.getOpenFileName(
#             self, "Open Video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm)")
#         if path:
#             self._load_video(path)
#             self.tab_widget.setCurrentIndex(1)  # Switch to Video Processing tab

#     def action_run(self):
#         current_tab = self.tab_widget.currentIndex()
        
#         if current_tab == 0:  # Image Processing
#             self._run_image_identification()
#         elif current_tab == 1:  # Video Processing
#             self._run_video_frame_identification()
#         elif current_tab == 2:  # Live Analysis
#             if self.camera_widget.is_running:
#                 self.camera_widget.capture_single_frame()
#             else:
#                 QMessageBox.information(self, "Camera", "Please start the camera first.")
    
#     def action_choose_weights(self):
#         path, _ = QFileDialog.getOpenFileName(self, "Choose Weights (.pth)", "", "PyTorch Weights (*.pth)")
#         if path:
#             self.weights_path = path
#             self._try_load_model(initial=False)

#     def _run_image_identification(self):
#         if not self.model:
#             QMessageBox.information(self, "Model", "Model not loaded.")
#             return
#         if not self.current_path:
#             QMessageBox.information(self, "Run", "Please open an image first.")
#             return
#         self.status.showMessage("Running image identification…")
#         self.image_result_label.setText("Identifying...")
#         self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; color: orange; padding: 20px; background-color: #fff3cd; border: 2px solid orange; border-radius: 8px; }")
#         self._start_image_infer()

#     def _load_image(self, path: str):
#         img = imread(path)
#         if img is None:
#             QMessageBox.warning(self, "Open", "Failed to open image.")
#             return
#         self.current_path = path
#         self.orig_img = img
#         self.view_orig.set_image(self.orig_img)
#         self.image_result_label.setText("No identification yet")
#         self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; padding: 20px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
        
#         # Reset progress bars
#         for progress_bar in self.prob_bars.values():
#             progress_bar.setValue(0)
#         self.prob_details_widget.setVisible(False)
#         self.status.showMessage(f"Loaded image: {os.path.basename(path)}")
        
#     def _load_video(self, path: str):
#         success = self.video_player.load_video(path)
#         if not success:
#             QMessageBox.warning(self, "Open Video", "Failed to open video file.")
#             return
#         self.current_video_path = path
#         self.clear_video_history()
#         self.status.showMessage(f"Loaded video: {os.path.basename(path)} ({self.video_player.total_frames} frames)")

#     def on_video_frame_changed(self, frame: np.ndarray, frame_num: int):
#         # Don't clear result when frame changes - keep last analysis visible
#         pass

#     def clear_image_history(self):
#         """Clear image processing history and chart"""
#         self.image_history.clear()
#         self.image_counter = 0
#         self.image_identification_chart.clear_plot()
#         self.image_result_label.setText("No identification yet")
#         self.image_result_label.setStyleSheet("QLabel { font-size: 18px; font-weight: bold; padding: 10px; background-color: white; border: 2px solid #ccc; border-radius: 8px; }")
        
#         # Reset progress bars
#         for progress_bar in self.prob_bars.values():
#             progress_bar.setValue(0)
#         self.prob_details_widget.setVisible(False)

#     def _try_load_model(self, initial: bool = False):
#         try:
#             if not os.path.isfile(self.weights_path):
#                 if initial:
#                     self.status.showMessage(f"Weights not found: {self.weights_path}")
#                 else:
#                     QMessageBox.warning(self, "Weights", f"File not found:\n{self.weights_path}")
#                 self.model = None
#                 return
#             self.status.showMessage(f"Loading model: {self.weights_path}")
#             self.model = load_model(self.weights_path, self.device)
#             self.status.showMessage(f"Model loaded ({self.device}): {os.path.basename(self.weights_path)}", 5000)
#         except Exception as e:
#             traceback.print_exc()
#             self.model = None
#             QMessageBox.critical(self, "Model Error", f"Failed to load model:\n{e}")
#             self.status.showMessage("Model load failed")

#     def _start_image_infer(self):
#         self.image_inf_worker = InferenceWorker(self.model, self.device, self.current_path)
#         self.image_inf_worker.finished.connect(self._on_image_infer_finished)
#         self.image_inf_worker.error.connect(self._on_infer_error)
#         self.image_inf_worker.start()
        
#     def _start_video_infer(self, temp_path: str):
#         self.video_inf_worker = InferenceWorker(self.model, self.device, temp_path)
#         self.video_inf_worker.finished.connect(lambda label, probs: self._on_video_infer_finished(label, probs, temp_path))
#         self.video_inf_worker.error.connect(self._on_infer_error)
#         self.video_inf_worker.start()

#     def _on_image_infer_finished(self, label: str, probs: list):
#         # Corrected color mapping
#         colors = {'single-crystalline': ('#28a745', '#d4edda'), 'poly-crystalline': ("#dc3545", '#f8d7da'), 'amorphous': ('#6c757d', '#e2e3e4')}
#         text_color, bg_color = colors.get(label, ('#333', 'white'))
        
#         # Get filename for display
#         filename = os.path.basename(self.current_path) if self.current_path else "Unknown"
        
#         # Update main result
#         self.image_result_label.setText(f"{filename}: {label.upper()}")
#         self.image_result_label.setStyleSheet(f"QLabel {{ font-size: 18px; font-weight: bold; color: {text_color}; background-color: {bg_color}; border: 3px solid {text_color}; padding: 10px; border-radius: 8px; }}")
        
#         # Update probability details with progress bars
#         class_names = ['poly-crystalline', 'single-crystalline', 'amorphous']  # Corrected order
#         for i, class_name in enumerate(class_names):
#             percentage = probs[i] * 100
#             if class_name in self.prob_bars:
#                 self.prob_bars[class_name].setValue(int(percentage))
        
#         self.prob_details_widget.setVisible(True)
        
#         # Add to history and chart
#         self.image_counter += 1
#         self.image_history.append((filename, label, probs))
        
#         # Add point to chart (use image_counter as x-value, filename as label)
#         self.image_identification_chart.add_point(self.image_counter, label, filename)
        
#         top_idx = int(np.argmax(probs))
#         self.status.showMessage(f"Image: {filename} → {label.upper()} (prob={probs[top_idx]:.3f})", 8000)

#     def _on_video_infer_finished(self, label: str, probs: list, temp_path: str):
#         frame_num = self.video_player.current_frame
#         time_seconds = frame_num / self.video_player.fps
        
#         # Update chart
#         self.video_identification_chart.add_point(time_seconds, label)
        
#         top_idx = int(np.argmax(probs))
#         self.status.showMessage(f"Frame {frame_num} [{time_seconds:.2f}s]: {label.upper()} (prob={probs[top_idx]:.3f})", 8000)
        
#         # Clean up
#         try:
#             os.unlink(temp_path)
#         except:
#             pass

#     def _on_infer_error(self, msg: str):
#         QMessageBox.critical(self, "Identification Error", msg)
#         self.status.showMessage("Identification failed", 5000)
#         # Reset result labels based on current tab
#         current_tab = self.tab_widget.currentIndex()
#         if current_tab == 0:  # Image Processing mode
#             self.image_result_label.setText("Identification failed")
#             self.image_result_label.setStyleSheet("QLabel { font-size: 22px; font-weight: bold; color: red; padding: 20px; background-color: #f8d7da; border: 2px solid red; border-radius: 8px; }")
            
#             # Reset progress bars
#             for progress_bar in self.prob_bars.values():
#                 progress_bar.setValue(0)
#             self.prob_details_widget.setVisible(False)

#     def _run_video_frame_identification(self):
#         if not self.model:
#             QMessageBox.information(self, "Model", "Model not loaded.")
#             return
#         if not self.current_video_path:
#             QMessageBox.information(self, "Run", "Please open a video first.")
#             return
            
#         current_frame = self.video_player.get_current_frame()
#         if current_frame is None:
#             QMessageBox.warning(self, "Frame Error", "Could not extract current frame.")
#             return
            
#         with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
#             temp_path = tmp.name
#             cv2.imwrite(temp_path, current_frame)
            
#         self.status.showMessage("Running frame identification…")
#         self._start_video_infer(temp_path)

#     def closeEvent(self, event):
#         """Clean up when application is closing"""
#         # Stop camera if running
#         if hasattr(self, 'camera_widget') and self.camera_widget.is_running:
#             self.camera_widget.stop_camera()
        
#         # Stop any running batch processing
#         if self.batch_worker and self.batch_worker.isRunning():
#             self.batch_worker.stop()
#             self.batch_worker.wait()
        
#         event.accept()

# def main():
#     app = QApplication(sys.argv)
#     w = MainWindow()
#     w.show()
#     sys.exit(app.exec())

# if __name__ == "__main__":
#     main()