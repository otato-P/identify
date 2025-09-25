#!/usr/bin/env python3
"""
RHEED Image Analysis Program Launcher
Automatically sets up environment variables and starts the main program
"""
import os
import sys

def setup_environment():
    """Set up camera SDK environment variables"""
    print("Setting up camera SDK environment variables...")
    
    sdk_root = r"C:\Program Files\Daheng Imaging\GalaxySDK"
    genicam_root = os.path.join(sdk_root, "GenICam")
    
    if os.path.exists(sdk_root):
        os.environ['GALAXY_SDK_ROOT'] = sdk_root
        print(f"SDK root directory: {sdk_root}")
    else:
        print(f"Warning: SDK directory not found {sdk_root}")
        return False
    
    if os.path.exists(genicam_root):
        os.environ['GALAXY_GENICAM_ROOT'] = genicam_root
        print(f"GenICam directory: {genicam_root}")
    else:
        print(f"Warning: GenICam directory not found {genicam_root}")
        return False
    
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
            print(f"Added DLL path: {dll_path}")
    
    print("Environment variables setup complete\n")
    return True

def check_dependencies():
    """Check program dependencies"""
    print("Checking program dependencies...")
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError:
        print("✗ Missing PyTorch")
        return False
    
    try:
        from PyQt6.QtCore import QT_VERSION_STR
        print(f"✓ PyQt6: {QT_VERSION_STR}")
    except ImportError:
        print("✗ Missing PyQt6")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("✗ Missing OpenCV")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy: {np.__version__}")
    except ImportError:
        print("✗ Missing NumPy")
        return False
    
    # Check model file
    model_file = "best_resnet18_diffraction_3cls.pth"
    if os.path.exists(model_file):
        print(f"✓ Model file: {model_file}")
    else:
        print(f"⚠ Model file not found: {model_file}")
        print("  Program can still run, but classification will not be available")
    
    print("Dependency check complete\n")
    return True

def test_camera():
    """Test camera connection"""
    print("Testing camera connection...")
    
    try:
        import gxipy as gx
        device_manager = gx.DeviceManager()
        dev_num, dev_info_list = device_manager.update_device_list()
        
        if dev_num > 0:
            first_cam = dev_info_list[0]
            model = first_cam.get("model_name", "Unknown")
            sn = first_cam.get("sn", "Unknown")
            print(f"✓ Camera detected: {model} (SN: {sn})")
        else:
            print("⚠ No camera hardware detected")
            print("  Program can run, but camera functions will not be available")
        
    except Exception as e:
        print(f"⚠ Camera test failed: {e}")
        print("  Program can run, but camera functions will not be available")
    
    print("Camera test complete\n")

def main():
    print("="*50)
    print("RHEED Image Analysis Program Launcher")
    print("="*50)
    
    # 1. Set up environment variables
    if not setup_environment():
        print("Environment variable setup failed, exiting program")
        input("Press Enter to exit...")
        return
    
    # 2. Check dependencies
    if not check_dependencies():
        print("Dependency check failed, program may not run properly")
        response = input("Continue startup? (y/n): ")
        if response.lower() != 'y':
            return
    
    # 3. Test camera
    test_camera()
    
    # 4. Start main program
    print("Starting RHEED Image Analysis Program...")
    print("="*50)
    
    try:
        # Import and run main program
        from main_windows import main
        main()
    except FileNotFoundError:
        print("Error: main_windows.py file not found")
        print("Please ensure you are running this script in the correct directory")
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please check that dependencies are correctly installed")
    except Exception as e:
        print(f"Program startup failed: {e}")
        print("Detailed error information:")
        import traceback
        traceback.print_exc()
    
    input("Press Enter to exit...")

if __name__ == "__main__":
    main()