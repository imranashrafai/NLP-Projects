#!/usr/bin/env python3
"""
YOLOv12 Setup Script
Helps users set up the environment and run the YOLOv12 implementation.
"""

import os
import sys
import subprocess
from pathlib import Path

def print_header():
    """Print setup header"""
    print("🚁 YOLOv12 with Attention & Occlusion Modules - Setup")
    print("=" * 60)

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"📋 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠️  Warning: Python 3.8+ recommended for best compatibility")
        return False
    else:
        print("✅ Python version is compatible")
        return True

def check_dependencies():
    """Check if key dependencies are available"""
    print("\n📦 Checking dependencies...")
    
    dependencies = {
        'torch': 'PyTorch (Deep Learning Framework)',
        'torchvision': 'PyTorch Vision (Computer Vision)',
        'numpy': 'NumPy (Numerical Computing)',
        'matplotlib': 'Matplotlib (Plotting)',
        'PIL': 'Pillow (Image Processing)'
    }
    
    available = {}
    for dep, desc in dependencies.items():
        try:
            if dep == 'PIL':
                import PIL
            else:
                __import__(dep)
            print(f"✅ {dep}: {desc}")
            available[dep] = True
        except ImportError:
            print(f"❌ {dep}: {desc} (Not installed)")
            available[dep] = False
    
    return available

def suggest_installation(missing_deps):
    """Suggest installation commands for missing dependencies"""
    if not missing_deps:
        return
    
    print("\n💡 Installation suggestions:")
    print("   Option 1 - Using pip:")
    print("   pip install torch torchvision numpy matplotlib pillow")
    
    print("\n   Option 2 - Using conda:")
    print("   conda install pytorch torchvision numpy matplotlib pillow -c pytorch")
    
    print("\n   Option 3 - Using requirements.txt:")
    print("   pip install -r requirements.txt")

def check_gpu_availability():
    """Check GPU availability"""
    print("\n🖥️  Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ CUDA available: {gpu_count} GPU(s)")
            print(f"   Primary GPU: {gpu_name}")
            return True
        else:
            print("ℹ️  CUDA not available - will use CPU")
            return False
    except ImportError:
        print("❓ Cannot check GPU (PyTorch not installed)")
        return False

def create_directory_structure():
    """Create necessary directory structure"""
    print("\n📁 Creating directory structure...")
    
    directories = [
        "data/visdrone",
        "models",
        "outputs",
        "checkpoints",
        "logs"
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")

def show_file_overview():
    """Show overview of project files"""
    print("\n📄 Project Files Overview:")
    
    files = {
        "yolov12_visdrone_fixed.py": "Main implementation (requires PyTorch)",
        "yolov12_demo_standalone.py": "Architecture demo (no dependencies)",
        "requirements.txt": "Python dependencies list",
        "README.md": "Comprehensive documentation",
        "setup_yolov12.py": "This setup script"
    }
    
    for filename, description in files.items():
        if Path(filename).exists():
            print(f"   ✅ {filename}: {description}")
        else:
            print(f"   ❌ {filename}: {description} (missing)")

def show_usage_instructions():
    """Show usage instructions"""
    print("\n🚀 Usage Instructions:")
    
    print("   1. View Architecture Demo (no dependencies required):")
    print("      python3 yolov12_demo_standalone.py")
    
    print("\n   2. Run Full Implementation (requires PyTorch):")
    print("      python3 yolov12_visdrone_fixed.py")
    
    print("\n   3. Prepare VisDrone Dataset:")
    print("      - Download VisDrone2019 from: http://aiskyeye.com/")
    print("      - Extract to: data/visdrone/")
    print("      - Structure should be:")
    print("        data/visdrone/")
    print("        ├── VisDrone2019-DET-train/")
    print("        │   ├── images/")
    print("        │   └── annotations/")
    print("        ├── VisDrone2019-DET-val/")
    print("        │   ├── images/")
    print("        │   └── annotations/")
    print("        └── VisDrone2019-DET-test-dev/")
    print("            └── images/")

def show_configuration_options():
    """Show configuration options"""
    print("\n⚙️  Configuration Options (edit in yolov12_visdrone_fixed.py):")
    
    config_options = {
        "DATA_DIR": "Path to VisDrone dataset",
        "IMG_SIZE": "Input image size (default: 416)",
        "BATCH_SIZE": "Training batch size (default: 8)",
        "EPOCHS": "Number of training epochs (default: 20)",
        "LR": "Learning rate (default: 1e-3)",
        "DEVICE": "Device preference (auto-detected)"
    }
    
    for option, description in config_options.items():
        print(f"   • {option}: {description}")

def run_quick_test():
    """Run a quick functionality test"""
    print("\n🧪 Running quick functionality test...")
    
    try:
        # Try to run the demo
        result = subprocess.run(
            [sys.executable, "yolov12_demo_standalone.py"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            print("✅ Demo script runs successfully")
            return True
        else:
            print("❌ Demo script failed to run")
            print(f"Error: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("⚠️  Demo script timed out (may still work)")
        return False
    except Exception as e:
        print(f"❌ Error running test: {e}")
        return False

def main():
    """Main setup function"""
    print_header()
    
    # Check Python version
    python_ok = check_python_version()
    
    # Check dependencies
    available_deps = check_dependencies()
    missing_deps = [dep for dep, available in available_deps.items() if not available]
    
    if missing_deps:
        suggest_installation(missing_deps)
    
    # Check GPU
    gpu_available = check_gpu_availability()
    
    # Create directories
    create_directory_structure()
    
    # Show file overview
    show_file_overview()
    
    # Show usage instructions
    show_usage_instructions()
    
    # Show configuration options
    show_configuration_options()
    
    # Run quick test
    test_passed = run_quick_test()
    
    # Final summary
    print("\n" + "=" * 60)
    print("📋 SETUP SUMMARY")
    print("=" * 60)
    
    print(f"   Python Version: {'✅' if python_ok else '⚠️ '}")
    print(f"   Dependencies: {'✅' if not missing_deps else f'❌ {len(missing_deps)} missing'}")
    print(f"   GPU Support: {'✅' if gpu_available else 'ℹ️  CPU only'}")
    print(f"   Demo Test: {'✅' if test_passed else '❌'}")
    
    if not missing_deps and test_passed:
        print("\n🎉 Setup completed successfully!")
        print("   You can now run the YOLOv12 implementation.")
        
        print("\n🚀 Quick Start:")
        print("   python3 yolov12_demo_standalone.py  # View architecture")
        if not missing_deps:
            print("   python3 yolov12_visdrone_fixed.py    # Run full training")
    else:
        print("\n⚠️  Setup needs attention:")
        if missing_deps:
            print(f"   • Install missing dependencies: {', '.join(missing_deps)}")
        if not test_passed:
            print("   • Check error messages above")
    
    print("\n📚 For detailed documentation, see: README.md")
    print("=" * 60)

if __name__ == "__main__":
    main()