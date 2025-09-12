"""
Mango Disease Detection FastAPI Server
Run this script to start the web API server
"""

import os
import sys

def check_model_file():
    """Check if the model file exists"""
    model_path = "inception_v3_model.h5"
    if not os.path.exists(model_path):
        print(f"❌ Model file '{model_path}' not found!")
        print("Please make sure you have trained and saved the model first.")
        print("You can copy the model from your notebook or retrain it.")
        return False
    else:
        print(f"✅ Model file '{model_path}' found!")
        return True

def install_dependencies():
    """Install required dependencies"""
    try:
        import fastapi
        import uvicorn
        import tensorflow
        import cv2
        import numpy
        from PIL import Image
        print("✅ All dependencies are installed!")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Installing dependencies...")
        os.system("pip install -r requirements.txt")
        return True

def main():
    print("🥭 Mango Disease Detection API Server")
    print("=" * 40)
    
    # Check dependencies
    if not install_dependencies():
        print("Failed to install dependencies. Exiting...")
        sys.exit(1)
    
    # Check model file
    if not check_model_file():
        print("Model file not found. Please check the README for instructions.")
        sys.exit(1)
    
    # Start the server
    print("\n🚀 Starting FastAPI server...")
    print("📡 Server will be available at: http://localhost:8000")
    print("📚 API documentation: http://localhost:8000/docs")
    print("🔗 Interactive docs: http://localhost:8000/redoc")
    print("\nPress Ctrl+C to stop the server")
    
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    main()