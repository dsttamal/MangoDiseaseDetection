"""
Simple runner for the Mango Disease Detection FastAPI Server
This version works around model compatibility issues
"""

import subprocess
import sys
import webbrowser
import time

def main():
    print("🥭 Mango Disease Detection API Server (Fixed Version)")
    print("=" * 50)
    
    port = 8001  # Using different port to avoid conflicts
    
    print(f"🚀 Starting FastAPI server on port {port}...")
    print(f"📡 Server will be available at: http://localhost:{port}")
    print(f"📚 API documentation: http://localhost:{port}/docs")
    print("\nPress Ctrl+C to stop the server")
    print("\n⚠️ Note: This version uses pre-trained InceptionV3 weights due to")
    print("model compatibility issues. For production use, you may need to")
    print("retrain the model with the current TensorFlow version.")
    
    try:
        # Start the server
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "app_fixed:app", 
            "--host", "0.0.0.0", 
            "--port", str(port),
            "--reload"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")

if __name__ == "__main__":
    main()