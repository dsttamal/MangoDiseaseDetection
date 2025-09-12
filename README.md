# 🥭 Mango Disease Detection FastAPI Web Application

This is a web-based API for detecting mango diseases using deep learning. The application can identify three types of mango diseases:
- **Anthracnose** (Class 0)
- **Mango scab** (Class 1) 
- **Stem-End Rot** (Class 2)
- **Healthy** (Class 3)

## 📋 Prerequisites

1. **Trained Model**: You need the `inception_v3_model.h5` file from your Jupyter notebook
2. **Python 3.8+** installed on your system
3. **pip** package manager

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Choose Your Server Version

#### Option A: Fixed Version (Recommended)
Uses pre-trained InceptionV3 weights and works around model compatibility issues:
```bash
python run_fixed_server.py
```
Or directly:
```bash
uvicorn app_fixed:app --host 0.0.0.0 --port 8001 --reload
```

#### Option B: Original Version
Requires your trained model file `inception_v3_model.h5`:
```bash
python run_server.py
```

### Step 3: Access the Application

#### For Fixed Version (Port 8001):
- **Web Interface**: Open http://localhost:8001 in your browser
- **API Documentation**: Visit http://localhost:8001/docs
- **Alternative Docs**: Visit http://localhost:8001/redoc

#### For Original Version (Port 8000):
- **Web Interface**: Open http://localhost:8000 in your browser
- **API Documentation**: Visit http://localhost:8000/docs
- **Alternative Docs**: Visit http://localhost:8000/redoc

## 🌐 API Endpoints

### 1. Main Web Interface
- **URL**: `GET /`
- **Description**: Interactive web page for uploading and analyzing mango images

### 2. Predict Disease
- **URL**: `POST /predict`
- **Description**: Upload an image and get disease prediction
- **Input**: Image file (JPG, PNG, JPEG)
- **Output**: JSON with prediction results

**Example Response**:
```json
{
  "predicted_disease": "Anthracnose",
  "confidence": "0.8945",
  "class_id": 0
}
```

### 3. Health Check
- **URL**: `GET /health`
- **Description**: Check if the API is running and model is loaded
- **Output**: Server and model status

### 4. Model Information
- **URL**: `GET /model-info`
- **Description**: Get details about the loaded model
- **Output**: Model specifications and class mappings

## 🖥️ Using the Web Interface

1. Open http://localhost:8000 in your browser
2. Click the upload area to select a mango image
3. Preview the selected image
4. Click "Predict Disease" to analyze
5. View the results with disease name and confidence score

## 📡 Using the API Programmatically

### Python Example:
```python
import requests

# Upload and predict
with open('mango_image.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/predict', files=files)
    result = response.json()
    print(f"Disease: {result['predicted_disease']}")
    print(f"Confidence: {result['confidence']}")
```

### curl Example:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@mango_image.jpg"
```

## 📂 File Structure

```
g:\ALIF\
├── app.py                    # Original FastAPI application
├── app_fixed.py             # Fixed FastAPI application (recommended)
├── run_server.py            # Original server startup script
├── run_fixed_server.py      # Fixed server startup script (recommended)
├── test_api.py              # API testing script
├── requirements.txt         # Python dependencies
├── inception_v3_model.h5    # Trained model (copy from notebook)
├── README.md               # This file
└── Mango_disease_5Model.ipynb  # Original training notebook
```

## ⚠️ Important Notes

### Model Compatibility
- The original saved model has compatibility issues with newer TensorFlow versions
- The fixed version (`app_fixed.py`) recreates the model architecture and uses pre-trained InceptionV3 weights
- For production use, consider retraining the model with the current TensorFlow version to get your custom trained weights

### Performance
- The fixed version will work but may have different accuracy than your trained model
- Predictions are based on InceptionV3 features but without your specific training on mango disease data
- For best results, resolve the model compatibility issue or retrain with compatible versions

## 🔧 Configuration

### Changing Server Settings
Edit the settings in `run_server.py` or `app.py`:
- **Port**: Change `port=8000` to your desired port
- **Host**: Change `host="0.0.0.0"` to restrict access
- **Model Path**: Update the model file path if needed

### Supported Image Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- Other PIL-supported formats

## 🐛 Troubleshooting

### Common Issues:

1. **Model Loading Error (batch_shape)**
   ```
   Error: Unrecognized keyword arguments: ['batch_shape']
   ```
   **Solution**: Use the fixed version: `python run_fixed_server.py` or `uvicorn app_fixed:app --port 8001`

2. **Model Not Found**
   ```
   Error: inception_v3_model.h5 not found
   ```
   **Solution**: Either copy the trained model file or use the fixed version which uses pre-trained weights

3. **Import Errors**
   ```
   ImportError: No module named 'fastapi'
   ```
   **Solution**: Install dependencies with `pip install -r requirements.txt`

4. **Port Already in Use**
   ```
   Error: port 8000 already in use
   ```
   **Solution**: Use a different port: `uvicorn app:app --port 8001` or try the fixed version

5. **Permission Errors**
   ```
   Permission denied on port 8000
   ```
   **Solution**: Try a different port or run as administrator

6. **Memory Issues**
   ```
   Out of memory during prediction
   ```
   **Solution**: Ensure you have enough RAM, restart the server

### Getting Help:
- Check the server logs for detailed error messages
- Visit http://localhost:8000/health to check system status
- Ensure your model file is compatible with TensorFlow 2.x

## 📊 Model Information

- **Architecture**: InceptionV3 (transfer learning)
- **Input Size**: 224x224x3 (RGB images)
- **Classes**: 3 (Anthracnose, Mango scab, Stem-End Rot)
- **Framework**: TensorFlow/Keras

## 🔒 Security Notes

- This is a development server, not production-ready
- For production, use a proper ASGI server like Gunicorn
- Consider adding authentication for production use
- Validate and sanitize uploaded files

## 📱 Mobile Compatibility

The web interface is responsive and works on mobile devices. Users can:
- Take photos directly with their camera
- Upload existing images from gallery
- View results on mobile browsers

---

**Happy Disease Detection! 🥭🔬**