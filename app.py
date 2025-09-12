from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import io
from PIL import Image
import os
from typing import Dict

app = FastAPI(title="Mango Disease Detection API", description="API for detecting mango diseases using deep learning")

# Global variable to store the loaded model
model = None

def create_inception_model():
    """Create the InceptionV3 model architecture"""
    try:
        # Load the InceptionV3 model without the top fully connected layers
        base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        
        # Freeze the base model layers
        for layer in base_model.layers:
            layer.trainable = False
        
        # Add custom layers on top of the base model
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        predictions = Dense(4, activation='softmax')(x)  # 4 classes
        
        # Create the final model
        inception_model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile the model
        inception_model.compile(optimizer=Adam(learning_rate=0.0001),
                               loss='sparse_categorical_crossentropy',
                               metrics=['accuracy'])
        
        return inception_model
    except Exception as e:
        print(f"Error creating model: {e}")
        return None

def load_model_weights():
    """Load model weights from the saved file"""
    global model
    try:
        # First create the model architecture
        model = create_inception_model()
        if model is None:
            print("Failed to create model architecture")
            return
        
        # Try to load weights from the saved model
        weights_path = "inception_v3_model.h5"
        if os.path.exists(weights_path):
            try:
                # Try to load as a complete model first to extract weights
                temp_model = tf.keras.models.load_model(weights_path, compile=False)
                model.set_weights(temp_model.get_weights())
                print("✅ Model weights loaded successfully!")
            except Exception as e:
                print(f"Could not load from saved model: {e}")
                print("⚠️ Using pre-trained InceptionV3 weights only (not your trained weights)")
                # Model will use the pre-trained ImageNet weights
        else:
            print(f"Model file {weights_path} not found!")
            print("⚠️ Using pre-trained InceptionV3 weights only")
            
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

def predict_disease_from_image(image_array: np.ndarray) -> Dict[str, str]:
    """
    Predict disease from image array
    
    Args:
        image_array: numpy array of the image
        
    Returns:
        Dictionary with prediction result
    """
    if model is None:
        print("❌ Error: Model not loaded")
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        print(f"📸 Processing image with shape: {image_array.shape}")
        
        # Resize the image
        img = cv2.resize(image_array, (224, 224))
        img = img.astype('float32') / 255.0
        
        # Reshape the image to match the model input shape
        img = np.expand_dims(img, axis=0)
        
        print(f"🔍 Model input shape: {img.shape}")
    
        # Predict the class
        predictions = model.predict(img, verbose=0)
        predicted_class = np.argmax(predictions, axis=-1)[0]
        confidence = float(np.max(predictions))

        # Map the predicted class to the disease name
        disease_map = {0: 'Anthracnose', 1: 'Mango scab', 2: 'Stem-End Rot', 3: 'Healthy'}
        predicted_disease = disease_map.get(predicted_class, 'Unknown')
        
        return {
            "predicted_disease": predicted_disease,
            "confidence": f"{confidence:.4f}",
            "class_id": int(predicted_class),
            # "all_predictions": {
            #     "Anthracnose": f"{float(predictions[0][0]):.4f}",
            #     "Mango scab": f"{float(predictions[0][1]):.4f}",
            #     "Stem-End Rot": f"{float(predictions[0][2]):.4f}",
            #     "Healthy": f"{float(predictions[0][3]):.4f}"
            # }
        }
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    print("🚀 Starting up FastAPI application...")
    load_model_weights()
    print(f"📊 Model status: {'loaded' if model is not None else 'failed to load'}")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main frontend page"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return {"message": "Frontend not found. Please ensure 'static/index.html' exists."}


@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    """
    Predict mango disease from uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON response with prediction result
    """
    print(f"📤 Received file: {file.filename}, Content-Type: {file.content_type}")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image file
        contents = await file.read()
        print(f"📁 File size: {len(contents)} bytes")
        
        image = Image.open(io.BytesIO(contents))
        print(f"🖼️ PIL Image mode: {image.mode}, Size: {image.size}")
        
        # Convert PIL image to OpenCV format
        image_array = np.array(image)
        print(f"🔢 NumPy array shape: {image_array.shape}")
        
        # Convert RGB to BGR if necessary (OpenCV uses BGR)
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            print("🔄 Converted RGB to BGR")
        
        # Get prediction
        prediction_result = predict_disease_from_image(image_array)
        print("✅ Prediction successful")
        
        return prediction_result
        
    except Exception as e:
        print(f"❌ Error in predict endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "supported_diseases": ["Anthracnose", "Mango scab", "Stem-End Rot", "Healthy"],
        "note": "Using InceptionV3 architecture with transfer learning"
    }

@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": "InceptionV3",
        "input_shape": [224, 224, 4],
        "num_classes": 4,
        "classes": {
            0: "Anthracnose",
            1: "Mango scab", 
            2: "Stem-End Rot",
            3: "Healthy"
        },
        "architecture": "InceptionV3 + Custom Classification Head",
        "note": "Model recreated to avoid compatibility issues"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)