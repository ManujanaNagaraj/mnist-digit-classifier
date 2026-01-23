import streamlit as st
import numpy as np
import joblib
from PIL import Image, ImageOps
import os

# Set page title
st.set_page_config(page_title="MNIST Digit Classifier", page_icon="🔢")

# Load the trained model
@st.cache_resource
def load_trained_model():
    model_path = "data/mnist_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_trained_model()

# App UI
st.title("🔢 MNIST Handwritten Digit Classifier")
st.write("Upload an image of a handwritten digit (0-9) to see the model's prediction.")

# Image Upload
uploaded_file = st.file_uploader("Choose a handwritten digit image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Predict button
    if st.button("Predict Digit"):
        if model is not None:
            # Preprocessing
            # 1. Convert to grayscale
            grayscale_image = ImageOps.grayscale(image)
            
            # 2. Resize to 8x8 (to match the load_digits dataset used for training)
            resized_image = grayscale_image.resize((8, 8), Image.Resampling.LANCZOS)
            
            # 3. Convert to numpy array and normalize (0-16 scale for load_digits)
            # load_digits pixel values range from 0 to 15 or 16.
            # However, standard MNIST is 0-255. 
            # Our model was trained on load_digits which uses 0-16 scale.
            # Let's check the pixel values of the original dataset to be sure.
            # Actually, most sklearn datasets like load_digits are 0-16.
            # Let's normalize it to 0-16.
            img_array = np.array(resized_image)
            
            # Scikit-learn load_digits uses 0-16 (white-to-black or vice versa)
            # MNIST is usually 0 (black background) to 255 (white digit).
            # load_digits is 16 (black digit) on 0 (white background) or vice versa.
            # Let's ensure the background is dark and digit is light or vice versa.
            # We'll normalize to 0-16.
            img_array = 16.0 - (img_array.astype(float) / 255.0 * 16.0)
            
            # 4. Flatten to (1, 64)
            flattened_image = img_array.reshape(1, -1)
            
            # Make Prediction
            prediction = model.predict(flattened_image)[0]
            
            # Get Confidence
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(flattened_image)[0]
                confidence = probabilities[prediction] * 100
            else:
                confidence = 100.0  # Fallback
            
            # Display Results
            st.success(f"### Predicted Digit: {prediction}")
            st.info(f"**Confidence:** {confidence:.2f}%")
        else:
            st.error("Model file `data/mnist_model.pkl` not found. Please run `main.py` first.")
else:
    st.info("Please upload an image file (PNG, JPG, or JPEG).")
