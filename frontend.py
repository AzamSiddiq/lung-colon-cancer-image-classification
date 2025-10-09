import os
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image
from google.colab import drive

# --- Configuration ---
# You need to run the mount command first if you haven't already
# drive.mount('/content/drive') 

# Define the full path to your saved model file in Google Drive
MODEL_FILE_NAME = 'lung_colon_cancer_model.h5'
# Update this path if you saved it elsewhere (e.g., in a different folder)
MODEL_PATH = f'/content/drive/MyDrive/Colab Notebooks/{MODEL_FILE_NAME}' 
IMAGE_SIZE = (224, 224)

# Define the labels for the classes
CLASS_LABELS = [
    'Colon Adenocarcinoma', 
    'Colon Benign Tissue', 
    'Lung Adenocarcinoma', 
    'Lung Benign Tissue', 
    'Lung Squamous Cell Carcinoma'
]

# --- Model Loading ---
print("Loading the trained model...")
try:
    # Use the native Keras function to load the model
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"\n--- FATAL ERROR: Model Loading Failed ---")
    print(f"Details: {e}")
    print(f"Check 1: Did you mount your drive and confirm the path '{MODEL_PATH}' is correct?")
    print(f"Check 2: Is the file '{MODEL_FILE_NAME}' in that exact location?")
    exit()

# --- Prediction Function ---
def predict_cancer_type(image_file):
    """
    Predicts the class of a given histopathology image.
    
    Args:
        image_file: A PIL Image object of the uploaded image.
        
    Returns:
        A dictionary with class labels and their corresponding probabilities.
    """
    if image_file is None:
        return {"Error": 0} # Return error if no image is provided

    # Preprocess the image
    img = image_file.resize(IMAGE_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0 # Normalize

    # Make a prediction
    predictions = model.predict(img_array)[0]
    
    # Create a dictionary of predictions with class labels
    predicted_probabilities = {label: float(prob) for label, prob in zip(CLASS_LABELS, predictions)}
    
    return predicted_probabilities

# --- Gradio Interface Setup ---
# The Gradio interface takes the prediction function and defines the input/output elements
interface = gr.Interface(
    fn=predict_cancer_type,
    inputs=gr.Image(
        type="pil", 
        label="Upload Histopathology Image (224x224)",
        # Set a small height for better mobile viewing
        height=300
    ),
    outputs=gr.Label(
        num_top_classes=5, 
        label="Prediction Results"
    ),
    title="🔬 Lung and Colon Cancer Histopathology AI Classifier",
    description=(
        "Upload a histopathological image (JPEG/PNG) of a lung or colon tissue sample. "
        "The AI will predict the probability for five types: Adenocarcinoma (ACA), Squamous Cell Carcinoma (SCC), and Benign Tissue (N)."
    ),
    # Sets the style and enables sharing
    theme="soft",
    allow_flagging="never"
)

# --- Launch the Product ---
# share=True creates a public, shareable URL for your friend or any user
# The launch will take a few seconds and provide a public URL (e.g., https://xxxx.gradio.live)
interface.launch(share=True)
