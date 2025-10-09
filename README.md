# Lung and Colon Cancer Classification Using CNN

## 🔹 Overview

This project implements a **Convolutional Neural Network (CNN)** using **Transfer Learning (VGG16)** to classify **lung and colon cancer histopathological images**. The final system is packaged as a user-friendly web interface.

The model distinguishes between five classes:

  * **Colon Adenocarcinoma (ACA)**
  * **Colon Benign Tissue (N)**
  * **Lung Adenocarcinoma (ACA)**
  * **Lung Benign Tissue (N)**
  * **Lung Squamous Cell Carcinoma (SCC)**

The system uses **image augmentation** to improve model generalization and **evaluates performance** using accuracy, loss curves, and a confusion matrix.

-----

## 🚀 User-End Product: AI Classifier Interface

A user-ready frontend was built using **Gradio** to allow anyone to upload an image and get an instant prediction from the trained model.

  * **File:** The interface code is located in `frontend.py` (or similar file).
  * **Functionality:** Users upload a histopathology image and the interface returns the probability score for each of the five cancer/tissue types.

-----

## 🔹 Dataset

  * Source: [Kaggle – Lung and Colon Cancer Histopathological Images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
  * The dataset is used in a compressed `.zip` format, uploaded to **Google Drive**, and unzipped directly within the Google Colab environment for fast access.

-----

## 🔹 Features

  * **User Interface:** Intuitive, shareable web frontend built with **Gradio** for real-time prediction.
  * Preprocessing: Resize to 224x224, normalize pixel values.
  * Data augmentation: Rotation, shear, zoom, width/height shifts, horizontal flips.
  * Model: Transfer learning with **VGG16** as base.
  * Early stopping to prevent overfitting.
  * Evaluation: Accuracy, loss plots, confusion matrix, and single image prediction.

-----

## 🔹 Running the Project on Google Colab

To run the full project (training/evaluation and launching the UI), follow these steps in a Google Colab notebook:

### Setup

1.  **Mount Google Drive** to access your dataset (`archive.zip`) and saved model (`lung_colon_cancer_model.h5`):

    ```python
    from google.colab import drive
    drive.mount('/content/drive')
    ```

2.  **Unzip the Dataset:** Ensure your notebook unzips the dataset from your Drive path (e.g., `Colab Notebooks/archive.zip`) to the `/content/unzipped_data/` directory.

### Step 1: Training and Evaluation (If starting from scratch)

1.  Open and run the main training script (e.g., `lung-colon-cancer-cnn-98-6.ipynb`) or the Python version.
2.  The script will train the model, plot the training history, generate the confusion matrix, and **save the trained model** as `lung_colon_cancer_model.h5`.

### Step 2: Launching the User Interface (The Product)

1.  Ensure the `lung_colon_cancer_model.h5` file is saved in a persistent location (e.g., `/content/drive/MyDrive/Colab Notebooks/`).
2.  Run the `frontend.py` script (or the cell containing the Gradio code).
3.  The script will output a public URL (`https://xxxx.gradio.live`) which is your shareable, user-end product.

-----

## 🔹 Model Architecture

  * **Base Model:** VGG16 (pre-trained on ImageNet)
  * **Custom Layers:** `Flatten` → `Dense(256, ReLU)` → `Dropout(0.5)` → `Dense(5, Softmax)`
  * **Optimizer:** Adam
  * **Loss Function:** Categorical Crossentropy
  * **Metrics:** Accuracy

-----

## 🔹 Results

  * Validation Accuracy: \~`<insert your accuracy>`
  * Confusion Matrix generated for all five classes
  * Sample single image predictions available

*(Replace `<insert your accuracy>` with actual numbers after training)*

-----

## 🔹 Acknowledgements

  * Dataset: [Kaggle – Lung and Colon Cancer Histopathological Images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
  * Pre-trained model: **VGG16** from Keras
  * Frontend Framework: **Gradio**
