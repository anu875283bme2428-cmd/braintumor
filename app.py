import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import zipfile
import os
import tempfile
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Conv1D, MaxPooling1D
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------
# Page Configuration & Header
# ---------------------------------------------------------
st.set_page_config(page_title="Brain Tumor Classification", layout="wide")

st.title("🧠 Machine Learning-Based Brain Tumor Classification")
st.markdown("""
**Algorithms:** CNN, Random Forest, SVM  
**Expected Output:** Classification of brain MRI images/features into relevant tumor categories (*Glioma, Meningioma, Pituitary*) or *Normal (No Tumor)* cases.  
**Application:** Medical image analysis and decision-support research.
""")
st.divider()

# ---------------------------------------------------------
# Helper Functions for Preprocessing & Models
# ---------------------------------------------------------
IMG_SIZE = 64
CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

def extract_image_features(image_array):
    """Extract flattened/statistical features for RF and SVM from an image."""
    resized = cv2.resize(image_array, (32, 32))
    return resized.flatten() / 255.0

def build_2d_cnn(input_shape, num_classes):
    """Build a lightweight 2D CNN for MRI image classification."""
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_1d_cnn(input_shape, num_classes):
    """Build a 1D CNN for tabular/numerical MRI radiomic features."""
    model = Sequential([
        Conv1D(32, kernel_size=2, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def generate_synthetic_mri_data(num_samples=120):
    """Generates synthetic MRI-like data for instant testing/demo."""
    X_img = np.random.rand(num_samples, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
    y = np.random.randint(0, len(CLASSES), size=num_samples)
    # Inject slight class-specific patterns so models learn meaningful boundaries
    for i in range(num_samples):
        X_img[i, :, :, y[i] % 3] += 0.35
    X_img = np.clip(X_img, 0, 1)
    return X_img, y

def display_evaluation(y_true, y_pred, labels, model_name):
    acc = accuracy_score(y_true, y_pred)
    st.metric(label=f"{model_name} Accuracy", value=f"{acc * 100:.2f}%")
    
    col1, col2 = st.columns(2)
    with col1:
        st.text("Classification Report:")
        report = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
        st.code(report)
    with col2:
        st.text("Confusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        st.pyplot(fig)

# ---------------------------------------------------------
# Sidebar: Input Mode Selection
# ---------------------------------------------------------
st.sidebar.header("⚙️ Configuration & Input")
input_mode = st.sidebar.radio(
    "Select Dataset Input Form:",
    ("1. Image Dataset (ZIP / Multi-Image)", 
     "2. Numerical Dataset (CSV Radiomics)", 
     "3. Live Dataset (Single MRI / Webcam)")
)

selected_algo = st.sidebar.multiselect(
    "Select Algorithms to Run:",
    ["CNN", "Random Forest", "SVM"],
    default=["CNN", "Random Forest", "SVM"]
)

# =========================================================
# MODE 1: IMAGE DATASET
# =========================================================
if input_mode == "1. Image Dataset (ZIP / Multi-Image)":
    st.subheader("📁 Mode 1: Image Dataset Classification")
    st.info("Upload a `.zip` file containing folders named by tumor class (e.g., `Glioma/`, `Meningioma/`, `No Tumor/`, `Pituitary/`), or use the built-in sample MRI dataset.")
    
    use_demo = st.checkbox("Use Built-in Sample MRI Dataset (Quick Demo)", value=True)
    uploaded_zip = st.file_uploader("Upload Zipped MRI Dataset (.zip)", type=["zip"])
    
    if st.button("Train & Classify Image Dataset"):
        X_images, X_flat, y_labels = [], [], []
        class_names = CLASSES
        
        if uploaded_zip is not None and not use_demo:
            with tempfile.TemporaryDirectory() as tmpdir:
                with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
                    zip_ref.extractall(tmpdir)
                
                found_classes = []
                for root, dirs, files in os.walk(tmpdir):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            label_name = os.path.basename(root)
                            if label_name not in found_classes:
                                found_classes.append(label_name)
                            img_path = os.path.join(root, file)
                            img = cv2.imread(img_path)
                            if img is not None:
                                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)) / 255.0
                                X_images.append(img_resized)
                                X_flat.append(extract_image_features(img_rgb))
                                y_labels.append(found_classes.index(label_name))
                class_names = found_classes
                X_images = np.array(X_images)
                X_flat = np.array(X_flat)
                y_labels = np.array(y_labels)
        else:
            st.warning("Running on built-in synthetic MRI dataset...")
            X_images, y_labels = generate_synthetic_mri_data(160)
            X_flat = np.array([img.flatten() for img in X_images])
            class_names = CLASSES

        if len(X_images) < 10:
            st.error("Not enough images found. Please ensure your ZIP contains valid images organized in class folders.")
        else:
            X_tr_img, X_te_img, X_tr_fl, X_te_fl, y_tr, y_te = train_test_split(
                X_images, X_flat, y_labels, test_size=0.25, random_state=42
            )
            
            tabs = st.tabs(selected_algo)
            for idx, algo in enumerate(selected_algo):
                with tabs[idx]:
                    with st.spinner(f"Training {algo}..."):
                        if algo == "CNN":
                            cnn = build_2d_cnn((IMG_SIZE, IMG_SIZE, 3), len(class_names))
                            cnn.fit(X_tr_img, y_tr, epochs=8, batch_size=16, verbose=0)
                            preds = np.argmax(cnn.predict(X_te_img, verbose=0), axis=1)
                            display_evaluation(y_te, preds, class_names, "2D CNN")
                        elif algo == "Random Forest":
                            rf = RandomForestClassifier(n_estimators=100, random_state=42)
                            rf.fit(X_tr_fl, y_tr)
                            preds = rf.predict(X_te_fl)
                            display_evaluation(y_te, preds, class_names, "Random Forest")
                        elif algo == "SVM":
                            svm = SVC(kernel='rbf', probability=True, random_state=42)
                            svm.fit(X_tr_fl, y_tr)
                            preds = svm.predict(X_te_fl)
                            display_evaluation(y_te, preds, class_names, "SVM")

# =========================================================
# MODE 2: NUMERICAL DATASET
# =========================================================
elif input_mode == "2. Numerical Dataset (CSV Radiomics)":
    st.subheader("📊 Mode 2: Numerical MRI Feature Dataset")
    st.info("Upload a `.csv` file containing extracted MRI features (e.g., Mean, Variance, Entropy, Contrast, Energy) and a target column (`label` or `target`), or generate a sample radiomics CSV.")
    
    uploaded_csv = st.file_uploader("Upload MRI Features CSV", type=["csv"])
    
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
    else:
        st.warning("No CSV uploaded. Using sample MRI Radiomics Feature Dataset.")
        np.random.seed(42)
        n_rows = 200
        labels_sample = np.random.choice(CLASSES, n_rows)
        df = pd.DataFrame({
            "Mean_Intensity": np.random.normal(120, 25, n_rows),
            "Variance": np.random.normal(45, 10, n_rows),
            "Standard_Deviation": np.random.normal(6.7, 1.5, n_rows),
            "Entropy": np.random.uniform(1.5, 5.5, n_rows),
            "Skewness": np.random.normal(0.5, 0.8, n_rows),
            "Kurtosis": np.random.normal(3.0, 1.2, n_rows),
            "Contrast": np.random.uniform(10, 80, n_rows),
            "Homogeneity": np.random.uniform(0.1, 0.9, n_rows),
            "Tumor_Class": labels_sample
        })
        # Add signal per class
