import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import zipfile
import tempfile

import numpy as np
import pandas as pd
import cv2
import altair as alt
import streamlit as st
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.hero {
    background: linear-gradient(90deg, #1f3c88 0%, #3a6ea5 60%, #5c9ad6 100%);
    padding: 1.4rem 1.8rem; border-radius: 12px; color: white; margin-bottom: 1rem;
}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: 0.3rem 0 0 0; opacity: 0.9;}
div.stButton > button:first-child {
    background-color: #ff4b4b; color: white; border-radius: 6px; border: none;
    padding: 0.5rem 1.2rem; font-weight: 600;
}
div.stButton > button:first-child:hover {background-color: #e03e3e; color: white;}
div[data-testid="stMetric"] {
    background-color: rgba(120,140,170,0.10); border: 1px solid rgba(120,140,170,0.25);
    padding: 14px 16px; border-radius: 10px;
}
.final-card {
    border-left: 6px solid #2e7d32; background: rgba(46,125,50,0.08);
    padding: 14px 18px; border-radius: 8px; margin: 10px 0 18px 0;
}
.final-card.warn {border-left-color: #ed6c02; background: rgba(237,108,2,0.08);}
.final-card h3 {margin: 0 0 4px 0;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🧠 Machine Learning-Based Brain Tumor Classification</h1>
  <p>Algorithms: CNN • Random Forest • SVM &nbsp;|&nbsp; Application: Medical image analysis and decision-support research</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------
IMG_SIZE = 32          # small on purpose: fast on free cloud servers
CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
MODEL_COLORS = {"CNN": "#1f77b4", "Random Forest": "#6baed6", "SVM": "#d62728"}
MAX_IMAGES_PER_CLASS = 300
_REF = {}              # process-wide cache for reference models


# ---------------------------------------------------------
# Models
# ---------------------------------------------------------
def train_cnn(kind, X_tr, y_tr, n_classes, epochs):
    """Trains a small CNN with TensorFlow (imported lazily, single-threaded).
    If TensorFlow is unavailable, falls back to an MLP neural network.
    Returns (predict_function, backend_name)."""
    try:
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except Exception:
            pass
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Conv1D,
                                             MaxPooling1D, Flatten, Dense, Dropout)
        shape = X_tr.shape[1:]
        if kind == "2d":
            layers = [Input(shape=shape), Conv2D(8, 3, activation="relu"), MaxPooling2D(2),
                      Conv2D(16, 3, activation="relu"), MaxPooling2D(2), Flatten(),
                      Dense(32, activation="relu"), Dropout(0.3),
                      Dense(n_classes, activation="softmax")]
        else:
            layers = [Input(shape=shape), Conv1D(16, 2, activation="relu"), MaxPooling1D(2),
                      Flatten(), Dense(32, activation="relu"),
                      Dense(n_classes, activation="softmax")]
        model = Sequential(layers)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_tr.astype(np.float32), y_tr, epochs=epochs, batch_size=32, verbose=0)

        def predict(X):
            X = X.astype(np.float32)
            return np.vstack([model(X[i:i + 64], training=False).numpy()
                              for i in range(0, len(X), 64)])
        return predict, "TensorFlow CNN"
    except Exception:
        flat = X_tr.reshape(len(X_tr), -1)
        mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42).fit(flat, y_tr)

        def predict(X):
            return align_probs(mlp.predict_proba(X.reshape(len(X), -1)), mlp.classes_, n_classes)
        return predict, "MLP neural network (TensorFlow unavailable)"


def align_probs(probs, model_classes, n_classes):
    out = np.zeros((probs.shape[0], n_classes))
    out[:, np.asarray(model_classes, dtype=int)] = probs
    return out


def make_synthetic_images(num_samples, seed=42):
    """Synthetic MRI-like patterns (demo data only). Shape: (n, 32, 32, 1)."""
    rng = np.random.RandomState(seed)
    X = rng.rand(num_samples, IMG_SIZE, IMG_SIZE, 1).astype(np.float32) * 0.4
    y = rng.randint(0, len(CLASSES), size=num_samples)
    for i, c in enumerate(y):
        if c == 0:
            X[i, 8:18, 8:18, :] += 0.5
        elif c == 1:
            X[i, 3:10, 12:22, :] += 0.5
        elif c == 2:
            X[i] *= 0.6
        else:
            X[i, 15:22, 12:20, :] += 0.5
    return np.clip(X, 0, 1), y


def make_synthetic_radiomics(num_samples=240, seed=42):
    rng = np.random.RandomState(seed)
    names = ["mean_intensity", "std_intensity", "entropy", "skewness", "kurtosis",
             "contrast", "homogeneity", "energy", "tumor_area", "perimeter"]
    y = rng.randint(0, len(CLASSES), size=num_samples)
    X = rng.randn(num_samples, len(names)) * 0.6
    for i, c in enumerate(y):
        X[i, c * 2:(c * 2) + 2] += 2.0
    df = pd.DataFrame(X, columns=names)
    df["label"] = [CLASSES[c] for c in y]
    return df


def get_reference_models():
    """Trains reference models once per server process, showing live progress."""
    if "models" in _REF:
        return _REF["models"]
    with st.status("Preparing models (first time only, under a minute)...", expanded=True) as status:
        X_img, y = make_synthetic_images(160)
        X_flat = X_img.reshape(len(X_img), -1)

        t = time.time(); st.write("1/3 Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=40, random_state=42).fit(X_flat, y)
        st.write(f"✅ Random Forest ready ({time.time() - t:.1f}s)")

        t = time.time(); st.write("2/3 Training SVM...")
        svm = SVC(kernel="rbf", probability=True, random_state=42).fit(X_flat, y)
        st.write(f"✅ SVM ready ({time.time() - t:.1f}s)")

        t = time.time(); st.write("3/3 Training CNN...")
        cnn_fn, backend = train_cnn("2d", X_img, y, len(CLASSES), epochs=5)
        st.write(f"✅ CNN ready via {backend} ({time.time() - t:.1f}s)")
        status.update(label="Models ready", state="complete", expanded=False)
    _REF["models"] = (cnn_fn, rf, svm, backend)
    return _REF["models"]


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------
def render_diagnostic_dashboard(cnn_probs, rf_probs, svm_probs, class_labels, key="single"):
    st.subheader("🩺 Diagnostic Classification Output")
    probs = {"CNN": cnn_probs, "Random Forest": rf_probs, "SVM": svm_probs}
    idx = {m: int(np.argmax(p)) for m, p in probs.items()}

    cols = st.columns(3)
    for col, (name, p) in zip(cols, probs.items()):
        with col:
            st.metric(label=f"{name} Prediction", value=class_labels[idx[name]],
                      delta=f"{p[idx[name]] * 100:.1f}% Confidence")

    avg = (cnn_probs + rf_probs + svm_probs) / 3.0
    final_idx = int(np.argmax(avg))
    agree = list(idx.values()).count(final_idx)
    css = "final-card" if agree >= 2 else "final-card warn"
    st.markdown(f"""<div class="{css}"><h3>Ensemble Result: {class_labels[final_idx]}</h3>
        Average confidence {avg[final_idx] * 100:.1f}% &nbsp;•&nbsp; {agree} of 3 models agree</div>""",
                unsafe_allow_html=True)
    if agree < 2:
        st.warning("The models disagree, so this result has low reliability.")

    prob_df = pd.DataFrame({
        "CNN (%)": np.round(cnn_probs * 100, 1),
        "Random Forest (%)": np.round(rf_probs * 100, 1),
        "SVM (%)": np.round(svm_probs * 100, 1),
        "Ensemble (%)": np.round(avg * 100, 1)}, index=class_labels)

    tab_chart, tab_table = st.tabs(["📊 Probability Chart", "📋 Probability Table"])
    with tab_chart:
        st.markdown("### Class Probability Distribution Across Algorithms")
        long_df = pd.DataFrame({
            "Class": np.tile(class_labels, 3),
            "Model": np.repeat(list(MODEL_COLORS.keys()), len(class_labels)),
            "Probability": np.concatenate([cnn_probs, rf_probs, svm_probs]) * 100})
        try:
            chart = (alt.Chart(long_df).mark_bar().encode(
                x=alt.X("Class:N", title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N",
                y=alt.Y("Probability:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS.keys()),
                                                           range=list(MODEL_COLORS.values()))),
                tooltip=["Class", "Model", alt.Tooltip("Probability:Q", format=".1f")]
            ).properties(height=350))
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            st.bar_chart(prob_df.iloc[:, :3], color=list(MODEL_COLORS.values()), height=350)
    with tab_table:
        st.dataframe(prob_df, use_container_width=True)
        st.download_button("⬇️ Download probabilities (CSV)", prob_df.to_csv().encode("utf-8"),
                           file_name="classification_probabilities.csv", mime="text/csv",
                           key=f"dl_{key}")


def render_accuracy(acc):
    st.subheader("🎯 Model Performance on Test Data")
    cols = st.columns(len(acc))
    for col, (name, val) in zip(cols, acc.items()):
        col.metric(f"{name} Accuracy", f"{val * 100:.1f}%")
    acc_df = pd.DataFrame({"Model": list(acc.keys()), "Accuracy (%)": [v * 100 for v in acc.values()]})
    chart = (alt.Chart(acc_df).mark_bar().encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", legend=None, scale=alt.Scale(
            domain=list(MODEL_COLORS.keys()), range=list(MODEL_COLORS.values()))),
        tooltip=["Model", alt.Tooltip("Accuracy (%):Q", format=".1f")]
    ).properties(height=260))
    st.altair_chart(chart, use_container_width=True)


def safe_split(X, y, test_size=0.2):
    counts = np.bincount(y)
    strat = y if counts[counts > 0].min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("⚙️ Configuration")
input_mode = st.sidebar.radio("Select Input Dataset Form:", (
    "1. Live Dataset (Single MRI / Real-Time Stream)",
    "2. Image Dataset (Batch MRI Scans)",
    "3. Numerical Dataset (CSV Radiomics)"))
st.sidebar.markdown("---")
st.sidebar.info("**Expected Output:**\n\nClassification of brain MRI images into relevant tumor "
                "categories (Glioma, Meningioma, Pituitary) or Normal (No Tumor) cases.")
st.sidebar.warning("⚠️ **Research / educational use only.** Not a medical device. "
                   "Do not use for clinical diagnosis.")

# =========================================================
# MODE 1: LIVE
# =========================================================
if input_mode.startswith("1"):
    source_type = st.radio("Live Input Source:", ["Upload MRI Scan Image", "Capture via Live Camera"],
                           horizontal=True)
    if source_type == "Upload MRI Scan Image":
        uploaded_file = st.file_uploader("Choose an MRI scan image", type=["jpg", "jpeg", "png"])
    else:
        uploaded_file = st.camera_input("Capture Live Brain MRI Scan")

    if uploaded_file is not None:
        raw_image = Image.open(uploaded_file)
        width, height = raw_image.size
        color_mode = raw_image.mode
        rgb_image = raw_image.convert("RGB")

        col_img, col_details = st.columns([1, 1.5])
        with col_img:
            st.image(rgb_image, caption="Uploaded Brain MRI Scan", width=280)
        with col_details:
            st.markdown("#### Image Details:")
            st.markdown(f"- **Resolution:** {width} x {height} px")
            st.markdown(f"- **Color Mode:** {color_mode}")
            st.markdown(f"- **Model Input Size:** {IMG_SIZE} x {IMG_SIZE} px (grayscale)")
            classify_clicked = st.button("🚀 Classify MRI Scan")

        if classify_clicked:
            cnn_fn, rf, svm, backend = get_reference_models()
            gray = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)
            small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA) / 255.0
            x_cnn = small.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32)
            x_flat = small.reshape(1, -1)

            cnn_probs = cnn_fn(x_cnn)[0]
            rf_probs = align_probs(rf.predict_proba(x_flat), rf.classes_, len(CLASSES))[0]
            svm_probs = align_probs(svm.predict_proba(x_flat), svm.classes_, len(CLASSES))[0]

            st.divider()
            render_diagnostic_dashboard(cnn_probs, rf_probs, svm_probs, CLASSES, key="live")
            st.caption(f"CNN backend: {backend}. The built-in reference models are trained on synthetic "
                       "patterns for demonstration. Use Mode 2 with a real labelled MRI dataset "
                       "for meaningful results.")

# =========================================================
# MODE 2: IMAGE DATASET
# =========================================================
elif input_mode.startswith("2"):
    st.subheader("📁 Image Dataset Classification (CNN, Random Forest, SVM)")
    st.info("Upload a `.zip` dataset organized into tumor folders (`Glioma`, `Meningioma`, `No Tumor`, "
            "`Pituitary`). Without a ZIP, a built-in benchmark dataset is used.")
    uploaded_zip = st.file_uploader("Upload Zipped MRI Image Dataset (.zip)", type=["zip"])
    epochs = st.slider("CNN training epochs", 3, 20, 8)

    if st.button("🚀 Train & Classify Image Dataset"):
        class_names = list(CLASSES)
        with st.status("Training models...", expanded=True) as status:
            st.write("Preparing dataset...")
            if uploaded_zip is not None:
                imgs, labels, found, per_class = [], [], [], {}
                with tempfile.TemporaryDirectory() as tmpdir:
                    with zipfile.ZipFile(uploaded_zip, "r") as z:
                        z.extractall(tmpdir)
                    for root, _, files in os.walk(tmpdir):
                        lbl = os.path.basename(root)
                        if lbl.startswith(("__", ".")):
                            continue
                        for f in sorted(files):
                            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                                continue
                            if per_class.get(lbl, 0) >= MAX_IMAGES_PER_CLASS:
                                continue
                            img = cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)
                            if img is None:
                                continue
                            if lbl not in found:
                                found.append(lbl)
                            imgs.append(cv2.resize(img, (IMG_SIZE, IMG_SIZE),
                                                   interpolation=cv2.INTER_AREA) / 255.0)
                            labels.append(found.index(lbl))
                            per_class[lbl] = per_class.get(lbl, 0) + 1
                if len(found) < 2 or len(imgs) < 10:
                    status.update(label="Dataset problem", state="error")
                    st.error("The ZIP must contain at least 2 class folders and 10 images in total.")
                    st.stop()
                class_names = found
                X_images = np.array(imgs, dtype=np.float32).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
                y_labels = np.array(labels)
            else:
                st.warning("No ZIP uploaded. Using built-in benchmark dataset (160 scans).")
                X_images, y_labels = make_synthetic_images(160, seed=7)

            n_classes = len(class_names)
            X_flat = X_images.reshape(len(X_images), -1)
            Xi_tr, Xi_te, Xf_tr, Xf_te, y_tr, y_te = train_test_split(
                X_images, X_flat, y_labels, test_size=0.2, random_state=42,
                stratify=y_labels if np.bincount(y_labels).min() >= 2 else None)

            st.write("Training Random Forest...")
            rf = RandomForestClassifier(n_estimators=50, random_state=42).fit(Xf_tr, y_tr)
            st.write("Training SVM...")
            svm = SVC(kernel="rbf", probability=True, random_state=42).fit(Xf_tr, y_tr)
            st.write("Training CNN...")
            cnn_fn, backend = train_cnn("2d", Xi_tr, y_tr, n_classes, epochs)

            cnn_p = cnn_fn(Xi_te)
            rf_p = align_probs(rf.predict_proba(Xf_te), rf.classes_, n_classes)
            svm_p = align_probs(svm.predict_proba(Xf_te), svm.classes_, n_classes)
            status.update(label="Training complete", state="complete", expanded=False)

        st.session_state["batch"] = {
            "class_names": class_names, "X_te": Xi_te, "y_te": y_te,
            "cnn_p": cnn_p, "rf_p": rf_p, "svm_p": svm_p, "backend": backend,
            "acc": {"CNN": accuracy_score(y_te, cnn_p.argmax(1)),
                    "Random Forest": accuracy_score(y_te, rf_p.argmax(1)),
                    "SVM": accuracy_score(y_te, svm_p.argmax(1))},
            "n_train": len(y_tr)}

    if "batch" in st.session_state:
        b = st.session_state["batch"]
        st.success(f"{b['n_train']} training scans, {len(b['y_te'])} test scans, "
                   f"{len(b['class_names'])} classes. CNN backend: {b['backend']}.")
        render_accuracy(b["acc"])
        st.divider()
        sample_index = st.slider("Select Test Scan Index to Visualize Output:",
                                 0, len(b["y_te"]) - 1, 0)
        c1, c2 = st.columns([1, 2.5])
        with c1:
            st.image((b["X_te"][sample_index, :, :, 0] * 255).astype(np.uint8),
                     caption=f"Test scan #{sample_index} | True label: "
                             f"{b['class_names'][b['y_te'][sample_index]]}", width=200)
        with c2:
            render_diagnostic_dashboard(b["cnn_p"][sample_index], b["rf_p"][sample_index],
                                        b["svm_p"][sample_index], b["class_names"], key="batch")

# =========================================================
# MODE 3: CSV RADIOMICS
# =========================================================
else:
    st.subheader("📈 Numerical Radiomics Dataset (CNN-1D, Random Forest, SVM)")
    st.info("Upload a CSV with numeric radiomic features and one label column. "
            "Without a CSV, a built-in sample is used.")
    csv_file = st.file_uploader("Upload Radiomics CSV", type=["csv"])
    if csv_file is not None:
        df = pd.read_csv(csv_file)
    else:
        st.warning("No CSV uploaded. Using built-in sample radiomics dataset (240 records).")
        df = make_synthetic_radiomics()

    with st.expander("👀 Preview dataset"):
        st.dataframe(df.head(20), use_container_width=True)
        st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")

    target_col = st.selectbox("Select label (target) column:", df.columns, index=len(df.columns) - 1)
    epochs = st.slider("1D-CNN training epochs", 10, 100, 40)

    if st.button("🚀 Train & Classify Numerical Dataset"):
        feat_df = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).dropna(axis=1, how="all")
        data = pd.concat([feat_df, df[target_col]], axis=1).dropna()
        if feat_df.shape[1] < 4 or len(data) < 10:
            st.error("Need at least 4 numeric feature columns and 10 valid rows.")
            st.stop()
        le = LabelEncoder()
        y = le.fit_transform(data[target_col].astype(str))
        class_names = list(le.classes_)
        n_classes = len(class_names)
        if n_classes < 2:
            st.error("The label column must contain at least 2 classes.")
            st.stop()

        X = data[feat_df.columns].values.astype(np.float32)
        X_tr, X_te, y_tr, y_te = safe_split(X, y)
        sc = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

        with st.status("Training models...", expanded=True) as status:
            st.write("Training Random Forest...")
            rf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr_s, y_tr)
            st.write("Training SVM...")
            svm = SVC(kernel="rbf", probability=True, random_state=42).fit(X_tr_s, y_tr)
            st.write("Training 1D-CNN...")
            cnn_fn, backend = train_cnn("1d", X_tr_s[..., np.newaxis], y_tr, n_classes, epochs)
            cnn_p = cnn_fn(X_te_s[..., np.newaxis])
            rf_p = align_probs(rf.predict_proba(X_te_s), rf.classes_, n_classes)
            svm_p = align_probs(svm.predict_proba(X_te_s), svm.classes_, n_classes)
            status.update(label="Training complete", state="complete", expanded=False)

        st.session_state["tab"] = {
            "class_names": class_names, "X_te": X_te, "y_te": y_te,
            "features": list(feat_df.columns), "backend": backend,
            "cnn_p": cnn_p, "rf_p": rf_p, "svm_p": svm_p,
            "acc": {"CNN": accuracy_score(y_te, cnn_p.argmax(1)),
                    "Random Forest": accuracy_score(y_te, rf_p.argmax(1)),
                    "SVM": accuracy_score(y_te, svm_p.argmax(1))},
            "n_train": len(y_tr)}

    if "tab" in st.session_state:
        t = st.session_state["tab"]
        st.success(f"{t['n_train']} training records, {len(t['y_te'])} test records, "
                   f"{len(t['class_names'])} classes. CNN backend: {t['backend']}.")
        render_accuracy(t["acc"])
        st.divider()
        sample_index = st.slider("Select Test Record Index to Visualize Output:",
                                 0, len(t["y_te"]) - 1, 0, key="tab_idx")
        st.markdown(f"**True label:** {t['class_names'][t['y_te'][sample_index]]}")
        st.dataframe(pd.DataFrame([t["X_te"][sample_index]], columns=t["features"]),
                     use_container_width=True)
        render_diagnostic_dashboard(t["cnn_p"][sample_index], t["rf_p"][sample_index],
                                    t["svm_p"][sample_index], t["class_names"], key="tab")

st.divider()
st.caption("⚠️ For academic research and decision-support demonstration only. "
           "Not intended for clinical diagnosis or treatment decisions.")
