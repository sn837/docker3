# project3.py
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, Callback

st.set_page_config(page_title="Package Damage Detection", page_icon="📦", layout="wide")

# -------- App Header (same intro text as your project) --------
st.title("📦 Package Damage Detection using Deep Learning")
st.markdown("""
Welcome to **'Package Damage Detection'**  

Packaging waste management and damage detection is an important problem for many industries, especially for e-commerce and logistics companies. Damaged packages can cause:

- Product returns and customer dissatisfaction  
- Financial losses  
- Environmental waste due to repackaging  
- Increased carbon footprint  
- Inefficient supply chains  
- Wastage of resources and manpower  

This app uses Computer Vision to detect whether a package is **Damaged** or **Intact**.
""")

# ----------------------- Defaults -----------------------
DEFAULT_DATA_DIR = r"C:\Users\USER\Desktop\docker3\data"
MODEL_PATH = "final_damage_model.keras"
IMG_HEIGHT, IMG_WIDTH = 150, 150

# ----------------------- Helpers -----------------------
def find_sample_image(base_dir, subfolder):
    """Try to fetch one sample image path from a class folder."""
    folder = os.path.join(base_dir, subfolder)
    if not os.path.isdir(folder):
        return None
    for fn in os.listdir(folder):
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            return os.path.join(folder, fn)
    return None

@st.cache_resource
def cached_load_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None

def build_model():
    model = Sequential([
        Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

class StreamlitProgress(Callback):
    def __init__(self, total_epochs, pbar, status, metrics_placeholder):
        super().__init__()
        self.total_epochs = total_epochs
        self.pbar = pbar
        self.status = status
        self.metrics_placeholder = metrics_placeholder
        self.current = 0

    def on_epoch_end(self, epoch, logs=None):
        self.current = epoch + 1
        progress = int((self.current / self.total_epochs) * 100)
        self.pbar.progress(min(progress, 100))
        if logs:
            self.status.write(
                f"**Epoch {self.current}/{self.total_epochs}** — "
                f"Loss: `{logs.get('loss'):.4f}` | Acc: `{logs.get('accuracy'):.4f}` | "
                f"Val Loss: `{logs.get('val_loss'):.4f}` | Val Acc: `{logs.get('val_accuracy'):.4f}`"
            )

# ----------------------- Sidebar Controls -----------------------
with st.sidebar:
    st.header("⚙️ Training Settings")
    data_dir = st.text_input("Dataset folder", value=DEFAULT_DATA_DIR)
    epochs = st.slider("Epochs", 1, 50, 25)
    batch_size = st.select_slider("Batch size", options=[8, 16, 32, 64], value=32)
    start_training = st.button("🚀 Start Training")
    st.divider()
    st.caption("Tip: Keep your dataset in two folders: `damaged/` and `intact/` inside the dataset root.")

# ----------------------- Show two sample images (like your original) -----------------------
col_a, col_b = st.columns(2)
with col_a:
    samp_dmg = find_sample_image(data_dir, "damaged")
    st.subheader("Sample: Damaged")
    if samp_dmg:
        st.image(samp_dmg, width=280)
    else:
        st.info("No sample found in `damaged/`")
with col_b:
    samp_int = find_sample_image(data_dir, "intact")
    st.subheader("Sample: Intact")
    if samp_int:
        st.image(samp_int, width=280)
    else:
        st.info("No sample found in `intact/`")

# ----------------------- Train (only on button) -----------------------
if start_training:
    if not os.path.isdir(data_dir):
        st.error(f"Dataset not found: `{data_dir}`")
        st.stop()

    st.subheader("🧪 Data Loading")
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )
    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )
    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )

    model = build_model()
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    st.subheader("🏃 Training Progress")
    pbar = st.progress(0)
    status = st.empty()
    metrics_placeholder = st.empty()
    sp = StreamlitProgress(epochs, pbar, status, metrics_placeholder)

    steps_per_epoch = math.ceil(train_gen.samples / batch_size)
    val_steps = math.ceil(val_gen.samples / batch_size)

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=[early_stop, sp],
        verbose=0,  # we show progress via Streamlit instead
    )

    # Plot accuracy like your script
    st.subheader("📈 Accuracy Plot")
    fig_path = "accuracy_plot.png"
    plt.figure()
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    st.image(fig_path, caption="Training vs Validation Accuracy", use_container_width=True)

    # Save model (same filename as your script)
    model.save(MODEL_PATH)
    st.success(f"✅ Model saved as `{MODEL_PATH}`")

    # Keep model in session for immediate prediction
    st.session_state["model"] = model

# ----------------------- Load a model if available -----------------------
model_for_pred = st.session_state.get("model") or cached_load_model()

st.divider()
st.header("🔍 Single Image Prediction (like your script)")

uploaded = st.file_uploader("Upload an image (jpg/jpeg/png/webp)", type=["jpg", "jpeg", "png", "webp"])

col1, col2 = st.columns([1, 2])
with col1:
    use_dataset_example = st.checkbox("Use a dataset damaged example")
with col2:
    example_path = st.text_input("...or give a local image path", value="", placeholder="e.g., data/.../damaged/img1.jpg")

# Decide which image to use
img_to_predict = None
if uploaded is not None:
    img_to_predict = Image.open(uploaded).convert("RGB")
elif use_dataset_example:
    p = find_sample_image(data_dir, "damaged")
    if p and os.path.exists(p):
        img_to_predict = Image.open(p).convert("RGB")
        st.caption(f"Using sample: {p}")
    else:
        st.warning("No damaged sample found in dataset.")
elif example_path.strip():
    if os.path.exists(example_path):
        img_to_predict = Image.open(example_path).convert("RGB")
    else:
        st.error(f"Path not found: {example_path}")

if img_to_predict is not None:
    st.image(img_to_predict, caption="Image for Prediction", use_container_width=True)

    if model_for_pred is None:
        st.error("Model not loaded. Please train first or place final_damage_model.keras in the app folder.")
    else:
        # Preprocess
        img_resized = img_to_predict.resize((IMG_HEIGHT, IMG_WIDTH))
        arr = image.img_to_array(img_resized)
        arr = np.expand_dims(arr, axis=0) / 255.0

        pred = model_for_pred.predict(arr)[0][0]
        if pred > 0.5:
            st.success("✅ Intact")
        else:
            st.error("⚠️ Damaged")
