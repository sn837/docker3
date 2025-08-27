import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

st.title("📦 Package Damage Detection (Inference)")

# Load trained model
model = load_model("model/final_damage_model.keras")

# Upload image
uploaded = st.file_uploader("Upload package image", type=["jpg","jpeg","png","webp"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", width=250)
    
    # Preprocess
    img = img.resize((150,150))
    x = np.array(img)/255.0
    x = np.expand_dims(x,0)
    
    # Predict
    pred = model.predict(x)
    if pred[0][0] > 0.5:
        st.success("✅ Intact Package")
    else:
        st.error("❌ Damaged Package")
