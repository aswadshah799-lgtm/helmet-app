import streamlit as st
from ultralytics import YOLO
from PIL import Image

@st.cache_resource
def load_model():
    return YOLO("best.pt")

st.title("Helmet Detection")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
photo = st.camera_input("Or take a photo")

source = file or photo
if source:
    result = load_model()(Image.open(source).convert("RGB"))[0]
    st.image(result.plot()[:, :, ::-1], caption="Detections")
    
