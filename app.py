import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
import os

from src.model import PneumoniaCNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PneumoniaCNN()
model_path = "models/pneumonia_cnn.pth"

model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)

model = model.to(device)
model.eval()

from src.preprocessing import test_transform

st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🩻",
    layout="centered"
)
st.title("Pneumonia Detection Using Chest X-rays")

st.write(
    "Upload a chest X-ray image to get an educational model prediction."
)
uploaded_file = st.file_uploader(
    "Upload Chest X-ray",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image=Image.open(uploaded_file)

    st.image(image,
            caption="Uploaded Chest X-ray",
            use_container_width=True)

    input_tensor=test_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output).item()

    if probability >= 0.5:
        prediction = "PNEUMONIA"
    else:
        prediction = "NORMAL"

    st.subheader("Model Prediction (Educational Only)")

    st.write(f"Prediction: **{prediction}**")

    st.write(f"Model Score: **{probability:.2%}**")

