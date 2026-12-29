
import streamlit as st
import torch
import os
from PIL import Image

from src.model import PneumoniaCNN
from src.preprocessing import test_transform


st.set_page_config(
    page_title="Pneumonia AI | X-ray Analysis",
    page_icon="🩻",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 5px;
}

.subtitle {
    color: #94A3B8;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 15px;
}

.upload-card {
    background-color: #172338;
    padding: 25px;
    border: 1px solid #26364F;
    border-radius: 16px;
    margin-bottom: 20px;
}

.result-card {
    background-color: #172338;
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #26364F;
    text-align: center;
    margin-top: 20px;
}

.result-normal {
    color: #34D399;
    font-size: 30px;
    font-weight: 800;
}

.result-pneumonia {
    color: #FB7185;
    font-size: 30px;
    font-weight: 800;
}

.metric-card {
    background-color: #172338;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #26364F;
    text-align: center;
}

.metric-label {
    color: #94A3B8;
    font-size: 14px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 25px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    margin-top: 60px;
    padding: 20px;
    border-top: 1px solid #26364F;
}

.stButton > button {
    background-color: #0D9488;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background-color: #0F766E;
    color: white;
}

[data-testid="stFileUploader"] {
    background-color: #172338;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = PneumoniaCNN()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(
        base_dir,
        "models",
        "pneumonia_cnn.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    return model, device


model, device = load_model()


st.markdown(
    '<div class="main-title">🩻 Pneumonia AI Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Deep Learning Based Chest X-ray Classification System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


left_col, right_col = st.columns([1, 1], gap="large")


with left_col:

    st.markdown(
        '<div class="section-title">📤 Upload Chest X-ray</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="upload-card">'
        'Upload a chest X-ray image for model analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        if "last_uploaded_file" not in st.session_state:
            st.session_state.last_uploaded_file = None

        if uploaded_file.file_id != st.session_state.last_uploaded_file:

            st.session_state.pop("prediction", None)
            st.session_state.pop("probability", None)
            st.session_state.pop("normal_score", None)

        st.session_state.last_uploaded_file = uploaded_file.file_id

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Chest X-ray",
            use_container_width=True
        )


with right_col:

    st.markdown(
        '<div class="section-title">🔬 Analysis Results</div>',
        unsafe_allow_html=True
    )

    if uploaded_file is None:

        st.markdown(
            """
            <div class="result-card">
                <div style="font-size:50px;">🩻</div>
                <h3 style="color:#CBD5E1;">
                    Waiting for X-ray
                </h3>
                <p style="color:#94A3B8;">
                    Upload an image to view the model output.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        analyze = st.button(
            "🔍 Analyze X-ray"
        )

        if analyze:

            input_tensor = (
                test_transform(image)
                .unsqueeze(0)
                .to(device)
            )

            with torch.no_grad():

                output = model(input_tensor)

                probability = torch.sigmoid(output).item()

            if probability >= 0.5:

                prediction = "PNEUMONIA"
                result_class = "result-pneumonia"
                normal_score = 1 - probability

            else:

                prediction = "NORMAL"
                result_class = "result-normal"
                normal_score = 1 - probability

            st.session_state["prediction"] = prediction
            st.session_state["probability"] = probability
            st.session_state["normal_score"] = normal_score


        if "prediction" in st.session_state:

            prediction = st.session_state["prediction"]
            probability = st.session_state["probability"]
            normal_score = st.session_state["normal_score"]

            result_class = (
                "result-pneumonia"
                if prediction == "PNEUMONIA"
                else "result-normal"
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div style="color:#94A3B8;font-size:15px;">
                        MODEL PREDICTION
                    </div>
                    <div class="{result_class}">
                        {prediction}
                    </div>
                    <p style="color:#94A3B8;">
                        Model classification output
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("### Model Output Scores")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                            Normal Score
                        </div>
                        <div class="metric-value">
                            {normal_score:.2%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                            Pneumonia Score
                        </div>
                        <div class="metric-value">
                            {probability:.2%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.progress(probability)

st.markdown(
    """
    <div class="footer">
        Built with PyTorch · Convolutional Neural Network · Streamlit
        <br><br>
        Educational machine learning demonstration only.
        Not clinically validated and not intended for medical diagnosis.
    </div>
    """,
    unsafe_allow_html=True
)
