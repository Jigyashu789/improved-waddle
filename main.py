import os
import sys

# Ensure root project path is in sys.path for IDE import resolution
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import streamlit as st  # type: ignore # pyrefly: ignore [missing-import]
import numpy as np  # type: ignore # pyrefly: ignore [missing-import]
from tensorflow.keras.models import load_model  # type: ignore # pyrefly: ignore [missing-import]
from PIL import Image  # type: ignore # pyrefly: ignore [missing-import]

# Application Configuration
st.set_page_config(
    page_title="NeuroScan - Multi-Class Brain Tumor Classifier",
    page_icon="🧠",
    layout="wide"
)

# Global Constants & Pre-trained Model Loading
MODEL_PATH = 'brain-tumor-model.h5'
MODEL_URL = "https://media.githubusercontent.com/media/Vivek02Sharma/NeuroScan/main/brain-tumor-model.h5"


@st.cache_resource(show_spinner="Loading the classification model...")
def get_classifier_model():
    """
    Downloads the weights on first run and loads the model once per process.
    Without caching, Streamlit reloaded the 257 MB model on every interaction.
    """
    if not os.path.exists(MODEL_PATH):
        import urllib.request
        tmp_path = MODEL_PATH + ".part"
        with st.spinner("Downloading pre-trained model weights (257 MB)... Please wait."):
            urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, MODEL_PATH)  # avoid keeping a half-downloaded file
    return load_model(MODEL_PATH)


DIAGNOSTIC_CLASSES = {
    0: 'Glioma',
    1: 'Meningioma',
    2: 'No tumor',
    3: 'Pituitary'
}


def prepare_mri_tensor(image_source):
    """
    Converts input image to 300x300 single-channel normalized float tensor.
    """
    img_obj = Image.open(image_source) if not isinstance(image_source, Image.Image) else image_source
    grayscale_img = img_obj.convert('L')
    resized_img = grayscale_img.resize((300, 300))
    
    normalized_array = np.array(resized_img, dtype=np.float32) / 255.0
    tensor = np.expand_dims(normalized_array, axis=-1)  # (300, 300, 1)
    tensor = np.expand_dims(tensor, axis=0)              # (1, 300, 300, 1)
    return tensor


def evaluate_mri_classification(input_tensor):
    """
    Runs multi-class CNN inference and returns predicted class ID and probability array.
    """
    raw_predictions = get_classifier_model().predict(input_tensor, verbose=0)
    top_class_id = int(np.argmax(raw_predictions[0]))
    return top_class_id, raw_predictions[0]


# Header Section
st.title("🧠 NeuroScan: MRI Tumor Classification")
st.caption("Deep Learning Multi-Class Brain MRI Analysis System")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📤 Upload Custom MRI", "📁 Pre-set Test Library", "ℹ️ Clinical Reference"])

with tab1:
    st.subheader("Upload Patient Scan")
    uploaded_file = st.file_uploader(
        "Choose a brain MRI scan (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Upload a high-resolution axial brain MRI scan."
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1.2])
        with col1:
            st.image(uploaded_file, caption="Uploaded Patient MRI Scan", use_container_width=True)

        with col2:
            mri_tensor = prepare_mri_tensor(uploaded_file)
            class_id, probabilities = evaluate_mri_classification(mri_tensor)
            class_label = DIAGNOSTIC_CLASSES[class_id]
            confidence = probabilities[class_id] * 100.0

            if class_label == 'No tumor':
                st.success(f"### Result: **{class_label}**")
            else:
                st.error(f"### Result: **{class_label} Tumor**")

            st.metric("Model Confidence", f"{confidence:.2f}%")
            st.progress(float(confidence / 100.0))

            st.markdown("#### Probability Breakdown Across All Classes:")
            for c_id, c_name in DIAGNOSTIC_CLASSES.items():
                st.write(f"- **{c_name}**: {probabilities[c_id] * 100.0:.2f}%")

with tab2:
    st.subheader("Select from Validation Samples")
    sample_categories = {
        "Glioma": ["gl-1581.jpg", "gl-1582.jpg", "gl-1617.jpg", "gl-1618.jpg"],
        "Meningioma": ["me-1733.jpg", "me-1773.jpg", "me-1774.jpg", "me-1775.jpg"],
        "No tumor": ["no-1953.jpg", "no-1998.jpg", "no-1999.jpg", "no-2000.jpg"],
        "Pituitary": ["pi-1740.jpg", "pi-1741.jpg", "pi-1742.jpg", "pi-1743.jpg"]
    }

    selected_category = st.selectbox("Category Group", list(sample_categories.keys()))
    selected_sample = st.selectbox("Sample Image", sample_categories[selected_category])

    if selected_sample:
        sample_path = os.path.join("Test image", selected_category, selected_sample)
        if os.path.exists(sample_path):
            col1, col2 = st.columns([1, 1.2])
            with col1:
                st.image(sample_path, caption=f"Sample: {selected_sample}", use_container_width=True)

            with col2:
                mri_tensor = prepare_mri_tensor(sample_path)
                class_id, probabilities = evaluate_mri_classification(mri_tensor)
                class_label = DIAGNOSTIC_CLASSES[class_id]
                confidence = probabilities[class_id] * 100.0

                if class_label == 'No tumor':
                    st.success(f"### Predicted Class: **{class_label}**")
                else:
                    st.error(f"### Predicted Class: **{class_label} Tumor**")

                st.metric("Model Confidence Score", f"{confidence:.2f}%")
                st.progress(float(confidence / 100.0))

with tab3:
    st.subheader("Classification Reference Guide")
    st.markdown(
        """
        The **NeuroScan CNN Model** evaluates input MRI scans across four distinct clinical classes:
        - **Class 0 - Glioma**: Tumors originating in the glial cells of the brain or spine.
        - **Class 1 - Meningioma**: Tumors arising from the meningeal membranes surrounding the brain.
        - **Class 2 - No Tumor**: Normal brain anatomical scan free of detectable tumor masses.
        - **Class 3 - Pituitary**: Tumors located in the pituitary gland area.
        """
    )


# Backward compatibility aliases
preprocess_image = prepare_mri_tensor
predict_tumor = evaluate_mri_classification
class_names = DIAGNOSTIC_CLASSES
