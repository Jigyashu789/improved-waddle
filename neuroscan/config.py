"""Shared settings for training and inference, so both always agree."""

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary",
}
KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset"
MODEL_FILENAME = "neuroscan.keras"
LAST_CONV_LAYER = "top_activation"  # final conv activation in EfficientNetV2B0
SEED = 42
