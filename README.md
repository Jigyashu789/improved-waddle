# 🧠 NeuroScan: Brain MRI Tumor Classification

NeuroScan classifies brain MRI scans into **glioma**, **meningioma**, **pituitary tumor** or **no tumor**, and shows a **Grad-CAM heatmap** of the regions that drove each prediction. It's an end-to-end deep learning project: data pipeline, transfer learning, held-out evaluation, explainability and a Streamlit app.

> ⚠️ Educational project, not a medical device. Never use it for diagnosis.

## Highlights

- **Transfer learning** with EfficientNetV2-B0 (ImageNet), trained in two phases: head first, then fine-tuning the whole backbone at a 10x lower learning rate
- **Honest evaluation** on the dataset's separate *Testing* split, never seen during training: accuracy, per-class precision/recall/F1 and a confusion matrix, saved to `models/metrics.json`
- **Explainability**: Grad-CAM overlays on every prediction
- **Robust input handling**: grayscale, RGBA and 16-bit scans are converted consistently; preprocessing lives inside the model, so training and serving can't drift apart
- **Reproducible**: fixed seeds, a one-click Colab notebook, and an offline test suite

## Results

The training notebook writes `models/metrics.json`, `models/confusion_matrix.png` and `models/training_curves.png`. The app shows the test accuracy and macro F1 at the top of the page and the plots in the *About the model* tab.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar: 7,023 T1-weighted MRI images in 4 classes, with separate Training and Testing folders. The training script downloads it automatically via `kagglehub`. The 16 images in `Test image/` are used as app samples.

## How it works

```
MRI (any mode) ─► RGB, 224×224 ─► [augmentation] ─► EfficientNetV2-B0 ─► GAP ─► Dropout ─► Softmax(4)
                                                          │
                                       last conv features + gradients ─► Grad-CAM heatmap
```

| Phase | Trainable | LR | Epochs (early stopping) |
|---|---|---|---|
| 1. Head | new classifier only | 1e-3 | up to 8 |
| 2. Fine-tune | whole backbone (BatchNorm frozen) | 1e-4 | up to 20 |

Class weights offset the imbalance between classes, and validation uses 15% of the training folder.

## Train the model

**Easiest:** open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab, choose a T4 GPU and click *Run all* (~15–20 min). Then attach the five files it produces to a GitHub Release; the app downloads the model, metrics and charts from the latest release.

**Locally:**

```bash
pip install -r requirements-train.txt
python -m neuroscan.train                  # or: --data-dir /path/with/Training_and_Testing
```

## Run the app

```bash
pip install -r requirements.txt
streamlit run main.py
```

To use a model hosted elsewhere, set `NEUROSCAN_MODEL_URL`, or put `neuroscan.keras` in `models/`.

## Project structure

```
main.py                      Streamlit app (upload, samples, Grad-CAM, model info)
neuroscan/config.py          classes, image size, dataset id: shared by training and app
neuroscan/preprocess.py      image loading, resizing, heatmap overlay
neuroscan/model.py           model, fine-tuning, prediction, Grad-CAM
neuroscan/train.py           training + evaluation CLI
notebooks/train_colab.ipynb  one-click GPU training
tests/                       offline pytest suite
```

## Tests

```bash
pip install pytest pillow numpy
pytest -q
```

## Acknowledgements

Inspired by [NeuroScan by Vivek Sharma](https://github.com/Vivek02Sharma/NeuroScan), whose Streamlit brain tumor classifier was the starting point for this project. This version uses a new model, training pipeline, evaluation and explainability layer, and app. Dataset by [Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
