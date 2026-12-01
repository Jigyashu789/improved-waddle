"""Model definition, loading, prediction and Grad-CAM."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .config import CLASS_NAMES, IMG_SIZE, LAST_CONV_LAYER


def build_model(num_classes: int = len(CLASS_NAMES), img_size: int = IMG_SIZE, dropout: float = 0.3):
    """EfficientNetV2B0 backbone (ImageNet weights) + light augmentation + softmax head."""
    import keras
    from keras import layers

    augment = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.15),
        ],
        name="augment",
    )
    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3),
        include_preprocessing=True,  # expects raw [0, 255] pixels
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = augment(inputs)
    x = backbone(x, training=False)  # keep BatchNorm in inference mode, also when fine-tuning
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="neuroscan")


def unfreeze_top(model, n_layers: int = 1000):
    """Make the last n backbone layers trainable (all by default; BatchNorm stays frozen)."""
    from keras import layers

    backbone = model.get_layer("efficientnetv2-b0")
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return model


def load(path: str):
    import keras

    return keras.saving.load_model(path, compile=False)


def predict(model, batch: np.ndarray, class_names: Sequence[str] = CLASS_NAMES) -> Tuple[str, np.ndarray]:
    probs = np.asarray(model.predict(batch, verbose=0))[0]
    return class_names[int(np.argmax(probs))], probs


def grad_cam(model, batch: np.ndarray, class_index: int | None = None) -> np.ndarray:
    """Grad-CAM heatmap in [0, 1] at the last conv layer's resolution (7x7 for 224 input)."""
    import keras
    import tensorflow as tf

    backbone = model.get_layer("efficientnetv2-b0")
    feature_model = keras.Model(backbone.inputs, backbone.get_layer(LAST_CONV_LAYER).output)
    head = [model.get_layer("gap"), model.get_layer("probs")]  # dropout is a no-op at inference

    x = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv = feature_model(x, training=False)
        tape.watch(conv)
        probs = head[1](head[0](conv))
        idx = int(tf.argmax(probs[0])) if class_index is None else class_index
        score = probs[:, idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))  # global-average the gradients per channel
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights[0], axis=-1)).numpy()
    return cam / cam.max() if cam.max() > 0 else cam
