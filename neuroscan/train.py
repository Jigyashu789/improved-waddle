"""Train NeuroScan with two-phase transfer learning and evaluate on the held-out test set.

    python -m neuroscan.train                    # downloads the Kaggle dataset via kagglehub
    python -m neuroscan.train --data-dir PATH    # PATH contains Training/ and Testing/

Outputs (in --out, default models/):
    neuroscan.keras, class_names.json, metrics.json,
    confusion_matrix.png, training_curves.png
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES, IMG_SIZE, KAGGLE_DATASET, MODEL_FILENAME, SEED


def find_data_dir(data_dir: str | None) -> Path:
    if data_dir is None:
        import kagglehub

        data_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    root = Path(data_dir)
    # kagglehub may return a parent folder; locate the one holding Training/ and Testing/
    for candidate in [root, *root.rglob("*")]:
        if (candidate / "Training").is_dir() and (candidate / "Testing").is_dir():
            return candidate
    raise FileNotFoundError(f"No Training/ and Testing/ folders found under {root}")


def make_datasets(root: Path, batch_size: int, val_split: float):
    import keras
    import tensorflow as tf

    common = dict(image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size, label_mode="int",
                  color_mode="rgb", class_names=CLASS_NAMES)
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        root / "Training", validation_split=val_split, subset="both", seed=SEED, **common)
    test_ds = keras.utils.image_dataset_from_directory(root / "Testing", shuffle=False, **common)
    auto = tf.data.AUTOTUNE
    return train_ds.prefetch(auto), val_ds.cache().prefetch(auto), test_ds.cache().prefetch(auto)


def class_weights(root: Path) -> dict:
    counts = np.array([len(list((root / "Training" / c).glob("*"))) for c in CLASS_NAMES], dtype=float)
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def plot_history(histories, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = {k: sum((h.history.get(k, []) for h in histories), []) for k in
            ("accuracy", "val_accuracy", "loss", "val_loss")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(hist[metric], label="train")
        ax.plot(hist[f"val_{metric}"], label="validation")
        if len(histories) > 1:
            ax.axvline(len(histories[0].history["loss"]) - 0.5, ls="--", c="grey", lw=1)
        ax.set_title(metric.capitalize()); ax.set_xlabel("epoch"); ax.legend()
    fig.suptitle("Training (dashed line: start of fine-tuning)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def evaluate(model, test_ds, out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = y_prob.argmax(axis=1)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues", colorbar=False)
    plt.title("NeuroScan: test set confusion matrix")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=120); plt.close()
    return {
        "test_accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: {k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                      for c in CLASS_NAMES},
        "confusion_matrix": cm.tolist(),
        "test_images": int(len(y_true)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", help="folder with Training/ and Testing/ (default: download from Kaggle)")
    p.add_argument("--out", default="models")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=8)
    p.add_argument("--fine-tune-epochs", type=int, default=20)
    p.add_argument("--unfreeze", type=int, default=1000, help="backbone layers to fine-tune (default: all)")
    p.add_argument("--fine-tune-lr", type=float, default=1e-4)
    p.add_argument("--val-split", type=float, default=0.15)
    args = p.parse_args(argv)

    import keras

    from .model import build_model, unfreeze_top

    keras.utils.set_random_seed(SEED)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    root = find_data_dir(args.data_dir)
    print(f"Dataset: {root}")
    train_ds, val_ds, test_ds = make_datasets(root, args.batch_size, args.val_split)
    weights = class_weights(root)
    print("Class weights:", weights)

    model = build_model()
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    start = time.time()

    # Phase 1: train only the new head on frozen ImageNet features.
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs,
                   class_weight=weights, callbacks=callbacks)

    # Phase 2: fine-tune the backbone (BatchNorm stays frozen) with a 10x smaller learning rate.
    unfreeze_top(model, args.unfreeze)
    model.compile(optimizer=keras.optimizers.Adam(args.fine_tune_lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                   class_weight=weights, callbacks=[
                       keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)])

    metrics = evaluate(model, test_ds, out)
    metrics["training_minutes"] = round((time.time() - start) / 60, 1)
    model.save(out / MODEL_FILENAME)
    (out / "class_names.json").write_text(json.dumps(CLASS_NAMES))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_history([h1, h2], out / "training_curves.png")
    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "macro_f1", "test_images")}, indent=2))
    print(f"Saved model and reports to {out.resolve()}")


if __name__ == "__main__":
    main()
