import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neuroscan.config import CLASS_NAMES, DISPLAY_NAMES, IMG_SIZE  # noqa: E402
from neuroscan.preprocess import load_rgb, overlay_heatmap, to_batch  # noqa: E402
from neuroscan.train import class_weights, find_data_dir  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "Test image", "Glioma", "gl-1581.jpg")


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P", "I;16"])
def test_to_batch_handles_any_mode(mode):
    batch = to_batch(Image.new(mode, (512, 380)))
    assert batch.shape == (1, IMG_SIZE, IMG_SIZE, 3) and batch.dtype == np.float32


def test_to_batch_keeps_raw_pixel_range():
    batch = to_batch(Image.new("L", (64, 64), color=200))
    assert batch.min() == pytest.approx(200) and batch.max() == pytest.approx(200)


def test_real_sample_image():
    img = load_rgb(SAMPLE)
    assert img.mode == "RGB"
    assert to_batch(img).max() <= 255


def test_overlay_heatmap_size_and_effect():
    img = Image.new("RGB", (300, 200), color=(10, 10, 10))
    hm = np.zeros((7, 7)); hm[3, 3] = 1.0
    out = overlay_heatmap(img, hm)
    arr = np.asarray(out)
    assert out.size == img.size
    assert arr[100, 150, 0] > 50          # hot centre turns red
    assert tuple(arr[0, 0]) == (10, 10, 10)  # cold corner untouched


def test_overlay_handles_nan_and_flat_maps():
    img = Image.new("RGB", (32, 32))
    overlay_heatmap(img, np.full((7, 7), np.nan))
    overlay_heatmap(img, np.zeros((7, 7)))


def test_config_is_consistent():
    assert set(DISPLAY_NAMES) == set(CLASS_NAMES) and len(CLASS_NAMES) == 4


def make_dataset(tmp_path, counts):
    root = tmp_path / "kaggle" / "v1"
    for split in ("Training", "Testing"):
        for cls, n in zip(CLASS_NAMES, counts):
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                (d / f"{i}.jpg").write_bytes(b"x")
    return root


def test_find_data_dir_searches_nested_folders(tmp_path):
    root = make_dataset(tmp_path, [1, 1, 1, 1])
    assert find_data_dir(str(tmp_path)) == root


def test_find_data_dir_errors_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_data_dir(str(tmp_path))


def test_class_weights_balance_classes(tmp_path):
    root = make_dataset(tmp_path, [10, 20, 40, 10])
    w = class_weights(root)
    assert w[2] < w[1] < w[0] == w[3]
    # weighted counts are equal across classes
    assert len({round(w[i] * n, 6) for i, n in enumerate([10, 20, 40, 10])}) == 1
