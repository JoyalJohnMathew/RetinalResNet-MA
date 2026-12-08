from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from app.preprocessing import apply_clahe, preprocess_fundus_image, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


@pytest.fixture
def dummy_rgb_image():
    # Create a synthetic 300x400 RGB image with varying gradients
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (300, 1))
    arr[:, :, 1] = np.tile(np.linspace(255, 0, 300, dtype=np.uint8)[:, None], (1, 400))
    arr[:, :, 2] = 128
    return Image.fromarray(arr, mode="RGB")


def test_apply_clahe_preserves_dimensions_and_mode(dummy_rgb_image):
    clahe_img = apply_clahe(dummy_rgb_image, clip_limit=2.0, tile_grid_size=(8, 8))
    assert isinstance(clahe_img, Image.Image)
    assert clahe_img.size == dummy_rgb_image.size
    assert clahe_img.mode == "RGB"

    # Verify that CLAHE modified pixel values (contrast adjustment)
    orig_np = np.array(dummy_rgb_image)
    clahe_np = np.array(clahe_img)
    assert not np.array_equal(orig_np, clahe_np)


def test_preprocess_fundus_image_pil_input(dummy_rgb_image):
    tensor = preprocess_fundus_image(dummy_rgb_image)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32

    # Verify values are normalized (can be negative due to ImageNet mean subtraction)
    assert tensor.min() < 0.0
    assert tensor.max() > 0.0


def test_preprocess_fundus_image_bytes_input(dummy_rgb_image):
    buf = BytesIO()
    dummy_rgb_image.save(buf, format="JPEG")
    raw_bytes = buf.getvalue()

    tensor = preprocess_fundus_image(raw_bytes)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_fundus_image_returns_clahe_image(dummy_rgb_image):
    tensor, clahe_img = preprocess_fundus_image(dummy_rgb_image, return_clahe_image=True)
    assert tensor.shape == (1, 3, 224, 224)
    assert isinstance(clahe_img, Image.Image)


def test_preprocess_fundus_image_invalid_input():
    with pytest.raises(TypeError):
        preprocess_fundus_image(12345)


def test_preprocess_fundus_image_nonexistent_file():
    with pytest.raises(FileNotFoundError):
        preprocess_fundus_image(Path("nonexistent_fundus_image_xyz.jpg"))
