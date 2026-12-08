from io import BytesIO
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def apply_clahe(image: Image.Image, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> Image.Image:
    """Apply CLAHE in LAB color space to match E1 training pipeline exactly."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    rgb = np.array(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)

    lab_clahe = cv2.merge((l_clahe, a, b))
    rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_clahe)


def get_inference_transforms():
    """Return torchvision transform matching E1 training/inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def preprocess_fundus_image(
    image_input: Union[str, Path, Image.Image, bytes, BytesIO],
    return_clahe_image: bool = False
) -> Union[torch.Tensor, tuple]:
    """
    Exact preprocessing for RetinalResNet-MA E1:
    1. RGB conversion
    2. CLAHE (clipLimit=2.0, tileGridSize=(8, 8)) on L-channel of LAB
    3. Resizing to 224x224
    4. ToTensor (scales to [0.0, 1.0])
    5. ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    6. Batch dimension unsqueeze -> shape (1, 3, 224, 224)
    """
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            image = img.convert("RGB")
    elif isinstance(image_input, bytes):
        with Image.open(BytesIO(image_input)) as img:
            image = img.convert("RGB")
    elif isinstance(image_input, BytesIO):
        with Image.open(image_input) as img:
            image = img.convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    clahe_image = apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))
    transform = get_inference_transforms()
    tensor = transform(clahe_image).unsqueeze(0)

    if return_clahe_image:
        return tensor, clahe_image
    return tensor
