import io
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

# Guard against decompression-bomb images (e.g. >25 MP)
Image.MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
TARGET_SIZE = 256


def apply_clahe(image_np: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
    strictly to the Lightness (L) channel in LAB color space.
    """
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)


def letterbox_resize(image_np: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """
    Resizes an RGB array preserving aspect ratio with edge padding to match training preprocessing.
    """
    height, width = image_np.shape[:2]
    scale = min(target_size / width, target_size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image_np, (new_width, new_height), interpolation=interpolation)

    top = (target_size - new_height) // 2
    left = (target_size - new_width) // 2
    return np.pad(
        resized,
        ((top, target_size - new_height - top), (left, target_size - new_width - left), (0, 0)),
        mode="edge",
    )


def decode_and_letterbox(image_bytes: bytes) -> Image.Image:
    """
    Validates image bytes, enforces format and pixel limits, applies EXIF orientation,
    and returns a 256x256 letterboxed RGB PIL image.
    """
    if not image_bytes:
        raise ValueError("Image bytes cannot be empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            if src.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(f"Unsupported image format '{src.format}'. Only JPEG and PNG accepted.")
            pil_image = ImageOps.exif_transpose(src).convert("RGB")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to decode image bytes: {e}") from e

    img_np = np.array(pil_image)
    letterboxed = letterbox_resize(img_np, target_size=TARGET_SIZE)
    return Image.fromarray(letterboxed)


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Preprocesses raw image bytes uploaded to the API into a normalized 4D tensor
    ready for model inference.
    """
    letterboxed_pil = decode_and_letterbox(image_bytes)
    enhanced_np = apply_clahe(np.array(letterboxed_pil), clip_limit=2.0, tile_grid_size=(8, 8))
    enhanced_pil = Image.fromarray(enhanced_np)

    inference_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensor = inference_transforms(enhanced_pil)
    return image_tensor.unsqueeze(0)


if __name__ == "__main__":
    print("=" * 65)
    print("Testing Inference Preprocessing Service...")
    print("=" * 65)

    dummy_pil = Image.new("RGB", (600, 450), color=(180, 100, 80))
    buffer = io.BytesIO()
    dummy_pil.save(buffer, format="JPEG")
    fake_upload_bytes = buffer.getvalue()

    print(f"Simulated uploaded file size: {len(fake_upload_bytes):,} bytes")

    tensor_out = preprocess_image(fake_upload_bytes)

    print(f"Output Tensor Shape: {tensor_out.shape} (Expected: [1, 3, 256, 256])")
    print(f"Output Tensor Dtype: {tensor_out.dtype} (Expected: torch.float32)")
    print(f"Output Value Range:  [{tensor_out.min().item():.2f}, {tensor_out.max().item():.2f}]")

    assert tensor_out.shape == (1, 3, 256, 256), "Shape mismatch!"
    assert tensor_out.dtype == torch.float32, "Dtype mismatch!"
    assert not torch.isnan(tensor_out).any(), "Found NaN values in tensor!"

    print("-" * 65)
    print("[SUCCESS] preprocess_image() verified and ready for inference.py!")
    print("=" * 65)
