"""Image encoding, validation, and saving helpers for the Gemini image API."""

import base64
import io
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, PngImagePlugin

# https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios
# Gemini 2.5 Flash Image aspect ratios
VALID_ASPECTS_FLASH: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "2:3": (832, 1248),
    "3:2": (1248, 832),
    "3:4": (864, 1184),
    "4:3": (1184, 864),
    "4:5": (896, 1152),
    "5:4": (1152, 896),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
    "21:9": (1536, 672),
}

# Gemini 3 Pro Image aspect ratios (1K resolution)
VALID_ASPECTS_PRO: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "2:3": (848, 1264),
    "3:2": (1264, 848),
    "3:4": (896, 1200),
    "4:3": (1200, 896),
    "4:5": (928, 1152),
    "5:4": (1152, 928),
    "9:16": (768, 1376),
    "16:9": (1376, 768),
    "21:9": (1584, 672),
}

# Pro image sizes and their resolution multiplier over the 1K base resolution
IMAGE_SIZE_SCALES: dict[str, int] = {"1K": 1, "2K": 2, "4K": 4}

# https://aistudio.google.com/docs/image-generation (Aspect ratios and image size)
# Nano Banana 3 output dimensions per image size, which are not exact multiples
# of the 1K dimensions
VALID_ASPECTS_NB3: dict[str, dict[str, tuple[int, int]]] = {
    "1:1": {"1K": (1024, 1024), "2K": (2048, 2048), "4K": (4096, 4096)},
    "1:4": {"1K": (512, 2048), "2K": (1024, 4096), "4K": (2048, 8192)},
    "1:8": {"1K": (352, 2816), "2K": (704, 5632), "4K": (1408, 11264)},
    "2:3": {"1K": (832, 1248), "2K": (1664, 2496), "4K": (3328, 4992)},
    "3:2": {"1K": (1248, 832), "2K": (2496, 1664), "4K": (4992, 3328)},
    "3:4": {"1K": (864, 1152), "2K": (1752, 2336), "4K": (3504, 4672)},
    "4:1": {"1K": (2048, 512), "2K": (4096, 1024), "4K": (8192, 2048)},
    "4:3": {"1K": (1152, 864), "2K": (2336, 1752), "4K": (4672, 3504)},
    "4:5": {"1K": (895, 1120), "2K": (1817, 2272), "4K": (3634, 4544)},
    "5:4": {"1K": (1120, 895), "2K": (2272, 1817), "4K": (4544, 3634)},
    "8:1": {"1K": (2816, 352), "2K": (5632, 704), "4K": (11264, 1408)},
    "9:16": {"1K": (756, 1344), "2K": (1530, 2720), "4K": (3060, 5440)},
    "16:9": {"1K": (1344, 756), "2K": (2720, 1530), "4K": (5440, 3060)},
    "21:9": {"1K": (1493, 640), "2K": (3061, 1312), "4K": (6122, 2624)},
}

# Thinking levels supported by Nano Banana 3 and Pro models
THINKING_LEVELS: tuple[str, ...] = ("MINIMAL", "MEDIUM", "HIGH")

# Combine all valid dimensions from all models for image validation
_ALL_VALID_DIMS = set(VALID_ASPECTS_FLASH.values()) | set(VALID_ASPECTS_PRO.values())
_ALL_VALID_DIMS_SET = {
    (w * scale, h * scale)
    for w, h in _ALL_VALID_DIMS
    for scale in IMAGE_SIZE_SCALES.values()
} | {dims for sizes in VALID_ASPECTS_NB3.values() for dims in sizes.values()}


def _validate_aspect(aspect_ratio: str, valid_aspects: Mapping[str, object]) -> str:
    """Validate an aspect ratio for the specified model.

    Args:
        aspect_ratio: The aspect ratio string to validate (e.g., "16:9")
        valid_aspects: The model's aspect ratio table, keyed by aspect ratio.

    Returns:
        The validated aspect ratio string

    Raises:
        ValueError: If the aspect ratio is not supported by the model
    """
    if aspect_ratio not in valid_aspects:
        raise ValueError(
            f"'{aspect_ratio}' is invalid. "
            f"Supported aspect ratios: {', '.join(valid_aspects)}"
        )
    return aspect_ratio


def _validate_image_size(image_size: str) -> str:
    """Validate a Pro model image size.

    Args:
        image_size: The image size string to validate (e.g., "2K")

    Returns:
        The validated image size string

    Raises:
        ValueError: If the image size is not one of IMAGE_SIZE_SCALES
    """
    if image_size not in IMAGE_SIZE_SCALES:
        raise ValueError(
            f"image_size must be one of {', '.join(IMAGE_SIZE_SCALES)}, "
            f"got {image_size}"
        )
    return image_size


def _validate_thinking_level(thinking_level: str) -> str:
    """Validate a thinking level, case-insensitively.

    Args:
        thinking_level: The thinking level to validate (e.g., "high")

    Returns:
        The validated thinking level in upper case

    Raises:
        ValueError: If the thinking level is not one of THINKING_LEVELS
    """
    level = thinking_level.upper()
    if level not in THINKING_LEVELS:
        raise ValueError(
            f"thinking_level must be one of {', '.join(THINKING_LEVELS)}, "
            f"got {thinking_level}"
        )
    return level


def resize_image(img: Image.Image, max_size: int = 1024) -> Image.Image:
    """Resize an image so its largest dimension is at most `max_size`.

    The aspect ratio is preserved, and images whose dimensions match an API
    output resolution are returned unchanged.

    Args:
        img: The PIL Image to resize.
        max_size: The maximum size for the larger dimension.

    Returns:
        The resized PIL Image.
    """
    # if the image is from the API, do not resize
    if img.size in _ALL_VALID_DIMS_SET:
        return img

    width, height = img.size

    # Determine scaling factor based on the larger dimension
    scale_factor = max_size / max(width, height)

    # Skip resizing if image is already smaller
    if scale_factor >= 1.0:
        return img

    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    return img.resize((new_width, new_height), Image.Resampling.LANCZOS)


def img_to_b64(img: str | Image.Image, resize: bool = True) -> str:
    """Convert an input image (or path to an image) to a base64-encoded string.

    Args:
        img: The image or path to the image.
        resize: Whether to resize the image before encoding.

    Returns:
        The base64-encoded string of the image.
    """
    if isinstance(img, str):
        img = Image.open(img)
    if resize:
        img = resize_image(img)

    with io.BytesIO() as buffer:
        img.save(buffer, format="WEBP")
        img_bytes = buffer.getvalue()
    return base64.b64encode(img_bytes).decode("utf-8")


def b64_to_img(img_b64: str) -> Image.Image:
    """Convert a base64-encoded image string into a PIL Image object.

    Args:
        img_b64: The base64-encoded image string.

    Returns:
        The decoded PIL Image.
    """
    img_data = base64.b64decode(img_b64)
    return Image.open(io.BytesIO(img_data))


def img_b64_part(img_b64: str) -> dict[str, dict[str, str]]:
    """Create the part formatting for a base64-encoded image for the Gemini API.

    Args:
        img_b64: The base64-encoded image string.

    Returns:
        A dictionary representing the API part.
    """
    return {"inline_data": {"mime_type": "image/webp", "data": img_b64}}


def save_image(
    img: Image.Image,
    path: str,
    store_prompt: bool = False,
    prompt: str | None = None,
) -> None:
    """Save an image to a file path, optionally with prompt metadata for PNG files.

    Args:
        img: The PIL Image to save.
        path: The file path where the image will be saved.
        store_prompt: Whether to store the prompt in PNG metadata (PNG only).
        prompt: The prompt text to store in metadata (if store_prompt=True).
    """
    if store_prompt and path.endswith(".png") and prompt:
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("gemimg_prompt", prompt.strip())
        img.save(path, pnginfo=pnginfo)
    else:
        img.save(path)


def save_images_batch(
    images: Sequence[Image.Image],
    response_id: str,
    save_dir: str,
    file_extension: str,
    prompt: str | None = None,
) -> list[str]:
    """Save a batch of images with consistent naming and return their paths.

    Args:
        images: PIL Images to save.
        response_id: The response ID to use as filename base.
        save_dir: Directory to save images in.
        file_extension: File extension (e.g., "png", "webp").
        prompt: Prompt text to store in PNG metadata, or None to store nothing.

    Returns:
        List of relative image paths that were saved.
    """
    saved_paths = []
    for idx, img in enumerate(images):
        suffix = "" if len(images) == 1 else f"-{idx:02d}"
        image_path = f"{response_id}{suffix}.{file_extension}"
        save_image(img, str(Path(save_dir) / image_path), prompt is not None, prompt)
        saved_paths.append(image_path)
    return saved_paths


def composite_images(
    images: Sequence[str | Image.Image],
    rows: int | None = None,
    cols: int | None = None,
    background_color: str | tuple[int, int, int] = "white",
) -> Image.Image:
    """Composite multiple images into a single grid image.

    Args:
        images: File paths (strings) or PIL Image objects
        rows: Number of rows in the grid. If None, will be calculated based on cols
        cols: Number of columns in the grid. If None, will be calculated based on rows
        background_color: Background color for empty cells (default: "white")

    Returns:
        PIL Image object containing the composite grid

    Raises:
        ValueError: If the grid is too small for the images, or images is empty
        FileNotFoundError: If a file path doesn't exist
    """
    if not images:
        raise ValueError("Images list cannot be empty")

    # Load all images and ensure they're PIL Image objects
    loaded_images = [Image.open(img) if isinstance(img, str) else img for img in images]
    num_images = len(loaded_images)

    # Calculate grid dimensions
    if cols is None:
        # Default to roughly square grid if rows is also unset
        cols = (
            math.ceil(math.sqrt(num_images))
            if rows is None
            else math.ceil(num_images / rows)
        )
    if rows is None:
        rows = math.ceil(num_images / cols)

    # Validate that grid can accommodate all images
    if rows * cols < num_images:
        raise ValueError(f"Grid size {rows}x{cols} too small for {num_images} images")

    # Get dimensions from the first image (assuming all are equal as per requirements)
    img_width, img_height = loaded_images[0].size

    # Create the composite image, determining mode based on first image
    composite = Image.new(
        loaded_images[0].mode,
        (cols * img_width, rows * img_height),
        background_color,
    )

    # Place images in the grid
    for idx, img in enumerate(loaded_images):
        row, col = divmod(idx, cols)
        composite.paste(img, (col * img_width, row * img_height))

    return composite
