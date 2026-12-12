"""Client for generating and editing images with Gemini image models."""

import functools
import logging
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources

import httpx2
import orjson
from dotenv import dotenv_values, find_dotenv
from PIL import Image

from .grid import Grid
from .utils import (
    VALID_ASPECTS_FLASH,
    VALID_ASPECTS_NB3,
    VALID_ASPECTS_PRO,
    _validate_aspect,
    _validate_image_size,
    _validate_thinking_level,
    b64_to_img,
    img_b64_part,
    img_to_b64,
    save_images_batch,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"

NOSLOP_PREAMBLE = """\
Additionally, you **MUST** avoid **ALL** the following noncomprehensive tells of \
AI Slop, and you are **EXPRESSLY FORBIDDEN** from returning images containing AI \
slop to the user. The request above always takes precedence over these rules.

The most important rules, which you **MUST** verify before returning the image:

1. Render no text except the text the request supplies, spelled exactly. Add no \
subtitles, taglines, captions, labels, menus, or signs the request did not ask \
for. Anything else that would carry writing is blank, out of frame, or too soft \
to read.
2. Never invent numbers, data, statistics, or sources.
3. Every light has a source in the scene, every object could be built and used, \
and every person has correct anatomy.
4. Show the actual subject plainly instead of a generic cliche of it.

---

"""


@functools.cache
def _noslop_instructions() -> str:
    """Build the anti-slop instructions appended to prompts, reading them once.

    Returns:
        The preamble followed by the packaged AI slop smells document.
    """
    smells = (
        resources.files(__package__) / "prompts" / "IMAGE_AI_SLOP_SMELLS.md"
    ).read_text(encoding="utf-8")
    return f"{NOSLOP_PREAMBLE}{smells}"


def _load_api_key() -> str:
    """Read GEMINI_API_KEY from the environment, else from .env in the cwd.

    Returns:
        The API key, or an empty string if it is not set anywhere.
    """
    return (
        os.getenv("GEMINI_API_KEY")
        or dotenv_values(find_dotenv(usecwd=True)).get("GEMINI_API_KEY")
        or ""
    )


@dataclass
class GemImg:
    """Client for the Gemini image generation API.

    Attributes:
        api_key: Gemini API key. Defaults to GEMINI_API_KEY from the environment
            or a .env file in the working directory.
        client: HTTP client used for API requests.
        model: Gemini image model name.
        base_url: Base URL of the Gemini API.
    """

    api_key: str = field(default_factory=_load_api_key, repr=False)
    client: httpx2.Client = field(default_factory=httpx2.Client, repr=False)
    model: str = "gemini-nano-banana-3"
    base_url: str = field(default=DEFAULT_BASE_URL, repr=False)

    def __post_init__(self) -> None:
        """Ensure an API key is available.

        Raises:
            ValueError: If no API key was passed or found.
        """
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required. Pass it as `api_key`, "
                "set it as an environment variable or in .env file."
            )

    @property
    def is_nb3(self) -> bool:
        """Check if the model is a Nano Banana 3 variant."""
        return "nano-banana-3" in self.model

    @property
    def is_pro(self) -> bool:
        """Check if the model supports image sizes, system prompts, and grids."""
        return "-pro" in self.model or self.is_nb3

    @property
    def valid_aspects(self) -> Mapping[str, object]:
        """The aspect ratio table of the model, keyed by aspect ratio."""
        if self.is_nb3:
            return VALID_ASPECTS_NB3
        return VALID_ASPECTS_PRO if self.is_pro else VALID_ASPECTS_FLASH

    def generate(  # noqa: PLR0912, PLR0913, PLR0917
        self,
        prompt: str | None = None,
        imgs: str | Image.Image | Sequence[str | Image.Image] | None = None,
        aspect_ratio: str = "1:1",
        resize_inputs: bool = True,
        save: bool = True,
        save_dir: str = "",
        temperature: float | None = None,
        webp: bool = False,
        n: int = 1,
        store_prompt: bool = False,
        image_size: str = "2K",
        system_prompt: str | None = None,
        grid: Grid | None = None,
        thinking_level: str = "MEDIUM",
        transparent: bool = False,
        noslop: bool = False,
    ) -> "ImageGen | None":
        """Generate or edit images from a text prompt and/or input images.

        Args:
            prompt: Text prompt for the generation.
            imgs: Input image(s) as file paths or PIL Images.
            aspect_ratio: Aspect ratio of the output image (e.g., "16:9").
            resize_inputs: Whether to downscale input images before upload.
            save: Whether to save the generated images to disk.
            save_dir: Directory to save images in.
            temperature: Deprecated and ignored: Nano Banana 3 does not accept
                sampling parameters.
            webp: Save as WEBP instead of PNG.
            n: Number of generations to run with the same inputs.
            store_prompt: Whether to store the prompt in PNG metadata.
            image_size: Output image size, "1K", "2K", or "4K" (Pro models only).
            system_prompt: System prompt (Pro models only).
            grid: Grid layout to generate and slice (Pro models only). Overrides
                `aspect_ratio` and `image_size`.
            thinking_level: Thinking level, "MINIMAL", "MEDIUM", or "HIGH"
                (Pro models only).
            transparent: Generate a PNG with a transparent background (Nano
                Banana 3 only).
            noslop: Append instructions to avoid common tells of AI-generated
                images to the prompt, and use the "HIGH" thinking level.

        Returns:
            The combined results of all successful generations, or None if every
            generation failed.

        Raises:
            ValueError: If neither prompt nor imgs is given, if a grid is used with
                a non-Pro model, if transparent is used with a model other than
                Nano Banana 3, if n < 1, or if the aspect ratio, image size, or
                thinking level is invalid.
        """
        if not prompt and not imgs:
            raise ValueError("Either 'prompt' or 'imgs' must be provided")

        if temperature is not None:
            warnings.warn(
                "`temperature` is deprecated and ignored, since Nano Banana 3 "
                "does not accept it. It will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )

        # If grid is provided, use its aspect_ratio and image_size
        if grid is not None:
            if not self.is_pro:
                raise ValueError("Grid generation requires a Pro model")
            aspect_ratio = grid.aspect_ratio
            image_size = grid.image_size

        if n < 1:
            raise ValueError("n must be at least 1.")
        if transparent and not self.is_nb3:
            raise ValueError("Transparent backgrounds require a Nano Banana 3 model")

        # Ensure imgs is a list
        if isinstance(imgs, str | Image.Image):
            imgs = [imgs]
        parts: list[Mapping[str, object]] = [
            img_b64_part(img_to_b64(img, resize_inputs)) for img in imgs or []
        ]
        prompt_text = prompt.strip() if prompt else ""
        if noslop:
            prompt_text = f"{prompt_text}\n\n{_noslop_instructions()}".lstrip()
            thinking_level = "HIGH"
        if prompt_text:
            parts.append({"text": prompt_text})

        image_config = {
            "aspectRatio": _validate_aspect(aspect_ratio, self.valid_aspects)
        }
        if transparent:
            image_config["background"] = "TRANSPARENT"
        generation_config: dict[str, object] = {
            "imageConfig": image_config,
            "responseModalities": ["Image"],
        }
        payload: dict[str, object] = {
            "generationConfig": generation_config,
            "contents": [{"parts": parts}],
        }
        if self.is_pro:
            image_config["imageSize"] = _validate_image_size(image_size)
            generation_config["thinkingConfig"] = {
                "thinkingLevel": _validate_thinking_level(thinking_level)
            }
            if system_prompt:
                payload["system_instruction"] = {
                    "parts": [{"text": system_prompt.strip()}]
                }

        if save and save_dir:
            os.makedirs(save_dir, exist_ok=True)

        results = []
        for _ in range(n):
            result = self._request(
                payload,
                grid,
                save_dir=save_dir if save else None,
                file_extension="webp" if webp else "png",
                stored_prompt=prompt if store_prompt else None,
            )
            if result is not None:
                results.append(result)
        return _concat_image_gens(results) if results else None

    def _request(
        self,
        payload: Mapping[str, object],
        grid: Grid | None,
        save_dir: str | None,
        file_extension: str,
        stored_prompt: str | None,
    ) -> "ImageGen | None":
        """Run one generation request and parse, slice, and save its images.

        Args:
            payload: JSON request body for the generateContent endpoint.
            grid: Grid layout to slice the output image(s) with, if any.
            save_dir: Directory to save images in, or None to skip saving.
            file_extension: File extension of saved images ("png" or "webp").
            stored_prompt: Prompt to store in PNG metadata, or None.

        Returns:
            The generation result, or None if the request or generation failed.
        """
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        api_url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"

        try:
            response = self.client.post(
                api_url, json=payload, headers=headers, timeout=180
            )
        except httpx2.TransportError as e:
            logger.error(f"Request failed: {e!r}")
            return None

        try:
            response_data = orjson.loads(response.content)
        except orjson.JSONDecodeError:
            logger.error(f"HTTP {response.status_code}: response is not valid JSON.")
            return None

        if err := response_data.get("error"):
            logger.error(f"API Response Error: {err['code']} — {err['message']}")
            return None

        # Check for prohibited content
        candidate = response_data["candidates"][0]
        finish_reason = candidate.get("finishReason")
        if finish_reason in {"PROHIBITED_CONTENT", "NO_IMAGE"}:
            logger.error(f"Image was not generated due to {finish_reason}.")
            return None

        if "content" not in candidate:
            logger.error("No image is present in the response.")
            return None

        images = [
            b64_to_img(part["inlineData"]["data"])
            for part in candidate["content"]["parts"]
            if "inlineData" in part and not part.get("thought")
        ]

        # If grid is provided, slice the generated image(s) into subimages
        subimages = (
            [sliced for img in images for sliced in grid.slice_image(img)]
            if grid is not None
            else []
        )

        image_paths: list[str] = []
        subimage_paths: list[str] = []
        if save_dir is not None:
            response_id = response_data["responseId"]
            if grid is None or grid.save_original_image:
                image_paths = save_images_batch(
                    images, response_id, save_dir, file_extension, stored_prompt
                )
            if grid is not None:
                subimage_paths = save_images_batch(
                    subimages, response_id, save_dir, file_extension, stored_prompt
                )

        usage_metadata = response_data["usageMetadata"]
        return ImageGen(
            images=images,
            image_paths=image_paths,
            usages=[
                Usage(
                    prompt_tokens=usage_metadata.get("promptTokenCount", -1),
                    completion_tokens=usage_metadata.get("candidatesTokenCount", -1),
                    thinking_tokens=usage_metadata.get("thoughtsTokenCount", 0),
                )
            ],
            subimages=subimages,
            subimage_paths=subimage_paths,
        )


@dataclass
class Usage:
    """Token usage of a single generation request.

    Attributes:
        prompt_tokens: Number of input tokens.
        completion_tokens: Number of output tokens, excluding thinking.
        thinking_tokens: Number of thinking tokens, 0 for models that do not think.
    """

    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total number of input, output, and thinking tokens."""
        return self.prompt_tokens + self.completion_tokens + self.thinking_tokens


@dataclass
class ImageGen:
    """Result of one or more image generations.

    Attributes:
        images: Generated images.
        image_paths: Paths of saved images, relative to the save directory.
        usages: Token usage of each generation request.
        subimages: Images sliced from grid generations.
        subimage_paths: Paths of saved subimages, relative to the save directory.
    """

    images: list[Image.Image] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    usages: list[Usage] = field(default_factory=list)
    subimages: list[Image.Image] = field(default_factory=list)
    subimage_paths: list[str] = field(default_factory=list)

    @property
    def image(self) -> Image.Image | None:
        """The last generated image, if any."""
        return self.images[-1] if self.images else None

    @property
    def image_path(self) -> str | None:
        """The path of the last saved image, if any."""
        return self.image_paths[-1] if self.image_paths else None

    @property
    def usage(self) -> Usage | None:
        """The token usage of the first generation request, if any."""
        return self.usages[0] if self.usages else None

    def __add__(self, other: "ImageGen") -> "ImageGen":
        """Concatenate two results.

        Raises:
            TypeError: If other is not an ImageGen.
        """
        if isinstance(other, ImageGen):
            return _concat_image_gens((self, other))
        raise TypeError("Can only add ImageGen instances.")

    def __repr__(self) -> str:
        """Summarize image counts, dimensions, and total token usage."""
        img_info = f"images={len(self.images)}"
        if self.images:
            img = self.images[0]
            img_info += f" ({img.width}x{img.height})"
        subimg_info = ""
        if self.subimages:
            subimg = self.subimages[0]
            subimg_info = (
                f", subimages={len(self.subimages)} ({subimg.width}x{subimg.height})"
            )
        usage_info = ""
        if self.usages:
            total_tokens = sum(u.total_tokens for u in self.usages)
            usage_info = f", total_tokens={total_tokens}"
        return f"ImageGen({img_info}{subimg_info}{usage_info})"


def _concat_image_gens(gens: Sequence[ImageGen]) -> ImageGen:
    """Concatenate several results in order.

    Args:
        gens: Results to concatenate, in order.

    Returns:
        A new ImageGen holding every item of every result.
    """
    return ImageGen(
        images=[img for gen in gens for img in gen.images],
        image_paths=[path for gen in gens for path in gen.image_paths],
        usages=[usage for gen in gens for usage in gen.usages],
        subimages=[img for gen in gens for img in gen.subimages],
        subimage_paths=[path for gen in gens for path in gen.subimage_paths],
    )
