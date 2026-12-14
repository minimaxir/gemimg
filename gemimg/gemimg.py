"""Client for generating and editing images with Gemini image models."""

import functools
import logging
import os
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import httpx2
import orjson
import psnek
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
REQUEST_TIMEOUT = 180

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

    def generate(  # noqa: PLR0913, PLR0917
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
        if temperature is not None:
            warnings.warn(
                "`temperature` is deprecated and ignored, since Nano Banana 3 "
                "does not accept it. It will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
        if n < 1:
            raise ValueError("n must be at least 1.")

        payload = self._build_payloads(
            [prompt],
            imgs,
            aspect_ratio,
            resize_inputs,
            image_size,
            system_prompt,
            grid,
            thinking_level,
            transparent,
            noslop,
        )[0]

        if save and save_dir:
            os.makedirs(save_dir, exist_ok=True)

        results = []
        for _ in range(n):
            response_data = _decode_json(
                self._send(
                    "POST",
                    f"v1beta/models/{self.model}:generateContent",
                    json=payload,
                )
            )
            if response_data is None:
                continue
            result = _parse_response(
                response_data,
                grid,
                save_dir=save_dir if save else None,
                file_extension="webp" if webp else "png",
                stored_prompt=prompt if store_prompt else None,
            )
            if result is not None:
                results.append(result)
        return _concat_image_gens(results) if results else None

    def batch_generate(  # noqa: PLR0913, PLR0917
        self,
        prompts: str | Sequence[str],
        imgs: str | Image.Image | Sequence[str | Image.Image] | None = None,
        aspect_ratio: str = "1:1",
        resize_inputs: bool = True,
        save: bool = True,
        save_dir: str = "",
        webp: bool = False,
        n: int = 1,
        store_prompt: bool = False,
        image_size: str = "2K",
        system_prompt: str | None = None,
        grid: Grid | None = None,
        thinking_level: str = "MEDIUM",
        transparent: bool = False,
        noslop: bool = False,
    ) -> "BatchJob | None":
        """Submit generations to the Gemini Batch API at half the cost of generate().

        Every prompt is generated n times with the same input images and options,
        which behave as in generate(). The job runs asynchronously, usually
        within minutes but up to 24 hours: call `wait()` on the returned job to
        retrieve the results.

        Args:
            prompts: Text prompt(s), one or more generations each.
            imgs: Input image(s) as file paths or PIL Images, shared by every
                prompt.
            aspect_ratio: Aspect ratio of the output images (e.g., "16:9").
            resize_inputs: Whether to downscale input images before upload.
            save: Whether to save the generated images to disk.
            save_dir: Directory to save images in.
            webp: Save as WEBP instead of PNG.
            n: Number of generations to run for each prompt.
            store_prompt: Whether to store the prompt in PNG metadata.
            image_size: Output image size, "1K", "2K", or "4K" (Pro models only).
            system_prompt: System prompt (Pro models only).
            grid: Grid layout to generate and slice (Pro models only). Overrides
                `aspect_ratio` and `image_size`.
            thinking_level: Thinking level, "MINIMAL", "MEDIUM", or "HIGH"
                (Pro models only).
            transparent: Generate PNGs with a transparent background (Nano
                Banana 3 only).
            noslop: Append instructions to avoid common tells of AI-generated
                images to the prompts, and use the "HIGH" thinking level.

        Returns:
            The submitted job, or None if its submission failed.

        Raises:
            ValueError: If prompts is empty, if a prompt is empty and no imgs are
                given, or for any invalid option generate() would reject.

        Example:
            >>> job = GemImg().batch_generate(["A red cube.", "A blue sphere."])
            >>> gens = job.wait()  # [ImageGen(...), ImageGen(...)]
        """
        if n < 1:
            raise ValueError("n must be at least 1.")
        if isinstance(prompts, str):
            prompts = [prompts]

        requests = [
            orjson.dumps(payload)
            for payload in self._build_payloads(
                prompts,
                imgs,
                aspect_ratio,
                resize_inputs,
                image_size,
                system_prompt,
                grid,
                thinking_level,
                transparent,
                noslop,
            )
        ]
        # Keys are "{prompt index}-{generation index}", so results can be grouped
        # by prompt from the responses alone, including for resumed jobs
        jsonl = b"\n".join(
            b'{"key":"%d-%d","request":%b}' % (prompt_idx, gen_idx, request)
            for prompt_idx, request in enumerate(requests)
            for gen_idx in range(n)
        )

        uploaded = _decode_json(
            self._send(
                "POST",
                "upload/v1beta/files",
                content=jsonl,
                headers={
                    "Content-Type": "application/jsonl",
                    "X-Goog-Upload-Protocol": "raw",
                },
            )
        )
        if uploaded is None:
            return None
        operation = _decode_json(
            self._send(
                "POST",
                f"v1beta/models/{self.model}:batchGenerateContent",
                json={
                    "batch": {
                        "display_name": "gemimg",
                        "input_config": {"file_name": uploaded["file"]["name"]},
                    }
                },
            )
        )
        if operation is None:
            return None
        return BatchJob(
            name=operation["name"],
            gemimg=self,
            grid=grid,
            save=save,
            save_dir=save_dir,
            webp=webp,
            stored_prompts=list(prompts) if store_prompt else None,
        )

    def _build_payloads(  # noqa: PLR0913, PLR0917
        self,
        prompts: Sequence[str | None],
        imgs: str | Image.Image | Sequence[str | Image.Image] | None,
        aspect_ratio: str,
        resize_inputs: bool,
        image_size: str,
        system_prompt: str | None,
        grid: Grid | None,
        thinking_level: str,
        transparent: bool,
        noslop: bool,
    ) -> list[dict[str, object]]:
        """Build one generateContent request body per prompt.

        The bodies share the same input images and generation options, which are
        encoded once.

        Args:
            prompts: Text prompts, one request body each.
            imgs: Input image(s) as file paths or PIL Images.
            aspect_ratio: Aspect ratio of the output image.
            resize_inputs: Whether to downscale input images before upload.
            image_size: Output image size (Pro models only).
            system_prompt: System prompt (Pro models only).
            grid: Grid layout overriding `aspect_ratio` and `image_size`.
            thinking_level: Thinking level (Pro models only).
            transparent: Whether to request a transparent background.
            noslop: Whether to append the anti-slop instructions to each prompt
                and use the "HIGH" thinking level.

        Returns:
            The request bodies, in prompt order.

        Raises:
            ValueError: If there are no prompts, if a prompt is empty and no imgs
                are given, if a grid is used with a non-Pro model, if transparent
                is used with a model other than Nano Banana 3, or if the aspect
                ratio, image size, or thinking level is invalid.
        """
        if not prompts or (not imgs and not all(prompts)):
            raise ValueError("Either 'prompt' or 'imgs' must be provided")

        # If grid is provided, use its aspect_ratio and image_size
        if grid is not None:
            if not self.is_pro:
                raise ValueError("Grid generation requires a Pro model")
            aspect_ratio = grid.aspect_ratio
            image_size = grid.image_size
        if transparent and not self.is_nb3:
            raise ValueError("Transparent backgrounds require a Nano Banana 3 model")

        if isinstance(imgs, str | Image.Image):
            imgs = [imgs]
        img_parts: list[Mapping[str, object]] = [
            img_b64_part(img_to_b64(img, resize_inputs)) for img in imgs or []
        ]
        noslop_suffix = f"\n\n{_noslop_instructions()}" if noslop else ""
        if noslop:
            thinking_level = "HIGH"

        image_config = {
            "aspectRatio": _validate_aspect(aspect_ratio, self.valid_aspects)
        }
        if transparent:
            image_config["background"] = "TRANSPARENT"
        generation_config: dict[str, object] = {
            "imageConfig": image_config,
            "responseModalities": ["Image"],
        }
        base_payload: dict[str, object] = {"generationConfig": generation_config}
        if self.is_pro:
            image_config["imageSize"] = _validate_image_size(image_size)
            generation_config["thinkingConfig"] = {
                "thinkingLevel": _validate_thinking_level(thinking_level)
            }
            if system_prompt:
                base_payload["system_instruction"] = {
                    "parts": [{"text": system_prompt.strip()}]
                }

        prompt_texts = (
            f"{prompt.strip() if prompt else ''}{noslop_suffix}".lstrip()
            for prompt in prompts
        )
        return [
            {
                **base_payload,
                "contents": [
                    {"parts": [*img_parts, {"text": text}] if text else img_parts}
                ],
            }
            for text in prompt_texts
        ]

    def _send(
        self,
        method: str,
        path: str,
        json: object = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx2.Response | None:
        """Send an authenticated request to the Gemini API.

        Args:
            method: HTTP method.
            path: URL path relative to the base URL (e.g., "v1beta/batches/abc").
            json: JSON request body, if any.
            content: Raw request body, if any.
            headers: Extra request headers.

        Returns:
            The response, or None if the request could not be sent.
        """
        try:
            return self.client.request(
                method,
                f"{self.base_url}/{path}",
                json=json,
                content=content,
                headers={"x-goog-api-key": self.api_key, **(headers or {})},
                timeout=REQUEST_TIMEOUT,
            )
        except httpx2.TransportError as e:
            logger.error(f"Request failed: {e!r}")
            return None


def _log_api_error(err: Mapping[str, object]) -> None:
    """Log an error object returned by the Gemini API.

    Args:
        err: The error object, with "code" and "message" fields.
    """
    logger.error(f"API Response Error: {err.get('code')} — {err.get('message')}")


def _decode_json(response: httpx2.Response | None) -> dict[str, Any] | None:
    """Parse a Gemini API JSON response, logging the error of a failed request.

    Args:
        response: The response, or None if the request could not be sent.

    Returns:
        The parsed response body, or None if the request failed.
    """
    if response is None:
        return None
    try:
        response_data: dict[str, Any] = orjson.loads(response.content)
    except orjson.JSONDecodeError:
        logger.error(f"HTTP {response.status_code}: response is not valid JSON.")
        return None
    # Finished batch operations can carry an "error" with a successful status
    if not response.is_success:
        _log_api_error(response_data.get("error") or {"code": response.status_code})
        return None
    return response_data


def _no_image_reason(response_data: Mapping[str, Any]) -> str:
    """Explain why a generateContent response contains no image.

    Args:
        response_data: Parsed response body of the generateContent endpoint.

    Returns:
        The prompt's block reason or the candidate's finish reason, followed by
        the finish message, any text the model returned instead of an image, and
        any blocked safety categories, separated by semicolons.

    Example:
        >>> _no_image_reason({"promptFeedback": {"blockReason": "OTHER"}})
        'prompt blocked: OTHER'
    """
    source: Mapping[str, Any]
    if candidates := response_data.get("candidates"):
        source = candidates[0]
        details = [source.get("finishReason", "no finish reason given")]
        if message := source.get("finishMessage"):
            details.append(message)
        details += [
            f"model response: {part['text'].strip()}"
            for part in source.get("content", {}).get("parts", [])
            if part.get("text") and not part.get("thought")
        ]
    else:
        source = response_data.get("promptFeedback", {})
        details = [f"prompt blocked: {source.get('blockReason', 'no reason given')}"]
    details += [
        f"blocked category: {rating['category']}"
        for rating in source.get("safetyRatings", [])
        if rating.get("blocked")
    ]
    return "; ".join(details)


def _parse_response(
    response_data: Mapping[str, Any],
    grid: Grid | None,
    save_dir: str | None,
    file_extension: str,
    stored_prompt: str | None,
) -> "ImageGen | None":
    """Parse, slice, and save the images of one generateContent response.

    Args:
        response_data: Parsed response body of the generateContent endpoint.
        grid: Grid layout to slice the output image(s) with, if any.
        save_dir: Directory to save images in, or None to skip saving.
        file_extension: File extension of saved images ("png" or "webp").
        stored_prompt: Prompt to store in PNG metadata, or None.

    Returns:
        The generation result, or None if no image was generated.
    """
    # A blocked prompt has no candidates, and a candidate without an image may
    # omit "content" or return it without "parts"
    candidates = response_data.get("candidates")
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    images = [
        b64_to_img(part["inlineData"]["data"])
        for part in parts
        if "inlineData" in part and not part.get("thought")
    ]
    if not images:
        logger.error(f"No image was generated ({_no_image_reason(response_data)}).")
        return None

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


def _batch_state(operation: Mapping[str, Any]) -> str:
    """Read the state of a batch job from its operation.

    Args:
        operation: Parsed batch operation from the Gemini API.

    Returns:
        The state without its "BATCH_STATE_" prefix (e.g., "RUNNING").
    """
    state: str = operation["metadata"]["state"]
    return state.removeprefix("BATCH_STATE_")


@dataclass
class BatchJob:
    """An image generation job running on the Gemini Batch API.

    Jobs are created by `GemImg.batch_generate()`. To resume a job from another
    session, create it from its name with the same output options, e.g.
    `BatchJob("batches/abc123", GemImg(), save_dir="imgs")`.

    Attributes:
        name: Name of the job on the Gemini API (e.g., "batches/abc123").
        gemimg: Client used to poll the job and download its results.
        grid: Grid layout to slice the output images with, if any.
        save: Whether to save the generated images to disk.
        save_dir: Directory to save images in.
        webp: Save as WEBP instead of PNG.
        stored_prompts: Prompts to store in PNG metadata, in prompt order, or
            None to store none.
    """

    name: str
    gemimg: GemImg = field(repr=False)
    grid: Grid | None = None
    save: bool = True
    save_dir: str = ""
    webp: bool = False
    stored_prompts: Sequence[str] | None = field(default=None, repr=False)

    def status(self) -> str | None:
        """Fetch the state of the job.

        Returns:
            "PENDING", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", or "EXPIRED",
            or None if the job could not be fetched.
        """
        operation = self._fetch()
        return None if operation is None else _batch_state(operation)

    def cancel(self) -> bool:
        """Cancel the job, keeping no results of generations that finished.

        Returns:
            Whether the job was cancelled.
        """
        response = self.gemimg._send("POST", f"v1beta/{self.name}:cancel")
        return _decode_json(response) is not None

    def wait(self, poll_interval: float = 30) -> list[ImageGen | None] | None:
        """Wait for the job to finish, then parse, slice, and save its images.

        If the wait is interrupted, the job keeps running and `wait()` can be
        called again.

        Args:
            poll_interval: Seconds between checks of the job's progress.

        Returns:
            One result per prompt, in prompt order, combining that prompt's
            successful generations (None if all failed), or None if the job did
            not succeed or could not be fetched.
        """
        operation = self._fetch()
        if operation is None:
            return None
        batch_stats = operation["metadata"]["batchStats"]
        with psnek.Bar(
            total=int(batch_stats["requestCount"]), desc="Batch generating images"
        ) as bar:
            while True:
                finished = int(batch_stats.get("successfulRequestCount", 0)) + int(
                    batch_stats.get("failedRequestCount", 0)
                )
                bar.update(finished - bar.n)
                bar.status(state=_batch_state(operation))
                if operation.get("done"):
                    break
                time.sleep(poll_interval)
                if (operation := self._fetch()) is None:
                    return None
                batch_stats = operation["metadata"]["batchStats"]

        if (state := _batch_state(operation)) != "SUCCEEDED":
            logger.error(f"Batch job {self.name} ended with state {state}.")
            return None
        response = self.gemimg._send(
            "GET",
            f"download/v1beta/{operation['response']['responsesFile']}:download"
            "?alt=media",
        )
        if response is None:
            return None
        if not response.is_success:
            logger.error(f"HTTP {response.status_code}: batch results not downloaded.")
            return None

        save_dir = self.save_dir if self.save else None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        file_extension = "webp" if self.webp else "png"

        def parse_line(line: bytes) -> tuple[int, ImageGen | None]:
            """Parse one line of the results file.

            Args:
                line: JSON line with the request key and its response or error.

            Returns:
                The prompt index of the request, and its result or None.
            """
            line_data = orjson.loads(line)
            prompt_idx = int(line_data["key"].partition("-")[0])
            if err := line_data.get("error"):
                _log_api_error(err)
                return prompt_idx, None
            stored_prompt = (
                self.stored_prompts[prompt_idx] if self.stored_prompts else None
            )
            return prompt_idx, _parse_response(
                line_data["response"],
                self.grid,
                save_dir,
                file_extension,
                stored_prompt,
            )

        parsed = psnek.pmap(
            parse_line, response.content.splitlines(), "Decoding batch images"
        )
        gens_by_prompt: list[list[ImageGen]] = [
            [] for _ in range(1 + max((idx for idx, _ in parsed), default=-1))
        ]
        for prompt_idx, gen in parsed:
            if gen is not None:
                gens_by_prompt[prompt_idx].append(gen)
        return [_concat_image_gens(gens) if gens else None for gens in gens_by_prompt]

    def _fetch(self) -> dict[str, Any] | None:
        """Fetch the operation of the job.

        Returns:
            The parsed operation, or None if it could not be fetched.
        """
        return _decode_json(self.gemimg._send("GET", f"v1beta/{self.name}"))
