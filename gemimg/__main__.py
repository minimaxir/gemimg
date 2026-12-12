"""Command-line interface for generating images with GemImg."""

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from PIL import Image

from .gemimg import DEFAULT_BASE_URL, GemImg
from .grid import Grid
from .utils import THINKING_LEVELS, save_image

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser, with defaults read from the environment.

    Returns:
        The configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Generate images using the Gemini API."
    )
    parser.add_argument("prompt", help="The text prompt for image generation.")
    parser.add_argument(
        "-i",
        "--input-images",
        nargs="+",
        help="Optional paths to input images.",
        default=[],
    )
    parser.add_argument(
        "-o",
        "--output-file",
        help="Optional output filename. Defaults to output.png, output-2.png, etc.",
        default=None,
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("GEMINI_API_KEY"),
        help="API key for the Gemini API. "
        "Defaults to the GEMINI_API_KEY environment variable.",
    )
    parser.add_argument(
        "--model", default="gemini-nano-banana-3", help="The model to use."
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("GOOGLE_GEMINI_BASE_URL") or DEFAULT_BASE_URL,
        help="Alternative Gemini API endpoint for your organization.",
    )
    parser.add_argument(
        "--aspect-ratio", default="1:1", help="Aspect ratio of the generated image."
    )
    parser.add_argument(
        "--no-resize",
        action="store_false",
        dest="resize_inputs",
        help="Do not resize input images.",
    )
    parser.add_argument(
        "--output-dir", default="", help="Directory to save the generated images."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Deprecated and ignored: Nano Banana 3 does not accept it.",
    )
    parser.add_argument(
        "--webp", action="store_true", help="Save as WEBP instead of PNG."
    )
    parser.add_argument("-n", type=int, default=1, help="Number of images to generate.")
    parser.add_argument(
        "--store-prompt",
        action="store_true",
        help="Store the prompt in the image metadata.",
    )
    parser.add_argument(
        "--image-size",
        default="2K",
        help="Image size for the generation (Pro models only).",
    )
    parser.add_argument(
        "--thinking-level",
        type=str.upper,
        choices=THINKING_LEVELS,
        default="MEDIUM",
        help="Thinking level for the generation (Pro models only).",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Generate a transparent background (Nano Banana 3 only).",
    )
    parser.add_argument(
        "--noslop",
        action="store_true",
        help="Instruct the model to avoid common tells of AI-generated images, "
        "using the HIGH thinking level.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Generate with the Batch API at half the cost, waiting for the job "
        "to finish (usually within minutes, up to 24 hours).",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System prompt for the generation (Pro models only).",
    )
    parser.add_argument(
        "--grid",
        default=None,
        help="Grid dimensions as ROWSxCOLS (e.g., 2x2). Pro models only.",
    )
    parser.add_argument(
        "--grid-aspect-ratio",
        default="1:1",
        help="Aspect ratio for grid cells (default: 1:1).",
    )
    parser.add_argument(
        "--grid-image-size",
        default="2K",
        help="Image size for grid generation (default: 2K).",
    )
    parser.add_argument(
        "--save-grid-original",
        action="store_true",
        help="Save the original grid image before slicing.",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force overwrite of existing files.",
    )
    return parser


def _parse_grid(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Grid:
    """Build a Grid from the --grid ROWSxCOLS argument and grid options.

    Args:
        args: Parsed CLI arguments with a non-empty `grid` value.
        parser: Parser used to report an invalid grid format.

    Returns:
        The configured Grid.
    """
    try:
        rows, cols = map(int, args.grid.lower().split("x"))
        return Grid(
            rows=rows,
            cols=cols,
            aspect_ratio=args.grid_aspect_ratio,
            image_size=args.grid_image_size,
            save_original_image=args.save_grid_original,
        )
    except ValueError:
        parser.error(f"Invalid grid format '{args.grid}'. Use ROWSxCOLS (e.g., 2x2).")


def _save_images(images: Sequence[Image.Image], args: argparse.Namespace) -> None:
    """Save images under the CLI's output naming rules and print their paths.

    Args:
        images: Generated images to save.
        args: Parsed CLI arguments with output and metadata options.
    """
    ext = "webp" if args.webp else "png"

    # Determine base output path and name
    output_path = Path(args.output_dir)
    if args.output_file:
        base_name = Path(args.output_file).stem
        # If an extension is provided in the output file, it overrides the --webp flag
        if suffix := Path(args.output_file).suffix:
            ext = suffix[1:]
    else:
        base_name = "output"

    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)

    for i, img in enumerate(images):
        # For multiple images, always append index; for a single image, use the
        # base name
        current_base = f"{base_name}-{i + 1}" if len(images) > 1 else base_name
        final_path = output_path / f"{current_base}.{ext}"

        # If not forcing overwrite, check for existence and find a unique name
        if not args.force:
            counter = 1
            while final_path.exists():
                # If path exists, append a counter
                final_path = output_path / f"{current_base}-{counter}.{ext}"
                counter += 1

        save_image(img, str(final_path), args.store_prompt, args.prompt)
        print(f"Image saved to {final_path}")


def main() -> None:
    """CLI for generating images with GemImg.

    Raises:
        SystemExit: If arguments are invalid or no image was generated.
    """
    load_dotenv(find_dotenv(usecwd=True))
    parser = _build_parser()
    args = parser.parse_args()

    if not args.api_key:
        parser.error(
            "API key is required. Provide it with --api-key "
            "or set the GEMINI_API_KEY environment variable."
        )

    gem_img = GemImg(api_key=args.api_key, model=args.model, base_url=args.base_url)
    # Parse grid dimensions if provided
    grid = _parse_grid(args, parser) if args.grid else None

    # Generate with save=False to handle file saving manually.
    options = {
        "imgs": args.input_images,
        "aspect_ratio": args.aspect_ratio,
        "resize_inputs": args.resize_inputs,
        "save": False,
        "n": args.n,
        "image_size": args.image_size,
        "system_prompt": args.system_prompt,
        "thinking_level": args.thinking_level,
        "transparent": args.transparent,
        "noslop": args.noslop,
        "grid": grid,
    }
    if args.batch:
        job = gem_img.batch_generate(args.prompt, **options)
        if job is not None:
            print(f"Submitted batch job {job.name}")
        results = job.wait() if job is not None else None
        result = results[0] if results else None
    else:
        result = gem_img.generate(args.prompt, temperature=args.temperature, **options)

    if result is None or not result.images:
        logger.error("Failed to generate image.")
        raise SystemExit(1)
    _save_images(result.images, args)


if __name__ == "__main__":
    main()
