"""Tests for how generateContent responses without an image are reported."""

import base64
import io
import logging
from collections.abc import Mapping

import pytest
from PIL import Image

from gemimg.gemimg import _parse_response

USAGE = {"promptTokenCount": 18, "totalTokenCount": 18}


def _image_part() -> dict[str, object]:
    with io.BytesIO() as buffer:
        Image.new("RGB", (8, 8), "red").save(buffer, format="PNG")
        return {"inlineData": {"data": base64.b64encode(buffer.getvalue()).decode()}}


def _candidate_response(candidate: Mapping[str, object]) -> dict[str, object]:
    return {"candidates": [candidate], "usageMetadata": USAGE, "responseId": "r1"}


@pytest.mark.parametrize(
    ("response_data", "expected_log"),
    [
        pytest.param(
            _candidate_response({"finishReason": "NO_IMAGE", "index": 0}),
            "No image was generated (NO_IMAGE).",
            id="no-image-without-content",
        ),
        pytest.param(
            _candidate_response(
                {"content": {}, "finishReason": "NO_IMAGE", "index": 0}
            ),
            "No image was generated (NO_IMAGE).",
            id="no-image-with-empty-content",
        ),
        pytest.param(
            _candidate_response({"content": {}, "finishReason": "IMAGE_OTHER"}),
            "No image was generated (IMAGE_OTHER).",
            id="other-finish-reason-with-empty-content",
        ),
        pytest.param(
            _candidate_response(
                {
                    "content": {"parts": [], "role": "model"},
                    "finishReason": "IMAGE_SAFETY",
                    "finishMessage": "Unable to show the generated image.",
                    "safetyRatings": [
                        {"category": "HARM_CATEGORY_HARASSMENT", "blocked": False},
                        {"category": "HARM_CATEGORY_DANGEROUS", "blocked": True},
                    ],
                }
            ),
            "No image was generated (IMAGE_SAFETY; Unable to show the generated "
            "image.; blocked category: HARM_CATEGORY_DANGEROUS).",
            id="finish-message-and-blocked-category",
        ),
        pytest.param(
            _candidate_response(
                {
                    "content": {
                        "parts": [
                            {"text": "Planning the answer.", "thought": True},
                            {"text": " 2 + 2 is 4. \n"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ),
            "No image was generated (STOP; model response: 2 + 2 is 4.).",
            id="text-instead-of-image",
        ),
        pytest.param(
            _candidate_response(
                {
                    "content": {"parts": [{**_image_part(), "thought": True}]},
                    "finishReason": "STOP",
                }
            ),
            "No image was generated (STOP).",
            id="thought-image-only",
        ),
        pytest.param(
            {
                "promptFeedback": {
                    "blockReason": "SAFETY",
                    "safetyRatings": [
                        {"category": "HARM_CATEGORY_HATE_SPEECH", "blocked": True}
                    ],
                },
                "usageMetadata": USAGE,
            },
            "No image was generated (prompt blocked: SAFETY; blocked category: "
            "HARM_CATEGORY_HATE_SPEECH).",
            id="prompt-blocked",
        ),
        pytest.param(
            {"candidates": [], "usageMetadata": USAGE},
            "No image was generated (prompt blocked: no reason given).",
            id="empty-candidates",
        ),
    ],
)
def test_parse_response_logs_why_no_image_was_generated(
    response_data: Mapping[str, object],
    expected_log: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Act
    with caplog.at_level(logging.ERROR):
        result = _parse_response(response_data, None, None, "png", None)

    # Assert
    assert result is None
    assert caplog.messages == [expected_log]


def test_parse_response_keeps_images_despite_non_stop_finish_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    response_data = _candidate_response(
        {"content": {"parts": [_image_part()]}, "finishReason": "IMAGE_OTHER"}
    )

    # Act
    with caplog.at_level(logging.ERROR):
        result = _parse_response(response_data, None, None, "png", None)

    # Assert
    assert result is not None
    assert len(result.images) == 1
    assert not caplog.messages
