import base64
import io
import logging
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx2
import orjson
import pytest
from PIL import Image

import gemimg.__main__ as cli
from gemimg import BatchJob, GemImg, ImageGen

BATCH_NAME = "batches/abc123"
INPUT_FILE = "files/input"
RESPONSES_FILE = "files/batch-abc123"


def _image_b64(color: str = "red") -> str:
    with io.BytesIO() as buffer:
        Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()


def _generate_response(response_id: str) -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {"parts": [{"inlineData": {"data": _image_b64()}}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 9,
            "candidatesTokenCount": 1120,
            "thoughtsTokenCount": 200,
        },
        "responseId": response_id,
    }


def _operation(state: str, finished: int = 0, total: int = 4) -> dict[str, object]:
    operation: dict[str, object] = {
        "name": BATCH_NAME,
        "metadata": {
            "state": f"BATCH_STATE_{state}",
            "batchStats": {
                "requestCount": str(total),
                "successfulRequestCount": str(finished),
            },
        },
    }
    if state in {"SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED"}:
        operation["done"] = True
        operation["response"] = {"responsesFile": RESPONSES_FILE}
    return operation


Handler = Callable[[httpx2.Request], Mapping[str, object] | bytes]


def _client(
    handler: Handler,
    requests: list[httpx2.Request],
    model: str = "gemini-nano-banana-3",
) -> GemImg:
    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = handler(request)
        if isinstance(body, bytes):
            return httpx2.Response(200, content=body)
        return httpx2.Response(400 if "error" in body else 200, json=body)

    client = httpx2.Client(transport=httpx2.MockTransport(respond))
    return GemImg(api_key="test-key", client=client, model=model)


def _submit_handler(request: httpx2.Request) -> Mapping[str, object]:
    if request.url.path == "/upload/v1beta/files":
        return {"file": {"name": INPUT_FILE}}
    return {"name": BATCH_NAME, "metadata": {"state": "BATCH_STATE_PENDING"}}


def test_batch_generate_uploads_keyed_requests_and_creates_job() -> None:
    requests: list[httpx2.Request] = []
    g = _client(_submit_handler, requests)
    input_img = Image.new("RGB", (16, 16), "blue")

    job = g.batch_generate(
        ["A red cube.", "  A blue sphere. "],
        imgs=input_img,
        aspect_ratio="16:9",
        n=2,
        save_dir="out",
        webp=True,
    )

    assert job == BatchJob(
        name=BATCH_NAME, gemimg=g, save_dir="out", webp=True, stored_prompts=None
    )
    upload, create = requests
    assert upload.url.path == "/upload/v1beta/files"
    assert upload.headers["X-Goog-Upload-Protocol"] == "raw"
    assert upload.headers["Content-Type"] == "application/jsonl"
    assert upload.headers["x-goog-api-key"] == "test-key"
    lines = [orjson.loads(line) for line in upload.content.splitlines()]
    assert [line["key"] for line in lines] == ["0-0", "0-1", "1-0", "1-1"]
    texts = [line["request"]["contents"][0]["parts"][-1]["text"] for line in lines]
    assert texts == ["A red cube.", "A red cube.", "A blue sphere.", "A blue sphere."]
    image_parts = {
        line["request"]["contents"][0]["parts"][0]["inline_data"]["data"]
        for line in lines
    }
    assert len(image_parts) == 1
    generation_config = lines[0]["request"]["generationConfig"]
    assert generation_config["imageConfig"] == {
        "aspectRatio": "16:9",
        "imageSize": "2K",
    }
    assert create.url.path == (
        "/v1beta/models/gemini-nano-banana-3:batchGenerateContent"
    )
    assert orjson.loads(create.content) == {
        "batch": {"display_name": "gemimg", "input_config": {"file_name": INPUT_FILE}}
    }


def test_batch_generate_accepts_single_prompt_and_stores_it() -> None:
    requests: list[httpx2.Request] = []
    g = _client(_submit_handler, requests)

    job = g.batch_generate("A red cube.", store_prompt=True, noslop=True)

    assert job is not None
    assert job.stored_prompts == ["A red cube."]
    (line,) = [orjson.loads(line) for line in requests[0].content.splitlines()]
    text = line["request"]["contents"][0]["parts"][0]["text"]
    assert text.startswith("A red cube.\n\nAdditionally")
    thinking = line["request"]["generationConfig"]["thinkingConfig"]
    assert thinking == {"thinkingLevel": "HIGH"}


def test_batch_generate_returns_none_when_upload_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[httpx2.Request] = []
    g = _client(lambda _: {"error": {"code": 400, "message": "bad file"}}, requests)

    with caplog.at_level(logging.ERROR):
        job = g.batch_generate("A red cube.")

    assert job is None
    assert len(requests) == 1
    assert "400" in caplog.text
    assert "bad file" in caplog.text


@pytest.mark.parametrize(
    ("prompts", "kwargs", "model"),
    [
        (["A red cube."], {"n": 0}, "gemini-nano-banana-3"),
        ([], {}, "gemini-nano-banana-3"),
        (["A red cube.", ""], {}, "gemini-nano-banana-3"),
        (["A red cube."], {"aspect_ratio": "7:3"}, "gemini-nano-banana-3"),
        (["A red cube."], {"transparent": True}, "gemini-2.5-flash-image"),
    ],
)
def test_batch_generate_rejects_invalid_inputs_before_requests(
    prompts: list[str], kwargs: dict[str, object], model: str
) -> None:
    requests: list[httpx2.Request] = []
    g = _client(_submit_handler, requests, model=model)

    with pytest.raises(ValueError):
        g.batch_generate(prompts, **kwargs)  # type: ignore[arg-type]

    assert requests == []


def _results_handler(states: list[str], lines: list[Mapping[str, object]]) -> Handler:
    def handler(request: httpx2.Request) -> Mapping[str, object] | bytes:
        if request.url.path.startswith("/download/"):
            assert request.url.path == f"/download/v1beta/{RESPONSES_FILE}:download"
            assert request.url.params["alt"] == "media"
            return b"\n".join(orjson.dumps(line) for line in lines)
        return _operation(states.pop(0), finished=2)

    return handler


def test_wait_polls_then_groups_results_by_prompt_and_saves(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    lines: list[Mapping[str, object]] = [
        {"key": "0-0", "response": _generate_response("resp-a")},
        {"key": "0-1", "error": {"code": 500, "message": "internal"}},
        {"response": _generate_response("resp-b"), "key": "1-0"},
        {"key": "1-1", "response": _generate_response("resp-c")},
        {"key": "2-0", "error": {"code": 400, "message": "blocked"}},
    ]
    requests: list[httpx2.Request] = []
    g = _client(_results_handler(["PENDING", "RUNNING", "SUCCEEDED"], lines), requests)
    job = BatchJob(
        BATCH_NAME,
        g,
        save_dir=str(tmp_path / "imgs"),
        stored_prompts=["cube", "sphere", "cone"],
    )

    with caplog.at_level(logging.ERROR):
        results = job.wait(poll_interval=0)

    assert results is not None
    first, second, third = results
    assert isinstance(first, ImageGen)
    assert isinstance(second, ImageGen)
    assert third is None
    assert first.image_paths == ["resp-a.png"]
    assert second.image_paths == ["resp-b.png", "resp-c.png"]
    assert second.usage is not None
    assert second.usage.total_tokens == 1329
    saved = Image.open(tmp_path / "imgs" / "resp-b.png")
    assert saved.info["gemimg_prompt"] == "sphere"
    assert "internal" in caplog.text
    assert "blocked" in caplog.text
    assert [request.method for request in requests] == ["GET"] * 4


def test_wait_without_saving_writes_nothing(tmp_path: Path) -> None:
    lines: list[Mapping[str, object]] = [
        {"key": "0-0", "response": _generate_response("resp-a")}
    ]
    g = _client(_results_handler(["SUCCEEDED"], lines), [])
    job = BatchJob(BATCH_NAME, g, save=False, save_dir=str(tmp_path / "imgs"))

    results = job.wait(poll_interval=0)

    assert results is not None
    assert results[0] is not None
    assert results[0].image_paths == []
    assert len(results[0].images) == 1
    assert not (tmp_path / "imgs").exists()


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "EXPIRED"])
def test_wait_returns_none_when_job_does_not_succeed(
    state: str, caplog: pytest.LogCaptureFixture
) -> None:
    requests: list[httpx2.Request] = []
    g = _client(_results_handler([state], []), requests)

    with caplog.at_level(logging.ERROR):
        results = BatchJob(BATCH_NAME, g).wait(poll_interval=0)

    assert results is None
    assert state in caplog.text
    assert len(requests) == 1


def test_wait_returns_none_when_download_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/download/"):
            return httpx2.Response(404, json={"error": {"code": 404}})
        return httpx2.Response(200, json=_operation("SUCCEEDED"))

    client = httpx2.Client(transport=httpx2.MockTransport(respond))
    g = GemImg(api_key="test-key", client=client)

    with caplog.at_level(logging.ERROR):
        results = BatchJob(BATCH_NAME, g).wait(poll_interval=0)

    assert results is None
    assert "404" in caplog.text


def test_status_strips_state_prefix() -> None:
    requests: list[httpx2.Request] = []
    g = _client(lambda _: _operation("RUNNING"), requests)

    state = BatchJob(BATCH_NAME, g).status()

    assert state == "RUNNING"
    assert requests[0].url.path == f"/v1beta/{BATCH_NAME}"


def test_status_reports_ended_job_despite_operation_error() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        operation = _operation("CANCELLED")
        operation["error"] = {"code": 13, "message": "failed without error."}
        return httpx2.Response(200, json=operation)

    client = httpx2.Client(transport=httpx2.MockTransport(respond))
    g = GemImg(api_key="test-key", client=client)

    assert BatchJob(BATCH_NAME, g).status() == "CANCELLED"


def test_status_returns_none_on_transport_error() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("offline", request=request)

    client = httpx2.Client(transport=httpx2.MockTransport(respond))
    g = GemImg(api_key="test-key", client=client)

    assert BatchJob(BATCH_NAME, g).status() is None


def test_cancel_posts_to_cancel_endpoint() -> None:
    requests: list[httpx2.Request] = []
    g = _client(lambda _: {}, requests)

    cancelled = BatchJob(BATCH_NAME, g).cancel()

    assert cancelled is True
    assert requests[0].method == "POST"
    assert requests[0].url.path == f"/v1beta/{BATCH_NAME}:cancel"


def test_generate_still_requests_and_parses_each_generation(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []
    response_ids = iter(["gen-a", "gen-b"])
    g = _client(lambda _: _generate_response(next(response_ids)), requests)

    gen = g.generate("A red cube.", n=2, save_dir=str(tmp_path))

    assert gen is not None
    assert gen.image_paths == ["gen-a.png", "gen-b.png"]
    assert len(gen.usages) == 2
    payload = orjson.loads(requests[0].content)
    assert payload["contents"] == [{"parts": [{"text": "A red cube."}]}]
    assert requests[0].url.path == (
        "/v1beta/models/gemini-nano-banana-3:generateContent"
    )


def test_cli_batch_flag_submits_waits_and_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    submitted: dict[str, object] = {}

    def fake_batch_generate(self: GemImg, prompts: str, **kwargs: object) -> BatchJob:
        submitted.update(kwargs, prompts=prompts)
        return BatchJob(BATCH_NAME, self, save=False)

    def fake_wait(self: BatchJob) -> list[ImageGen | None]:
        return [ImageGen(images=[Image.new("RGB", (8, 8))] * 2)]

    monkeypatch.setattr(GemImg, "batch_generate", fake_batch_generate)
    monkeypatch.setattr(BatchJob, "wait", fake_wait)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gemimg", "A red cube.", "--batch", "-n", "2", "--output-dir", str(tmp_path)],
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    cli.main()

    assert submitted["prompts"] == "A red cube."
    assert submitted["n"] == 2
    assert submitted["save"] is False
    assert f"Submitted batch job {BATCH_NAME}" in capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "output-1.png",
        "output-2.png",
    ]
