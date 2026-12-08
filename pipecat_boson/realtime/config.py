# ruff: noqa: CPY001
"""Configuration helpers for Boson's OpenAI-compatible realtime session payload."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse


SAMPLE_RATE = 24000
DEFAULT_OUTPUT_MODALITIES = ["audio"]
VALID_OUTPUT_MODALITIES = ("text", "audio")
MAX_OUTPUT_TOKENS_LIMIT = 4096
SUPPORTED_SEMANTIC_EAGERNESS = ("auto",)
SUPPORTED_REASONING_EFFORTS = ("on", "off")
SUPPORTED_IMAGE_INPUT_MODES = ("image", "video")
IMAGE_MAX_BYTES = 20 * 1024 * 1024

_IMAGE_DATA_URI_START = re.compile(r"data:image/", re.IGNORECASE)
_IMAGE_DATA_URI = re.compile(r"data:image/[\w.+-]+;base64,", re.IGNORECASE)

UNSET = object()

DEFAULT_TURN_DETECTION: dict[str, Any] = {
    "type": "server_vad",
    "create_response": True,
    "interrupt_response": True,
    "prefix_padding_ms": 300,
    "silence_duration_ms": 500,
    "threshold": 0.85,
}


def split_whole_samples(leftover: bytes, audio: bytes) -> tuple[bytes, bytes]:
    """Join ``leftover`` onto ``audio`` and split it into whole PCM16 samples and a leftover byte."""
    audio = leftover + audio
    cut = len(audio) - len(audio) % 2
    return audio[:cut], audio[cut:]


def validate_image_data_uri(image_url: Any) -> None:
    """Raise ``ValueError`` for an image Boson rejects before decoding it.

    Boson estimates the decoded size from the base64 length, allowing two bytes of slack.
    """

    if not isinstance(image_url, str) or not _IMAGE_DATA_URI_START.match(image_url):
        raise ValueError("image_url must be a data URI of an image, such as data:image/png;base64,...")
    if not _IMAGE_DATA_URI.match(image_url):
        raise ValueError("image_url must be base64-encoded, such as data:image/png;base64,...")
    size = (len(image_url) - image_url.index(",") - 1) * 3 // 4
    if size > IMAGE_MAX_BYTES + 2:
        raise ValueError(
            f"image_url holds about {size} bytes, over Boson's {IMAGE_MAX_BYTES // (1024 * 1024)} MB image limit"
        )


def normalize_ws_url(url: str, query_params: dict[str, str] | None = None) -> str:
    """Normalize an HTTP(S) or WebSocket URL and merge optional query params."""

    parsed = urlparse(url)
    scheme = parsed.scheme
    if scheme == "http":
        scheme = "ws"
    elif scheme == "https":
        scheme = "wss"

    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if query_params:
        query.update(query_params)
    return urlunparse((scheme, parsed.netloc, parsed.path, parsed.params, urlencode(query), parsed.fragment))


def resolve_output_modalities(output_modalities: list[str] | None) -> list[str]:
    """Resolve and validate Boson's single-output-modality realtime setting."""

    if output_modalities is None:
        return list(DEFAULT_OUTPUT_MODALITIES)
    if len(output_modalities) != 1 or output_modalities[0] not in VALID_OUTPUT_MODALITIES:
        raise ValueError(
            "output_modalities must be exactly one of ['text'] or ['audio'] "
            f"(got {output_modalities!r}); mixed and empty lists are not supported."
        )
    return list(output_modalities)


def normalize_max_output_tokens(value: int | Literal["inf"]) -> int | Literal["inf"]:
    """Clamp numeric max output tokens to Boson's current supported upper bound."""

    if value == "inf":
        return value
    return min(value, MAX_OUTPUT_TOKENS_LIMIT)


def build_turn_detection(value: Any = UNSET) -> dict[str, Any] | None:
    """Build the Boson turn-detection payload.

    Omitted means default server VAD. Explicit ``None`` or ``False`` disables
    server VAD, matching the existing LiveKit plugin while still allowing a
    Pipecat local-VAD/manual-commit mode.
    """

    if value is UNSET:
        return dict(DEFAULT_TURN_DETECTION)
    if value is None or value is False:
        return None

    turn_detection = dict(value)
    eagerness = turn_detection.get("eagerness")
    if eagerness is not None and eagerness not in SUPPORTED_SEMANTIC_EAGERNESS:
        raise ValueError(
            f"turn_detection eagerness must be one of {SUPPORTED_SEMANTIC_EAGERNESS} "
            f"(got {eagerness!r}); Boson terminates the session for any other value, "
            "even though Pipecat's semantic VAD model accepts low/medium/high."
        )
    return turn_detection


def build_transcription_keywords(keywords: Any) -> list[str]:
    """Check a transcription keyword list and return a copy of it.

    Boson fails the ``session.update`` for a list it cannot use, so a value of
    the wrong shape is refused here. The size limits stay with the server.
    """

    if isinstance(keywords, str) or not isinstance(keywords, list | tuple):
        raise ValueError(f"transcription keywords must be a list of strings (got {keywords!r}).")
    for term in keywords:
        if not isinstance(term, str) or not term.strip():
            raise ValueError(f"transcription keywords must be non-blank strings (got {term!r}).")
    return list(keywords)


def build_input_audio_transcription(
    *,
    input_audio_transcription: Any = UNSET,
    model: str = "",
    language: str | None = None,
    keywords: list[str] | None = None,
) -> dict[str, Any] | None | object:
    """Build the optional input audio transcription payload for session.update.

    ``None`` or ``False`` turns it off (``null``) unless a convenience option is given.
    """

    if input_audio_transcription is False:
        input_audio_transcription = None
    has_convenience_options = any(value is not None and value != "" for value in (model, language, keywords))
    if input_audio_transcription is UNSET and not has_convenience_options:
        return UNSET
    if input_audio_transcription is None and not has_convenience_options:
        return None

    transcription = dict(input_audio_transcription) if input_audio_transcription not in (UNSET, None) else {}
    transcription.pop("temperature", None)
    transcription.pop("prompt", None)
    if model:
        transcription["model"] = model
    if language is not None:
        transcription["language"] = language
    if keywords is not None:
        # Boson rejects a payload that carries the list under both of its names.
        transcription.pop("keyterms", None)
        transcription["keywords"] = build_transcription_keywords(keywords)
    return transcription


def input_audio_transcription_enabled(transcription: dict[str, Any] | object) -> bool:
    """Whether Boson will emit client-facing user transcript events."""

    if transcription is UNSET or not isinstance(transcription, dict):
        return False
    return bool(transcription.get("model"))


def build_noise_reduction(value: Any = UNSET) -> dict[str, Any] | None | object:
    """Build Boson's OpenAI-shaped input noise reduction payload."""

    if value is UNSET:
        return UNSET
    if value is None or value is False:
        return None
    if isinstance(value, str):
        return {"type": value}
    return dict(value)


def build_reasoning(effort: Any = UNSET) -> dict[str, Any] | None | object:
    """Build Boson's ``reasoning`` payload: omitted, ``None`` for the model's default, or an effort."""

    if effort is UNSET or effort is None:
        return effort
    if effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning effort must be one of {SUPPORTED_REASONING_EFFORTS} (got {effort!r}); "
            "Boson fails the session.update for any other value, including OpenAI's effort levels."
        )
    return {"effort": effort}


def build_image_input(mode: Any = UNSET) -> dict[str, Any] | None | object:
    """Build Boson's ``image`` payload: omitted, ``None`` for the model's default, or an input mode."""

    if mode is UNSET or mode is None:
        return mode
    if mode not in SUPPORTED_IMAGE_INPUT_MODES:
        raise ValueError(f"image input mode must be one of {SUPPORTED_IMAGE_INPUT_MODES} (got {mode!r}).")
    return {"input": {"mode": mode}}


def tool_choice_to_boson(tool_choice: Any) -> Any:
    """Convert Pipecat/OpenAI tool choice values to Boson's accepted payload."""

    if tool_choice is None:
        return "auto"
    if isinstance(tool_choice, str):
        return tool_choice
    function = tool_choice.get("function", {})
    name = function.get("name")
    if name:
        return {"type": "function", "name": name}
    return "auto"


def boson_tool_fields(*, timeout_secs: float | None, cancellable: bool) -> dict[str, Any]:
    """The Boson fields for one tool: ``timeout_sec`` when a timeout above 0 is set, ``cancellable`` when true."""

    fields: dict[str, Any] = {}
    if timeout_secs is not None and timeout_secs > 0:
        fields["timeout_sec"] = timeout_secs
    if cancellable:
        fields["cancellable"] = True
    return fields


def with_boson_tool_fields(
    tools: list[dict[str, Any]], fields_by_name: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Copies of ``tools`` with each function tool's Boson fields added by name.

    A tool without an entry takes the catch-all handler's entry (``None``), if any.
    A field a tool already carries wins.
    """

    result = []
    for tool in tools:
        name = tool.get("name")
        fields = fields_by_name.get(name, fields_by_name.get(None)) if tool.get("type") == "function" else None
        result.append({**fields, **tool} if fields else tool)
    return result


def build_session_update_payload(
    *,
    event_id: str,
    model: str,
    voice: str | None,
    instructions: str,
    output_modalities: list[str],
    temperature: float | None,
    max_output_tokens: int | Literal["inf"],
    tool_choice: Any,
    tools: list[dict[str, Any]] | None,
    speed: float,
    turn_detection: dict[str, Any] | None,
    input_audio_transcription: dict[str, Any] | object,
    input_audio_noise_reduction: dict[str, Any] | None | object,
    truncation: Literal["auto", "disabled"] = "auto",
    reasoning: dict[str, Any] | None | object = UNSET,
    image: dict[str, Any] | None | object = UNSET,
) -> dict[str, Any]:
    """Build a complete Boson realtime ``session.update`` client event.

    ``reasoning`` and ``image`` are left out unless given: a model that does not
    reason, or takes no images, fails the update for any value but ``None``.
    """

    audio_input: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
        "turn_detection": turn_detection,
    }
    if input_audio_transcription is not UNSET:
        audio_input["transcription"] = input_audio_transcription
    if input_audio_noise_reduction is not UNSET:
        audio_input["noise_reduction"] = input_audio_noise_reduction

    audio_output: dict[str, Any] = {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}
    if voice is not None:
        audio_output["voice"] = voice
    audio_output["speed"] = speed

    payload = {
        "type": "session.update",
        "event_id": event_id,
        "session": {
            "type": "realtime",
            "model": model,
            "instructions": instructions,
            "output_modalities": list(output_modalities),
            "audio": {
                "input": audio_input,
                "output": audio_output,
            },
            "tools": tools or [],
            "tool_choice": tool_choice_to_boson(tool_choice),
            "max_output_tokens": normalize_max_output_tokens(max_output_tokens),
            "truncation": truncation,
        },
    }
    if temperature is not None:
        payload["session"]["temperature"] = temperature
    if reasoning is not UNSET:
        payload["session"]["reasoning"] = reasoning
    if image is not UNSET:
        payload["session"]["image"] = image
    return payload


def normalize_response_create_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # This service's own response.create payloads never carry modalities, but
    # base-class pydantic events routed through send_client_event use OpenAI's
    # "output_modalities" naming, which Boson expects as "modalities".
    if payload.get("type") != "response.create":
        return payload

    response = payload.get("response")
    if not isinstance(response, dict):
        return payload
    if "output_modalities" not in response:
        return payload

    normalized_response = dict(response)
    output_modalities = normalized_response.pop("output_modalities")
    if "modalities" not in normalized_response:
        normalized_response["modalities"] = output_modalities
    return {**payload, "response": normalized_response}
