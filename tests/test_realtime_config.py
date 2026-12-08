# ruff: noqa: CPY001
from __future__ import annotations

import base64

import pytest

from pipecat_boson.realtime.config import (
    SAMPLE_RATE,
    SUPPORTED_SEMANTIC_EAGERNESS,
    UNSET,
    boson_tool_fields,
    build_image_input,
    build_input_audio_transcription,
    build_noise_reduction,
    build_reasoning,
    build_session_update_payload,
    build_turn_detection,
    input_audio_transcription_enabled,
    normalize_max_output_tokens,
    normalize_ws_url,
    resolve_output_modalities,
    split_whole_samples,
    validate_image_data_uri,
    with_boson_tool_fields,
)


def test_realtime_package_imports_without_optional_runtime_dependencies():
    from pipecat_boson import realtime

    assert "BosonRealtimeLLMService" in realtime.__all__


def test_normalize_ws_url_converts_http_and_merges_query_params():
    assert (
        normalize_ws_url(
            "https://voice.example/v1/realtime/?foo=bar",
            {"foo": "override", "trace": "abc"},
        )
        == "wss://voice.example/v1/realtime/?foo=override&trace=abc"
    )


def test_resolve_output_modalities_defaults_to_audio_and_accepts_text_only():
    assert resolve_output_modalities(None) == ["audio"]
    assert resolve_output_modalities(["audio"]) == ["audio"]
    assert resolve_output_modalities(["text"]) == ["text"]


@pytest.mark.parametrize("output_modalities", [[], ["audio", "text"], ["text", "audio"], ["video"]])
def test_resolve_output_modalities_rejects_invalid_lists(output_modalities):
    with pytest.raises(ValueError):
        resolve_output_modalities(output_modalities)


def test_turn_detection_defaults_to_server_vad_and_explicit_none_or_false_disables():
    default = build_turn_detection()
    assert default["type"] == "server_vad"
    assert default["create_response"] is True
    assert build_turn_detection(None) is None
    assert build_turn_detection(False) is None


def test_input_audio_transcription_event_gate_requires_model():
    assert input_audio_transcription_enabled(UNSET) is False
    assert input_audio_transcription_enabled({}) is False
    assert input_audio_transcription_enabled({"language": "zh"}) is False
    assert input_audio_transcription_enabled({"model": ""}) is False
    assert input_audio_transcription_enabled({"model": "whisper-1"}) is True


def test_build_input_audio_transcription_turns_off_for_none_or_false_without_convenience_fields():
    assert build_input_audio_transcription(input_audio_transcription=None) is None
    assert build_input_audio_transcription(input_audio_transcription=False) is None
    assert build_input_audio_transcription(input_audio_transcription={"language": "zh"}) == {"language": "zh"}
    assert build_input_audio_transcription(input_audio_transcription=None, model="whisper-1") == {"model": "whisper-1"}
    assert build_input_audio_transcription(
        input_audio_transcription={"model": "whisper-1", "temperature": 0.2, "prompt": "Ignore me"}
    ) == {"model": "whisper-1"}


def test_noise_reduction_normalizes_string_and_dict():
    assert build_noise_reduction() is UNSET
    assert build_noise_reduction(None) is None
    assert build_noise_reduction(False) is None
    assert build_noise_reduction("near_field") == {"type": "near_field"}
    assert build_noise_reduction({"type": "far_field"}) == {"type": "far_field"}


def test_normalize_max_output_tokens_caps_explicit_int_but_not_inf():
    assert normalize_max_output_tokens("inf") == "inf"
    assert normalize_max_output_tokens(1024) == 1024
    assert normalize_max_output_tokens(999999) == 4096


def test_build_session_update_payload_matches_openai_compatible_subset():
    payload = build_session_update_payload(
        event_id="evt_1",
        model="higgs-realtime",
        voice="voice_123",
        instructions="Be brief.",
        output_modalities=["text"],
        temperature=0.7,
        max_output_tokens=999999,
        tool_choice="auto",
        tools=[{"type": "function", "name": "get_weather", "description": "", "parameters": {}}],
        speed=1.25,
        turn_detection={"type": "server_vad"},
        input_audio_transcription={"model": "whisper-1"},
        input_audio_noise_reduction={"type": "near_field"},
        truncation="disabled",
    )

    session = payload["session"]
    assert payload["type"] == "session.update"
    assert session["model"] == "higgs-realtime"
    assert session["output_modalities"] == ["text"]
    assert session["audio"]["output"] == {
        "format": {"type": "audio/pcm", "rate": 24000},
        "voice": "voice_123",
        "speed": 1.25,
    }
    assert session["audio"]["input"]["noise_reduction"] == {"type": "near_field"}
    assert session["audio"]["input"]["transcription"] == {"model": "whisper-1"}
    assert session["truncation"] == "disabled"
    assert session["max_output_tokens"] == 4096
    assert session["temperature"] == 0.7
    assert "states" not in session
    assert "scripted_response" not in session
    assert "model" not in session["audio"]["output"]
    assert "temperature" not in session["audio"]["output"]


def test_build_session_update_payload_omits_unspecified_temperature():
    payload = build_session_update_payload(
        event_id="evt_1",
        model="higgs-realtime",
        voice="voice_123",
        instructions="Be brief.",
        output_modalities=["audio"],
        temperature=None,
        max_output_tokens="inf",
        tool_choice="auto",
        tools=None,
        speed=1.0,
        turn_detection=None,
        input_audio_transcription=UNSET,
        input_audio_noise_reduction=UNSET,
    )

    assert "temperature" not in payload["session"]


def test_build_session_update_payload_omits_unspecified_voice():
    payload = build_session_update_payload(
        event_id="evt_1",
        model="higgs-realtime",
        voice=None,
        instructions="Be brief.",
        output_modalities=["audio"],
        temperature=None,
        max_output_tokens="inf",
        tool_choice="auto",
        tools=None,
        speed=1.0,
        turn_detection=None,
        input_audio_transcription=UNSET,
        input_audio_noise_reduction=UNSET,
    )

    assert payload["session"]["audio"]["output"] == {
        "format": {"type": "audio/pcm", "rate": 24000},
        "speed": 1.0,
    }


def test_build_session_update_payload_can_omit_or_clear_noise_reduction():
    base_kwargs = {
        "event_id": "evt_1",
        "model": "higgs-realtime",
        "voice": "voice_123",
        "instructions": "Be brief.",
        "output_modalities": ["audio"],
        "temperature": 0.7,
        "max_output_tokens": "inf",
        "tool_choice": "auto",
        "tools": None,
        "speed": 1.0,
        "turn_detection": None,
        "input_audio_transcription": UNSET,
        "truncation": "auto",
    }

    omitted = build_session_update_payload(input_audio_noise_reduction=UNSET, **base_kwargs)
    cleared = build_session_update_payload(input_audio_noise_reduction=None, **base_kwargs)

    assert "noise_reduction" not in omitted["session"]["audio"]["input"]
    assert cleared["session"]["audio"]["input"]["noise_reduction"] is None


def test_build_turn_detection_rejects_an_eagerness_boson_cannot_accept():
    # Boson terminates the session for any value other than "auto", so fail loudly at
    # construction rather than on the wire.
    for eagerness in ("low", "medium", "high"):
        with pytest.raises(ValueError, match="eagerness"):
            build_turn_detection({"type": "semantic_vad", "eagerness": eagerness})


def test_build_turn_detection_keeps_the_supported_eagerness():
    for eagerness in SUPPORTED_SEMANTIC_EAGERNESS:
        assert build_turn_detection({"type": "semantic_vad", "eagerness": eagerness}) == {
            "type": "semantic_vad",
            "eagerness": eagerness,
        }


def test_split_whole_samples_carries_a_split_sample_into_the_next_chunk():
    # Each byte pair is one 16-bit sample: b"a1b1" is two samples, b"a1b" ends halfway through one.
    assert split_whole_samples(b"", b"a1b1") == (b"a1b1", b"")
    assert split_whole_samples(b"", b"a1b") == (b"a1", b"b")
    assert split_whole_samples(b"b", b"1c1") == (b"b1c1", b"")
    assert split_whole_samples(b"b", b"1c") == (b"b1", b"c")
    assert split_whole_samples(b"", b"a") == (b"", b"a")


def test_build_session_update_payload_declares_24k_input_and_output():
    payload = build_session_update_payload(
        event_id="evt_default_rates",
        model="higgs-realtime",
        voice="default",
        instructions="Be brief.",
        output_modalities=["audio"],
        temperature=None,
        max_output_tokens="inf",
        tool_choice="auto",
        tools=None,
        speed=1.0,
        turn_detection={"type": "server_vad"},
        input_audio_transcription=UNSET,
        input_audio_noise_reduction=UNSET,
    )

    audio = payload["session"]["audio"]
    assert audio["input"]["format"] == {"type": "audio/pcm", "rate": SAMPLE_RATE}
    assert audio["output"]["format"] == {"type": "audio/pcm", "rate": SAMPLE_RATE}


PAYLOAD_KWARGS = {
    "event_id": "evt_1",
    "model": "higgs-realtime-1.5",
    "voice": "default",
    "instructions": "Be brief.",
    "output_modalities": ["audio"],
    "temperature": None,
    "max_output_tokens": "inf",
    "tool_choice": "auto",
    "tools": None,
    "speed": 1.0,
    "turn_detection": None,
    "input_audio_transcription": UNSET,
    "input_audio_noise_reduction": UNSET,
}


def test_build_input_audio_transcription_adds_the_keyword_list():
    assert build_input_audio_transcription(model="higgs-stt-3.1", keywords=["Boson AI", "Higgs"]) == {
        "model": "higgs-stt-3.1",
        "keywords": ["Boson AI", "Higgs"],
    }
    # An empty list is a value: it clears the list on the server.
    assert build_input_audio_transcription(keywords=[]) == {"keywords": []}


def test_build_input_audio_transcription_keeps_a_keyword_list_in_the_payload():
    payload = {"model": "higgs-stt-3.1", "keyterms": ["Pomelo"]}

    assert build_input_audio_transcription(input_audio_transcription=payload) == payload


def test_build_input_audio_transcription_keywords_replace_the_alias_in_the_payload():
    # Boson fails a session.update that carries both names.
    assert build_input_audio_transcription(
        input_audio_transcription={"model": "higgs-stt-3.1", "keyterms": ["Pomelo"]},
        keywords=["Higgs"],
    ) == {"model": "higgs-stt-3.1", "keywords": ["Higgs"]}


@pytest.mark.parametrize("keywords", ["Higgs", [""], ["Higgs", "  "], ["Higgs", 3], {"Higgs": 1}])
def test_build_input_audio_transcription_rejects_keywords_boson_cannot_use(keywords):
    with pytest.raises(ValueError):
        build_input_audio_transcription(keywords=keywords)


def test_build_reasoning_accepts_only_on_and_off():
    assert build_reasoning() is UNSET
    assert build_reasoning(None) is None
    assert build_reasoning("on") == {"effort": "on"}
    assert build_reasoning("off") == {"effort": "off"}
    with pytest.raises(ValueError):
        build_reasoning("low")


def test_build_image_input_accepts_only_image_and_video():
    assert build_image_input() is UNSET
    assert build_image_input(None) is None
    assert build_image_input("image") == {"input": {"mode": "image"}}
    assert build_image_input("video") == {"input": {"mode": "video"}}
    with pytest.raises(ValueError):
        build_image_input("frames")


def test_build_session_update_payload_omits_reasoning_and_image_unless_given():
    session = build_session_update_payload(**PAYLOAD_KWARGS)["session"]

    assert "reasoning" not in session
    assert "image" not in session


def test_build_session_update_payload_carries_reasoning_and_image():
    session = build_session_update_payload(
        reasoning={"effort": "off"}, image={"input": {"mode": "video"}}, **PAYLOAD_KWARGS
    )["session"]

    assert session["reasoning"] == {"effort": "off"}
    assert session["image"] == {"input": {"mode": "video"}}

    # None goes on the wire as null, which restores the model's default.
    cleared = build_session_update_payload(reasoning=None, image=None, **PAYLOAD_KWARGS)["session"]

    assert cleared["reasoning"] is None
    assert cleared["image"] is None


@pytest.mark.parametrize(
    "image_url",
    ["data:image/png;base64,aGVsbG8=", "data:image/svg+xml;base64,PHN2Zy8+", "DATA:IMAGE/JPEG;BASE64,aGVsbG8="],
)
def test_validate_image_data_uri_takes_a_base64_image(image_url):
    validate_image_data_uri(image_url)


def test_validate_image_data_uri_takes_up_to_20_mib_and_rejects_more():
    image = "data:image/png;base64," + base64.b64encode(bytes(20 * 1024 * 1024)).decode()
    validate_image_data_uri(image)
    # Like Boson, it estimates the size from the base64 length (len * 3 // 4), with two bytes of slack.
    validate_image_data_uri(image + "AA")
    with pytest.raises(ValueError, match="20 MB"):
        validate_image_data_uri(image + "AAA")


@pytest.mark.parametrize(
    ("image_url", "message"),
    [
        ("data:image/svg+xml,<svg/>", "must be base64-encoded"),
        ("data:text/plain;base64,aGVsbG8=", "data URI of an image"),
        ("https://example.com/cat.png", "data URI of an image"),
        ("", "data URI of an image"),
        (None, "data URI of an image"),
    ],
)
def test_validate_image_data_uri_rejects_an_image_boson_cannot_take(image_url, message):
    with pytest.raises(ValueError, match=message):
        validate_image_data_uri(image_url)


@pytest.mark.parametrize(
    ("timeout_secs", "cancellable", "expected"),
    [
        (30, True, {"timeout_sec": 30, "cancellable": True}),
        (2.5, False, {"timeout_sec": 2.5}),
        (None, True, {"cancellable": True}),
        (None, False, {}),
        # Pipecat reads 0 as no timeout, and Boson takes only a number above 0.
        (0, False, {}),
        (-1, False, {}),
    ],
)
def test_boson_tool_fields(timeout_secs, cancellable, expected):
    assert boson_tool_fields(timeout_secs=timeout_secs, cancellable=cancellable) == expected


def test_with_boson_tool_fields_adds_fields_to_the_named_function_tool_only():
    slow = {"type": "function", "name": "slow", "parameters": {}}
    fast = {"type": "function", "name": "fast", "parameters": {}}
    search = {"type": "web_search"}
    tools = [slow, fast, search]

    result = with_boson_tool_fields(
        tools,
        {"slow": {"timeout_sec": 30, "cancellable": True}, "web_search": {"timeout_sec": 1}},
    )

    assert result == [{**slow, "timeout_sec": 30, "cancellable": True}, fast, search]
    assert tools == [slow, fast, search]
    assert "timeout_sec" not in slow


def test_with_boson_tool_fields_gives_a_tool_without_an_entry_the_catch_all_entry():
    tools = [
        {"type": "function", "name": "slow"},
        {"type": "function", "name": "quick"},
        {"type": "web_search"},
    ]

    result = with_boson_tool_fields(tools, {"quick": {}, None: {"timeout_sec": 12}})

    assert result == [
        {"type": "function", "name": "slow", "timeout_sec": 12},
        {"type": "function", "name": "quick"},
        {"type": "web_search"},
    ]


def test_with_boson_tool_fields_keeps_a_field_the_tool_already_carries():
    tool = {"type": "function", "name": "slow", "timeout_sec": 5, "cancellable": False}

    assert with_boson_tool_fields([tool], {"slow": {"timeout_sec": 30, "cancellable": True}}) == [tool]
