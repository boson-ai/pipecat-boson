# ruff: noqa: CPY001
from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import struct
import warnings
from types import SimpleNamespace

import pytest
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    AggregatedTextFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InputImageRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    SpeechControlParamsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import NOT_GIVEN as LLM_CONTEXT_NOT_GIVEN
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events
from pipecat.tests.utils import run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils import deprecation as pipecat_deprecation
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve as websocket_serve
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

import pipecat_boson.realtime._settings_translation as settings_translation
import pipecat_boson.realtime.llm as realtime_llm
from pipecat_boson.realtime import (
    BosonMessagesAppendIntent,
    BosonMessagesAppendRelay,
    BosonRealtimeLLMService,
)
from pipecat_boson.realtime._compat import (
    HANDLE_CONTEXT_TAKES_DIRECTION,
    SENTENCE_TEXT,
    USER_AGGREGATOR_FORWARDS_APPENDS,
    FunctionSchema,
    ToolsSchema,
    forget_answered_call,
)
from pipecat_boson.realtime.config import DEFAULT_TURN_DETECTION, SAMPLE_RATE, validate_image_data_uri


try:  # pipecat-ai 1.14 moved these to pipecat.adapters.llm.schemas; importing the old path warns there.
    from pipecat.adapters.llm.schemas.tools_schema import AdapterType
except ImportError:
    from pipecat.adapters.schemas.tools_schema import AdapterType

try:  # pipecat-ai 1.16 moved tool_options to pipecat.adapters.llm.schemas, leaving a deprecated alias.
    from pipecat.adapters.llm.schemas.direct_function import tool_options
except ImportError:
    from pipecat.adapters.schemas.direct_function import tool_options

# pipecat-ai 1.8 added cancellable_by_llm; before it, only a dict tool can say a tool is cancellable.
CANCELLABLE_BY_LLM = "cancellable_by_llm" in inspect.signature(tool_options).parameters

# pipecat-ai >= 1.8.0 gives run_test() a 1-second default budget for the pipeline
# to start, which a cold CI runner can exceed. It is only an upper bound, so raise
# it where supported; older run_test() has no start timeout.
RUN_TEST_START_KWARGS = {"start_timeout": 10.0} if "start_timeout" in inspect.signature(run_test).parameters else {}


class CapturingBosonRealtimeLLMService(BosonRealtimeLLMService):
    """Fake that captures outgoing client events, pushed frames, and errors."""

    def __init__(self, **kwargs):
        super().__init__(
            url="ws://localhost:1234/v1/realtime/",
            api_key="test-key",
            model="model-1",
            **kwargs,
        )
        self.sent: list[dict] = []
        self.pushed: list[Frame] = []
        self.errors: list[str] = []

    async def _ws_send(self, realtime_message):
        self.sent.append(realtime_message)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        self.pushed.append(frame)
        return None

    async def push_error(self, error_msg: str, exception: Exception | None = None, fatal: bool = False):
        self.errors.append(error_msg)

    async def start_processing_metrics(self):
        return None

    async def start_ttfb_metrics(self):
        return None

    async def stop_processing_metrics(self):
        return None

    async def stop_all_metrics(self):
        return None


class RaceResponseCreatedBosonRealtimeLLMService(CapturingBosonRealtimeLLMService):
    async def _ws_send(self, realtime_message):
        if realtime_message["type"] == "response.create":
            event_id = realtime_message["event_id"]
            assert event_id in self._boson_pending_response_client_event_ids
            self._handle_evt_response_created(make_response_created("resp_race", event_id))
        self.sent.append(realtime_message)


class CapturingErrorBosonRealtimeLLMService(BosonRealtimeLLMService):
    """Fake with real _ws_send/push_frame, for websocket-level tests."""

    def __init__(self, **kwargs):
        super().__init__(
            url="ws://localhost:1234/v1/realtime/",
            api_key="test-key",
            model="model-1",
            **kwargs,
        )
        self.errors: list[str] = []
        self.metrics_stopped = False

    async def push_error(self, error_msg: str, exception: Exception | None = None, fatal: bool = False):
        self.errors.append(error_msg)

    async def stop_all_metrics(self):
        self.metrics_stopped = True


class FakeWebSocket:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class ClosingOKWebSocket(FakeWebSocket):
    async def send(self, payload: str):
        raise ConnectionClosedOK(None, None, None)


class ClosingErrorWebSocket(FakeWebSocket):
    async def send(self, payload: str):
        raise ConnectionClosedError(None, None, None)


class ExhaustedWebSocket(FakeWebSocket):
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class TerminalThenClosedWebSocket(FakeWebSocket):
    def __init__(self, terminal_event_type: str):
        super().__init__()
        self._terminal_event_type = terminal_event_type
        self._sent_terminal_event = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._sent_terminal_event:
            self._sent_terminal_event = True
            return f'{{"type": "{self._terminal_event_type}"}}'
        raise ConnectionClosedError(None, None, None)


class ScriptedWebSocket(FakeWebSocket):
    """Yields the given events in order, then ends; counts how many were read."""

    def __init__(self, *events: dict):
        super().__init__()
        self._messages = [json.dumps(event) for event in events]
        self.reads = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.reads == len(self._messages):
            raise StopAsyncIteration
        self.reads += 1
        return self._messages[self.reads - 1]


def make_error_event(error_type: str, message: str = "", code: str | None = None) -> dict:
    error: dict = {"type": error_type, "message": message}
    if code is not None:
        error["code"] = code
    return {"type": "error", "error": error}


def make_response_created(response_id: str, client_event_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        response=SimpleNamespace(id=response_id, metadata=SimpleNamespace(client_event_id=client_event_id))
    )


def make_response_done(response_id: str | None = None, *, status: str = "completed") -> SimpleNamespace:
    response = SimpleNamespace(usage=None, status=status, output=[])
    if response_id is not None:
        response.id = response_id
    return SimpleNamespace(response=response)


@pytest.mark.asyncio
async def test_create_response_sends_metadata_only_response_payload():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._create_response()

    payload = service.sent[-1]
    event_id = payload["event_id"]
    assert payload["type"] == "response.create"
    assert payload["response"] == {"metadata": {"client_event_id": event_id}}
    assert "output_modalities" not in payload["response"]
    assert "modalities" not in payload["response"]


@pytest.mark.asyncio
async def test_send_client_event_maps_pipecat_response_output_modalities():
    service = CapturingBosonRealtimeLLMService()

    await service.send_client_event(
        events.ResponseCreateEvent(response=events.ResponseProperties(output_modalities=["text"]))
    )

    payload = service.sent[-1]
    assert payload["type"] == "response.create"
    assert payload["response"]["modalities"] == ["text"]
    assert "output_modalities" not in payload["response"]


@pytest.mark.asyncio
async def test_send_image_adds_a_user_message_with_one_image_part():
    service = CapturingBosonRealtimeLLMService()
    image = "data:image/png;base64,aGVsbG8="

    item_id = await service.send_image(image)

    assert service.sent == [
        {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_image", "image_url": image}],
            },
        }
    ]
    # The image asks for no response.
    assert not service._boson_pending_response_client_event_ids

    assert await service.send_image(image, item_id="img_1") == "img_1"
    assert service.sent[-1]["item"]["id"] == "img_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("image_url", ["", "https://example.com/cat.png", "data:text/plain;base64,aGVsbG8=", None])
async def test_send_image_takes_only_an_image_data_uri(image_url):
    service = CapturingBosonRealtimeLLMService()

    with pytest.raises(ValueError, match="data URI of an image"):
        await service.send_image(image_url)

    assert service.sent == []


@pytest.mark.asyncio
async def test_send_image_rejects_an_image_over_20_mb_and_sends_nothing():
    service = CapturingBosonRealtimeLLMService()
    # About 25 MB decoded: its base64 would go over Boson's 32 MiB websocket message limit.
    image = "data:image/png;base64," + "A" * (25_000_000 * 4 // 3)

    with pytest.raises(ValueError, match="20 MB"):
        await service.send_image(image)

    assert service.sent == []


@pytest.mark.asyncio
async def test_an_image_the_model_cannot_take_is_an_error_frame_and_the_session_continues():
    service = CapturingBosonRealtimeLLMService()
    await service.send_image("data:image/png;base64,aGVsbG8=", item_id="img_1")

    should_continue = await service._dispatch_boson_server_event(
        make_error_event(
            "invalid_request_error",
            "Image input is not supported by this session's model.",
            code="image_input_not_supported",
        )
    )

    assert should_continue is True
    assert len(service.errors) == 1
    assert "Image input is not supported" in service.errors[0]


IMAGE_INPUT_NOT_SUPPORTED = make_error_event(
    "invalid_request_error", "Image input is not supported by this session's model.", code="image_input_not_supported"
)
VIDEO_PAUSED_WARNING = "The session's model takes no image input: video input is paused for this session"


@pytest.mark.asyncio
async def test_a_model_without_image_input_pauses_video_input_after_the_first_rejection(monkeypatch):
    # Otherwise every camera frame is rejected: one ErrorFrame a second for the whole call.
    service = CapturingBosonRealtimeLLMService()
    service._websocket = FakeWebSocket()
    service._api_session_ready = True
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    frame = InputImageRawFrame(image=bytes(12), size=(2, 2), format="RGB")

    await service.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert await service._dispatch_boson_server_event(IMAGE_INPUT_NOT_SUPPORTED) is True
    # A frame sent before the first rejection arrived is rejected too.
    assert await service._dispatch_boson_server_event(IMAGE_INPUT_NOT_SUPPORTED) is True
    service._last_sent_time -= 1.0  # Pipecat's throttle clock: a second later
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert [payload["type"] for payload in service.sent] == ["conversation.item.create"]
    assert len(service.errors) == 2
    assert warnings == [VIDEO_PAUSED_WARNING]


@pytest.mark.asyncio
async def test_a_rejected_image_does_not_warn_about_video_input_the_app_had_paused(monkeypatch):
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service.set_video_input_paused(True)
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)

    assert await service._dispatch_boson_server_event(IMAGE_INPUT_NOT_SUPPORTED) is True

    assert warnings == []
    assert len(service.errors) == 1
    assert service._video_input_paused is True


@pytest.mark.asyncio
async def test_an_image_rejected_before_the_session_is_configured_leaves_video_input_on(monkeypatch):
    # Boson rejects an image that arrives before the first session.update with the same code, even on a
    # model that takes images; the rejection comes before session.created.
    service = CapturingBosonRealtimeLLMService()
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)

    assert await service._dispatch_boson_server_event(IMAGE_INPUT_NOT_SUPPORTED) is True

    assert warnings == []
    assert len(service.errors) == 1
    assert service._video_input_paused is False


@pytest.mark.asyncio
async def test_an_added_image_is_reported_by_its_item_id():
    service = CapturingBosonRealtimeLLMService()
    created: list[str] = []

    @service.event_handler("on_conversation_item_created")
    async def on_conversation_item_created(_service, item_id, _item):
        created.append(item_id)

    item_id = await service.send_image("data:image/png;base64,aGVsbG8=")
    await service._dispatch_boson_server_event(
        {
            "type": "conversation.item.added",
            "item": {"id": item_id, "type": "message", "role": "user", "content": [{"type": "input_image"}]},
        }
    )
    await asyncio.sleep(0)

    assert created == [item_id]
    assert service.pushed == []


@pytest.mark.asyncio
async def test_a_transport_video_frame_goes_to_boson_as_a_jpeg_image_at_most_once_a_second():
    # The service has no video code: Pipecat's _send_user_video sends the frames a transport delivers.
    service = CapturingBosonRealtimeLLMService()
    service._websocket = FakeWebSocket()
    frame = InputImageRawFrame(image=bytes([220, 20, 20]) * 4, size=(2, 2), format="RGB")

    await service.process_frame(frame, FrameDirection.DOWNSTREAM)
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)  # within a second: dropped
    service._last_sent_time -= 1.0  # Pipecat's throttle clock: a second later
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert [payload["type"] for payload in service.sent] == ["conversation.item.create"] * 2
    item = service.sent[0]["item"]
    assert (item["type"], item["role"]) == ("message", "user")
    [part] = item["content"]
    # The fields the live server accepted on 2026-12-03; Boson ignores detail.
    assert set(part) <= {"type", "image_url", "detail"}
    assert part["type"] == "input_image"
    assert part["image_url"].startswith("data:image/jpeg;base64,")
    validate_image_data_uri(part["image_url"])
    assert base64.b64decode(part["image_url"].split(",", 1)[1])[:2] == b"\xff\xd8"  # JPEG start of image
    # A frame starts no response: the user asks out loud.
    assert not service._boson_pending_response_client_event_ids


@pytest.mark.asyncio
async def test_send_tool_result_does_not_double_encode_serialized_json():
    service = CapturingBosonRealtimeLLMService()
    result = json.dumps(
        {
            "ok": True,
            "results": [{"title": "Current result", "url": "https://example.com"}],
        },
        ensure_ascii=False,
    )

    await service._send_tool_result("call_search", result)

    payload = service.sent[-1]
    assert payload["type"] == "conversation.item.create"
    assert payload["item"]["type"] == "function_call_output"
    assert payload["item"]["call_id"] == "call_search"
    assert payload["item"]["output"] == result
    assert json.loads(payload["item"]["output"]) == {
        "ok": True,
        "results": [{"title": "Current result", "url": "https://example.com"}],
    }


@pytest.mark.asyncio
async def test_pipecat_aggregator_tool_result_is_encoded_once_on_boson_wire():
    result = {
        "ok": True,
        "results": [{"title": "Current result", "url": "https://example.com"}],
    }
    context = LLMContext()
    assistant_aggregator = LLMContextAggregatorPair(context).assistant()

    _, upstream_frames = await run_test(
        assistant_aggregator,
        frames_to_send=[
            FunctionCallInProgressFrame(
                function_name="search",
                tool_call_id="call_search",
                arguments={"query": "current result"},
                cancel_on_interruption=True,
            ),
            FunctionCallResultFrame(
                function_name="search",
                tool_call_id="call_search",
                arguments={"query": "current result"},
                result=result,
            ),
        ],
        expected_up_frames=[LLMContextFrame],
        **RUN_TEST_START_KWARGS,
    )

    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([context.get_messages()[0]])
    await service._handle_context(upstream_frames[0].context, FrameDirection.UPSTREAM)

    payload = service.sent[-2]
    assert payload["type"] == "conversation.item.create"
    assert payload["item"]["type"] == "function_call_output"
    assert payload["item"]["output"] == json.dumps(result, ensure_ascii=False)
    assert json.loads(payload["item"]["output"]) == result


@pytest.mark.asyncio
async def test_session_update_omits_unspecified_temperature():
    service = CapturingBosonRealtimeLLMService()

    await service._send_session_update()

    payload = service.sent[-1]
    assert payload["type"] == "session.update"
    assert "temperature" not in payload["session"]
    assert payload["session"]["audio"]["output"]["speed"] == 1.0


@pytest.mark.asyncio
async def test_session_update_omits_unspecified_voice():
    # The server picks the voice of a session that names none.
    service = CapturingBosonRealtimeLLMService()

    await service._send_session_update()

    payload = service.sent[-1]
    assert payload["type"] == "session.update"
    assert "voice" not in payload["session"]["audio"]["output"]


@pytest.mark.asyncio
async def test_session_update_sends_the_configured_voice():
    service = CapturingBosonRealtimeLLMService(voice="voice_123")

    await service._send_session_update()

    assert service.sent[-1]["session"]["audio"]["output"]["voice"] == "voice_123"


def test_constructor_uses_public_realtime_model_by_default():
    service = BosonRealtimeLLMService(url="ws://localhost:1234/v1/realtime/")

    assert service._boson_model == "higgs-realtime"


def test_constructor_uses_openai_output_modalities_name():
    service = CapturingBosonRealtimeLLMService(output_modalities=["text"])

    assert service._boson_output_modalities == ["text"]
    assert service._settings.session_properties.output_modalities == ["text"]


@pytest.mark.asyncio
async def test_constructor_tools_are_advertised_on_initial_session_update():
    async def get_weather(params, location: str = "San Francisco") -> None:
        """Get weather.

        Args:
            location: City or place name.
        """

    service = CapturingBosonRealtimeLLMService(tools=[get_weather])

    await service._send_session_update()

    payload = service.sent[-1]
    assert payload["type"] == "session.update"
    assert payload["session"]["tools"][0]["name"] == "get_weather"


def test_initializes_pipecat_realtime_typed_audio_settings():
    service = CapturingBosonRealtimeLLMService(
        input_audio_transcription={"model": "asr-v1", "language": "zh"},
        input_audio_noise_reduction="near_field",
    )

    audio_input = service._settings.session_properties.audio.input

    assert audio_input.transcription.model == "asr-v1"
    assert audio_input.transcription.language == "zh"
    assert audio_input.noise_reduction.type == "near_field"


@pytest.mark.asyncio
async def test_update_settings_sends_synchronized_boson_session_update():
    service = CapturingBosonRealtimeLLMService(max_output_tokens=64)

    changed = await service._update_settings(
        service.Settings(
            model="model-2",
            system_instruction="Be brief.",
            temperature=0.2,
            max_tokens=999999,
            session_properties=events.SessionProperties(
                output_modalities=["text"],
                tool_choice="none",
                audio=events.AudioConfiguration(
                    input=events.AudioInput(
                        transcription=events.InputAudioTranscription(model="asr-v1", prompt="Ignore me")
                    ),
                    output=events.AudioOutput(voice="voice-2", speed=1.25),
                ),
            ),
        )
    )

    assert {"model", "system_instruction", "temperature", "max_tokens", "session_properties"} <= set(changed)
    payload = service.sent[-1]
    session = payload["session"]
    assert payload["type"] == "session.update"
    assert session["model"] == "model-2"
    assert session["instructions"] == "Be brief."
    assert session["output_modalities"] == ["text"]
    assert session["audio"]["input"]["transcription"] == {"model": "asr-v1"}
    assert session["audio"]["output"]["voice"] == "voice-2"
    assert session["audio"]["output"]["speed"] == 1.25
    assert session["temperature"] == 0.2
    assert session["max_output_tokens"] == 4096
    assert session["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_update_settings_can_clear_audio_input_transcription_and_noise_reduction():
    service = CapturingBosonRealtimeLLMService(
        input_audio_transcription={"model": "asr-v1"},
        input_audio_noise_reduction="near_field",
    )

    await service._update_settings(
        service.Settings(
            session_properties=events.SessionProperties(audio=events.AudioConfiguration(input=events.AudioInput())),
        )
    )

    # Nothing changed, so nothing is sent.
    assert service.sent == []

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tool_choice="none")))

    unchanged_input = service.sent[-1]["session"]["audio"]["input"]
    assert unchanged_input["transcription"] == {"model": "asr-v1"}
    assert unchanged_input["noise_reduction"] == {"type": "near_field"}

    await service._update_settings(
        service.Settings(
            session_properties=events.SessionProperties(
                audio=events.AudioConfiguration(input=events.AudioInput(transcription=None, noise_reduction=None))
            ),
        )
    )

    cleared_input = service.sent[-1]["session"]["audio"]["input"]
    assert cleared_input["transcription"] is None
    assert cleared_input["noise_reduction"] is None
    assert service.user_transcription_enabled is False


@pytest.mark.asyncio
async def test_set_tools_frame_updates_advertised_session_tools():
    service = CapturingBosonRealtimeLLMService()
    tool = FunctionSchema(
        name="get_weather",
        description="Get weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )
    frame = LLMSetToolsFrame(tools=[tool])

    await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert service.sent[-1]["type"] == "session.update"
    assert service.sent[-1]["session"]["tools"][0]["name"] == "get_weather"
    assert frame in service.pushed


@pytest.mark.asyncio
async def test_set_tools_frame_can_clear_advertised_session_tools():
    service = CapturingBosonRealtimeLLMService()
    tool = FunctionSchema(
        name="get_weather",
        description="Get weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )

    await service.process_frame(LLMSetToolsFrame(tools=[tool]), FrameDirection.DOWNSTREAM)
    await service.process_frame(LLMSetToolsFrame(tools=LLM_CONTEXT_NOT_GIVEN), FrameDirection.DOWNSTREAM)

    assert service.sent[-1]["type"] == "session.update"
    assert service.sent[-1]["session"]["tools"] == []


@pytest.mark.asyncio
async def test_session_created_marks_session_ready_and_runs_pending_llm():
    service = CapturingBosonRealtimeLLMService()
    service._run_llm_when_api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._handle_evt_session_created(SimpleNamespace())

    assert service._api_session_ready is True
    assert service.sent[-1]["type"] == "response.create"


@pytest.mark.asyncio
async def test_messages_append_sends_text_conversation_item_and_creates_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "hello"}], run_llm=True)
    )

    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]
    assert service.sent[-2]["item"]["role"] == "user"
    assert service.sent[-2]["item"]["content"][0]["text"] == "hello"
    assert service._context.get_messages()[-1] == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_text_input_transcription_is_forwarded():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "hello"}], run_llm=True)
    )
    text_item_id = service.sent[-2]["item"]["id"]

    await service.handle_evt_input_audio_transcription_completed(
        SimpleNamespace(item_id=text_item_id, transcript="hello")
    )

    transcriptions = [frame for frame in service.pushed if isinstance(frame, TranscriptionFrame)]
    assert len(transcriptions) == 1
    assert transcriptions[0].text == "hello"


@pytest.mark.asyncio
async def test_audio_transcription_completed_is_forwarded_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService()

    event = SimpleNamespace(item_id="audio_item_1", transcript="hello from voice")
    await service.handle_evt_input_audio_transcription_completed(event)
    await service.handle_evt_input_audio_transcription_completed(event)

    transcriptions = [frame for frame in service.pushed if isinstance(frame, TranscriptionFrame)]
    assert len(transcriptions) == 1
    assert transcriptions[0].text == "hello from voice"
    assert warnings == []


@pytest.mark.asyncio
async def test_updated_transcript_for_a_forwarded_item_logs_a_warning(monkeypatch):
    # Boson re-sends a turn's whole transcript when the turn spans speech segments; Pipecat can only append.
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService()

    for transcript in ["I'd like to book", "I'd like to book a table for two"]:
        await service.handle_evt_input_audio_transcription_completed(
            SimpleNamespace(item_id="audio_item_1", transcript=transcript)
        )

    assert [frame.text for frame in service.pushed if isinstance(frame, TranscriptionFrame)] == ["I'd like to book"]
    assert len(warnings) == 1
    assert "audio_item_1" in warnings[0]


@pytest.mark.asyncio
async def test_completed_transcription_dedup_cache_is_bounded():
    service = CapturingBosonRealtimeLLMService()

    for index in range(realtime_llm._BOSON_TRANSCRIPTION_DEDUP_CACHE_SIZE + 1):
        await service.handle_evt_input_audio_transcription_completed(
            SimpleNamespace(item_id=f"audio_item_{index}", transcript=f"transcript {index}")
        )

    assert len(service._boson_completed_transcripts) == realtime_llm._BOSON_TRANSCRIPTION_DEDUP_CACHE_SIZE
    assert "audio_item_0" not in service._boson_completed_transcripts


def test_every_server_event_handler_is_defined_by_the_service():
    # Dispatch looks these names up only when the event arrives, and a renamed override
    # would silently fall back to Pipecat's method of the same name.
    inherited = {"_handle_evt_input_audio_transcription_delta", "_handle_conversation_item_retrieved"}
    names = set(realtime_llm._BOSON_SERVER_EVENT_HANDLERS.values())

    assert sorted(name for name in names - inherited if name not in vars(BosonRealtimeLLMService)) == []
    assert inherited <= names
    assert sorted(name for name in inherited if not callable(getattr(BosonRealtimeLLMService, name, None))) == []


def test_no_server_event_type_is_in_two_dispatch_tables():
    # Dispatch checks the handler table first, so a second listing never takes effect.
    handled = set(realtime_llm._BOSON_SERVER_EVENT_HANDLERS)
    assert not handled & realtime_llm._BOSON_IGNORED_SERVER_EVENT_TYPES
    assert not handled & realtime_llm._BOSON_TERMINAL_SESSION_EVENT_TYPES
    assert not realtime_llm._BOSON_IGNORED_SERVER_EVENT_TYPES & realtime_llm._BOSON_TERMINAL_SESSION_EVENT_TYPES


@pytest.mark.asyncio
async def test_input_audio_transcription_failed_logs_warning_and_continues(monkeypatch):
    service = CapturingBosonRealtimeLLMService()
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)

    should_continue = await service._dispatch_boson_server_event(
        {
            "type": "conversation.item.input_audio_transcription.failed",
            "item_id": "audio_item_1",
            "error": {"message": "ASR unavailable"},
        }
    )

    assert should_continue is True
    assert warnings == ["Boson input audio transcription failed for item audio_item_1: ASR unavailable"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        {
            "type": "conversation.item.done",
            "previous_item_id": None,
            "item": {"id": "item_1", "object": "realtime.item", "type": "message", "role": "assistant"},
        },
        {"type": "response.latency.completed", "response_id": "resp_1", "total_ms": 420},
    ],
)
async def test_known_unused_events_are_ignored_without_warning(monkeypatch, event):
    service = CapturingBosonRealtimeLLMService()
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)

    should_continue = await service._dispatch_boson_server_event(event)

    assert should_continue is True
    assert warnings == []


@pytest.mark.asyncio
async def test_unsupported_event_type_warns_once_per_type_then_logs_debug(monkeypatch):
    service = CapturingBosonRealtimeLLMService()
    warnings = []
    debug_lines = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    monkeypatch.setattr(realtime_llm.logger, "debug", debug_lines.append)

    for event_type in ("response.future_event", "response.future_event", "response.other_event"):
        assert await service._dispatch_boson_server_event({"type": event_type}) is True

    assert warnings == [
        "Ignoring unsupported Boson realtime event type: response.future_event",
        "Ignoring unsupported Boson realtime event type: response.other_event",
    ]
    assert debug_lines == ["Ignoring unsupported Boson realtime event type: response.future_event"]


@pytest.mark.asyncio
async def test_messages_append_cancels_active_response_before_creating_text_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])
    await service._create_response()

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "interrupt"}], run_llm=True)
    )

    assert [event["type"] for event in service.sent[-3:]] == [
        "response.cancel",
        "conversation.item.create",
        "response.create",
    ]
    assert sum(isinstance(frame, LLMFullResponseStartFrame) for frame in service.pushed) == 2
    assert sum(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed) == 1


@pytest.mark.asyncio
async def test_response_created_can_arrive_while_response_create_is_sending():
    service = RaceResponseCreatedBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._create_response()

    assert service._boson_pending_response_client_event_ids == set()
    assert service._boson_active_response_ids == {"resp_race"}


@pytest.mark.asyncio
async def test_function_call_output_echo_clears_manual_id_tracking():
    service = CapturingBosonRealtimeLLMService()
    service._messages_added_manually["item_tool"] = True

    await service._handle_evt_conversation_item_added(
        SimpleNamespace(item=SimpleNamespace(id="item_tool", type="function_call_output"))
    )

    assert "item_tool" not in service._messages_added_manually
    assert not any(isinstance(frame, LLMFullResponseStartFrame) for frame in service.pushed)


@pytest.mark.asyncio
async def test_manual_assistant_message_echo_is_deduped_by_item_id():
    # Contract: the server preserves client-supplied item ids and echoes them on
    # conversation.item.added, so id-based dedup covers manually added messages.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "assistant", "content": "hello"}], run_llm=False)
    )
    item = service.sent[-1]["item"]
    assert item["id"]
    assert service._messages_added_manually == {item["id"]: True}

    await service._handle_evt_conversation_item_added(
        SimpleNamespace(
            item=SimpleNamespace(
                id=item["id"],
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="text", text="hello")],
            )
        )
    )

    assert service._messages_added_manually == {}
    assert not any(isinstance(frame, LLMFullResponseStartFrame) for frame in service.pushed)
    assert service._current_assistant_response is None


@pytest.mark.asyncio
async def test_conversation_item_added_tracks_function_calls():
    service = CapturingBosonRealtimeLLMService()
    item = SimpleNamespace(id="item_fc", type="function_call", call_id="call_1")

    await service._handle_evt_conversation_item_added(SimpleNamespace(item=item))

    assert service._pending_function_calls["call_1"] is item


@pytest.mark.asyncio
async def test_assistant_conversation_item_added_does_not_duplicate_manual_response_start():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    await service._create_response()

    assistant_item = SimpleNamespace(id="item_assistant", type="message", role="assistant")
    await service._handle_evt_conversation_item_added(SimpleNamespace(item=assistant_item))

    start_frames = [frame for frame in service.pushed if isinstance(frame, LLMFullResponseStartFrame)]
    assert len(start_frames) == 1
    assert service._current_assistant_response is assistant_item


@pytest.mark.asyncio
async def test_assistant_conversation_item_added_starts_server_generated_response():
    service = CapturingBosonRealtimeLLMService()

    assistant_item = SimpleNamespace(id="item_assistant", type="message", role="assistant")
    await service._handle_evt_conversation_item_added(SimpleNamespace(item=assistant_item))

    assert any(isinstance(frame, LLMFullResponseStartFrame) for frame in service.pushed)
    assert service._current_assistant_response is assistant_item


@pytest.mark.asyncio
async def test_response_not_active_error_is_ignored_for_idempotent_cancel():
    service = CapturingBosonRealtimeLLMService()
    service._boson_pending_response_client_event_ids.add("stale")
    service._boson_active_response_ids.add("resp_stale")

    await service._dispatch_boson_server_event(
        make_error_event("invalid_request_error", "No active response to cancel.", code="response_not_active")
    )

    assert service.errors == []
    assert service._boson_pending_response_client_event_ids == set()
    assert service._boson_active_response_ids == set()


@pytest.mark.asyncio
async def test_nonfatal_boson_error_keeps_receive_loop_alive():
    service = CapturingBosonRealtimeLLMService()

    should_continue = await service._dispatch_boson_server_event(
        make_error_event("voice_output_task_ongoing", "Voice output task is ongoing. Skipping.")
    )

    assert should_continue is True
    assert service.errors == []


@pytest.mark.asyncio
async def test_conversation_item_not_found_fails_pending_retrieve_without_stopping_receive_loop():
    service = CapturingBosonRealtimeLLMService()
    future = asyncio.get_running_loop().create_future()
    service._retrieve_conversation_item_futures["missing_item"] = [future]

    should_continue = await service._dispatch_boson_server_event(
        make_error_event("conversation_item_not_found", "Conversation item not found: missing_item")
    )

    assert should_continue is True
    with pytest.raises(Exception, match="missing_item"):
        await future


@pytest.mark.asyncio
async def test_conversation_item_not_found_without_pending_retrieve_is_nonfatal():
    service = CapturingBosonRealtimeLLMService()

    should_continue = await service._dispatch_boson_server_event(
        make_error_event("conversation_item_not_found", "Conversation item not found: missing_item")
    )

    assert should_continue is True
    assert service.errors == []


@pytest.mark.asyncio
async def test_unknown_error_event_pushes_an_error_and_keeps_the_receive_loop():
    service = CapturingBosonRealtimeLLMService()

    should_continue = await service._dispatch_boson_server_event(
        make_error_event("invalid_request_error", "Bad request.", code="invalid_value")
    )

    assert should_continue is True
    assert len(service.errors) == 1
    assert "Bad request" in service.errors[0]


@pytest.mark.asyncio
async def test_session_terminated_error_stops_receive_loop():
    service = CapturingBosonRealtimeLLMService()

    should_continue = await service._dispatch_boson_server_event(
        make_error_event(
            "invalid_request_error",
            "Session terminated due to Error while handling session update: bad max_output_tokens",
            code="400",
        )
    )

    assert should_continue is False
    assert len(service.errors) == 1


@pytest.mark.asyncio
async def test_messages_append_cancels_after_stale_cancelled_response_done():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._create_response()
    await service._cancel_active_response()
    await service._create_response()
    await service._handle_evt_response_done(make_response_done(status="cancelled"))

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "interrupt again"}], run_llm=True)
    )

    assert [event["type"] for event in service.sent[-3:]] == [
        "response.cancel",
        "conversation.item.create",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_stale_cancelled_response_done_does_not_end_new_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_a", service.sent[-1]["event_id"]))
    await service._cancel_active_response()
    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_b", service.sent[-1]["event_id"]))

    await service._handle_evt_response_done(make_response_done("resp_a", status="cancelled"))

    assert service._boson_active_response_ids == {"resp_b"}
    assert service._boson_response_start_frame_active is True
    assert sum(isinstance(frame, LLMFullResponseStartFrame) for frame in service.pushed) == 2
    assert sum(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed) == 1


@pytest.mark.asyncio
async def test_cancelled_response_created_after_cancel_filters_late_deltas():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._create_response()
    response_create = service.sent[-1]
    await service._cancel_active_response()
    service._handle_evt_response_created(make_response_created("resp_cancelled", response_create["event_id"]))
    pushed_count = len(service.pushed)

    await service._handle_evt_text_delta(SimpleNamespace(response_id="resp_cancelled", delta="old text"))
    await service._handle_evt_audio_transcript_delta(
        SimpleNamespace(response_id="resp_cancelled", delta="old transcript")
    )
    await service._handle_evt_audio_delta(
        SimpleNamespace(
            response_id="resp_cancelled",
            item_id="item_cancelled",
            content_index=0,
            output_index=0,
            delta="AA==",
        )
    )

    assert service._boson_active_response_ids == set()
    assert "resp_cancelled" in service._boson_cancelled_response_ids
    assert len(service.pushed) == pushed_count


@pytest.mark.asyncio
async def test_interruption_tracks_cancelled_response_and_filters_late_events():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False

    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_a", service.sent[-1]["event_id"]))

    await service._handle_interruption()

    assert service.sent[-1]["type"] == "response.cancel"
    assert service._boson_active_response_ids == set()
    assert service._boson_cancelled_response_ids == {"resp_a"}
    assert service._boson_response_start_frame_active is False
    assert sum(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed) == 1

    pushed_count = len(service.pushed)
    await service._handle_evt_text_delta(SimpleNamespace(response_id="resp_a", delta="old text"))
    await service._handle_evt_response_done(make_response_done("resp_a", status="cancelled"))

    assert len(service.pushed) == pushed_count
    assert service._boson_cancelled_response_ids == set()
    assert sum(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed) == 1


@pytest.mark.asyncio
async def test_server_vad_speech_started_keeps_response_active_until_server_done():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    broadcasted = []

    async def broadcast_frame(frame_cls):
        broadcasted.append(frame_cls)

    async def broadcast_interruption():
        broadcasted.append(InterruptionFrame)

    service.broadcast_frame = broadcast_frame
    service.broadcast_interruption = broadcast_interruption

    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_a", service.sent[-1]["event_id"]))

    await service._handle_evt_speech_started(SimpleNamespace())

    assert [event["type"] for event in service.sent] == ["response.create"]
    assert service._boson_active_response_ids == {"resp_a"}
    assert service._boson_cancelled_response_ids == set()
    assert service._boson_response_start_frame_active is True
    assert not any(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed)
    assert broadcasted == [UserStartedSpeakingFrame, InterruptionFrame]

    await service._handle_evt_text_delta(SimpleNamespace(response_id="resp_a", delta="still valid"))

    assert any(isinstance(frame, LLMTextFrame) and frame.text == "still valid" for frame in service.pushed)


_SPOKEN_REPLY_FRAMES = ["LLMFullResponseStartFrame", "TTSStartedFrame", "TTSStoppedFrame", "LLMFullResponseEndFrame"]


def reply_bracket_frames(service):
    bracket = (LLMFullResponseStartFrame, TTSStartedFrame, TTSStoppedFrame, LLMFullResponseEndFrame)
    return [type(frame).__name__ for frame in service.pushed if isinstance(frame, bracket)]


async def start_spoken_reply(service, response_id: str):
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    await service._create_response()
    service._handle_evt_response_created(make_response_created(response_id, service.sent[-1]["event_id"]))
    await service._handle_evt_audio_delta(
        SimpleNamespace(response_id=response_id, item_id=f"item_{response_id}", content_index=0, delta="AAAA")
    )


@pytest.mark.asyncio
async def test_interruption_stops_reply_audio_with_tts_stopped_frame():
    service = CapturingBosonRealtimeLLMService()
    await start_spoken_reply(service, "resp_a")

    await service._handle_interruption()
    # The cancelled reply's late response.done is stale and must not close it again.
    await service._handle_evt_response_done(make_response_done("resp_a", status="cancelled"))
    await start_spoken_reply(service, "resp_b")
    await service._handle_evt_response_done(make_response_done("resp_b"))

    assert reply_bracket_frames(service) == _SPOKEN_REPLY_FRAMES * 2


@pytest.mark.asyncio
async def test_server_vad_barge_in_stops_reply_audio_when_boson_cancels_it():
    service = CapturingBosonRealtimeLLMService()

    async def broadcast(*_args):
        return None

    service.broadcast_frame = broadcast
    service.broadcast_interruption = broadcast
    await start_spoken_reply(service, "resp_a")

    await service._handle_evt_speech_started(SimpleNamespace())
    await service._handle_evt_response_done(make_response_done("resp_a", status="cancelled"))

    assert reply_bracket_frames(service) == _SPOKEN_REPLY_FRAMES


@pytest.mark.asyncio
async def test_completed_spoken_reply_ends_with_one_tts_stopped_frame():
    service = CapturingBosonRealtimeLLMService()
    await start_spoken_reply(service, "resp_a")
    await service._handle_evt_response_done(make_response_done("resp_a"))

    # A later reply with no audio must not get a TTSStoppedFrame left over from this one.
    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_b", service.sent[-1]["event_id"]))
    await service._handle_evt_response_done(make_response_done("resp_b"))

    assert reply_bracket_frames(service) == [
        *_SPOKEN_REPLY_FRAMES,
        "LLMFullResponseStartFrame",
        "LLMFullResponseEndFrame",
    ]


@pytest.mark.asyncio
async def test_barge_in_stops_reply_audio_that_started_before_any_response_start_frame():
    # A server-started reply whose audio arrives before its assistant item: no start frame is open.
    service = CapturingBosonRealtimeLLMService()

    async def broadcast(*_args):
        return None

    service.broadcast_frame = broadcast
    service.broadcast_interruption = broadcast
    service._handle_evt_response_created(make_response_created("resp_server", None))
    await service._handle_evt_audio_delta(
        SimpleNamespace(response_id="resp_server", item_id="item_server", content_index=0, delta="AAAA")
    )

    await service._handle_evt_speech_started(SimpleNamespace())
    await service._handle_evt_response_done(make_response_done("resp_server", status="cancelled"))

    assert [name for name in reply_bracket_frames(service) if name.startswith("TTS")] == [
        "TTSStartedFrame",
        "TTSStoppedFrame",
    ]
    assert service._boson_tts_started is False


@pytest.mark.asyncio
async def test_response_done_without_active_response_does_not_push_unpaired_end_frame():
    service = CapturingBosonRealtimeLLMService()

    await service._handle_evt_response_done(make_response_done("resp_empty"))

    assert not any(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed)


@pytest.mark.asyncio
async def test_cancel_without_done_does_not_leak_active_response_state():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._create_response()
    await service._cancel_active_response()
    await service._create_response()
    service._handle_evt_response_created(make_response_created("resp_b", service.sent[-1]["event_id"]))
    await service._handle_evt_response_done(make_response_done("resp_b"))

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "next"}], run_llm=True)
    )

    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_messages_append_waits_for_initial_context_before_creating_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    tool = FunctionSchema(
        name="get_weather",
        description="Get weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )
    context = LLMContext([], [tool])

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "weather"}], run_llm=True)
    )

    assert service._context is None
    assert service.sent == []

    await service._handle_context(context, FrameDirection.DOWNSTREAM)

    assert service._context is context
    assert service._context.get_messages()[-1] == {"role": "user", "content": "weather"}
    assert [event["type"] for event in service.sent[-3:]] == [
        "conversation.item.create",
        "session.update",
        "response.create",
    ]
    assert service.sent[-2]["session"]["tools"][0]["name"] == "get_weather"


@pytest.mark.asyncio
async def test_pending_messages_append_without_run_llm_syncs_context_without_creating_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "prefill only"}], run_llm=False)
    )
    await service._handle_context(LLMContext([]), FrameDirection.DOWNSTREAM)

    assert service._context.get_messages()[-1] == {"role": "user", "content": "prefill only"}
    assert [event["type"] for event in service.sent] == [
        "conversation.item.create",
        "session.update",
    ]
    assert service.sent[0]["item"]["content"][0]["text"] == "prefill only"

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "now run"}], run_llm=True)
    )

    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]
    assert service.sent[-2]["item"]["content"][0]["text"] == "now run"


@pytest.mark.asyncio
async def test_initial_context_with_direct_function_advertises_tool():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True

    async def get_weather(params, location: str = "San Francisco") -> None:
        """Get weather.

        Args:
            location: City or place name.
        """

    await service._handle_context(LLMContext([], [get_weather]), FrameDirection.DOWNSTREAM)

    assert service.sent[-2]["type"] == "session.update"
    assert service.sent[-2]["session"]["tools"][0]["name"] == "get_weather"
    assert service.sent[-1]["type"] == "response.create"


@pytest.mark.asyncio
async def test_messages_append_does_not_send_unsupported_skip_tts_override():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service.process_frame(LLMConfigureOutputFrame(skip_tts=True), FrameDirection.DOWNSTREAM)
    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "text only"}], run_llm=True)
    )

    assert service.sent[-1]["type"] == "response.create"
    assert "modalities" not in service.sent[-1]["response"]
    assert "output_modalities" not in service.sent[-1]["response"]


@pytest.mark.asyncio
async def test_completed_function_call_output_creates_follow_up_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext(
        [
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
        ]
    )

    await service._handle_context(
        LLMContext(
            [
                *service._context.get_messages(),
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20 degrees."},
            ]
        ),
        FrameDirection.UPSTREAM,
    )

    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]
    assert service.sent[-2]["item"]["type"] == "function_call_output"
    assert service.sent[-2]["item"]["call_id"] == "call_1"
    assert service.sent[-2]["item"]["output"] == "Sunny, 20 degrees."


@pytest.mark.asyncio
@pytest.mark.skipif(
    not HANDLE_CONTEXT_TAKES_DIRECTION,
    reason="before pipecat-ai 1.13, Pipecat replies to any context with a new result",
)
async def test_downstream_context_sends_function_call_output_without_creating_response():
    # Pipecat asks for a reply by sending the context upstream; a downstream context only syncs it.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext(
        [
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
        ]
    )

    await service._handle_context(
        LLMContext(
            [
                *service._context.get_messages(),
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20 degrees."},
            ]
        ),
        FrameDirection.DOWNSTREAM,
    )

    assert [event["type"] for event in service.sent] == ["conversation.item.create"]
    assert service.sent[0]["item"]["type"] == "function_call_output"
    assert service.sent[0]["item"]["call_id"] == "call_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_created", [False, True])
async def test_started_response_takes_in_function_call_output(cancel_before_created):
    # Any response that starts, even one already cancelled, sees the tool result, so it is no longer awaiting a reply.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext(
        [
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
        ]
    )
    context = LLMContext(
        [
            *service._context.get_messages(),
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20 degrees."},
        ]
    )

    await service._handle_context(context, FrameDirection.UPSTREAM)
    response_create = service.sent[-1]
    assert response_create["type"] == "response.create"
    if cancel_before_created:
        await service._cancel_active_response()
    service._handle_evt_response_created(make_response_created("resp_1", response_create["event_id"]))
    await service._handle_evt_response_done(
        make_response_done("resp_1", status="cancelled" if cancel_before_created else "completed")
    )
    sent_count = len(service.sent)

    # The assistant aggregator pushes the context upstream again, with nothing new in it.
    await service._handle_context(LLMContext(list(context.get_messages())), FrameDirection.UPSTREAM)

    assert service.sent[sent_count:] == []


@pytest.mark.asyncio
async def test_function_call_output_waits_until_session_created_to_create_response():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = False
    service._llm_needs_conversation_setup = False
    service._context = LLMContext(
        [
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
        ]
    )

    await service._handle_context(
        LLMContext(
            [
                *service._context.get_messages(),
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20 degrees."},
            ]
        ),
        FrameDirection.UPSTREAM,
    )

    assert service.sent[-1]["type"] == "conversation.item.create"
    assert service.sent[-1]["item"]["type"] == "function_call_output"
    assert service._run_llm_when_api_session_ready is True
    assert not any(event["type"] == "response.create" for event in service.sent)

    await service._handle_evt_session_created(SimpleNamespace())

    assert service.sent[-1]["type"] == "response.create"


@pytest.mark.asyncio
async def test_pending_messages_append_does_not_send_unsupported_skip_tts_override():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True

    await service.process_frame(LLMConfigureOutputFrame(skip_tts=True), FrameDirection.DOWNSTREAM)
    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "text only"}], run_llm=True)
    )
    await service.process_frame(LLMConfigureOutputFrame(skip_tts=False), FrameDirection.DOWNSTREAM)
    await service._handle_context(LLMContext([]), FrameDirection.DOWNSTREAM)

    assert service.sent[-1]["type"] == "response.create"
    assert "modalities" not in service.sent[-1]["response"]
    assert "output_modalities" not in service.sent[-1]["response"]


# pipecat-ai 1.17's user aggregator passes an LLMMessagesAppendFrame on instead of consuming it.
before_pipecat_117 = pytest.mark.skipif(
    USER_AGGREGATOR_FORWARDS_APPENDS, reason="pipecat-ai 1.17 passes appends on to the service itself"
)
from_pipecat_117 = pytest.mark.skipif(
    not USER_AGGREGATOR_FORWARDS_APPENDS, reason="before pipecat-ai 1.17 the user aggregator consumes appends"
)


@pytest.mark.asyncio
async def test_messages_append_frame_reaches_boson():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    frame = LLMMessagesAppendFrame(messages=[{"role": "user", "content": "hello"}], run_llm=True)
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    # From 1.17 the assistant aggregator adds it to the context, so the service passes it on.
    assert (frame in service.pushed) is USER_AGGREGATOR_FORWARDS_APPENDS
    assert len(service._context.get_messages()) == (0 if USER_AGGREGATOR_FORWARDS_APPENDS else 1)
    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_send_client_event_treats_normal_websocket_close_as_disconnect():
    service = CapturingErrorBosonRealtimeLLMService()
    service._websocket = ClosingOKWebSocket()
    service._api_session_ready = True

    await service.send_client_event({"type": "input_audio_buffer.commit"})

    assert service.errors == []
    assert service._websocket is None
    assert service._api_session_ready is False
    assert service.metrics_stopped is True


@pytest.mark.asyncio
async def test_send_client_event_terminal_session_close_suppresses_error():
    service = CapturingErrorBosonRealtimeLLMService()
    service._websocket = ClosingErrorWebSocket()
    service._api_session_ready = True
    service._boson_terminal_session_event_type = "session.idle_timeout"

    await service.send_client_event({"type": "input_audio_buffer.commit"})

    assert service.errors == []
    assert service._websocket is None
    assert service._api_session_ready is False
    assert service.metrics_stopped is True


@pytest.mark.asyncio
async def test_mark_websocket_disconnected_closes_existing_websocket():
    service = CapturingErrorBosonRealtimeLLMService()
    websocket = FakeWebSocket()
    service._websocket = websocket
    service._api_session_ready = True

    await service._mark_websocket_disconnected()

    assert websocket.closed is True
    assert service._websocket is None


@pytest.mark.asyncio
async def test_receive_task_end_marks_websocket_disconnected():
    service = CapturingErrorBosonRealtimeLLMService()
    service._websocket = ExhaustedWebSocket()
    service._api_session_ready = True

    await service._receive_task_handler()

    assert service.errors == []
    assert service._websocket is None
    assert service._api_session_ready is False
    assert service.metrics_stopped is True


@pytest.mark.asyncio
async def test_receive_task_disconnect_closes_active_response_frames():
    service = CapturingBosonRealtimeLLMService()
    service._websocket = ExhaustedWebSocket()
    service._api_session_ready = True
    service._boson_response_start_frame_active = True
    service._current_assistant_response = SimpleNamespace(id="assistant_item")

    await service._receive_task_handler()

    assert any(isinstance(frame, LLMFullResponseEndFrame) for frame in service.pushed)
    assert service._current_assistant_response is None
    assert service._current_audio_response is None
    assert service._boson_response_start_frame_active is False


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event_type", ["session.idle_timeout", "session.max_duration_reached"])
async def test_receive_task_terminal_session_events_suppress_unexpected_close_error(terminal_event_type: str):
    service = CapturingErrorBosonRealtimeLLMService()
    service._websocket = TerminalThenClosedWebSocket(terminal_event_type)
    service._api_session_ready = True

    await service._receive_task_handler()

    assert service.errors == []
    assert service._boson_terminal_session_event_type == terminal_event_type
    assert service._websocket is None
    assert service._api_session_ready is False
    assert service.metrics_stopped is True


@pytest.mark.asyncio
@pytest.mark.parametrize("close_code", [1000, 1001])
async def test_receive_task_logs_a_normal_close_from_a_real_websocket(monkeypatch, close_code: int):
    # A real socket: websockets ends the iteration on a normal close instead of raising.
    async def close_session(websocket):
        await websocket.close(code=close_code)

    service = CapturingErrorBosonRealtimeLLMService()
    infos = []
    monkeypatch.setattr(realtime_llm.logger, "info", infos.append)

    async with websocket_serve(close_session, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service._websocket = await websocket_connect(f"ws://127.0.0.1:{port}")
        await service._receive_task_handler()

    assert infos == ["Boson realtime API websocket closed normally"]
    assert service.errors == []
    assert service._websocket is None


@pytest.mark.asyncio
async def test_receive_task_does_not_log_a_close_it_started(monkeypatch):
    service = CapturingErrorBosonRealtimeLLMService()
    service._websocket = ExhaustedWebSocket()
    service._disconnecting = True
    infos = []
    monkeypatch.setattr(realtime_llm.logger, "info", infos.append)

    await service._receive_task_handler()

    assert infos == []
    assert service.errors == []


# Error events copied from Boson's server: it keeps the session after each of these.
# (error, ErrorFrames expected): a failed response (upstream, rate limit, context length)
# is reported by the failed response.done that follows, so its error only logs a warning.
_ERRORS_BOSON_RECOVERS_FROM = {
    "rejected client event": (
        {"type": "", "code": "400", "message": "Error while processing client event: not a whole number of frames"},
        1,
    ),
    "rejected session update": (
        {
            "type": "invalid_request_error",
            "code": "400",
            "message": "turn_detection cannot be changed after session start",
        },
        1,
    ),
    "unknown event type": ({"type": "", "code": "400", "message": "Unknown event type: x"}, 1),
    "commit too short": (
        {
            "type": "invalid_request_error",
            "code": "input_audio_buffer_commit_empty",
            "message": "Error committing input audio buffer: buffer too small.",
        },
        1,
    ),
    "upstream failure": (
        {
            "type": "server_error",
            "code": "upstream_error",
            "message": "The response failed because an upstream service call did not complete.",
        },
        0,
    ),
    "rate limit": (
        {
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
            "message": "The response failed because the API key exceeded its rate limit for this model.",
        },
        0,
    ),
    "context length": (
        {
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
            "message": "The conversation is too long for the model (140000 tokens; the limit is 128000) and "
            "truncation is disabled. Delete items or enable truncation.",
        },
        0,
    ),
    "no user input": ({"type": "", "code": "400", "message": "No user input"}, 0),
    "speech in progress": (
        {
            "type": "invalid_request_error",
            "code": "user_speech_in_progress",
            "message": "The user is still speaking. Their audio will be added to the conversation, "
            "and the next response will include it.",
        },
        0,
    ),
    "cancel names another response": (
        {
            "type": "invalid_request_error",
            "code": "response_id_mismatch",
            "message": "Active response id is resp_b, got resp_a.",
        },
        0,
    ),
    "unknown previous item": (
        {"type": "invalid_previous_item_id", "message": "previous_item_id 'item_a' not found in conversation"},
        0,
    ),
}

# Boson ends the session after these, then closes the websocket.
_ERRORS_BOSON_ENDS_THE_SESSION_ON = {
    "session terminated": {
        "type": "invalid_request_error",
        "code": "400",
        "message": "Session terminated due to Error while handling session update: bad max_output_tokens",
    },
    "billing refused": {
        "type": "insufficient_quota",
        "code": "monthly_cap_reached",
        "message": "The BosonAI API refused service for billing reasons. Please check your billing status at Boson.ai.",
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "error_frames"), _ERRORS_BOSON_RECOVERS_FROM.values(), ids=_ERRORS_BOSON_RECOVERS_FROM.keys()
)
async def test_receive_task_keeps_reading_after_an_error_boson_recovers_from(error: dict, error_frames: int):
    service = CapturingErrorBosonRealtimeLLMService()
    websocket = ScriptedWebSocket({"type": "error", "error": error}, {"type": "session.updated"})
    service._websocket = websocket
    service._api_session_ready = True

    await service._receive_task_handler()

    assert websocket.reads == 2
    assert len(service.errors) == error_frames


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", _ERRORS_BOSON_ENDS_THE_SESSION_ON.values(), ids=_ERRORS_BOSON_ENDS_THE_SESSION_ON.keys()
)
async def test_receive_task_stops_after_an_error_boson_ends_the_session_on(error: dict):
    service = CapturingErrorBosonRealtimeLLMService()
    websocket = ScriptedWebSocket({"type": "error", "error": error}, {"type": "session.updated"})
    service._websocket = websocket
    service._api_session_ready = True

    await service._receive_task_handler()

    assert websocket.reads == 1
    assert len(service.errors) == 1
    assert websocket.closed is True


@pytest.mark.asyncio
async def test_receive_task_reports_a_failed_response_once_and_keeps_reading():
    service = CapturingErrorBosonRealtimeLLMService()
    message = "The response failed because an upstream service call did not complete."
    websocket = ScriptedWebSocket(
        {"type": "error", "error": {"type": "server_error", "code": "upstream_error", "message": message}},
        {
            "type": "response.done",
            "response": {
                "id": "resp_failed",
                "status": "failed",
                "status_details": {"error": {"code": "upstream_error", "message": message}},
                "output": [],
            },
        },
        {"type": "session.updated"},
    )
    service._websocket = websocket
    service._api_session_ready = True

    await service._receive_task_handler()

    assert websocket.reads == 3
    assert service.errors == [message]


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event_type", ["session.idle_timeout", "session.max_duration_reached"])
async def test_terminal_session_event_notifies_application_handler(terminal_event_type: str):
    service = CapturingBosonRealtimeLLMService()
    calls = []

    async def capture(event_name, *args):
        calls.append((event_name, args))

    service._call_event_handler = capture

    should_continue = await service._dispatch_boson_server_event({"type": terminal_event_type})

    assert should_continue is True
    assert service._boson_terminal_session_event_type == terminal_event_type
    assert calls[0][0] == "on_session_terminated"
    assert calls[0][1][0] == terminal_event_type


@pytest.mark.asyncio
async def test_idle_timeout_reply_is_saved_and_reported_to_the_application():
    # With idle_timeout_ms, Boson answers a quiet caller itself: timeout_triggered, an empty user item, then a reply.
    service = PipelineBosonService(turn_detection={"type": "server_vad", "idle_timeout_ms": 5000})
    context = LLMContext()
    triggered, metrics = [], []

    @service.event_handler("on_idle_timeout")
    async def on_idle_timeout(service, item_id):
        triggered.append(item_id)

    async def start_ttfb_metrics(*args, **kwargs):
        metrics.append("ttfb")

    async def start_processing_metrics(*args, **kwargs):
        metrics.append("processing")

    service.start_ttfb_metrics = start_ttfb_metrics
    service.start_processing_metrics = start_processing_metrics

    empty_item = {"id": "item_idle", "type": "message", "role": "user", "content": []}
    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_greeting")
        sent = len(service.sent)
        metrics.clear()
        for event in [
            {
                "type": "input_audio_buffer.timeout_triggered",
                "item_id": "item_idle",
                "audio_start_ms": 0,
                "audio_end_ms": 0,
            },
            {"type": "input_audio_buffer.committed", "item_id": "item_idle", "previous_item_id": None},
            {"type": "conversation.item.added", "item": empty_item},
            {"type": "conversation.item.done", "item": empty_item},
            {"type": "response.created", "response": {"id": "resp_idle"}},
            {"type": "conversation.item.added", "item": {"id": "item_reply", "type": "message", "role": "assistant"}},
            {
                "type": "response.output_audio.delta",
                "response_id": "resp_idle",
                "item_id": "item_reply",
                "content_index": 0,
                "delta": "AAAA",
            },
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": "resp_idle",
                "item_id": "item_reply",
                "delta": "Are you still there?",
            },
            {"type": "response.done", "response": {"id": "resp_idle", "status": "completed", "output": []}},
        ]:
            await service._dispatch_boson_server_event(event)
        await wait_until(lambda: triggered and context.get_messages())

    assert service.sent[0]["session"]["audio"]["input"]["turn_detection"]["idle_timeout_ms"] == 5000
    assert triggered == ["item_idle"]
    assert metrics == ["ttfb", "processing"]  # As after speech_stopped: nothing else times the server's reply.
    assert [(message["role"], message["content"]) for message in context.get_messages()] == [
        ("assistant", "Are you still there?")
    ]
    assert service.sent[sent:] == []


def test_should_end_call_is_gone():
    # Boson's server no longer sends should_end_call (voice-chat#904), so a handler for it could never run.
    service = CapturingBosonRealtimeLLMService()

    assert "on_should_end_call" not in service._event_handlers
    assert "should_end_call" not in realtime_llm._BOSON_SERVER_EVENT_HANDLERS


@pytest.mark.asyncio
async def test_session_created_event_notifies_application_handler():
    service = CapturingBosonRealtimeLLMService()
    received_session_ids = []

    @service.event_handler("on_session_created")
    async def capture(service, event):
        received_session_ids.append(event.session.id)

    should_continue = await service._dispatch_boson_server_event(
        {
            "type": "session.created",
            "session": {"id": "24198f53"},
        }
    )

    assert should_continue is True
    assert received_session_ids == ["24198f53"]


@pytest.mark.asyncio
async def test_reply_transcript_is_reported_as_spoken_text():
    service = CapturingBosonRealtimeLLMService()

    await service._push_output_transcript_text_frames("The capital is Rome.")

    llm_text, announced, spoken = service.pushed
    # bot-llm-text for RTVI, kept out of the context (the TTS text goes there).
    assert type(llm_text) is LLMTextFrame
    assert llm_text.append_to_context is False
    # RTVI 2 "new": opens the assistant message in the playground.
    assert type(announced) is AggregatedTextFrame
    assert announced.will_be_spoken is True
    assert announced.append_to_context is False
    # RTVI 2 "completed": the text the caller heard, added to the context.
    assert type(spoken) is TTSTextFrame
    assert spoken.will_be_spoken is True
    assert spoken.append_to_context is not False
    assert announced.text == spoken.text == "The capital is Rome."


def session_with_turn_detection(turn_detection, **input_fields):
    return events.SessionProperties(
        audio=events.AudioConfiguration(input=events.AudioInput(turn_detection=turn_detection, **input_fields))
    )


def test_merge_model_overlays_only_the_fields_an_update_set():
    current = events.SessionProperties(
        tool_choice="none",
        audio=events.AudioConfiguration(
            input=events.AudioInput(
                transcription=events.InputAudioTranscription(model="asr-v1"),
                turn_detection=events.TurnDetection(threshold=0.6, silence_duration_ms=900),
            )
        ),
    )

    merged = settings_translation.merge_model(
        current, session_with_turn_detection(events.TurnDetection(threshold=0.7))
    )

    assert merged.tool_choice == "none"
    assert merged.audio.input.transcription.model == "asr-v1"
    assert merged.audio.input.turn_detection.threshold == 0.7
    assert merged.audio.input.turn_detection.silence_duration_ms == 900
    # The stored copy is left as it was.
    assert current.audio.input.turn_detection.threshold == 0.6


@pytest.mark.parametrize("replacement", [events.SemanticTurnDetection(), False])
def test_merge_model_replaces_a_value_of_a_different_type(replacement):
    current = session_with_turn_detection(events.TurnDetection(threshold=0.6, silence_duration_ms=900))

    merged = settings_translation.merge_model(current, session_with_turn_detection(replacement))

    assert merged.audio.input.turn_detection == replacement


def test_merge_model_clears_a_field_set_to_none():
    current = session_with_turn_detection(
        events.TurnDetection(threshold=0.6), transcription=events.InputAudioTranscription(model="asr-v1")
    )
    update = events.SessionProperties(audio=events.AudioConfiguration(input=events.AudioInput(transcription=None)))

    merged = settings_translation.merge_model(current, update)

    assert merged.audio.input.transcription is None
    assert merged.audio.input.turn_detection.threshold == 0.6


def test_merge_model_replaces_tools_and_keeps_the_objects_as_given():
    old_tools = ToolsSchema(standard_tools=[FunctionSchema("a", "a", {}, [])])
    new_tools = ToolsSchema(standard_tools=[FunctionSchema("b", "b", {}, [])])

    merged = settings_translation.merge_model(
        events.SessionProperties(tools=old_tools), events.SessionProperties(tools=new_tools)
    )

    assert merged.tools is new_tools


@pytest.mark.asyncio
async def test_unrelated_settings_update_keeps_pipecats_stored_session_properties():
    tools = ToolsSchema(standard_tools=[FunctionSchema("weather", "weather", {}, [])])
    service = CapturingBosonRealtimeLLMService(
        tools=tools, output_modalities=["text"], input_audio_transcription={"model": "asr-v1"}
    )

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tool_choice="none")))

    stored = service._settings.session_properties
    assert stored.tool_choice == "none"
    assert stored.tools is tools
    assert stored.output_modalities == ["text"]
    assert stored.audio.input.transcription.model == "asr-v1"
    # Pipecat's own readers see the stored copy, not just Boson's.
    assert service._is_modality_enabled("audio") is False


@pytest.mark.asyncio
async def test_settings_update_leaves_the_callers_delta_unchanged():
    service = CapturingBosonRealtimeLLMService()
    session_properties = events.SessionProperties(tool_choice="none")
    delta = service.Settings(session_properties=session_properties)

    await service._update_settings(delta)

    # Pipecat forwards the frame carrying this delta to other services.
    assert delta.session_properties is session_properties
    assert session_properties.model_fields_set == {"tool_choice"}


@pytest.mark.asyncio
async def test_max_tokens_update_wins_over_an_earlier_max_output_tokens_update():
    service = CapturingBosonRealtimeLLMService()

    await service._update_settings(
        service.Settings(session_properties=events.SessionProperties(max_output_tokens=4096))
    )
    await service._update_settings(service.Settings(max_tokens=100))

    assert service.sent[-1]["session"]["max_output_tokens"] == 100


def make_turn_detection_delta(service, turn_detection):
    return service.Settings(
        session_properties=events.SessionProperties(
            audio=events.AudioConfiguration(input=events.AudioInput(turn_detection=turn_detection))
        )
    )


def sent_turn_detection(service):
    return service.sent[-1]["session"]["audio"]["input"]["turn_detection"]


@pytest.mark.asyncio
async def test_default_turn_detection_survives_an_unrelated_settings_update():
    service = CapturingBosonRealtimeLLMService()
    await service._send_session_update()
    before = sent_turn_detection(service)

    await service._update_settings(service.Settings(system_instruction="new prompt"))

    # Pipecat's TurnDetection model has no create_response/interrupt_response, so a
    # round trip through it used to drop them from every later session.update.
    assert sent_turn_detection(service) == before
    assert before["create_response"] is True
    assert before["interrupt_response"] is True


@pytest.mark.asyncio
async def test_boson_only_turn_detection_fields_survive_an_unrelated_settings_update():
    service = CapturingBosonRealtimeLLMService(
        turn_detection={"type": "server_vad", "threshold": 0.6, "min_speech_duration": 0.2}
    )

    await service._update_settings(service.Settings(system_instruction="new prompt"))

    assert sent_turn_detection(service) == {
        "type": "server_vad",
        "threshold": 0.6,
        "min_speech_duration": 0.2,
    }


@pytest.mark.asyncio
async def test_turn_detection_update_applies_changes_and_keeps_boson_only_fields():
    service = CapturingBosonRealtimeLLMService(
        turn_detection={"type": "server_vad", "threshold": 0.6, "min_speech_duration": 0.2}
    )

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    turn_detection = sent_turn_detection(service)
    assert turn_detection["threshold"] == 0.7
    assert turn_detection["min_speech_duration"] == 0.2


@pytest.mark.asyncio
async def test_turn_detection_can_still_be_disabled_at_runtime():
    service = CapturingBosonRealtimeLLMService()

    await service._update_settings(make_turn_detection_delta(service, False))

    assert sent_turn_detection(service) is None
    # The wire payload and Pipecat's own copy have to agree: None disables server VAD
    # on the wire, while the base class reads False to drive local turn handling.
    assert service._is_turn_detection_disabled() is True


@pytest.mark.asyncio
async def test_switching_vad_type_replaces_rather_than_merges():
    service = CapturingBosonRealtimeLLMService(
        turn_detection={"type": "server_vad", "threshold": 0.6, "min_speech_duration": 0.2}
    )

    await service._update_settings(make_turn_detection_delta(service, events.SemanticTurnDetection()))

    # server_vad fields must not leak into a semantic_vad payload
    assert sent_turn_detection(service) == {"type": "semantic_vad"}


@pytest.mark.asyncio
async def test_turn_detection_update_without_a_type_keeps_the_configured_type():
    service = CapturingBosonRealtimeLLMService(
        turn_detection={"type": "server_vad", "threshold": 0.6, "min_speech_duration": 0.2}
    )

    # Pipecat's TurnDetection.type is optional, so the type has to come from the model
    # class rather than the dumped fields, or an update would erase it.
    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(type=None, threshold=0.7)))

    turn_detection = sent_turn_detection(service)
    assert turn_detection["type"] == "server_vad"
    assert turn_detection["threshold"] == 0.7
    assert turn_detection["min_speech_duration"] == 0.2


def test_constructor_rejects_an_eagerness_boson_cannot_accept():
    with pytest.raises(ValueError, match="eagerness"):
        CapturingBosonRealtimeLLMService(turn_detection={"type": "semantic_vad", "eagerness": "high"})


@pytest.mark.asyncio
async def test_runtime_eagerness_is_dropped_instead_of_killing_the_session():
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "semantic_vad"})

    await service._update_settings(make_turn_detection_delta(service, events.SemanticTurnDetection(eagerness="high")))

    # Raising mid-call would break a live session, so the value is dropped instead.
    assert sent_turn_detection(service) == {"type": "semantic_vad"}


@pytest.mark.asyncio
async def test_manual_turn_mode_survives_an_unrelated_settings_update():
    service = CapturingBosonRealtimeLLMService(turn_detection=False)

    assert service._is_turn_detection_disabled() is True

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tool_choice="none")))

    # The delta replaced Pipecat's copy of the session properties, which no longer
    # says False, but Boson still has server VAD off — so the application has to keep
    # driving turns or the session stops responding altogether.
    assert sent_turn_detection(service) is None
    assert service._is_turn_detection_disabled() is True


def _manual_turn_service():
    service = CapturingBosonRealtimeLLMService(turn_detection=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([{"role": "assistant", "content": "Hi there."}])
    return service


@pytest.mark.asyncio
async def test_manual_turn_reply_interrupted_before_it_starts_is_cancelled_and_dropped():
    # Pipecat asked for the reply with a bare response.create that nothing tracked, so an interruption before
    # response.created cancelled nothing, and the reply played over the caller's next turn.
    service = _manual_turn_service()

    await service._handle_user_stopped_speaking(UserStoppedSpeakingFrame())
    metadata = (service.sent[-1].get("response") or {}).get("metadata")
    await service._handle_interruption()
    await service._dispatch_boson_server_event(
        {"type": "response.created", "response": {"id": "resp_1", "metadata": metadata}}
    )
    await service._dispatch_boson_server_event(
        {
            "type": "response.output_audio.delta",
            "response_id": "resp_1",
            "item_id": "item_reply",
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(b"\x01\x02" * 2400).decode(),
        }
    )

    assert sent_types(service) == [
        "input_audio_buffer.commit",
        "response.create",
        "input_audio_buffer.clear",
        "response.cancel",
    ]
    assert not any(isinstance(frame, TTSAudioRawFrame) for frame in service.pushed)


def test_manual_turn_override_still_replaces_pipecats_method():
    # Pipecat calls this private method for UserStoppedSpeakingFrame; if it were renamed, the override would stop
    # running without failing the tests above, which call it directly.
    assert "_handle_user_stopped_speaking" in vars(realtime_llm.OpenAIRealtimeLLMService)
    assert "_handle_user_stopped_speaking" in vars(BosonRealtimeLLMService)


@pytest.mark.asyncio
async def test_user_stopped_speaking_sends_nothing_with_server_vad():
    # Boson's server VAD commits the turn and starts the reply itself.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True

    await service._handle_user_stopped_speaking(UserStoppedSpeakingFrame())

    assert service.sent == []


@pytest.mark.asyncio
async def test_server_vad_sessions_report_turn_detection_as_enabled():
    service = CapturingBosonRealtimeLLMService()

    assert service._is_turn_detection_disabled() is False

    await service._update_settings(make_turn_detection_delta(service, False))

    assert service._is_turn_detection_disabled() is True


async def weather_tool(params, location: str = "San Francisco") -> None:
    """Get the weather.

    Args:
        location: City or place name.
    """


@pytest.mark.asyncio
async def test_tools_survive_a_settings_update_that_replaces_session_properties():
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    assert [tool["name"] for tool in service.sent[-1]["session"]["tools"]] == ["weather_tool"]


@pytest.mark.asyncio
async def test_service_tools_survive_a_settings_update_so_handlers_are_kept():
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    # Pipecat prunes every registered tool handler when this returns nothing.
    assert service._service_tools() is not None


@pytest.mark.asyncio
async def test_tools_can_still_be_cleared_with_a_set_tools_frame():
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    # Pipecat's SessionProperties stores tools=[] as None, so a settings update cannot
    # express "no tools"; LLMSetToolsFrame is the path that can.
    await service.process_frame(LLMSetToolsFrame(tools=[]), FrameDirection.DOWNSTREAM)

    assert service.sent[-1]["session"]["tools"] == []


@pytest.mark.asyncio
async def test_partial_turn_detection_update_keeps_unmentioned_fields():
    service = CapturingBosonRealtimeLLMService(
        turn_detection={
            "type": "server_vad",
            "threshold": 0.6,
            "prefix_padding_ms": 100,
            "silence_duration_ms": 1200,
            "min_speech_duration": 0.2,
        }
    )

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    # Pipecat's model carries defaults for padding and silence, which must not be
    # mistaken for a caller asking to change them.
    assert sent_turn_detection(service) == {
        "type": "server_vad",
        "threshold": 0.7,
        "prefix_padding_ms": 100,
        "silence_duration_ms": 1200,
        "min_speech_duration": 0.2,
    }


@pytest.mark.asyncio
async def test_disabling_then_re_enabling_restores_the_configured_payload():
    configured = {
        "type": "server_vad",
        "threshold": 0.6,
        "prefix_padding_ms": 100,
        "min_speech_duration": 0.2,
    }
    service = CapturingBosonRealtimeLLMService(turn_detection=dict(configured))

    await service._update_settings(make_turn_detection_delta(service, False))
    assert sent_turn_detection(service) is None

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    assert sent_turn_detection(service) == {**configured, "threshold": 0.7}


@pytest.mark.asyncio
async def test_a_type_less_server_vad_update_after_a_semantic_switch_does_not_mix_fields():
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})
    await service._update_settings(make_turn_detection_delta(service, events.SemanticTurnDetection()))
    assert sent_turn_detection(service) == {"type": "semantic_vad"}

    # TurnDetection means server VAD even when its type field is left out.
    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(type=None, threshold=0.7)))

    assert sent_turn_detection(service) == {"type": "server_vad", "threshold": 0.7}


@pytest.mark.asyncio
async def test_update_to_a_payload_without_a_type_keeps_boson_only_fields():
    # Boson defaults a missing type itself, so a caller may never set one; that must
    # not read as a VAD type change on the first update.
    service = CapturingBosonRealtimeLLMService(turn_detection={"threshold": 0.6, "min_speech_duration": 0.2})

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    assert sent_turn_detection(service) == {
        "type": "server_vad",
        "threshold": 0.7,
        "min_speech_duration": 0.2,
    }


@pytest.mark.asyncio
async def test_re_enabling_with_true_uses_the_defaults_when_nothing_was_configured():
    service = CapturingBosonRealtimeLLMService(turn_detection=False)

    await service._update_settings(make_turn_detection_delta(service, True))

    assert sent_turn_detection(service) == DEFAULT_TURN_DETECTION
    assert service._is_turn_detection_disabled() is False


@pytest.mark.asyncio
async def test_the_remembered_turn_detection_payload_is_not_aliased():
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})

    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    assert service._boson_turn_detection is not service._boson_last_enabled_turn_detection


@pytest.mark.asyncio
async def test_turn_detection_none_keeps_detection_rather_than_disabling_it():
    # In Pipecat, None means "use the default detection"; only False opts out.
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})

    await service._update_settings(make_turn_detection_delta(service, None))

    assert sent_turn_detection(service) == {"type": "server_vad", "threshold": 0.6}
    assert service._is_turn_detection_disabled() is False


@pytest.mark.asyncio
async def test_turn_detection_false_still_disables_detection():
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})

    await service._update_settings(make_turn_detection_delta(service, False))

    assert sent_turn_detection(service) is None
    assert service._is_turn_detection_disabled() is True


@pytest.mark.asyncio
async def test_switching_to_semantic_vad_drops_untyped_server_vad_fields():
    # Boson reads a payload without a type as server VAD.
    service = CapturingBosonRealtimeLLMService(turn_detection={"threshold": 0.6, "silence_duration_ms": 900})

    await service._update_settings(make_turn_detection_delta(service, events.SemanticTurnDetection()))

    assert sent_turn_detection(service) == {"type": "semantic_vad"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turn_detection", [events.TurnDetection(threshold=0.7), False, events.SemanticTurnDetection()]
)
async def test_turn_detection_is_fixed_once_the_session_has_started(monkeypatch, turn_detection):
    # Boson rejects any turn-detection change after the first session.update, which goes out on connect.
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})
    service._websocket = object()

    await service._update_settings(make_turn_detection_delta(service, turn_detection))

    assert sent_turn_detection(service) == {"type": "server_vad", "threshold": 0.6}
    assert service._is_turn_detection_disabled() is False
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_turn_detection_update_that_changes_nothing_is_quiet_mid_session(monkeypatch):
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})
    service._websocket = object()

    await service._update_settings(make_turn_detection_delta(service, None))

    assert sent_turn_detection(service) == {"type": "server_vad", "threshold": 0.6}
    assert warnings == []


@pytest.mark.asyncio
async def test_turn_detection_can_change_again_after_a_disconnect():
    # Each connection starts a new Boson session, which accepts any turn detection.
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})
    service._websocket = object()
    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))
    assert sent_turn_detection(service) == {"type": "server_vad", "threshold": 0.6}

    await service._mark_websocket_disconnected()
    await service._update_settings(make_turn_detection_delta(service, events.TurnDetection(threshold=0.7)))

    assert service._boson_turn_detection == {"type": "server_vad", "threshold": 0.7}


@pytest.mark.asyncio
async def test_ignored_turn_detection_update_leaves_the_callers_delta_unchanged():
    # With Pipecat's stored audio cleared, the merge replaces it with the update's own models.
    service = CapturingBosonRealtimeLLMService(turn_detection={"type": "server_vad", "threshold": 0.6})
    await service._update_settings(service.Settings(session_properties=events.SessionProperties(audio=None)))
    service._websocket = object()
    delta = make_turn_detection_delta(service, events.TurnDetection(threshold=0.7))

    await service._update_settings(delta)

    assert delta.session_properties.audio.input.turn_detection.threshold == 0.7


# Pipecat stores a model from either field, and keeps the two in step.
MODEL_UPDATES = {
    "model": lambda service: service.Settings(model="model-2"),
    "session_properties.model": lambda service: service.Settings(
        session_properties=events.SessionProperties(model="model-2")
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("make_delta", MODEL_UPDATES.values(), ids=MODEL_UPDATES.keys())
async def test_model_is_fixed_once_the_session_has_started(monkeypatch, make_delta):
    # Boson rejects a whole session.update that changes the model, so no later update may carry it.
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()

    await service._update_settings(make_delta(service))
    await service._update_settings(service.Settings(system_instruction="Be brief."))

    assert [event["session"]["model"] for event in service.sent] == ["model-1"]
    assert service.sent[-1]["session"]["instructions"] == "Be brief."
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_model_change_in_a_settings_frame_is_ignored_mid_session():
    # The way an app changes settings in a running pipeline.
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()

    await service.process_frame(
        LLMUpdateSettingsFrame(delta=service.Settings(model="model-2")), FrameDirection.DOWNSTREAM
    )
    await service.process_frame(
        LLMUpdateSettingsFrame(delta=service.Settings(system_instruction="Be brief.")), FrameDirection.DOWNSTREAM
    )

    assert [event["session"]["model"] for event in service.sent if event["type"] == "session.update"] == ["model-1"]


@pytest.mark.asyncio
async def test_update_with_a_new_model_still_applies_its_other_settings_mid_session():
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()

    await service._update_settings(service.Settings(model="model-2", system_instruction="Be brief."))

    session = service.sent[-1]["session"]
    assert (session["model"], session["instructions"]) == ("model-1", "Be brief.")


@pytest.mark.asyncio
async def test_model_update_that_changes_nothing_is_quiet_mid_session(monkeypatch):
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()

    await service._update_settings(service.Settings(model="model-1"))

    assert service.sent == []
    assert warnings == []


@pytest.mark.asyncio
async def test_model_can_change_again_after_a_disconnect():
    # Each connection starts a new Boson session, which takes any model.
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()
    await service._update_settings(service.Settings(model="model-2"))
    await service._mark_websocket_disconnected()

    await service._update_settings(service.Settings(model="model-2"))
    await service._send_session_update()

    assert service.sent[-1]["session"]["model"] == "model-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("make_delta", MODEL_UPDATES.values(), ids=MODEL_UPDATES.keys())
async def test_ignored_model_update_leaves_the_callers_delta_unchanged(make_delta):
    service = CapturingBosonRealtimeLLMService()
    service._websocket = object()
    delta = make_delta(service)
    asked = (delta.model, getattr(delta.session_properties, "model", None))

    await service._update_settings(delta)

    assert (delta.model, getattr(delta.session_properties, "model", None)) == asked


def test_pin_model_returns_a_new_delta():
    # The service passes it a merged copy of session_properties, but the function must not rely on that.
    delta = BosonRealtimeLLMService.Settings(
        model="model-2", session_properties=events.SessionProperties(model="model-2")
    )

    pinned, refused = settings_translation.pin_model(delta, "model-1")

    assert refused
    assert (pinned.model, pinned.session_properties.model) == ("model-1", "model-1")
    assert (delta.model, delta.session_properties.model) == ("model-2", "model-2")


async def other_tool(params, query: str = "") -> None:
    """Search for something.

    Args:
        query: What to search for.
    """


def sent_tool_names(service):
    return [tool["name"] for tool in service.sent[-1]["session"].get("tools") or []]


def registered_tool_names(service):
    return sorted(name for name in service._functions if name)


@pytest.mark.asyncio
async def test_tools_set_by_a_settings_update_survive_a_later_unrelated_update():
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tools=[other_tool])))
    assert sent_tool_names(service) == ["other_tool"]

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tool_choice="none")))
    assert service.sent[-1]["session"]["tool_choice"] == "none"
    assert sent_tool_names(service) == ["other_tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("frame_tools", "expected"), [([other_tool], ["other_tool"]), ([], [])])
async def test_handler_registry_follows_tools_set_by_frame(frame_tools, expected):
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])
    await service.process_frame(LLMSetToolsFrame(tools=frame_tools), FrameDirection.DOWNSTREAM)

    # What Pipecat does on a context frame that carries no tools.
    service._sync_registered_tool_handlers(None)

    assert sent_tool_names(service) == expected
    assert registered_tool_names(service) == expected


@pytest.mark.asyncio
async def test_wire_and_handler_registry_agree_across_a_sequence_of_updates():
    # Whatever Boson is offered must have a handler, through every way tools can change.
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    async def agree():
        await service._send_session_update()
        service._sync_registered_tool_handlers(None)
        return sent_tool_names(service) == registered_tool_names(service)

    assert await agree()

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tools=[other_tool])))
    assert await agree()

    await service._update_settings(service.Settings(system_instruction="unrelated"))
    assert await agree()

    await service.process_frame(LLMSetToolsFrame(tools=[weather_tool]), FrameDirection.DOWNSTREAM)
    assert await agree()

    await service._update_settings(service.Settings(session_properties=events.SessionProperties(tool_choice="none")))
    assert await agree()


_CANCELLABLE_OPTION = {"cancellable_by_llm": True} if CANCELLABLE_BY_LLM else {}
_CANCELLABLE_FIELD = {"cancellable": True} if CANCELLABLE_BY_LLM else {}


@tool_options(cancel_on_interruption=False, timeout_secs=30, **_CANCELLABLE_OPTION)
async def slow_lookup(params, query: str = "") -> None:
    """Look something up slowly.

    Args:
        query: What to look up.
    """


def sent_tools_by_name(service):
    return {tool["name"]: tool for tool in service.sent[-1]["session"]["tools"] if "name" in tool}


def boson_fields(tool):
    return {key: tool[key] for key in ("timeout_sec", "cancellable") if key in tool}


@pytest.mark.asyncio
async def test_tool_options_reach_boson_on_that_tool_only():
    service = CapturingBosonRealtimeLLMService(tools=[slow_lookup, weather_tool])

    await service._send_session_update()

    tools = sent_tools_by_name(service)
    assert boson_fields(tools["slow_lookup"]) == {"timeout_sec": 30, **_CANCELLABLE_FIELD}
    assert boson_fields(tools["weather_tool"]) == {}


@pytest.mark.asyncio
async def test_register_function_options_reach_boson():
    search_flights = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service = CapturingBosonRealtimeLLMService(tools=[search_flights])

    async def handler(params):
        return None

    service.register_function(
        "search_flights", handler, cancel_on_interruption=False, timeout_secs=12, **_CANCELLABLE_OPTION
    )
    await service._send_session_update()

    assert boson_fields(sent_tools_by_name(service)["search_flights"]) == {"timeout_sec": 12, **_CANCELLABLE_FIELD}


@pytest.mark.asyncio
async def test_the_service_timeout_is_each_tools_default():
    service = CapturingBosonRealtimeLLMService(tools=[slow_lookup, weather_tool], function_call_timeout_secs=20)

    await service._send_session_update()

    tools = sent_tools_by_name(service)
    assert boson_fields(tools["slow_lookup"]) == {"timeout_sec": 30, **_CANCELLABLE_FIELD}
    assert boson_fields(tools["weather_tool"]) == {"timeout_sec": 20}


@pytest.mark.asyncio
async def test_registering_a_tool_again_without_options_drops_its_boson_fields():
    search_flights = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service = CapturingBosonRealtimeLLMService(tools=[search_flights])

    async def handler(params):
        return None

    service.register_function("search_flights", handler, cancel_on_interruption=False, timeout_secs=12)
    service.register_function("search_flights", handler)
    await service._send_session_update()

    assert boson_fields(sent_tools_by_name(service)["search_flights"]) == {}


@pytest.mark.asyncio
async def test_a_custom_tool_keeps_the_boson_fields_it_carries():
    # A raw tool definition goes in custom_tools (a dict in the tools list is not a Pipecat tool). It is
    # the way to mark a tool cancellable on pipecat-ai before 1.8.
    lookup = {
        "type": "function",
        "name": "lookup",
        "description": "Look something up.",
        "parameters": {"type": "object", "properties": {}},
        "timeout_sec": 5,
        "cancellable": True,
    }
    service = CapturingBosonRealtimeLLMService(
        tools=ToolsSchema(standard_tools=[weather_tool], custom_tools={AdapterType.OPENAI: [dict(lookup)]})
    )

    await service._send_session_update()

    assert sent_tools_by_name(service)["lookup"] == lookup


@pytest.mark.asyncio
async def test_a_tool_without_options_is_sent_without_boson_fields():
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    await service._send_session_update()

    assert sorted(sent_tools_by_name(service)["weather_tool"]) == ["description", "name", "parameters", "type"]


@pytest.mark.asyncio
@pytest.mark.parametrize("set_by", ["frame", "settings update"])
async def test_tools_set_at_runtime_carry_their_options(set_by):
    service = CapturingBosonRealtimeLLMService(tools=[weather_tool])

    if set_by == "frame":
        await service.process_frame(LLMSetToolsFrame(tools=[slow_lookup]), FrameDirection.DOWNSTREAM)
    else:
        await service._update_settings(
            service.Settings(session_properties=events.SessionProperties(tools=[slow_lookup]))
        )
        # Pipecat registers the handlers of tools set this way on the next context frame, as on its own
        # realtime service. On a live session the registration then sends their options.
        service._sync_registered_tool_handlers(None)
        await service._send_session_update()

    assert boson_fields(sent_tools_by_name(service)["slow_lookup"]) == {"timeout_sec": 30, **_CANCELLABLE_FIELD}


@pytest.mark.asyncio
async def test_tools_a_context_advertises_carry_their_options():
    service = CapturingBosonRealtimeLLMService()
    context = LLMContext([], tools=ToolsSchema(standard_tools=[slow_lookup, weather_tool]))
    service._context = context
    # What Pipecat does when the context frame arrives.
    service._sync_registered_tool_handlers(context.tools)

    await service._send_session_update()

    tools = sent_tools_by_name(service)
    assert boson_fields(tools["slow_lookup"]) == {"timeout_sec": 30, **_CANCELLABLE_FIELD}
    assert boson_fields(tools["weather_tool"]) == {}


@pytest.mark.asyncio
async def test_an_unregistered_tools_options_are_not_sent():
    search_flights = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service = CapturingBosonRealtimeLLMService(tools=[search_flights])

    async def handler(params):
        return None

    service.register_function("search_flights", handler, cancel_on_interruption=False, timeout_secs=12)
    service.unregister_function("search_flights")
    await service._send_session_update()

    assert boson_fields(sent_tools_by_name(service)["search_flights"]) == {}


@pytest.mark.asyncio
async def test_the_catch_all_handlers_options_reach_the_tools_it_runs():
    # A tool advertised without a handler of its own runs on the catch-all handler (name None).
    search_flights = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service = CapturingBosonRealtimeLLMService(tools=[search_flights, weather_tool])

    async def handler(params):
        return None

    service.register_function(None, handler, cancel_on_interruption=False, timeout_secs=12)
    await service._send_session_update()

    tools = sent_tools_by_name(service)
    assert boson_fields(tools["search_flights"]) == {"timeout_sec": 12}
    assert boson_fields(tools["weather_tool"]) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellable_by", ["tool option", "enable_async_tool_cancellation"])
async def test_boson_gets_no_cancel_tools_or_cancel_text_from_pipecat(cancellable_by):
    # Boson gives the model its own cancel_task for a cancellable tool. Pipecat's cancel tools would be a second
    # way, and with a context that advertises no tools they were the only tools Boson was offered.
    flag = {"enable_async_tool_cancellation": True} if cancellable_by != "tool option" else {}

    @tool_options(cancel_on_interruption=False)
    async def background_lookup(params, query: str = "") -> None:
        """Look something up in the background.

        Args:
            query: What to look up.
        """

    service = PipelineBosonService(tools=[slow_lookup, background_lookup, weather_tool], **flag)
    context = LLMContext([{"role": "user", "content": "Look something up."}])

    async with running_pipeline(service, context):
        pass

    session = [message for message in service.sent if message["type"] == "session.update"][-1]["session"]
    tools = {tool["name"]: tool for tool in session["tools"]}
    assert sorted(tools) == ["background_lookup", "slow_lookup", "weather_tool"]
    # The flag is Pipecat's way to make every async tool (cancel_on_interruption=False) cancellable.
    assert boson_fields(tools["slow_lookup"]) == {
        "timeout_sec": 30,
        **({"cancellable": True} if flag else {}),
        **_CANCELLABLE_FIELD,
    }
    assert boson_fields(tools["background_lookup"]) == ({"cancellable": True} if flag else {})
    assert boson_fields(tools["weather_tool"]) == {}
    assert "ASYNC TOOL CANCELLATION" not in session["instructions"]
    assert registered_tool_names(service) == ["background_lookup", "slow_lookup", "weather_tool"]


@pytest.mark.asyncio
async def test_options_registered_mid_session_are_sent_to_boson_at_once():
    # Pipecat's timer is off, so until Boson has the timeout the call would have none.
    schema = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service = PipelineBosonService(tools=[schema, weather_tool])
    context = LLMContext([{"role": "user", "content": "Find me a flight."}])

    async def handler(params):
        return None

    async with running_pipeline(service, context):
        before = len(service.sent)
        service.register_function("weather_tool", handler)
        await asyncio.sleep(0.1)
        assert "session.update" not in sent_types(service)[before:]

        service.register_function("search_flights", handler, cancel_on_interruption=False, timeout_secs=30)
        await wait_until(lambda: "session.update" in sent_types(service)[before:])
        await asyncio.sleep(0.1)

    updates = [message for message in service.sent[before:] if message["type"] == "session.update"]
    assert len(updates) == 1
    tools = {tool["name"]: tool for tool in updates[0]["session"]["tools"]}
    assert boson_fields(tools["search_flights"]) == {"timeout_sec": 30}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "tool timeout",
        "service timeout",
        "registered mid-session",
        "direct function registered mid-session",
        "catch-all handler",
    ],
)
async def test_pipecat_never_times_out_a_tool_boson_times(case):
    # Boson tells the model the call timed out and accepts its result later. Pipecat's own timer
    # would cancel the tool and answer for it, so it must never start.
    schema = FunctionSchema(name="search_flights", description="Search flights.", properties={}, required=[])
    service_timeout = {"function_call_timeout_secs": 0.05} if case == "service timeout" else {}
    service = PipelineBosonService(tools=[schema], **service_timeout)
    finished = []

    async def search(params):
        await asyncio.sleep(0.3)
        finished.append(params.function_name)
        await params.result_callback({"flights": 3})

    @tool_options(cancel_on_interruption=False, timeout_secs=0.05)
    async def search_flights(params, to: str = "") -> None:
        """Search flights.

        Args:
            to: Where to fly.
        """
        await search(params)

    def register():
        if case.startswith("direct function"):
            service.register_direct_function(search_flights)
            return
        name = None if case == "catch-all handler" else "search_flights"
        tool_timeout = {} if service_timeout else {"timeout_secs": 0.05}
        service.register_function(name, search, cancel_on_interruption=False, **tool_timeout)

    mid_session = case.endswith("mid-session")
    if not mid_session:
        register()
    context = LLMContext([{"role": "user", "content": "Find me a flight."}])

    async with running_pipeline(service, context):
        if mid_session:
            sent = len(service.sent)
            register()
            await wait_until(lambda: "session.update" in sent_types(service)[sent:])
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        await call_tool(service, "search_flights", {"to": "Rome"})
        await wait_until(lambda: "conversation.item.create:function_call_output" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    assert finished == ["search_flights"]
    assert [message["type"] for message in after] == ["conversation.item.create", "response.create"]
    assert after[0]["item"]["output"] == json.dumps({"flights": 3})


@pytest.mark.asyncio
async def test_server_executed_tool_calls_are_not_run_or_answered():
    # A server tool (web_search) arrives as a function_call with executor "server".
    # The server runs it and adds the output itself; the client must do nothing.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])
    dispatched = []

    async def run_function_calls(function_calls):
        dispatched.extend(call.function_name for call in function_calls)

    service.run_function_calls = run_function_calls
    item = {
        "id": "item_1",
        "type": "function_call",
        "name": "web_search",
        "call_id": "call_server",
        "arguments": "",
        "executor": "server",
    }
    sent = len(service.sent)

    await service._dispatch_boson_server_event(
        {"type": "response.output_item.added", "response_id": "r", "item": item}
    )
    await service._dispatch_boson_server_event({"type": "conversation.item.added", "item": item})
    await service._dispatch_boson_server_event(
        {"type": "response.function_call_arguments.done", "call_id": "call_server", "arguments": '{"queries": ["x"]}'}
    )

    assert "call_server" not in service._pending_function_calls
    assert dispatched == []
    assert not [e for e in service.sent[sent:] if e["type"] in ("conversation.item.create", "response.create")]


@pytest.mark.asyncio
async def test_client_executed_tool_calls_are_still_tracked():
    service = CapturingBosonRealtimeLLMService()
    item = {
        "id": "item_2",
        "type": "function_call",
        "name": "get_time",
        "call_id": "call_client",
        "executor": "client",
    }

    await service._dispatch_boson_server_event(
        {"type": "response.output_item.added", "response_id": "r", "item": item}
    )

    assert "call_client" in service._pending_function_calls


def _dispatch_recorder(service):
    dispatched = []

    async def run_function_calls(function_calls):
        dispatched.extend(call.function_name for call in function_calls)

    service.run_function_calls = run_function_calls
    return dispatched


@pytest.mark.asyncio
async def test_client_executed_tool_calls_are_dispatched():
    service = CapturingBosonRealtimeLLMService()
    service._context = LLMContext([])
    dispatched = _dispatch_recorder(service)
    item = {
        "id": "item_2",
        "type": "function_call",
        "name": "get_time",
        "call_id": "call_client",
        "executor": "client",
    }

    await service._dispatch_boson_server_event({"type": "conversation.item.added", "item": item})
    await service._dispatch_boson_server_event(
        {"type": "response.function_call_arguments.done", "call_id": "call_client", "arguments": "{}"}
    )

    assert dispatched == ["get_time"]


@pytest.mark.asyncio
@pytest.mark.parametrize("marked_on_output_item", [True, False])
@pytest.mark.parametrize("output_item_first", [True, False])
async def test_a_call_marked_server_by_either_item_event_is_not_dispatched(marked_on_output_item, output_item_first):
    # The executor may sit on only one of the two item events, in either order.
    service = CapturingBosonRealtimeLLMService()
    service._context = LLMContext([])
    dispatched = _dispatch_recorder(service)
    marked = {"id": "item_1", "type": "function_call", "name": "web_search", "call_id": "call_s", "executor": "server"}
    unmarked = {key: value for key, value in marked.items() if key != "executor"}
    events = [
        {
            "type": "response.output_item.added",
            "response_id": "r",
            "item": marked if marked_on_output_item else unmarked,
        },
        {"type": "conversation.item.added", "item": unmarked if marked_on_output_item else marked},
    ]
    for event in events if output_item_first else events[::-1]:
        await service._dispatch_boson_server_event(event)
    await service._dispatch_boson_server_event(
        {"type": "response.function_call_arguments.done", "call_id": "call_s", "arguments": "{}"}
    )

    assert "call_s" not in service._pending_function_calls
    assert dispatched == []


@pytest.mark.asyncio
async def test_server_call_ids_are_forgotten_on_a_new_connection(monkeypatch):
    service = CapturingBosonRealtimeLLMService()
    await service._dispatch_boson_server_event(
        {
            "type": "conversation.item.added",
            "item": {"id": "i", "type": "function_call", "name": "web_search", "call_id": "c", "executor": "server"},
        }
    )
    assert "c" in service._boson_server_call_ids

    async def fake_connect(**kwargs):
        return object()

    async def no_session_update():
        return None

    monkeypatch.setattr("pipecat_boson.realtime.llm.websocket_connect", fake_connect)
    monkeypatch.setattr(service, "create_task", lambda coroutine: coroutine.close())
    monkeypatch.setattr(service, "_send_session_update", no_session_update)
    service._websocket = None
    await service._connect()

    assert "c" not in service._boson_server_call_ids


@pytest.mark.asyncio
async def test_speech_stopped_opens_the_callers_turn_before_the_reply():
    # The server's transcript of a turn can arrive after the reply starts. An
    # empty interim transcript at speech_stopped lets clients place the turn first.
    service = CapturingBosonRealtimeLLMService(input_audio_transcription_model="higgs-stt-3.1")

    await service._handle_evt_speech_stopped(SimpleNamespace(type="input_audio_buffer.speech_stopped"))

    interim = [f for f in service.pushed if isinstance(f, InterimTranscriptionFrame)]
    assert len(interim) == 1 and interim[0].text == ""


@pytest.mark.asyncio
async def test_speech_stopped_sends_no_interim_transcript_without_transcription():
    service = CapturingBosonRealtimeLLMService()

    await service._handle_evt_speech_stopped(SimpleNamespace(type="input_audio_buffer.speech_stopped"))

    assert not [f for f in service.pushed if isinstance(f, InterimTranscriptionFrame)]


@pytest.mark.asyncio
async def test_reply_transcript_frames_are_labelled_as_a_sentence_without_deprecation_warnings(monkeypatch):
    # pipecat-ai 1.13 renamed the label; the old names still work there, but warn. Pipecat
    # forces its deprecation warnings to "always", so record them rather than raising, and
    # it warns once per call site per process, so clear that record (1.13 only).
    monkeypatch.setattr(pipecat_deprecation, "_warned_sites", set(), raising=False)
    service = CapturingBosonRealtimeLLMService()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await service._push_output_transcript_text_frames("The capital is Rome.")

    assert [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)] == []
    _, announced, spoken = service.pushed
    label_field = next(iter(SENTENCE_TEXT))
    assert getattr(announced, label_field).value == getattr(spoken, label_field).value == "sentence"


def test_forget_answered_call_removes_only_that_call():
    service = SimpleNamespace(_open_function_calls={"call_1", "call_2"})

    forget_answered_call(service, "call_1")

    assert service._open_function_calls == {"call_2"}


def test_forget_answered_call_is_harmless_before_pipecat_tracks_open_calls():
    # Before pipecat-ai 1.13 there is no _open_function_calls; this must not raise.
    forget_answered_call(SimpleNamespace(), "call_1")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not hasattr(BosonRealtimeLLMService, "_handle_function_call_cancel"),
    reason="pipecat-ai 1.13 added the open-call tracking this relies on",
)
async def test_cancel_after_a_tool_result_sends_nothing_more():
    service = CapturingBosonRealtimeLLMService()
    service._open_function_calls.add("call_1")
    await service._send_tool_result("call_1", "Sunny, 20 degrees.")
    sent_count = len(service.sent)

    await service._handle_function_call_cancel(
        FunctionCallCancelFrame(function_name="get_weather", tool_call_id="call_1")
    )

    assert len(service.sent) == sent_count


# Real-pipeline tests. Pipecat 1.13 changed how context frames and tool results reach
# the service, so these run the real service between Pipecat's real aggregators, on
# every supported version. Only the websocket is replaced; Boson's side is played back
# as server events through the service's own dispatcher.


async def _close_nothing():
    return None


class PipelineBosonService(BosonRealtimeLLMService):
    """The real service for a real pipeline, with the websocket replaced by a capture."""

    def __init__(self, **kwargs):
        super().__init__(url="ws://localhost:1234/v1/realtime/", api_key="test-key", model="model-1", **kwargs)
        self.sent: list[dict] = []

    async def _connect(self):
        if self._websocket:
            return
        self._websocket = SimpleNamespace(close=_close_nothing)
        await self._send_session_update()
        await self._dispatch_boson_server_event({"type": "session.created", "session": {"id": "session_1"}})

    async def _disconnect(self):
        self._websocket = None

    async def _ws_send(self, realtime_message):
        self.sent.append(realtime_message)


def sent_types(service):
    return [
        f"{message['type']}:{message['item']['type']}"
        if message["type"] == "conversation.item.create"
        else message["type"]
        for message in service.sent
    ]


async def wait_until(condition, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "timed out waiting for the pipeline"
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def running_pipeline(service, context):
    pair = LLMContextAggregatorPair(context)
    task = PipelineTask(Pipeline([pair.user(), service, pair.assistant()]))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await wait_until(lambda: service._api_session_ready)
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        yield task
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 10)


async def finish_last_response(service, response_id):
    """Boson's events for the last response.create: created, then done."""

    create = [message for message in service.sent if message["type"] == "response.create"][-1]
    metadata = {"client_event_id": create["event_id"]}
    await service._dispatch_boson_server_event(
        {"type": "response.created", "response": {"id": response_id, "metadata": metadata}}
    )
    await service._dispatch_boson_server_event(
        {"type": "response.done", "response": {"id": response_id, "status": "completed", "output": [], "usage": None}}
    )


async def call_tool(service, name, arguments, call_id="call_1"):
    """Boson's events for the model calling a tool: the call item, then its arguments."""

    item_id = f"item_{call_id.removeprefix('call_')}"
    await service._dispatch_boson_server_event(
        {
            "type": "conversation.item.added",
            "item": {"id": item_id, "type": "function_call", "call_id": call_id, "name": name},
        }
    )
    await service._dispatch_boson_server_event(
        {
            "type": "response.function_call_arguments.done",
            "item_id": item_id,
            "call_id": call_id,
            "name": name,
            "arguments": json.dumps(arguments),
        }
    )


def function_call_outputs(messages):
    return [
        (message["item"]["call_id"], message["item"]["output"])
        for message in messages
        if message["type"] == "conversation.item.create" and message["item"]["type"] == "function_call_output"
    ]


@pytest.mark.asyncio
async def test_a_boson_cancel_stops_that_call_and_nothing_is_sent_for_it():
    # On an asynchronous model, cancel_task makes Boson send response.function_call.cancel for one call. Boson
    # needs no output for it, so the call stops, the other call of the same tool runs on, and nothing more is sent.
    service = PipelineBosonService()
    started, cancelled = [], []

    async def search(params):
        started.append(params.tool_call_id)
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            cancelled.append(params.tool_call_id)
            # A handler that still reports while it stops: the result must not reach Boson either.
            await params.result_callback({"flights": "late"})
            raise
        await params.result_callback({"flights": 3})

    service.register_function("search_flights", search, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Find me two flights."}])

    async with running_pipeline(service, context) as task:
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        await call_tool(service, "search_flights", {"to": "Rome"}, call_id="call_1")
        await call_tool(service, "search_flights", {"to": "Oslo"}, call_id="call_2")
        await wait_until(lambda: len(started) == 2)

        await service._dispatch_boson_server_event({"type": "response.function_call.cancel", "call_id": "call_1"})
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)
        answered = len(service.sent)

        # The user's next turn: Pipecat must not answer the cancelled call from the context either.
        await task.queue_frame(LLMContextFrame(context))
        await asyncio.sleep(0.3)

    assert cancelled == ["call_1"]
    assert [message["type"] for message in service.sent[before:answered]] == [
        "conversation.item.create",
        "response.create",
    ]
    assert function_call_outputs(service.sent[before:]) == [("call_2", json.dumps({"flights": 3}))]


@pytest.mark.asyncio
async def test_a_boson_cancel_of_a_call_still_queued_sends_nothing_for_it():
    # With run_in_parallel=False a call waits for the one before it, so Pipecat has no task to cancel yet. The call
    # still runs later; its result must not reach Boson (on pipecat-ai 1.13+ it went out as a system message, which
    # Boson rejects).
    service = PipelineBosonService(run_in_parallel=False)
    ran = []

    async def search(params):
        ran.append(params.tool_call_id)
        await asyncio.sleep(0.2)
        await params.result_callback({"flights": 3})

    service.register_function("search_flights", search, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Find me two flights."}])

    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        await call_tool(service, "search_flights", {"to": "Rome"}, call_id="call_1")
        await call_tool(service, "search_flights", {"to": "Oslo"}, call_id="call_2")
        await wait_until(lambda: ran)
        await service._dispatch_boson_server_event({"type": "response.function_call.cancel", "call_id": "call_2"})
        await asyncio.sleep(0.8)

    assert [message["type"] for message in service.sent[before:]] == ["conversation.item.create", "response.create"]
    assert function_call_outputs(service.sent[before:]) == [("call_1", json.dumps({"flights": 3}))]


@pytest.mark.asyncio
async def test_a_boson_cancel_does_not_hold_up_the_events_after_it():
    # Pipecat waits up to a second for a cancelled handler to stop. That wait must not hold the receive loop.
    service = PipelineBosonService()
    started, cancelled = [], []

    async def search(params):
        started.append(params.tool_call_id)
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)  # cleanup, such as closing a client
            cancelled.append(params.tool_call_id)
            raise

    service.register_function("search_flights", search, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Find me a flight."}])

    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_0")
        await call_tool(service, "search_flights", {"to": "Rome"})
        await wait_until(lambda: started)
        start = asyncio.get_running_loop().time()
        await service._dispatch_boson_server_event({"type": "response.function_call.cancel", "call_id": "call_1"})
        held = asyncio.get_running_loop().time() - start
        await wait_until(lambda: cancelled)

    assert held < 0.2


@pytest.mark.asyncio
async def test_a_boson_cancel_for_a_call_that_is_not_running_does_nothing():
    service = PipelineBosonService()
    context = LLMContext([{"role": "user", "content": "Hello."}])

    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        for _ in range(2):
            handled = await service._dispatch_boson_server_event(
                {"type": "response.function_call.cancel", "call_id": "call_unknown"}
            )
        await asyncio.sleep(0.2)

    assert handled
    assert service.sent[before:] == []
    assert "response.function_call.cancel" not in service._boson_warned_event_types


@pytest.mark.asyncio
async def test_a_context_frame_in_a_real_pipeline_starts_one_response():
    service = PipelineBosonService()
    context = LLMContext([{"role": "user", "content": "What's the weather in Paris?"}])

    async with running_pipeline(service, context):
        await asyncio.sleep(0.2)

    assert sent_types(service).count("response.create") == 1
    messages = [message["item"] for message in service.sent if message["type"] == "conversation.item.create"]
    assert [item["content"][0]["text"] for item in messages] == ["What's the weather in Paris?"]


@pytest.mark.asyncio
async def test_a_tool_call_in_a_real_pipeline_sends_one_result_and_one_follow_up_response():
    service = PipelineBosonService()

    async def get_weather(params):
        await params.result_callback({"conditions": "sunny"})

    service.register_function("get_weather", get_weather)
    context = LLMContext([{"role": "user", "content": "What's the weather in Paris?"}])

    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        await call_tool(service, "get_weather", {"location": "Paris"})
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    assert [message["type"] for message in after] == ["conversation.item.create", "response.create"]
    assert after[0]["item"]["type"] == "function_call_output"
    assert after[0]["item"]["call_id"] == "call_1"
    assert after[0]["item"]["output"] == json.dumps({"conditions": "sunny"})


@pytest.mark.asyncio
async def test_a_tool_progress_update_in_a_real_pipeline_never_reaches_boson():
    # Pipecat 1.13 would send it as a system item, which Boson rejects, ending the session.
    service = PipelineBosonService()

    async def search_flights(params):
        await params.result_callback(
            {"progress": "searching"}, properties=FunctionCallResultProperties(is_final=False)
        )
        await params.result_callback({"flights": 3})

    # Only an async tool (cancel_on_interruption=False) may report progress.
    service.register_function("search_flights", search_flights, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Find me a flight."}])

    async with running_pipeline(service, context):
        await finish_last_response(service, "resp_0")
        before = len(service.sent)
        await call_tool(service, "search_flights", {"to": "Rome"})
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    items = [message["item"] for message in after if message["type"] == "conversation.item.create"]
    assert [item.get("role") for item in items if item["type"] == "message"] == []
    assert [message["type"] for message in after].count("response.create") == 1
    assert [item["output"] for item in items if item["type"] == "function_call_output"] == [json.dumps({"flights": 3})]


def appended_audio(service) -> list[bytes]:
    return [
        base64.b64decode(payload["audio"])
        for payload in service.sent
        if payload.get("type") == "input_audio_buffer.append"
    ]


def split_bytes(data: bytes, sizes: list[int]) -> list[bytes]:
    """Cut ``data`` into consecutive chunks, cycling through ``sizes``."""
    chunks, start = [], 0
    while start < len(data):
        size = sizes[len(chunks) % len(sizes)]
        chunks.append(data[start : start + size])
        start += size
    return chunks


async def send_audio(service, audio: bytes, sample_rate: int) -> None:
    await service._send_user_audio(InputAudioRawFrame(audio=audio, sample_rate=sample_rate, num_channels=1))


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
@pytest.mark.asyncio
async def test_input_audio_at_another_rate_is_converted_to_24k(rate):
    # Boson reads every append as the 24 kHz PCM16 that session.update declares. Sent unchanged,
    # Pipecat's default 16 kHz played 1.5x fast and compressed server VAD timing.
    service = CapturingBosonRealtimeLLMService()

    for _ in range(10):  # 1 s in 100 ms frames
        await send_audio(service, b"\x00\x01" * (rate // 10), rate)

    one_second_at_24k = SAMPLE_RATE * 2
    sent_bytes = sum(len(append) for append in appended_audio(service))
    assert 0.9 * one_second_at_24k <= sent_bytes <= 1.1 * one_second_at_24k
    assert {payload["type"] for payload in service.sent} == {"input_audio_buffer.append"}


@pytest.mark.asyncio
async def test_24k_input_audio_is_sent_unchanged():
    service = CapturingBosonRealtimeLLMService()
    audio = b"\x00\x01" * 2400  # 100 ms at 24 kHz

    await send_audio(service, audio, SAMPLE_RATE)

    assert appended_audio(service) == [audio]
    assert service._boson_input_resampler is None


@pytest.mark.asyncio
async def test_input_resampler_survives_a_change_of_incoming_sample_rate():
    service = CapturingBosonRealtimeLLMService()

    # A stream resampler is pinned to one rate pair; the service must not reuse it
    # across a change (pipecat raises ValueError in that case).
    for rate in (44100, 16000, 44100):
        await send_audio(service, b"\x00\x01" * (rate // 10), rate)
        assert service.sent[-1]["type"] == "input_audio_buffer.append"
        assert base64.b64decode(service.sent[-1]["audio"])

    assert service._boson_input_resampler_rate == 44100


@pytest.mark.asyncio
async def test_manual_turn_preroll_buffers_the_audio_that_was_actually_sent():
    service = CapturingBosonRealtimeLLMService(turn_detection=False)

    chunk = b"\x00\x01" * 4410  # 100 ms at 44.1 kHz
    await send_audio(service, chunk, 44100)

    sent = appended_audio(service)[-1]
    # Pre-roll is replayed into the same session on barge-in, so it has to hold the
    # converted bytes rather than the originals.
    assert bytes(service._user_audio_preroll_buffer) == sent
    assert len(sent) < len(chunk)


@pytest.mark.asyncio
async def test_manual_turn_preroll_is_sized_for_the_converted_audio():
    service = CapturingBosonRealtimeLLMService(turn_detection=False)
    service._handle_speech_control_params(SpeechControlParamsFrame(vad_params=VADParams(start_secs=0.2)))

    for _ in range(10):  # 1 s at 16 kHz
        await send_audio(service, b"\x00\x01" * 1600, 16000)

    # Pipecat sizes the pre-roll from the frame's rate, so the converted frame must say 24 kHz:
    # 0.5 s of it, not 0.5 s worth of 16 kHz bytes.
    assert len(service._user_audio_preroll_buffer) == int(SAMPLE_RATE * 2 * (0.2 + 0.3))


@pytest.mark.asyncio
async def test_odd_length_frames_reach_boson_as_whole_samples():
    service = CapturingBosonRealtimeLLMService()
    stream = bytes(i % 251 for i in range(4800))  # 100 ms at 24 kHz

    # Boson decodes each append on its own and rejects a split sample. The one-byte
    # frame has nothing whole to send, so it must not produce an empty append.
    for chunk in split_bytes(stream, [480, 1, 479]):
        await send_audio(service, chunk, SAMPLE_RATE)

    appends = appended_audio(service)
    assert all(append and len(append) % 2 == 0 for append in appends)
    assert b"".join(appends) == stream


@pytest.mark.asyncio
async def test_odd_length_frames_resample_the_same_as_whole_sample_frames():
    stream = bytes(i % 251 for i in range(19200))  # 200 ms at 48 kHz
    results = []
    for sizes in ([1920], [1921, 1919]):
        service = CapturingBosonRealtimeLLMService()
        for chunk in split_bytes(stream, sizes):
            await send_audio(service, chunk, 48000)
        results.append(b"".join(appended_audio(service)))

    # Chunked differently, the resampler can round a sample one step apart (seen on Linux
    # with pipecat-ai 1.4.0); a one-byte shift instead changes samples by hundreds.
    whole, odd = (struct.unpack(f"<{len(result) // 2}h", result) for result in results)
    assert len(odd) == len(whole)
    assert max(abs(a - b) for a, b in zip(odd, whole)) <= 2


@pytest.mark.asyncio
async def test_a_leftover_byte_is_dropped_when_the_incoming_rate_changes():
    service = CapturingBosonRealtimeLLMService()
    audio = b"\x00\x01" * 2400  # 100 ms at 24 kHz

    await send_audio(service, b"\x07" * 4801, 48000)
    await send_audio(service, audio, SAMPLE_RATE)

    # The leftover half-sample belongs to the 48 kHz stream, not this one.
    assert appended_audio(service)[-1] == audio


def allow_fake_connect(monkeypatch, service) -> None:
    async def fake_connect(**kwargs):
        return object()

    async def no_session_update():
        return None

    monkeypatch.setattr("pipecat_boson.realtime.llm.websocket_connect", fake_connect)
    monkeypatch.setattr(service, "create_task", lambda coroutine: coroutine.close())
    monkeypatch.setattr(service, "_send_session_update", no_session_update)


@pytest.mark.asyncio
async def test_a_reconnect_keeps_a_split_sample_from_the_microphone_stream(monkeypatch):
    # A transport that cuts one continuous stream at odd byte counts leaves half a sample
    # pending. The microphone keeps going through a reconnect, so the next chunk starts with
    # the other half; dropping the pending byte would shift every later sample by one byte.
    service = CapturingBosonRealtimeLLMService()
    allow_fake_connect(monkeypatch, service)
    stream = struct.pack("<2400h", *range(2400))  # 100 ms at 24 kHz; each sample is its index
    chunks = [stream[start : start + 481] for start in range(0, len(stream), 481)]

    for chunk in chunks[:5]:
        await send_audio(service, chunk, SAMPLE_RATE)
    assert service._boson_input_leftover  # 5 x 481 bytes leaves half a sample pending

    service._api_session_ready = True
    await service._mark_websocket_disconnected()  # how the old session ends
    await service._connect()  # how the next one starts
    for chunk in chunks[5:]:
        await send_audio(service, chunk, SAMPLE_RATE)

    assert b"".join(appended_audio(service)) == stream


@pytest.mark.asyncio
async def test_a_reconnect_keeps_the_input_resampler(monkeypatch):
    # What it holds back is the newest microphone audio, not the old conversation.
    service = CapturingBosonRealtimeLLMService()
    allow_fake_connect(monkeypatch, service)
    await send_audio(service, b"\x00\x01" * 4410, 44100)
    resampler = service._boson_input_resampler

    service._api_session_ready = True
    await service._mark_websocket_disconnected()
    await service._connect()

    assert service._boson_input_resampler is resampler
    assert service._boson_input_resampler_rate == 44100


@pytest.mark.asyncio
async def test_pausing_audio_input_keeps_a_split_sample_in_step():
    # Pipecat drops input while audio input is paused, before _send_user_audio sees it.
    service = CapturingBosonRealtimeLLMService()
    stream = struct.pack("<4800h", *range(4800))  # 200 ms at 24 kHz; each sample is its index
    chunks = [stream[start : start + 481] for start in range(0, len(stream), 481)]

    async def feed(chunk):
        frame = InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    for chunk in chunks[:5]:
        await feed(chunk)
    service.set_audio_input_paused(True)
    await feed(chunks[5])  # 481 bytes dropped: an odd count
    service.set_audio_input_paused(False)
    sent_before = len(appended_audio(service))
    for chunk in chunks[6:]:
        await feed(chunk)

    after = b"".join(appended_audio(service)[sent_before:])
    first = 6 * 481 // 2  # the first whole sample after the dropped chunk
    assert after == stream[2 * first : 2 * first + len(after)]


@pytest.mark.parametrize(
    ("start_secs", "replayed_bytes"),
    [
        (0.15, 21598),  # Pipecat sizes the pre-roll as int(24000 * 2 * (0.15 + 0.3)) = 21599 bytes
        (0.2, 24000),  # int(24000 * 2 * (0.2 + 0.3)) = 24000 bytes is already whole samples
    ],
)
@pytest.mark.asyncio
async def test_preroll_replay_after_an_interruption_starts_on_a_sample_boundary(start_secs, replayed_bytes):
    service = CapturingBosonRealtimeLLMService(turn_detection=False)
    service._handle_speech_control_params(SpeechControlParamsFrame(vad_params=VADParams(start_secs=start_secs)))
    for _ in range(50):  # 1 s at 24 kHz, every sample 00 01
        await send_audio(service, b"\x00\x01" * 480, SAMPLE_RATE)

    mark = len(service.sent)
    await service._handle_interruption()

    assert [payload["type"] for payload in service.sent[mark:]][:2] == [
        "input_audio_buffer.clear",
        "input_audio_buffer.append",
    ]
    # Boson rejects an odd append, and a replay that starts mid-sample is noise.
    # Only an odd pre-roll loses its first byte.
    replay = base64.b64decode(service.sent[mark + 1]["audio"])
    assert replay == b"\x00\x01" * (replayed_bytes // 2)


def _ready_service_with_context(messages: list[dict]):
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    context = LLMContext(list(messages))
    service._context = context
    service._remember_context_messages(context)
    return service, context


def _sent_message_texts(service, since: int) -> list[str]:
    return [
        event["item"]["content"][0]["text"]
        for event in service.sent[since:]
        if event["type"] == "conversation.item.create" and event["item"].get("type") == "message"
    ]


@pytest.mark.asyncio
async def test_typed_text_without_relay_warns_once_and_does_not_reply():
    service, context = _ready_service_with_context([{"role": "assistant", "content": "Hi there."}])
    context.add_messages([{"role": "user", "content": "What is the capital of Italy?"}])
    sent = len(service.sent)

    await service._handle_context(context)
    assert service._boson_warned_unrelayed_append
    await service._handle_context(context)

    assert len(service.sent) == sent
    assert service._boson_warned_unrelayed_append


@pytest.mark.asyncio
async def test_spoken_turn_written_back_to_the_context_does_not_warn():
    service, context = _ready_service_with_context([])
    await service.handle_evt_input_audio_transcription_completed(
        SimpleNamespace(
            type="conversation.item.input_audio_transcription.completed",
            item_id="item_1",
            content_index=0,
            transcript="What is the capital of Italy?",
        )
    )
    context.add_messages([{"role": "user", "content": "What is the capital of  Italy?"}])
    sent = len(service.sent)

    await service._handle_context(context)

    assert len(service.sent) == sent
    assert not service._boson_warned_unrelayed_append


@pytest.mark.asyncio
async def test_spoken_turn_joined_from_several_transcripts_does_not_warn():
    service, context = _ready_service_with_context([])
    for item_id, transcript in (("item_1", "What is the capital"), ("item_2", "of Italy?")):
        await service.handle_evt_input_audio_transcription_completed(
            SimpleNamespace(
                type="conversation.item.input_audio_transcription.completed",
                item_id=item_id,
                content_index=0,
                transcript=transcript,
            )
        )
    context.add_messages([{"role": "user", "content": "What is the capital of Italy?"}])

    await service._handle_context(context)

    assert not service._boson_server_user_transcripts
    assert not service._boson_warned_unrelayed_append


@pytest.mark.asyncio
async def test_unrelayed_note_with_spoken_turn_does_not_cancel_reply():
    # Without the relay a deferred note only arrives on the next context push.
    # Do not invent a sync/cancel from that push (#11).
    NOTE = {"role": "user", "content": "For reference, my order number is 42."}
    service, context = _ready_service_with_context([{"role": "assistant", "content": "Hi there."}])
    context.add_messages([dict(NOTE)])

    service._boson_active_response_ids.add("resp_1")
    await service.handle_evt_input_audio_transcription_completed(
        SimpleNamespace(
            type="conversation.item.input_audio_transcription.completed",
            item_id="item_1",
            content_index=0,
            transcript="What is my order number?",
        )
    )
    context.add_messages([{"role": "user", "content": "What is my order number?"}])
    sent_before = len(service.sent)

    await service._handle_context(context)

    assert service.sent[sent_before:] == []
    assert "resp_1" in service._boson_active_response_ids
    assert service._boson_warned_unrelayed_append


@pytest.mark.asyncio
async def test_append_intent_run_llm_true_sends_and_creates_response():
    service, context = _ready_service_with_context([])
    message = {"role": "user", "content": "hello from relay"}

    await service.process_frame(
        BosonMessagesAppendIntent(messages=[message], run_llm=True),
        FrameDirection.DOWNSTREAM,
    )

    assert [event["type"] for event in service.sent[-2:]] == [
        "conversation.item.create",
        "response.create",
    ]
    assert id(message) in service._boson_known_messages

    # A later context push that includes the same message must not double-send.
    context.add_messages([message])
    sent = len(service.sent)
    await service._handle_context(context)
    assert len(service.sent) == sent


@pytest.mark.asyncio
async def test_append_intent_run_llm_false_sends_without_creating_response():
    service, _context = _ready_service_with_context([])
    service._boson_active_response_ids.add("resp_active")

    await service.process_frame(
        BosonMessagesAppendIntent(
            messages=[{"role": "user", "content": "quiet note"}],
            run_llm=False,
        ),
        FrameDirection.DOWNSTREAM,
    )

    assert service.sent[-1]["type"] == "conversation.item.create"
    assert service.sent[-1]["item"]["content"][0]["text"] == "quiet note"
    assert not any(event["type"] == "response.create" for event in service.sent[-2:])
    assert not any(event["type"] == "response.cancel" for event in service.sent)
    assert "resp_active" in service._boson_active_response_ids


@pytest.mark.asyncio
async def test_append_intent_before_context_is_a_no_op():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True

    await service.process_frame(
        BosonMessagesAppendIntent(messages=[{"role": "user", "content": "early"}], run_llm=True),
        FrameDirection.DOWNSTREAM,
    )

    assert service.sent == []
    assert service._boson_pending_message_appends == []


@pytest.mark.asyncio
async def test_append_intent_after_reset_sends_a_message_the_setup_already_sent_once():
    message = {"role": "user", "content": "Book a table for two."}
    service, _ = _ready_service_with_context([message])
    service._llm_needs_conversation_setup = True

    await service._handle_append_intent(BosonMessagesAppendIntent(messages=[message], run_llm=True))

    assert sum("Book a table for two." in text for text in _sent_message_texts(service, 0)) == 1
    assert [event["type"] for event in service.sent].count("response.create") == 1


@pytest.mark.asyncio
async def test_append_intent_before_the_session_is_ready_leaves_the_message_to_the_setup():
    service, _ = _ready_service_with_context([{"role": "assistant", "content": "Hi there."}])
    service._api_session_ready = False
    service._llm_needs_conversation_setup = True

    await service._handle_append_intent(
        BosonMessagesAppendIntent(messages=[{"role": "user", "content": "Book a table for two."}], run_llm=True)
    )

    assert service.sent == []


@before_pipecat_117
@pytest.mark.asyncio
async def test_relay_emits_intent_then_original_append():
    relay = BosonMessagesAppendRelay()
    pushed: list = []

    async def capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    relay.push_frame = capture  # type: ignore[method-assign]
    message = {"role": "user", "content": "typed"}
    frame = LLMMessagesAppendFrame(messages=[message], run_llm=True)

    await relay.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert len(pushed) == 2
    assert isinstance(pushed[0], BosonMessagesAppendIntent)
    assert pushed[0].messages is frame.messages
    assert pushed[0].messages[0] is message
    assert pushed[0].run_llm is True
    assert pushed[1] is frame


@from_pipecat_117
@pytest.mark.asyncio
async def test_relay_passes_append_through_unchanged():
    relay = BosonMessagesAppendRelay()
    pushed: list = []

    async def capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    relay.push_frame = capture  # type: ignore[method-assign]
    frame = LLMMessagesAppendFrame(messages=[{"role": "user", "content": "typed"}], run_llm=True)

    await relay.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert pushed == [frame]


@pytest.mark.asyncio
async def test_real_user_aggregator_pushes_context_only_when_run_llm():
    NOTE = {"role": "user", "content": "For reference, my order number is 42."}
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])
    user = LLMContextAggregatorPair(context).user()

    for run_llm in (False, True):
        down, _ = await run_test(
            user,
            frames_to_send=[LLMMessagesAppendFrame(messages=[dict(NOTE)], run_llm=run_llm)],
            expected_down_frames=None,
            **RUN_TEST_START_KWARGS,
        )
        assert any(isinstance(frame, LLMContextFrame) for frame in down) is run_llm


@pytest.mark.asyncio
async def test_direct_append_is_not_resent_or_warned_on_later_context():
    service, context = _ready_service_with_context([])
    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "user", "content": "hello"}], run_llm=True)
    )
    sent = len(service.sent)

    await service._handle_context(context)

    assert _sent_message_texts(service, sent) == []
    assert not service._boson_warned_unrelayed_append


@pytest.mark.asyncio
async def test_replaced_context_does_not_resend_old_messages():
    service, context = _ready_service_with_context(
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    )
    context.set_messages([{"role": "user", "content": "a"}])
    sent = len(service.sent)

    await service._handle_context(context)

    assert not [event for event in service.sent[sent:] if event["type"] == "conversation.item.create"]


@contextlib.asynccontextmanager
async def running_append_pipeline(service, context, relay=True):
    """Relay (optional) → real user aggregator → service, for typed-text e2e coverage."""

    pair = LLMContextAggregatorPair(context)
    relays = [BosonMessagesAppendRelay()] if relay else []
    task = PipelineTask(Pipeline([*relays, pair.user(), service, pair.assistant()]))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await wait_until(lambda: service._api_session_ready)
        yield task
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 10)


with_and_without_relay = pytest.mark.parametrize(
    "relay", [pytest.param(True, id="relay"), pytest.param(False, id="no-relay", marks=from_pipecat_117)]
)


def _count_in_context(context, text):
    return sum(1 for message in context.get_messages() if message.get("content") == text)


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_append_before_context_creates_one_response(relay):
    service = PipelineBosonService()
    context = LLMContext()

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "hello before context"}], run_llm=True)
        )
        await wait_until(lambda: sent_types(service).count("response.create") == 1)
        await asyncio.sleep(0.2)

    assert sent_types(service).count("response.create") == 1
    assert [text for text in _sent_message_texts(service, 0) if text == "hello before context"] == [
        "hello before context"
    ]
    assert _count_in_context(context, "hello before context") == 1
    assert not service._boson_warned_unrelayed_append


class PacedAudioOutput(BaseOutputTransport):
    """Plays audio in real time and records the reply audio it writes."""

    def __init__(self):
        super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000))
        self.writes: list[tuple[float, int]] = []
        self.reply_ends: list[float] = []

    async def process_frame(self, frame, direction):
        if isinstance(frame, TTSStoppedFrame | LLMFullResponseEndFrame):
            self.reply_ends.append(asyncio.get_running_loop().time())
        await super().process_frame(frame, direction)

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame):
        # Count only reply audio: the transport also writes silence while it is idle.
        if any(frame.audio):
            self.writes.append((asyncio.get_running_loop().time(), len(frame.audio)))
        await asyncio.sleep(len(frame.audio) / 48000)
        return True


@with_and_without_relay
@pytest.mark.asyncio
async def test_typed_text_stops_the_reply_audio_already_queued(relay):
    # A spoken barge-in interrupts the pipeline, which drops the reply's queued audio. Typed text cancelled the reply on
    # Boson only, so the caller still heard the rest of it.
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])
    pair = LLMContextAggregatorPair(context)
    output = PacedAudioOutput()
    stages = [BosonMessagesAppendRelay()] if relay else []
    task = PipelineTask(
        Pipeline([*stages, pair.user(), service, output, pair.assistant()]),
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await wait_until(lambda: service._api_session_ready)
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        create = [message for message in service.sent if message["type"] == "response.create"][-1]
        await service._dispatch_boson_server_event(
            {
                "type": "response.created",
                "response": {"id": "resp_1", "metadata": {"client_event_id": create["event_id"]}},
            }
        )
        for _ in range(10):  # 1 s of reply audio, which Boson streams faster than it plays
            await service._dispatch_boson_server_event(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "resp_1",
                    "item_id": "item_reply",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": base64.b64encode(b"\x01\x02" * 2400).decode(),
                }
            )
        await asyncio.sleep(0.3)
        typed_at = asyncio.get_running_loop().time()
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Actually, cancel that."}], run_llm=True)
        )
        await asyncio.sleep(0.8)
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 10)

    heard_before = sum(size for written_at, size in output.writes if written_at < typed_at) / 48000
    heard_after = sum(size for written_at, size in output.writes if written_at >= typed_at) / 48000
    assert heard_before > 0.2  # the reply was playing
    assert heard_after < 0.1  # at most the chunk being written when the text arrived
    assert sent_types(service)[before : before + 2] == ["conversation.item.truncate", "response.cancel"]
    # The interruption came first, so it did not drain the frames that close the reply.
    assert len([ended_at for ended_at in output.reply_ends if ended_at >= typed_at]) == 2


@pytest.mark.asyncio
async def test_typed_text_with_no_reply_in_flight_interrupts_nothing():
    service = CapturingBosonRealtimeLLMService()

    await service._cancel_active_response()

    assert service.pushed == []
    assert service.sent == []


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_run_llm_true_creates_exactly_one_response(relay):
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": "What is the capital of Italy?"}], run_llm=True
            )
        )
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    assert [event["type"] for event in after] == [
        "response.cancel",
        "conversation.item.create",
        "response.create",
    ]
    assert after[1]["item"]["content"][0]["text"] == "What is the capital of Italy?"
    assert _count_in_context(context, "What is the capital of Italy?") == 1
    assert not service._boson_warned_unrelayed_append


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_appended_system_message_reaches_boson_as_a_user_message(relay):
    # Boson takes no system items. Pipecat sends a system message after the first as a user message, and a lone
    # appended one used to be lifted out as instructions that nothing applied, so it never reached Boson.
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "system", "content": "The caller is now verified."}], run_llm=True
            )
        )
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    assert [event["type"] for event in after] == ["response.cancel", "conversation.item.create", "response.create"]
    assert after[1]["item"]["role"] == "user"
    assert after[1]["item"]["content"][0]["text"] == "The caller is now verified."
    # The context keeps the message as the app sent it.
    assert [m["role"] for m in context.get_messages() if m.get("content") == "The caller is now verified."] == [
        "system"
    ]


@pytest.mark.asyncio
async def test_appended_assistant_message_is_not_sent_as_the_callers_words():
    # Only a system message becomes a user message; an assistant line must not read as something the caller said.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext([])

    await service._handle_messages_append(
        LLMMessagesAppendFrame(messages=[{"role": "assistant", "content": "hello"}], run_llm=False)
    )

    item = service.sent[-1]["item"]
    assert (item["role"], item["content"][0]["text"]) != ("user", "hello")


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_run_llm_false_syncs_without_response(relay):
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": "For reference, my order number is 42."}],
                run_llm=False,
            )
        )
        await wait_until(lambda: any(event["type"] == "conversation.item.create" for event in service.sent[before:]))
        await asyncio.sleep(0.2)

    after = service.sent[before:]
    assert [event["type"] for event in after] == ["conversation.item.create"]
    assert after[0]["item"]["content"][0]["text"] == "For reference, my order number is 42."
    assert _count_in_context(context, "For reference, my order number is 42.") == 1


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_append_right_after_reset_reaches_boson_once(relay):
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        await service.reset_conversation()
        await wait_until(lambda: service._api_session_ready)
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Book a table for two."}], run_llm=True)
        )
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    # The reset re-sends the conversation; the appended message goes in it or right after it, once.
    assert sum("Book a table for two." in text for text in _sent_message_texts(service, before)) == 1
    assert sent_types(service)[before:].count("response.create") == 1
    assert _count_in_context(context, "Book a table for two.") == 1


@with_and_without_relay
@pytest.mark.asyncio
async def test_relay_pipeline_typed_reply_before_a_tool_reply_starts_creates_one_response(relay):
    service = PipelineBosonService()

    async def get_weather(params):
        await params.result_callback({"conditions": "sunny"})

    service.register_function("get_weather", get_weather)
    context = LLMContext([{"role": "user", "content": "What's the weather in Paris?"}])

    async with running_append_pipeline(service, context, relay) as task:
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        await finish_last_response(service, "resp_0")
        before_tool = len(service.sent)
        await call_tool(service, "get_weather", {"location": "Paris"})
        await wait_until(lambda: "response.create" in sent_types(service)[before_tool:])
        # The tool's reply is asked for, but Boson has not sent response.created for it yet.
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Actually, Rome."}], run_llm=True)
        )
        await wait_until(lambda: "response.create" in sent_types(service)[before:])
        await asyncio.sleep(0.2)

    assert sent_types(service)[before:].count("response.create") == 1


@from_pipecat_117
@pytest.mark.asyncio
async def test_typed_text_with_realtime_mode_off_warns_instead_of_failing_silently():
    # From 1.17 only a user aggregator in realtime mode passes appends on; with it off, typed text gets no reply.
    service = PipelineBosonService()
    context = LLMContext([{"role": "assistant", "content": "Hi there."}])
    pair = LLMContextAggregatorPair(context, realtime_service_mode=False)
    task = PipelineTask(Pipeline([BosonMessagesAppendRelay(), pair.user(), service, pair.assistant()]))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await wait_until(lambda: service._api_session_ready)
        await task.queue_frame(LLMContextFrame(context))
        await wait_until(lambda: "response.create" in sent_types(service))
        before = len(service.sent)
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Actually, Rome."}], run_llm=True)
        )
        await wait_until(lambda: service._boson_warned_unrelayed_append)
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 10)

    assert "response.create" not in sent_types(service)[before:]


@pytest.mark.asyncio
async def test_session_update_omits_reasoning_image_and_keywords_unless_set():
    service = CapturingBosonRealtimeLLMService(input_audio_transcription_model="higgs-stt-3.1")

    await service._send_session_update()

    session = service.sent[-1]["session"]
    assert "reasoning" not in session
    assert "image" not in session
    assert session["audio"]["input"]["transcription"] == {"model": "higgs-stt-3.1"}


@pytest.mark.asyncio
async def test_session_update_sends_the_configured_reasoning_image_mode_and_keywords():
    service = CapturingBosonRealtimeLLMService(
        reasoning_effort="off",
        image_input_mode="video",
        input_audio_transcription_model="higgs-stt-3.1",
        input_audio_transcription_keywords=["Boson AI", "Higgs"],
    )

    await service._send_session_update()

    session = service.sent[-1]["session"]
    assert session["reasoning"] == {"effort": "off"}
    assert session["image"] == {"input": {"mode": "video"}}
    assert session["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.1",
        "keywords": ["Boson AI", "Higgs"],
    }
    assert service.user_transcription_enabled is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reasoning_effort": "low"},
        {"image_input_mode": "frames"},
        {"input_audio_transcription_keywords": "Higgs"},
    ],
)
def test_constructor_rejects_session_values_boson_cannot_accept(kwargs):
    with pytest.raises(ValueError):
        CapturingBosonRealtimeLLMService(**kwargs)


@pytest.mark.asyncio
async def test_set_reasoning_effort_sends_a_session_update():
    service = CapturingBosonRealtimeLLMService()

    await service.set_reasoning_effort("off")

    assert service.sent[-1]["type"] == "session.update"
    assert service.sent[-1]["session"]["reasoning"] == {"effort": "off"}

    await service.set_reasoning_effort(None)

    assert service.sent[-1]["session"]["reasoning"] is None

    with pytest.raises(ValueError):
        await service.set_reasoning_effort("high")
    assert len(service.sent) == 2


@pytest.mark.asyncio
async def test_set_image_input_mode_sends_a_session_update():
    service = CapturingBosonRealtimeLLMService()

    await service.set_image_input_mode("video")

    assert service.sent[-1]["type"] == "session.update"
    assert service.sent[-1]["session"]["image"] == {"input": {"mode": "video"}}

    await service.set_image_input_mode(None)

    assert service.sent[-1]["session"]["image"] is None

    with pytest.raises(ValueError):
        await service.set_image_input_mode("frames")
    assert len(service.sent) == 2


@pytest.mark.asyncio
async def test_set_input_audio_transcription_keywords_replaces_the_list():
    service = CapturingBosonRealtimeLLMService(
        input_audio_transcription={"model": "higgs-stt-3.1", "language": "en", "keyterms": ["Pomelo"]},
    )

    await service.set_input_audio_transcription_keywords(["Higgs"])

    assert service.sent[-1]["type"] == "session.update"
    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.1",
        "language": "en",
        "keywords": ["Higgs"],
    }

    await service.set_input_audio_transcription_keywords([])

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"]["keywords"] == []

    with pytest.raises(ValueError):
        await service.set_input_audio_transcription_keywords([""])
    assert len(service.sent) == 2


@pytest.mark.asyncio
async def test_set_input_audio_transcription_keywords_works_without_a_transcription_model():
    service = CapturingBosonRealtimeLLMService()

    await service.set_input_audio_transcription_keywords(["Higgs"])

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {"keywords": ["Higgs"]}
    assert service.user_transcription_enabled is False


@pytest.mark.asyncio
async def test_transcription_settings_update_keeps_the_keyword_list():
    service = CapturingBosonRealtimeLLMService(
        input_audio_transcription_model="higgs-stt-3.1",
        input_audio_transcription_keywords=["Higgs"],
    )

    await service._update_settings(
        service.Settings(
            session_properties=events.SessionProperties(
                audio=events.AudioConfiguration(
                    input=events.AudioInput(
                        transcription=events.InputAudioTranscription(model="higgs-stt-3.1", language="ja")
                    )
                )
            ),
        )
    )

    # Pipecat's transcription model has no keyword list; a reconnect resends this payload.
    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.1",
        "language": "ja",
        "keywords": ["Higgs"],
    }


@pytest.mark.asyncio
async def test_pipecat_reasoning_settings_update_reaches_boson():
    service = CapturingBosonRealtimeLLMService()

    await service._update_settings(
        service.Settings(session_properties=events.SessionProperties(reasoning=events.Reasoning(effort="off")))
    )

    assert service.sent[-1]["session"]["reasoning"] == {"effort": "off"}

    # OpenAI's levels fail the session.update on Boson: the effort in force stays.
    await service._update_settings(
        service.Settings(session_properties=events.SessionProperties(reasoning=events.Reasoning(effort="low")))
    )

    assert service.sent[-1]["session"]["reasoning"] == {"effort": "off"}

    await service._update_settings(
        service.Settings(session_properties=events.SessionProperties(reasoning=None, tool_choice="none"))
    )

    assert service.sent[-1]["session"]["reasoning"] is None


class ResettablePipelineBosonService(PipelineBosonService):
    """Disconnects the way Pipecat does, so reset_conversation() forgets the open tool calls."""

    async def _disconnect(self):
        await super(PipelineBosonService, self)._disconnect()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not HANDLE_CONTEXT_TAKES_DIRECTION,
    reason="before pipecat-ai 1.13 a late result is answered from the context, not sent as a message",
)
async def test_a_tool_result_after_reset_conversation_is_dropped(monkeypatch):
    # The new session never saw the call; pipecat-ai 1.13+ sent the result as a system message, which Boson rejects.
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    service = ResettablePipelineBosonService()
    finish = asyncio.Event()

    async def search(params):
        await finish.wait()
        await params.result_callback({"flights": 3})

    service.register_function("search_flights", search, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Find me a flight."}])

    async with running_pipeline(service, context) as task:
        await finish_last_response(service, "resp_0")
        await call_tool(service, "search_flights", {"to": "Rome"}, call_id="call_1")
        await service.reset_conversation()
        before = len(service.sent)
        finish.set()
        await asyncio.sleep(0.5)
        # Nor may the next context send it, as an output for a call the new session never saw.
        await task.queue_frame(LLMContextFrame(context))
        await asyncio.sleep(0.3)

    assert [m["type"] for m in service.sent[before:]] == []
    assert len([w for w in warnings if "search_flights" in w]) == 1


def transcription_update(service, **fields):
    return service.Settings(
        session_properties=events.SessionProperties(
            audio=events.AudioConfiguration(
                input=events.AudioInput(transcription=events.InputAudioTranscription(**fields))
            )
        )
    )


@pytest.mark.asyncio
async def test_transcription_settings_update_without_a_model_keeps_the_model():
    # Pipecat fills in its own default ASR model, which Boson rejects; a reconnect resends this payload.
    service = CapturingBosonRealtimeLLMService(input_audio_transcription_model="higgs-stt-3.1")

    await service._update_settings(transcription_update(service, language="en"))

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.1",
        "language": "en",
    }


@pytest.mark.asyncio
async def test_transcription_settings_update_without_a_model_leaves_the_server_default():
    service = CapturingBosonRealtimeLLMService()

    await service._update_settings(transcription_update(service, language="en"))

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {"language": "en"}


@pytest.mark.asyncio
async def test_transcription_settings_update_that_names_a_model_switches_to_it():
    service = CapturingBosonRealtimeLLMService(input_audio_transcription_model="higgs-stt-3.1")

    await service._update_settings(transcription_update(service, model="higgs-stt-3.2", language="en"))

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.2",
        "language": "en",
    }


@pytest.mark.asyncio
@pytest.mark.skipif(
    "keywords" not in events.InputAudioTranscription.model_fields,
    reason="Pipecat added transcription keywords in 1.16",
)
async def test_transcription_settings_update_with_keywords_replaces_keyterms():
    # Boson takes `keyterms` as an alias of `keywords` and rejects a payload with both.
    service = CapturingBosonRealtimeLLMService(
        input_audio_transcription={"model": "higgs-stt-3.1", "keyterms": ["Pomelo"]},
    )

    await service._update_settings(transcription_update(service, keywords=["Higgs"]))

    assert service.sent[-1]["session"]["audio"]["input"]["transcription"] == {
        "model": "higgs-stt-3.1",
        "keywords": ["Higgs"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("off", [None, False])
async def test_audio_input_options_turned_off_send_null(off):
    service = CapturingBosonRealtimeLLMService(input_audio_transcription=off, input_audio_noise_reduction=off)

    await service._send_session_update()

    audio_input = service.sent[-1]["session"]["audio"]["input"]
    assert audio_input["transcription"] is None
    assert audio_input["noise_reduction"] is None
