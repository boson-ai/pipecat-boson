# ruff: noqa: CPY001
"""The caller speaks before the service has seen a context.

The caller's turn is already being answered when the first context arrives, so the service must ask for no other reply,
and send only what Boson has not heard: it answers a question it gets twice a second time.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame, LLMRunFrame, UserStoppedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from test_realtime_llm import CapturingBosonRealtimeLLMService, PipelineBosonService, call_tool, sent_types, wait_until

from pipecat_boson.realtime import BosonMessagesAppendRelay
from pipecat_boson.realtime import llm as realtime_llm


TRANSCRIPTION = {"model": "higgs-stt-3.1"}
HISTORY = [
    {"role": "user", "content": "My order number is 123."},
    {"role": "assistant", "content": "Thanks, I found order 123."},
]


async def get_weather(params: FunctionCallParams) -> None:
    """Get the current weather."""
    await params.result_callback({"temp": 21})


@contextlib.asynccontextmanager
async def call(service, context):
    """A pipeline that does not greet, so nothing has given the service a context yet."""

    pair = LLMContextAggregatorPair(context)
    task = PipelineTask(Pipeline([BosonMessagesAppendRelay(), pair.user(), service, pair.assistant()]))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await wait_until(lambda: service._api_session_ready)
        await settle()  # The aggregators still have to learn that Boson detects the turns.
        service.sent.clear()
        yield task
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 10)


def caller_stops(text):
    """Boson's events for a caller's turn, with its transcript."""

    return (
        [
            {"type": "input_audio_buffer.speech_started", "item_id": "item_u"},
            {"type": "input_audio_buffer.speech_stopped", "item_id": "item_u"},
        ],
        [
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "item_u",
                "transcript": text,
            }
        ],
    )


def boson_replies(text):
    """Boson's events for a reply it starts itself: the first part, then the rest."""

    ids = {"response_id": "resp_1", "item_id": "item_a"}
    return (
        [
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "conversation.item.added", "item": {"id": "item_a", "type": "message", "role": "assistant"}},
            {"type": "response.output_audio.delta", **ids, "content_index": 0, "delta": "AAAA"},
            {"type": "response.output_audio_transcript.delta", **ids, "delta": text[:8]},
        ],
        [
            {"type": "response.output_audio_transcript.delta", **ids, "delta": text[8:]},
            {"type": "response.done", "response": {"id": "resp_1", "status": "completed", "output": []}},
        ],
    )


async def dispatch(service, *parts):
    for event in [event for part in parts for event in part]:
        await service._dispatch_boson_server_event(event)
        await asyncio.sleep(0.02)  # Speech takes time, and the aggregators lose a turn that takes none.


async def settle():
    """Long enough for the aggregators to push a context."""

    await asyncio.sleep(0.5)


def message_texts(service):
    return [
        event["item"]["content"][0]["text"]
        for event in service.sent
        if event["type"] == "conversation.item.create" and event["item"]["type"] == "message"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_copy", ["before the reply", "during the reply", "after the reply"])
async def test_the_first_turn_is_answered_once(first_copy):
    # The transcript makes the aggregator push its first context. The service took it for a new call, sent the turn
    # again and asked for another reply, so the caller heard the answer stop and start over.
    service = PipelineBosonService(input_audio_transcription=TRANSCRIPTION)
    context = LLMContext(tools=[get_weather])
    speech, transcript = caller_stops("What is the capital of France?")
    start, rest = boson_replies("The capital of France is Paris.")

    async with call(service, context):
        if first_copy == "before the reply":
            await dispatch(service, speech, transcript)
            await settle()
            await dispatch(service, start, rest)
        elif first_copy == "during the reply":
            await dispatch(service, speech, start, transcript)
            await settle()
            await dispatch(service, rest)
        else:
            await dispatch(service, speech, start, rest, transcript)
        await settle()

    if service._context is None:  # pipecat-ai 1.4 pushes no context for speech alone.
        assert sent_types(service) == []
        return
    assert sent_types(service) == ["session.update"]
    assert [tool["name"] for tool in service.sent[0]["session"]["tools"]] == ["get_weather"]


@pytest.mark.asyncio
async def test_only_the_history_the_app_loaded_is_sent():
    service = CapturingBosonRealtimeLLMService(input_audio_transcription=TRANSCRIPTION)
    service._api_session_ready = True
    speech, transcript = caller_stops("What is the capital of France?")
    await dispatch(service, speech, *boson_replies("The capital of France is Paris."), transcript)

    turn = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of"},  # The context keeps only what the caller heard.
    ]
    await service._handle_context(LLMContext([*HISTORY, *turn]))

    assert sent_types(service) == ["conversation.item.create:message", "session.update"]
    (text,) = message_texts(service)
    assert "order number is 123" in text and "I found order 123" in text and "capital" not in text


@pytest.mark.asyncio
async def test_a_tool_result_the_app_loaded_is_only_history():
    # Boson never made that call in this session, so it must not get an output for it.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    await dispatch(service, caller_stops("")[0])
    call = {"id": "old_call", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}

    await service._handle_context(
        LLMContext(
            [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "old_call", "content": '{"temp": 5}'},
                {"role": "assistant", "content": "It is 5 degrees."},
            ]
        )
    )

    assert sent_types(service) == ["conversation.item.create:message", "session.update"]


@pytest.mark.asyncio
@pytest.mark.parametrize("run_llm", [True, False])
async def test_a_typed_message_is_sent_and_answered_at_most_once(run_llm):
    # With transcripts off, the typed message is what brings the first context.
    service = PipelineBosonService()

    async with call(service, LLMContext()) as task:
        await dispatch(service, caller_stops("")[0], *boson_replies("The capital of France is Paris."))
        await settle()
        await task.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Say goodbye."}], run_llm=run_llm)
        )
        await settle()

    assert message_texts(service) == ["Say goodbye."]
    assert sent_types(service).count("response.create") == run_llm


@pytest.mark.asyncio
async def test_a_typed_frame_can_hold_a_provider_message():
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    await dispatch(service, caller_stops("")[0])
    provider_message = LLMSpecificMessage(llm="anthropic", message={"role": "user", "content": "Not for Boson."})

    await service._handle_append_intent(
        LLMMessagesAppendFrame(messages=[provider_message, {"role": "user", "content": "Say goodbye."}], run_llm=True)
    )

    assert message_texts(service) == ["Say goodbye."]


@pytest.mark.asyncio
async def test_a_message_only_the_context_brings_is_warned_about(monkeypatch):
    # As after a greeting: it gets no reply, so the developer has to know. History loaded before the call is no reason.
    service = CapturingBosonRealtimeLLMService()
    service._api_session_ready = True
    warnings = []
    monkeypatch.setattr(realtime_llm.logger, "warning", warnings.append)
    await dispatch(service, caller_stops("")[0], *boson_replies("The capital of France is Paris."))
    reply = {"role": "assistant", "content": "The capital of France is Paris."}

    await service._handle_context(LLMContext([*HISTORY, reply]))
    assert warnings == []

    service._context, service._llm_needs_conversation_setup = None, True
    await service._handle_context(LLMContext([*HISTORY, reply, {"role": "user", "content": "Check on the caller."}]))
    assert len(warnings) == 1 and "gets no reply" in warnings[0]


@pytest.mark.asyncio
async def test_a_greeting_requested_after_the_caller_spoke_is_dropped():
    service = PipelineBosonService()

    async with call(service, LLMContext()) as task:
        await dispatch(service, caller_stops("")[0], *boson_replies("Hello! How can I help you?"))
        await task.queue_frame(LLMRunFrame())
        await settle()

    assert sent_types(service) == ["session.update"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transcripts", [TRANSCRIPTION, None], ids=["transcripts", "no transcripts"])
async def test_a_tool_result_is_answered_once(transcripts):
    service = PipelineBosonService(tools=[get_weather], input_audio_transcription=transcripts)
    speech, transcript = caller_stops("What is the weather?")

    async with call(service, LLMContext(tools=[get_weather])):
        await dispatch(service, speech, [{"type": "response.created", "response": {"id": "resp_1"}}])
        await dispatch(service, transcript if transcripts else [])
        await call_tool(service, "get_weather", {})
        await dispatch(service, [{"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}])
        await wait_until(lambda: "response.create" in sent_types(service))
        await settle()

    assert message_texts(service) == []
    assert sent_types(service).count("conversation.item.create:function_call_output") == 1
    assert sent_types(service).count("response.create") == 1


@pytest.mark.asyncio
async def test_with_local_turn_detection_the_first_turn_gets_one_reply():
    # There was no context to set the conversation up from, so this raised and the caller got no reply at all.
    service = CapturingBosonRealtimeLLMService(turn_detection=False)
    service._api_session_ready = True

    await service._handle_user_stopped_speaking(UserStoppedSpeakingFrame())
    assert sent_types(service) == ["input_audio_buffer.commit", "response.create"]

    await service._handle_context(LLMContext([{"role": "user", "content": "What is the capital of France?"}]))
    assert sent_types(service).count("response.create") == 1


@pytest.mark.asyncio
async def test_a_new_session_can_still_greet():
    # A turn counts only in the session it was taken in.
    service = PipelineBosonService()

    async with call(service, LLMContext(list(HISTORY))) as task:
        await dispatch(service, caller_stops("")[0])
        await service._mark_websocket_disconnected()
        await service._connect()
        service.sent.clear()
        await task.queue_frame(LLMRunFrame())
        await wait_until(lambda: "response.create" in sent_types(service))

    assert sent_types(service) == ["conversation.item.create:message", "session.update", "response.create"]
