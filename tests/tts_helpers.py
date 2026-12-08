# ruff: noqa: CPY001
"""Helpers for the TTS tests: a local stand-in for Boson's speech WebSocket, and a pipeline that talks to it."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from array import array
from types import SimpleNamespace

from pipecat.frames.frames import (
    ErrorFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner
from websockets.asyncio.server import serve

import pipecat_boson.tts.tts as tts_module
from pipecat_boson.tts import BosonTTSService


# What every ``start`` asks for.
START = {"model": "higgs-tts-3.1", **({"timestamps": True} if tts_module.REPORT_WORDS else {})}


def pcm(number):
    """20 ms of audio whose every sample is ``number``, so a test can tell which reply it came from."""

    return array("h", [number] * 480).tobytes()


class FakeBoson:
    """A local speech WebSocket. With ``answers``, it speaks the Nth reply as ``pcm(N)``; otherwise the test does."""

    def __init__(self, answers=True):
        self.answers = answers
        self.messages = []
        self.api_keys = []
        self.sockets = []
        self.closed_by_client = []

    async def handle(self, websocket):
        self.sockets.append(websocket)
        self.api_keys.append(websocket.request.headers["Authorization"])
        async for message in websocket:
            self.messages.append(json.loads(message))
            if self.messages[-1]["type"] == "start":
                await self.send("started", session_id="session-1")
            elif self.messages[-1]["type"] == "flush" and self.answers:
                await self.speak(self.count("flush"))
        self.closed_by_client.append(websocket.close_code)

    async def send(self, message_type, **fields):
        await self.sockets[-1].send(json.dumps({"type": message_type, **fields}))

    async def send_audio(self, audio):
        await self.send("audio", data=base64.b64encode(audio).decode())

    async def speak(self, number):
        await self.send_audio(pcm(number))
        await self.send("flushed")

    async def send_word_times(self, text, *pieces, after=0, start_ms=0):
        """Time pieces of ``text[after:]`` 100 ms apart from ``start_ms``, sending each one twice, as Boson does."""

        end, entries = after, []
        for index, piece in enumerate(pieces):
            start = text.index(piece, end)
            end = start + len(piece)
            times = {"start_ms": start_ms + index * 100, "end_ms": None}
            entries.append({"index": index, "text": piece, "start_idx": start, "end_idx": end, **times})
        await self.send("timestamps", entries=entries)
        await self.send("timestamps", entries=entries)

    def count(self, message_type):
        return sum(message["type"] == message_type for message in self.messages)

    @property
    def texts(self):
        return [message["text"] for message in self.messages if message["type"] == "text"]

    @property
    def starts(self):
        return [message["request"] for message in self.messages if message["type"] == "start"]


class FrameRecorder(FrameProcessor):
    def __init__(self, direction):
        super().__init__()
        self.direction = direction
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == self.direction:
            self.frames.append(frame)
        await self.push_frame(frame, direction)


async def wait_until(condition, timeout=10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "timed out waiting for the pipeline"
        await asyncio.sleep(0.005)


@contextlib.asynccontextmanager
async def running_pipeline(url, **kwargs):
    async with running(BosonTTSService(api_key="test-key", url=url, **kwargs)) as bot:
        yield bot


@contextlib.asynccontextmanager
async def running(tts, **params):
    upstream, downstream = FrameRecorder(FrameDirection.UPSTREAM), FrameRecorder(FrameDirection.DOWNSTREAM)
    context = LLMContext()
    pipeline = Pipeline([upstream, tts, downstream, LLMAssistantAggregator(context)])
    worker = PipelineWorker(pipeline, params=PipelineParams(**params))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        yield SimpleNamespace(
            tts=tts,
            worker=worker,
            run=run,
            say=worker.queue_frames,
            frames=downstream.frames,
            upstream=upstream.frames,
            context=context,
        )
    finally:
        if not run.done():
            await worker.cancel()
        await asyncio.wait_for(run, 10)


@contextlib.asynccontextmanager
async def talking_to(boson, **kwargs):
    async with serve(boson.handle, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with running_pipeline(url, **kwargs) as bot:
            await wait_until(lambda: boson.messages)
            yield bot


def heard(bot):
    """What the bot said, in order: "start", "stop", and the number of each reply's audio."""

    said = []
    for frame in bot.frames:
        if isinstance(frame, TTSStartedFrame):
            said.append("start")
        elif isinstance(frame, TTSStoppedFrame):
            said.append("stop")
        elif isinstance(frame, TTSAudioRawFrame):
            said.extend(sorted(set(array("h", frame.audio))))
    return said


def words(bot):
    """The words reported as spoken, in order."""

    return [frame.text for frame in bot.frames if isinstance(frame, TTSTextFrame)]


def remembered(bot):
    """What the LLM's context says the bot said."""

    return [message["content"] for message in bot.context.get_messages() if message["role"] == "assistant"]


def errors(bot):
    return [frame.error for frame in bot.upstream if isinstance(frame, ErrorFrame)]


def llm_reply(*pieces):
    return [LLMFullResponseStartFrame(), *map(LLMTextFrame, pieces), LLMFullResponseEndFrame()]
