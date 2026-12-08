# ruff: noqa: CPY001
"""BosonTTSService in a real Pipecat pipeline, against a local stand-in for Boson's speech WebSocket."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.metadata
import json
import socket
from array import array
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner
from websockets.asyncio.server import serve

import pipecat_boson.tts.tts as tts_module
from pipecat_boson.tts import BosonTTSService


# The codes Boson listed on 2026-12-07 when refusing language "en".
BOSON_LANGUAGES = set(
    "afr amh ara asm ast aze bak bel ben bos bul cat ceb ces ckb cmn cym dan deu ell eng epo est eus fas fin fra ful "
    "gle glg guj hat hau heb hin hrv hun hye ibo ind isl ita jav jpn kab kam kan kat kaz kea khm kin kir kor lat lav "
    "lin lit ltz lug luo mal mar mhr mkd mlt mon mri msa mya nan nep nld nor nso nya oci orm pan pol por pus ron rus "
    "slk slv sna snd som spa sqi srp swa swe tam tel tgk tgl tha tur uig ukr umb urd uzb vie wol xho yor yue zul".split()
)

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

    async def send_word_times(self, text, *pieces):
        """Time pieces of ``text`` 100 ms apart, sending each one twice, as Boson does."""

        end, entries = 0, []
        for index, piece in enumerate(pieces):
            start = text.index(piece, end)
            end = start + len(piece)
            times = {"start_ms": index * 100, "end_ms": None}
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
    tts = BosonTTSService(api_key="test-key", url=url, **kwargs)
    upstream, downstream = FrameRecorder(FrameDirection.UPSTREAM), FrameRecorder(FrameDirection.DOWNSTREAM)
    context = LLMContext()
    worker = PipelineWorker(Pipeline([upstream, tts, downstream, LLMAssistantAggregator(context)]))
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


def errors(bot):
    return [frame.error for frame in bot.upstream if isinstance(frame, ErrorFrame)]


def words(bot):
    """The words reported as spoken, in order."""

    return [frame.text for frame in bot.frames if isinstance(frame, TTSTextFrame)]


def remembered(bot):
    """What the LLM's context says the bot said."""

    return [message["content"] for message in bot.context.get_messages() if message["role"] == "assistant"]


def llm_reply(*pieces):
    return [LLMFullResponseStartFrame(), *map(LLMTextFrame, pieces), LLMFullResponseEndFrame()]


# Connecting


@pytest.mark.asyncio
async def test_start_names_the_model_and_leaves_the_rest_to_boson():
    boson = FakeBoson()
    async with talking_to(boson):
        assert boson.messages == [{"type": "start", "request": START}]
        assert boson.api_keys == ["Bearer test-key"]


@pytest.mark.asyncio
async def test_start_sends_the_settings_the_caller_gave():
    boson = FakeBoson()
    settings = BosonTTSService.Settings(voice="becky", language=Language.EN_US, extra={"normalize": False})
    async with talking_to(boson, settings=settings):
        assert boson.starts == [{**START, "voice": "becky", "language": "eng", "normalize": False}]


@pytest.mark.parametrize(
    ("language", "expected"),
    [(Language.EN, "eng"), (Language.PT_BR, "por"), ("en-GB", "eng"), ("zh", "cmn"), ("nb", "nor"), ("eng", "eng")],
)
def test_converts_the_language_to_bosons_code(language, expected):
    tts = BosonTTSService(api_key="test-key", settings=BosonTTSService.Settings(language=language))

    assert tts._start_request()["language"] == expected


def test_boson_accepts_every_code_in_the_language_table():
    assert set(tts_module.LANGUAGES.values()) <= BOSON_LANGUAGES


def test_reports_metrics():
    assert BosonTTSService(api_key="test-key").can_generate_metrics()


@pytest.mark.parametrize("how", ["end", "cancel"])
@pytest.mark.asyncio
async def test_closes_the_connection_when_the_pipeline_finishes(how):
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await (bot.say([EndFrame()]) if how == "end" else bot.worker.cancel())
        await asyncio.wait_for(bot.run, 10)

        await wait_until(lambda: boson.closed_by_client == [1000])


@pytest.mark.asyncio
async def test_an_ending_pipeline_finishes_speaking_first():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Goodbye."), EndFrame()])
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.speak(1)
        await asyncio.wait_for(bot.run, 10)

        assert heard(bot) == ["start", 1, "stop"]


# Speaking


@pytest.mark.asyncio
async def test_sends_an_llm_reply_as_it_is_written_and_speaks_it():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say(llm_reply("Hel", "lo", " there."))
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.messages[1:] == [
            {"type": "text", "text": "Hel"},
            {"type": "text", "text": "lo"},
            {"type": "text", "text": " there."},
            {"type": "flush"},
        ]
        assert heard(bot) == ["start", 1, "stop"]


@pytest.mark.asyncio
async def test_an_llm_response_that_says_nothing_still_ends():
    async with talking_to(FakeBoson()) as bot:
        await bot.say(llm_reply())
        await wait_until(lambda: any(isinstance(frame, LLMFullResponseEndFrame) for frame in bot.frames))


@pytest.mark.asyncio
async def test_sentence_mode_ends_each_sentence_with_a_space():
    boson = FakeBoson()
    async with talking_to(boson, text_aggregation_mode=TextAggregationMode.SENTENCE) as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.texts == ["Hello. "]


@pytest.mark.asyncio
async def test_audio_goes_to_the_oldest_unfinished_reply():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("One."), TTSSpeakFrame("Two.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.speak(1)
        await boson.speak(2)
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert heard(bot) == ["start", 1, "stop", "start", 2, "stop"]


@pytest.mark.asyncio
async def test_a_reply_that_another_cuts_into_is_still_spoken_in_full():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        start, sure, here, end = llm_reply("Sure.", " Here it is.")
        await bot.say([start, sure, TTSSpeakFrame("One moment."), here, end])
        await wait_until(lambda: boson.count("flush") == 3)
        assert boson.texts == ["Sure.", "One moment.", " Here it is."]
        for number in (1, 2, 3):
            await boson.speak(number)
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert heard(bot) == ["start", 1, 3, "stop", "start", 2, "stop"]


@pytest.mark.asyncio
async def test_joins_a_sample_split_across_two_messages():
    boson = FakeBoson(answers=False)
    audio = array("h", range(1, 481)).tobytes()
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: boson.count("flush") == 1)
        for part in (audio[:301], audio[301:500], audio[500:]):
            await boson.send_audio(part)
        await boson.send("flushed")
        await wait_until(lambda: "stop" in heard(bot))

        played = [frame for frame in bot.frames if isinstance(frame, TTSAudioRawFrame)]
        assert b"".join(frame.audio for frame in played) == audio
        assert {frame.sample_rate for frame in played} == {24000}


@pytest.mark.asyncio
async def test_a_half_sample_at_the_end_of_a_reply_does_not_reach_the_next():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("One."), TTSSpeakFrame("Two.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.send_audio(pcm(1) + b"\x01")
        await boson.send("flushed")
        await boson.speak(2)
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert heard(bot) == ["start", 1, "stop", "start", 2, "stop"]


@pytest.mark.asyncio
async def test_ignores_audio_that_no_reply_is_waiting_for():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await boson.speak(9)
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert heard(bot) == ["start", 1, "stop"]
        assert len(boson.starts) == 1


# Interruptions


@pytest.mark.asyncio
async def test_an_interruption_cancels_once_and_drops_the_leftover_audio():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Old."), TTSSpeakFrame("Also old.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.send_audio(pcm(1))
        await wait_until(lambda: 1 in heard(bot))

        await bot.say([InterruptionFrame(), TTSSpeakFrame("New.")])
        await wait_until(lambda: boson.count("flush") == 3)
        # Boson is still sending the old reply, half a sample at the end included, and finishes it.
        await boson.send_audio(pcm(1) + b"\x01")
        await boson.send("flushed")
        await boson.send("cancelled")
        await boson.speak(2)
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.count("cancel") == 1
        assert heard(bot) == ["start", 1, "start", 2, "stop"]


@pytest.mark.asyncio
async def test_drops_audio_until_boson_confirms_every_interruption():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        for count, text in enumerate(("First.", "Second."), start=1):
            await bot.say([TTSSpeakFrame(text)])
            await wait_until(lambda: boson.count("flush") == count)
            await bot.say([InterruptionFrame()])
            await wait_until(lambda: boson.count("cancel") == count)
        await bot.say([TTSSpeakFrame("Third.")])
        await wait_until(lambda: boson.count("flush") == 3)
        await boson.send("cancelled")
        await boson.send_audio(pcm(2))
        await boson.send("cancelled")
        await boson.speak(3)
        await wait_until(lambda: "stop" in heard(bot))

        assert [said for said in heard(bot) if said != "start"] == [3, "stop"]


@pytest.mark.asyncio
async def test_an_interruption_drops_a_half_sample():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Old.")])
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1) + b"\x01")
        await wait_until(lambda: 1 in heard(bot))
        await bot.say([InterruptionFrame(), TTSSpeakFrame("New.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.send("cancelled")
        await boson.speak(2)
        await wait_until(lambda: "stop" in heard(bot))

        assert heard(bot) == ["start", 1, "start", 2, "stop"]


@pytest.mark.asyncio
async def test_the_reply_after_an_unfinished_one_is_flushed_once():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        start, text, _ = llm_reply("This was nev")
        await bot.say([start, text])
        await wait_until(lambda: boson.texts)
        await bot.say([InterruptionFrame(), TTSSpeakFrame("New.")])
        await wait_until(lambda: boson.count("flush"))

        types = [message["type"] for message in boson.messages]
        assert types == ["start", "text", "cancel", "text", "flush"]


@pytest.mark.asyncio
async def test_an_interruption_after_a_reply_cancels_nothing():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("One.")])
        await wait_until(lambda: "stop" in heard(bot))
        await bot.say([InterruptionFrame(), TTSSpeakFrame("Two.")])
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert boson.count("cancel") == 0
        assert heard(bot) == ["start", 1, "stop", "start", 2, "stop"]


# Word times


def reports_words(test):
    """Run ``test`` in both text aggregation modes, where this Pipecat version reports words."""

    test = pytest.mark.parametrize("mode", [TextAggregationMode.TOKEN, TextAggregationMode.SENTENCE])(test)
    return pytest.mark.skipif(not tts_module.REPORT_WORDS, reason="needs pipecat-ai 1.13")(test)


@pytest.mark.parametrize(
    ("text", "piece", "word"),
    [
        ("Bravo, well done.", "Br", "Bravo,"),
        ("I don't know.", "don", "don't"),
        ("It's on Dec. 5th, OK?", "Dec. 5th", "Dec. 5th,"),
        ("The end", "end", "end"),
        ("你好，今天天气很好。", "你好", "你好，"),
        ("今天天气很好。", "天气", "天气"),
    ],
)
def test_finds_the_whole_word_a_piece_begins(text, piece, word):
    start = text.index(piece)

    assert tts_module.whole_word(text, start, start + len(piece)) == word


def test_reports_words_from_pipecat_1_13_on():
    major, minor, *_ = importlib.metadata.version("pipecat-ai").split(".")

    assert tts_module.REPORT_WORDS == ((int(major), int(minor)) >= (1, 13))


@reports_words
@pytest.mark.asyncio
async def test_reports_each_word_once_and_whole(mode, monkeypatch):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        reported, report = [], bot.tts.add_word_timestamps

        async def add_word_timestamps(word_times, *args, **kwargs):
            reported.extend(word_times)
            await report(word_times, *args, **kwargs)

        monkeypatch.setattr(bot.tts, "add_word_timestamps", add_word_timestamps)
        await bot.say(llm_reply("I", " don", "'t", " know", "."))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "I", "don", "t", "know")
        await boson.send("flushed")
        await wait_until(lambda: "stop" in heard(bot))

        assert reported == [("I", 0), ("don't", 0.1), ("know.", 0.3)]
        assert words(bot) == ["I", "don't", "know."]
        await wait_until(lambda: remembered(bot) == ["I don't know."])


@reports_words
@pytest.mark.asyncio
async def test_an_interrupted_reply_is_remembered_only_as_far_as_it_was_spoken(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("Your", " appointment", " is", " Thursday", ".", " Bring", " your", " ID", "."))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "Your", "appoint", "ment", "is")
        await wait_until(lambda: len(words(bot)) == 3)
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["Your appointment is"]


@reports_words
@pytest.mark.asyncio
async def test_words_go_to_the_reply_being_spoken(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say([TTSSpeakFrame("One two."), TTSSpeakFrame("Three four.")])
        await wait_until(lambda: boson.count("flush") == 2)
        for number, text in enumerate(boson.texts, start=1):
            await boson.send_audio(pcm(number))
            await boson.send_word_times(text, *text.strip(" .").split())
            await boson.send("flushed")
        await wait_until(lambda: heard(bot).count("stop") == 2)

        spoken = [(frame.context_id, frame.text) for frame in bot.frames if isinstance(frame, TTSTextFrame)]
        first, second = dict.fromkeys(context_id for context_id, _ in spoken)
        assert spoken == [(first, "One"), (first, "two."), (second, "Three"), (second, "four.")]


@reports_words
@pytest.mark.asyncio
async def test_an_interrupted_replys_late_words_do_not_reach_the_next(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say([TTSSpeakFrame("Some old words.")])
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await wait_until(lambda: 1 in heard(bot))
        await bot.say([InterruptionFrame(), TTSSpeakFrame("New words.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.send_word_times("Some old words.", "old", "words")
        await boson.send("cancelled")
        await boson.send_audio(pcm(2))
        await boson.send_word_times("New words.", "New", "words")
        await boson.send("flushed")
        await wait_until(lambda: "stop" in heard(bot))

        assert words(bot) == ["New", "words."]


@reports_words
@pytest.mark.asyncio
async def test_adds_no_spaces_to_a_script_without_them(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("你好", "，今天", "天气很好", "。我们去", "公园吧", "。"))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "你好", "今天", "天气")
        await wait_until(lambda: len(words(bot)) == 3)
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["你好，今天天气"]


@pytest.mark.asyncio
async def test_reports_no_words_before_pipecat_1_13(monkeypatch):
    monkeypatch.setattr(tts_module, "REPORT_WORDS", False)
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Hello there.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.starts == [{"model": "higgs-tts-3.1"}]
        assert "".join(words(bot)) == "Hello there."


# Problems


@pytest.mark.asyncio
async def test_reports_an_error_from_boson_and_keeps_going():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await boson.send("error", code="concurrency_limit_exceeded", message="too busy")
        await wait_until(lambda: errors(bot))
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert len(errors(bot)) == 1
        assert "concurrency_limit_exceeded: too busy" in errors(bot)[0]
        assert len(boson.starts) == 1


@pytest.mark.asyncio
async def test_a_reply_boson_is_slow_to_start_does_not_hold_up_the_next():
    boson = FakeBoson(answers=False)
    async with talking_to(boson, stop_frame_timeout_s=0.5) as bot:
        await bot.say([TTSSpeakFrame("Slow.")])
        await wait_until(lambda: boson.count("flush") == 1)
        await wait_until(lambda: not bot.tts.get_audio_contexts())  # Pipecat has given up on it.

        await bot.say([InterruptionFrame(), TTSSpeakFrame("Next.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.send_audio(pcm(1))
        await boson.send("cancelled")
        await boson.speak(2)
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.count("cancel") == 1
        assert heard(bot) == ["start", "start", 2, "stop"]


@pytest.mark.asyncio
async def test_reconnects_when_the_connection_drops():
    boson = FakeBoson(answers=False)
    async with talking_to(boson, settings=BosonTTSService.Settings(voice="becky")) as bot:
        await bot.say([TTSSpeakFrame("Lost.")])
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.sockets[0].close()
        await wait_until(lambda: len(boson.starts) == 2)
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.speak(2)
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.starts[1] == {**START, "voice": "becky"}
        assert [said for said in heard(bot) if said != "start"] == [2, "stop"]


@pytest.mark.parametrize("left_over", ["open reply", "half sample", "unconfirmed cancel"])
@pytest.mark.asyncio
async def test_a_new_connection_starts_clean(left_over):
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        start, text, end = llm_reply("Lost.")
        await bot.say([start, text] if left_over == "open reply" else [start, text, end])
        await wait_until(lambda: boson.texts)
        if left_over == "half sample":
            await boson.send_audio(pcm(1) + b"\x01")
            await wait_until(lambda: 1 in heard(bot))
        elif left_over == "unconfirmed cancel":
            await bot.say([InterruptionFrame()])
            await wait_until(lambda: boson.count("cancel"))
        await boson.sockets[0].close()
        await wait_until(lambda: len(boson.starts) == 2)
        before = len(boson.messages)

        await bot.say([InterruptionFrame(), TTSSpeakFrame("Hello.")])
        await wait_until(lambda: boson.messages[-1]["type"] == "flush" and len(boson.messages) > before)
        await boson.speak(2)
        await wait_until(lambda: "stop" in heard(bot))

        assert [message["type"] for message in boson.messages[before:]] == ["text", "flush"]
        assert heard(bot)[-2:] == [2, "stop"]


@pytest.fixture
def port():
    """A local port with nothing listening on it."""

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


@pytest.mark.asyncio
async def test_reports_a_failed_connection_and_tries_again_for_the_next_reply(port):
    boson = FakeBoson()
    async with running_pipeline(f"ws://127.0.0.1:{port}") as bot:
        await wait_until(lambda: errors(bot))
        assert "could not connect" in errors(bot)[0]

        async with serve(boson.handle, "127.0.0.1", port):
            await bot.say([TTSSpeakFrame("Hello.")])
            await wait_until(lambda: "stop" in heard(bot))

            assert heard(bot) == ["start", 1, "stop"]


# Settings changes and heartbeats


@pytest.mark.asyncio
async def test_a_new_voice_reconnects_once_the_current_reply_is_spoken():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        change = TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="becky"))
        await bot.say([TTSSpeakFrame("One."), change, TTSSpeakFrame("Two.")])
        await wait_until(lambda: boson.count("flush") == 1)
        await asyncio.sleep(0.2)
        assert len(boson.starts) == 1

        await boson.speak(1)
        await wait_until(lambda: boson.count("flush") == 2)
        await boson.speak(2)
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert boson.starts == [START, {**START, "voice": "becky"}]
        assert heard(bot) == ["start", 1, "stop", "start", 2, "stop"]


@pytest.mark.asyncio
async def test_a_new_voice_does_not_wait_for_a_reply_that_never_comes():
    boson = FakeBoson(answers=False)
    async with talking_to(boson, stop_frame_timeout_s=0.5) as bot:
        await bot.say([TTSSpeakFrame("Slow."), TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="becky"))])
        await wait_until(lambda: len(boson.starts) == 2)


@pytest.mark.asyncio
async def test_an_interruption_does_not_lose_a_new_voice():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("One."), TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="becky"))])
        await wait_until(lambda: boson.count("flush") == 1)
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: len(boson.starts) == 2)

        assert boson.starts[1]["voice"] == "becky"


@pytest.mark.asyncio
async def test_a_new_voice_in_the_middle_of_an_llm_reply_does_not_stall_it():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        start, one, two, end = llm_reply("One.", " Two.")
        await bot.say([start, one, TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="becky")), two, end])
        await wait_until(lambda: 2 in heard(bot))

        assert [said for said in heard(bot) if isinstance(said, int)] == [1, 2]
        assert len(boson.starts) == 2


@pytest.mark.asyncio
async def test_setting_the_same_voice_does_not_reconnect():
    boson = FakeBoson()
    voice = BosonTTSService.Settings(voice="becky")
    async with talking_to(boson, settings=voice) as bot:
        await bot.say([TTSUpdateSettingsFrame(delta=voice), TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert len(boson.starts) == 1


@pytest.mark.asyncio
async def test_heartbeats_keep_the_connection_open(monkeypatch):
    monkeypatch.setattr(tts_module, "HEARTBEAT_SECS", 0.05)
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await wait_until(lambda: boson.texts.count("") >= 2)
        await boson.sockets[0].close()
        await wait_until(lambda: len(boson.starts) == 2)
        sent = len(boson.texts)
        await wait_until(lambda: len(boson.texts) >= sent + 2)

        await bot.worker.cancel()
        await asyncio.wait_for(bot.run, 10)
        assert bot.tts._heartbeat_task is None


@pytest.mark.asyncio
async def test_heartbeats_survive_a_failed_connection(monkeypatch, port):
    monkeypatch.setattr(tts_module, "HEARTBEAT_SECS", 0.05)
    boson = FakeBoson()
    async with running_pipeline(f"ws://127.0.0.1:{port}") as bot:
        await wait_until(lambda: errors(bot))
        await asyncio.sleep(0.2)
        async with serve(boson.handle, "127.0.0.1", port):
            await bot.say([TTSSpeakFrame("Hello.")])
            await wait_until(lambda: "" in boson.texts)
