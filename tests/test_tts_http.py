# ruff: noqa: CPY001
"""BosonHttpTTSService in a real Pipecat pipeline, against a local stand-in for Boson's speech endpoint."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.metadata
import json
import re
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.transcriptions.language import Language
from tts_helpers import errors, heard, llm_reply, pcm, remembered, running, wait_until, words

import pipecat_boson.tts.tts as tts_module
from pipecat_boson.tts import BosonHttpTTSService


# What every request asks for, besides its text.
REQUEST = {"model": "higgs-tts-3.1", "response_format": "pcm", "stream": True, "timestamps": True}

PIPECAT_VERSION = tuple(map(int, importlib.metadata.version("pipecat-ai").split(".")[:2]))

needs_words = pytest.mark.skipif(not tts_module.REPORT_WORDS, reason="needs pipecat-ai 1.13")


def event(audio=None, **fields):
    """A line of Boson's response."""

    if audio is not None:
        fields["audio"] = {"data": base64.b64encode(audio).decode(), "sample_rate": 24000}
    return b"data: " + json.dumps(fields).encode() + b"\n\n"


def word_times(text, start_ms=100):
    """When each word of ``text`` starts: 100 ms apart, from ``start_ms``."""

    return [
        {"start_idx": word.start(), "end_idx": word.end(), "start_ms": start_ms + index * 100, "end_ms": None}
        for index, word in enumerate(re.finditer(r"\w+", text))
    ]


async def speak(response, number, text):
    """Answer the Nth request with a second of ``pcm(N)``, sending each word's time twice, as Boson does."""

    await response.write(event(pcm(number) * 50, timestamps=word_times(text)))
    await response.write(event(timestamps=word_times(text)))
    await response.write(b"data: [DONE]\n\n")


class FakeBoson:
    """A local speech endpoint, which answers each request with ``answer``."""

    def __init__(self, answer=speak, refuses=()):
        self.answer = answer
        self.refuses = refuses
        self.requests = []
        self.api_keys = []
        self.closed_early = []

    async def handle(self, request):
        self.requests.append(await request.json())
        self.api_keys.append(request.headers["Authorization"])
        number = len(self.requests)
        if not re.search(r"\w", re.sub(r"<\|.*?\|>", "", self.texts[-1])):
            return web.json_response({"error": {"message": "nothing to say"}}, status=400)
        if number in self.refuses:
            return web.json_response({"error": {"message": "try later"}}, status=500)
        response = web.StreamResponse()
        await response.prepare(request)
        try:
            await self.answer(response, number, self.texts[-1])
        except (asyncio.CancelledError, ConnectionError):
            self.closed_early.append(number)
            raise
        return response

    @property
    def texts(self):
        return [request["input"] for request in self.requests]


class RecordingTTSService(BosonHttpTTSService):
    """Keeps the (word, seconds) of every word given to Pipecat."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reported = []

    async def add_word_timestamps(self, word_times, *args, **kwargs):
        self.reported.extend((word, pytest.approx(secs)) for word, secs in word_times)
        await super().add_word_timestamps(word_times, *args, **kwargs)


@contextlib.asynccontextmanager
async def talking_to(boson, params=None, **kwargs):
    app = web.Application()
    app.router.add_post("/", boson.handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        url = str(server.make_url("/"))
        tts = RecordingTTSService(**{"api_key": "test-key", "aiohttp_session": session, "url": url, **kwargs})
        async with running(tts, **(params or {})) as bot:
            yield bot


# Speaking


@pytest.mark.asyncio
async def test_asks_for_each_sentence_and_speaks_them_as_one_reply():
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say(llm_reply("Hello", " there.", " How are", " you?"))
        await wait_until(lambda: remembered(bot))

        assert boson.requests == [{**REQUEST, "input": "Hello there."}, {**REQUEST, "input": "How are you?"}]
        assert boson.api_keys == ["Bearer test-key"] * 2
        assert heard(bot) == ["start", 1, 2, "stop"]
        assert remembered(bot) == ["Hello there. How are you?"]
        assert errors(bot) == []


@pytest.mark.asyncio
async def test_sends_the_settings_and_changes_them_from_the_next_sentence():
    boson = FakeBoson()
    extra = {"normalize": False, "stream": False}  # It always streams.
    settings = BosonHttpTTSService.Settings(voice="becky", language=Language.EN_US, extra=extra)
    async with talking_to(boson, settings=settings) as bot:
        new_voice = TTSUpdateSettingsFrame(delta=BosonHttpTTSService.Settings(voice="adam"))
        await bot.say([TTSSpeakFrame("Hello."), new_voice, TTSSpeakFrame("Hi.")])
        await wait_until(lambda: len(boson.requests) == 2)

        sent = {**REQUEST, "language": "eng", "normalize": False}
        assert boson.requests[0] == {**sent, "input": "Hello.", "voice": "becky"}
        assert boson.requests[1] == {**sent, "input": "Hi.", "voice": "adam"}


@pytest.mark.asyncio
async def test_joins_audio_split_at_any_byte():
    async def answer(response, number, text):
        stream = event(pcm(1)[:3]) + event(pcm(1)[3:])
        for start in range(0, len(stream), 100):
            await response.write(stream[start : start + 100])
            await asyncio.sleep(0.001)

    async with talking_to(FakeBoson(answer)) as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert b"".join(frame.audio for frame in bot.frames if isinstance(frame, TTSAudioRawFrame)) == pcm(1)


@pytest.mark.asyncio
async def test_reads_an_event_longer_than_aiohttp_allows_a_line():
    async def answer(response, number, text):
        await response.write(event(pcm(1) * 500))  # 10 seconds

    async with talking_to(FakeBoson(answer)) as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert sum(len(frame.audio) for frame in bot.frames if isinstance(frame, TTSAudioRawFrame)) == 480_000
        assert errors(bot) == []


@pytest.mark.asyncio
async def test_speaks_at_the_right_speed_on_a_phone_call():
    async with talking_to(FakeBoson(), params={"audio_out_sample_rate": 8000}) as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: "stop" in heard(bot))

        audio = [frame for frame in bot.frames if isinstance(frame, TTSAudioRawFrame)]
        assert {frame.sample_rate for frame in audio} == {8000}
        # Before 1.16, Pipecat loses a little of the end.
        assert sum(len(frame.audio) for frame in audio) / 2 / 8000 == pytest.approx(1.0, abs=0.05)


@pytest.mark.asyncio
async def test_an_llm_response_that_says_nothing_still_ends():
    async with talking_to(FakeBoson()) as bot:
        await bot.say(llm_reply())
        await wait_until(lambda: any(isinstance(frame, LLMFullResponseEndFrame) for frame in bot.frames))


@pytest.mark.asyncio
async def test_an_ending_pipeline_finishes_speaking_first():
    async with talking_to(FakeBoson()) as bot:
        await bot.say([*llm_reply("Goodbye."), EndFrame()])
        await asyncio.wait_for(bot.run, 10)

        assert heard(bot) == ["start", 1, "stop"]


@pytest.mark.asyncio
async def test_reports_how_many_characters_it_spoke():
    async with talking_to(FakeBoson(refuses=[2]), params={"enable_usage_metrics": True}) as bot:
        await bot.say([TTSSpeakFrame("Hello."), TTSSpeakFrame("Refused."), TTSSpeakFrame("Hi.")])
        await wait_until(lambda: heard(bot).count("stop") == 3)

        metrics = [data for frame in bot.frames if isinstance(frame, MetricsFrame) for data in frame.data]
        assert [data.value for data in metrics if isinstance(data, TTSUsageMetricsData)] == [6, 3]


# Interruptions and problems


@pytest.mark.asyncio
async def test_an_interruption_closes_the_request():
    async def answer(response, number, text):
        await response.write(event(pcm(number)))
        if number == 1:
            await asyncio.sleep(60)

    boson = FakeBoson(answer)
    async with talking_to(boson) as bot:
        await bot.say(llm_reply("Old.", " Never said."))
        await wait_until(lambda: 1 in heard(bot))
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: boson.closed_early == [1])
        await bot.say(llm_reply("New."))
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.texts == ["Old.", "New."]
        assert heard(bot) == ["start", 1, "start", 2, "stop"]
        assert errors(bot) == []


@pytest.mark.parametrize("ending", ["😀", "<|sfx:laughter|>"])
@pytest.mark.asyncio
async def test_does_not_ask_boson_to_say_nothing(ending):
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say(llm_reply("That is hilarious!", f" {ending}"))
        # Pipecat would wait 3 seconds for the rest of the audio.
        await wait_until(lambda: "stop" in heard(bot), timeout=2)

        assert boson.texts == ["That is hilarious!"]
        assert errors(bot) == []


@pytest.mark.asyncio
async def test_a_reply_whose_last_sentence_fails_ends_right_away():
    async with talking_to(FakeBoson(refuses=[2])) as bot:
        await bot.say(llm_reply("Hello there.", " How are you?"))
        # Pipecat would wait 3 seconds for the rest of the audio.
        await wait_until(lambda: "stop" in heard(bot), timeout=2)

        assert heard(bot) == ["start", 1, "stop"]


async def drop(response, number, text):
    await response.write(event(pcm(number)))
    if number == 1:
        raise ConnectionResetError
    await speak(response, number, text)


async def fail(response, number, text):
    if number == 1:
        await response.write(event(error={"message": "out of voice"}))
    else:
        await speak(response, number, text)


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ({"refuses": [1]}, "HTTP 500.*try later"),
        ({"answer": fail}, "out of voice"),
        ({"answer": drop}, "could not speak"),
    ],
    ids=["refused", "failed midway", "dropped midway"],
)
@pytest.mark.asyncio
async def test_reports_a_failed_request_and_speaks_the_next(problem, error):
    async with talking_to(FakeBoson(**problem)) as bot:
        await bot.say([TTSSpeakFrame("First.")])
        await wait_until(lambda: errors(bot))
        await bot.say([TTSSpeakFrame("Second.")])
        await wait_until(lambda: 2 in heard(bot))

        assert re.search(error, errors(bot)[0])


@pytest.mark.asyncio
async def test_reports_that_boson_cannot_be_reached():
    async with talking_to(FakeBoson(), url="http://127.0.0.1:1/") as bot:
        await bot.say([TTSSpeakFrame("Hello.")])
        await wait_until(lambda: errors(bot))

        assert "could not speak" in errors(bot)[0]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 9\r\n\r\nslow down", "HTTP 429: slow down"),
        (b"garbled\r\n\r\n", "could not speak: ClientResponseError"),
    ],
    ids=["refused", "garbled"],
)
@pytest.mark.asyncio
async def test_an_error_does_not_give_away_the_api_key(response, error, monkeypatch):
    # From 1.13 on, Pipecat's own error frame would hide the key.
    monkeypatch.setattr(tts_module, "ErrorFrame", SimpleNamespace)

    async def answer(reader, writer):
        await reader.read(4096)
        writer.write(response)
        writer.close()

    # An aiohttp error holds the request's headers, and raising for status makes one of a refusal.
    async with await asyncio.start_server(answer, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with aiohttp.ClientSession(raise_for_status=True) as session:
            tts = BosonHttpTTSService(api_key="test-key", aiohttp_session=session, url=url)
            [frame] = [frame async for frame in tts.run_tts("Hello.", "context")]

    assert error in frame.error
    assert "test-key" not in frame.error


# Words


@needs_words
@pytest.mark.asyncio
async def test_times_each_sentence_after_the_ones_before_it():
    async with talking_to(FakeBoson()) as bot:
        await bot.say(llm_reply("Hello there.", " How are you?", " Bye."))
        await wait_until(lambda: remembered(bot))

        first, second, third = (
            [("Hello", 0.1), ("there.", 0.2)],
            [("How", 1.1), ("are", 1.2), ("you?", 1.3)],
            [("Bye.", 2.1)],
        )
        assert bot.tts.reported == first + second + third
        assert words(bot) == ["Hello", "there.", "How", "are", "you?", "Bye."]


@needs_words
@pytest.mark.asyncio
async def test_times_each_reply_from_its_own_start():
    async with talking_to(FakeBoson()) as bot:
        await bot.say([*llm_reply("One."), *llm_reply("Two."), TTSSpeakFrame("Three.")])
        await wait_until(lambda: heard(bot).count("stop") == 3)

        assert bot.tts.reported == [("One.", 0.1), ("Two.", 0.1), ("Three.", 0.1)]


@pytest.mark.asyncio
async def test_forgets_the_replies_that_are_over():
    async with talking_to(FakeBoson()) as bot:
        for count in range(1, 4):
            await bot.say([TTSSpeakFrame("Hello.")])
            await wait_until(lambda: heard(bot).count("stop") == count and not bot.tts.get_audio_contexts())

        assert len(bot.tts._sentences) == 1


@needs_words
@pytest.mark.asyncio
async def test_an_interrupted_reply_is_remembered_only_as_far_as_it_was_spoken():
    async def answer(response, number, text):
        if number == 1:
            await speak(response, number, text)
        else:
            await response.write(event(pcm(number), timestamps=word_times("Bring your")))
            await asyncio.sleep(60)

    async with talking_to(FakeBoson(answer)) as bot:
        await bot.say(llm_reply("It is Thursday.", " Bring your ID."))
        await wait_until(lambda: words(bot)[-1:] == ["your"])
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["It is Thursday. Bring your"]


@needs_words
@pytest.mark.asyncio
async def test_times_the_rest_of_a_reply_that_another_cuts_into():
    async with talking_to(FakeBoson()) as bot:
        start, sure, here, end = llm_reply("Sure.", " Here it is.")
        await bot.say([start, sure, TTSSpeakFrame("One moment."), here, end])
        await wait_until(lambda: heard(bot).count("stop") == 2)

        times = dict(bot.tts.reported)
        assert (times["Sure."], times["One"], times["Here"]) == (0.1, 0.1, 1.1)


@needs_words
@pytest.mark.asyncio
async def test_times_the_reply_after_interrupted_speech_from_its_own_start():
    # After an interruption during uninterruptible speech, Pipecat gives the next reply the interrupted one's context ID.
    finish = asyncio.Event()

    async def answer(response, number, text):
        await response.write(event(pcm(number)))
        if number == 2:
            await finish.wait()
        await speak(response, number, text)

    async with talking_to(FakeBoson(answer)) as bot:
        start, text, _ = llm_reply("Old. Never")
        uninterruptible = TTSSpeakFrame("Please hold.")
        uninterruptible.interruptible = False
        await bot.say([start, text, uninterruptible])
        await wait_until(lambda: len(bot.tts.reported) == 1 and len(bot.tts._sentences) == 2)
        await bot.say([InterruptionFrame()])
        await asyncio.sleep(0.1)
        finish.set()
        await bot.say(llm_reply("New."))
        await wait_until(lambda: "New." in dict(bot.tts.reported))

        assert bot.tts.reported[-1] == ("New.", 0.1)


@needs_words
@pytest.mark.asyncio
async def test_times_words_from_where_pipecat_resumes_after_a_long_pause_by_the_llm():
    async with talking_to(FakeBoson(), stop_frame_timeout_s=0.5) as bot:
        start, before, after, end = llm_reply("One moment. It", " opens. Bye.")
        await bot.say([start, before])
        await wait_until(lambda: bot.tts.reported and not bot.tts.get_audio_contexts())  # Pipecat stops waiting.
        await bot.say([after, end])
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert bot.tts.reported[-3:] == [("It", 0.1), ("opens.", 0.2), ("Bye.", 1.1)]


@needs_words
@pytest.mark.asyncio
async def test_times_words_after_a_long_pause_by_boson():
    resume = asyncio.Event()

    async def answer(response, number, text):
        if number > 1:
            return await speak(response, number, text)
        await response.write(event(pcm(1) * 50, timestamps=word_times("One")))
        await resume.wait()
        await response.write(event(pcm(1) * 50, timestamps=word_times("One moment", start_ms=1200)))

    async with talking_to(FakeBoson(answer), stop_frame_timeout_s=0.5) as bot:
        await bot.say(llm_reply("One moment.", " Bye."))
        await wait_until(lambda: bot.tts.reported)
        if PIPECAT_VERSION >= (1, 18):  # Pipecat waits for a request to finish.
            await asyncio.sleep(1)
            stops, times = 1, [0.1, 1.3, 2.1]
        else:  # Pipecat stops waiting, and times the rest from where it resumes.
            await wait_until(lambda: not bot.tts.get_audio_contexts())
            stops, times = 2, [0.1, 0.3, 1.1]
        resume.set()
        await wait_until(lambda: heard(bot).count("stop") == stops)

        assert bot.tts.reported == list(zip(["One", "moment.", "Bye."], times))


@needs_words
@pytest.mark.asyncio
async def test_keeps_the_spaces_when_scripts_are_mixed():
    async with talking_to(FakeBoson()) as bot:
        await bot.say(llm_reply("The word 你好 means hello.", " 我用 VS Code 写代码。"))
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["The word 你好 means hello. 我用 VS Code 写代码。"]


@pytest.mark.asyncio
async def test_reports_whole_sentences_before_pipecat_1_13(monkeypatch):
    monkeypatch.setattr(tts_module, "REPORT_WORDS", False)
    async with talking_to(FakeBoson()) as bot:
        await bot.say(llm_reply("Hello there.", " How are you?"))
        await wait_until(lambda: "stop" in heard(bot))

        assert bot.tts.reported == []
        assert words(bot) == ["Hello there.", "How are you?"]
