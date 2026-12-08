# ruff: noqa: CPY001
"""BosonTTSService reporting each word as it is spoken, so an interrupted reply is remembered only that far."""

from __future__ import annotations

import importlib.metadata

import pytest
from pipecat.frames.frames import InterruptionFrame, TTSSpeakFrame, TTSStartedFrame, TTSTextFrame
from pipecat.services.tts_service import TextAggregationMode
from tts_helpers import FakeBoson, heard, llm_reply, pcm, talking_to, wait_until

import pipecat_boson.tts.tts as tts_module


def words(bot):
    """The words reported as spoken, in order."""

    return [frame.text for frame in bot.frames if isinstance(frame, TTSTextFrame)]


def remembered(bot):
    """What the LLM's context says the bot said."""

    return [message["content"] for message in bot.context.get_messages() if message["role"] == "assistant"]


def reports_words(test):
    """Run ``test`` in both text aggregation modes, where this Pipecat version reports words."""

    test = pytest.mark.parametrize("mode", [TextAggregationMode.TOKEN, TextAggregationMode.SENTENCE])(test)
    return pytest.mark.skipif(not tts_module.REPORT_WORDS, reason="needs pipecat-ai 1.13")(test)


@pytest.fixture
def reported(monkeypatch):
    """The (word, seconds, context ID) of every word given to Pipecat."""

    calls, report = [], tts_module.BosonTTSService.add_word_timestamps

    async def add_word_timestamps(self, word_times, context_id=None, **kwargs):
        calls.extend((word, secs, context_id) for word, secs in word_times)
        await report(self, word_times, context_id, **kwargs)

    monkeypatch.setattr(tts_module.BosonTTSService, "add_word_timestamps", add_word_timestamps)
    return calls


@pytest.mark.parametrize(
    ("text", "piece", "word"),
    [
        ("Bravo, well done.", "Br", "Bravo,"),
        ("I don't know.", "don", "don't"),
        ("It's on Dec. 5th, OK?", "Dec. 5th", "Dec. 5th,"),
        ("The end", "end", "end"),
        ("The word 你好 means hello.", "你好", "你好"),
        ("我用 VS Code 写代码。", "写", "写代码。"),
        ("2024年很好。我们走吧。", "2024", "2024年很好。"),
        ("他说“你好。”就走了。再见。", "你好", "你好。”就走了。"),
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
async def test_reports_each_word_once_and_whole(mode, reported):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("I", " don", "'t", " know", "."))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "I", "don", "t", "know", start_ms=100)
        await boson.send("flushed")
        await wait_until(lambda: "stop" in heard(bot))

        context_id = next(frame.context_id for frame in bot.frames if isinstance(frame, TTSStartedFrame))
        assert reported == [("I", 0.1, context_id), ("don't", 0.2, context_id), ("know.", 0.4, context_id)]
        assert words(bot) == ["I", "don't", "know."]
        await wait_until(lambda: remembered(bot) == ["I don't know."])


@reports_words
@pytest.mark.asyncio
async def test_a_word_at_the_very_start_does_not_join_the_previous_reply(mode, reported):
    # Pipecat ends the previous reply just after its last word, which is when it starts timing this one.
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("Hello."))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "Hello", start_ms=0)
        await wait_until(lambda: reported)

        assert reported[0][1] > 0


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
async def test_keeps_the_spaces_when_scripts_are_mixed(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("The word", " 你好", " means", " hello", " in", " Chinese", "."))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "The", "word", "你好", "means", "hello", "in", "Chinese")
        await boson.send("flushed")
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["The word 你好 means hello in Chinese."]


@reports_words
@pytest.mark.asyncio
async def test_an_interrupted_chinese_reply_is_remembered_up_to_the_sentence_being_spoken(mode):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode) as bot:
        await bot.say(llm_reply("你好", "。今天", "天气很好", "。我们去", "公园吧", "。"))
        await wait_until(lambda: boson.count("flush") == 1)
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "你好", "今天", "天气")
        await wait_until(lambda: len(words(bot)) == 2)
        await bot.say([InterruptionFrame()])
        await wait_until(lambda: remembered(bot))

        assert remembered(bot) == ["你好。 今天天气很好。"]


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


@pytest.mark.skipif(not tts_module.REPORT_WORDS, reason="needs pipecat-ai 1.13")
@pytest.mark.asyncio
async def test_reports_the_words_of_a_reply_that_another_cuts_into():
    boson = FakeBoson(answers=False)
    async with talking_to(boson) as bot:
        start, sure, here, end = llm_reply("Sure.", " Here it is.")
        await bot.say([start, sure, TTSSpeakFrame("One moment."), here, end])
        await wait_until(lambda: boson.count("flush") == 3)
        for number, text in enumerate(boson.texts, start=1):
            await boson.send_audio(pcm(number))
            await boson.send_word_times(text, *text.strip(" .").split())
            await boson.send("flushed")
        await wait_until(lambda: heard(bot).count("stop") == 2)

        assert words(bot) == ["Sure.", "Here", "it", "is.", "One", "moment."]


@reports_words
@pytest.mark.asyncio
async def test_times_words_from_where_pipecat_resumes_after_a_long_pause(mode, reported):
    boson = FakeBoson(answers=False)
    async with talking_to(boson, text_aggregation_mode=mode, stop_frame_timeout_s=0.5) as bot:
        start, before, after, end = llm_reply("One moment. It", " opens at nine.")
        await bot.say([start, before])
        await wait_until(lambda: boson.texts)
        await boson.send_audio(pcm(1) * 100)  # 2 seconds
        await boson.send_word_times("One moment.", "One", "moment", start_ms=100)
        await wait_until(lambda: len(reported) == 2 and not bot.tts.get_audio_contexts())  # Pipecat stops waiting.

        await bot.say([after, end])
        await wait_until(lambda: "opens" in "".join(boson.texts) and bot.tts.get_audio_contexts())
        await boson.send_audio(pcm(1))
        await boson.send_word_times("".join(boson.texts), "opens", start_ms=2300)
        await wait_until(lambda: len(reported) == 3)

        # Only the end of this reply's own audio context moves its clock.
        await bot.tts.on_audio_context_completed("another reply")
        await boson.send_word_times("".join(boson.texts), "nine", start_ms=2500)
        await wait_until(lambda: len(reported) == 4)

        assert [(word, pytest.approx(secs)) for word, secs, _ in reported] == [
            ("One", 0.1),
            ("moment.", 0.2),
            ("opens", 0.3),
            ("nine.", 0.5),
        ]


@pytest.mark.asyncio
async def test_reports_no_words_before_pipecat_1_13(monkeypatch):
    monkeypatch.setattr(tts_module, "REPORT_WORDS", False)
    boson = FakeBoson()
    async with talking_to(boson) as bot:
        await bot.say([TTSSpeakFrame("Hello there.")])
        await wait_until(lambda: "stop" in heard(bot))

        assert boson.starts == [{"model": "higgs-tts-3.1"}]
        assert "".join(words(bot)) == "Hello there."
