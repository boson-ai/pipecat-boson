# ruff: noqa: CPY001
"""Higgs text-to-speech for Pipecat pipelines.

Takes text frames and outputs audio frames. ``BosonTTSService`` keeps one WebSocket open to
Boson; ``BosonHttpTTSService`` makes one HTTP request per sentence.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import aiohttp
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode, TTSService, WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts
from websockets.asyncio.client import connect as websocket_connect
from websockets.protocol import State


SAMPLE_RATE = 24000  # Boson's audio is always 24 kHz.
HEARTBEAT_SECS = 60  # Boson closes a connection that is idle for about 5 minutes.

# Pipecat's language codes and the three-letter codes Boson takes instead.
# fmt: off
LANGUAGES = {
    "af": "afr", "am": "amh", "ar": "ara", "as": "asm", "az": "aze", "ba": "bak", "be": "bel", "bg": "bul",
    "bn": "ben", "bs": "bos", "ca": "cat", "cs": "ces", "cy": "cym", "da": "dan", "de": "deu", "el": "ell",
    "en": "eng", "eo": "epo", "es": "spa", "et": "est", "eu": "eus", "fa": "fas", "ff": "ful", "fi": "fin",
    "fil": "tgl", "fr": "fra", "ga": "gle", "gl": "glg", "gu": "guj", "ha": "hau", "he": "heb", "hi": "hin",
    "hr": "hrv", "ht": "hat", "hu": "hun", "hy": "hye", "id": "ind", "ig": "ibo", "is": "isl", "it": "ita",
    "ja": "jpn", "jv": "jav", "jw": "jav", "ka": "kat", "kk": "kaz", "km": "khm", "kn": "kan", "ko": "kor",
    "ky": "kir", "la": "lat", "lb": "ltz", "lg": "lug", "ln": "lin", "lt": "lit", "lv": "lav", "mi": "mri",
    "mk": "mkd", "ml": "mal", "mn": "mon", "mr": "mar", "ms": "msa", "mt": "mlt", "my": "mya", "nb": "nor",
    "ne": "nep", "nl": "nld", "nn": "nor", "no": "nor", "ny": "nya", "oc": "oci", "pa": "pan", "pl": "pol",
    "ps": "pus", "pt": "por", "ro": "ron", "ru": "rus", "sd": "snd", "sk": "slk", "sl": "slv", "sn": "sna",
    "so": "som", "sq": "sqi", "sr": "srp", "sv": "swe", "sw": "swa", "ta": "tam", "te": "tel", "tg": "tgk",
    "th": "tha", "tl": "tgl", "tr": "tur", "ug": "uig", "uk": "ukr", "ur": "urd", "uz": "uzb", "vi": "vie",
    "wo": "wol", "xh": "xho", "yo": "yor", "zh": "cmn", "zu": "zul",
}
# fmt: on

# Whether to report each word as it is spoken. Before pipecat-ai 1.13, doing so would lose the
# end of an LLM response that says nothing, such as a tool call.
REPORT_WORDS = hasattr(WebsocketTTSService, "_handle_llm_response_end")

# Where a word ends: at a space, or at the end of a Chinese or Japanese sentence.
WORD_END = re.compile(r"\s|(?<=[。！？])(?=\w)")

# A tag that tells Boson how to speak, such as ``<|sfx:laughter|>``.
CONTROL_TAG = re.compile(r"<\|.*?\|>")


@dataclass
class _Reply:
    """A reply, or over HTTP one sentence of it, that Boson is to speak."""

    context_id: str
    text: str = ""  # What we have sent to Boson.
    spoken: int = 0  # How many characters of it we have reported to Pipecat.
    audio_secs: float = 0.0  # How much audio we have received.
    clock_start: float = 0.0  # Where in that audio Pipecat's clock for the words starts.


def whole_word(text: str, start: int, end: int) -> str:
    """Extend the piece ``text[start:end]`` to the end of its word."""
    match = WORD_END.search(text, end)
    return text[start : match.start() if match else len(text)]


def boson_language(language: str) -> str:
    """Convert Pipecat's language code, such as ``en-US``, to Boson's, such as ``eng``."""
    code = language.split("-")[0]
    return LANGUAGES.get(code, code)


def boson_request(settings: TTSSettings, **fields) -> dict[str, Any]:
    """Build a request from the settings and ``fields``, leaving out any that are ``None``."""
    request = {"model": settings.model, "voice": settings.voice, "language": settings.language}
    request = {**request, **settings.extra, **fields}
    return {key: value for key, value in request.items() if value is not None}


def new_words(reply: _Reply, entries: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """Return the words Boson has not timed before, and when each starts on Pipecat's clock."""
    words = []
    for entry in entries:
        # Boson sends most entries twice and splits some words. Report each word once, whole.
        if entry["start_idx"] < reply.spoken:
            continue
        word = whole_word(reply.text, entry["start_idx"], entry["end_idx"])
        reply.spoken = entry["start_idx"] + len(word)
        # At 0 seconds, Pipecat would put the word in the previous reply.
        words.append((word, max(entry["start_ms"] / 1000 - reply.clock_start, 0.001)))
    return words


async def read_events(stream: aiohttp.StreamReader) -> AsyncGenerator[dict[str, Any], None]:
    """Yield the events in a streamed HTTP response."""
    # Reading by line would fail on a long one: aiohttp allows 128 KB, about 2 seconds of audio.
    buffer = b""
    async for chunk in stream.iter_any():
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data: {"):
                yield json.loads(line.removeprefix(b"data: "))


class BosonTTSService(WebsocketTTSService):
    """Speaks text with Boson's Higgs TTS."""

    Settings = TTSSettings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.boson.ai/v1/audio/speech/live",
        text_aggregation_mode: TextAggregationMode = TextAggregationMode.TOKEN,
        settings: Settings | None = None,
        **kwargs,
    ):
        default_settings = self.Settings(model="higgs-tts-3.1", voice=None, language=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            text_aggregation_mode=text_aggregation_mode,
            # In token mode, Pipecat 1.4 would add the space after every token, splitting words.
            append_trailing_space=text_aggregation_mode == TextAggregationMode.SENTENCE,
            push_start_frame=True,
            push_text_frames=not REPORT_WORDS,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._receive_task = None
        # Replies Boson still owes us audio for, oldest first.
        self._replies: deque[_Reply] = deque()
        # The reply we are still sending text for.
        self._open_reply: str | None = None
        self._half_sample = b""
        self._pending_cancels = 0
        self._heartbeat_task = None

    def can_generate_metrics(self) -> bool:
        """Turn on Pipecat's latency and usage metrics."""
        return True

    async def start(self, frame: StartFrame):
        """Connect to Boson when the pipeline starts."""
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Disconnect once everything queued has been spoken."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Disconnect right away."""
        await super().cancel(frame)
        await self._disconnect()

    async def _connect(self):
        await super()._connect()

        await self._connect_websocket()

        if self._websocket and (self._receive_task is None or self._receive_task.done()):
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))
        if self._heartbeat_task is None:
            self._heartbeat_task = self.create_task(self._send_heartbeats())

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        if self._heartbeat_task:
            await self.cancel_task(self._heartbeat_task)
            self._heartbeat_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        if self._websocket and self._websocket.state is State.OPEN:
            return
        try:
            self._websocket = await websocket_connect(
                self._url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                max_size=None,
            )
            self._replies.clear()
            self._open_reply = None
            self._half_sample = b""
            self._pending_cancels = 0
            await self._send("start", request=self._start_request())
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            await self.push_error_frame(ErrorFrame(error=f"{self} could not connect: {e}", exception=e))
            await self._call_event_handler("on_connection_error", str(e))

    async def _disconnect_websocket(self):
        if not self._websocket:
            return

        await self.stop_all_metrics()
        await self._websocket.close()
        self._websocket = None
        await self._call_event_handler("on_disconnected")

    def _start_request(self) -> dict[str, Any]:
        return boson_request(self._settings, timestamps=REPORT_WORDS or None)

    async def _send(self, message_type: str, **fields):
        if not self._websocket:
            raise ConnectionError("not connected to Boson")
        await self._websocket.send(json.dumps({"type": message_type, **fields}))

    async def _receive_messages(self):
        if not self._websocket:
            return
        async for message in self._websocket:
            await self._handle_event(json.loads(message))

    async def _handle_event(self, event: dict[str, Any]):
        event_type = event["type"]
        if event_type == "error":
            await self.push_error_frame(ErrorFrame(error=f"{self} {event['code']}: {event['message']}"))
        elif event_type == "cancelled":
            self._pending_cancels -= 1
            self._half_sample = b""
        elif self._pending_cancels or not self._replies:
            return  # From an interrupted reply, or no reply is waiting for it.
        elif event_type == "audio":
            await self._handle_audio(base64.b64decode(event["data"]))
        elif event_type == "timestamps":
            await self._handle_timestamps(event["entries"])
        elif event_type == "flushed":
            await self._finish_reply()

    async def _handle_audio(self, audio: bytes):
        # Each sample is 2 bytes. If the audio ends halfway through one, keep that byte for next time.
        audio = self._half_sample + audio
        end = len(audio) - len(audio) % 2
        self._half_sample = audio[end:]

        reply = self._replies[0]
        reply.audio_secs += end / 2 / SAMPLE_RATE
        frame = TTSAudioRawFrame(audio[:end], SAMPLE_RATE, 1, context_id=reply.context_id)
        await self.append_to_audio_context(reply.context_id, frame)

    async def _handle_timestamps(self, entries: list[dict[str, Any]]):
        reply = self._replies[0]
        await self.add_word_timestamps(new_words(reply, entries), reply.context_id)

    async def _finish_reply(self):
        context_id = self._replies.popleft().context_id
        self._half_sample = b""
        if any(reply.context_id == context_id for reply in self._replies):
            return  # A TTSSpeakFrame cut into this reply, and the rest of it is still to come.
        await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
        await self.remove_audio_context(context_id)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        try:
            if context_id != self._open_reply:
                await self._begin_reply(context_id)
            self._replies[-1].text += text
            await self._send("text", text=text)
            await self.start_tts_usage_metrics(text)
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"{self} could not send text: {e}", exception=e)

    async def _begin_reply(self, context_id: str):
        # End the previous reply if it is still open: a TTSSpeakFrame can cut into an LLM reply.
        await self.flush_audio()
        # Pipecat reconnects by itself until it gives up. After that, each new reply tries again.
        if self._receive_task is None or self._receive_task.done():
            await self._connect()
        # Pipecat gives up on a reply after 3 seconds without audio. Don't make this one wait behind it.
        if self._replies and not self._is_waiting_for_audio():
            await self._cancel_replies()
        self._replies.append(_Reply(context_id))
        self._open_reply = context_id

    def _is_waiting_for_audio(self) -> bool:
        return any(self.audio_context_available(reply.context_id) for reply in self._replies)

    async def flush_audio(self, context_id: str | None = None):
        """Tell Boson the reply is complete."""
        if self._open_reply is None:
            return
        self._open_reply = None
        try:
            await self._send("flush")
        except Exception as e:
            logger.error(f"{self} could not send flush: {e}")

    async def on_audio_context_completed(self, context_id: str):
        """Follow Pipecat's clock, which restarts if it stops waiting for a reply that then goes on."""
        for reply in self._replies:
            if reply.context_id == context_id:
                reply.clock_start = reply.audio_secs
        await super().on_audio_context_completed(context_id)

    async def on_audio_context_interrupted(self, context_id: str):
        """Stop Boson's speech when the user interrupts"""
        await self.stop_all_metrics()
        if self._replies:
            await self._cancel_replies()
        await super().on_audio_context_interrupted(context_id)

    async def _cancel_replies(self):
        self._replies.clear()
        self._open_reply = None
        self._pending_cancels += 1
        try:
            await self._send("cancel")
        except Exception as e:
            logger.error(f"{self} could not send cancel: {e}")

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Change the model, voice or language by reconnecting, once Boson has finished speaking."""
        changed = await super()._update_settings(delta)
        if changed:
            await self.flush_audio()
            while self._is_waiting_for_audio():
                await asyncio.sleep(0.05)
            await self._disconnect()
            await self._connect()
        return changed

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert Pipecat's language code to Boson's."""
        return boson_language(language)

    async def _send_heartbeats(self):
        while True:
            await asyncio.sleep(HEARTBEAT_SECS)
            try:
                await self._send("text", text="")
            except Exception as e:
                logger.debug(f"{self} could not send heartbeat: {e}")


class BosonHttpTTSService(TTSService):
    """Speaks text with Boson's Higgs TTS, making one HTTP request per sentence."""

    Settings = TTSSettings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        url: str = "https://api.boson.ai/v1/audio/speech",
        settings: Settings | None = None,
        **kwargs,
    ):
        default_settings = self.Settings(model="higgs-tts-3.1", voice=None, language=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=not REPORT_WORDS,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._session = aiohttp_session
        self._url = url
        # The latest sentence of each reply.
        self._sentences: dict[str, _Reply] = {}

    def can_generate_metrics(self) -> bool:
        """Turn on Pipecat's latency and usage metrics."""
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        # Boson rejects text with nothing to say, such as an emoji.
        if not any(char.isalnum() for char in CONTROL_TAG.sub("", text)):
            return
        request = boson_request(self._settings, input=text, response_format="pcm", stream=True, timestamps=True)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            # Handle the status here, even if the session is set to raise an error for it.
            async with self._session.post(
                self._url, json=request, headers=headers, raise_for_status=False
            ) as response:
                if response.status != 200:
                    yield ErrorFrame(error=f"{self} got HTTP {response.status}: {await response.text()}")
                    return
                await self.start_tts_usage_metrics(text)
                audio = self._receive_audio(response, self._begin_sentence(text, context_id))
                async for frame in self._stream_audio_frames_from_iterator(
                    audio, in_sample_rate=SAMPLE_RATE, context_id=context_id
                ):
                    yield frame
        except Exception as e:
            # Don't use repr: an aiohttp error's has the API key.
            yield ErrorFrame(error=f"{self} could not speak: {type(e).__name__}: {e}", exception=e)

    def _begin_sentence(self, text: str, context_id: str) -> _Reply:
        # Boson times each sentence from its own start, but Pipecat from the start of the reply.
        previous = self._sentences.get(context_id, _Reply(context_id))
        sentence = _Reply(context_id, text, clock_start=previous.clock_start - previous.audio_secs)
        # Forget the replies that are over.
        self._sentences = {key: value for key, value in self._sentences.items() if self.audio_context_available(key)}
        self._sentences[context_id] = sentence
        return sentence

    async def _receive_audio(self, response: aiohttp.ClientResponse, sentence: _Reply) -> AsyncGenerator[bytes, None]:
        """Yield the audio in Boson's response, and report its words to Pipecat."""
        async for event in read_events(response.content):
            if "error" in event:
                raise RuntimeError(event["error"])
            if "audio" in event:
                audio = base64.b64decode(event["audio"]["data"])
                sentence.audio_secs += len(audio) / 2 / SAMPLE_RATE
                yield audio
            if REPORT_WORDS:
                words = new_words(sentence, event.get("timestamps", []))
                await self.add_word_timestamps(words, sentence.context_id)

    async def on_audio_context_completed(self, context_id: str):
        """Follow Pipecat's clock, which restarts if it stops waiting for a reply that then goes on."""
        if sentence := self._sentences.get(context_id):
            sentence.clock_start = sentence.audio_secs
        await super().on_audio_context_completed(context_id)

    async def on_audio_context_interrupted(self, context_id: str):
        """Forget the reply, because Pipecat can use its context ID again."""
        self._sentences.pop(context_id, None)
        await super().on_audio_context_interrupted(context_id)

    async def flush_audio(self, context_id: str | None = None):
        """End the reply. If its last sentence had no audio, Pipecat would wait 3 seconds first."""
        await self.remove_audio_context(context_id)

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert Pipecat's language code to Boson's."""
        return boson_language(language)
