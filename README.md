# Use Higgs Realtime and Higgs TTS with Pipecat

> Build low-latency voice agents with Higgs Realtime, Higgs TTS and
> [Pipecat](https://docs.pipecat.ai/).

The `pipecat-boson` package has Pipecat services for both:

* **`BosonRealtimeLLMService`** exposes Higgs Realtime as a speech-to-speech
  `LLMService`. It receives live audio or text, manages the conversation, calls
  tools, and streams audio or text responses. A voice pipeline does not need
  separate STT, LLM, and TTS services.
* **`BosonTTSService`** speaks with Higgs TTS, in a pipeline that has its own
  STT and LLM services. See [Use Higgs TTS](#use-higgs-tts). There is also an
  [HTTP version](#use-higgs-tts-over-http).

This integration is developed and maintained by [Boson AI](https://www.boson.ai/).

## Prerequisites

* Python 3.11 or newer.
* A [Boson API key](https://docs.boson.ai/authentication).
* Access to the Higgs Realtime API, to use `BosonRealtimeLLMService`.
* An existing Pipecat application with an audio transport.

> **Note:** Keep the Boson API key on the server. Never embed it in a browser
> or mobile client.

## Install the package

Install the package from PyPI:

```bash
uv add pipecat-boson
```

The equivalent `pip` command is `pip install pipecat-boson`.

The core service does not require WebRTC. Install the `webrtc` extra only when
you want to run the browser example or use Pipecat's WebRTC transport:

```bash
uv add "pipecat-boson[webrtc]"
```

To develop the package or run its included examples:

```bash
git clone https://github.com/boson-ai/pipecat-boson.git
cd pipecat-boson
uv sync --extra dev
```

To use a local checkout from another `uv` project:

```bash
uv add --editable ../pipecat-boson
```

The package supports `pipecat-ai>=1.4.0,<1.18`. CI tests it against Pipecat 1.4.0, 1.7.0, 1.8.0, 1.12.0, 1.13.0, 1.15.0, 1.16.0 and the newest 1.17 release.

## Configure the connection

The sections from here to [Use Higgs TTS](#use-higgs-tts) are about Higgs
Realtime.

Set the API key, WebSocket endpoint, and model ID in your server environment:

```bash
export BOSON_API_KEY=bai-xxxx
export BOSON_REALTIME_URL=wss://api.boson.ai/v1/realtime/
export BOSON_REALTIME_MODEL=higgs-realtime
```

Create the realtime service:

```python
import os

from pipecat_boson.realtime import BosonRealtimeLLMService

llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model=os.environ["BOSON_REALTIME_MODEL"],
    instructions="You are a concise and helpful voice assistant.",
)
```

## Add the service to a Pipecat pipeline

The following example assumes that `transport` is an existing Pipecat audio
transport:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.workers.runner import WorkerRunner


async def run_bot(transport, llm):
    from pipecat_boson.realtime import BosonMessagesAppendRelay

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        realtime_service_mode=True,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            # Keep run_llm for typed text / LLMMessagesAppendFrame past the aggregator.
            BosonMessagesAppendRelay(),
            user_aggregator,
            llm,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
        ),
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()
```

`realtime_service_mode=True` lets the context aggregators follow the
server-driven turn lifecycle. Do not add separate STT or TTS services around
`BosonRealtimeLLMService`.

Below `pipecat-ai` 1.17, place `BosonMessagesAppendRelay` immediately before the
user aggregator whenever the pipeline may receive typed text (Pipecat playground
/ RTVI `send-text`) or an application `LLMMessagesAppendFrame`. The aggregator
consumes append frames and only pushes an updated context when `run_llm` is
true; the relay forwards a `BosonMessagesAppendIntent` so the service still sees
`run_llm` and can reply (`run_llm=True`) or sync a note without interrupting
speech (`run_llm=False`). Without the relay those appends never reach the
service. From 1.17 the user aggregator passes appends on to the service itself
while it is in realtime mode (the default, or `realtime_service_mode=True`), and
the relay passes every frame through unchanged, so one pipeline works on both.
An append with `run_llm=True` cancels a reply in progress and is answered at
once, on 1.17 and, with the relay, below it.

Higgs Realtime takes no `system` messages in the conversation, so an appended
`system` or `developer` message reaches it as a `user` message, as Pipecat's
own adapters send any system message after the first. It is a note at that
point in the conversation. To change the behavior prompt itself during a call,
send a settings update with a new `system_instruction`, which replaces the
session's instructions.

Call `run_bot(transport, llm)` from your application's async entry point.

Higgs Realtime responds after server VAD detects the end of a user turn. If the
assistant should speak first, queue an `LLMRunFrame` after the client is ready,
as demonstrated by the included browser example.

## Run the browser example

From the repository checkout created above, copy the example environment file:

```bash
cp .env.example .env
```

Set `BOSON_API_KEY`, `BOSON_REALTIME_URL`, and `BOSON_REALTIME_MODEL` in
`.env`, then start the WebRTC example:

```bash
uv run --extra webrtc \
  python examples/pipecat_boson_realtime_agent.py \
    -t webrtc \
    --host 127.0.0.1 \
    --port 7860
```

Open `http://localhost:7860` and connect your microphone.

If WebRTC ICE cannot reach the server, use the WebSocket transport:

```bash
uv run --extra webrtc \
  python examples/pipecat_boson_realtime_agent.py \
    -t websocket \
    --host localhost \
    --port 7860
```

Select **WebSocket** in the page before connecting. Both commands use the
`webrtc` extra because it also installs the Pipecat runner used by the browser
example.

## Receive user transcripts

Set an input transcription model to receive finalized user transcripts as
Pipecat `TranscriptionFrame` objects:

```python
llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model=os.environ["BOSON_REALTIME_MODEL"],
    input_audio_transcription={
        "model": "higgs-stt-3.1",
        "language": "en",
    },
)
```

Omitting `input_audio_transcription`, passing `None` or `False`, or passing a
dictionary without a non-empty `model` suppresses client-facing user transcript
events.
Higgs Realtime still understands the audio and can respond.

To help the transcript get domain words right, such as product names and proper
nouns, pass them as `input_audio_transcription_keywords`:

```python
llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model=os.environ["BOSON_REALTIME_MODEL"],
    input_audio_transcription_model="higgs-stt-3.1",
    input_audio_transcription_keywords=["Boson AI", "Higgs", "Pomelo"],
)
```

Call `await llm.set_input_audio_transcription_keywords([...])` to replace the
list during a session; an empty list clears it. Higgs Realtime rejects a list
of more than 100 terms, or a term longer than 50 characters.

## Call Python functions

Declare an async Python function with typed arguments and return its result
through `result_callback`:

```python
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import FunctionCallParams


async def get_weather(
    params: FunctionCallParams,
    location: str,
) -> None:
    """Get the current weather for a location.

    Args:
        location: City or place name.
    """
    await params.result_callback(
        {
            "location": location,
            "condition": "sunny",
            "temperature_c": 22,
        }
    )


tools = [get_weather]

llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model=os.environ["BOSON_REALTIME_MODEL"],
    instructions="Use get_weather when the user asks about weather.",
    tools=tools,
)

context = LLMContext(tools=tools)
```

Pass the same tool list to the service and the context. The service advertises
and registers the handlers for the Higgs Realtime session, while
`LLMContext` keeps the tool definitions with the conversation state. After the
function completes, Higgs Realtime continues the response with its result.

### Time out or cancel a slow call

On an asynchronous model such as `higgs-realtime-1.5`, the model keeps talking
while a tool runs. Two of Pipecat's own tool options bound a call and let the
model stop it:

```python
llm.register_function(
    "search_flights",
    search_flights,
    cancel_on_interruption=False,
    timeout_secs=20,
    cancellable_by_llm=True,
)
```

The same options work in `@tool_options` on a direct function. The service's
`function_call_timeout_secs` sets the timeout of every tool that has none.

- **`timeout_secs`**: when the call runs past it, Higgs Realtime tells the
  model the call timed out, and the model usually tells the user and tries
  again. The tool keeps running, and a result that arrives later is still
  accepted, so a tool should be safe to run twice. Only an asynchronous model
  applies the timeout. Pipecat's own tool timer is not used with this service,
  so with any other model a tool runs until it returns.
- **`cancellable_by_llm=True`** (`pipecat-ai` 1.8 and later): the model can
  cancel a running call, for example when the user no longer needs it. The
  service then cancels that call's handler, which sees `asyncio.CancelledError`,
  and sends nothing more for it. A call still waiting for its turn
  (`run_in_parallel=False`) runs anyway, and its result is dropped. On
  `pipecat-ai` 1.4 to 1.7, pass
  `enable_async_tool_cancellation=True` to the service to make every tool with
  `cancel_on_interruption=False` cancellable.

Higgs Realtime gives the model its own `cancel_task` tool and tells it which
tools can be cancelled, so don't name a tool `cancel_task` or describe that
yourself. Pipecat's `cancel_<tool>` tools and cancellation instructions are not
sent. A tool registered after the session starts sends its options at once.

### Use server tools

Higgs Realtime runs some tools on its own servers, such as `web_search`.
Declare them next to your functions with `ToolsSchema`; there is no handler to
write and nothing to send back. Below `pipecat-ai` 1.14, import from
`pipecat.adapters.schemas.tools_schema` instead:

```python
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema

tools = ToolsSchema(
    standard_tools=[get_weather],
    custom_tools={AdapterType.OPENAI: [{"type": "web_search"}]},
)
```

The service ignores calls marked `executor: "server"`. Before a server tool
runs, the model says a short filler, or Higgs Realtime says "One moment." if
the model says nothing, and that reply ends. When the result is in, Higgs
Realtime starts a reply with it on its own. If the caller speaks first, the
result goes into the reply to them.

Higgs Realtime runs a tool itself whenever its name matches one of its server
tools, so give your own functions different names.

`web_search` can be narrowed with `allowed_domains` or `excluded_domains` (up
to five bare hosts such as `"example.com"`, not both) and a two-letter country
code. Searches are billed at $5 per 1,000.

```python
{"type": "web_search", "allowed_domains": ["weather.com"], "location": {"country": "US"}}
```

## Configure turn detection

Server VAD is enabled by default. It detects the end of the user's turn,
creates a response, and interrupts an active response when the user starts
speaking. Override its thresholds only when the default behavior does not fit
the application:

```python
turn_detection = {
    "type": "server_vad",
    "prefix_padding_ms": 300,
    "silence_duration_ms": 500,
    "threshold": 0.85,
}
```

Pass this dictionary as `turn_detection=turn_detection` when constructing the
service. For most voice agents, keep the default server VAD settings.

Higgs Realtime also supports OpenAI-compatible semantic VAD:

```python
semantic_turn_detection = {
    "type": "semantic_vad",
}

llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    turn_detection=semantic_turn_detection,
)
```

## Turn reasoning on or off

`higgs-realtime-1.5` thinks before it answers. Pass `reasoning_effort="off"` to
have it answer without reasoning, which shortens the wait for the first audio:

```python
llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model="higgs-realtime-1.5",
    reasoning_effort="off",
)
```

The values are `"on"` and `"off"`; OpenAI's effort levels are not accepted.
Call `await llm.set_reasoning_effort("on")` to change it during a session. The
change applies from the next response, and `None` restores the model's
default.

Leave `reasoning_effort` out for a model that does not reason, such as
`higgs-realtime`: it rejects either value, and the session does not start.

## Use text-only output

Pass `output_modalities=["text"]` when constructing the service. Text-only
sessions emit streamed `LLMTextFrame` objects and no audio frames.

The service supports exactly one session output modality: `["audio"]` or
`["text"]`. Mixed output modalities and per-response modality overrides are not
supported.

## Send an image

Call `send_image` to add an image to the conversation as a user message. Pass
the image as a data URI:

```python
import base64


async def show_image(llm, png_bytes: bytes) -> str:
    data = base64.b64encode(png_bytes).decode("ascii")
    return await llm.send_image(f"data:image/png;base64,{data}")
```

Only a base64 data URI of an image of at most 20 MB is accepted; anything else
raises `ValueError` before it is sent.

The image starts no response. The model sees it with the user's next turn.
`send_image` returns the id of the conversation item, and
`on_conversation_item_created` fires with that id once the image has been
added.

A model that takes no image input rejects the image. The rejection reaches
the pipeline as a non-fatal `ErrorFrame`, and the session continues.

`reset_conversation()` starts a new Higgs Realtime session and rebuilds the
conversation from Pipecat's context, which does not hold images sent this way.
Call `send_image` again after a reset if the model should still see the image.

## Stream camera or screen frames

When a transport delivers video to the service, Pipecat sends its frames to
Higgs Realtime as images, at most one a second. Pass `image_input_mode="video"`
so the model takes them as the frames of a video:

```python
llm = BosonRealtimeLLMService(
    url=os.environ["BOSON_REALTIME_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    model="higgs-realtime-1.5",
    image_input_mode="video",
)
```

A frame then takes much less context than a picture, and a response sees more
of the recent frames. The model gets less detail from each one, so keep the
default when a single picture has to be read closely. Call
`await llm.set_image_input_mode("video")` to change the mode during a session;
`None` restores the model's default.

Leave `image_input_mode` out for a model that takes no images, such as
`higgs-realtime`: it rejects either value, and the session does not start.
Such a model also rejects the frames themselves. The first rejection reaches
the pipeline as a non-fatal `ErrorFrame`, and the service then stops sending
video for the rest of the session and logs a warning.

## Handle session events

Use Pipecat service event handlers to observe the Higgs Realtime session
lifecycle:

```python
def register_session_handlers(llm):
    @llm.event_handler("on_session_created")
    async def on_session_created(service, event):
        print("Session:", event.session.id)

    @llm.event_handler("on_session_terminated")
    async def on_session_terminated(service, event_type, event):
        print("Session terminated:", event_type)
```

Call `register_session_handlers(llm)` before starting `WorkerRunner`. The
integration reports terminal session events but does not close the Pipecat
transport automatically.

Higgs Realtime does not signal the end of a call, so end it from your
application when the conversation is over.

Keep `on_session_created` handlers fast. Session setup waits for this handler
to return.

### If the connection drops

The service does not reconnect on its own, like Pipecat's OpenAI realtime
service. When Higgs Realtime closes the connection after one of the session
events above, or with a normal close, the service only logs it. Any other
close, such as close code `1012` when the server restarts, also reaches the
pipeline as a non-fatal `ErrorFrame`. Either way, nothing more reaches Higgs
Realtime. To continue the call, call `await llm.reset_conversation()`, which
opens a new session; otherwise, end the call. Images sent with `send_image` are
not carried over to the new session; see [Send an image](#send-an-image).

## Supported Higgs Realtime options

Connection options:

| Parameter | Default | Description |
| --- | --- | --- |
| `url` | Required | Higgs Realtime WebSocket endpoint. |
| `api_key` | Required for the hosted API | Boson API key sent as a Bearer token. |
| `model` | `"higgs-realtime"` | Realtime model ID sent when the session is configured. Fixed once the session starts: a change while connected is ignored with a warning. |

Optional session settings supported by Higgs Realtime:

| Parameter | Default | Description |
| --- | --- | --- |
| `voice` | Not set | Voice preset or voice ID used for audio output. When omitted, the server default is used. |
| `instructions` | Helpful assistant prompt | System instructions used to initialize the conversation. |
| `output_modalities` | `["audio"]` | Exactly `["audio"]` or `["text"]`. |
| `temperature` | Not set | Optional sampling temperature. When omitted, the server default is used. |
| `max_output_tokens` | `"inf"` | Maximum response tokens. Numeric values are capped at `4096`. |
| `tools` | Not set | Python functions or Pipecat-compatible tool definitions. |
| `tool_choice` | `"auto"` | Tool selection behavior used when tools are available. |
| `turn_detection` | Server VAD | OpenAI-compatible `server_vad` or `semantic_vad` configuration. |
| `input_audio_transcription` | Not set | Transcription dictionary. A non-empty `model` enables client-facing user transcript events. |
| `input_audio_transcription_model` | `""` | Convenience option for the transcription model. |
| `input_audio_transcription_language` | `None` | Convenience option for the transcription language. |
| `input_audio_transcription_keywords` | Not set | Words to bias the transcript toward, such as product names. |
| `input_audio_noise_reduction` | Not set | OpenAI-compatible `{"type": "near_field"}` or `{"type": "far_field"}` input noise reduction setting. The corresponding type string is also accepted. `None` or `False` turns it off. |
| `truncation` | `"auto"` | `"auto"` enables smart context summarization when the selected model publishes a context limit; `"disabled"` turns it off. |
| `reasoning_effort` | Not set | `"on"` or `"off"`: whether a reasoning model thinks before it answers. When omitted, the model's default is used. |
| `image_input_mode` | Not set | `"image"` or `"video"`: how images are given to the model. When omitted, the model's default is used. |

This Pipecat integration sends and receives 24 kHz PCM audio. Input audio at any
other rate, such as Pipecat's default 16 kHz, is converted to 24 kHz before it is sent.

## Use Higgs TTS

`BosonTTSService` speaks an LLM's replies with Higgs TTS 3.1. It sends the text
as the LLM writes it and plays the audio as it arrives. When the user
interrupts, it stops speaking, and the conversation context keeps only the words
the user heard. It needs only your Boson API key:

```python
import os

from pipecat_boson.tts import BosonTTSService

tts = BosonTTSService(
    api_key=os.environ["BOSON_API_KEY"],
    settings=BosonTTSService.Settings(voice="becky"),
)
```

Put it between the LLM and the transport's output:

```python
pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

If the connection drops, the service reconnects on its own. The rest of the
reply being spoken is lost.

### Run the TTS example

The example is a voice bot in the browser that uses OpenAI for speech-to-text
and the LLM. Copy `.env.example` to `.env`, set `BOSON_API_KEY` and
`OPENAI_API_KEY`, then start it:

```bash
uv run --extra webrtc \
  python examples/pipecat_boson_tts_agent.py \
    -t webrtc \
    --host 127.0.0.1 \
    --port 7860
```

Open `http://localhost:7860`, connect your microphone, and try talking over the
bot.

### Change the voice during a call

Queue a settings update with the settings to change:

```python
from pipecat.frames.frames import TTSUpdateSettingsFrame

await worker.queue_frame(TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="adam")))
```

Higgs TTS takes its settings only when a connection opens, so the service
reconnects to apply them. It lets Higgs TTS finish the current reply first.

### Use Higgs TTS over HTTP

`BosonTTSService` keeps a WebSocket open for the whole call.
`BosonHttpTTSService` makes an HTTP request for each sentence instead:

```python
import os

import aiohttp

from pipecat_boson.tts import BosonHttpTTSService

async with aiohttp.ClientSession() as session:
    tts = BosonHttpTTSService(
        api_key=os.environ["BOSON_API_KEY"],
        aiohttp_session=session,
        settings=BosonHttpTTSService.Settings(voice="becky"),
    )
    # Build and run the pipeline here, while the session is open.
```

| | `BosonTTSService` | `BosonHttpTTSService` |
| --- | --- | --- |
| Starts speaking | At the first break in the LLM's text, such as a comma | At the end of the LLM's first sentence |
| Holds a connection open | For the whole call | Only while generating speech |
| Counts against your [rate limit](https://docs.boson.ai/models/higgs-tts/streaming#limits-and-billing) | Once, when it connects | Once per sentence |
| Applies a new voice | By reconnecting, after the current reply | From the next sentence |

Use `BosonTTSService` unless you have more calls at once than Boson allows open
WebSockets.

### Supported Higgs TTS options

| Parameter | Default | Description |
| --- | --- | --- |
| `api_key` | Required | Boson API key sent as a Bearer token. |
| `url` | `"wss://api.boson.ai/v1/audio/speech/live"` | Higgs TTS WebSocket endpoint. |
| `text_aggregation_mode` | `TextAggregationMode.TOKEN` | `TOKEN` sends text as the LLM writes it, so speech starts sooner. `SENTENCE` waits for each full sentence. |
| `settings` | See below | Settings that can change during a call. |

`BosonHttpTTSService` takes `api_key`, `settings` and:

| Parameter | Default | Description |
| --- | --- | --- |
| `aiohttp_session` | Required | The `aiohttp.ClientSession` to make requests with. |
| `url` | `"https://api.boson.ai/v1/audio/speech"` | Higgs TTS HTTP endpoint. |

Fields of `Settings`, for both services:

| Field | Default | Description |
| --- | --- | --- |
| `model` | `"higgs-tts-3.1"` | Higgs TTS model ID. |
| `voice` | Not set | [Voice preset or voice ID](https://docs.boson.ai/models/higgs-tts/voices). Some presets work only with `higgs-tts-3.1`. When omitted, the server default is used. |
| `language` | Not set | Language of the text, such as `Language.EN` or `"en"`. When omitted, Higgs TTS works it out from the text. Leave it out if the text mixes languages. |
| `extra` | `{}` | Any other field of the [request](https://docs.boson.ai/api-reference/audio/create-a-speech), such as `{"normalize": False}`. |

Some things to know:

* Each pipeline running `BosonTTSService` holds one connection open, and Boson
  [limits how many](https://docs.boson.ai/models/higgs-tts/streaming#limits-and-billing)
  an API key can have.
* Before `pipecat-ai` 1.13, the services do not track which words were spoken.
  After an interruption, the conversation context can include text the user did
  not hear.
* With `BosonHttpTTSService`, a delivery
  [tag](https://docs.boson.ai/models/higgs-tts/tags) such as
  `<|emotion:elation|>` affects only the sentence it is in.
* An interrupted reply in Chinese or Japanese is kept up to the end of the
  sentence being spoken, instead of the last word.
* On `pipecat-ai` 1.4 to 1.6, the `TOKEN` mode of `BosonTTSService` splits the
  bot's transcript into pieces of words. Use `SENTENCE` there if you show or
  store the transcript.

## Next steps

* Learn about
  [Higgs Realtime](https://docs.boson.ai/models/higgs-realtime/overview) and
  [Higgs TTS](https://docs.boson.ai/models/higgs-tts/overview).
* Read the [Pipecat documentation](https://docs.pipecat.ai/).

## License

BSD-2-Clause. See [LICENSE](LICENSE).
