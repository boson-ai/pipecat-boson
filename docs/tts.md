# Higgs TTS

`BosonTTSService` speaks an LLM's replies with Higgs TTS 3.1. It sends the text
as the LLM writes it and plays the audio as it arrives. When the user
interrupts, it stops speaking, and the conversation context keeps only the words
the user heard.

To install the package or run the example, see the [README](../README.md).

* [Add the service to a Pipecat pipeline](#add-the-service-to-a-pipecat-pipeline)
* [Change the voice during a call](#change-the-voice-during-a-call)
* [Use HTTP instead of a WebSocket](#use-http-instead-of-a-websocket)
* [Options](#options)
* [Good to know](#good-to-know)

## Add the service to a Pipecat pipeline

The service needs only your Boson API key:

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

For a complete bot, see the
[example](../examples/pipecat_boson_tts_agent.py).

## Change the voice during a call

Queue a settings update with the settings to change:

```python
from pipecat.frames.frames import TTSUpdateSettingsFrame

await worker.queue_frame(TTSUpdateSettingsFrame(delta=BosonTTSService.Settings(voice="adam")))
```

Higgs TTS takes its settings only when a connection opens, so the service
reconnects to apply them. It lets Higgs TTS finish the current reply first.

## Use HTTP instead of a WebSocket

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

## Options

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

## Good to know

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
