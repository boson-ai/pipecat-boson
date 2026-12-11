# pipecat-boson

[![PyPI](https://img.shields.io/pypi/v/pipecat-boson)](https://pypi.org/project/pipecat-boson/)
[![CI](https://github.com/boson-ai/pipecat-boson/actions/workflows/ci.yml/badge.svg)](https://github.com/boson-ai/pipecat-boson/actions/workflows/ci.yml)

Build voice agents with [Boson AI](https://www.boson.ai/)'s speech models and
[Pipecat](https://docs.pipecat.ai/). Boson AI develops and maintains this
package.

| Service | What it does |
| --- | --- |
| [`BosonRealtimeLLMService`](https://github.com/boson-ai/pipecat-boson/blob/main/docs/realtime.md) | Listens, thinks and speaks with Higgs Realtime. It replaces separate speech-to-text, LLM and text-to-speech services. |
| [`BosonTTSService`](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md) | Speaks with Higgs TTS. You choose the speech-to-text and LLM services. |
| [`BosonHttpTTSService`](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md#use-http-instead-of-a-websocket) | Does the same over HTTP, for when you have more calls at once than Boson allows open WebSockets. |

## Install

```bash
uv add "pipecat-boson[webrtc]"
```

Or use `pip install "pipecat-boson[webrtc]"`. The `webrtc` extra lets you talk
to your bot in a browser; leave it out if you use another transport.

You need Python 3.11 or newer and a
[Boson API key](https://docs.boson.ai/authentication). The package works with
`pipecat-ai` 1.4 to 1.18.

## Talk to Higgs Realtime

Save this as `bot.py`:

```python
import os

from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.runner.run import main
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_boson.realtime import BosonRealtimeLLMService


async def bot(runner_args):
    transport = await create_transport(
        runner_args,
        {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)},
    )

    llm = BosonRealtimeLLMService(
        url="wss://api.boson.ai/v1/realtime/",
        api_key=os.environ["BOSON_API_KEY"],
        instructions="You are a friendly voice assistant. Keep your replies short.",
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        LLMContext(),
        realtime_service_mode=True,
    )
    pipeline = Pipeline(
        [
            transport.input(),
            user_aggregator,
            llm,
            transport.output(),
            assistant_aggregator,
        ]
    )
    worker = PipelineWorker(pipeline)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        await worker.queue_frames([LLMRunFrame()])  # The bot speaks first.

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    main()
```

Run it, then open <http://localhost:7860> and connect your microphone:

```bash
export BOSON_API_KEY=bai-xxxx
uv run bot.py -t webrtc
```

Keep the API key on your server. Never put it in a browser or mobile app.

The [Higgs Realtime guide](https://github.com/boson-ai/pipecat-boson/blob/main/docs/realtime.md)
covers transcripts, function calling, turn detection, images and more.

## Speak with Higgs TTS

Use `BosonTTSService` as the text-to-speech service in your pipeline:

```python
import os

from pipecat_boson.tts import BosonTTSService

tts = BosonTTSService(
    api_key=os.environ["BOSON_API_KEY"],
    settings=BosonTTSService.Settings(voice="becky"),
)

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

* When the user interrupts, the bot stops, and the conversation keeps only the
  words they heard.
* Every word is [timed as it is spoken](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md#get-word-timestamps),
  which you can use for captions.
* Your LLM can add [emotions and sounds](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md#add-emotions-and-sounds),
  such as laughter.
* You can [choose from many voices](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md#choose-a-voice),
  or use your own, and change it during a call.

The [Higgs TTS guide](https://github.com/boson-ai/pipecat-boson/blob/main/docs/tts.md)
covers these, using HTTP, and the other options.

## Add a Boson Avatar

`BosonAvatarService` renders the bot's speech as a talking avatar. The avatar
joins your Daily room as its own participant and publishes the reply as its
microphone and camera, in sync, so the bot must not publish the audio as well,
and must not listen to the avatar: `ignore_avatar_media` unsubscribes the bot's
transport from it.

```python
from pipecat_boson.avatar import BosonAvatarService, DailyAvatarRoom, ignore_avatar_media

avatar = BosonAvatarService(
    api_url=os.environ["BOSON_AVATAR_API_URL"],
    api_key=os.environ["BOSON_API_KEY"],
    avatar_id=os.environ["BOSON_AVATAR_ID"],
    room=DailyAvatarRoom(url=room_url, token=avatar_token, identity="boson-avatar"),
)
llm = BosonRealtimeLLMService(..., audio_playback=avatar)

transport = DailyTransport(
    room_url,
    bot_token,
    "Bot",
    DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=False,
        microphone_out_enabled=False,
        camera_out_enabled=False,
    ),
)
ignore_avatar_media(transport, "boson-avatar")
pipeline = Pipeline(
    [transport.input(), user_aggregator, llm, avatar, transport.output(), assistant_aggregator]
)
avatar.start_session()  # the avatar joins while the bot's transport does
```

Mint a separate Daily meeting token for the avatar, with `user_id` equal to
`identity`, so your application can recognize the avatar participant. Set the
pipeline's `audio_out_sample_rate` to 24000.

`audio_playback=avatar` matters because the avatar plays a reply later than
Higgs Realtime generates it. When the user interrupts, the service truncates
the reply at the avatar's reported playback position, not at a wall-clock
estimate. `BotStartedSpeakingFrame` and `BotStoppedSpeakingFrame` likewise
follow the avatar's playback.

The avatar session starts with `start_session()`, or else with the pipeline,
and ends with `EndFrame` or `CancelFrame`. If the avatar ends the session first, the service pushes a fatal
error. The Avatar session API URL is supplied by your application; there is no
default endpoint.

The avatar's video is one full-size layer, H264 by default. Browsers play it;
a Python Daily client (daily-python) decodes no H264, so a server-side consumer
of the avatar's video needs an avatar deployment that sends VP8.

To run the example, set the Avatar and Daily values in `.env`, then start it
and open the printed page:

```bash
uv run --extra daily python examples/pipecat_boson_avatar_daily.py
```

With `--serve`, the example is instead a bot launcher for your own web page.
`POST /sessions` starts a bot in a new room and returns the room URL and a
viewer token once the avatar is in the room.

## Run the examples

Get the code, then copy `.env.example` to `.env` and fill in your keys:

```bash
git clone https://github.com/boson-ai/pipecat-boson.git
cd pipecat-boson
cp .env.example .env
```

| Example | Keys it needs | Command |
| --- | --- | --- |
| [Higgs Realtime](https://github.com/boson-ai/pipecat-boson/blob/main/examples/pipecat_boson_realtime_agent.py), with function calling | `BOSON_API_KEY` | `uv run --extra webrtc examples/pipecat_boson_realtime_agent.py -t webrtc` |
| [Higgs TTS](https://github.com/boson-ai/pipecat-boson/blob/main/examples/pipecat_boson_tts_agent.py), with OpenAI for speech-to-text and the LLM | `BOSON_API_KEY`, `OPENAI_API_KEY` | `uv run --extra webrtc examples/pipecat_boson_tts_agent.py -t webrtc` |
| [Boson Avatar](https://github.com/boson-ai/pipecat-boson/blob/main/examples/pipecat_boson_avatar_daily.py), in a Daily room | `BOSON_API_KEY`, `BOSON_AVATAR_API_URL`, `BOSON_AVATAR_ID`, `DAILY_API_KEY` | `uv run --extra daily examples/pipecat_boson_avatar_daily.py` |

Open <http://localhost:7860>, connect your microphone, and try talking over the
bot. If the page can't connect, replace `-t webrtc` with `-t websocket` and
choose **WebSocket** in the page.

To work on the package itself, install it with `uv sync --extra dev` and run the
tests with `uv run --extra dev python -m pytest -q`.

## Learn more

* [Changelog](https://github.com/boson-ai/pipecat-boson/blob/main/CHANGELOG.md)
* Boson's documentation for
  [Higgs Realtime](https://docs.boson.ai/models/higgs-realtime/overview) and
  [Higgs TTS](https://docs.boson.ai/models/higgs-tts/overview)
* [Pipecat's documentation](https://docs.pipecat.ai/)

## License

BSD-2-Clause. See [LICENSE](https://github.com/boson-ai/pipecat-boson/blob/main/LICENSE).
