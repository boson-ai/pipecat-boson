# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`pipecat-boson` is a small, standalone Python package with three
[Pipecat](https://github.com/pipecat-ai/pipecat) services:
`BosonRealtimeLLMService`, which exposes the Boson Realtime API as a
speech-to-speech `LLMService`, and `BosonTTSService` and `BosonHttpTTSService`,
which speak with Higgs TTS over a WebSocket and over HTTP. It is intentionally
isolated from Boson's backend; the only runtime contracts are Boson's
OpenAI-compatible realtime WebSocket and its speech WebSocket and HTTP endpoint.
Realtime and speech share nothing.

## Commands

Uses `uv`. Run everything from the repository root.

```bash
uv sync --extra dev                       # install deps + dev tools into .venv
uv run --extra dev python -m pytest -q    # run the full test suite
uv run --extra dev python -m pytest tests/test_realtime_llm.py::<test_name>  # single test
uv run --extra dev ruff check .           # lint
uv run --extra dev ruff format .          # format (line-length 119, 4-space indent)
```

Changes reach `main` only through PRs, and the branch ruleset requires the `ci-ok`
check. A release is a PR, then a workflow run:

1. In a PR: `uv version --bump patch --frozen` (or `minor`), set `__version__` in
   `pipecat_boson/__init__.py` to match, and rename `## [Unreleased]` in `CHANGELOG.md`
   to `## [x.y.z] - YYYY-MM-DD` under a new empty `## [Unreleased]`.
2. Once it is merged, run Actions → Release and approve the `pypi` environment.
   The workflow uploads to PyPI and tags the release; it never pushes to git.

Running a WebRTC browser example needs the heavier `webrtc` extra (pulls in
`opencv-python`) and a `.env` (copy from `.env.example`):

```bash
uv run --extra webrtc --python 3.12 python examples/pipecat_boson_realtime_agent.py \
  -t webrtc --host 127.0.0.1 --port 7860
```

The TTS example, `examples/pipecat_boson_tts_agent.py`, runs the same way and also
needs `OPENAI_API_KEY`.

Tests use explicit `@pytest.mark.asyncio` markers (there is no `asyncio_mode`
config), so new async tests must carry the marker.

## Architecture

The TTS services are one source module, `pipecat_boson/tts/tts.py` (see "Higgs TTS"
below). The realtime service is five, under `pipecat_boson/realtime/`:

- **`config.py`** — pure, side-effect-free helpers that build Boson wire
  payloads and validate options. No Pipecat/websocket imports. This is where the
  Boson session-shape rules live: single output modality (`["audio"]` or
  `["text"]`, never mixed), 24 kHz PCM (`SAMPLE_RATE`), default server VAD
  (`DEFAULT_TURN_DETECTION`), OpenAI-shaped noise reduction, max-token clamping,
  and `session.update` assembly (`build_session_update_payload`). Prefer adding
  payload logic here and keeping it independently unit-testable
  (`tests/test_realtime_config.py`).

- **`llm.py`** — `BosonRealtimeLLMService`, which subclasses Pipecat's
  `OpenAIRealtimeLLMService` and adapts it to Boson's protocol variations.

- **`_settings_translation.py`** — translation between Pipecat's settings models
  and the `_boson_*` payloads: merging an update into the stored
  `session_properties` (`merge_model`), the turn-detection merge, pinning the
  model (`pin_model`), and the `to_pipecat_*` projections. It imports Pipecat, so
  it is not part of `config.py`. No side effects beyond two warnings for values
  Boson would reject.

- **`append_relay.py`** — `BosonMessagesAppendRelay`, which carries an
  `LLMMessagesAppendFrame`'s `run_llm` past Pipecat's user aggregator before
  pipecat-ai 1.17; from 1.17 it passes every frame through.

- **`_compat.py`** — the differences between the supported Pipecat versions,
  each detected once at import from Pipecat itself (a signature, an import,
  whether a call is async) rather than from a version number. `llm.py` imports
  these names instead of branching on a version; put any new version difference
  here.

### The key adaptation pattern in `llm.py`

Boson is OpenAI-compatible but not identical, so the service maintains a
**parallel set of `_boson_*` fields** (model, voice, instructions, modalities,
turn detection, transcription, etc.) alongside Pipecat's base `_settings`. There
are two representations on purpose:

- `_boson_*` values hold what actually goes on the Boson wire.
- Base Pipecat logic expects OpenAI conventions, so `__init__` translates via
  the `to_pipecat_*` helpers. Notably: server-VAD-disabled is `None` on the
  Boson wire but must be `False` for Pipecat's base turn-detection logic.

When Pipecat pushes runtime setting changes (`_update_settings`), the update is
first merged into Pipecat's stored `session_properties` (`merge_model`), because
Pipecat's `apply_update` replaces that field wholesale. Then
`_sync_boson_settings_from_pipecat` mirrors only the fields the update set into
the `_boson_*` fields, and a fresh `session.update` is sent; an update that
changes nothing sends nothing. A turn-detection change refused mid-session (see
below) still sends one, carrying the current turn detection; a refused model change
sends nothing. `_current_model` /
`_current_instructions` / `_current_temperature` / `_current_tools` resolve "use
the runtime override if given, else the constructed default."

### Server events and response lifecycle

`llm.py` dispatches incoming server events through three module-level tables:
`_BOSON_SERVER_EVENT_HANDLERS` (type → method name), plus
`_BOSON_IGNORED_SERVER_EVENT_TYPES` and `_BOSON_TERMINAL_SESSION_EVENT_TYPES`.
When adding support for a new Boson event, register it in the appropriate table
rather than adding ad-hoc branches in `_dispatch_boson_server_event`.

Much of the complexity is **stale-response tracking**: Boson can send events for
responses that were cancelled or superseded (barge-in, idempotent
`response.cancel`, etc.). The service tags each `response.create` with a
`client_event_id` in `metadata` and tracks sets of pending / active / cancelled
response ids (`_boson_pending_response_client_event_ids`,
`_boson_active_response_ids`, `_boson_cancelled_response_ids`, and their
client-event-id counterparts). `_is_stale_response_event` /
`_is_stale_response_done` gate audio/text/transcript deltas so stale output is
dropped. When touching response handling, keep these sets consistent:
`_mark_websocket_disconnected` and the `response_not_active` error branch clear all
four, and `_mark_active_response_cancelled` (behind `_cancel_active_response` and
`_handle_interruption`) moves the pending and active ids into the cancelled sets.

Terminal session events (`session.idle_timeout`, `session.max_duration_reached`)
set `_boson_terminal_session_event_type` so a subsequent websocket close is
logged as expected rather than surfaced as an error frame. The service never
reconnects on its own, following Pipecat's OpenAI realtime service; an app
recovers from a dropped connection with `reset_conversation()` (`docs/realtime.md`).

### When the caller speaks first

Pipecat's `_handle_context` takes the first context for the start of a conversation: it sends
everything and asks for a reply. That is right for a greeting, but once the caller has taken a
turn (`_boson_caller_has_spoken`), that turn is already being answered. `_handle_context` then
asks for no reply, and sends only what `_boson_has_heard` does not find in `_boson_heard`, such as
messages the application loaded before the call. Do not send the rest again: live, Boson answered
the repeated question a second time with its next reply (10 of 10 typed messages). A typed message
that comes before the first context is sent on its own, since it may need a reply. With local turn
detection the service asks for the reply itself, so it must not need a context to do so.

### Boson-vs-OpenAI wire quirks handled here

- Model is sent only in `session.update`, never as a `?model=` query param
  (the base class appends one; `__init__` overwrites `base_url` afterward).
- `response.create` payloads: `output_modalities` is rewritten to `modalities`
  by `normalize_response_create_payload` (`config.py`) before send.
- Turn detection is fixed once the session starts: Boson answers any later change
  except `create_response`, `interrupt_response` and `idle_timeout_ms` with a 400. While
  connected, `_sync_boson_settings_from_pipecat` ignores turn-detection changes with a
  warning, those three included (the two flags have no effect yet).
- With `idle_timeout_ms`, Boson re-engages a quiet caller: `input_audio_buffer.timeout_triggered`,
  an empty user item, then a reply it creates itself, which the service handles like a
  server-VAD reply: the TTFB and processing metrics start, as on `speech_stopped`. The event goes
  to `on_idle_timeout(service, item_id)`, named and called as in Pipecat's xAI realtime service.
- The model is fixed once the session starts too: Boson answers a later change with a
  400 (`model cannot be changed after session start`) and keeps the session. Pipecat
  stores a model from `model` or `session_properties.model`, and `_current_model` reads
  that store on every send, so while connected `_update_settings` pins the session's
  model in both fields of the delta (`pin_model`) before Pipecat applies it, with a
  warning.
- A `turn_detection` payload without a `type` is server VAD on Boson.
- `SimpleNamespace`-based attribute access (`_to_attr`) is used to read incoming
  JSON events uniformly.
- An `error` event rejects one request, and Boson keeps the session, except after a
  400 `Session terminated due to …` or an `insufficient_quota` error, when it closes
  the websocket. The session-ending 400 has the same type and code as a recoverable
  one, so only its message tells them apart. `_handle_error_event` stops the receive
  loop only on those two, logs a warning for the `_BOSON_NONFATAL_*` errors, and
  pushes a non-fatal `ErrorFrame` for the rest.
- An image goes in as a `user` message item with one `input_image` part whose
  `image_url` is a base64 data URI of at most 20 MB (`send_image`, checked by
  `validate_image_data_uri` as Boson checks it). An image over about 24 MiB also
  takes the message past Boson's 32 MiB websocket limit, and the server closes the
  socket (1009), ending the session, instead of rejecting the image. It starts no
  response. A model without image input answers with
  a recoverable `error` (`image_input_not_supported`). The model is fixed for the
  session, so `_handle_error_event` then pauses video input
  (`set_video_input_paused`) instead of letting every transport frame be rejected.
  Only once the session is ready: Boson gives an image sent before the first
  `session.update` the same code, whatever the model.
- Boson accepts only `user` and `assistant` message items from a client and rejects
  `system` with a 400. Pipecat 1.13 sends a tool's progress updates as system items,
  so `_handle_function_call_result` drops them
  (`accepts_intermediate_function_call_results` is `False`).
- `reasoning`, `image` and `audio.input.transcription.keywords` are sent only once
  the application sets them: a model that does not reason, or takes no images,
  fails the `session.update` for any `reasoning.effort` or `image.input.mode`.
  Pipecat's models cannot carry `image`, or the keyword list before Pipecat 1.16,
  so those change through the service's `set_*` methods. A Pipecat transcription
  update keeps the keyword list unless it names `keywords`, which then replace a
  list given as `keyterms`: Boson takes `keyterms` as an alias and rejects a
  payload that carries both.
- A Pipecat transcription update always carries a model: `InputAudioTranscription`
  defaults it to OpenAI's `gpt-realtime-whisper`, which Boson rejects (`Invalid
  transcription.model ... not available on this endpoint`). The sync drops that
  default (`_PIPECAT_DEFAULT_TRANSCRIPTION_MODEL`) and keeps the model in force, so
  only a model the update names changes it.
- Input audio: `session.update` always declares 24 kHz, and `_send_user_audio`
  converts any other rate to it before handing the frame to Pipecat. Pipecat 1.13
  converts input too, but skips a frame that is already 24 kHz, so it never runs twice.
- Every `input_audio_buffer.append` must hold whole PCM16 samples: Boson rejects
  an odd byte count with a 400. `_send_user_audio` carries a split sample into the
  next frame, and `_replay_user_audio_preroll` drops a leading half sample. The
  resampler and a carried half sample belong to the input stream, not the Boson
  session: they survive a reconnect and reset only when the input rate changes.
  Input Pipecat drops while audio input is paused still goes through the split in
  `process_frame`, so the half sample stays in step.
- Function tools carry Boson's `timeout_sec` and `cancellable`, which only an
  asynchronous model (`higgs-realtime-1.5`) applies. They come from Pipecat's
  `timeout_secs` / `cancellable_by_llm`, read at registration by
  `_move_tool_options_to_boson`, which also clears Pipecat's copies; `__init__` takes
  `function_call_timeout_secs` and `enable_async_tool_cancellation` out of the
  kwargs. So Pipecat's tool timer and its `cancel_<tool>` tools never start, on
  any model: Boson times the call out (and still takes a late result), and
  gives the model its own `cancel_task`. `_send_session_update` adds the fields
  once, after the tools are chosen. A registration on a live session that
  changes them sends a `session.update`.
- `response.function_call.cancel` (`call_id`) cancels that one call by id
  (`_compat.cancel_function_call`) and sends nothing for it. The call is first
  forgotten and marked completed in Pipecat's records, or Pipecat answers it
  with `"CANCELLED"` (from its own cancel on 1.13+, from the context before).
  The cancel runs in a task of its own, since Pipecat waits up to a second for
  the handler to stop. `_handle_function_call_result` drops a later result for
  a cancelled id: a call queued behind another (`run_in_parallel=False`) has no
  task to cancel and still runs, and on 1.13+ Pipecat would send the result of
  a forgotten call as a `system` message, which Boson rejects.

### Higgs TTS

`BosonTTSService` (`pipecat_boson/tts/tts.py`) subclasses Pipecat's
`WebsocketTTSService`. It shares no code with `realtime/`. `tests/test_tts*.py` run
it in a real pipeline against a local stand-in for Boson (`tests/tts_helpers.py`).

- **Replies.** Boson's audio does not say which reply it belongs to, but Boson speaks
  replies in order and sends `flushed` after each. `_replies` queues the replies Boson
  still owes audio, and audio goes to the first. When a `TTSSpeakFrame`
  arrives inside an LLM reply that then goes on, that reply is in the queue twice, so
  `_finish_reply` closes its audio context only at the last entry.
- **Interruptions.** Boson can send a little more audio after `cancel`, and never sends
  `flushed` for a cancelled reply. So `on_audio_context_interrupted` empties `_replies`,
  and `_handle_event` drops audio until every `cancel` has been answered with
  `cancelled` (`_pending_cancels`).
- **Slow replies.** Pipecat closes a reply's audio context after 3 seconds without audio,
  but Boson still speaks the reply, and later ones wait behind it. So `_begin_reply`
  cancels the earlier replies once all their contexts are closed, and `_update_settings`
  stops waiting for them.
- **Words.** Boson times pieces of words, by their position in the reply's text, and
  Pipecat puts a space between any two it is given. So each `_Reply` keeps the text it
  sent, and `_handle_timestamps` looks up the whole word there. Pipecat can leave the
  spaces out, but then does so for the rest of the sentence, which breaks text that mixes
  scripts. So Chinese and Japanese, written without spaces, are reported by the sentence.
  Pipecat times words from the start of the audio context, and Boson from the start of the
  reply; they differ once a context times out mid-reply and is reopened (`clock_start`).
  All this needs pipecat-ai 1.13 (`REPORT_WORDS`): before it, a service that reports words
  loses the end frame of an LLM response that says nothing, and before 1.7 it repeats the
  text of queued replies.
- **Settings.** Boson reads them only from `start`, the first message on a connection.
  `_connect_websocket` sends it, because Pipecat calls that method alone to reconnect.
  `_update_settings` reconnects, after the replies still due have been spoken.
- **Errors.** `started` does not mean the settings are valid: an unknown voice fails at
  the first text, with `internal_error` and close code 1011. Pipecat's receive loop
  reconnects by itself; once it gives up, `_begin_reply` tries again for each reply.
- **Heartbeats.** Boson closes a connection that is idle for about 5 minutes. An empty
  `text` message every minute keeps it open.
- **Pipecat 1.4.** It does not disconnect on stop or cancel, so the service overrides
  both. In token mode it adds `append_trailing_space` after every token, so that option
  is on only in sentence mode. `pause_frame_processing` is off because there, a reply
  with no audio would hold the pipeline until the user interrupts.

`BosonHttpTTSService`, in the same file, subclasses Pipecat's `TTSService` and makes one
request per sentence. An interruption cancels the request, so it needs none of the above
but the words.

- **Words.** Boson times each sentence from 0, and Pipecat the whole audio context. So each
  sentence is a `_Reply` whose `clock_start` is minus the audio before it. `_sentences`
  keeps the latest one per context, since a `TTSSpeakFrame` can cut into a reply, and an
  interruption drops it, since Pipecat can then use the context ID again. Requests always ask
  for timestamps, so that the response has one format on every Pipecat version.
- **Nothing to say.** Boson answers text without a letter or number outside its control tags
  with a 400, such as an emoji that ends a reply, so `run_tts` skips it. Pipecat closes an
  HTTP reply's context only if its last sentence had audio, and otherwise waits 3 seconds,
  so `flush_audio` closes it.
- **Long lines.** aiohttp refuses to read a line over 128 KB, about 2 seconds of audio, so
  `read_events` splits the lines itself.
- **The API key.** The `repr` of an aiohttp error has the request's headers, so errors are
  reported with `str`. Before 1.13, Pipecat sends their text to the client as it is.

## Conventions

- `README.md` is the short introduction, and the details are in `docs/realtime.md` and
  `docs/tts.md`. PyPI shows the README too, so its links are full URLs.
- Ruff config in `pyproject.toml`: line length 119, `preview = true`, includes
  the `CPY` (copyright) rule — source files carry `# ruff: noqa: CPY001` headers.
- Public entry points are `from pipecat_boson.tts import BosonHttpTTSService, BosonTTSService`
  and `from pipecat_boson.realtime import BosonRealtimeLLMService`. The realtime one is
  lazily imported via `__getattr__` in `realtime/__init__.py` so importing the package
  doesn't pull Pipecat until the service is actually used.
- Targets `pipecat-ai>=1.4.0,<1.19` and Python 3.11+. Raise the cap only after a new
  Pipecat minor passes the suite. CI tests the newest Pipecat the cap allows plus
  the older versions listed in the `compat` job in `.github/workflows/ci.yml`.
- `_compat.py` keeps one fallback per Pipecat version difference, such as
  `assert_given` / `is_given`, which Pipecat 1.8.0 moved. Remove a fallback once
  the minimum supported Pipecat no longer needs it.
