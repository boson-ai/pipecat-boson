# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Support `pipecat-ai` 1.19; the cap moves from `<1.19` to `<1.20`.

## [0.3.1] - 2026-12-17

### Added

- The `on_idle_timeout` event handler of `BosonRealtimeLLMService`, called with the ID of the empty user item, as in Pipecat's xAI realtime service. With `idle_timeout_ms` in `turn_detection`, Higgs Realtime speaks first when the caller stays quiet after a reply, and the handler tells the application it did. The event used to be logged as unsupported. `docs/realtime.md` describes the option, under "Re-engage a quiet caller". Higgs Realtime does not accept `idle_timeout_ms` yet: setting it ends the session.

### Fixed

- When the caller speaks before the bot, the bot no longer answers the first turn twice. Higgs Realtime answers the caller by itself, but the service took the first context from Pipecat for the start of a new call: it sent the conversation again and asked for another reply, so the caller heard the answer stop and start over. This happened with user transcripts on, and when the application asked for a greeting after the caller had already said hello. The service now sends only what Higgs Realtime has not heard, such as messages the application put in the context before the call, and asks for no second reply. A greeting requested after the caller's first turn is dropped, since the bot is already answering.
- With `turn_detection=False`, a caller who speaks first now gets a reply. The service raised `AttributeError: 'NoneType' object has no attribute 'get_messages'` before it asked for one, and the bot stayed silent.

## [0.3.0] - 2026-12-10

### Changed

- Support `pipecat-ai` 1.18; the cap moves from `<1.18` to `<1.19`.
- Log a warning when Higgs Realtime sends an updated transcript for a user turn the service has already forwarded. The server does this when one turn spans several speech segments; the conversation keeps the first transcript, because Pipecat's context can only add one. The warning names the item and both lengths, not the text.

### Added

- `BosonTTSService`, in `pipecat_boson.tts`, speaks with Higgs TTS 3.1 in a pipeline that has its own speech-to-text and LLM services. It sends text to Higgs TTS as the LLM writes it, stops speaking when the user interrupts, and reconnects if the connection drops. On `pipecat-ai` 1.13 and later, the conversation context keeps only the words of an interrupted reply that the user heard. `examples/pipecat_boson_tts_agent.py` runs it in the browser.
- `BosonHttpTTSService`, in `pipecat_boson.tts`, is `BosonTTSService` over HTTP. It makes one request per sentence instead of holding a WebSocket open for the whole call, so it does not count against the API key's limit on open WebSockets, but each sentence counts against its rate limit, and speech can start later. It takes the same settings, and the application's `aiohttp.ClientSession`.

### Removed

- **Breaking:** the `on_should_end_call` event. The Higgs Realtime server no longer sends `should_end_call` and no longer looks for the `<Finish>` marker that triggered it, so the event could never fire, and an application that ended the call from it kept the call open. To migrate, remove `<Finish>` from your prompts, since the model would now say it, and end the call from your application. Registering a handler for the event now logs Pipecat's `event handler on_should_end_call not registered` warning.

### Fixed

- Passing `False` for `input_audio_transcription` or `input_audio_noise_reduction` no longer raises `TypeError`. `None` and `False` now both turn the option off and send `null`, where `input_audio_transcription=None` used to leave the key out. Higgs Realtime treats the two the same, so sessions behave as before.
- Changing the model during a session no longer makes every later settings update fail. Higgs Realtime fixes the model when the session starts and rejects a `session.update` that changes it, and the service went on sending the new model with every later update, so later changes to the instructions, voice or tools were rejected too. While connected, the service now keeps the session's model and logs a warning, whether the change came as `model` or `session_properties.model`. A model change before the service connects still applies.
- A Pipecat settings update of the transcription that names no model, such as one that only changes the language, no longer switches the transcription model to OpenAI's `gpt-realtime-whisper`. Pipecat fills that model in by default and Higgs Realtime rejects it, so that update and every later settings update failed. The service now keeps the transcription model in force unless the update names one.
- On `pipecat-ai` 1.16 and later, a Pipecat settings update that sets the transcription `keywords` no longer fails when the keyword list was given as `keyterms` in `input_audio_transcription`. The service kept the old list under `keyterms` and sent the new one next to it as `keywords`, and Higgs Realtime rejects a `session.update` that carries both names, so that update and every later settings update failed. The new list now replaces the old one.
- Typed text that interrupts a spoken reply now stops it. The reply was cancelled on Higgs Realtime, but its audio already queued in the output kept playing, and the server was not told how much of it was heard. Typed text with `run_llm=True` now interrupts the pipeline and truncates the reply, as a spoken barge-in does.
- An appended `system` message now reaches Higgs Realtime, as a `user` message. A lone appended system message was lifted out as session instructions that nothing applied, so the model never saw it, and with `run_llm=True` the reply in progress was cancelled for a new one that did not see it either. Higgs Realtime takes no `system` items, so the message goes in as Pipecat's adapters send any later system message, and as an appended `developer` message already did. To change the behavior prompt, send a settings update with `system_instruction`.
- A tool result that arrives after `reset_conversation()` is now dropped with a warning. On `pipecat-ai` 1.13 and later, a tool still running when the conversation was reset finished into a new Higgs Realtime session that never saw its call, so its result went out as a `system` message, which Higgs Realtime rejects, and the service then asked for a reply to it.
- With server VAD off (`turn_detection=False`), a reply the caller interrupts before it starts is now cancelled. The reply at the end of each turn was requested without being tracked, so an interruption before Higgs Realtime confirmed it cancelled nothing, and the reply then played over the caller's next turn.

## [0.2.0] - 2026-12-05

### Changed

- `voice` is no longer sent unless you set it. `BosonRealtimeLLMService(voice=...)` now defaults to `None`, and `session.update` leaves `audio.output.voice` out, so the session speaks with the Boson Realtime server's default voice. Previously the service sent `"voice": "default"` for every session that did not choose one. Pass `voice="default"` to keep that voice.
- A tool's timeout now belongs to Higgs Realtime, and Pipecat's own tool timer and `cancel_<tool>` tools are no longer used. Previously Pipecat cancelled a tool at its `timeout_secs` and answered the call for it. Only an asynchronous model such as `higgs-realtime-1.5` applies a timeout, so with any other model a tool with a timeout now runs until it returns.

### Added

- Time out or cancel a tool call on an asynchronous model such as `higgs-realtime-1.5`. A tool's Pipecat `timeout_secs`, or the service's `function_call_timeout_secs`, is sent as the tool's `timeout_sec`; past it, Higgs Realtime tells the model the call timed out and still accepts a later result. `cancellable_by_llm=True`, or `enable_async_tool_cancellation=True` on `pipecat-ai` 1.4 to 1.7, lets the model cancel a running call: the service cancels that call's handler and sends nothing more for it. A tool registered after the session starts sends its options at once.
- `BosonRealtimeLLMService.send_image` adds an image to the conversation as a user message, from a base64 data URI of at most 20 MB. Anything else raises `ValueError` before it is sent; an image over about 24 MiB would otherwise go over Boson's 32 MiB websocket message limit and end the session. The image starts no response; the model sees it with the user's next turn. A model that takes no image input rejects it with a non-fatal `ErrorFrame`, and the session continues.
- `reasoning_effort` (`"on"` or `"off"`) sets whether a reasoning model such as `higgs-realtime-1.5` thinks before it answers, and `set_reasoning_effort()` changes it during a session. A Pipecat settings update that sets `session_properties.reasoning` is applied too; an OpenAI effort level, which Boson rejects, is dropped with a warning.
- `image_input_mode` (`"image"` or `"video"`) sets how the images of the conversation are given to the model, and `set_image_input_mode()` changes it during a session. Set `"video"` when a transport delivers camera or screen frames to the service.
- `input_audio_transcription_keywords` lists words to bias the user transcript toward, and `set_input_audio_transcription_keywords()` replaces the list during a session. A list in the `input_audio_transcription` dictionary (`keywords`, or its alias `keyterms`) is sent as given, and a Pipecat settings update of the transcription keeps the list.

None of `reasoning_effort`, `image_input_mode` or the transcription keywords is sent unless it is set, so sessions that do not use them are unchanged.

### Fixed

- A session with a cancellable tool (`cancellable_by_llm=True`, `pipecat-ai` 1.8 and later) and a context that advertised no tools no longer loses its tools. Pipecat offered Higgs Realtime only its own `cancel_<tool>` tools, so the model could not call the real ones.
- Stop sending video after a model that takes no image input rejects an image. A transport's camera or screen frames were rejected one a second, each with its own `ErrorFrame`, for the whole session. The first rejection still reaches the pipeline as a non-fatal `ErrorFrame`; the service then pauses video input for the rest of the session and logs one warning.
- Support `pipecat-ai` 1.17; the cap moves from `<1.17` to `<1.18`. Pipecat 1.17's user aggregator passes typed text and `LLMMessagesAppendFrame` on to the service itself, so with `BosonMessagesAppendRelay` in the pipeline every appended message would have reached Boson twice, and one appended before the first context would never have been sent. From 1.17 the relay passes every frame through unchanged, so a pipeline that keeps it works on every supported version; it is needed only below 1.17. On 1.17 the context aggregators must stay in realtime mode, the default: with `realtime_service_mode=False`, typed text gets no reply and the service logs a warning. An append with `run_llm=True` cancels a reply in progress and is answered at once, on 1.17 and, with the relay, below it.
- Importing the service on `pipecat-ai` 1.14 or later no longer logs Pipecat's deprecation warnings for `pipecat.adapters.schemas.function_schema` and `pipecat.adapters.schemas.tools_schema`, which Pipecat 2.0 removes. The service imports `FunctionSchema` and `ToolsSchema` from `pipecat.adapters.llm.schemas` where Pipecat has it, and the README's server-tools example uses that path.

## [0.1.5] - 2026-11-25

### Changed

- Log a Boson Realtime event type the service does not handle as a warning the first time it arrives, and at debug level after that, so a new server event shows up at the usual INFO level. Previously every one was logged only at debug level. The service now also ignores `response.latency.completed`, which the server can send with per-turn latency figures.

### Fixed

- Reply to typed text and `LLMMessagesAppendFrame` in a standard pipeline (#20). The user aggregator previously consumed append frames before the service saw them, so playground typed messages and mid-call appends got no Higgs reply. Place `BosonMessagesAppendRelay` immediately before the user aggregator so `run_llm` reaches the service; without it, a context push with a new typed user message logs a one-time warning and does not invent a reply.
- Support `pipecat-ai` 1.13 to 1.16 alongside 1.4 to 1.12; the cap moves from `<1.13` to `<1.17`. Pipecat 1.13.0 added a `direction` argument to `OpenAIRealtimeLLMService._handle_context` and made `get_llm_invocation_params` async, which broke the service on the first context frame and when sending conversation messages. It also renamed `AggregationType` to `TextType`, which made the reply transcript print deprecation warnings. On 1.13, a tool's progress updates (results with `is_final=False`) are dropped with a warning: Pipecat sends them as system messages, which Boson rejects, and that ended the session.
- Convert input audio to 24 kHz, the rate the session declares, before sending it to Boson. Previously audio at any other rate, such as Pipecat's default 16 kHz, was sent unchanged on `pipecat-ai` 1.4 to 1.12 but labelled as 24 kHz, which compressed server-side turn-detection timing by the ratio of the two rates, and 8 kHz telephony audio was not detected as speech at all. Pipecat 1.13 converts input itself.
- An input audio frame with an odd number of bytes no longer stops the session from responding. The split sample at its end is now carried into the next frame. Previously Boson rejected the frame, or on `pipecat-ai` 1.13 converting it raised an error.
- In manual turn-detection mode, an interruption no longer stops the session from responding at some pre-roll lengths, such as a VAD `start_secs` of 0.15, 0.35 or 0.6. Pipecat can size the replayed speech onset one byte short of a whole sample, and Boson rejected it.
- Stop logging "Ignoring unsupported Boson realtime event type" for every `conversation.item.done`. The Boson Realtime server now sends one after every `conversation.item.added`; the service ignores it, as it does `response.output_item.done`.
- An error Boson recovers from no longer ends the session. Previously almost any error, such as a rate limit, a failed LLM or TTS call during a response, or a rejected request, stopped the service from reading Boson's events, so the bot went quiet while Boson kept the session open. The service now stops only on the errors Boson ends the session on: `Session terminated due to …` and a billing refusal (`insufficient_quota`). Other errors still push a non-fatal `ErrorFrame`; a failed response, such as a rate limit or a failed LLM or TTS call, is reported once, when it ends.
- Log when Boson closes the websocket normally. The Boson Realtime server ends a session with close code 1000, including after an idle timeout or the maximum session length, and the service logged nothing for it: the websockets library ends the receive loop quietly on a normal close, so the branch meant to log it never ran. Disconnecting the service itself still logs nothing.
- Push `TTSStoppedFrame` when the caller interrupts a spoken reply. Barge-in cleared the service's record of the reply's audio before closing the reply, so only `LLMFullResponseEndFrame` was pushed: RTVI clients got `bot-tts-started` with no `bot-tts-stopped`. This happened both when Pipecat sent an interruption and when Boson's server VAD detected the caller and cancelled the reply.

## [0.1.4] - 2026-10-22

### Changed

- Merge a runtime settings update into the current session properties instead of replacing them, so fields the update does not mention keep their values. Setting a field to `None` still clears it, which now also works for `tools`. An update that changes nothing no longer sends a `session.update`. Pipecat's own settings update replaces the session properties wholesale.
- Raised the default server VAD `threshold` from `0.55` to `0.85`, matching the Boson Realtime server default. Quiet or distant speech is less likely to start a turn; pass a lower `threshold` in `turn_detection` for far-field input.

### Fixed

- Keep the session running when an application changes turn detection after the session has started. Boson fixes turn detection when the session starts and rejects later changes to it, which ended the session; the service now logs a warning and keeps the current turn detection.
- Keep the application driving turn taking after a runtime settings update. With server VAD disabled, any settings change that carried `session_properties` left Pipecat believing the server drove turns while Boson still had detection off, so neither side did: the session stopped responding and barge-in lost the start of the user's speech.
- Keep tools, and the Python handlers registered for them, across a runtime settings update. A settings change that carried `session_properties` previously advertised no tools on the next `session.update` and made Pipecat unregister every auto-registered tool handler. Tools set with an `LLMSetToolsFrame` now keep their handlers too; previously the next context removed them while Boson still offered the tools.
- Apply a turn-detection update made before the session starts field by field. Previously an update rebuilt the whole payload from Pipecat's model, dropping fields it cannot express (`min_speech_duration`, and `create_response` / `interrupt_response` for server VAD) and resetting fields the caller never mentioned to Pipecat's defaults. Re-enabling turn detection restores the configured payload, `turn_detection=None` keeps detection on as Pipecat defines it, and switching from a server VAD payload without a `type` to semantic VAD no longer carries server VAD fields over.
- Reject a `turn_detection` eagerness other than `"auto"` when constructing the service, and drop one that arrives in a runtime settings update. Boson accepts only `"auto"` and terminates the session for any other value, while Pipecat's semantic VAD model also offers `low`, `medium` and `high`.
- Stop an earlier `max_output_tokens` update from overriding a later `max_tokens` update.
- Leave tool calls marked `executor: "server"` to the server. Server tools such as `web_search` arrive as ordinary `function_call` items; the service tracked them as calls to run locally and could answer a call the server had already answered. The server runs them and adds the output; the result is spoken in the next turn or in a reply the server starts after a pause.
- Cap `pipecat-ai` below 1.13. Pipecat 1.13.0 added a `direction` argument to `OpenAIRealtimeLLMService._handle_context` and made `get_llm_invocation_params` async, which broke the service on the first context frame and when sending conversation messages.
- Report the reply transcript as text that is being spoken. RTVI 2 clients, such as the Pipecat playground (prebuilt 1.13) and the voice UI kit, showed every assistant message empty because the text arrived as unspoken.
- Import correctly on `pipecat-ai` 1.8.0 and newer, which moved `assert_given` from `pipecat.services.settings` to `pipecat.utils.types`. The package previously failed to import on those versions. Older supported versions continue to work.
- Omit `temperature` from realtime session updates unless callers configure it explicitly, allowing the server's default to apply.

## [0.1.3] - 2026-08-03

### Fixed

- Excluded nltk 3.10.1 in the development environment via a uv resolution constraint; its import-security hook broke test collection with in-project virtual environments. No runtime changes for package consumers.

## [0.1.2] - 2026-07-31

### Changed

- Aligned the default Higgs Realtime and STT model identifiers with the public API.
- Renamed the public `modalities` option to the OpenAI-compatible `output_modalities`.
- Removed the unsupported transcription prompt setting from the public API.

### Fixed

- Send Pipecat tool results to Boson without JSON-encoding the already-serialized output a second time.

## [0.1.1] - 2026-07-30

### Added

- Added `BosonRealtimeLLMService` for using the Boson Realtime API from Pipecat pipelines.
- Added support for audio and text output modalities, server VAD, user transcripts, function calling, and text-only responses.
- Added a WebRTC RTVI example with user transcripts and function calling.
- Added unit tests for session configuration, realtime event handling, function-call follow-up responses, terminal session events, and package metadata.
