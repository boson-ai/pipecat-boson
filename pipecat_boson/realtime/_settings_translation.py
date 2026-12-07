# ruff: noqa: CPY001
"""Translation between Pipecat's settings models and the Boson session payloads.

Inputs are Pipecat settings deltas and ``events`` models, and the ``_boson_*``
payload dicts that ``llm.py`` keeps. No function changes its inputs; one with
nothing to change may return an input as it is. Side effects:
``drop_unsupported_eagerness`` and ``reasoning_from_pipecat`` log a warning when
they drop a value Boson would reject.
"""

from __future__ import annotations

import copy
from typing import Any

from loguru import logger
from pipecat.services.openai.realtime import events
from pydantic import BaseModel

from ._compat import is_given
from .config import DEFAULT_TURN_DETECTION, SUPPORTED_REASONING_EFFORTS, SUPPORTED_SEMANTIC_EAGERNESS, UNSET


def merge_model(current: BaseModel, update: BaseModel) -> BaseModel:
    """``current`` with the fields ``update`` set laid over it.

    Nested models of the same type merge field by field; anything else, such as a
    list or a different VAD type, replaces the stored value.
    """

    changes = {}
    for name in update.model_fields_set:
        value = getattr(update, name)
        stored = getattr(current, name, None)
        if isinstance(value, BaseModel):
            value = merge_model(stored, value) if type(value) is type(stored) else value.model_copy(deep=True)
        changes[name] = value
    return current.model_copy(update=changes)


def pin_model(delta: Any, model: str) -> tuple[Any, bool]:
    """``delta`` with both of its model fields set to ``model``, and whether it asked for another model.

    Pipecat stores a model from either field and keeps the two in step.
    """

    properties = delta.session_properties
    requested = [delta.model] if is_given(delta.model) else []
    if is_given(properties):
        requested.append(properties.model)
    if all(value == model for value in requested):
        return delta, False
    delta = copy.copy(delta)
    if is_given(delta.model):
        delta.model = model
    if is_given(properties):
        delta.session_properties = properties.model_copy(update={"model": model})
    return delta, True


def drop_unsupported_eagerness(turn_detection: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip an eagerness value Boson would refuse.

    Boson accepts only ``"auto"`` and ends the session otherwise. Construction
    rejects a bad value; dropping it here keeps a live session alive.
    """

    if not isinstance(turn_detection, dict):
        return turn_detection
    eagerness = turn_detection.get("eagerness")
    if eagerness is None or eagerness in SUPPORTED_SEMANTIC_EAGERNESS:
        return turn_detection
    logger.warning(
        f"Boson realtime API accepts only eagerness={SUPPORTED_SEMANTIC_EAGERNESS[0]!r}; "
        f"dropping eagerness={eagerness!r} from the turn detection update."
    )
    sanitized = dict(turn_detection)
    sanitized.pop("eagerness")
    return sanitized


def reasoning_from_pipecat(value: Any, current: dict[str, Any] | None | object) -> dict[str, Any] | None | object:
    """The Boson ``reasoning`` payload for a Pipecat ``Reasoning`` update.

    Pipecat's model offers OpenAI's effort levels, which Boson fails the
    ``session.update`` for. Dropping one keeps a live session alive.
    """

    effort = getattr(value, "effort", None)
    if effort is None:
        return None
    if effort not in SUPPORTED_REASONING_EFFORTS:
        logger.warning(
            f"Boson realtime API accepts only a reasoning effort of {SUPPORTED_REASONING_EFFORTS}; "
            f"dropping effort={effort!r} from the settings update."
        )
        return current
    return {"effort": effort}


def transcription_kept_fields(transcription: Any, update: dict[str, Any]) -> dict[str, Any]:
    """The model and keyword list of ``transcription`` that ``update`` does not replace."""

    if not isinstance(transcription, dict):
        return {}
    kept = {name: transcription[name] for name in ("model", "keywords", "keyterms") if name in transcription}
    if "keywords" in update or "keyterms" in update:
        # Boson rejects a payload that carries the list under both of its names.
        kept.pop("keywords", None)
        kept.pop("keyterms", None)
    return kept


def _turn_detection_fields(value: Any) -> dict[str, Any]:
    """The turn-detection fields a caller actually set, type excluded.

    ``exclude_unset`` stops Pipecat's model defaults overwriting values the caller
    never mentioned; this service's own model passes absent fields as None.
    """

    if hasattr(value, "model_dump"):
        dumped = value.model_dump(exclude_unset=True)
    elif isinstance(value, dict):
        dumped = dict(value)
    else:
        return {}
    return {name: field for name, field in dumped.items() if field is not None and name != "type"}


def _turn_detection_type(value: Any) -> str | None:
    """The VAD type a value implies, which its dump may omit."""

    if isinstance(value, events.SemanticTurnDetection):
        return "semantic_vad"
    if isinstance(value, events.TurnDetection):
        return "server_vad"
    if isinstance(value, dict):
        return value.get("type")
    return getattr(value, "type", None)


def merge_turn_detection(current: dict[str, Any] | None, value: Any) -> dict[str, Any] | None:
    """Overlay the fields a caller set onto the Boson payload.

    Pipecat's models cannot express every field Boson accepts, so replacing the
    payload would drop them on every settings update.
    """

    if value is False:
        return None
    if value is None or value is True:
        # Only False opts out (Pipecat's convention); None and True re-enable the last configuration.
        return dict(current) if isinstance(current, dict) else dict(DEFAULT_TURN_DETECTION)
    fields = _turn_detection_fields(value)
    vad_type = _turn_detection_type(value)
    # Boson reads a missing type as server VAD.
    current_type = (current.get("type") or "server_vad") if isinstance(current, dict) else None
    if not isinstance(current, dict) or (vad_type and current_type != vad_type):
        # A different VAD type shares no fields: start fresh.
        return {**({"type": vad_type} if vad_type else {}), **fields}
    merged = dict(current)
    merged.update(fields)
    if vad_type:
        merged["type"] = vad_type
    return merged


def dump_model(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return dict(value)
    return value


def field_was_set(value: Any, field: str) -> bool:
    fields_set = getattr(value, "model_fields_set", None)
    if fields_set is not None:
        return field in fields_set
    if isinstance(value, dict):
        return field in value
    return getattr(value, field, None) is not None


def to_pipecat_turn_detection(
    value: dict[str, Any] | None,
) -> events.TurnDetection | events.SemanticTurnDetection | bool:
    if value is None:
        return False

    turn_detection_type = value.get("type")
    if turn_detection_type == "semantic_vad":
        return events.SemanticTurnDetection(
            eagerness=value.get("eagerness"),
            create_response=value.get("create_response"),
            interrupt_response=value.get("interrupt_response"),
        )

    return events.TurnDetection(
        threshold=value.get("threshold"),
        prefix_padding_ms=value.get("prefix_padding_ms"),
        silence_duration_ms=value.get("silence_duration_ms"),
    )


def to_pipecat_transcription(value: dict[str, Any] | object) -> events.InputAudioTranscription | None:
    if not isinstance(value, dict) or not value.get("model"):
        return None
    return events.InputAudioTranscription(
        model=value.get("model"),
        language=value.get("language"),
    )


def to_pipecat_noise_reduction(value: dict[str, Any] | None) -> events.InputAudioNoiseReduction | None:
    if value is UNSET or not value:
        return None
    return events.InputAudioNoiseReduction(type=value.get("type"))
