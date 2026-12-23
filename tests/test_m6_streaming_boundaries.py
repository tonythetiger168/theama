# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.avatar.streaming (M6a/M6b skeleton).

Covers StreamConfig dataclass semantics and StreamingAvatarSession init /
skeleton-raise contracts. Pure CPU, no GPU / network / weights. Values were
probed against the real module before writing this file (先實測後落稿).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections import deque

import pytest

from theama.avatar import streaming as s
from theama.avatar.streaming import StreamConfig, StreamingAvatarSession


# ---------------------------------------------------------------- StreamConfig


def test_streamconfig_field_names_and_order_exact():
    assert [f.name for f in dataclasses.fields(StreamConfig)] == [
        "width",
        "height",
        "fps",
        "chunk_frames",
        "kv_window_frames",
        "replay_anchor_every",
    ]


def test_streamconfig_defaults_exact():
    c = StreamConfig()
    assert (c.width, c.height, c.fps) == (1280, 720, 25)
    assert (c.chunk_frames, c.kv_window_frames, c.replay_anchor_every) == (5, 60, 50)


def test_streamconfig_field_types_stringified_by_future_annotations():
    # module uses `from __future__ import annotations` -> f.type is the
    # string 'int', not the type object (observed on the real module)
    assert all(f.type == "int" for f in dataclasses.fields(StreamConfig))


def test_streamconfig_defaults_come_from_field_defaults_no_factory():
    fields = dataclasses.fields(StreamConfig)
    assert [f.default for f in fields] == [1280, 720, 25, 5, 60, 50]
    assert all(f.default_factory is dataclasses.MISSING for f in fields)


def test_streamconfig_is_mutable_not_frozen():
    c = StreamConfig()
    c.width = 640
    assert c.width == 640


def test_streamconfig_eq_by_value():
    assert StreamConfig() == StreamConfig()
    assert StreamConfig(fps=30) != StreamConfig()
    assert StreamConfig(fps=30) == StreamConfig(fps=30)


def test_streamconfig_unhashable_exact_message():
    with pytest.raises(TypeError, match="unhashable type: 'StreamConfig'"):
        hash(StreamConfig())


def test_streamconfig_repr_exact():
    assert repr(StreamConfig()) == (
        "StreamConfig(width=1280, height=720, fps=25, chunk_frames=5, "
        "kv_window_frames=60, replay_anchor_every=50)"
    )


def test_streamconfig_module_and_dataclass_markers():
    assert StreamConfig.__module__ == "theama.avatar.streaming"
    assert s.__name__ == "theama.avatar.streaming"
    assert dataclasses.is_dataclass(StreamConfig)


# ------------------------------------------------------- session init contract


def _session(**kwargs):
    return StreamingAvatarSession(object(), object(), **kwargs)


def test_init_signature_exact():
    sig = inspect.signature(StreamingAvatarSession.__init__)
    assert list(sig.parameters) == ["self", "backbone", "identity_bank", "config"]
    assert sig.parameters["config"].default is None


def test_init_stores_backbone_and_identities_by_identity():
    backbone, bank = object(), object()
    ses = StreamingAvatarSession(backbone, bank)
    assert ses.backbone is backbone
    assert ses.identities is bank


def test_init_none_config_builds_fresh_streamconfig():
    ses = _session(config=None)
    assert type(ses.config) is StreamConfig
    assert ses.config == StreamConfig()


def test_init_default_configs_distinct_objects_per_session():
    a, b = _session(), _session()
    assert a.config is not b.config
    assert a.config == b.config


def test_init_custom_config_kept_by_identity():
    cfg = StreamConfig(fps=30, kv_window_frames=7)
    ses = _session(config=cfg)
    assert ses.config is cfg


def test_kv_cache_is_empty_deque_with_configured_maxlen():
    ses = _session()
    assert type(ses._kv_cache) is deque
    assert ses._kv_cache.maxlen == 60
    assert len(ses._kv_cache) == 0


def test_kv_cache_maxlen_follows_custom_config():
    ses = _session(config=StreamConfig(kv_window_frames=7))
    assert ses._kv_cache.maxlen == 7


def test_kv_deques_distinct_between_sessions():
    a, b = _session(), _session()
    assert a._kv_cache is not b._kv_cache
    a._kv_cache.append("x")
    assert len(a._kv_cache) == 1
    assert len(b._kv_cache) == 0


def test_frame_count_starts_at_zero():
    assert _session()._frame_count == 0


def test_kv_window_zero_maxlen_allowed_and_stays_empty():
    ses = _session(config=StreamConfig(kv_window_frames=0))
    assert ses._kv_cache.maxlen == 0
    ses._kv_cache.append("x")
    assert len(ses._kv_cache) == 0


def test_kv_window_negative_raises_valueerror_exact():
    with pytest.raises(ValueError, match="maxlen must be non-negative"):
        _session(config=StreamConfig(kv_window_frames=-1))


# -------------------------------------------------- skeleton raise contract


def test_push_audio_not_implemented_exact_message():
    with pytest.raises(NotImplementedError) as ei:
        _session().push_audio(object())
    assert str(ei.value) == "M6b: audio-driven streaming step"


def test_push_instruction_not_implemented_exact_message():
    with pytest.raises(NotImplementedError) as ei:
        _session().push_instruction("swap reference")
    assert str(ei.value) == "M6c: instruction channel"


def test_next_frames_not_implemented_exact_message():
    with pytest.raises(NotImplementedError) as ei:
        _session().next_frames()
    assert str(ei.value) == "M6b: streaming generation loop"


def test_not_implemented_is_runtimeerror_subclass():
    assert issubclass(NotImplementedError, RuntimeError)
    with pytest.raises(RuntimeError):
        _session().next_frames()


def test_push_audio_accepts_none_and_still_raises():
    with pytest.raises(NotImplementedError):
        _session().push_audio(None)


def test_failed_calls_do_not_mutate_session_state():
    ses = _session()
    for call in (
        lambda: ses.push_audio(b"\x00"),
        lambda: ses.push_instruction("hi"),
        lambda: ses.next_frames(),
    ):
        with pytest.raises(NotImplementedError):
            call()
    assert ses._frame_count == 0
    assert len(ses._kv_cache) == 0


def test_method_signatures_exact():
    sig_audio = inspect.signature(StreamingAvatarSession.push_audio)
    assert list(sig_audio.parameters) == ["self", "audio_chunk"]
    assert sig_audio.parameters["audio_chunk"].default is inspect.Parameter.empty
    sig_instr = inspect.signature(StreamingAvatarSession.push_instruction)
    assert list(sig_instr.parameters) == ["self", "text_or_voice"]
    sig_next = inspect.signature(StreamingAvatarSession.next_frames)
    assert list(sig_next.parameters) == ["self"]
