# SPDX-License-Identifier: Apache-2.0
"""Boundary-pin tests for theama.data.av_latent_cache (P1b AV latent cache).

test_m2_av_latent_cache.py covers the happy paths (fresh/resume planning,
drift guard, legacy fallback, retry budget end-to-end). This file pins the
module boundary semantics those tests leave unpinned: the exact __all__
surface and constants, stringized signatures, AVEncodePlan dataclass shape
and its direct-str-out_dir property quirk, path/key formatting edges
(negative and >=10000 indices), exact ValueError messages from
_check_max_retries, the resume=False / cache-invalidated ledger-bypass
quirks, exact manifest line ordering (reusable -> skipped -> todo), weight
propagation (0.0 kept, None absent), exact progress message formats
(including the retry-budget-exhausted suffix and the 40-char caption cut),
strict-mode partial-write behaviour (ledger updated, meta/summary never
written), best-effort ledger OSError swallows, and summary/sidecar exact
contents. Pure CPU: tiny real tensors via save_latent_atomic, no GPU, no
network, no ffmpeg.
"""

import inspect
import json
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data import latent_cache as lc  # noqa: E402
from theama.data import av_latent_cache as avc  # noqa: E402
from theama.data.latent_cache import save_latent_atomic  # noqa: E402

MODEL = "wan2.2-mock"


def sample(i, **kw):
    s = {
        "video": f"/media/v{i}.mp4",
        "audio": f"/media/a{i}.wav",
        "caption": f"caption{i}",
        "source": f"src{i}",
    }
    s.update(kw)
    return s


def encode_ok(s, video_dest, audio_dest):
    save_latent_atomic(torch.zeros(1, 4, 2, 8, 8), video_dest)
    save_latent_atomic(torch.zeros(1, 16, 8), audio_dest)


def encode_fail(s, video_dest, audio_dest):
    raise ValueError("bad clip")


def seed_valid_pair(out_dir, index):
    v, a = avc.av_latent_paths(out_dir, index)
    save_latent_atomic(torch.zeros(1, 4, 2, 8, 8), v)
    save_latent_atomic(torch.zeros(1, 16, 8), a)


def manifest_rows(out_dir):
    p = Path(out_dir) / avc.MANIFEST_NAME
    return [json.loads(line) for line in p.read_text().splitlines()]


# ---- module face ---------------------------------------------------------------


def test_all_exact_16_members_in_order():
    assert avc.__all__ == [
        "MANIFEST_NAME",
        "SUMMARY_NAME",
        "FAILURES_NAME",
        "REQUIRED_SAMPLE_KEYS",
        "AVEncodePlan",
        "av_latent_paths",
        "is_valid_video_latent",
        "is_valid_audio_latent",
        "latent_shape",
        "av_failure_key",
        "load_failure_ledger",
        "record_failure",
        "clear_failure",
        "reset_failure_ledger",
        "plan_av_encoding",
        "run_av_encoding",
    ]


def test_module_does_not_import_torch_at_top():
    assert not hasattr(avc, "torch")


def test_filename_constants_exact():
    assert avc.MANIFEST_NAME == "av_latents.jsonl"
    assert avc.SUMMARY_NAME == "av_latents.summary.json"
    assert avc.FAILURES_NAME == "av_failures.json"


def test_required_sample_keys_exact_tuple():
    assert avc.REQUIRED_SAMPLE_KEYS == ("video", "audio", "caption", "source")
    assert type(avc.REQUIRED_SAMPLE_KEYS) is tuple


def test_meta_name_reexport_identity():
    assert avc.META_NAME is lc.META_NAME
    assert avc.META_NAME == "meta.json"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("av_latent_paths", "(out_dir: 'str | Path', index: 'int') -> 'tuple[Path, Path]'"),
        ("latent_shape", "(path: 'str | Path', ndim: 'int') -> 'list[int] | None'"),
        ("is_valid_video_latent", "(path: 'str | Path') -> 'bool'"),
        ("is_valid_audio_latent", "(path: 'str | Path') -> 'bool'"),
        ("av_failure_key", "(index: 'int') -> 'str'"),
        ("load_failure_ledger", "(out_dir: 'str | Path') -> 'dict[str, dict]'"),
        ("record_failure", "(out_dir: 'str | Path', index: 'int', sample: 'dict', error: 'str') -> 'int'"),
        ("clear_failure", "(out_dir: 'str | Path', index: 'int') -> 'None'"),
        ("reset_failure_ledger", "(out_dir: 'str | Path') -> 'bool'"),
        (
            "plan_av_encoding",
            "(samples: 'list[dict]', out_dir: 'str | Path', model: 'str', "
            "resume: 'bool' = True, max_retries: 'int | None' = None) -> 'AVEncodePlan'",
        ),
        (
            "run_av_encoding",
            "(plan: 'AVEncodePlan', encode_fn, strict: 'bool' = False, "
            "progress=<built-in function print>, max_retries: 'int | None' = None) -> 'dict'",
        ),
    ],
)
def test_public_signatures_stringized(name, expected):
    assert str(inspect.signature(getattr(avc, name))) == expected


def test_run_progress_default_is_print_builtin():
    assert inspect.signature(avc.run_av_encoding).parameters["progress"].default is print


# ---- AVEncodePlan dataclass ------------------------------------------------------


def test_plan_is_dataclass_with_seven_fields_in_order():
    assert is_dataclass(avc.AVEncodePlan)
    assert avc.AVEncodePlan.__module__ == "theama.data.av_latent_cache"
    assert [(f.name, str(f.type)) for f in fields(avc.AVEncodePlan)] == [
        ("samples", "list[dict]"),
        ("out_dir", "Path"),
        ("model", "str"),
        ("reusable", "dict[int, dict]"),
        ("todo", "list[int]"),
        ("skipped", "dict[int, dict]"),
        ("cache_invalidated", "bool"),
    ]


def test_plan_defaults_and_mutability():
    p = avc.AVEncodePlan(samples=[], out_dir=Path("/od"), model="m")
    assert p.reusable == {} and p.todo == [] and p.skipped == {}
    assert p.cache_invalidated is False
    p.model = "changed"  # not frozen
    assert p.model == "changed"


def test_plan_mutable_defaults_are_per_instance():
    a = avc.AVEncodePlan([], Path("/a"), "m")
    b = avc.AVEncodePlan([], Path("/b"), "m")
    assert a.reusable is not b.reusable
    assert a.todo is not b.todo
    assert a.skipped is not b.skipped


def test_plan_sidecar_path_properties():
    p = avc.AVEncodePlan([], Path("/od"), "m")
    assert p.manifest_path == Path("/od/av_latents.jsonl")
    assert p.summary_path == Path("/od/av_latents.summary.json")


def test_plan_direct_str_out_dir_property_typeerror_quirk():
    # no __post_init__ coercion: a directly-constructed plan keeps a str
    # out_dir and the /-joining property then fails
    p = avc.AVEncodePlan([], "/od", "m")
    assert type(p.out_dir) is str
    with pytest.raises(TypeError) as exc:
        p.manifest_path
    assert str(exc.value) == "unsupported operand type(s) for /: 'str' and 'str'"


# ---- path / key formatting -------------------------------------------------------


@pytest.mark.parametrize(
    "index,stem",
    [(0, "sample0000"), (7, "sample0007"), (999, "sample0999"), (10000, "sample10000"), (-1, "sample-001")],
)
def test_av_latent_paths_padding_edges(tmp_path, index, stem):
    v, a = avc.av_latent_paths(tmp_path, index)
    assert v.name == f"{stem}_video.pt"
    assert a.name == f"{stem}_audio.pt"
    assert v.parent == tmp_path and a.parent == tmp_path


def test_av_latent_paths_returns_path_tuple_for_str_out_dir():
    v, a = avc.av_latent_paths("relative_od", 0)
    assert isinstance(v, Path) and isinstance(a, Path)


@pytest.mark.parametrize(
    "index,key",
    [(0, "sample0000"), (7, "sample0007"), (10000, "sample10000"), (-1, "sample-001")],
)
def test_av_failure_key_formatting(index, key):
    assert avc.av_failure_key(index) == key


# ---- _drifted -------------------------------------------------------------------


@pytest.mark.parametrize(
    "row,expected",
    [
        ({"video": "/media/v0.mp4", "audio": "/media/a0.wav"}, False),
        ({"video": "/media/v0.mp4", "audio": "/media/a0.wav", "caption": "OLD"}, False),  # caption edit is NOT drift
        ({"video": "/media/CHANGED.mp4", "audio": "/media/a0.wav"}, True),
        ({"video": "/media/v0.mp4", "audio": "/media/CHANGED.wav"}, True),
        ({}, True),  # missing keys read as drift
        ({"video": "/media/v0.mp4"}, True),
    ],
)
def test_drifted_media_only(row, expected):
    assert avc._drifted(sample(0), row) is expected


def test_drifted_path_sample_matches_str_row():
    s = sample(0)
    s["video"] = Path("/media/v0.mp4")
    assert avc._drifted(s, {"video": "/media/v0.mp4", "audio": "/media/a0.wav"}) is False


# ---- _check_max_retries (via both public entry points) ----------------------------


@pytest.mark.parametrize("bad", [True, False, 0, -3, 1.5, "2"])
def test_plan_rejects_bad_max_retries_message_exact(tmp_path, bad):
    with pytest.raises(ValueError) as exc:
        avc.plan_av_encoding([], tmp_path, MODEL, max_retries=bad)
    assert str(exc.value) == f"max_retries must be a positive int or None, got {bad!r}"


def test_run_rejects_bad_max_retries_before_touching_disk(tmp_path):
    plan = avc.AVEncodePlan([], tmp_path, MODEL)
    with pytest.raises(ValueError) as exc:
        avc.run_av_encoding(plan, encode_ok, max_retries=0)
    assert str(exc.value) == "max_retries must be a positive int or None, got 0"
    assert not (tmp_path / avc.MANIFEST_NAME).exists()


# ---- plan: meta.json handling -----------------------------------------------------


def test_plan_no_meta_not_invalidated(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.cache_invalidated is False
    assert plan.todo == [0]


def test_plan_meta_model_mismatch_invalidates(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": "other-model"}))
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.cache_invalidated is True
    assert plan.todo == [0]


def test_plan_meta_model_match_not_invalidated(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.cache_invalidated is False


@pytest.mark.parametrize("payload", ["not json {", "[1,2]", '"just a string"'])
def test_plan_meta_malformed_or_non_dict_not_invalidated(tmp_path, payload):
    (tmp_path / "meta.json").write_text(payload)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.cache_invalidated is False
    assert plan.todo == [0]


# ---- plan: samples copy / out_dir coercion ----------------------------------------


def test_plan_copies_sample_list_and_pathifies_out_dir(tmp_path):
    ss = [sample(0)]
    plan = avc.plan_av_encoding(ss, str(tmp_path), MODEL)
    assert plan.samples is not ss
    assert plan.samples == ss
    assert isinstance(plan.out_dir, Path)


def test_plan_empty_samples(tmp_path):
    plan = avc.plan_av_encoding([], tmp_path, MODEL)
    assert plan.reusable == {} and plan.todo == [] and plan.skipped == {}
    assert plan.cache_invalidated is False


# ---- plan: retry-budget ledger quirks ----------------------------------------------


def test_plan_budget_reached_marks_skipped(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    avc.record_failure(tmp_path, 0, sample(0), "boom2")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=2)
    assert plan.todo == []
    assert sorted(plan.skipped) == [0]


def test_plan_resume_false_ignores_ledger_quirk(tmp_path):
    # the ledger is only consulted inside the resume branch
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    avc.record_failure(tmp_path, 0, sample(0), "boom2")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, resume=False, max_retries=1)
    assert plan.skipped == {}
    assert plan.todo == [0]


def test_plan_cache_invalidated_ignores_ledger_quirk(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": "other-model"}))
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    assert plan.cache_invalidated is True
    assert plan.skipped == {}
    assert plan.todo == [0]


def test_plan_count_below_budget_goes_todo(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=2)
    assert plan.skipped == {}
    assert plan.todo == [0]


def test_plan_empty_ledger_entry_goes_todo(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    (tmp_path / avc.FAILURES_NAME).write_text(json.dumps({"sample0000": {}}))
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    assert plan.skipped == {}
    assert plan.todo == [0]


def test_plan_count_only_entry_last_error_defaults_empty(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    (tmp_path / avc.FAILURES_NAME).write_text(json.dumps({"sample0000": {"count": 5}}))
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=3)
    assert plan.skipped[0]["retries"] == 5
    assert plan.skipped[0]["last_error"] == ""


# ---- skipped row shape --------------------------------------------------------------


def test_skipped_row_key_order_and_values(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    row = plan.skipped[0]
    assert list(row.keys()) == [
        "index", "caption", "source", "video", "audio", "model", "skipped", "retries", "last_error",
    ]
    assert row == {
        "index": 0,
        "caption": "caption0",
        "source": "src0",
        "video": "/media/v0.mp4",
        "audio": "/media/a0.wav",
        "model": MODEL,
        "skipped": True,
        "retries": 1,
        "last_error": "boom",
    }
    assert row["skipped"] is True
    assert type(row["retries"]) is int


# ---- failure ledger wrappers ---------------------------------------------------------


def test_record_failure_returns_running_count(tmp_path):
    assert avc.record_failure(tmp_path, 3, sample(3), "RuntimeError: boom") == 1
    assert avc.record_failure(tmp_path, 3, sample(3), "RuntimeError: boom2") == 2


def test_record_failure_entry_key_order_and_fields(tmp_path):
    avc.record_failure(tmp_path, 3, sample(3), "RuntimeError: boom")
    ledger = avc.load_failure_ledger(tmp_path)
    assert list(ledger) == ["sample0003"]
    entry = ledger["sample0003"]
    assert list(entry.keys()) == ["caption", "video", "count", "error"]
    assert entry == {
        "caption": "caption3",
        "video": "/media/v3.mp4",
        "count": 1,
        "error": "RuntimeError: boom",
    }


def test_load_failure_ledger_missing_and_corrupt(tmp_path):
    assert avc.load_failure_ledger(tmp_path) == {}
    (tmp_path / avc.FAILURES_NAME).write_text("corrupt{{{")
    assert avc.load_failure_ledger(tmp_path) == {}


def test_clear_failure_idempotent(tmp_path):
    avc.record_failure(tmp_path, 3, sample(3), "e")
    avc.clear_failure(tmp_path, 3)
    assert avc.load_failure_ledger(tmp_path) == {}
    avc.clear_failure(tmp_path, 3)  # second clear is a no-op, no error
    assert avc.load_failure_ledger(tmp_path) == {}


def test_reset_failure_ledger_bool_contract(tmp_path):
    assert avc.reset_failure_ledger(tmp_path) is False
    avc.record_failure(tmp_path, 3, sample(3), "e")
    assert avc.reset_failure_ledger(tmp_path) is True
    assert avc.load_failure_ledger(tmp_path) == {}
    assert avc.reset_failure_ledger(tmp_path) is False


# ---- manifest candidate filtering (via load_reusable_rows semantics) ---------------


def _write_manifest(out_dir, rows_and_raw):
    p = Path(out_dir) / avc.MANIFEST_NAME
    with p.open("w") as fh:
        for item in rows_and_raw:
            fh.write(item if isinstance(item, str) else json.dumps(item) + "\n")


def test_plan_manifest_error_rows_dropped(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 0, "video": "/media/v0.mp4", "audio": "/media/a0.wav", "model": MODEL, "error": "x"},
    ])
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    # error row dropped -> no candidate -> index NOT fallback-blocked -> legacy fallback reuses
    assert sorted(plan.reusable) == [0]


def test_plan_manifest_model_mismatch_rows_dropped(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 0, "video": "/media/v0.mp4", "audio": "/media/a0.wav", "model": "other-model"},
    ])
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert sorted(plan.reusable) == [0]  # dropped row -> fallback allowed


@pytest.mark.parametrize("bad_index", [True, 1.5, "0", None])
def test_plan_manifest_non_int_index_rows_dropped(tmp_path, bad_index):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": bad_index, "video": "/media/v0.mp4", "audio": "/media/a0.wav", "model": MODEL},
    ])
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert sorted(plan.reusable) == [0]


def test_plan_manifest_garbage_lines_skipped(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, ["garbage line\n", "\n"])
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.todo == [0]


def test_plan_out_of_range_row_does_not_block_fallback(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 9, "video": "/media/v9.mp4", "audio": "/media/a9.wav", "model": MODEL},
    ])
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert sorted(plan.reusable) == [0]
    assert plan.todo == []


# ---- latent_shape / is_valid_* ------------------------------------------------------


def test_latent_shape_missing_path(tmp_path):
    assert avc.latent_shape(tmp_path / "nope.pt", 5) is None


def test_latent_shape_good_returns_list_of_int(tmp_path):
    p = tmp_path / "v.pt"
    save_latent_atomic(torch.zeros(1, 4, 2, 8, 8), p)
    shape = avc.latent_shape(p, 5)
    assert shape == [1, 4, 2, 8, 8]
    assert type(shape) is list
    assert all(type(d) is int for d in shape)


def test_latent_shape_wrong_ndim(tmp_path):
    p = tmp_path / "v.pt"
    save_latent_atomic(torch.zeros(1, 4, 2, 8, 8), p)
    assert avc.latent_shape(p, 3) is None


@pytest.mark.parametrize("fill", [float("nan"), float("inf"), float("-inf")])
def test_latent_shape_non_finite(tmp_path, fill):
    p = tmp_path / "bad.pt"
    save_latent_atomic(torch.full((1, 16, 8), fill), p)
    assert avc.latent_shape(p, 3) is None


def test_latent_shape_non_tensor_payload(tmp_path):
    p = tmp_path / "dict.pt"
    torch.save({"a": torch.zeros(1, 16, 8)}, p)
    assert avc.latent_shape(p, 3) is None


def test_latent_shape_corrupt_file(tmp_path):
    p = tmp_path / "corrupt.pt"
    p.write_bytes(b"\x00\x01garbage")
    assert avc.latent_shape(p, 5) is None


def test_latent_shape_accepts_str_path(tmp_path):
    p = tmp_path / "a.pt"
    save_latent_atomic(torch.zeros(1, 16, 8), p)
    assert avc.latent_shape(str(p), 3) == [1, 16, 8]


def test_is_valid_video_and_audio_latent_ndim_contract(tmp_path):
    v = tmp_path / "v.pt"
    a = tmp_path / "a.pt"
    save_latent_atomic(torch.zeros(1, 4, 2, 8, 8), v)
    save_latent_atomic(torch.zeros(1, 16, 8), a)
    assert avc.is_valid_video_latent(v) is True
    assert avc.is_valid_audio_latent(a) is True
    assert avc.is_valid_audio_latent(v) is False  # 5D is not a 3D audio latent
    assert avc.is_valid_video_latent(a) is False
    assert avc.is_valid_video_latent(tmp_path / "missing.pt") is False


# ---- _reusable_row ------------------------------------------------------------------


def test_reusable_row_golden_key_order_and_values(tmp_path):
    seed_valid_pair(tmp_path, 0)
    row = avc._reusable_row(sample(0), 0, tmp_path, MODEL)
    assert list(row.keys()) == [
        "index", "caption", "source", "video", "audio", "model",
        "video_latent", "audio_latent", "video_shape", "audio_shape", "reused",
    ]
    assert row == {
        "index": 0,
        "caption": "caption0",
        "source": "src0",
        "video": "/media/v0.mp4",
        "audio": "/media/a0.wav",
        "model": MODEL,
        "video_latent": str(tmp_path / "sample0000_video.pt"),
        "audio_latent": str(tmp_path / "sample0000_audio.pt"),
        "video_shape": [1, 4, 2, 8, 8],
        "audio_shape": [1, 16, 8],
        "reused": True,
    }
    assert row["reused"] is True


def test_reusable_row_none_when_either_side_invalid(tmp_path):
    seed_valid_pair(tmp_path, 0)
    (tmp_path / "sample0000_audio.pt").unlink()
    assert avc._reusable_row(sample(0), 0, tmp_path, MODEL) is None
    seed_valid_pair(tmp_path, 1)
    (tmp_path / "sample0001_video.pt").write_bytes(b"junk")
    assert avc._reusable_row(sample(1), 1, tmp_path, MODEL) is None


# ---- plan: reuse / drift / legacy fallback -------------------------------------------


def test_plan_caption_edit_reuses_with_new_caption(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 0, "caption": "OLD CAPTION", "source": "src0",
         "video": "/media/v0.mp4", "audio": "/media/a0.wav", "model": MODEL, "reused": True},
    ])
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert sorted(plan.reusable) == [0]
    assert plan.reusable[0]["caption"] == "caption0"  # current sample caption wins


def test_plan_legacy_fallback_seeds_without_manifest_row(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert sorted(plan.reusable) == [0]
    assert plan.todo == []


def test_plan_drifted_row_blocks_fallback_despite_valid_pt(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 0, "caption": "c", "source": "s",
         "video": "/media/CHANGED.mp4", "audio": "/media/a0.wav", "model": MODEL},
    ])
    seed_valid_pair(tmp_path, 0)  # valid .pt on disk but the row spoke: media changed
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.reusable == {}
    assert plan.todo == [0]


def test_plan_resume_false_never_falls_back(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, resume=False)
    assert plan.reusable == {}
    assert plan.todo == [0]
    assert plan.cache_invalidated is False  # meta not even read


def test_plan_invalidated_never_falls_back(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model": "other-model"}))
    seed_valid_pair(tmp_path, 0)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    assert plan.cache_invalidated is True
    assert plan.reusable == {}
    assert plan.todo == [0]


# ---- run: manifest line ordering + encoder invocation ---------------------------------


def _seed_reuse_scenario(tmp_path):
    """idx2 cached via manifest row, idx0 budget-skipped, idx1 todo."""
    (tmp_path / "meta.json").write_text(json.dumps({"model": MODEL}))
    _write_manifest(tmp_path, [
        {"index": 2, "caption": "caption2", "source": "src2",
         "video": "/media/v2.mp4", "audio": "/media/a2.wav", "model": MODEL, "reused": True},
    ])
    seed_valid_pair(tmp_path, 2)
    avc.record_failure(tmp_path, 0, sample(0), "old boom")


def test_run_manifest_order_reusable_then_skipped_then_todo(tmp_path):
    _seed_reuse_scenario(tmp_path)
    ss = [sample(0), sample(1), sample(2)]
    plan = avc.plan_av_encoding(ss, tmp_path, MODEL, max_retries=1)
    assert sorted(plan.reusable) == [2]
    assert sorted(plan.skipped) == [0]
    assert plan.todo == [1]
    calls = []
    avc.run_av_encoding(
        plan,
        lambda s, vd, ad: (calls.append(s["caption"]), encode_ok(s, vd, ad)),
        progress=lambda *a: None,
        max_retries=1,
    )
    assert calls == ["caption1"]  # encoder only sees todo indices
    assert [r["index"] for r in manifest_rows(tmp_path)] == [2, 0, 1]


def test_run_reusable_rows_written_verbatim(tmp_path):
    _seed_reuse_scenario(tmp_path)
    ss = [sample(0), sample(1), sample(2)]
    plan = avc.plan_av_encoding(ss, tmp_path, MODEL, max_retries=1)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None, max_retries=1)
    rows = manifest_rows(tmp_path)
    assert rows[0]["reused"] is True and rows[0]["video_shape"] == [1, 4, 2, 8, 8]
    assert rows[1]["skipped"] is True and rows[1]["last_error"] == "old boom"
    assert rows[2]["reused"] is False and "error" not in rows[2]


# ---- run: weight propagation -----------------------------------------------------------


def test_run_weight_propagated_to_success_row(tmp_path):
    plan = avc.plan_av_encoding([sample(0, weight=0.5)], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    row = manifest_rows(tmp_path)[0]
    assert row["weight"] == 0.5


def test_run_weight_zero_is_kept(tmp_path):
    plan = avc.plan_av_encoding([sample(0, weight=0.0)], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    row = manifest_rows(tmp_path)[0]
    assert "weight" in row
    assert row["weight"] == 0.0


def test_run_weight_absent_when_unset(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    assert "weight" not in manifest_rows(tmp_path)[0]


def test_run_weight_present_on_error_row_before_error_key(tmp_path):
    plan = avc.plan_av_encoding([sample(0, weight=0.25)], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_fail, progress=lambda *a: None)
    row = manifest_rows(tmp_path)[0]
    assert list(row.keys()) == [
        "index", "caption", "source", "video", "audio", "model", "weight", "error",
    ]
    assert row["weight"] == 0.25
    assert row["error"] == "ValueError: bad clip"


# ---- run: progress message formats ------------------------------------------------------


def test_run_success_progress_format(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    logs = []
    avc.run_av_encoding(plan, encode_ok, progress=logs.append)
    assert logs == ["[1/1] caption0 video[1, 4, 2, 8, 8] audio[1, 16, 8]"]


def test_run_failure_progress_format_no_budget(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    logs = []
    avc.run_av_encoding(plan, encode_fail, progress=logs.append)
    assert logs == ["[1/1] caption0 FAILED (ValueError: bad clip)"]


def test_run_failure_progress_exhausted_suffix_exact(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    logs = []
    avc.run_av_encoding(plan, encode_fail, progress=logs.append, max_retries=1)
    assert logs == [
        "[1/1] caption0 FAILED (ValueError: bad clip)"
        " — retry budget exhausted (1 attempts), skipping on later runs"
    ]


def test_run_failure_progress_not_exhausted_has_no_suffix(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=3)
    logs = []
    avc.run_av_encoding(plan, encode_fail, progress=logs.append, max_retries=3)
    assert logs == ["[1/1] caption0 FAILED (ValueError: bad clip)"]


def test_run_progress_caption_truncated_at_40_chars(tmp_path):
    plan = avc.plan_av_encoding([sample(0, caption="x" * 50)], tmp_path, MODEL)
    logs = []
    avc.run_av_encoding(plan, encode_ok, progress=logs.append)
    assert logs == ["[1/1] " + "x" * 40 + " video[1, 4, 2, 8, 8] audio[1, 16, 8]"]


# ---- run: error rows / strict / encode None ----------------------------------------------


def test_run_error_row_key_order_no_weight(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_fail, progress=lambda *a: None)
    row = manifest_rows(tmp_path)[0]
    assert list(row.keys()) == ["index", "caption", "source", "video", "audio", "model", "error"]
    assert row["error"] == "ValueError: bad clip"


def test_run_error_format_type_name_colon_message(tmp_path):
    def boom(s, vd, ad):
        raise RuntimeError("vae oom")

    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    avc.run_av_encoding(plan, boom, progress=lambda *a: None)
    assert manifest_rows(tmp_path)[0]["error"] == "RuntimeError: vae oom"


def test_run_contract_violation_recorded_not_cached(tmp_path):
    def silent(s, vd, ad):
        return None  # encoder "succeeds" but leaves no files

    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    avc.run_av_encoding(plan, silent, progress=lambda *a: None)
    row = manifest_rows(tmp_path)[0]
    assert row["error"] == "RuntimeError: encoder left missing/corrupt latents — refusing to cache"
    assert "video_latent" not in row


def test_run_encode_none_with_empty_todo_is_fine(tmp_path):
    plan = avc.plan_av_encoding([], tmp_path, MODEL)
    summary = avc.run_av_encoding(plan, None, progress=lambda *a: None)
    assert summary == {"model": MODEL, "total": 0, "encoded": 0, "reused": 0, "failed": 0}


def test_run_encode_none_with_pending_becomes_error_row(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    logs = []
    avc.run_av_encoding(plan, None, progress=logs.append)
    row = manifest_rows(tmp_path)[0]
    assert row["error"] == "RuntimeError: no encoder available for pending samples"
    assert logs == ["[1/1] caption0 FAILED (RuntimeError: no encoder available for pending samples)"]


def test_run_strict_reraises_and_writes_nothing_further(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    with pytest.raises(ValueError, match="bad clip"):
        avc.run_av_encoding(plan, encode_fail, strict=True, progress=lambda *a: None)
    # the raise happens before the row write and before meta/summary sidecars
    assert (tmp_path / avc.MANIFEST_NAME).read_text() == ""
    assert not (tmp_path / "meta.json").exists()
    assert not (tmp_path / avc.SUMMARY_NAME).exists()


def test_run_strict_with_budget_records_ledger_then_raises(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=3)
    with pytest.raises(ValueError, match="bad clip"):
        avc.run_av_encoding(plan, encode_fail, strict=True, progress=lambda *a: None, max_retries=3)
    ledger = avc.load_failure_ledger(tmp_path)
    assert ledger == {
        "sample0000": {
            "caption": "caption0",
            "video": "/media/v0.mp4",
            "count": 1,
            "error": "ValueError: bad clip",
        }
    }
    assert (tmp_path / avc.MANIFEST_NAME).read_text() == ""
    assert not (tmp_path / "meta.json").exists()


# ---- run: best-effort ledger OSError swallows ----------------------------------------------


def test_run_record_failure_oserror_swallowed_no_suffix(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(avc, "record_failure", boom)
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    logs = []
    summary = avc.run_av_encoding(plan, encode_fail, progress=logs.append, max_retries=1)
    # count falls back to 0 -> never "exhausted" -> no suffix
    assert logs == ["[1/1] caption0 FAILED (ValueError: bad clip)"]
    assert summary["failed"] == 1


def test_run_clear_failure_oserror_never_fails_good_encode(tmp_path, monkeypatch):
    avc.record_failure(tmp_path, 0, sample(0), "prev")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=5)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(avc, "clear_failure", boom)
    summary = avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None, max_retries=5)
    assert summary["encoded"] == 1
    # ledger upkeep failed -> the stale entry survives
    assert avc.load_failure_ledger(tmp_path)["sample0000"]["error"] == "prev"


# ---- run: ledger lifecycle / summary / sidecars ----------------------------------------------


def test_run_success_clears_ledger_entry(tmp_path):
    avc.record_failure(tmp_path, 0, sample(0), "prev")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=5)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None, max_retries=5)
    assert avc.load_failure_ledger(tmp_path) == {}
    plan2 = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=5)
    assert sorted(plan2.reusable) == [0]
    assert plan2.todo == []


def test_run_skipped_rows_in_manifest_but_excluded_from_summary(tmp_path):
    avc.record_failure(tmp_path, 0, sample(0), "boom")
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL, max_retries=1)
    calls = []
    logs = []
    summary = avc.run_av_encoding(
        plan,
        lambda s, vd, ad: calls.append(s),
        progress=logs.append,
        max_retries=1,
    )
    assert calls == []  # encoder never touched for skipped samples
    assert logs == []  # and no progress line either
    assert summary == {"model": MODEL, "total": 0, "encoded": 0, "reused": 0, "failed": 0, "skipped": 1}
    rows = manifest_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["skipped"] is True


def test_run_summary_skipped_key_only_with_budget(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    summary = avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    assert summary == {"model": MODEL, "total": 1, "encoded": 1, "reused": 0, "failed": 0}
    assert "skipped" not in summary
    other = tmp_path / "b"
    other.mkdir()
    plan = avc.plan_av_encoding([sample(0)], other, MODEL, max_retries=2)
    summary = avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None, max_retries=2)
    assert summary["skipped"] == 0


def test_run_summary_file_exact_bytes(tmp_path):
    plan = avc.plan_av_encoding([], tmp_path, MODEL)
    avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    text = (tmp_path / avc.SUMMARY_NAME).read_text()
    assert text == (
        '{\n  "model": "' + MODEL + '",\n  "total": 0,\n  "encoded": 0,'
        '\n  "reused": 0,\n  "failed": 0\n}\n'
    )


def test_run_meta_written_even_when_all_failed(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    summary = avc.run_av_encoding(plan, encode_fail, progress=lambda *a: None)
    assert summary["failed"] == 1
    assert json.loads((tmp_path / "meta.json").read_text()) == {"model": MODEL}


def test_run_return_value_is_summary_dict(tmp_path):
    plan = avc.plan_av_encoding([sample(0)], tmp_path, MODEL)
    summary = avc.run_av_encoding(plan, encode_ok, progress=lambda *a: None)
    assert type(summary) is dict
    assert summary["model"] == MODEL
