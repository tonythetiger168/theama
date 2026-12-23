# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.data.text_cache (P1b text-embedding cache).

Base coverage (test_m2_text_cache.py) exercises the happy-path behaviours
end to end; this suite pins the module-face and boundary semantics that
were previously unpinned: __all__ / re-export identities, stringified
signatures, exact error messages and args, dataclass field order and
defaults, the failure-ledger file format, plan/run edge semantics
(missing-meta reuse quirk, seq_len recovery rules, dedup sharing, retry
budget boundary, strict side effects, manifest/summary byte formats).

All values were probed against the real module before writing (pure CPU,
no network / GPU / ffmpeg / weights).
"""

import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import pytest
import torch

import theama.data.latent_cache as lc
import theama.data.text_cache as tc
from theama.data.latent_cache import save_latent_atomic, write_cache_meta


def _mkpt(path, L=4, D=8):
    save_latent_atomic(torch.full((L, D), 0.5), path)


def _samples(*captions):
    return [{"caption": c, "video": f"/v/{i}.mp4"} for i, c in enumerate(captions)]


def _read_manifest(d):
    return [json.loads(line) for line in Path(d, "text_latents.jsonl").read_text().splitlines()]


# ---- module face ----------------------------------------------------------


class TestModuleFace:
    def test_all_golden(self):
        assert tc.__all__ == [
            "MANIFEST_NAME", "SUMMARY_NAME", "FAILURES_NAME", "TextEncodePlan",
            "text_latent_path", "is_valid_text_latent", "load_failure_ledger",
            "record_failure", "clear_failure", "reset_failure_ledger",
            "plan_text_encoding", "run_text_encoding",
        ]

    def test_name_constants(self):
        assert tc.MANIFEST_NAME == "text_latents.jsonl"
        assert tc.SUMMARY_NAME == "text_latents.summary.json"
        assert tc.FAILURES_NAME == "text_failures.json"

    def test_meta_name_reexport_identity(self):
        assert tc.META_NAME is lc.META_NAME == "meta.json"

    def test_function_reexport_identities(self):
        assert tc.is_valid_latent is lc.is_valid_latent
        assert tc.load_reusable_rows is lc.load_reusable_rows
        assert tc.read_cache_meta is lc.read_cache_meta
        assert tc.write_cache_meta is lc.write_cache_meta
        assert tc.summarize_encoding is lc.summarize_encoding

    def test_latent_shape_comes_from_av_latent_cache(self):
        assert tc.latent_shape.__module__ == "theama.data.av_latent_cache"


class TestSignatures:
    @pytest.mark.parametrize("name,expected", [
        ("text_latent_path", "(out_dir: 'str | Path', caption: 'str') -> 'Path'"),
        ("is_valid_text_latent", "(path: 'str | Path') -> 'bool'"),
        ("load_failure_ledger", "(out_dir: 'str | Path') -> 'dict[str, dict]'"),
        ("record_failure", "(out_dir: 'str | Path', caption: 'str', error: 'str') -> 'int'"),
        ("clear_failure", "(out_dir: 'str | Path', caption: 'str') -> 'None'"),
        ("reset_failure_ledger", "(out_dir: 'str | Path') -> 'bool'"),
    ])
    def test_helper_signatures(self, name, expected):
        assert str(inspect.signature(getattr(tc, name))) == expected

    def test_plan_signature_defaults(self):
        assert str(inspect.signature(tc.plan_text_encoding)) == (
            "(samples: 'list[dict]', out_dir: 'str | Path', model: 'str', "
            "resume: 'bool' = True, max_retries: 'int | None' = None) -> 'TextEncodePlan'"
        )

    def test_run_signature_defaults(self):
        sig = inspect.signature(tc.run_text_encoding)
        assert str(sig) == (
            "(plan: 'TextEncodePlan', encode_fn, strict: 'bool' = False, "
            "progress=<built-in function print>, max_retries: 'int | None' = None) -> 'dict'"
        )
        assert sig.parameters["progress"].default is print


# ---- text_latent_path -----------------------------------------------------


class TestTextLatentPath:
    def test_golden_digest(self):
        p = tc.text_latent_path("/tmp/out", "hello world")
        assert p.name == "text_b94d27b9934d3e08.pt"
        assert p.name == f"text_{hashlib.sha256(b'hello world').hexdigest()[:16]}.pt"

    def test_cjk_utf8_digest_golden(self):
        assert tc.text_latent_path("/tmp/out", "你好，世界").name == "text_46932f1e6ea5216e.pt"

    def test_returns_path_under_out_dir_and_accepts_str(self):
        p = tc.text_latent_path("rel", "x")
        assert isinstance(p, Path)
        assert p.parent == Path("rel")

    def test_whitespace_padded_caption_accepted(self):
        assert tc.text_latent_path("/tmp/o", "  x  ").name == "text_2e4de7dbf61befdb.pt"

    @pytest.mark.parametrize("bad", ["", "   ", None, 123, 4.5, True, ["x"], b"bytes"])
    def test_bad_caption_exact_error(self, bad):
        with pytest.raises(ValueError) as ei:
            tc.text_latent_path("/tmp/o", bad)
        assert str(ei.value) == "caption must be a non-empty string"
        assert ei.value.args == ("caption must be a non-empty string",)


class TestCaptionDigest:
    def test_golden(self):
        assert tc._caption_digest("hello world") == "text_b94d27b9934d3e08"

    def test_equals_path_stem(self):
        assert tc._caption_digest("hello world") == (
            tc.text_latent_path("", "hello world").name.removesuffix(".pt")
        )


class TestCheckMaxRetries:
    @pytest.mark.parametrize("ok", [None, 1, 3])
    def test_accepts(self, ok):
        tc._check_max_retries(ok)  # no raise

    @pytest.mark.parametrize("bad,msg", [
        (0, "max_retries must be a positive int or None, got 0"),
        (-1, "max_retries must be a positive int or None, got -1"),
        (True, "max_retries must be a positive int or None, got True"),
        (False, "max_retries must be a positive int or None, got False"),
        (1.5, "max_retries must be a positive int or None, got 1.5"),
        ("3", "max_retries must be a positive int or None, got '3'"),
    ])
    def test_rejects_exact_message(self, bad, msg):
        with pytest.raises(ValueError) as ei:
            tc._check_max_retries(bad)
        assert str(ei.value) == msg


# ---- TextEncodePlan dataclass ---------------------------------------------


class TestTextEncodePlan:
    def test_is_dataclass_in_module(self):
        assert dataclasses.is_dataclass(tc.TextEncodePlan)
        assert tc.TextEncodePlan.__module__ == "theama.data.text_cache"

    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(tc.TextEncodePlan)] == [
            "samples", "out_dir", "model", "reusable", "todo", "skipped",
            "cache_invalidated",
        ]

    def test_field_types_stringified(self):
        types = {f.name: f.type for f in dataclasses.fields(tc.TextEncodePlan)}
        assert types == {
            "samples": "list[dict]", "out_dir": "Path", "model": "str",
            "reusable": "dict[int, dict]", "todo": "list[int]",
            "skipped": "dict[int, dict]", "cache_invalidated": "bool",
        }

    def test_defaults(self):
        fs = {f.name: f for f in dataclasses.fields(tc.TextEncodePlan)}
        for name in ("samples", "out_dir", "model"):
            assert fs[name].default is dataclasses.MISSING
            assert fs[name].default_factory is dataclasses.MISSING
        assert fs["reusable"].default_factory is dict
        assert fs["todo"].default_factory is list
        assert fs["skipped"].default_factory is dict
        assert fs["cache_invalidated"].default is False

    def test_not_frozen_mutable(self):
        pl = tc.TextEncodePlan(samples=[], out_dir=Path("/tmp/o"), model="m")
        pl.model = "m2"
        assert pl.model == "m2"

    def test_mutable_defaults_are_per_instance(self):
        a = tc.TextEncodePlan(samples=[], out_dir=Path("/tmp/a"), model="m")
        b = tc.TextEncodePlan(samples=[], out_dir=Path("/tmp/b"), model="m")
        assert a.reusable is not b.reusable
        assert a.todo is not b.todo
        assert a.skipped is not b.skipped

    def test_paths_are_readonly_properties(self, tmp_path):
        pl = tc.TextEncodePlan(samples=[], out_dir=tmp_path, model="m")
        assert pl.manifest_path == tmp_path / "text_latents.jsonl"
        assert pl.summary_path == tmp_path / "text_latents.summary.json"
        assert "manifest_path" not in {f.name for f in dataclasses.fields(pl)}
        with pytest.raises(AttributeError):
            pl.manifest_path = tmp_path / "other.jsonl"

    def test_repr_golden(self, tmp_path):
        pl = tc.TextEncodePlan(samples=[], out_dir=tmp_path, model="m")
        assert repr(pl) == (
            f"TextEncodePlan(samples=[], out_dir={tmp_path!r}, model='m', "
            "reusable={}, todo=[], skipped={}, cache_invalidated=False)"
        )


# ---- failure ledger ---------------------------------------------------------


class TestFailureLedger:
    def test_load_missing_returns_empty(self, tmp_path):
        assert tc.load_failure_ledger(tmp_path) == {}

    def test_load_corrupt_json_returns_empty(self, tmp_path):
        Path(tmp_path, "text_failures.json").write_text("{not json")
        assert tc.load_failure_ledger(tmp_path) == {}

    def test_load_non_dict_json_returns_empty(self, tmp_path):
        Path(tmp_path, "text_failures.json").write_text("[1, 2]")
        assert tc.load_failure_ledger(tmp_path) == {}

    def test_load_valid_roundtrip(self, tmp_path):
        Path(tmp_path, "text_failures.json").write_text('{"a": {"count": 2}}')
        assert tc.load_failure_ledger(tmp_path) == {"a": {"count": 2}}

    def test_record_increments_per_caption(self, tmp_path):
        assert tc.record_failure(tmp_path, "cap one", "RuntimeError: boom") == 1
        assert tc.record_failure(tmp_path, "cap one", "RuntimeError: boom2") == 2
        assert tc.record_failure(tmp_path, "cap two", "OOM") == 1

    def test_record_file_bytes_golden(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        raw = Path(tmp_path, "text_failures.json").read_text()
        assert raw == (
            '{\n  "text_5205941ad8d71805": {\n    "caption": "cap one",\n'
            '    "count": 1,\n    "error": "E1"\n  }\n}\n'
        )

    def test_record_entry_shape(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        tc.record_failure(tmp_path, "cap one", "E2")
        ledger = json.loads(Path(tmp_path, "text_failures.json").read_text())
        assert ledger == {"text_5205941ad8d71805": {
            "caption": "cap one", "count": 2, "error": "E2"}}

    def test_record_leaves_no_tmp_file(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        assert [p.name for p in tmp_path.iterdir()] == ["text_failures.json"]

    def test_record_cjk_caption_not_ascii_escaped(self, tmp_path):
        tc.record_failure(tmp_path, "你好", "E")
        raw = Path(tmp_path, "text_failures.json").read_text()
        assert '"caption": "你好"' in raw

    def test_clear_removes_only_that_entry(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        tc.record_failure(tmp_path, "cap two", "E2")
        tc.clear_failure(tmp_path, "cap one")
        ledger = json.loads(Path(tmp_path, "text_failures.json").read_text())
        assert list(ledger) == ["text_889e91915fc3eda9"]

    def test_clear_absent_key_does_not_rewrite(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        p = Path(tmp_path, "text_failures.json")
        before = p.stat().st_mtime_ns
        tc.clear_failure(tmp_path, "never-present")
        assert p.stat().st_mtime_ns == before

    def test_clear_last_entry_writes_empty_object(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        tc.clear_failure(tmp_path, "cap one")
        assert Path(tmp_path, "text_failures.json").read_text() == "{}\n"

    def test_clear_on_missing_file_creates_nothing(self, tmp_path):
        tc.clear_failure(tmp_path, "x")
        assert not Path(tmp_path, "text_failures.json").exists()

    def test_reset_existing_then_missing(self, tmp_path):
        tc.record_failure(tmp_path, "cap one", "E1")
        assert tc.reset_failure_ledger(tmp_path) is True
        assert not Path(tmp_path, "text_failures.json").exists()
        assert tc.reset_failure_ledger(tmp_path) is False


# ---- is_valid_text_latent ---------------------------------------------------


class TestIsValidTextLatent:
    def test_finite_2d_accepted(self, tmp_path):
        p = tmp_path / "t.pt"
        _mkpt(p, L=3, D=4)
        assert tc.is_valid_text_latent(p) is True

    def test_3d_rejected(self, tmp_path):
        p = tmp_path / "t.pt"
        save_latent_atomic(torch.zeros(3, 4, 5), p)
        assert tc.is_valid_text_latent(p) is False

    def test_nan_rejected(self, tmp_path):
        p = tmp_path / "t.pt"
        t = torch.zeros(3, 4)
        t[1, 1] = float("nan")
        save_latent_atomic(t, p)
        assert tc.is_valid_text_latent(p) is False

    def test_inf_rejected(self, tmp_path):
        p = tmp_path / "t.pt"
        t = torch.zeros(3, 4)
        t[0, 0] = float("inf")
        save_latent_atomic(t, p)
        assert tc.is_valid_text_latent(p) is False

    def test_corrupt_rejected(self, tmp_path):
        p = tmp_path / "t.pt"
        p.write_bytes(b"garbage")
        assert tc.is_valid_text_latent(p) is False

    def test_missing_rejected(self, tmp_path):
        assert tc.is_valid_text_latent(tmp_path / "nope.pt") is False

    def test_zero_row_2d_accepted_quirk(self, tmp_path):
        p = tmp_path / "t.pt"
        save_latent_atomic(torch.zeros(0, 4), p)
        assert tc.is_valid_text_latent(p) is True


# ---- plan_text_encoding -----------------------------------------------------


class TestPlanTextEncoding:
    def test_fresh_all_todo(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("a", "b"), tmp_path, "m")
        assert pl.todo == [0, 1]
        assert pl.reusable == {}
        assert pl.skipped == {}
        assert pl.cache_invalidated is False

    def test_out_dir_coerced_and_samples_copied(self, tmp_path):
        src = _samples("a")
        pl = tc.plan_text_encoding(src, str(tmp_path), "m")
        assert isinstance(pl.out_dir, Path)
        assert pl.samples == src and pl.samples is not src

    def test_reusable_row_golden_with_seq_len_recovery(self, tmp_path):
        dest = tc.text_latent_path(tmp_path, "a")
        _mkpt(dest)
        Path(tmp_path, "text_latents.jsonl").write_text(json.dumps({
            "index": 0, "caption": "a", "model": "umT5-xxl",
            "text_latent": str(dest), "shape": [4, 8], "reused": False,
            "seq_len": 3}) + "\n")
        pl = tc.plan_text_encoding(_samples("a", "b"), tmp_path, "umT5-xxl")
        assert pl.todo == [1]
        assert pl.reusable == {0: {
            "index": 0, "caption": "a", "model": "umT5-xxl",
            "text_latent": str(dest), "shape": [4, 8], "reused": True,
            "seq_len": 3}}

    def test_caption_edit_drops_seq_len_and_reencodes(self, tmp_path):
        dest = tc.text_latent_path(tmp_path, "a")
        _mkpt(dest)
        Path(tmp_path, "text_latents.jsonl").write_text(json.dumps({
            "index": 0, "caption": "a", "model": "m", "text_latent": str(dest),
            "shape": [4, 8], "reused": False, "seq_len": 3}) + "\n")
        pl = tc.plan_text_encoding(_samples("a-EDITED"), tmp_path, "m")
        assert pl.reusable == {}
        assert pl.todo == [0]

    def test_old_row_without_seq_len_adds_no_key(self, tmp_path):
        dest = tc.text_latent_path(tmp_path, "a")
        _mkpt(dest)
        Path(tmp_path, "text_latents.jsonl").write_text(json.dumps({
            "index": 0, "caption": "a", "model": "m", "text_latent": str(dest),
            "shape": [4, 8], "reused": True}) + "\n")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m")
        assert "seq_len" not in pl.reusable[0]

    def test_manifest_model_mismatch_row_reused_without_seq_len(self, tmp_path):
        # The .pt is what gates reuse; a manifest row for another model is
        # ignored for seq_len recovery but does NOT block reuse.
        dest = tc.text_latent_path(tmp_path, "a")
        _mkpt(dest)
        Path(tmp_path, "text_latents.jsonl").write_text(json.dumps({
            "index": 0, "caption": "a", "model": "OLD", "text_latent": str(dest),
            "shape": [4, 8], "reused": False, "seq_len": 9}) + "\n")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m")
        assert pl.reusable == {0: {
            "index": 0, "caption": "a", "model": "m", "text_latent": str(dest),
            "shape": [4, 8], "reused": True}}

    def test_missing_meta_does_not_invalidate_quirk(self, tmp_path):
        # No meta.json -> meta is falsy -> treated as no-mismatch; the row
        # is labelled with the *requested* model.
        dest = tc.text_latent_path(tmp_path, "a")
        _mkpt(dest)
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "OTHER-MODEL")
        assert pl.cache_invalidated is False
        assert pl.reusable[0]["model"] == "OTHER-MODEL"
        assert pl.reusable[0]["reused"] is True

    def test_meta_match_reuses(self, tmp_path):
        _mkpt(tc.text_latent_path(tmp_path, "a"))
        write_cache_meta(tmp_path, "m1")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m1")
        assert pl.cache_invalidated is False
        assert sorted(pl.reusable) == [0]

    def test_meta_mismatch_invalidates_whole_cache(self, tmp_path):
        _mkpt(tc.text_latent_path(tmp_path, "a"))
        write_cache_meta(tmp_path, "m1")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m2")
        assert pl.cache_invalidated is True
        assert pl.reusable == {}
        assert pl.todo == [0]

    def test_resume_false_ignores_cache_and_meta(self, tmp_path):
        _mkpt(tc.text_latent_path(tmp_path, "a"))
        write_cache_meta(tmp_path, "m")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m", resume=False)
        assert pl.todo == [0]
        assert pl.reusable == {}
        assert pl.cache_invalidated is False

    def test_ledger_at_budget_planned_skipped_golden(self, tmp_path):
        tc.record_failure(tmp_path, "bad", "E1")
        tc.record_failure(tmp_path, "bad", "E2")
        tc.record_failure(tmp_path, "edge", "E1")
        pl = tc.plan_text_encoding(_samples("bad", "edge", "ok"), tmp_path, "m",
                                   max_retries=2)
        assert pl.todo == [1, 2]
        assert pl.skipped == {0: {
            "index": 0, "caption": "bad", "model": "m", "skipped": True,
            "retries": 2, "last_error": "E2"}}

    def test_ledger_below_budget_stays_todo(self, tmp_path):
        tc.record_failure(tmp_path, "bad", "E1")
        pl = tc.plan_text_encoding(_samples("bad"), tmp_path, "m", max_retries=2)
        assert pl.todo == [0]
        assert pl.skipped == {}

    def test_max_retries_none_ignores_existing_ledger(self, tmp_path):
        tc.record_failure(tmp_path, "bad", "E1")
        tc.record_failure(tmp_path, "bad", "E2")
        pl = tc.plan_text_encoding(_samples("bad"), tmp_path, "m")
        assert pl.todo == [0]
        assert pl.skipped == {}

    def test_invalid_max_retries_rejected(self, tmp_path):
        with pytest.raises(ValueError) as ei:
            tc.plan_text_encoding(_samples("a"), tmp_path, "m", max_retries=0)
        assert str(ei.value) == "max_retries must be a positive int or None, got 0"


# ---- run_text_encoding ------------------------------------------------------


class TestRunTextEncoding:
    def test_fresh_run_summary_meta_and_calls(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("cat", "dog"), tmp_path, "m1")
        calls = []

        def enc(sample, dest):
            calls.append(sample["caption"])
            _mkpt(dest, L=5, D=4)
            return 5

        summary = tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        assert calls == ["cat", "dog"]
        assert summary == {"model": "m1", "total": 2, "encoded": 2,
                           "reused": 0, "failed": 0}
        assert "skipped" not in summary
        assert json.loads(Path(tmp_path, "meta.json").read_text()) == {"model": "m1"}
        assert Path(tmp_path, "text_latents.summary.json").read_text() == (
            '{\n  "model": "m1",\n  "total": 2,\n  "encoded": 2,\n'
            '  "reused": 0,\n  "failed": 0\n}\n'
        )

    def test_fresh_run_manifest_rows_and_progress_golden(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("cat", "dog"), tmp_path, "m1")

        def enc(sample, dest):
            _mkpt(dest, L=5, D=4)
            return 5

        logs = []
        tc.run_text_encoding(pl, enc, progress=logs.append)
        assert logs == ["[1/2] cat text[5, 4]", "[2/2] dog text[5, 4]"]
        assert _read_manifest(tmp_path) == [
            {"index": 0, "caption": "cat", "model": "m1",
             "text_latent": str(tc.text_latent_path(tmp_path, "cat")),
             "shape": [5, 4], "reused": False, "seq_len": 5},
            {"index": 1, "caption": "dog", "model": "m1",
             "text_latent": str(tc.text_latent_path(tmp_path, "dog")),
             "shape": [5, 4], "reused": False, "seq_len": 5},
        ]

    def test_manifest_raw_line_key_order_and_trailing_newline(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("k"), tmp_path, "m")

        def enc(sample, dest):
            _mkpt(dest, L=3, D=2)
            return 3

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        raw = Path(tmp_path, "text_latents.jsonl").read_text()
        assert raw == (
            '{"index": 0, "caption": "k", "model": "m", "text_latent": "'
            f'{tc.text_latent_path(tmp_path, "k")}'
            '", "shape": [3, 2], "reused": false, "seq_len": 3}\n'
        )

    def test_seq_len_none_omits_key(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("x"), tmp_path, "m")

        def enc(sample, dest):
            _mkpt(dest)
            return None

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        (row,) = _read_manifest(tmp_path)
        assert "seq_len" not in row
        assert sorted(row) == ["caption", "index", "model", "reused",
                               "shape", "text_latent"]

    @pytest.mark.parametrize("bad,typename", [
        (True, "bool"), (1.5, "float"), ("5", "str"),
    ])
    def test_bad_seq_len_type_recorded_as_failure(self, tmp_path, bad, typename):
        pl = tc.plan_text_encoding(_samples("x"), tmp_path, "m")

        def enc(sample, dest):
            _mkpt(dest)
            return bad

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        (row,) = _read_manifest(tmp_path)
        assert row == {
            "index": 0, "caption": "x", "model": "m",
            "error": f"TypeError: encode_fn seq_len must be int or None, got {typename}",
        }

    def test_dedup_encodes_once_and_shares_row(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("same", "same", "other"), tmp_path, "m1")
        calls = []

        def enc(sample, dest):
            calls.append(sample["caption"])
            _mkpt(dest, L=2, D=3)
            return 2

        logs = []
        summary = tc.run_text_encoding(pl, enc, progress=logs.append)
        assert calls == ["same", "other"]
        assert logs == [
            "[1/3] same text[2, 3]",
            "[2/3] same (shared with earlier sample)",
            "[3/3] other text[2, 3]",
        ]
        rows = _read_manifest(tmp_path)
        assert rows[1] == {
            "index": 1, "caption": "same", "model": "m1",
            "text_latent": rows[0]["text_latent"], "shape": [2, 3],
            "reused": True, "seq_len": 2}
        assert rows[0]["reused"] is False
        assert summary == {"model": "m1", "total": 3, "encoded": 2,
                           "reused": 1, "failed": 0}

    def test_encoder_leaving_no_file_is_refused(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("x"), tmp_path, "m")
        logs = []
        summary = tc.run_text_encoding(pl, lambda s, p: 3, progress=logs.append)
        msg = "RuntimeError: encoder left missing/corrupt embedding — refusing to cache"
        assert _read_manifest(tmp_path) == [
            {"index": 0, "caption": "x", "model": "m", "error": msg}]
        assert logs == [f"[1/1] x FAILED ({msg})"]
        assert summary == {"model": "m", "total": 1, "encoded": 0,
                           "reused": 0, "failed": 1}

    def test_encode_fn_none_is_a_failure_row(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("x"), tmp_path, "m")
        tc.run_text_encoding(pl, None, progress=lambda *a: None)
        (row,) = _read_manifest(tmp_path)
        assert row["error"] == "RuntimeError: no encoder available for pending samples"

    def test_error_format_typename_colon_message(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("k"), tmp_path, "m")

        def enc(sample, dest):
            raise KeyError("nope")

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        raw = Path(tmp_path, "text_latents.jsonl").read_text()
        assert raw == (
            '{"index": 0, "caption": "k", "model": "m", '
            '"error": "KeyError: \'nope\'"}\n'
        )

    def test_strict_reraises(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("ok", "bad"), tmp_path, "m")

        def enc(sample, dest):
            if sample["caption"] == "bad":
                raise RuntimeError("kaput")
            _mkpt(dest)
            return 1

        with pytest.raises(RuntimeError) as ei:
            tc.run_text_encoding(pl, enc, strict=True, progress=lambda *a: None)
        assert str(ei.value) == "kaput"

    def test_strict_side_effects_partial_manifest_no_summary(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("ok", "bad"), tmp_path, "m")

        def enc(sample, dest):
            if sample["caption"] == "bad":
                raise RuntimeError("kaput")
            _mkpt(dest)
            return 1

        with pytest.raises(RuntimeError):
            tc.run_text_encoding(pl, enc, strict=True, progress=lambda *a: None)
        rows = _read_manifest(tmp_path)
        assert len(rows) == 1 and rows[0]["caption"] == "ok"
        assert not Path(tmp_path, "text_latents.summary.json").exists()
        assert not Path(tmp_path, "meta.json").exists()

    def test_reusable_rows_flushed_before_todo_rows(self, tmp_path):
        dest = tc.text_latent_path(tmp_path, "cached")
        _mkpt(dest)
        write_cache_meta(tmp_path, "m")
        pl = tc.plan_text_encoding(_samples("todo-first", "cached"), tmp_path, "m")
        assert pl.todo == [0] and sorted(pl.reusable) == [1]

        def enc(sample, d):
            raise RuntimeError("x")

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        lines = Path(tmp_path, "text_latents.jsonl").read_text().splitlines()
        assert '"index": 1' in lines[0] and '"reused": true' in lines[0]
        assert lines[1] == (
            '{"index": 0, "caption": "todo-first", "model": "m", '
            '"error": "RuntimeError: x"}'
        )

    def test_max_retries_failure_increments_ledger_and_marks_exhausted(self, tmp_path):
        tc.record_failure(tmp_path, "bad", "E0")
        pl = tc.plan_text_encoding(_samples("good", "bad"), tmp_path, "m",
                                   max_retries=2)
        assert pl.todo == [0, 1]

        def enc(sample, dest):
            if sample["caption"] == "bad":
                raise ValueError("still bad")
            _mkpt(dest)
            return 2

        logs = []
        summary = tc.run_text_encoding(pl, enc, progress=logs.append, max_retries=2)
        assert json.loads(Path(tmp_path, "text_failures.json").read_text()) == {
            "text_2f05d4b689d270ca": {
                "caption": "bad", "count": 2, "error": "ValueError: still bad"}}
        assert logs == [
            "[1/2] good text[4, 8]",
            "[2/2] bad FAILED (ValueError: still bad)"
            " — retry budget exhausted (2 attempts), skipping on later runs",
        ]
        assert summary == {"model": "m", "total": 2, "encoded": 1, "reused": 0,
                           "failed": 1, "skipped": 0}

    def test_max_retries_below_budget_has_no_suffix(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("bad"), tmp_path, "m", max_retries=3)

        def enc(sample, dest):
            raise ValueError("still bad")

        logs = []
        tc.run_text_encoding(pl, enc, progress=logs.append, max_retries=3)
        assert logs == ["[1/1] bad FAILED (ValueError: still bad)"]
        assert json.loads(Path(tmp_path, "text_failures.json").read_text()) == {
            "text_2f05d4b689d270ca": {
                "caption": "bad", "count": 1, "error": "ValueError: still bad"}}

    def test_skipped_rows_manifested_without_encoder_and_outside_summary(self, tmp_path):
        _mkpt(tc.text_latent_path(tmp_path, "good"))
        write_cache_meta(tmp_path, "m")
        tc.record_failure(tmp_path, "bad", "E1")
        tc.record_failure(tmp_path, "bad", "E2")
        pl = tc.plan_text_encoding(_samples("good", "bad"), tmp_path, "m",
                                   max_retries=2)
        assert pl.todo == [] and sorted(pl.reusable) == [0]

        def enc(sample, dest):  # must never be called
            raise AssertionError("encoder must not run")

        summary = tc.run_text_encoding(pl, enc, progress=lambda *a: None,
                                       max_retries=2)
        rows = _read_manifest(tmp_path)
        assert rows[0]["index"] == 0 and rows[0]["reused"] is True
        assert rows[1] == {"index": 1, "caption": "bad", "model": "m",
                           "skipped": True, "retries": 2, "last_error": "E2"}
        assert summary == {"model": "m", "total": 1, "encoded": 0, "reused": 1,
                           "failed": 0, "skipped": 1}

    def test_success_clears_ledger_entry(self, tmp_path):
        tc.record_failure(tmp_path, "flaky", "E")
        pl = tc.plan_text_encoding(_samples("flaky"), tmp_path, "m", max_retries=5)

        def enc(sample, dest):
            _mkpt(dest)
            return 1

        tc.run_text_encoding(pl, enc, progress=lambda *a: None, max_retries=5)
        assert json.loads(Path(tmp_path, "text_failures.json").read_text()) == {}

    def test_all_success_run_writes_no_ledger_file(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("ok"), tmp_path, "m")

        def enc(sample, dest):
            _mkpt(dest)
            return 1

        tc.run_text_encoding(pl, enc, progress=lambda *a: None, max_retries=3)
        assert not Path(tmp_path, "text_failures.json").exists()

    def test_failure_without_max_retries_writes_no_ledger(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("bad"), tmp_path, "m")

        def enc(sample, dest):
            raise ValueError("still bad")

        summary = tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        assert not Path(tmp_path, "text_failures.json").exists()
        assert "skipped" not in summary

    def test_invalid_max_retries_rejected(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m")
        with pytest.raises(ValueError) as ei:
            tc.run_text_encoding(pl, lambda s, p: None, max_retries=1.5)
        assert str(ei.value) == (
            "max_retries must be a positive int or None, got 1.5")

    def test_progress_caption_truncated_at_40_chars(self, tmp_path):
        pl = tc.plan_text_encoding(_samples("c" * 50), tmp_path, "m")

        def enc(sample, dest):
            _mkpt(dest)
            return 1

        logs = []
        tc.run_text_encoding(pl, enc, progress=logs.append)
        assert logs == ["[1/1] " + "c" * 40 + " text[4, 8]"]

    def test_meta_mismatch_run_reencodes_and_rewrites_meta(self, tmp_path):
        _mkpt(tc.text_latent_path(tmp_path, "a"))
        write_cache_meta(tmp_path, "m1")
        pl = tc.plan_text_encoding(_samples("a"), tmp_path, "m2")
        assert pl.cache_invalidated is True
        calls = []

        def enc(sample, dest):
            calls.append(1)
            _mkpt(dest)
            return 7

        tc.run_text_encoding(pl, enc, progress=lambda *a: None)
        assert calls == [1]
        (row,) = _read_manifest(tmp_path)
        assert row["reused"] is False and row["model"] == "m2"
        assert json.loads(Path(tmp_path, "meta.json").read_text()) == {"model": "m2"}
