# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.data.latent_cache (pure CPU, real .pt I/O only).

Covers the module face, constants, retry-ledger primitives, manifest row
filtering, EncodePlan/plan_encoding resume semantics (incl. the drift-guard
and error-row fallback quirks) and run_encoding's crash-safe write order.
No network, no GPU, no ffmpeg; torch stays a lazy import inside the module.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path, PosixPath

import pytest
import torch

from theama.data import latent_cache as m

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pairs():
    return [
        {"prompt_id": "a", "prompt": "A", "win_video": "wa.mp4", "lose_video": "la.mp4"},
        {"prompt_id": "b", "prompt": "B", "win_video": "wb.mp4", "lose_video": "lb.mp4"},
        {"prompt_id": "c", "prompt": "C", "win_video": "wc.mp4", "lose_video": "lc.mp4"},
    ]


def _save_valid(path: Path, ndim: int = 5) -> None:
    torch.save(torch.zeros(1, 2, 3, 4, 5) if ndim == 5 else torch.zeros(1, 7, 16), path)


def _mkpts(d: Path, index: int) -> None:
    win, lose = m.latent_pair_paths(d, index)
    _save_valid(win)
    _save_valid(lose)


# ---- module face ------------------------------------------------------------


def test_no_all_quirk():
    assert not hasattr(m, "__all__")


def test_module_name():
    assert m.__name__ == "theama.data.latent_cache"


def test_stdlib_reexport_identities():
    assert m.json is json
    assert m.os is os
    assert m.Path is Path


def test_dataclass_reexport_identities():
    assert m.dataclass is dataclasses.dataclass
    assert m.field is dataclasses.field


def test_constants_golden():
    assert m.META_NAME == "meta.json"
    assert m.MANIFEST_NAME == "pairs_latents.jsonl"
    assert m.SUMMARY_NAME == "pairs_latents.summary.json"
    assert m.FAILURES_NAME == "pair_failures.json"


def test_torch_absent_from_module_dict():
    assert "torch" not in vars(m)


def test_lazy_torch_fresh_import():
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import theama.data.latent_cache;"
        "print('torch' in sys.modules)"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert r.returncode == 0
    assert r.stdout.strip() == "False"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("latent_pair_paths", "(out_dir: 'str | Path', index: 'int') -> 'tuple[Path, Path]'"),
        ("is_valid_latent", "(path: 'str | Path', *, ndim: 'int' = 5) -> 'bool'"),
        ("save_latent_atomic", "(tensor, path: 'str | Path') -> 'None'"),
        ("read_cache_meta", "(out_dir: 'str | Path') -> 'dict'"),
        ("write_cache_meta", "(out_dir: 'str | Path', model: 'str') -> 'None'"),
        ("_check_max_retries", "(max_retries: 'int | None') -> 'None'"),
        ("_ledger_load", "(out_dir: 'str | Path', name: 'str') -> 'dict[str, dict]'"),
        ("_ledger_record", "(out_dir: 'str | Path', name: 'str', key: 'str', fields: 'dict', error: 'str') -> 'int'"),
        ("_ledger_reset", "(out_dir: 'str | Path', name: 'str') -> 'bool'"),
        ("pair_failure_key", "(index: 'int') -> 'str'"),
        ("load_failure_ledger", "(out_dir: 'str | Path') -> 'dict[str, dict]'"),
        ("record_failure", "(out_dir: 'str | Path', index: 'int', pair: 'dict', error: 'str') -> 'int'"),
        ("clear_failure", "(out_dir: 'str | Path', index: 'int') -> 'None'"),
        ("reset_failure_ledger", "(out_dir: 'str | Path') -> 'bool'"),
        ("load_reusable_rows", "(manifest_path: 'str | Path', model: 'str') -> 'dict[int, dict]'"),
        ("summarize_encoding", "(rows: 'list[dict]') -> 'dict'"),
        ("plan_encoding", "(pairs: 'list[dict]', out_dir: 'str | Path', model: 'str', resume: 'bool' = True, max_retries: 'int | None' = None) -> 'EncodePlan'"),
        ("run_encoding", "(plan: 'EncodePlan', encode_fn, strict: 'bool' = False, progress=<built-in function print>, max_retries: 'int | None' = None) -> 'dict'"),
    ],
)
def test_function_signatures_stringified(name, expected):
    assert str(inspect.signature(getattr(m, name))) == expected


def test_encodeplan_signature_stringified():
    assert str(inspect.signature(m.EncodePlan)) == (
        "(pairs: 'list[dict]', out_dir: 'Path', model: 'str', "
        "reusable: 'dict[int, dict]' = <factory>, todo: 'list[int]' = <factory>, "
        "skipped: 'dict[int, dict]' = <factory>, cache_invalidated: 'bool' = False) -> None"
    )


# ---- summarize_encoding ------------------------------------------------------


def test_summarize_empty_golden():
    assert m.summarize_encoding([]) == {"total": 0, "encoded": 0, "reused": 0, "failed": 0}


def test_summarize_key_order():
    assert list(m.summarize_encoding([]).keys()) == ["total", "encoded", "reused", "failed"]


def test_summarize_mixed_counts():
    rows = [{"reused": True}, {"error": "x"}, {"reused": False}, {}, {"error": "y"}]
    assert m.summarize_encoding(rows) == {"total": 5, "encoded": 2, "reused": 1, "failed": 2}


def test_summarize_error_beats_reused():
    rows = [{"error": "E", "reused": True}]
    assert m.summarize_encoding(rows) == {"total": 1, "encoded": 0, "reused": 0, "failed": 1}


# ---- path / key helpers ------------------------------------------------------


@pytest.mark.parametrize(
    "index,win,lose",
    [
        (0, "pair0000_win.pt", "pair0000_lose.pt"),
        (42, "pair0042_win.pt", "pair0042_lose.pt"),
        (10000, "pair10000_win.pt", "pair10000_lose.pt"),
        (-1, "pair-001_win.pt", "pair-001_lose.pt"),
    ],
)
def test_latent_pair_paths_golden(tmp_path, index, win, lose):
    w, l = m.latent_pair_paths(tmp_path, index)
    assert w == tmp_path / win
    assert l == tmp_path / lose


def test_latent_pair_paths_returns_tuple_and_converts_str():
    result = m.latent_pair_paths("out", 1)
    assert type(result) is tuple
    assert result == (Path("out/pair0001_win.pt"), Path("out/pair0001_lose.pt"))


@pytest.mark.parametrize(
    "index,expected",
    [(0, "pair0000"), (42, "pair0042"), (-1, "pair-001"), (10000, "pair10000")],
)
def test_pair_failure_key_golden(index, expected):
    assert m.pair_failure_key(index) == expected


# ---- _check_max_retries -------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1, 3, 10**9])
def test_check_max_retries_accepts(value):
    m._check_max_retries(value)


@pytest.mark.parametrize(
    "value,rendered",
    [(0, "0"), (-2, "-2"), (1.5, "1.5"), (True, "True"), (False, "False"), ("3", "'3'")],
)
def test_check_max_retries_rejects_exact(value, rendered):
    with pytest.raises(ValueError) as exc:
        m._check_max_retries(value)
    assert str(exc.value) == f"max_retries must be a positive int or None, got {rendered}"
    assert exc.value.args == (f"max_retries must be a positive int or None, got {rendered}",)


# ---- EncodePlan dataclass ------------------------------------------------------


def test_encodeplan_is_mutable_dataclass():
    assert dataclasses.is_dataclass(m.EncodePlan)
    assert m.EncodePlan.__dataclass_params__.frozen is False


def test_encodeplan_fields_golden():
    fields = dataclasses.fields(m.EncodePlan)
    assert [f.name for f in fields] == [
        "pairs", "out_dir", "model", "reusable", "todo", "skipped", "cache_invalidated",
    ]
    assert [f.type for f in fields] == [
        "list[dict]", "Path", "str", "dict[int, dict]", "list[int]", "dict[int, dict]", "bool",
    ]


def test_encodeplan_defaults_and_properties():
    p = m.EncodePlan(pairs=[], out_dir=Path("o"), model="x")
    assert (p.reusable, p.todo, p.skipped, p.cache_invalidated) == ({}, [], {}, False)
    assert p.manifest_path == Path("o/pairs_latents.jsonl")
    assert p.summary_path == Path("o/pairs_latents.summary.json")


def test_encodeplan_factory_isolation():
    p1 = m.EncodePlan(pairs=[], out_dir=Path("o"), model="x")
    p2 = m.EncodePlan(pairs=[], out_dir=Path("o"), model="x")
    assert p1.reusable is not p2.reusable
    assert p1.todo is not p2.todo
    assert p1.skipped is not p2.skipped


def test_encodeplan_eq_and_unhashable():
    p1 = m.EncodePlan(pairs=[], out_dir=Path("o"), model="x")
    p2 = m.EncodePlan(pairs=[], out_dir=Path("o"), model="x")
    assert p1 == p2
    with pytest.raises(TypeError, match="unhashable type: 'EncodePlan'"):
        hash(p1)


# ---- .pt helpers ---------------------------------------------------------------


def test_is_valid_latent_missing_and_garbage(tmp_path):
    assert m.is_valid_latent(tmp_path / "nope.pt") is False
    bad = tmp_path / "bad.pt"
    bad.write_text("not a tensor")
    assert m.is_valid_latent(bad) is False


def test_is_valid_latent_ndim_gate(tmp_path):
    good5 = tmp_path / "g5.pt"
    _save_valid(good5, ndim=5)
    assert m.is_valid_latent(good5) is True
    assert m.is_valid_latent(good5, ndim=3) is False
    good3 = tmp_path / "g3.pt"
    _save_valid(good3, ndim=3)
    assert m.is_valid_latent(good3) is False
    assert m.is_valid_latent(good3, ndim=3) is True


@pytest.mark.parametrize("fill", [float("nan"), float("inf"), float("-inf")])
def test_is_valid_latent_rejects_non_finite(tmp_path, fill):
    t = torch.zeros(1, 2, 3, 4, 5)
    t[0, 0, 0, 0, 0] = fill
    p = tmp_path / "t.pt"
    torch.save(t, p)
    assert m.is_valid_latent(p) is False


@pytest.mark.parametrize("payload", [{"a": 1}, [1, 2, 3], "tensor?"])
def test_is_valid_latent_rejects_non_tensor(tmp_path, payload):
    p = tmp_path / "x.pt"
    torch.save(payload, p)
    assert m.is_valid_latent(p) is False


def test_save_latent_atomic_roundtrip_overwrite(tmp_path):
    dest = tmp_path / "a.pt"
    m.save_latent_atomic(torch.ones(2, 2), dest)
    assert dest.exists()
    assert not (tmp_path / "a.pt.tmp").exists()
    assert torch.equal(torch.load(dest, weights_only=True), torch.ones(2, 2))
    m.save_latent_atomic(torch.zeros(2, 2), dest)
    assert torch.equal(torch.load(dest, weights_only=True), torch.zeros(2, 2))


# ---- cache meta -----------------------------------------------------------------


@pytest.mark.parametrize("content", ["{bad json", "[1,2]", '"str"', "42"])
def test_read_cache_meta_bad_inputs_return_empty(tmp_path, content):
    (tmp_path / "meta.json").write_text(content)
    assert m.read_cache_meta(tmp_path) == {}


def test_read_cache_meta_missing_and_valid(tmp_path):
    assert m.read_cache_meta(tmp_path) == {}
    (tmp_path / "meta.json").write_text('{"model": "v1", "extra": 5}')
    assert m.read_cache_meta(tmp_path) == {"model": "v1", "extra": 5}


def test_write_cache_meta_exact_bytes(tmp_path):
    m.write_cache_meta(tmp_path, "v2")
    assert (tmp_path / "meta.json").read_text() == '{\n  "model": "v2"\n}\n'


# ---- failure ledger ---------------------------------------------------------------


def test_ledger_load_missing_and_record_increment(tmp_path):
    assert m.load_failure_ledger(tmp_path) == {}
    assert m.record_failure(tmp_path, 3, {"prompt_id": "p3", "prompt": "hello"}, "RuntimeError: boom") == 1
    assert m.record_failure(tmp_path, 3, {"prompt_id": "p3", "prompt": "hello"}, "RuntimeError: boom2") == 2
    ledger = m.load_failure_ledger(tmp_path)
    assert ledger == {
        "pair0003": {"prompt_id": "p3", "prompt": "hello", "count": 2, "error": "RuntimeError: boom2"}
    }


def test_ledger_file_exact_format(tmp_path):
    m.record_failure(tmp_path, 3, {"prompt_id": "p3", "prompt": "hello"}, "RuntimeError: boom")
    assert (tmp_path / "pair_failures.json").read_text() == (
        '{\n  "pair0003": {\n    "prompt_id": "p3",\n    "prompt": "hello",\n'
        '    "count": 1,\n    "error": "RuntimeError: boom"\n  }\n}\n'
    )


def test_ledger_record_missing_pair_keys_become_null(tmp_path):
    m.record_failure(tmp_path, 7, {"prompt_id": "p7"}, "E")
    assert m.load_failure_ledger(tmp_path) == {
        "pair0007": {"prompt_id": "p7", "prompt": None, "count": 1, "error": "E"}
    }


def test_ledger_non_ascii_preserved(tmp_path):
    m.record_failure(tmp_path, 1, {"prompt_id": "p", "prompt": "中文提示"}, "E")
    assert "中文提示" in (tmp_path / "pair_failures.json").read_text()


def test_clear_failure_idempotent(tmp_path):
    m.record_failure(tmp_path, 3, {"prompt_id": "p3"}, "E")
    m.clear_failure(tmp_path, 3)
    assert m.load_failure_ledger(tmp_path) == {}
    m.clear_failure(tmp_path, 3)
    m.clear_failure(tmp_path, 99)


def test_clear_failure_without_file_creates_nothing(tmp_path):
    m.clear_failure(tmp_path, 1)
    assert not (tmp_path / "pair_failures.json").exists()


def test_reset_failure_ledger(tmp_path):
    assert m.reset_failure_ledger(tmp_path) is False
    m.record_failure(tmp_path, 1, {"prompt_id": "p"}, "E")
    assert m.reset_failure_ledger(tmp_path) is True
    assert not (tmp_path / "pair_failures.json").exists()
    assert m.reset_failure_ledger(tmp_path) is False


@pytest.mark.parametrize("content", ["{corrupt", '["x"]', '"s"', "12"])
def test_ledger_load_tolerates_bad_files(tmp_path, content):
    (tmp_path / "pair_failures.json").write_text(content)
    assert m.load_failure_ledger(tmp_path) == {}


# ---- load_reusable_rows ------------------------------------------------------------


def test_load_reusable_rows_missing(tmp_path):
    assert m.load_reusable_rows(tmp_path / "pairs_latents.jsonl", "vae-x") == {}


def test_load_reusable_rows_filters_and_keeps(tmp_path):
    mp = tmp_path / "pairs_latents.jsonl"
    lines = [
        json.dumps({"index": 0, "prompt_id": "a", "model": "m"}),
        "{bad",
        "",
        "   ",
        json.dumps({"index": 1, "model": "m", "error": "E"}),
        json.dumps({"index": "2", "model": "m"}),
        json.dumps({"index": 2.0, "model": "m"}),
        json.dumps({"index": True, "model": "m"}),
        json.dumps({"index": 3, "model": "other"}),
        json.dumps({"prompt_id": "noindex", "model": "m"}),
        json.dumps({"index": 4, "model": "m", "v": 1}),
        json.dumps({"index": 4, "model": "m", "v": 2}),
        json.dumps({"index": -1, "model": "m"}),
        json.dumps({"index": 5, "model": "m", "skipped": True}),
    ]
    mp.write_text("\n".join(lines) + "\n")
    rows = m.load_reusable_rows(mp, "m")
    assert set(rows) == {0, 4, -1, 5}
    assert rows[0] == {"index": 0, "prompt_id": "a", "model": "m"}
    assert rows[4]["v"] == 2  # later duplicate wins
    assert rows[5]["skipped"] is True  # skipped rows stay candidates (quirk)
    assert rows[-1]["index"] == -1  # negative index kept (quirk)


def test_load_reusable_rows_non_dict_line_crashes_quirk(tmp_path):
    mp = tmp_path / "pairs_latents.jsonl"
    mp.write_text('["x"]\n')
    with pytest.raises(AttributeError, match="'list' object has no attribute 'get'"):
        m.load_reusable_rows(mp, "m")


# ---- plan_encoding -------------------------------------------------------------------


def test_plan_fresh_dir_all_todo(tmp_path):
    pairs = _pairs()
    p = m.plan_encoding(pairs, str(tmp_path), "vae-x")
    assert p.todo == [0, 1, 2]
    assert p.reusable == {} and p.skipped == {}
    assert p.cache_invalidated is False
    assert type(p.out_dir) is PosixPath  # str out_dir converted by Path()
    assert p.pairs is pairs


def test_plan_resume_false_ignores_cache(tmp_path):
    pairs = _pairs()
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "other-model")
    p = m.plan_encoding(pairs, tmp_path, "vae-x", resume=False)
    assert p.todo == [0, 1, 2]
    assert p.reusable == {}
    assert p.cache_invalidated is False


def test_plan_meta_mismatch_invalidates(tmp_path):
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "other-model")
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert p.cache_invalidated is True
    assert p.todo == [0, 1, 2]
    assert p.reusable == {}


def test_plan_legacy_fallback_reuse_golden_row(tmp_path):
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert p.todo == [1, 2]
    win, lose = m.latent_pair_paths(tmp_path, 0)
    assert p.reusable[0] == {
        "index": 0,
        "prompt_id": "a",
        "prompt": "A",
        "model": "vae-x",
        "win_latent": str(win),
        "lose_latent": str(lose),
        "reused": True,
    }
    assert list(p.reusable[0].keys()) == [
        "index", "prompt_id", "prompt", "model", "win_latent", "lose_latent", "reused",
    ]


def test_plan_manifest_row_reuse_overwrites_reused_flag(tmp_path):
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    (tmp_path / "pairs_latents.jsonl").write_text(
        json.dumps({"index": 0, "prompt_id": "a", "prompt": "A", "model": "vae-x",
                    "win_latent": "x", "lose_latent": "y", "reused": False}) + "\n"
    )
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert p.reusable[0]["reused"] is True
    assert p.todo == [1, 2]


def test_plan_prompt_drift_blocks_fallback_quirk(tmp_path):
    # A drift-rejected manifest row marks the .pt files stale: no fallback.
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    (tmp_path / "pairs_latents.jsonl").write_text(
        json.dumps({"index": 0, "prompt_id": "OLD", "model": "vae-x"}) + "\n"
    )
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert p.reusable == {}
    assert p.todo == [0, 1, 2]


def test_plan_error_row_does_not_block_fallback_quirk(tmp_path):
    # Error rows are dropped before candidates, so the legacy fallback fires.
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    (tmp_path / "pairs_latents.jsonl").write_text(
        json.dumps({"index": 0, "prompt_id": "a", "model": "vae-x", "error": "E"}) + "\n"
    )
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert p.reusable[0]["reused"] is True
    assert p.todo == [1, 2]


def test_plan_manifest_index_beyond_pairs_ignored(tmp_path):
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    (tmp_path / "pairs_latents.jsonl").write_text(
        json.dumps({"index": 9, "prompt_id": "z", "model": "vae-x"}) + "\n"
    )
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    assert 9 not in p.reusable
    assert p.todo == [1, 2]  # index 0 falls back to legacy reuse


def test_plan_ledger_skip_golden_row(tmp_path):
    pairs = _pairs()
    m.write_cache_meta(tmp_path, "vae-x")
    m.record_failure(tmp_path, 1, pairs[1], "E1")
    m.record_failure(tmp_path, 1, pairs[1], "E2")
    p = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=2)
    assert p.todo == [0, 2]
    assert p.skipped[1] == {
        "index": 1, "prompt_id": "b", "prompt": "B", "model": "vae-x",
        "skipped": True, "retries": 2, "last_error": "E2",
    }
    assert list(p.skipped[1].keys()) == [
        "index", "prompt_id", "prompt", "model", "skipped", "retries", "last_error",
    ]


def test_plan_ledger_budget_boundary(tmp_path):
    pairs = _pairs()
    m.write_cache_meta(tmp_path, "vae-x")
    m.record_failure(tmp_path, 1, pairs[1], "E1")
    m.record_failure(tmp_path, 1, pairs[1], "E2")
    below = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=3)
    assert below.todo == [0, 1, 2] and below.skipped == {}
    at = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=2)
    assert at.todo == [0, 2] and list(at.skipped) == [1]
    above = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=1)
    assert above.todo == [0, 2] and list(above.skipped) == [1]


def test_plan_none_max_retries_ignores_ledger(tmp_path):
    pairs = _pairs()
    m.write_cache_meta(tmp_path, "vae-x")
    m.record_failure(tmp_path, 1, pairs[1], "E1")
    m.record_failure(tmp_path, 1, pairs[1], "E2")
    p = m.plan_encoding(pairs, tmp_path, "vae-x")
    assert p.todo == [0, 1, 2]
    assert p.skipped == {}


def test_plan_reusable_row_is_copy(tmp_path):
    _mkpts(tmp_path, 0)
    m.write_cache_meta(tmp_path, "vae-x")
    (tmp_path / "pairs_latents.jsonl").write_text(
        json.dumps({"index": 0, "prompt_id": "a", "prompt": "A", "model": "vae-x"}) + "\n"
    )
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    p.reusable[0]["prompt"] = "MUT"
    rows = m.load_reusable_rows(tmp_path / "pairs_latents.jsonl", "vae-x")
    assert rows[0]["prompt"] == "A"


# ---- run_encoding --------------------------------------------------------------------


def test_run_all_success_golden(tmp_path):
    pairs = _pairs()
    p = m.plan_encoding(pairs, tmp_path, "vae-x")
    calls, logs = [], []

    def enc(src, dest):
        calls.append((src, Path(dest).name))
        _save_valid(Path(dest))

    s = m.run_encoding(p, enc, progress=logs.append)
    assert s == {"model": "vae-x", "total": 3, "encoded": 3, "reused": 0, "failed": 0}
    assert list(s.keys()) == ["model", "total", "encoded", "reused", "failed"]
    assert calls == [
        ("wa.mp4", "pair0000_win.pt"), ("la.mp4", "pair0000_lose.pt"),
        ("wb.mp4", "pair0001_win.pt"), ("lb.mp4", "pair0001_lose.pt"),
        ("wc.mp4", "pair0002_win.pt"), ("lc.mp4", "pair0002_lose.pt"),
    ]
    assert logs == ["[1/3] a", "[2/3] b", "[3/3] c"]
    rows = [json.loads(x) for x in (tmp_path / "pairs_latents.jsonl").read_text().splitlines()]
    assert [r["reused"] for r in rows] == [False, False, False]
    assert list(rows[0].keys()) == [
        "index", "prompt_id", "prompt", "model", "win_latent", "lose_latent", "reused",
    ]
    assert not (tmp_path / "pair_failures.json").exists()


def test_run_writes_meta_and_summary_exact_bytes(tmp_path):
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    s = m.run_encoding(p, lambda src, dest: _save_valid(Path(dest)), progress=lambda *_: None)
    assert (tmp_path / "meta.json").read_text() == '{\n  "model": "vae-x"\n}\n'
    assert (tmp_path / "pairs_latents.summary.json").read_text() == (
        '{\n  "model": "vae-x",\n  "total": 3,\n  "encoded": 3,\n'
        '  "reused": 0,\n  "failed": 0\n}\n'
    )
    assert json.loads((tmp_path / "pairs_latents.summary.json").read_text()) == s


def test_run_failure_row_and_progress(tmp_path):
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    calls, logs = [], []

    def enc(src, dest):
        calls.append(src)
        if "wb" in src:
            raise RuntimeError("vae boom")
        _save_valid(Path(dest))

    s = m.run_encoding(p, enc, progress=logs.append)
    assert s == {"model": "vae-x", "total": 3, "encoded": 2, "reused": 0, "failed": 1}
    assert logs == ["[1/3] a", "[2/3] b FAILED (RuntimeError: vae boom)", "[3/3] c"]
    assert "lb.mp4" not in calls  # lose encode skipped after win failure
    rows = [json.loads(x) for x in (tmp_path / "pairs_latents.jsonl").read_text().splitlines()]
    assert rows[1] == {"index": 1, "prompt_id": "b", "prompt": "B", "model": "vae-x",
                       "error": "RuntimeError: vae boom"}
    assert list(rows[1].keys()) == ["index", "prompt_id", "prompt", "model", "error"]


def test_run_strict_raises_after_ledger_update(tmp_path):
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    logs = []

    def enc(src, dest):
        if "wb" in src:
            raise RuntimeError("vae boom")
        _save_valid(Path(dest))

    with pytest.raises(RuntimeError, match="vae boom"):
        m.run_encoding(p, enc, strict=True, progress=logs.append, max_retries=5)
    assert m.load_failure_ledger(tmp_path) == {
        "pair0001": {"prompt_id": "b", "prompt": "B", "count": 1, "error": "RuntimeError: vae boom"}
    }
    assert logs == ["[1/3] a"]
    assert len((tmp_path / "pairs_latents.jsonl").read_text().splitlines()) == 1
    assert not (tmp_path / "pairs_latents.summary.json").exists()
    assert not (tmp_path / "meta.json").exists()


def test_run_max_retries_summary_and_ledger(tmp_path):
    p = m.plan_encoding(_pairs(), tmp_path, "vae-x")
    logs = []

    def enc(src, dest):
        if "wb" in src:
            raise RuntimeError("vae boom")
        _save_valid(Path(dest))

    s = m.run_encoding(p, enc, progress=logs.append, max_retries=2)
    assert s == {"model": "vae-x", "total": 3, "encoded": 2, "reused": 0, "failed": 1, "skipped": 0}
    assert list(s.keys()) == ["model", "total", "encoded", "reused", "failed", "skipped"]
    assert m.load_failure_ledger(tmp_path)["pair0001"]["count"] == 1


def test_run_budget_exhaustion_log_and_skip_next_run(tmp_path):
    pairs = _pairs()

    def enc(src, dest):
        if "wb" in src:
            raise RuntimeError("vae boom")
        _save_valid(Path(dest))

    logs = []
    m.run_encoding(m.plan_encoding(pairs, tmp_path, "vae-x"), enc, progress=logs.append, max_retries=2)
    logs = []
    m.run_encoding(m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=2), enc,
                   progress=logs.append, max_retries=2)
    assert logs == [
        "[2/3] b FAILED (RuntimeError: vae boom) — retry budget exhausted (2 attempts),"
        " skipping on later runs"
    ]
    p3 = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=2)
    assert p3.todo == [] and list(p3.skipped) == [1]
    logs = []
    s3 = m.run_encoding(p3, enc, progress=logs.append, max_retries=2)
    assert s3 == {"model": "vae-x", "total": 2, "encoded": 0, "reused": 2, "failed": 0, "skipped": 1}
    assert logs == []  # encoder never touched for the skipped pair


def test_run_manifest_compaction_order(tmp_path):
    pairs = _pairs()
    _mkpts(tmp_path, 2)
    m.write_cache_meta(tmp_path, "vae-x")
    m.record_failure(tmp_path, 0, pairs[0], "E")
    p = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=1)
    assert list(p.reusable) == [2] and p.todo == [1] and list(p.skipped) == [0]
    s = m.run_encoding(p, lambda src, dest: _save_valid(Path(dest)),
                       progress=lambda *_: None, max_retries=1)
    lines = (tmp_path / "pairs_latents.jsonl").read_text().splitlines()
    kinds = []
    for line in lines:
        r = json.loads(line)
        kinds.append((r["index"], "skipped" if r.get("skipped") else ("reused" if r.get("reused") else "fresh")))
    assert kinds == [(2, "reused"), (0, "skipped"), (1, "fresh")]
    assert s == {"model": "vae-x", "total": 2, "encoded": 1, "reused": 1, "failed": 0, "skipped": 1}


def test_run_success_clears_prior_failure(tmp_path):
    pairs = _pairs()
    m.record_failure(tmp_path, 1, pairs[1], "old")
    p = m.plan_encoding(pairs, tmp_path, "vae-x", max_retries=9)
    s = m.run_encoding(p, lambda src, dest: _save_valid(Path(dest)),
                       progress=lambda *_: None, max_retries=9)
    assert m.load_failure_ledger(tmp_path) == {}
    assert s["encoded"] == 3 and s["failed"] == 0
