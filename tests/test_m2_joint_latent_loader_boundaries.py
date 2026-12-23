# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for the P1b joint latent loader
(theama/data/joint_latent_loader.py).

tests/test_m2_joint_latent_loader.py covers the happy paths: join of two
successful caches, drop counting, caption mismatch, model filters, seq_len
full-length default, budget-skipped rows, fail-fast validation, getitem
squeeze, collate stacking / shape mismatch / clamp / cond pooling, and the
DataLoader -> train_step end-to-end. This file pins the boundaries the base
suite leaves unpinned — every expectation below was probed against the real
module before being written down (quirks are pinned as observed values, not
endorsed):

* __all__ golden list; JointLatentCacheError is a RuntimeError;
  AV/TEXT MANIFEST_NAME re-export identity.
* JointLatentJoin dataclass: field order, stringized annotations, dropped
  default_factory independence, unhashable.
* _resolve_model: explicit pass-through, the empty-string-is-falsy quirk
  ("" falls through to meta.json), exact no-meta messages per `which`,
  str() coercion of a non-string meta model, broken / non-dict meta.
* join drop reasons and their precedence chain: missing_av_row /
  missing_text_row -> skipped_av_row / skipped_text_row -> caption_mismatch
  -> missing_keys -> bad_weight -> missing_audio_text_row /
  skipped_audio_text_row -> manifest_caption_mismatch ->
  audio_caption_mismatch; falsy latent keys ("", None) are missing_keys;
  weight bool / 0.0 / >1 / negative / str are bad_weight while int 1
  coerces to float; seq_len bool / float / str are silently ABSENT from the
  record while negative ints pass through.
* texts cross-check: an index absent from `texts` is a
  manifest_caption_mismatch; the audio-text caption check is skipped when
  no audio_text cache is joined.
* _load_finite: wrapped unreadable errors keep __cause__; NaN and
  non-tensor payloads share the "not a finite tensor" message.
* JointLatentDataset: list-vs-join construction, exact zero-records
  message, validate preview capped at five entries with " ...", per-kind
  shape error messages at __getitem__, seq_len / audio_seq_len defaults
  (full length), weight float() coercion.
* masked_mean_pool: exact pooled values, zero-mask rows pool to zeros
  (never NaN), ndim validation message, dtype follows the latents.
* collate_joint_latent: golden batch key set, bool mask, seq_len clamped to
  [0, L], weight key only when some row is stamped (all-1.0 stays absent),
  exact shape-mismatch triple message, audio-text mixing refusal,
  audio_text_mask, cond_pooler source selection.
* build_joint_latent_dataloader: defaults (batch_size 1, shuffle True,
  num_workers 0, drop_last True), dataset passthrough identity, functools
  partial collate with cond_pooler keyword.

All CPU, torch CPU tensors only — no GPU, no encoders, no network, no real
weights. Synthetic caches are meta.json + manifest jsonl + tiny .pt files.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data import joint_latent_loader as jll  # noqa: E402
from theama.data.av_latent_cache import MANIFEST_NAME as AV_MANIFEST  # noqa: E402
from theama.data.joint_latent_loader import (  # noqa: E402
    JointLatentCacheError,
    JointLatentDataset,
    JointLatentJoin,
    _load_finite,
    _resolve_model,
    build_joint_latent_dataloader,
    collate_joint_latent,
    load_joint_latent_records,
    manifest_texts,
    masked_mean_pool,
)
from theama.data.text_cache import MANIFEST_NAME as TEXT_MANIFEST  # noqa: E402

AV_M, TX_M, AT_M = "av-m", "tx-m", "at-m"


def rx(text: str) -> str:
    return f"^{re.escape(text)}$"


def mk_cache(root: Path, name: str, model: str, manifest: str,
             rows: list[dict]) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"model": model}))
    (d / manifest).write_text("\n".join(json.dumps(r) for r in rows)
                              + ("\n" if rows else ""))
    return d


def av_row(i: int, **kw) -> dict:
    r = {"index": i, "model": AV_M, "caption": f"cap{i}", "source": "unit",
         "video_latent": f"v{i}.pt", "audio_latent": f"a{i}.pt"}
    r.update(kw)
    return r


def tx_row(i: int, **kw) -> dict:
    r = {"index": i, "model": TX_M, "caption": f"cap{i}",
         "text_latent": f"t{i}.pt", "seq_len": 3}
    r.update(kw)
    return r


@pytest.fixture
def caches(tmp_path):
    av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0)])
    tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(0)])
    return av, tx


# ---- module surface ---------------------------------------------------------


class TestModuleSurface:
    def test___all___golden(self):
        assert jll.__all__ == [
            "JointLatentCacheError", "JointLatentJoin",
            "load_joint_latent_records", "manifest_texts",
            "JointLatentDataset", "masked_mean_pool",
            "collate_joint_latent", "build_joint_latent_dataloader",
        ]

    def test_error_is_runtime_error(self):
        assert issubclass(JointLatentCacheError, RuntimeError)

    def test_manifest_name_reexport_identity(self):
        assert jll.AV_MANIFEST_NAME is AV_MANIFEST == "av_latents.jsonl"
        assert jll.TEXT_MANIFEST_NAME is TEXT_MANIFEST == "text_latents.jsonl"


# ---- JointLatentJoin dataclass ------------------------------------------------


class TestJointLatentJoin:
    def test_fields_order_types_defaults(self):
        fields = dataclasses.fields(JointLatentJoin)
        assert [f.name for f in fields] == [
            "records", "dropped", "av_model", "text_model"]
        # future-annotations stringization quirk (probed)
        assert fields[0].type == "list[dict]"
        assert fields[1].type == "dict[str, int]"
        assert fields[1].default_factory is dict
        assert fields[2].default == "" and fields[3].default == ""

    def test_dropped_factory_per_instance(self):
        a = JointLatentJoin(records=[])
        a.dropped["x"] = 1
        assert JointLatentJoin(records=[]).dropped == {}

    def test_len_counts_records(self):
        assert len(JointLatentJoin(records=[1, 2])) == 2

    def test_unhashable_message(self):
        with pytest.raises(TypeError, match="^unhashable type: 'JointLatentJoin'$"):
            hash(JointLatentJoin(records=[]))

    def test_repr_golden(self):
        assert repr(JointLatentJoin(records=[], dropped={"a": 2}, av_model="m")) == (
            "JointLatentJoin(records=[], dropped={'a': 2}, "
            "av_model='m', text_model='')")


# ---- _resolve_model ------------------------------------------------------------


class TestResolveModel:
    def test_explicit_passthrough(self, tmp_path):
        assert _resolve_model(tmp_path, "m", "av") == "m"

    def test_empty_string_falls_through_quirk(self, tmp_path):
        # "" is falsy -> treated as absent (probed quirk)
        with pytest.raises(ValueError, match=rx(
                f"pass av_model explicitly or run the av cache first "
                f"(no meta.json model in {tmp_path})")):
            _resolve_model(tmp_path, "", "av")

    @pytest.mark.parametrize("which", ["av", "text", "audio_text"])
    def test_no_meta_message_per_which(self, tmp_path, which):
        with pytest.raises(ValueError, match=rx(
                f"pass {which}_model explicitly or run the {which} cache first "
                f"(no meta.json model in {tmp_path})")):
            _resolve_model(tmp_path, None, which)

    def test_meta_model_read(self, tmp_path):
        (tmp_path / "meta.json").write_text(json.dumps({"model": "meta-m"}))
        assert _resolve_model(tmp_path, None, "av") == "meta-m"

    def test_meta_model_non_string_str_coerced(self, tmp_path):
        (tmp_path / "meta.json").write_text(json.dumps({"model": 123}))
        assert _resolve_model(tmp_path, None, "av") == "123"

    @pytest.mark.parametrize("content", ["{broken", '["x"]'],
                             ids=["malformed-json", "non-dict"])
    def test_broken_meta_treated_as_missing(self, tmp_path, content):
        (tmp_path / "meta.json").write_text(content)
        with pytest.raises(ValueError, match="no meta.json model"):
            _resolve_model(tmp_path, None, "av")


# ---- join drop reasons & precedence ---------------------------------------------


class TestJoinDrops:
    def test_missing_rows_each_side(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0), av_row(1)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0), tx_row(2)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"missing_text_row": 1, "missing_av_row": 1}
        assert [r["index"] for r in join.records] == [0]

    def test_skipped_flags_each_side(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0), av_row(1, skipped=True)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0), tx_row(1, skipped=True)])
        join = load_joint_latent_records(av, tx)
        # index 0 clean; index 1: AV side checked first
        assert join.dropped == {"skipped_av_row": 1}

    def test_skipped_text_row_when_av_clean(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0), av_row(1)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0), tx_row(1, skipped=True)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"skipped_text_row": 1}

    def test_precedence_skipped_beats_caption_mismatch(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, skipped=True, caption="X")])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0, caption="Y")])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"skipped_av_row": 1}

    def test_precedence_caption_beats_missing_keys(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, caption="X", video_latent="")])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0, caption="Y")])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"caption_mismatch": 1}

    @pytest.mark.parametrize("kw", [
        {"video_latent": ""}, {"video_latent": None}, {"audio_latent": ""},
    ], ids=["empty-video", "none-video", "empty-audio"])
    def test_falsy_av_keys_are_missing_keys(self, tmp_path, kw):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0, **kw)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(0)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"missing_keys": 1}

    def test_falsy_text_key_is_missing_keys(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0, text_latent="")])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"missing_keys": 1}

    def test_error_and_model_filtered_rows_read_as_missing(self, tmp_path):
        # load_reusable_rows drops "error" rows and model mismatches, so the
        # join only sees them as absent (probed)
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, model="other"), av_row(1, error="boom")])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0), tx_row(1)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"missing_av_row": 2}


class TestJoinWeight:
    @pytest.mark.parametrize("weight", [True, 0.0, 1.1, -0.5, "0.5"],
                             ids=["bool", "zero", "over-one", "negative", "str"])
    def test_bad_weight_values(self, tmp_path, weight):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, weight=weight)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(0)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {"bad_weight": 1}
        assert join.records == []

    @pytest.mark.parametrize("weight,expected", [(0.5, 0.5), (1, 1.0), (1.0, 1.0)],
                             ids=["half", "int-one", "float-one"])
    def test_good_weight_coerced_to_float(self, tmp_path, weight, expected):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, weight=weight)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(0)])
        join = load_joint_latent_records(av, tx)
        assert join.dropped == {}
        assert join.records[0]["weight"] == expected
        assert type(join.records[0]["weight"]) is float

    def test_absent_weight_no_record_key(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0, weight=None)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(0)])
        join = load_joint_latent_records(av, tx)
        assert "weight" not in join.records[0]


class TestJoinSeqLen:
    @pytest.mark.parametrize("seq_len", [True, 3.5, "3"],
                             ids=["bool", "float", "str"])
    def test_non_int_seq_len_absent(self, tmp_path, seq_len):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0, seq_len=seq_len)])
        join = load_joint_latent_records(av, tx)
        assert "seq_len" not in join.records[0]

    @pytest.mark.parametrize("seq_len", [-2, 0, 3], ids=["negative", "zero", "three"])
    def test_int_seq_len_kept_as_is(self, tmp_path, seq_len):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0, seq_len=seq_len)])
        join = load_joint_latent_records(av, tx)
        assert join.records[0]["seq_len"] == seq_len

    def test_missing_seq_len_key_absent(self, tmp_path):
        row = tx_row(0)
        del row["seq_len"]
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [av_row(0)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [row])
        join = load_joint_latent_records(av, tx)
        assert "seq_len" not in join.records[0]


class TestJoinRecords:
    def test_record_key_order_and_source_default(self, tmp_path):
        row = av_row(7)
        del row["source"]
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl", [row])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl", [tx_row(7)])
        join = load_joint_latent_records(av, tx)
        assert list(join.records[0].keys()) == [
            "index", "caption", "source", "video_latent", "audio_latent",
            "text_latent", "seq_len"]
        assert join.records[0]["source"] == ""

    def test_records_sorted_by_index(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(5), av_row(1), av_row(3)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(5), tx_row(1), tx_row(3)])
        join = load_joint_latent_records(av, tx)
        assert [r["index"] for r in join.records] == [1, 3, 5]

    def test_models_echoed_on_join(self, caches):
        join = load_joint_latent_records(*caches)
        assert join.av_model == AV_M and join.text_model == TX_M


# ---- audio text join ------------------------------------------------------------


def at_cache(root: Path, name: str = "at", **row_kw) -> Path:
    row = {"index": 0, "model": AT_M, "caption": "audio text 0",
           "text_latent": "at0.pt", "seq_len": 2}
    row.update(row_kw)
    return mk_cache(root, name, AT_M, "text_latents.jsonl", [row])


class TestAudioTextJoin:
    def test_full_audio_record(self, tmp_path, caches):
        join = load_joint_latent_records(*caches,
                                         audio_text_dir=at_cache(tmp_path))
        rec = join.records[0]
        assert list(rec.keys()) == [
            "index", "caption", "source", "video_latent", "audio_latent",
            "text_latent", "seq_len", "audio_text", "audio_text_latent",
            "audio_seq_len"]
        assert rec["audio_text"] == "audio text 0"
        assert rec["audio_text_latent"] == "at0.pt"
        assert rec["audio_seq_len"] == 2

    def test_missing_audio_text_row(self, tmp_path):
        av = mk_cache(tmp_path, "av", AV_M, "av_latents.jsonl",
                      [av_row(0), av_row(1)])
        tx = mk_cache(tmp_path, "tx", TX_M, "text_latents.jsonl",
                      [tx_row(0), tx_row(1)])
        join = load_joint_latent_records(av, tx,
                                         audio_text_dir=at_cache(tmp_path))
        assert join.dropped == {"missing_audio_text_row": 1}
        assert [r["index"] for r in join.records] == [0]

    def test_skipped_audio_text_row(self, tmp_path, caches):
        at = at_cache(tmp_path, skipped=True)
        join = load_joint_latent_records(*caches, audio_text_dir=at)
        assert join.dropped == {"skipped_audio_text_row": 1}

    def test_falsy_audio_key_is_missing_keys(self, tmp_path, caches):
        at = at_cache(tmp_path, text_latent="")
        join = load_joint_latent_records(*caches, audio_text_dir=at)
        assert join.dropped == {"missing_keys": 1}

    def test_audio_seq_len_bool_absent(self, tmp_path, caches):
        at = at_cache(tmp_path, seq_len=True)
        join = load_joint_latent_records(*caches, audio_text_dir=at)
        assert "audio_seq_len" not in join.records[0]


# ---- texts cross-check ------------------------------------------------------------


TEXTS_OK = {0: ("cap0", "audio text 0")}


class TestTextsCrossCheck:
    def test_agreeing_texts_serve(self, tmp_path, caches):
        join = load_joint_latent_records(
            *caches, audio_text_dir=at_cache(tmp_path), texts=TEXTS_OK)
        assert len(join.records) == 1 and join.dropped == {}

    def test_manifest_caption_mismatch(self, tmp_path, caches):
        join = load_joint_latent_records(
            *caches, audio_text_dir=at_cache(tmp_path),
            texts={0: ("OTHER", "audio text 0")})
        assert join.dropped == {"manifest_caption_mismatch": 1}

    def test_index_absent_from_texts_is_manifest_mismatch(self, tmp_path, caches):
        join = load_joint_latent_records(
            *caches, audio_text_dir=at_cache(tmp_path), texts={1: ("cap0", "x")})
        assert join.dropped == {"manifest_caption_mismatch": 1}

    def test_audio_caption_mismatch(self, tmp_path, caches):
        join = load_joint_latent_records(
            *caches, audio_text_dir=at_cache(tmp_path),
            texts={0: ("cap0", "DIFFERENT")})
        assert join.dropped == {"audio_caption_mismatch": 1}

    def test_audio_text_unchecked_without_audio_rows(self, tmp_path, caches):
        # without an audio_text cache the audio half of texts is not enforced
        join = load_joint_latent_records(
            *caches, texts={0: ("cap0", "DIFFERENT")})
        assert len(join.records) == 1 and join.dropped == {}

    def test_precedence_manifest_beats_audio_mismatch(self, tmp_path, caches):
        join = load_joint_latent_records(
            *caches, audio_text_dir=at_cache(tmp_path),
            texts={0: ("BAD", "ALSO BAD")})
        assert join.dropped == {"manifest_caption_mismatch": 1}


# ---- manifest_texts -----------------------------------------------------------------


class TestManifestTexts:
    def test_audio_caption_fallback_to_caption(self, tmp_path):
        man = tmp_path / "man.jsonl"
        man.write_text(
            json.dumps({"video": "v0.mp4", "audio": "a0.wav", "caption": "c0",
                        "source": "s", "audio_caption": "at0"}) + "\n"
            + json.dumps({"video": "v1.mp4", "audio": "a1.wav", "caption": "c1",
                          "source": "s"}) + "\n")
        texts = manifest_texts(man)
        assert texts == {0: ("c0", "at0"), 1: ("c1", "c1")}
        assert all(type(k) is int for k in texts)

    def test_empty_manifest(self, tmp_path):
        man = tmp_path / "empty.jsonl"
        man.write_text("")
        assert manifest_texts(man) == {}


# ---- _load_finite ---------------------------------------------------------------------


class TestLoadFinite:
    def test_roundtrip(self, tmp_path):
        p = tmp_path / "ok.pt"
        torch.save(torch.zeros(1, 2, 3, 4, 5), p)
        assert _load_finite(p, index=3, kind="video").shape == (1, 2, 3, 4, 5)

    def test_missing_file_wrapped_with_cause(self, tmp_path):
        p = tmp_path / "nope.pt"
        with pytest.raises(JointLatentCacheError) as excinfo:
            _load_finite(p, index=3, kind="audio")
        msg = str(excinfo.value)
        assert msg.startswith(f"sample 3: audio latent unreadable ({p}): ")
        assert "No such file or directory" in msg
        assert excinfo.value.__cause__ is not None

    @pytest.mark.parametrize("payload", [
        torch.tensor([1.0, float("nan")]),
        {"a": 1},
    ], ids=["nan-tensor", "non-tensor-dict"])
    def test_not_finite_message(self, tmp_path, payload):
        p = tmp_path / "bad.pt"
        torch.save(payload, p)
        with pytest.raises(JointLatentCacheError, match=rx(
                f"sample 7: text latent is not a finite tensor ({p})")):
            _load_finite(p, index=7, kind="text")


# ---- JointLatentDataset -----------------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "files"
    d.mkdir()
    torch.save(torch.zeros(1, 2, 3, 4, 5), d / "v0.pt")
    torch.save(torch.zeros(1, 8, 16), d / "a0.pt")
    torch.save(torch.zeros(4, 6), d / "t0.pt")
    torch.save(torch.zeros(4, 6), d / "at0.pt")
    torch.save(torch.tensor([1.0, float("nan")]), d / "nan.pt")
    return d


def file_record(files: Path, **kw) -> dict:
    rec = {"index": 0, "caption": "c", "source": "s",
           "video_latent": str(files / "v0.pt"),
           "audio_latent": str(files / "a0.pt"),
           "text_latent": str(files / "t0.pt"), "seq_len": 3}
    rec.update(kw)
    return rec


class TestJointLatentDataset:
    def test_list_construction_join_none(self, files):
        ds = JointLatentDataset([file_record(files)])
        assert len(ds) == 1
        assert ds.join is None

    def test_join_passthrough_identity(self, files):
        join = JointLatentJoin(records=[file_record(files)],
                               av_model="m1", text_model="m2")
        ds = JointLatentDataset(join)
        assert ds.join is join
        assert len(ds) == 1

    @pytest.mark.parametrize("records", [[], "join"],
                             ids=["empty-list", "empty-join"])
    def test_zero_records_message(self, records):
        arg = JointLatentJoin(records=[]) if records == "join" else records
        with pytest.raises(ValueError, match=rx(
                "joint latent join produced zero records — run encode_av_latents "
                "and encode_texts first, and check the model filters")):
            JointLatentDataset(arg)

    def test_getitem_squeeze_and_keys(self, files):
        item = JointLatentDataset([file_record(files)])[0]
        assert list(item.keys()) == [
            "index", "caption", "source", "video_latent", "audio_latent",
            "text_latent", "seq_len"]
        assert item["video_latent"].shape == (2, 3, 4, 5)
        assert item["audio_latent"].shape == (8, 16)
        assert item["text_latent"].shape == (4, 6)
        assert item["seq_len"] == 3

    def test_seq_len_defaults_to_full_length(self, files):
        rec = file_record(files)
        del rec["seq_len"]
        assert JointLatentDataset([rec])[0]["seq_len"] == 4

    def test_weight_float_coercion(self, files):
        item = JointLatentDataset([file_record(files, weight=1)])[0]
        assert item["weight"] == 1.0
        assert type(item["weight"]) is float

    def test_validate_single_bad_message(self, files):
        rec = file_record(files, video_latent=str(files / "nan.pt"))
        with pytest.raises(JointLatentCacheError, match=rx(
                "1 cached latent(s) failed validation: 0:video — "
                "re-run the encode scripts to repair them")):
            JointLatentDataset([rec])

    def test_validate_preview_capped_at_five(self, files):
        recs = [file_record(files, index=i,
                            video_latent=str(files / "nan.pt"),
                            audio_latent=str(files / "nan.pt"))
                for i in range(6)]
        with pytest.raises(JointLatentCacheError, match=rx(
                "12 cached latent(s) failed validation: 0:video, 0:audio, "
                "1:video, 1:audio, 2:video ... — "
                "re-run the encode scripts to repair them")):
            JointLatentDataset(recs)

    def test_validate_false_defers_to_getitem(self, files):
        rec = file_record(files, video_latent=str(files / "nan.pt"))
        ds = JointLatentDataset([rec], validate=False)
        assert len(ds) == 1
        with pytest.raises(JointLatentCacheError, match=rx(
                f"sample 0: video latent is not a finite tensor "
                f"({files / 'nan.pt'})")):
            ds[0]

    def test_validate_covers_audio_text_latent(self, files):
        rec = file_record(files, audio_text_latent=str(files / "nan.pt"))
        with pytest.raises(JointLatentCacheError, match=rx(
                "1 cached latent(s) failed validation: 0:audio_text — "
                "re-run the encode scripts to repair them")):
            JointLatentDataset([rec])

    @pytest.mark.parametrize("fname,key,shape_msg", [
        ("v_bad.pt", "video_latent", "video latent must be (1,C,F,H,W), got (2, 2, 3, 4, 5)"),
        ("a_bad.pt", "audio_latent", "audio latent must be (1,Ta,Da), got (3, 8, 16)"),
        ("t_bad.pt", "text_latent", "text latent must be (L,D), got (4, 6, 2)"),
    ], ids=["video", "audio", "text"])
    def test_getitem_shape_messages(self, files, fname, key, shape_msg):
        payload = {"v_bad.pt": torch.zeros(2, 2, 3, 4, 5),
                   "a_bad.pt": torch.zeros(3, 8, 16),
                   "t_bad.pt": torch.zeros(4, 6, 2)}[fname]
        torch.save(payload, files / fname)
        ds = JointLatentDataset([file_record(files, **{key: str(files / fname)})],
                                validate=False)
        with pytest.raises(JointLatentCacheError,
                           match=rx(f"sample 0: {shape_msg}")):
            ds[0]

    def test_audio_text_shape_message(self, files):
        torch.save(torch.zeros(4, 6, 2), files / "at_bad.pt")
        rec = file_record(files, audio_text_latent=str(files / "at_bad.pt"))
        ds = JointLatentDataset([rec], validate=False)
        with pytest.raises(JointLatentCacheError, match=rx(
                "sample 0: audio text latent must be (L,D), got (4, 6, 2)")):
            ds[0]

    def test_audio_item_keys_and_seq_len_default(self, files):
        rec = file_record(files, audio_text_latent=str(files / "at0.pt"),
                          audio_seq_len=2)
        item = JointLatentDataset([rec])[0]
        assert list(item.keys())[-2:] == ["audio_text_latent", "audio_seq_len"]
        assert item["audio_seq_len"] == 2
        rec2 = file_record(files, audio_text_latent=str(files / "at0.pt"))
        assert JointLatentDataset([rec2])[0]["audio_seq_len"] == 4


# ---- masked_mean_pool -----------------------------------------------------------------


class TestMaskedMeanPool:
    def test_golden_values(self):
        latents = torch.tensor([[[1., 2.], [3., 4.], [0., 0.]],
                                [[5., 5.], [5., 5.], [5., 5.]]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        out = masked_mean_pool(latents, mask)
        assert torch.equal(out, torch.tensor([[2., 3.], [5., 5.]]))

    def test_zero_mask_row_pools_to_zeros_not_nan(self):
        latents = torch.ones(2, 3, 2)
        mask = torch.tensor([[False, False, False], [True, False, False]])
        out = masked_mean_pool(latents, mask)
        assert torch.isfinite(out).all()
        assert torch.equal(out[0], torch.zeros(2))

    @pytest.mark.parametrize("latents,mask", [
        (torch.zeros(2, 2), torch.zeros(2, 3, dtype=torch.bool)),
        (torch.zeros(2, 3, 2), torch.zeros(2, 3, 1, dtype=torch.bool)),
    ], ids=["2dim-latents", "3dim-mask"])
    def test_ndim_validation(self, latents, mask):
        with pytest.raises(ValueError, match=rx(
                "expected text_latents (B,L,D) and mask (B,L)")):
            masked_mean_pool(latents, mask)

    def test_dtype_follows_latents(self):
        latents = torch.ones(1, 2, 2, dtype=torch.float16)
        mask = torch.ones(1, 2, dtype=torch.bool)
        assert masked_mean_pool(latents, mask).dtype is torch.float16


# ---- collate_joint_latent -----------------------------------------------------------


def item_(i: int, seq: int = 3, weight=None, with_audio_text: bool = False) -> dict:
    d = {"index": i, "caption": f"c{i}", "source": "s",
         "video_latent": torch.zeros(2, 3, 4, 5),
         "audio_latent": torch.zeros(8, 16),
         "text_latent": torch.arange(24, dtype=torch.float32).reshape(4, 6),
         "seq_len": seq}
    if weight is not None:
        d["weight"] = weight
    if with_audio_text:
        d["audio_text_latent"] = torch.ones(4, 6)
        d["audio_seq_len"] = 2
    return d


class TestCollate:
    def test_empty_batch(self):
        with pytest.raises(ValueError, match="^cannot collate an empty batch$"):
            collate_joint_latent([])

    def test_batch_keys_golden(self):
        batch = collate_joint_latent([item_(0), item_(1)])
        assert list(batch.keys()) == [
            "video_tokens", "audio_latent", "video_cond", "text_mask",
            "index", "caption", "source"]
        assert batch["index"] == [0, 1]
        assert batch["caption"] == ["c0", "c1"]
        assert batch["source"] == ["s", "s"]

    def test_mask_golden_and_hi_clamp(self):
        batch = collate_joint_latent([item_(0, seq=3), item_(1, seq=10)])
        assert batch["text_mask"].dtype is torch.bool
        assert torch.equal(
            batch["text_mask"],
            torch.tensor([[True, True, True, False],
                          [True, True, True, True]]))

    def test_negative_seq_len_clamped_to_zero(self):
        batch = collate_joint_latent([item_(0, seq=-3)])
        assert int(batch["text_mask"][0].sum()) == 0

    def test_weight_key_only_when_stamped(self):
        batch = collate_joint_latent([item_(0), item_(1, weight=0.5)])
        assert torch.equal(batch["weight"], torch.tensor([1.0, 0.5]))
        assert batch["weight"].dtype is torch.float32
        plain = collate_joint_latent([item_(0), item_(1, weight=1.0)])
        assert "weight" not in plain

    @pytest.mark.parametrize("key,bad_shape", [
        ("video_latent", (2, 3, 4, 6)),
        ("audio_latent", (9, 16)),
        ("text_latent", (5, 6)),
    ], ids=["video", "audio", "text"])
    def test_shape_mismatch_message(self, key, bad_shape):
        good = item_(0)
        bad = item_(1)
        bad[key] = torch.zeros(*bad_shape)
        v = tuple(good["video_latent"].shape)
        a = tuple(good["audio_latent"].shape)
        t = tuple(good["text_latent"].shape)
        shown = {"video_latent": (tuple(bad_shape), v),
                 "audio_latent": (tuple(bad_shape), a),
                 "text_latent": (tuple(bad_shape), t)}[key]
        msg = (f"shape mismatch in batch item 1: video "
               f"{shown[0] if key == 'video_latent' else v} vs {v}, audio "
               f"{shown[0] if key == 'audio_latent' else a} vs {a}, text "
               f"{shown[0] if key == 'text_latent' else t} vs {t}")
        with pytest.raises(ValueError, match=rx(msg)):
            collate_joint_latent([good, bad])

    def test_audio_text_mixing_refused(self):
        with pytest.raises(ValueError, match=rx(
                "batch mixes samples with and without audio_text_latent")):
            collate_joint_latent([item_(0, with_audio_text=True), item_(1)])

    def test_audio_text_batch_keys_and_mask(self):
        batch = collate_joint_latent([item_(0, with_audio_text=True),
                                      item_(1, with_audio_text=True)])
        assert list(batch.keys())[-2:] == ["audio_cond_text", "audio_text_mask"]
        assert torch.equal(
            batch["audio_text_mask"],
            torch.tensor([[True, True, False, False],
                          [True, True, False, False]]))

    def test_audio_text_shape_mismatch_message(self):
        bad = item_(1, with_audio_text=True)
        bad["audio_text_latent"] = torch.ones(5, 6)
        with pytest.raises(ValueError, match=rx(
                "audio text shape mismatch in batch item 1: (5, 6) vs (4, 6)")):
            collate_joint_latent([item_(0, with_audio_text=True), bad])

    def test_cond_pooler_absent_without_pooler(self):
        assert "cond" not in collate_joint_latent([item_(0)])

    def test_cond_pooler_sources(self):
        seen = []

        def pooler(x):
            seen.append(x)
            return x.sum(dim=-1)

        batch = collate_joint_latent([item_(0), item_(1)], cond_pooler=pooler)
        assert batch["cond"].shape == (2,)
        # pooled from video_cond with text_mask: mean of arange rows 0-2
        expected = torch.tensor([[6., 7., 8., 9., 10., 11.]]).expand(2, 6)
        assert torch.equal(seen[0], expected)
        batch_a = collate_joint_latent([item_(0, with_audio_text=True)],
                                       cond_pooler=pooler)
        assert batch_a["cond"].shape == (1,)
        # audio branch: pooled from audio_cond_text instead
        assert torch.equal(seen[1], torch.ones(1, 6))


# ---- build_joint_latent_dataloader ----------------------------------------------


class TestBuildDataLoader:
    def test_defaults(self, files):
        dl = build_joint_latent_dataloader([file_record(files)])
        assert type(dl).__name__ == "DataLoader"
        assert type(dl.dataset).__name__ == "JointLatentDataset"
        assert dl.batch_size == 1
        assert dl.drop_last is True
        assert dl.num_workers == 0

    def test_dataset_passthrough_identity(self, files):
        ds = JointLatentDataset([file_record(files)])
        assert build_joint_latent_dataloader(ds).dataset is ds

    def test_custom_kwargs_forwarded(self, files):
        dl = build_joint_latent_dataloader([file_record(files)], batch_size=4,
                                           shuffle=False, drop_last=False)
        assert dl.batch_size == 4 and dl.drop_last is False

    def test_collate_partial_binds_pooler(self, files):
        def pooler(x):
            return x

        dl = build_joint_latent_dataloader([file_record(files)],
                                           cond_pooler=pooler)
        assert isinstance(dl.collate_fn, functools.partial)
        assert dl.collate_fn.func is collate_joint_latent
        assert dl.collate_fn.keywords == {"cond_pooler": pooler}


# ---- signatures -----------------------------------------------------------------


class TestSignatures:
    @pytest.mark.parametrize("name,expected", [
        ("manifest_texts",
         "(manifest_path: 'str | Path') -> 'dict[int, tuple[str, str]]'"),
        ("masked_mean_pool",
         "(text_latents: 'torch.Tensor', mask: 'torch.Tensor') -> 'torch.Tensor'"),
        ("collate_joint_latent",
         "(samples: 'list[dict[str, object]]', *, cond_pooler=None) "
         "-> 'dict[str, object]'"),
        ("build_joint_latent_dataloader",
         "(records: 'JointLatentJoin | list[dict] | JointLatentDataset', *, "
         "batch_size: 'int' = 1, shuffle: 'bool' = True, "
         "num_workers: 'int' = 0, drop_last: 'bool' = True, "
         "cond_pooler=None, validate: 'bool' = True) -> 'DataLoader'"),
    ])
    def test_signature_strings(self, name, expected):
        assert str(inspect.signature(getattr(jll, name))) == expected

    def test_load_joint_latent_records_signature(self):
        assert str(inspect.signature(load_joint_latent_records)) == (
            "(av_dir: 'str | Path', text_dir: 'str | Path', *, "
            "av_model: 'str | None' = None, text_model: 'str | None' = None, "
            "audio_text_dir: 'str | Path | None' = None, "
            "audio_text_model: 'str | None' = None, "
            "texts: 'dict[int, tuple[str, str]] | None' = None) "
            "-> 'JointLatentJoin'")

    def test_dataset_init_signature(self):
        assert str(inspect.signature(JointLatentDataset.__init__)) == (
            "(self, records: 'JointLatentJoin | list[dict]', *, "
            "validate: 'bool' = True)")
