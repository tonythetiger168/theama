# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for theama.data.loader (M2/P1b data-engine DataLoader layer).

test_m2_loader.py covers the happy paths with ffmpeg-generated media; this
suite pins the module-level boundary semantics with stub datasets only —
pure CPU, no FFmpeg, no network, no weights. All expected values were
probed against the real module before writing (probe-first discipline).
"""

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset, RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.decode import MediaDecodeError
from theama.data.loader import (
    SkipDecodeErrorDataset,
    SkipRecord,
    build_av_dataloader,
    collate_av,
)


def _sample(v=(3, 8, 4, 4), a=(2, 16), caption="x", source="pexels:1", **extra):
    d = {
        "video": torch.zeros(*v),
        "audio": torch.zeros(*a),
        "caption": caption,
        "source": source,
    }
    d.update(extra)
    return d


class _StubDataset(Dataset):
    """Duck-typed AVDataset stand-in: idx -> "ok" / "decode" / exception."""

    def __init__(self, behavior):
        self.behavior = behavior

    def __len__(self):
        return len(self.behavior)

    def __getitem__(self, idx):
        b = self.behavior[idx]
        if b == "ok":
            return {"source": f"src{idx}"}
        if b == "decode":
            raise MediaDecodeError(f"decode failed at {idx}")
        raise b


class _FullDataset(Dataset):
    """Yields collate-able samples so build_av_dataloader can iterate."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "video": torch.full((3, 8, 4, 4), float(idx)),
            "audio": torch.zeros(2, 16),
            "caption": f"c{idx}",
            "source": f"s{idx}",
        }


class TestCollateAv:
    def test_empty_batch_exact_message(self):
        with pytest.raises(ValueError) as ei:
            collate_av([])
        assert str(ei.value) == "cannot collate an empty batch"

    def test_video_mismatch_exact_message(self):
        with pytest.raises(ValueError) as ei:
            collate_av([_sample(), _sample(v=(3, 8, 4, 5), caption="y", source="p:2")])
        assert str(ei.value) == (
            "shape mismatch in batch item 1: video (3, 8, 4, 5) vs (3, 8, 4, 4), "
            "audio (2, 16) vs (2, 16)"
        )

    def test_audio_mismatch_reports_first_differing_index(self):
        with pytest.raises(ValueError) as ei:
            collate_av([
                _sample(),
                _sample(caption="y", source="p:2"),
                _sample(a=(2, 17), caption="z", source="p:3"),
            ])
        assert str(ei.value) == (
            "shape mismatch in batch item 2: video (3, 8, 4, 4) vs (3, 8, 4, 4), "
            "audio (2, 17) vs (2, 16)"
        )

    def test_video_only_mismatch_still_prints_audio_tuples(self):
        with pytest.raises(ValueError, match=r"audio \(2, 16\) vs \(2, 16\)"):
            collate_av([_sample(), _sample(v=(3, 8, 4, 5))])

    def test_both_mismatch_carries_both_tuples(self):
        with pytest.raises(ValueError) as ei:
            collate_av([_sample(), _sample(v=(3, 8, 4, 5), a=(2, 17))])
        assert str(ei.value) == (
            "shape mismatch in batch item 1: video (3, 8, 4, 5) vs (3, 8, 4, 4), "
            "audio (2, 17) vs (2, 16)"
        )

    def test_single_sample_batch(self):
        batch = collate_av([_sample()])
        assert tuple(batch["video"].shape) == (1, 3, 8, 4, 4)
        assert tuple(batch["audio"].shape) == (1, 2, 16)
        assert batch["caption"] == ["x"]
        assert batch["source"] == ["pexels:1"]

    def test_return_keys_exact_set(self):
        batch = collate_av([_sample(), _sample(caption="b", source="s2")])
        assert sorted(batch.keys()) == ["audio", "caption", "source", "video"]

    def test_caption_source_order_preserved(self):
        batch = collate_av([_sample(caption="a", source="s1"), _sample(caption="b", source="s2")])
        assert batch["caption"] == ["a", "b"]
        assert batch["source"] == ["s1", "s2"]

    def test_extra_sample_keys_dropped(self):
        batch = collate_av([_sample(extra_key=1, another=2)])
        assert sorted(batch.keys()) == ["audio", "caption", "source", "video"]

    def test_missing_caption_keyerror(self):
        bad = {"video": torch.zeros(3, 8, 4, 4), "audio": torch.zeros(2, 16), "source": "s"}
        with pytest.raises(KeyError) as ei:
            collate_av([bad])
        assert ei.value.args == ("caption",)

    def test_missing_video_keyerror(self):
        bad = {"audio": torch.zeros(2, 16), "caption": "c", "source": "s"}
        with pytest.raises(KeyError) as ei:
            collate_av([bad])
        assert ei.value.args == ("video",)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
    def test_dtypes_preserved_through_stack(self, dtype):
        batch = collate_av([_sample()])
        assert batch["video"].dtype == torch.float32  # _sample builds float32
        b2 = collate_av([{
            "video": torch.zeros(3, 8, 4, 4, dtype=dtype),
            "audio": torch.zeros(2, 16, dtype=dtype),
            "caption": "c",
            "source": "s",
        }])
        assert b2["video"].dtype == dtype
        assert b2["audio"].dtype == dtype


class TestSkipRecord:
    def test_field_order(self):
        assert list(SkipRecord.__dataclass_fields__) == ["index", "message"]

    def test_equality_by_value(self):
        assert SkipRecord(index=3, message="boom") == SkipRecord(index=3, message="boom")

    def test_not_frozen_mutable(self):
        r = SkipRecord(index=3, message="boom")
        r.index = 9
        assert r.index == 9


class TestSkipDecodeErrorDataset:
    def test_wrap_empty_dataset_exact_message(self):
        with pytest.raises(ValueError) as ei:
            SkipDecodeErrorDataset(_StubDataset({}))
        assert str(ei.value) == "cannot wrap an empty dataset"

    def test_init_counters_zeroed(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "ok"}))
        assert w.skipped == 0
        assert w.skip_log == []

    def test_skip_log_fresh_per_instance(self):
        a = SkipDecodeErrorDataset(_StubDataset({0: "ok"}))
        b = SkipDecodeErrorDataset(_StubDataset({0: "ok"}))
        assert a.skip_log is not b.skip_log

    def test_len_delegates(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "ok", 1: "ok", 2: "ok"}))
        assert len(w) == 3

    def test_walks_past_two_broken_in_order(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "decode", 1: "decode", 2: "ok"}))
        item = w[0]
        assert item["source"] == "src2"
        assert w.skipped == 2
        assert [(r.index, r.message) for r in w.skip_log] == [
            (0, "decode failed at 0"),
            (1, "decode failed at 1"),
        ]

    def test_skip_log_records_are_skip_records(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "decode", 1: "ok"}))
        w[0]
        assert isinstance(w.skip_log[0], SkipRecord)
        assert w.skip_log[0] == SkipRecord(index=0, message="decode failed at 0")

    def test_wraparound_past_end_of_dataset(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "ok", 1: "ok", 2: "decode"}))
        item = w[2]
        assert item["source"] == "src0"
        assert [r.index for r in w.skip_log] == [2]

    def test_len1_all_broken_exact_message(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "decode"}))
        with pytest.raises(MediaDecodeError) as ei:
            w[0]
        assert str(ei.value) == (
            "every sample failed to decode (tried all 1 samples); "
            "last error: decode failed at 0"
        )
        assert w.skipped == 1

    def test_all_broken_exact_message_and_cause(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "decode", 1: "decode"}))
        with pytest.raises(MediaDecodeError) as ei:
            w[0]
        assert str(ei.value) == (
            "every sample failed to decode (tried all 2 samples); "
            "last error: decode failed at 1"
        )
        assert isinstance(ei.value.__cause__, MediaDecodeError)
        assert str(ei.value.__cause__) == "decode failed at 1"
        assert w.skipped == 2
        assert [r.index for r in w.skip_log] == [0, 1]

    @pytest.mark.parametrize("exc", [KeyError("schema"), RuntimeError("oom")])
    def test_non_decode_errors_propagate_untouched(self, exc):
        w = SkipDecodeErrorDataset(_StubDataset({0: exc, 1: "ok"}))
        with pytest.raises(type(exc)) as ei:
            w[0]
        assert ei.value.args == exc.args
        assert w.skipped == 0
        assert w.skip_log == []

    def test_decode_error_subclass_is_skipped(self):
        class Sub(MediaDecodeError):
            pass

        class SubStub(Dataset):
            def __len__(self):
                return 2

            def __getitem__(self, idx):
                if idx == 0:
                    raise Sub("sub boom")
                return {"source": "ok"}

        w = SkipDecodeErrorDataset(SubStub())
        assert w[0]["source"] == "ok"
        assert w.skipped == 1
        assert w.skip_log[0].message == "sub boom"

    def test_skips_accumulate_across_calls(self):
        w = SkipDecodeErrorDataset(_StubDataset({0: "decode", 1: "ok"}))
        w[0]
        w[0]
        assert w.skipped == 2
        assert [(r.index, r.message) for r in w.skip_log] == [
            (0, "decode failed at 0"),
            (0, "decode failed at 0"),
        ]

    def test_media_decode_error_is_runtime_error(self):
        assert issubclass(MediaDecodeError, RuntimeError)


class TestBuildAvDataLoader:
    def test_signature_defaults(self):
        import inspect

        sig = inspect.signature(build_av_dataloader)
        defaults = {k: v.default for k, v in sig.parameters.items() if k != "dataset"}
        assert defaults == {
            "batch_size": 1,
            "shuffle": True,
            "num_workers": 0,
            "skip_decode_errors": True,
            "drop_last": True,
        }

    def test_wraps_by_default(self):
        dl = build_av_dataloader(_StubDataset({0: "ok"}))
        assert isinstance(dl.dataset, SkipDecodeErrorDataset)

    def test_skip_false_returns_raw_dataset(self):
        ds = _StubDataset({0: "ok"})
        dl = build_av_dataloader(ds, skip_decode_errors=False)
        assert dl.dataset is ds

    def test_collate_fn_is_collate_av(self):
        dl = build_av_dataloader(_StubDataset({0: "ok"}))
        assert dl.collate_fn is collate_av

    def test_dataloader_kwargs_forwarded(self):
        dl = build_av_dataloader(_StubDataset({0: "ok"}), batch_size=4, num_workers=0)
        assert dl.batch_size == 4
        assert dl.drop_last is True
        assert dl.num_workers == 0

    def test_drop_last_true_drops_ragged_tail(self):
        dl = build_av_dataloader(_FullDataset(3), batch_size=2, shuffle=False)
        batches = list(dl)
        assert len(batches) == 1
        assert tuple(batches[0]["video"].shape) == (2, 3, 8, 4, 4)

    def test_drop_last_false_keeps_ragged_tail(self):
        dl = build_av_dataloader(_FullDataset(3), batch_size=2, shuffle=False, drop_last=False)
        batches = list(dl)
        assert len(batches) == 2
        assert tuple(batches[-1]["video"].shape) == (1, 3, 8, 4, 4)
        assert batches[-1]["source"] == ["s2"]

    def test_batch_size_bigger_than_dataset_with_drop_last_yields_nothing(self):
        dl = build_av_dataloader(_FullDataset(2), batch_size=5, shuffle=False)
        assert list(dl) == []

    @pytest.mark.parametrize(
        "shuffle,sampler_type",
        [(True, RandomSampler), (False, SequentialSampler)],
    )
    def test_shuffle_selects_sampler(self, shuffle, sampler_type):
        dl = build_av_dataloader(_FullDataset(4), shuffle=shuffle)
        assert isinstance(dl.sampler, sampler_type)
