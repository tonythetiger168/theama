# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.reward.score (P1a reward scorer wrapper).

The existing suites (test_p1a.py, test_p1a_score_eval_set.py) exercise the
happy paths and the CLI wiring; this file pins the module-level boundary
semantics that were previously unanchored: ScoreResult dataclass contract,
VideoRewardScorer lazy-load wiring (with a fake transformers module — no
GPU, no network, no weights), _invoke logits shape contract (2D scalar vs
3D last-position vector, zip truncation quirks), and the pure helpers
load_successful_scores / summarize_scores edge semantics.

All values in this file were probed against the real module before writing.
CPU only: torch is used on CPU tensors; transformers is faked.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import sys
import types
from pathlib import Path

import pytest
import torch  # CPU wheel is installed in the sandbox; tensors stay on CPU
from unittest import mock

from theama.reward import score as score_mod
from theama.reward.config import get_reward_spec
from theama.reward.score import (
    ScoreResult,
    VideoRewardScorer,
    load_successful_scores,
    score_videos,
    summarize_scores,
)


# ---------------------------------------------------------------- ScoreResult


class TestScoreResultDataclass:
    def test_is_dataclass_and_module(self):
        assert dataclasses.is_dataclass(ScoreResult)
        assert ScoreResult.__module__ == "theama.reward.score"

    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(ScoreResult)] == ["overall", "dims"]

    def test_field_types_stringified(self):
        # `from __future__ import annotations` — f.type is a string, not a type.
        types_ = [f.type for f in dataclasses.fields(ScoreResult)]
        assert types_ == ["float", "dict[str, float]"]

    def test_defaults(self):
        overall_f, dims_f = dataclasses.fields(ScoreResult)
        assert overall_f.default is dataclasses.MISSING
        assert overall_f.default_factory is dataclasses.MISSING
        assert dims_f.default is dataclasses.MISSING
        assert dims_f.default_factory is dict

    def test_not_frozen(self):
        assert ScoreResult.__dataclass_params__.frozen is False

    def test_dims_default_fresh_per_instance(self):
        assert ScoreResult(1.0).dims == {}
        assert ScoreResult(1.0).dims is not ScoreResult(1.0).dims

    def test_repr_verbatim(self):
        assert repr(ScoreResult(overall=0.5, dims={"a": 1.0})) == (
            "ScoreResult(overall=0.5, dims={'a': 1.0})"
        )

    def test_eq_by_value_and_ne(self):
        assert ScoreResult(1.0, {"a": 2.0}) == ScoreResult(1.0, {"a": 2.0})
        assert ScoreResult(1.0) != ScoreResult(2.0)

    def test_unhashable_verbatim(self):
        with pytest.raises(TypeError) as exc:
            hash(ScoreResult(1.0))
        assert str(exc.value) == "unhashable type: 'ScoreResult'"

    def test_mutable(self):
        r = ScoreResult(1.0)
        r.overall = 2.5
        r.dims["x"] = 9.0
        assert r.overall == 2.5 and r.dims == {"x": 9.0}

    def test_as_dict_golden_and_dims_identity(self):
        r = ScoreResult(0.25, {"vq": 0.1})
        d = r.as_dict()
        assert d == {"overall": 0.25, "dims": {"vq": 0.1}}
        assert list(d.keys()) == ["overall", "dims"]
        assert d["dims"] is r.dims  # not a copy

    def test_no_type_coercion(self):
        assert ScoreResult("high").overall == "high"

    def test_missing_overall_typeerror_verbatim(self):
        with pytest.raises(TypeError) as exc:
            ScoreResult()
        assert str(exc.value) == (
            "ScoreResult.__init__() missing 1 required positional argument: 'overall'"
        )


# ------------------------------------------------------------------ signatures


class TestSignatures:
    def test_score_videos(self):
        assert str(inspect.signature(score_videos)) == (
            "(items: 'list[tuple[str, str]]', spec_name: 'str' = 'videoreward', "
            "device: 'str' = 'cuda') -> 'list[ScoreResult]'"
        )

    def test_load_successful_scores(self):
        assert str(inspect.signature(load_successful_scores)) == (
            "(path: 'str | Path', reward: 'str | None' = None) -> 'dict[str, dict]'"
        )

    def test_summarize_scores(self):
        assert str(inspect.signature(summarize_scores)) == "(rows: 'list[dict]') -> 'dict'"

    def test_scorer_methods(self):
        assert str(inspect.signature(VideoRewardScorer.__init__)) == (
            "(self, spec_name: 'str' = 'videoreward', device: 'str' = 'cuda')"
        )
        assert str(inspect.signature(VideoRewardScorer.load)) == "(self) -> 'None'"
        assert str(inspect.signature(VideoRewardScorer.score)) == (
            "(self, video_path: 'str', prompt: 'str') -> 'ScoreResult'"
        )
        assert str(inspect.signature(VideoRewardScorer._invoke)) == (
            "(self, video_path: 'str', prompt: 'str') -> 'ScoreResult'"
        )


# ------------------------------------------------------------- Scorer init/load


class TestScorerInit:
    def test_defaults(self):
        sc = VideoRewardScorer()
        assert sc.spec.repo_id == "KlingTeam/VideoReward"
        assert sc.device == "cuda"
        assert sc._model is None
        assert sc._processor is None

    def test_spec_identity_from_registry(self):
        assert VideoRewardScorer("videoreward", "cpu").spec is get_reward_spec("videoreward")

    def test_custom_device_stored(self):
        assert VideoRewardScorer("videoreward", "cpu").device == "cpu"

    def test_unknown_spec_keyerror_verbatim(self):
        with pytest.raises(KeyError) as exc:
            VideoRewardScorer("nope-xyz")
        assert exc.value.args[0] == (
            "unknown reward model 'nope-xyz'; registered: ['videoreward']"
        )


def _fake_transformers(calls: dict) -> types.ModuleType:
    """Minimal transformers stand-in recording the load() call chain."""

    class FakeModelCls:
        @staticmethod
        def from_pretrained(repo, **kw):
            calls["model_args"] = (repo, kw)

            class M:
                def to(self, device):
                    calls.setdefault("order", []).append(("to", device))
                    return self

                def eval(self):
                    calls.setdefault("order", []).append(("eval",))
                    return self

            return M()

    class FakeProcCls:
        @staticmethod
        def from_pretrained(repo, **kw):
            calls["proc_args"] = (repo, kw)
            return object()

    mod = types.ModuleType("transformers")
    mod.AutoModel = FakeModelCls
    mod.AutoProcessor = FakeProcCls
    return mod


class TestScorerLoad:
    def test_load_chain(self):
        calls: dict = {}
        with mock.patch.dict(sys.modules, {"transformers": _fake_transformers(calls)}):
            sc = VideoRewardScorer("videoreward", "cpu")
            sc.load()
            repo, kw = calls["model_args"]
            assert repo == "KlingTeam/VideoReward"
            assert kw["trust_remote_code"] is True
            assert kw["torch_dtype"] is torch.bfloat16
            assert calls["order"] == [("to", "cpu"), ("eval",)]  # .to().eval() chain order
            assert calls["proc_args"] == ("KlingTeam/VideoReward", {"trust_remote_code": True})
            assert sc._model is not None
            assert sc._processor is not None

    def test_score_lazy_loads_once_and_passes_args(self):
        sc = VideoRewardScorer("videoreward", "cpu")
        loads = []

        def fake_load():
            loads.append(1)
            sc._model = object()

        with mock.patch.object(sc, "load", fake_load), mock.patch.object(
            sc, "_invoke", return_value=ScoreResult(0.7)
        ) as inv:
            assert sc.score("/v/x.mp4", "a cat").overall == 0.7
            sc.score("/v/y.mp4", "b")
        assert len(loads) == 1  # second call does not reload
        assert inv.call_args_list[0].args == ("/v/x.mp4", "a cat")


# -------------------------------------------------------------------- _invoke


class _Inputs(dict):
    def __init__(self, seen):
        super().__init__({"input_ids": torch.zeros(1, 3, dtype=torch.long)})
        self._seen = seen

    def to(self, device):
        self._seen["to"] = device
        return self


class _Proc:
    def __init__(self, seen):
        self._seen = seen

    def apply_chat_template(self, messages, **kw):
        self._seen["messages"] = messages
        self._seen["kw"] = kw
        return _Inputs(self._seen)


class _Out:
    def __init__(self, logits):
        self.logits = logits


def _scorer_with(logits, seen):
    class M:
        def __call__(self, **inputs):
            seen["model_inputs"] = inputs
            seen["inference_mode"] = torch.is_inference_mode_enabled()
            return _Out(logits)

    sc = VideoRewardScorer("videoreward", "cpu")
    sc._model = M()
    sc._processor = _Proc(seen)
    return sc


class TestInvoke:
    def test_messages_and_processor_kwargs_golden(self):
        seen: dict = {}
        sc = _scorer_with(torch.tensor([[0.1, 0.2, 0.42]]), seen)
        sc._invoke("/v/clip.mp4", "a dog runs")
        assert seen["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "/v/clip.mp4"},
                    {"type": "text", "text": "a dog runs"},
                ],
            }
        ]
        assert seen["kw"] == {"tokenize": True, "return_dict": True, "return_tensors": "pt"}
        assert seen["to"] == "cpu"
        assert list(seen["model_inputs"].keys()) == ["input_ids"]

    def test_inference_mode_active(self):
        seen: dict = {}
        _scorer_with(torch.tensor([[1.0]]), seen)._invoke("/v/x", "p")
        assert seen["inference_mode"] is True

    def test_2d_logits_last_element_is_scalar(self):
        # logits[0, -1] on a (1, N) tensor is the last element — a scalar.
        r = _scorer_with(torch.tensor([[0.1, 0.2, 0.5]]), {})._invoke("/v/x", "p")
        assert isinstance(r, ScoreResult)
        assert r.overall == pytest.approx(0.5)
        assert isinstance(r.overall, float)
        assert r.dims == {}

    def test_3d_four_dims_golden(self):
        logits = torch.tensor([[[9.0, 9.0, 9.0, 9.0], [1.0, 2.0, 3.0, 4.0]]])
        r = _scorer_with(logits, {})._invoke("/v/x", "p")
        assert r.dims == {
            "visual_quality": 1.0,
            "temporal_consistency": 2.0,
            "dynamic_degree": 3.0,
            "text_alignment": 4.0,
        }
        assert r.overall == pytest.approx(2.5)

    def test_3d_three_dims_zip_truncates_names(self):
        logits = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 2.0, 6.0]]])
        r = _scorer_with(logits, {})._invoke("/v/x", "p")
        assert r.dims == {
            "visual_quality": 1.0,
            "temporal_consistency": 2.0,
            "dynamic_degree": 6.0,
        }
        assert r.overall == pytest.approx(3.0)  # mean over all 3 values

    def test_3d_five_dims_names_truncate_but_mean_covers_all(self):
        logits = torch.tensor([[[0.0] * 5, [1.0, 2.0, 3.0, 4.0, 10.0]]])
        r = _scorer_with(logits, {})._invoke("/v/x", "p")
        assert list(r.dims.keys()) == [
            "visual_quality",
            "temporal_consistency",
            "dynamic_degree",
            "text_alignment",
        ]
        assert r.overall == pytest.approx(4.0)  # mean over all 5 values

    def test_3d_single_dim_vector_goes_to_dims_branch(self):
        # tolist() of a length-1 vector is a list, not a float.
        r = _scorer_with(torch.tensor([[[9.0], [0.75]]]), {})._invoke("/v/x", "p")
        assert r.dims == {"visual_quality": 0.75}
        assert r.overall == pytest.approx(0.75)

    def test_int_logits_floatified(self):
        r = _scorer_with(torch.tensor([[[1, 2], [3, 4]]]), {})._invoke("/v/x", "p")
        assert r.dims == {"visual_quality": 3.0, "temporal_consistency": 4.0}
        assert all(isinstance(v, float) for v in r.dims.values())


class TestScoreVideos:
    def test_maps_items_in_order(self):
        with mock.patch.object(
            VideoRewardScorer, "load", lambda self: setattr(self, "_model", object())
        ), mock.patch.object(
            VideoRewardScorer, "_invoke", lambda self, v, p: ScoreResult(overall=float(len(p)))
        ):
            out = score_videos([("/v/a", "xx"), ("/v/b", "yyyy")], device="cpu")
        assert [r.overall for r in out] == [2.0, 4.0]
        assert all(isinstance(r, ScoreResult) for r in out)

    def test_empty_items(self):
        with mock.patch.object(
            VideoRewardScorer, "load", lambda self: setattr(self, "_model", object())
        ):
            assert score_videos([]) == []


# ------------------------------------------------------- load_successful_scores


def _write(tmp_path: Path, *lines: str) -> Path:
    p = tmp_path / "scores.jsonl"
    p.write_text("\n".join(lines))
    return p


class TestLoadSuccessfulScores:
    def test_missing_file_returns_empty(self, tmp_path):
        assert load_successful_scores(tmp_path / "nope.jsonl") == {}

    def test_bool_overall_is_numeric_quirk(self, tmp_path):
        p = _write(tmp_path, '{"video": "/v/a.mp4", "overall": true}')
        kept = load_successful_scores(p)
        assert kept == {"/v/a.mp4": {"video": "/v/a.mp4", "overall": True}}

    def test_nan_overall_kept(self, tmp_path):
        p = _write(tmp_path, '{"video": "/v/n.mp4", "overall": NaN}')
        kept = load_successful_scores(p)
        assert list(kept) == ["/v/n.mp4"]
        assert kept["/v/n.mp4"]["overall"] != kept["/v/n.mp4"]["overall"]  # nan != nan

    @pytest.mark.parametrize(
        "line",
        ['{"video": "/v/a.mp4", "overall": "0.9"}', '{"video": "/v/a.mp4", "overall": null}'],
        ids=["string-overall", "null-overall"],
    )
    def test_non_numeric_overall_dropped(self, tmp_path, line):
        assert load_successful_scores(_write(tmp_path, line)) == {}

    @pytest.mark.parametrize(
        "line",
        [
            '{"video": "", "overall": 0.5}',
            '{"overall": 0.5}',
            '{"video": 42, "overall": 0.5}',
        ],
        ids=["empty-video", "missing-video", "non-str-video"],
    )
    def test_bad_video_dropped(self, tmp_path, line):
        assert load_successful_scores(_write(tmp_path, line)) == {}

    @pytest.mark.parametrize(
        ("line", "msg"),
        [
            ("[1,2]", "'list' object has no attribute 'get'"),
            ('"just a string"', "'str' object has no attribute 'get'"),
            ("42", "'int' object has no attribute 'get'"),
            ("null", "'NoneType' object has no attribute 'get'"),
        ],
        ids=["array", "string", "int", "null"],
    )
    def test_non_object_json_line_crashes_attributeerror(self, tmp_path, line, msg):
        # Only JSONDecodeError is guarded; a parseable non-object line escapes.
        with pytest.raises(AttributeError) as exc:
            load_successful_scores(_write(tmp_path, line))
        assert str(exc.value) == msg

    def test_malformed_and_blank_lines_skipped(self, tmp_path):
        p = _write(
            tmp_path,
            "not json {",
            "",
            "   ",
            '{"video": "/v/a.mp4", "overall": 0.1}',
        )
        assert sorted(load_successful_scores(p)) == ["/v/a.mp4"]

    def test_reward_filter_and_default_tag(self, tmp_path):
        p = _write(
            tmp_path,
            '{"video": "/v/a.mp4", "overall": 0.1}',
            '{"video": "/v/b.mp4", "overall": 0.2, "reward": "videoreward"}',
            '{"video": "/v/c.mp4", "overall": 0.3, "reward": "other"}',
        )
        # Rows with no reward key are treated as the historical default.
        assert sorted(load_successful_scores(p, reward="videoreward")) == ["/v/a.mp4", "/v/b.mp4"]
        assert sorted(load_successful_scores(p)) == ["/v/a.mp4", "/v/b.mp4", "/v/c.mp4"]
        assert sorted(load_successful_scores(p, reward="other")) == ["/v/c.mp4"]

    def test_duplicate_later_success_wins(self, tmp_path):
        p = _write(
            tmp_path,
            '{"video": "/v/a.mp4", "overall": 0.1}',
            '{"video": "/v/a.mp4", "overall": 0.9}',
        )
        assert load_successful_scores(p)["/v/a.mp4"]["overall"] == 0.9

    def test_duplicate_later_error_does_not_evict(self, tmp_path):
        # Error rows are dropped before dedup, so the earlier success survives.
        p = _write(
            tmp_path,
            '{"video": "/v/a.mp4", "overall": 0.1}',
            '{"video": "/v/a.mp4", "error": "boom"}',
        )
        assert load_successful_scores(p)["/v/a.mp4"]["overall"] == 0.1


# ------------------------------------------------------------ summarize_scores


class TestSummarizeScores:
    def test_empty_golden(self):
        s = summarize_scores([])
        assert s == {"scored": 0, "failed": 0, "mean_overall": None, "dims": {}}
        assert list(s.keys()) == ["scored", "failed", "mean_overall", "dims"]

    def test_basic_mean_and_types(self):
        s = summarize_scores([{"overall": 1}, {"overall": 2.0, "dims": {"a": 1}}])
        assert s["scored"] == 2 and isinstance(s["scored"], int)
        assert s["failed"] == 0
        assert s["mean_overall"] == 1.5 and isinstance(s["mean_overall"], float)

    def test_bool_overall_counts_quirk(self):
        s = summarize_scores([{"overall": True}, {"overall": 0.5}])
        assert s == {"scored": 2, "failed": 0, "mean_overall": 0.75, "dims": {}}

    def test_error_key_with_numeric_overall_counts_as_scored(self):
        # The error key is ignored when overall is numeric.
        s = summarize_scores([{"overall": 0.9, "error": "x"}, {"error": "y"}])
        assert s["scored"] == 1
        assert s["failed"] == 1
        assert s["mean_overall"] == 0.9

    def test_dims_none_or_missing_treated_empty(self):
        s = summarize_scores([{"overall": 1.0, "dims": None}, {"overall": 2.0}])
        assert s["dims"] == {}

    def test_dims_non_dict_crashes_attributeerror(self):
        with pytest.raises(AttributeError) as exc:
            summarize_scores([{"overall": 1.0, "dims": "x"}])
        assert str(exc.value) == "'str' object has no attribute 'items'"

    def test_per_dim_counts_over_subset(self):
        s = summarize_scores(
            [
                {"overall": 1.0, "dims": {"a": 1.0, "b": 2.0}},
                {"overall": 3.0, "dims": {"a": 3.0}},
            ]
        )
        assert s["mean_overall"] == 2.0
        assert s["dims"] == {"a": 2.0, "b": 2.0}  # b averaged over 1 row, a over 2

    def test_dim_value_str_skipped_bool_counted(self):
        s = summarize_scores([{"overall": 1.0, "dims": {"a": "hi", "b": True}}])
        assert s["dims"] == {"b": 1.0}

    def test_dim_keys_sorted(self):
        s = summarize_scores([{"overall": 1.0, "dims": {"z": 1, "a": 2, "m": 3}}])
        assert list(s["dims"].keys()) == ["a", "m", "z"]
