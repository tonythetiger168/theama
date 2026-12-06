# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Seedance-lesson P0 items (docs/seedance-lessons.md).

  P0-1  optional ``audio_caption`` -> separate audio-text cache -> audio
        ``cond`` pooled from it (video backbone keeps the main caption);
  P0-2  multi-task training: T2VA / I2VA / V2A per step via ``task_mix``;
  P0-3  ``burned_subtitles`` / ``has_bgm`` / ``music_only`` manifest flags
        and the filtered-manifest writer in check_av_manifest.py.

Every item is opt-in; the "unchanged by default" tests pin that.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.av_latent_cache import plan_av_encoding, run_av_encoding  # noqa: E402
from theama.data.dataset import load_manifest  # noqa: E402
from theama.data.joint_latent_loader import (  # noqa: E402
    build_joint_latent_dataloader,
    load_joint_latent_records,
    manifest_texts,
    masked_mean_pool,
)
from theama.data.latent_cache import save_latent_atomic  # noqa: E402
from theama.data.manifest_filter import (  # noqa: E402
    NO_BGM_MARKER,
    FilterOptions,
    filter_manifest,
)
from theama.data.text_cache import plan_text_encoding, run_text_encoding  # noqa: E402
from theama.model.audio_dit import AudioDiT  # noqa: E402
from theama.train.joint_av_runner import (  # noqa: E402
    JointAVRunner,
    JointAVRunnerError,
    RunnerConfig,
    StubVideoBackbone,
    build_cond_pooler,
    normalize_task_mix,
    sample_task,
)
from theama.train.train_joint_av import TASKS, JointAVTrainer  # noqa: E402

DIMS = dict(dim=32, layers=4, heads=4, video_dim=4, bridge_every=2, latent_dim=16)
TEXT_DIM = 16


def _write(path: Path, rows: list) -> Path:
    path.write_text(
        "".join((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n"
                for r in rows),
        encoding="utf-8",
    )
    return path


def _row(i: int, **extra) -> dict:
    return {"video": f"v{i}.mp4", "audio": f"a{i}.wav", "caption": f"clip {i}",
            "source": f"pexels:{i}", **extra}


# ---- P0-1 / P0-3 manifest schema ---------------------------------------------


def test_optional_fields_parse_and_default(tmp_path):
    path = _write(tmp_path / "m.jsonl", [
        _row(0),
        _row(1, audio_caption="  rain on a tin roof  ", has_bgm=False,
             burned_subtitles=True, music_only=None),
    ])
    report = load_manifest(path, strict=True)
    legacy, new = report.samples
    assert legacy.audio_caption is None and legacy.audio_text == "clip 0"
    assert legacy.flags() == {"burned_subtitles": None, "has_bgm": None, "music_only": None}
    assert new.audio_caption == "rain on a tin roof" and new.audio_text == "rain on a tin roof"
    assert new.flags() == {"burned_subtitles": True, "has_bgm": False, "music_only": None}
    summary = report.summary()
    assert summary["audio_caption"] == 1
    assert summary["flags"]["has_bgm"] == {"true": 0, "false": 1, "unknown": 1}


def test_legacy_summary_has_no_new_keys(tmp_path):
    summary = load_manifest(_write(tmp_path / "m.jsonl", [_row(0)])).summary()
    assert "audio_caption" not in summary and "flags" not in summary


@pytest.mark.parametrize("extra", [
    {"audio_caption": ""}, {"audio_caption": 3},
    {"has_bgm": "no"}, {"burned_subtitles": 1}, {"music_only": "true"},
])
def test_bad_optional_fields_rejected(tmp_path, extra):
    report = load_manifest(_write(tmp_path / "m.jsonl", [_row(0, **extra)]))
    assert not report.samples and report.errors[0].kind == "schema"


# ---- P0-3 filtering ------------------------------------------------------------


def _flagged_manifest(tmp_path: Path) -> Path:
    return _write(tmp_path / "m.jsonl", [
        _row(0),                                     # unannotated
        _row(1, burned_subtitles=True),
        _row(2, has_bgm=True),
        _row(3, has_bgm=False, audio_caption="footsteps on gravel"),
        _row(4, has_bgm=True, music_only=True),
        _row(5, has_bgm=False),
        "{broken",
        _row(1, burned_subtitles=True),             # duplicate
        _row(6, source="ltx-demo"),                  # license red line
    ])


def test_filter_default_options_keeps_all_valid_rows(tmp_path):
    report = filter_manifest(_flagged_manifest(tmp_path), tmp_path / "out.jsonl",
                             FilterOptions())
    assert report.as_dict() == {"kept": 6, "invalid": 2, "duplicates": 1,
                                "dropped": {}, "annotated_no_bgm": 0}
    assert len(load_manifest(tmp_path / "out.jsonl", strict=True).samples) == 6


def test_filter_drops_flagged_rows_and_annotates(tmp_path):
    out = tmp_path / "out.jsonl"
    report = filter_manifest(
        _flagged_manifest(tmp_path), out,
        FilterOptions(drop_burned_subtitles=True, drop_bgm=True, annotate_no_bgm=True),
    )
    assert report.dropped == {"burned_subtitles": 1, "has_bgm": 2}
    assert report.kept == 3 and report.annotated_no_bgm == 2
    samples = load_manifest(out, strict=True).samples
    assert [s.source for s in samples] == ["pexels:0", "pexels:3", "pexels:5"]
    assert samples[1].audio_caption == f"footsteps on gravel {NO_BGM_MARKER}"
    assert samples[2].audio_caption == f"clip 5 {NO_BGM_MARKER}"
    assert samples[2].caption == "clip 5"  # video caption untouched
    # idempotent: re-annotating does not double the marker
    again = filter_manifest(out, tmp_path / "out2.jsonl", FilterOptions(annotate_no_bgm=True))
    assert again.annotated_no_bgm == 0


def test_filter_drop_unknown_and_music_only(tmp_path):
    report = filter_manifest(
        _flagged_manifest(tmp_path), None,
        FilterOptions(drop_music_only=True, drop_unknown=True),
    )
    # rows 0,1,2,3,5 lack music_only -> unknown; row 4 is music_only
    assert report.dropped == {"music_only": 1, "music_only_unknown": 5}
    assert report.kept == 0


def test_filter_relocates_relative_paths_and_refuses_in_place(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0)])
    out = tmp_path / "sub" / "out.jsonl"
    filter_manifest(src, out, FilterOptions())
    sample = load_manifest(out, strict=True).samples[0]
    assert sample.video_path == (tmp_path / "v0.mp4").resolve()
    with pytest.raises(ValueError, match="in place"):
        filter_manifest(src, src, FilterOptions())


def _load_check_script():
    spec = importlib.util.spec_from_file_location(
        "check_av_manifest_p0", ROOT / "scripts" / "check_av_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_av_manifest_cli_writes_filtered(tmp_path, monkeypatch):
    src = _write(tmp_path / "m.jsonl", [_row(0), _row(1, burned_subtitles=True)])
    out = tmp_path / "f.jsonl"
    monkeypatch.setattr(sys, "argv", ["x", "--manifest", str(src),
                                      "--drop-burned-subtitles", "--write-filtered", str(out)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = _load_check_script().main()
    assert rc == 0
    summary = json.loads(buf.getvalue())
    assert summary["filter"]["kept"] == 1 and summary["filter"]["written"] == str(out)
    assert len(load_manifest(out, strict=True).samples) == 1


# ---- P0-1 audio-text cache join + conditioning ---------------------------------


def _build_three_caches(tmp_path: Path, rows: list[dict], audio_texts: list[str]):
    samples = [{**r, "video": f"/media/{r['video']}", "audio": f"/media/{r['audio']}"}
               for r in rows]
    dirs = [tmp_path / n for n in ("av", "text", "audio_text")]
    for d in dirs:
        d.mkdir()

    def av_encode(sample, video_dest, audio_dest):
        save_latent_atomic(torch.randn(1, DIMS["video_dim"], 2, 3, 3), video_dest)
        save_latent_atomic(torch.randn(1, 6, DIMS["latent_dim"]), audio_dest)

    def text_encode(sample, dest):
        save_latent_atomic(torch.randn(8, TEXT_DIM), dest)
        return 5

    def audio_text_encode(sample, dest):
        save_latent_atomic(torch.full((8, TEXT_DIM), 7.0), dest)
        return 3

    run_av_encoding(plan_av_encoding(samples, dirs[0], model="vae+dac"), av_encode,
                    progress=lambda *_: None)
    run_text_encoding(plan_text_encoding(samples, dirs[1], model="umT5"), text_encode,
                      progress=lambda *_: None)
    run_text_encoding(
        plan_text_encoding([{"caption": t} for t in audio_texts], dirs[2], model="umT5"),
        audio_text_encode, progress=lambda *_: None,
    )
    return dirs


def test_audio_text_join_and_batch_keys(tmp_path):
    rows = [_row(0, audio_caption="birdsong"), _row(1), _row(2), _row(3)]
    manifest = _write(tmp_path / "m.jsonl", rows)
    texts = manifest_texts(manifest)
    assert texts[0] == ("clip 0", "birdsong") and texts[1] == ("clip 1", "clip 1")
    av, text, audio_text = _build_three_caches(tmp_path, rows, [t[1] for t in texts.values()])
    join = load_joint_latent_records(av, text, audio_text_dir=audio_text, texts=texts)
    assert len(join) == 4 and join.dropped == {}
    assert join.records[0]["audio_text"] == "birdsong"
    loader = build_joint_latent_dataloader(join, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert batch["audio_cond_text"].shape == (2, 8, TEXT_DIM)
    assert batch["audio_text_mask"].sum(dim=1).tolist() == [3, 3]
    assert batch["text_mask"].sum(dim=1).tolist() == [5, 5]


def test_audio_text_join_detects_stale_cache(tmp_path):
    rows = [_row(0, audio_caption="birdsong"), _row(1)]
    _write(tmp_path / "m.jsonl", rows)
    # audio cache encoded from an older audio caption for sample 0
    av, text, audio_text = _build_three_caches(tmp_path, rows, ["old ambience", "clip 1"])
    edited = _write(tmp_path / "m2.jsonl", rows)
    join = load_joint_latent_records(av, text, audio_text_dir=audio_text,
                                     texts=manifest_texts(edited))
    assert [r["index"] for r in join.records] == [1]
    assert join.dropped == {"audio_caption_mismatch": 1}
    # a manifest whose main caption drifted is caught too
    drifted = _write(tmp_path / "m3.jsonl", [_row(0, caption="new"), _row(1)])
    join = load_joint_latent_records(av, text, texts=manifest_texts(drifted))
    assert join.dropped == {"manifest_caption_mismatch": 1}


def test_audio_text_join_missing_rows(tmp_path):
    rows = [_row(0), _row(1)]
    av, text, audio_text = _build_three_caches(tmp_path, rows, ["clip 0"])
    join = load_joint_latent_records(av, text, audio_text_dir=audio_text)
    assert [r["index"] for r in join.records] == [0]
    assert join.dropped == {"missing_audio_text_row": 1}


def _trainer(cfg: dict | None = None) -> JointAVTrainer:
    audio = AudioDiT(**DIMS)
    build_cond_pooler(audio, TEXT_DIM)
    return JointAVTrainer(StubVideoBackbone(), audio,
                          {"phase": "bridge", "lr": 1e-3, **(cfg or {})})


def _batch(batch_size: int = 2, frames: int = 2) -> dict:
    lt = 8
    return {
        "video_tokens": torch.randn(batch_size, DIMS["video_dim"], frames, 3, 3),
        "audio_latent": torch.randn(batch_size, 6, DIMS["latent_dim"]),
        "video_cond": torch.randn(batch_size, lt, TEXT_DIM),
        "text_mask": torch.ones(batch_size, lt, dtype=torch.bool),
    }


def test_runner_pools_audio_cond_from_audio_text(tmp_path):
    trainer = _trainer()
    runner = JointAVRunner(trainer, [_batch()], RunnerConfig(out_dir=str(tmp_path)))
    batch = _batch()
    batch["audio_cond_text"] = torch.randn(2, 8, TEXT_DIM)
    batch["audio_text_mask"] = torch.arange(8)[None, :] < torch.tensor([[3], [8]])
    runner._add_cond(batch)
    expected = runner.pooler(masked_mean_pool(batch["audio_cond_text"],
                                              batch["audio_text_mask"]))
    assert torch.allclose(batch["cond"], expected)
    legacy = _batch()
    runner._add_cond(legacy)
    assert torch.allclose(
        legacy["cond"], runner.pooler(masked_mean_pool(legacy["video_cond"],
                                                       legacy["text_mask"])))


# ---- P0-2 multi-task training --------------------------------------------------


def test_task_mix_normalization():
    assert normalize_task_mix(None) is None
    flat = normalize_task_mix({"v2a": 3, "t2va": 1})
    assert flat["bridge"] == {"t2va": 0.25, "v2a": 0.75} == flat["full"]
    phased = normalize_task_mix({"bridge": {"v2a": 1.0}})
    assert phased == {"bridge": {"v2a": 1.0}, "full": {"t2va": 1.0}}
    for bad in ({}, {"t2v": 1}, {"v2a": -1}, {"v2a": 0}, {"v2a": True},
                {"bridge": {}}, {"v2a": float("inf")}):
        with pytest.raises(JointAVRunnerError):
            normalize_task_mix(bad)


def test_sample_task_is_stateless_and_follows_weights():
    mix = {"t2va": 0.2, "v2a": 0.8}
    rng_before = torch.get_rng_state()
    draws = [sample_task(mix, step, seed=3) for step in range(2000)]
    assert torch.equal(rng_before, torch.get_rng_state())  # global RNG untouched
    assert draws == [sample_task(mix, step, seed=3) for step in range(2000)]
    assert 0.75 < draws.count("v2a") / len(draws) < 0.85
    assert sample_task({"i2va": 1.0}, 5) == "i2va"


def test_t2va_default_is_bit_identical_to_explicit_task():
    torch.manual_seed(0)
    a = _trainer()
    torch.manual_seed(0)
    b = _trainer()
    batch = {**_batch(), "cond": torch.randn(2, DIMS["dim"])}
    torch.manual_seed(1)
    ma = a.train_step(dict(batch))
    torch.manual_seed(1)
    mb = b.train_step({**batch, "task": "t2va"})
    assert ma == mb and ma["task_id"] == 0.0


def test_v2a_trains_audio_only_with_clean_video():
    trainer = _trainer({"phase": "full"})
    seen = {}
    original = trainer.video.predict_velocity

    def spy(*args, **kw):
        seen["called"] = True
        return original(*args, **kw)

    trainer.video.predict_velocity = spy
    batch = _batch()
    batch["cond"] = trainer.audio.cond_pooler(
        masked_mean_pool(batch["video_cond"], batch["text_mask"])).detach()
    metrics = trainer.train_step({**batch, "task": "v2a"})
    assert "called" not in seen  # frozen backbone skipped
    assert metrics["video_loss"] == 0.0 and metrics["t_video_mean"] == 0.0
    assert metrics["loss"] == pytest.approx(metrics["audio_loss"])
    assert metrics["task_id"] == float(TASKS.index("v2a"))


def test_i2va_keeps_first_frame_clean_and_masks_its_loss():
    trainer = _trainer()
    captured = {}

    def fake_predict(tokens, t, cond):
        captured["tokens"] = tokens.detach().clone()
        return tokens * 0.0

    trainer.video.predict_velocity = fake_predict
    batch = _batch(frames=3)
    batch["cond"] = torch.zeros(2, DIMS["dim"])
    noise = torch.randn_like(batch["video_tokens"])
    metrics = trainer.train_step({**batch, "task": "i2va", "video_noise": noise})
    # zero prediction -> loss is the mean squared target over frames 1: only
    target = noise - batch["video_tokens"]
    assert metrics["video_loss"] == pytest.approx(float((target[:, :, 1:] ** 2).mean()),
                                                  rel=1e-5)
    assert captured["tokens"].shape == batch["video_tokens"].shape


def test_i2va_and_unknown_task_validation():
    trainer = _trainer()
    batch = _batch(frames=1)
    batch["cond"] = torch.zeros(2, DIMS["dim"])
    with pytest.raises(ValueError, match="F >= 2"):
        trainer.train_step({**batch, "task": "i2va"})
    with pytest.raises(ValueError, match="unknown M2 task"):
        trainer.train_step({**batch, "task": "t2v"})


def test_runner_task_mix_per_phase_logs_and_resumes(tmp_path):
    mix = {"bridge": {"v2a": 1.0}, "full": {"t2va": 0.5, "i2va": 0.5}}
    cfg = RunnerConfig(out_dir=str(tmp_path), max_steps=6, bridge_steps=3,
                       log_every=1, save_every=3, task_mix=mix, task_seed=7)
    summary = JointAVRunner(_trainer(), [_batch() for _ in range(3)], cfg).train()
    records = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in records if "task" in r]
    assert [r["task"] for r in steps[:3]] == ["v2a"] * 3
    assert all(r["task"] in {"t2va", "i2va"} for r in steps[3:])
    assert sum(summary["task_counts"].values()) == 6
    expected = [sample_task(mix["full"], s, 7) for s in range(3, 6)]
    assert [r["task"] for r in steps[3:]] == expected
    # resumed run replays the same task sequence
    cfg2 = RunnerConfig(out_dir=str(tmp_path), max_steps=6, bridge_steps=3, log_every=1,
                        save_every=3, task_mix=mix, task_seed=7,
                        resume=str(tmp_path / "ckpt_step_000003.pt"))
    summary2 = JointAVRunner(_trainer(), [_batch() for _ in range(3)], cfg2).train()
    assert summary2["resumed_from"] == 3
    assert summary2["task_counts"] == {t: expected.count(t) for t in sorted(set(expected))}


def test_runner_without_task_mix_runs_t2va_only(tmp_path):
    cfg = RunnerConfig(out_dir=str(tmp_path), max_steps=2, log_every=1, save_every=2)
    summary = JointAVRunner(_trainer(), [_batch()], cfg).train()
    assert summary["task_counts"] == {"t2va": 2}
