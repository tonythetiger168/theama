# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scripts/gen_eval_set.py (M1 eval-set generation resume gate).

The resume contract — only receipt-bound, probe-valid MP4s are skipped;
unverified media are preserved and blocked while independent cases may proceed — decides whether a crashed GPU run continues
where it stopped or silently ships broken MP4s into the VBench gate. A bug
here costs GPU hours, so it is covered on CPU with fake probe/mux/pipeline
hooks. No GPU, torch, ffmpeg, or real pipeline required.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "gen_eval_set", ROOT / "scripts" / "gen_eval_set.py"
)
ge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ge)

# ti2v-5b spec: fps=24, native_seconds=5 → expected_fps 24, min_seconds 4.5.
GOOD_INFO = {
    "video_codec": "h264",
    "fps": 24.0,
    "width": 1280,
    "height": 704,
    "video_frame_count": 121,
    "duration": 5.0,
    "video_duration": 5.0,
    "audio_duration": 5.0,
    "has_audio": True,
    "audio_codec": "aac",
}

ROWS = [
    {"id": "p01", "category": "nature", "prompt": "a calm lake at dawn"},
    {"id": "p02", "category": "urban", "prompt": "busy street timelapse"},
]


def _write_eval_set(path: Path) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS),
        encoding="utf-8",
    )


def _model_fixture(root: Path) -> Path:
    model = root / "model"
    model.mkdir(exist_ok=True)
    (model / "model_index.json").write_text("{}")
    (model / "weights.safetensors").write_bytes(b"weights")
    return model


def _run_main(monkeypatch, tmp_path, probe_map, extra_args=(), regen_map=None):
    """Run ge.main() with fake probe/mux/pipeline. probe_map: filename →
    info dict or Exception instance. regen_map: filename → info the fake
    mux leaves behind (default: a probe-valid file)."""
    regen_map = regen_map or {}
    calls = {"load": 0, "gen": [], "mux": [], "probe": []}
    generated_probes = {}

    def fake_probe(path, *, decode_frames):
        assert decode_frames is True
        name = Path(path).name
        calls["probe"].append(name)
        # Probe staged, copied and published media by immutable fixture bytes.
        # A missing path or an unrecognized copy must not look valid.
        data = Path(path).read_bytes()
        info = generated_probes[data] if data in generated_probes else probe_map[name]
        if isinstance(info, Exception):
            raise info
        return info

    def fake_mux(frames_dir, target, fps):
        target = Path(target)
        assert target.name == "media.mp4" and target.parent.parent.name == ".eval-stage"
        name = target.parent.name + ".mp4"
        calls["mux"].append(name)
        data = b"\x00fake:" + name.encode()
        target.write_bytes(data)
        generated_probes[data] = regen_map.get(name, dict(GOOD_INFO))

    t2v = types.ModuleType("theama.inference.t2v")

    def load_pipeline(model, offload=True, model_path=None):
        calls["load"] += 1
        return object(), None

    def generate_frames(pipe, spec, prompt, seed):
        calls["gen"].append(prompt)
        return ["frame"]

    def save_frames(frames, out_dir):
        pass

    t2v.load_pipeline = load_pipeline
    t2v.generate_frames = generate_frames
    t2v.save_frames = save_frames

    i2v = types.ModuleType("theama.inference.i2v")
    i2v.generate_frames_i2v = lambda *a, **k: pytest.fail("i2v path not expected")
    i2v.load_i2v_pipeline = lambda *a, **k: (object(), None)

    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)
    monkeypatch.setitem(sys.modules, "theama.inference.i2v", i2v)
    monkeypatch.setattr(ge, "probe_mp4", fake_probe)
    monkeypatch.setattr(ge, "mux_mp4", fake_mux)

    eval_set = tmp_path / "eval.jsonl"
    _write_eval_set(eval_set)
    out_dir = tmp_path / "out"
    argv = [
        "gen_eval_set.py", "--model", "ti2v-5b",
        "--eval-set", str(eval_set), "--out", str(out_dir),
        "--model-path", str(_model_fixture(tmp_path)),
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    code = ge.main()
    return code, calls, out_dir


def _touch(out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    p.write_bytes(b"\x00old")
    return p


# ---------------------------------------------------------------- pure fns


def test_probe_ok_accepts_valid():
    assert ge.probe_ok(dict(GOOD_INFO), fps=24.0, min_seconds=4.5) is True


def test_probe_ok_rejects_wrong_video_codec():
    for codec in ("hevc", "av1", "vp9"):
        info = {**GOOD_INFO, "video_codec": codec}
        assert ge.probe_ok(info, fps=24.0, min_seconds=4.5) is False


def test_probe_ok_fps_tolerance_boundary():
    # |fps - expected| must be strictly < 0.5
    assert ge.probe_ok({**GOOD_INFO, "fps": 24.49}, 24.0, 4.5) is True
    assert ge.probe_ok({**GOOD_INFO, "fps": 24.5}, 24.0, 4.5) is False
    assert ge.probe_ok({**GOOD_INFO, "fps": 23.51}, 24.0, 4.5) is True
    assert ge.probe_ok({**GOOD_INFO, "fps": 23.5}, 24.0, 4.5) is False


def test_probe_ok_duration_boundary_inclusive():
    assert ge.probe_ok({**GOOD_INFO, "duration": 4.5, "video_duration": 4.5, "audio_duration": 4.5}, 24.0, 4.5) is True
    assert ge.probe_ok({**GOOD_INFO, "duration": 4.49, "video_duration": 4.49, "audio_duration": 4.49}, 24.0, 4.5) is False


def test_probe_ok_requires_aac_audio():
    assert ge.probe_ok({**GOOD_INFO, "has_audio": False}, 24.0, 4.5) is False
    assert ge.probe_ok({**GOOD_INFO, "audio_codec": "mp3"}, 24.0, 4.5) is False


# ------------------------------------------------------------- resume gate


def _write_receipts(out_dir: Path) -> None:
    model = _model_fixture(out_dir.parent)
    snapshot = ge.model_snapshot_sha256(model)
    args = ge.argparse.Namespace(model="ti2v-5b", seed=42, model_path=str(model), no_offload=False)
    receipts = []
    for row in ROWS:
        target = out_dir / f"{row['id']}.mp4"
        receipts.append(dict(id=row["id"], media_sha256=ge.file_sha256(target),
                             request_sha256=ge.request_sha256(row, args, ge.MODELS[args.model], snapshot),
                             model_snapshot_sha256=snapshot,
                             audio_source="synthetic_silence", av_sync_verified=False))
    (out_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(rec) + "\n" for rec in receipts), encoding="utf-8")


def test_resume_skips_all_valid_without_loading_pipeline(monkeypatch, tmp_path, capsys):
    probe_map = {}
    out_pre = tmp_path / "out"
    for row in ROWS:
        _touch(out_pre, f"{row['id']}.mp4")
        probe_map[f"{row['id']}.mp4"] = dict(GOOD_INFO)
    _write_receipts(out_pre)
    manifest_before = (out_pre / "manifest.jsonl").read_bytes()
    code, calls, out_dir = _run_main(monkeypatch, tmp_path, probe_map)
    assert code == 0
    assert calls["load"] == 0 and calls["gen"] == [] and calls["mux"] == []
    assert (out_dir / "manifest.jsonl").read_bytes() == manifest_before
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary == {"model": "ti2v-5b", "total": 2, "ok": 2, "failed": [], "blocked": [],
                       "validation_scope": "media_format_only", "av_sync_verified": False}
    assert "[skip] p01" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [dict(GOOD_INFO, fps=12.0), RuntimeError("corrupt"),
                                 dict(GOOD_INFO, duration=8, audio_duration=8),
                                 dict(GOOD_INFO, width=640),
                                 dict(GOOD_INFO, duration=8, video_duration=8, audio_duration=8)])
def test_resume_preserves_unverified_media(monkeypatch, tmp_path, bad):
    out_pre = tmp_path / "out"
    for row in ROWS:
        _touch(out_pre, f"{row['id']}.mp4")
    _write_receipts(out_pre)
    before = {p.name: p.read_bytes() for p in out_pre.iterdir()}
    code, calls, out = _run_main(monkeypatch, tmp_path, {"p01.mp4": dict(GOOD_INFO), "p02.mp4": bad})
    assert code == 1
    assert calls["load"] == 0 and not calls["gen"] and not calls["mux"]
    assert {name: (out / name).read_bytes() for name in before} == before
    assert set(p.name for p in out.iterdir()) == set(before) | {"summary.json", ".eval-writer.lock"}
    # The lock inode must remain stable, and the process lock must be released.
    with ge.output_writer(out):
        assert (out / ".eval-writer.lock").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["blocked"] == summary["failed"] == ["p02"] and summary["ok"] == 1


def test_resume_rejects_missing_receipt(monkeypatch, tmp_path):
    out_pre = tmp_path / "out"
    _touch(out_pre, "p01.mp4")
    code, calls, out = _run_main(monkeypatch, tmp_path, {"p01.mp4": dict(GOOD_INFO)})
    assert code == 1 and calls["gen"] == [ROWS[1]["prompt"]]
    assert (out_pre / "p01.mp4").read_bytes() == b"\x00old"
    records = ge.load_eval_set(out / "manifest.jsonl")
    assert [r["id"] for r in records] == ["p02"]
    assert records[0]["media_sha256"] == ge.file_sha256(out / "p02.mp4")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["blocked"] == summary["failed"] == ["p01"] and summary["ok"] == 1


def test_generated_bad_media_stops_before_receipt(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="Generated output for p01 failed media validation"):
        _run_main(monkeypatch, tmp_path, {}, regen_map={"p01.mp4": dict(GOOD_INFO, duration=1.0)})
    out_dir = tmp_path / "out"
    assert (out_dir / ".eval-stage" / "p01" / "media.mp4").read_bytes() == b"\x00fake:p01.mp4"
    assert not (out_dir / ".eval-stage" / "p01" / "receipt.jsonl").exists()
    assert not (out_dir / "p01.mp4").exists()
    assert not (out_dir / "p02.mp4").exists()
    assert not (out_dir / "manifest.jsonl").exists()


def test_fresh_run_generates_every_row(monkeypatch, tmp_path):
    code, calls, out_dir = _run_main(monkeypatch, tmp_path, {})

    assert code == 0
    assert calls["load"] == 1
    assert calls["gen"] == [r["prompt"] for r in ROWS]
    assert calls["mux"] == ["p01.mp4", "p02.mp4"]
    receipts = ge.load_eval_set(out_dir / "manifest.jsonl")
    assert [r["id"] for r in receipts] == ["p01", "p02"]
    for record in receipts:
        case_id = record["id"]
        final = out_dir / f"{case_id}.mp4"
        stage = out_dir / ".eval-stage" / case_id / "media.mp4"
        assert record["media_sha256"] == ge.file_sha256(final) == ge.file_sha256(stage)
        assert final.stat().st_ino != stage.stat().st_ino
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total"] == 2 and summary["ok"] == 2


def test_limit_truncates_eval_set(monkeypatch, tmp_path):
    code, calls, out_dir = _run_main(
        monkeypatch, tmp_path, {}, extra_args=("--limit", "1")
    )

    assert code == 0
    assert calls["gen"] == [ROWS[0]["prompt"]]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total"] == 1 and summary["ok"] == 1


def test_i2v_model_aborts_with_clear_message(monkeypatch, tmp_path):
    eval_set = tmp_path / "eval.jsonl"
    _write_eval_set(eval_set)
    argv = [
        "gen_eval_set.py", "--model", "i2v-a14b",
        "--eval-set", str(eval_set), "--out", str(tmp_path / "out"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    i2v = types.ModuleType("theama.inference.i2v")
    i2v.load_i2v_pipeline = lambda *a, **k: (object(), None)
    i2v.generate_frames_i2v = lambda *a, **k: []
    t2v = types.ModuleType("theama.inference.t2v")
    t2v.load_pipeline = lambda *a, **k: pytest.fail("t2v path not expected")
    t2v.generate_frames = lambda *a, **k: []
    t2v.save_frames = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "theama.inference.i2v", i2v)
    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)

    with pytest.raises(SystemExit, match="TI2V"):
        ge.main()
