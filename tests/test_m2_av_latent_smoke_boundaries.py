# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for theama.data.av_latent_smoke (M2 decode->encode smoke).

Complements test_m2_av_latent_smoke.py (happy paths) and the CLI-layer
smoke_decode_to_latents suite: this file pins the module-level edges —
pad_to_hop numeric quirks, latent_paths naming overflow, _check_latent exact
messages, AVLatentSmokeReport roll-up semantics, and run-level edges
(limit=0/-1, empty dataset, out-dir collisions, progress/row/sidecar byte
forms, encoder call counts). Every expectation below was measured against
the real module first (probe scripts), then pinned verbatim.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.av_latent_smoke import (  # noqa: E402
    MANIFEST_NAME,
    SUMMARY_NAME,
    AVLatentSmokeReport,
    _check_latent,
    latent_paths,
    pad_to_hop,
    run_decode_encode_smoke,
)
from theama.data.dataset import AVDataset  # noqa: E402
from theama.model.audio_codec import DAC_44K, MockAudioCodec, encode_stereo  # noqa: E402

ffmpeg = shutil.which("ffmpeg")
REQUIRES_FFMPEG = pytest.mark.skipif(
    ffmpeg is None or shutil.which("ffprobe") is None,
    reason="FFmpeg/ffprobe not installed; decode route requires it",
)

W, H, FPS = 48, 36, 8
SR = 8000

_PROJ = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0
_CODEC = MockAudioCodec(DAC_44K)


def _mock_video_encode(video: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = video.shape
    lat = torch.einsum("bcthw,cd->bdthw", video, _PROJ.to(video.dtype))
    return F.interpolate(lat, size=(t, h // 8, w // 8), mode="trilinear", align_corners=False)


def _mock_audio_encode(waveform: torch.Tensor) -> torch.Tensor:
    return encode_stereo(_CODEC, pad_to_hop(waveform, DAC_44K.hop_length))


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def _clip_with_audio(path: Path, color: str, duration: float = 1.0) -> None:
    _run([
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color={color}:s={W}x{H}:r={FPS}:d={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={SR}:d={duration}",
        "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-shortest", str(path),
    ])


def _three_sample_dataset(tmp_path: Path, caption: str = "合成測試 clip {i}") -> AVDataset:
    rows = []
    for i, color in enumerate(("red", "green", "blue")):
        clip = tmp_path / f"clip{i}.mp4"
        _clip_with_audio(clip, color)
        rows.append({
            "video": clip.name,
            "audio": clip.name,
            "caption": caption.format(i=i),
            "source": "synthetic-fixture",
        })
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return AVDataset(manifest, seconds=1, fps=FPS, sample_rate=SR, height=H, width=W)


# ---------------------------------------------------------------- pad_to_hop


def test_pad_to_hop_negative_hop_exact_message():
    with pytest.raises(ValueError) as exc:
        pad_to_hop(torch.randn(1, 2, 100), -3)
    assert str(exc.value) == "hop_length must be >= 1, got -3"


def test_pad_to_hop_hop_one_returns_same_object():
    wave = torch.randn(2, 999)
    out = pad_to_hop(wave, 1)
    assert out is wave  # 999 % 1 == 0 -> identity, no copy


def test_pad_to_hop_empty_waveform_returns_same_object():
    empty = torch.zeros(1, 2, 0)
    out = pad_to_hop(empty, 512)
    assert out is empty  # 0 % 512 == 0 -> identity even when empty
    assert out.shape == (1, 2, 0)


def test_pad_to_hop_hop_larger_than_samples_pads_up_with_zeros():
    wave = torch.randn(1, 2, 10)
    out = pad_to_hop(wave, 512)
    assert out.shape == (1, 2, 512)
    assert torch.equal(out[..., :10], wave)
    assert torch.count_nonzero(out[..., 10:]) == 0


def test_pad_to_hop_1d_waveform_pads_last_dim():
    wave = torch.randn(10)
    out = pad_to_hop(wave, 512)
    assert out.shape == (512,)
    assert torch.equal(out[:10], wave)


def test_pad_to_hop_4d_pads_only_last_dim():
    wave = torch.randn(1, 2, 3, 10)
    out = pad_to_hop(wave, 8)
    assert out.shape == (1, 2, 3, 16)


# -------------------------------------------------------------- latent_paths


def test_latent_paths_index_zero_canonical_names():
    video, audio = latent_paths("/tmp/out", 0)
    assert video.name == "sample0000_video.pt"
    assert audio.name == "sample0000_audio.pt"


def test_latent_paths_index_9999_stays_four_digits():
    video, audio = latent_paths("/tmp/out", 9999)
    assert video.name == "sample9999_video.pt"
    assert audio.name == "sample9999_audio.pt"


def test_latent_paths_index_10000_overflows_to_five_digits():
    video, _ = latent_paths("/tmp/out", 10000)
    assert video.name == "sample10000_video.pt"  # :04d pads but never truncates


def test_latent_paths_negative_index_sign_eats_a_digit():
    video, _ = latent_paths("/tmp/out", -1)
    assert video.name == "sample-001_video.pt"  # f"{-1:04d}" -> "-001" quirk


def test_latent_paths_str_and_path_out_dir_equivalent_and_video_first():
    v1, a1 = latent_paths(Path("/tmp/out"), 5)
    v2, a2 = latent_paths("/tmp/out", 5)
    assert str(v1) == str(v2) == "/tmp/out/sample0005_video.pt"
    assert str(a1) == str(a2) == "/tmp/out/sample0005_audio.pt"


# ------------------------------------------------------------ _check_latent


def test_check_latent_batch_mismatch_exact_message():
    with pytest.raises(ValueError) as exc:
        _check_latent("video", torch.zeros(1, 4, 8, 4, 6), 5, 2)
    assert str(exc.value) == "video encoder must return (2,...) with 5 dims, got (1, 4, 8, 4, 6)"


def test_check_latent_ndim_mismatch_exact_message():
    with pytest.raises(ValueError) as exc:
        _check_latent("video", torch.zeros(2, 4, 8, 4), 5, 2)
    assert str(exc.value) == "video encoder must return (2,...) with 5 dims, got (2, 4, 8, 4)"


def test_check_latent_non_tensor_reports_type_name():
    with pytest.raises(ValueError) as exc:
        _check_latent("audio", [1, 2, 3], 3, 1)
    assert str(exc.value) == "audio encoder must return (1,...) with 3 dims, got list"


def test_check_latent_inf_exact_message_with_em_dash():
    with pytest.raises(ValueError) as exc:
        _check_latent("audio", torch.full((1, 16, 8), float("inf")), 3, 1)
    assert str(exc.value) == "audio encoder returned non-finite values — refusing to cache"


def test_check_latent_nan_video_exact_message():
    with pytest.raises(ValueError) as exc:
        _check_latent("video", torch.full((1, 4, 8, 4, 6), float("nan")), 5, 1)
    assert str(exc.value) == "video encoder returned non-finite values — refusing to cache"


# ----------------------------------------------------- AVLatentSmokeReport


def test_report_empty_summary_exact_dict():
    assert AVLatentSmokeReport().summary() == {
        "encoded": 0,
        "skipped": 0,
        "batches": 0,
        "video_shapes": [],
        "audio_shapes": [],
    }


def test_report_summary_dedups_and_sorts_shapes():
    report = AVLatentSmokeReport()
    report.records.append({"video_shape": [1, 4, 8, 4, 6], "audio_shape": [1, 16, 128]})
    report.records.append({"video_shape": [1, 4, 8, 4, 6], "audio_shape": [1, 8, 128]})
    report.records.append({"video_shape": [1, 2, 8, 4, 6], "audio_shape": [1, 16, 128]})
    assert report.summary() == {
        "encoded": 3,
        "skipped": 0,
        "batches": 0,
        "video_shapes": [[1, 2, 8, 4, 6], [1, 4, 8, 4, 6]],
        "audio_shapes": [[1, 8, 128], [1, 16, 128]],
    }


def test_report_summary_is_json_serializable_with_stable_key_order():
    report = AVLatentSmokeReport()
    report.records.append({"video_shape": [1, 4, 8, 4, 6], "audio_shape": [1, 16, 128]})
    text = json.dumps(report.summary())
    assert list(json.loads(text).keys()) == [
        "encoded", "skipped", "batches", "video_shapes", "audio_shapes",
    ]


# ---------------------------------------------------------------- run edges


@REQUIRES_FFMPEG
def test_run_limit_zero_encodes_nothing_with_byte_exact_sidecar(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    out = tmp_path / "latents"
    summary = run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, out,
        limit=0, progress=lambda *_: None,
    )
    # limit is checked with `is not None`, so 0 caps to zero (unlike the
    # falsy-ignored --limit 0 quirks in the CLI scripts).
    assert summary == {
        "encoded": 0, "skipped": 0, "batches": 0,
        "video_shapes": [], "audio_shapes": [],
    }
    assert (out / MANIFEST_NAME).read_bytes() == b""
    assert (out / SUMMARY_NAME).read_bytes() == (
        b'{\n  "encoded": 0,\n  "skipped": 0,\n  "batches": 0,\n'
        b'  "video_shapes": [],\n  "audio_shapes": []\n}\n'
    )
    assert list(out.glob("*.pt")) == []


@REQUIRES_FFMPEG
def test_run_limit_negative_encodes_nothing(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    out = tmp_path / "latents"
    summary = run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, out,
        limit=-1, progress=lambda *_: None,
    )
    assert summary["encoded"] == 0
    assert summary["batches"] == 0
    assert (out / MANIFEST_NAME).read_bytes() == b""


@REQUIRES_FFMPEG
def test_run_empty_dataset_raises_loader_guard(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("")
    dataset = AVDataset(manifest, seconds=1, fps=FPS, sample_rate=SR, height=H, width=W)
    with pytest.raises(ValueError) as exc:
        run_decode_encode_smoke(
            dataset, _mock_video_encode, _mock_audio_encode, tmp_path / "latents",
            progress=lambda *_: None,
        )
    assert str(exc.value) == "cannot wrap an empty dataset"


@REQUIRES_FFMPEG
def test_run_out_dir_existing_file_raises_file_exists(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    with pytest.raises(FileExistsError) as exc:
        run_decode_encode_smoke(
            dataset, _mock_video_encode, _mock_audio_encode, blocker,
            progress=lambda *_: None,
        )
    assert exc.value.errno == 17
    assert str(exc.value) == f"[Errno 17] File exists: '{blocker}'"


@REQUIRES_FFMPEG
def test_run_progress_format_and_caption_truncated_at_40_chars(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path, caption="很長的說明文字" * 10 + " {i}")
    out = tmp_path / "latents"
    msgs: list[str] = []
    run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, out, progress=msgs.append,
    )
    prefix = "很長的說明文字" * 5 + "很長的說明"  # 5*7 + 5 = exactly 40 chars
    assert msgs[0] == f"[0] {prefix} video[1, 4, 8, 4, 6] audio[1, 16, 2048]"
    assert msgs[1] == f"[1] {prefix} video[1, 4, 8, 4, 6] audio[1, 16, 2048]"
    assert len(msgs) == 3


@REQUIRES_FFMPEG
def test_run_manifest_row_key_order_and_ascii_escaped_caption(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    out = tmp_path / "latents"
    run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, out,
        progress=lambda *_: None,
    )
    line = (out / MANIFEST_NAME).read_text().splitlines()[0]
    row = json.loads(line)
    assert list(row.keys()) == [
        "index", "caption", "source", "video_latent", "audio_latent",
        "video_shape", "audio_shape",
    ]
    assert "\\u5f88" not in line  # this caption is 合成測試 -> check its escape
    assert "\\u5408" in line  # 合 escaped: json.dumps default ensure_ascii=True
    assert row["video_latent"] == str(out / "sample0000_video.pt")
    assert row["audio_shape"] == [1, 16, DAC_44K.dit_token_dim]


@REQUIRES_FFMPEG
def test_run_populated_sidecar_byte_exact(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    out = tmp_path / "latents"
    run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, out,
        limit=2, progress=lambda *_: None,
    )
    text = (out / SUMMARY_NAME).read_text()
    assert text == (
        '{\n'
        '  "encoded": 2,\n'
        '  "skipped": 0,\n'
        '  "batches": 2,\n'
        '  "video_shapes": [\n'
        '    [\n'
        '      1,\n'
        '      4,\n'
        '      8,\n'
        '      4,\n'
        '      6\n'
        '    ]\n'
        '  ],\n'
        '  "audio_shapes": [\n'
        '    [\n'
        '      1,\n'
        '      16,\n'
        '      2048\n'
        '    ]\n'
        '  ]\n'
        '}\n'
    )


@REQUIRES_FFMPEG
def test_run_batch_size_over_dataset_single_batch_encoders_called_once(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    out = tmp_path / "latents"
    calls = {"video": 0, "audio": 0}

    def counting_video(x):
        calls["video"] += 1
        return _mock_video_encode(x)

    def counting_audio(x):
        calls["audio"] += 1
        return _mock_audio_encode(x)

    summary = run_decode_encode_smoke(
        dataset, counting_video, counting_audio, out,
        batch_size=5, progress=lambda *_: None,
    )
    assert summary == {
        "encoded": 3, "skipped": 0, "batches": 1,
        "video_shapes": [[1, 4, 8, 4, 6]], "audio_shapes": [[1, 16, 2048]],
    }
    assert calls == {"video": 1, "audio": 1}


@REQUIRES_FFMPEG
def test_run_audio_contract_violation_caches_nothing_and_leaves_empty_manifest(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)

    def bad_audio_encode(waveform):
        return torch.zeros(waveform.shape[0], 16)  # 2D, not (B,T_lat,D)

    out = tmp_path / "latents"
    with pytest.raises(ValueError) as exc:
        run_decode_encode_smoke(
            dataset, _mock_video_encode, bad_audio_encode, out,
            progress=lambda *_: None,
        )
    assert str(exc.value) == "audio encoder must return (1,...) with 3 dims, got (1, 16)"
    assert list(out.glob("*.pt")) == []  # saves happen only after BOTH checks pass
    assert (out / MANIFEST_NAME).read_bytes() == b""


@REQUIRES_FFMPEG
def test_run_both_encoders_bad_video_check_fires_first(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)

    def bad_video_encode(x):
        return torch.zeros(x.shape[0], 4)

    def bad_audio_encode(w):
        return torch.zeros(w.shape[0], 16)

    with pytest.raises(ValueError) as exc:
        run_decode_encode_smoke(
            dataset, bad_video_encode, bad_audio_encode, tmp_path / "latents",
            progress=lambda *_: None,
        )
    assert str(exc.value) == "video encoder must return (1,...) with 5 dims, got (1, 4)"


@REQUIRES_FFMPEG
def test_run_strict_mode_success_reports_zero_skipped(tmp_path: Path):
    dataset = _three_sample_dataset(tmp_path)
    summary = run_decode_encode_smoke(
        dataset, _mock_video_encode, _mock_audio_encode, tmp_path / "latents",
        skip_broken=False, progress=lambda *_: None,
    )
    # strict mode: loader.dataset is the raw AVDataset with no `skipped`
    # attribute, so the getattr fallback pins skipped to 0.
    assert summary["skipped"] == 0
    assert summary["encoded"] == 3
    assert summary["batches"] == 3
