#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""5-second Film/Avatar tensor-contract smoke (not production A/V acceptance).

The existing real-mode Film audio has no trained checkpoint or cross-modal
conditioning, and the Avatar route uses mock components. Until real inference
and provenance are wired, non-dry-run is deliberately NOT_RUN, before any
weight download or GPU allocation. Dry runs produce fixture WAVs only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.avatar.audio_drive import AudioDrive  # noqa: E402
from theama.avatar.identity import IdentityBank, IdentityEncoder  # noqa: E402
from theama.avatar.streaming import StreamConfig, StreamingAvatarSession  # noqa: E402
from theama.inference.config import MODELS, frames_for_seconds  # noqa: E402
from theama.inference.joint_av_sampler import (  # noqa: E402
    JointAVSampler,
    JointAVSamplerConfig,
)
from theama.inference.upscale_4k import (  # noqa: E402
    TwoStageUpscaler,
    UpscaleStage,
)
from theama.license_guard import audit_commercial_stack  # noqa: E402
from theama.model.audio_codec import (  # noqa: E402
    DAC_44K,
    MockAudioCodec,
    decode_stereo,
)
from theama.model.audio_dit import AudioDiT  # noqa: E402
from theama.model.speech import SpeakerConditioner  # noqa: E402
from theama.train.joint_av_runner import StubVideoBackbone  # noqa: E402


def write_stereo_wav(path: Path, stereo: torch.Tensor, sample_rate: int = 44100) -> Path:
    """Write ``(2, T)`` or ``(1, 2, T)`` float tensor in [-1, 1] as 16-bit PCM WAV."""
    wav = stereo.detach().cpu().float()
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim != 2 or wav.shape[0] != 2:
        raise ValueError(f"expected stereo (2, T), got {tuple(wav.shape)}")
    peak = float(wav.abs().max())
    if peak > 1.0:
        wav = wav / peak
    pcm = (wav.clamp(-1.0, 1.0).transpose(0, 1).numpy() * 32767.0).round().astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return path


def run_film_line(
    out_dir: Path,
    *,
    prompt: str,
    model_name: str,
    seconds: float,
    resolution: str,
    device: str,
    seed: int,
    dry_run: bool,
    model_path: str | None = None,
    dac_path: str | None = None,
    num_steps: int = 8,
    offload: bool = True,
) -> dict:
    """Generate a 5-second Film Video + 44.1 kHz Stereo Audio clip."""
    if not dry_run:
        raise RuntimeError("NOT_RUN: real Film A/V checkpoint and conditioning are not wired")
    t0 = time.monotonic()
    spec = MODELS[model_name]
    num_frames = frames_for_seconds(spec, seconds)
    audio_lat_frames = DAC_44K.frames_for_seconds(seconds)
    wav_path = out_dir / "film_5s.wav"

    if dry_run:
        torch.manual_seed(seed)
        # Compact CPU contract exercising the full upgraded self-developed AudioDiT
        # + JointAVSampler + SpeakerConditioner + progressive upscaler + DAC decode.
        lat_f = (num_frames - 1) // 4 + 1
        audio_dit = AudioDiT(
            dim=64, layers=2, heads=4, video_dim=4, bridge_every=1,
            latent_dim=DAC_44K.dit_token_dim,
            zero_init_bridge=True, norm_audio_kv=True, adaln_zero=True,
            use_time_mlp=True, text_dim=32, bridge_inner_dim=32,
            time_rope=True, physical_time_rope=True, qk_norm=True, block_qk_norm=True,
        ).eval()
        # Random fixture embedding is not a registered or cleared voice.
        spk_cond = SpeakerConditioner(speaker_dim=16, cond_dim=64).eval()
        base_a_cond = spk_cond(torch.randn(1, 64), torch.randn(16))

        sampler = JointAVSampler(
            StubVideoBackbone(),
            audio_dit,
            JointAVSamplerConfig(
                num_steps=2,
                video_guidance_scale=3.0,
                audio_guidance_scale=4.0,
                bridge_location="latent_pre_backbone",
                i2va_expand_timesteps=False,
            ),
        )
        v_lat, a_lat = sampler.sample(
            video_shape=(1, 4, lat_f, 4, 6),
            audio_shape=(1, audio_lat_frames, DAC_44K.dit_token_dim),
            video_cond=torch.randn(1, 6, 32),
            audio_cond=base_a_cond,
            audio_text_tokens=torch.randn(1, 6, 32),
            audio_text_mask=torch.ones(1, 6),
            task="t2va",
            generator=torch.Generator().manual_seed(seed),
        )
        if resolution not in ("native", "720p"):
            stages = [
                UpscaleStage("dry_1080p", 128, 96, denoise_strength=0.30, tiled=False),
            ]
            v_lat, a_lat = TwoStageUpscaler(StubVideoBackbone(), stages=stages).upscale_av(
                v_lat, a_lat, torch.randn(1, 6, 32),
                num_steps=2, guidance_scale=1.0, spatial_stride=16,
                generator=torch.Generator().manual_seed(seed),
            )
        codec = MockAudioCodec(DAC_44K, seed=seed)
        stereo_wav = decode_stereo(codec, a_lat)
        write_stereo_wav(wav_path, stereo_wav, sample_rate=DAC_44K.sample_rate)
        return {
            "line": "film",
            "mode": "cpu_dry_run",
            "acceptance": "CONTRACT_PASS",
            "fixture": True,
            "production_eligible": False,
            "model": model_name,
            "seconds": float(seconds),
            "num_frames": num_frames,
            "fps": spec.fps,
            "resolution_target": resolution,
            "video_latent_shape": list(v_lat.shape),
            "audio_latent_shape": list(a_lat.shape),
            "audio_samples": int(stereo_wav.shape[-1]),
            "audio_duration_sec": round(stereo_wav.shape[-1] / DAC_44K.sample_rate, 3),
            "wav_path": str(wav_path),
            "mp4_path": None,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }


def run_avatar_line(
    out_dir: Path,
    *,
    seconds: float,
    resolution: str,
    device: str,
    seed: int,
    dry_run: bool,
) -> dict:
    """Run a 5-second Avatar speech-driven chunked lip-sync + 1080p test."""
    if not dry_run:
        raise RuntimeError("NOT_RUN: real Avatar backbone, codec and renderer are not wired")
    t0 = time.monotonic()
    dev = torch.device("cpu")
    torch.manual_seed(seed)

    cfg = StreamConfig.preset_1080p() if resolution != "720p" else StreamConfig()
    total_frames = int(round(seconds * cfg.fps))
    n_chunks = max(1, (total_frames + cfg.chunk_frames - 1) // cfg.chunk_frames)
    audio_lat_frames = DAC_44K.frames_for_seconds(seconds)

    id_bank = IdentityBank()
    id_enc = IdentityEncoder(dim=64).to(dev).eval()
    with torch.no_grad():
        id_emb = id_enc(torch.randn(1, 512, device=dev))
    id_bank.register("avatar_host", id_emb)

    drive = AudioDrive(audio_dim=64, motion_dim=32, window=8, heads=4).to(dev).eval()
    backbone = StubVideoBackbone().to(dev).eval()
    target_stages = [UpscaleStage("avatar_1080p_mini", 128, 96, denoise_strength=0.30)]
    session = StreamingAvatarSession(
        backbone, id_bank, config=cfg, upscaler=TwoStageUpscaler(backbone, stages=target_stages)
    )

    audio_tokens = torch.randn(1, audio_lat_frames, 64, device=dev)
    with torch.no_grad():
        motion_cond = drive(audio_tokens, n_video_frames=total_frames)
        # Process 5 seconds in streaming chunks (e.g. 25 chunks x 5 frames = 125f @ 25fps)
        emitted_frames = 0
        for idx in range(n_chunks):
            chunk_n = min(cfg.chunk_frames, total_frames - emitted_frames)
            chunk_lat = torch.randn(1, 4, chunk_n, 4, 6, device=dev)
            if dry_run:
                _ = session.upscale_chunk(
                    chunk_lat,
                    motion_cond[:, emitted_frames : emitted_frames + chunk_n],
                    num_steps=1,
                    guidance_scale=1.0,
                    spatial_stride=16,
                    generator=torch.Generator(device=dev).manual_seed(seed + idx),
                )
            emitted_frames += chunk_n

    # Emit paired 5.00 s 44.1 kHz stereo reference speech-band WAV
    codec = MockAudioCodec(DAC_44K, seed=seed + 1)
    a_lat = torch.randn(1, audio_lat_frames, DAC_44K.dit_token_dim) * 0.1
    stereo_wav = decode_stereo(codec, a_lat)
    wav_path = out_dir / "avatar_5s.wav"
    write_stereo_wav(wav_path, stereo_wav, sample_rate=DAC_44K.sample_rate)

    return {
        "line": "avatar",
        "mode": "cpu_dry_run",
        "acceptance": "CONTRACT_PASS",
        "fixture": True,
        "production_eligible": False,
        "seconds": float(seconds),
        "fps": cfg.fps,
        "total_frames": emitted_frames,
        "chunks": n_chunks,
        "motion_cond_shape": list(motion_cond.shape),
        "output_target": (
            f"{cfg.output_width}x{cfg.output_height}" if cfg.output_width else f"{cfg.width}x{cfg.height}"
        ),
        "audio_duration_sec": round(stereo_wav.shape[-1] / DAC_44K.sample_rate, 3),
        "wav_path": str(wav_path),
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a 5s Video + Audio test on Film and/or Avatar lines.")
    ap.add_argument("--line", default="both", choices=("film", "avatar", "both"))
    ap.add_argument("--prompt", default="A lantern-lit Taipei night market in gentle rain, crisp footsteps and lively street chatter")
    ap.add_argument("--model", default="ti2v-5b", choices=sorted(MODELS))
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--resolution", default="1080p", choices=("native", "720p", "1080p", "2k", "4k", "8k"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="av_5s_out")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--dac-path", default=None)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="CPU contract smoke without GPU/weights")
    args = ap.parse_args(argv)

    if not args.dry_run:
        print("NOT_RUN: real Film/Avatar A/V acceptance is blocked; no GPU work was started.",
              file=sys.stderr)
        return 2

    audit = audit_commercial_stack(raise_on_violation=True)
    out_dir = Path(args.out)
    # Never overwrite or mix older reports/artifacts with a new run.
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        print("FAIL: output directory must be new or empty", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "acceptance": "CONTRACT_PASS", "production_eligible": False,
        "license_audit_scope": "registry declarations only",
        "license_audit": audit.to_dict(), "lines": {},
    }
    if args.line in ("film", "both"):
        report["lines"]["film"] = run_film_line(
            out_dir,
            prompt=args.prompt,
            model_name=args.model,
            seconds=args.seconds,
            resolution=args.resolution,
            device=args.device,
            seed=args.seed,
            dry_run=args.dry_run,
            model_path=args.model_path,
            dac_path=args.dac_path,
            num_steps=args.steps,
            offload=not args.no_offload,
        )
    if args.line in ("avatar", "both"):
        report["lines"]["avatar"] = run_avatar_line(
            out_dir,
            seconds=args.seconds,
            resolution=args.resolution,
            device=args.device,
            seed=args.seed,
            dry_run=args.dry_run,
        )

    report_path = out_dir / "av_5s_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("THEAMA_5S_AV_CONTRACT_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
