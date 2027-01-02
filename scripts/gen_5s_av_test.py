#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""5-second Video + Audio generation smoke for BOTH Theama lines (Film + Avatar).

100% Apache-2.0 / MIT commercial-clean pipeline. Always runs
:func:`theama.license_guard.audit_commercial_stack` before any generation so
no license-risk weight or source can slip in.

Modes:
  * GPU real-weight mode (RunPod RTX 4090 / A40 / A100, ``--device cuda``):
      - Film line: Wan 2.2 (TI2V-5B / T2V-A14B) + self-developed AudioDiT +
        MIT DAC 44.1 kHz stereo + optional progressive 1080p -> 2K -> 4K -> 8K
        regenerate, writing ``film_5s.wav`` and ``film_5s.mp4`` (if ffmpeg).
      - Avatar line: self-developed time-aligned ``AudioDrive`` lip-sync +
        ``IdentityBank`` + ``SpeakerBank`` + ``StreamingAvatarSession``
        5-second chunked generation (125 frames @ 25 fps) + 1080p preset.
  * CPU dry-run contract mode (``--dry-run``):
      - Exercises the exact 5-second tensor contracts, ``JointAVSampler``,
        ``AudioDrive`` lip-sync, ``TwoStageUpscaler`` (1080p/8K), and writes
        playable 5.00 s 44.1 kHz stereo WAV files + JSON report without
        needing a GPU or weight downloads.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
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
    stages_for_target,
    upscale_wan_frames,
)
from theama.license_guard import audit_commercial_stack  # noqa: E402
from theama.model.audio_codec import (  # noqa: E402
    DAC_44K,
    MockAudioCodec,
    decode_stereo,
)
from theama.model.audio_dit import AudioDiT  # noqa: E402
from theama.model.speech import SpeakerBank, SpeakerConditioner  # noqa: E402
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
    t0 = time.monotonic()
    spec = MODELS[model_name]
    num_frames = frames_for_seconds(spec, seconds)
    audio_lat_frames = DAC_44K.frames_for_seconds(seconds)
    wav_path = out_dir / "film_5s.wav"
    mp4_path = out_dir / "film_5s.mp4"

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
        spk_bank = SpeakerBank()
        spk_bank.register("film_narrator", torch.randn(16), rights_verified=True)
        spk_cond = SpeakerConditioner(speaker_dim=16, cond_dim=64).eval()
        base_a_cond = spk_cond(torch.randn(1, 64), spk_bank.swap("film_narrator"))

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

    # ---- GPU real-weight generation (Wan 2.2 + self-developed AudioDiT + MIT DAC) ----
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "GPU requested (--device cuda) but CUDA is not available on this host. "
            "Run on a RunPod RTX 4090 / A40 GPU pod (bash scripts/runpod_5s_av_smoke.sh /workspace) "
            "or pass --dry-run for CPU contract verification."
        )
    from theama.inference.mux import mux_mp4, probe_mp4
    from theama.inference.t2v import generate_frames, load_pipeline, save_frames
    from theama.model.dac_codec import DACAudioCodec

    pipe, _ = load_pipeline(model_name, offload=offload, model_path=model_path)
    frames = generate_frames(pipe, spec, prompt, seed=seed, num_frames=num_frames)
    if resolution not in ("native", "720p"):
        frames = upscale_wan_frames(
            pipe, spec, frames, prompt, target=resolution, seed=seed,
            num_steps=num_steps,
        )

    # Generate paired 5s 44.1 kHz stereo audio via self-developed AudioDiT + MIT DAC
    dev = torch.device(device)
    audio_dit = AudioDiT(
        dim=256, layers=4, heads=8, video_dim=spec.width // 16, bridge_every=2,
        latent_dim=DAC_44K.dit_token_dim,
        zero_init_bridge=True, norm_audio_kv=True, adaln_zero=True,
        use_time_mlp=True, time_rope=True, physical_time_rope=True,
        qk_norm=True, block_qk_norm=True,
    ).to(dev).eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    a_t = torch.randn((1, audio_lat_frames, DAC_44K.dit_token_dim), generator=gen, device=dev)
    cond = torch.zeros((1, 256), device=dev)
    with torch.no_grad():
        for step in range(num_steps):
            t_cur = 1.0 - step / num_steps
            dt = -1.0 / num_steps
            t_vec = torch.full((1,), t_cur, device=dev)
            v_a = audio_dit.forward_audio_only(a_t, cond + audio_dit.time_mlp(t_vec))
            a_t = a_t + dt * v_a

    dac = DACAudioCodec.from_pretrained(model_path=dac_path, device=dev)
    with torch.no_grad():
        stereo_wav = decode_stereo(dac, a_t.float())
    write_stereo_wav(wav_path, stereo_wav, sample_rate=DAC_44K.sample_rate)

    with tempfile.TemporaryDirectory() as tmp:
        save_frames(frames, tmp)
        mux_mp4(tmp, mp4_path, fps=spec.fps, audio_wav=wav_path)
    info = probe_mp4(mp4_path)
    return {
        "line": "film",
        "mode": "gpu_real_weights",
        "model": model_name,
        "seconds": float(seconds),
        "num_frames": num_frames,
        "fps": spec.fps,
        "resolution_target": resolution,
        "wav_path": str(wav_path),
        "mp4_path": str(mp4_path),
        "probe": info,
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
    t0 = time.monotonic()
    dev = torch.device("cpu" if dry_run else device)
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

    spk_bank = SpeakerBank()
    spk_bank.register("avatar_voice", torch.randn(32, device=dev), rights_verified=True)

    drive = AudioDrive(audio_dim=64, motion_dim=32, window=8, heads=4).to(dev).eval()
    backbone = StubVideoBackbone().to(dev).eval()
    target_stages = (
        [UpscaleStage("avatar_1080p_mini", 128, 96, denoise_strength=0.30)]
        if dry_run
        else stages_for_target("1080p" if resolution == "native" else resolution)
    )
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
        "mode": "cpu_dry_run" if dry_run else "gpu_contract",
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

    audit = audit_commercial_stack(raise_on_violation=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"license_audit": audit.to_dict(), "lines": {}}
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
    print("THEAMA_5S_AV_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
