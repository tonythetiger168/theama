# SPDX-License-Identifier: Apache-2.0
"""Audio codec latent interface for M2 (DAC 44.1 kHz, MIT license).

This module pins the contract between the audio codec and the parallel audio
DiT *before* GPU wiring, so the trainer, the data pipeline and the mux all
agree on shapes and rates:

- Codec: Descript Audio Codec (DAC) 44.1 kHz model, MIT license
  (`descriptinc/descript-audio-codec`). Verified against upstream
  ``conf/base.yml``: encoder rates [2, 4, 8, 8] (hop 512), encoder dim 64
  doubling per stage -> 1024-dim continuous latents, 9 codebooks of 1024
  entries. Latent frame rate = 44100 / 512 = 86.1328125 Hz.
- DAC is a mono codec. Theama targets 44.1 kHz stereo, so stereo is carried
  as mid/side: two mono DAC encodes per clip (see ``stereo_to_mid_side``).
- The DiT consumes *continuous* (pre-quantization) latents of shape
  ``(B, T_lat, 2 * latent_dim)`` — mid and side channels concatenated on the
  feature axis. ``AudioDiT(latent_dim=...)`` must therefore be set to
  ``2 * DAC_44K.latent_dim`` (2048) or use a learned compressor (M2 wiring
  decision; ``configs/m2_joint_av.yaml`` records the codec name).

``theama.model.dac_codec.DACAudioCodec`` lazily wraps the official MIT DAC
package and weights; ``MockAudioCodec`` keeps this contract CPU-testable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import torch
import torch.nn as nn

ALLOWED_AUDIO_CODEC_LICENSES: frozenset[str] = frozenset({"MIT", "Apache-2.0"})

__all__ = [
    "ALLOWED_AUDIO_CODEC_LICENSES",
    "AudioCodecSpec",
    "AudioCodec",
    "AudioLatentStats",
    "AudioLatentCompressor",
    "DAC_44K",
    "CODEC_REGISTRY",
    "get_codec_spec",
    "MockAudioCodec",
    "compute_audio_latent_stats",
    "normalize_audio_latents",
    "denormalize_audio_latents",
    "encode_stereo",
    "decode_stereo",
    "stereo_to_mid_side",
    "mid_side_to_stereo",
]


@dataclass(frozen=True)
class AudioCodecSpec:
    """Immutable description of an audio codec's latent interface.

    Enforces :data:`ALLOWED_AUDIO_CODEC_LICENSES` (MIT / Apache-2.0 only) so
    community-license or non-commercial audio VAEs (e.g. Stable Audio Open)
    cannot enter the commercial audio route.
    """

    name: str
    repo_id: str  # Hugging Face repo id (weights downloaded user-side)
    license: str
    sample_rate: int  # waveform samples per second
    hop_length: int  # waveform samples per latent frame
    latent_dim: int  # continuous (pre-quantization) latent width, per mono channel
    n_codebooks: int  # RVQ codebooks (informational; DiT uses continuous latents)
    codebook_size: int
    stereo_layout: str  # "mid_side" — stereo carried as two mono encodes

    def __post_init__(self) -> None:
        if self.license not in ALLOWED_AUDIO_CODEC_LICENSES:
            raise ValueError(
                f"audio codec {self.name!r} has disallowed license {self.license!r}; "
                f"commercial route allows only {sorted(ALLOWED_AUDIO_CODEC_LICENSES)}"
            )

    @property
    def latent_frame_rate(self) -> float:
        """Latent frames per second."""
        return self.sample_rate / self.hop_length

    @property
    def dit_token_dim(self) -> int:
        """Feature width of one DiT audio token (mid + side concatenated)."""
        return 2 * self.latent_dim

    def frames_for_seconds(self, seconds: float) -> int:
        """Latent frames needed for ``seconds`` of audio, padding up to a full hop."""
        samples = seconds * self.sample_rate
        if samples != int(samples):
            raise ValueError(f"{seconds}s is not an integer number of samples")
        return math.ceil(int(samples) / self.hop_length)

    def seconds_for_frames(self, frames: int) -> float:
        """Seconds spanned by ``frames`` latent frames."""
        if frames < 0:
            raise ValueError("frames must be >= 0")
        return frames * self.hop_length / self.sample_rate


# Verified against descript-audio-codec conf/base.yml (MIT):
# sample_rate 44100, encoder_rates [2, 4, 8, 8] -> hop 512,
# encoder_dim 64 with 4 rate stages -> latent_dim 1024,
# n_codebooks 9, codebook_size 1024.
DAC_44K = AudioCodecSpec(
    name="dac_44k",
    repo_id="descript/dac_44khz",
    license="MIT",
    sample_rate=44100,
    hop_length=512,
    latent_dim=1024,
    n_codebooks=9,
    codebook_size=1024,
    stereo_layout="mid_side",
)

CODEC_REGISTRY: dict[str, AudioCodecSpec] = {spec.name: spec for spec in (DAC_44K,)}


def get_codec_spec(name: str) -> AudioCodecSpec:
    """Look up a codec spec by registry name."""
    try:
        return CODEC_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown audio codec {name!r}; registered: {sorted(CODEC_REGISTRY)}"
        ) from None


def stereo_to_mid_side(waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split stereo ``(B, 2, T)`` into mid/side mono signals (each ``(B, 1, T)``)."""
    if waveform.ndim != 3 or waveform.shape[1] != 2:
        raise ValueError(f"expected stereo waveform (B, 2, T), got {tuple(waveform.shape)}")
    left, right = waveform[:, 0:1, :], waveform[:, 1:2, :]
    return (left + right) * 0.5, (left - right) * 0.5


def mid_side_to_stereo(mid: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Reconstruct stereo ``(B, 2, T)`` from mid/side mono signals."""
    if mid.shape != side.shape:
        raise ValueError(f"mid/side shape mismatch: {tuple(mid.shape)} vs {tuple(side.shape)}")
    return torch.cat((mid + side, mid - side), dim=1)


class AudioCodec(Protocol):
    """Codec contract consumed by the M2 trainer and data pipeline.

    ``encode`` maps a mono waveform ``(B, 1, T)`` to continuous latents
    ``(B, T_lat, latent_dim)`` with ``T_lat = T // hop_length``; ``decode`` is
    the approximate inverse. Stereo is handled by the caller via mid/side.
    """

    spec: AudioCodecSpec

    def encode(self, waveform: torch.Tensor) -> torch.Tensor: ...

    def decode(self, latents: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class AudioLatentStats:
    """Per-channel mean/std for normalizing continuous DAC latents to unit scale.

    Continuous DAC pre-quantization latents have non-unit, channel-varying
    scales (and no KL regularization), whereas flow matching ``noise - x``
    expects ~zero-mean unit-variance data. Compute stats once over the
    training cache with :func:`compute_audio_latent_stats`, persist via
    :meth:`save_json` alongside the cache provenance, and apply on both
    encode and decode.
    """

    mean: torch.Tensor  # (D,) float32
    std: torch.Tensor   # (D,) float32, clamped >= eps
    eps: float = 1e-5
    codec_name: str = "dac_44k"

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or self.std.ndim != 1 or self.mean.shape != self.std.shape:
            raise ValueError(
                f"mean/std must be 1-D with matching width, got "
                f"{tuple(self.mean.shape)} vs {tuple(self.std.shape)}"
            )
        if not bool(torch.isfinite(self.mean).all()) or not bool(torch.isfinite(self.std).all()):
            raise ValueError("AudioLatentStats mean and std must be finite")
        if bool((self.std <= 0).any()):
            raise ValueError("AudioLatentStats std must be strictly positive")

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def to_dict(self) -> dict:
        return {
            "codec_name": self.codec_name,
            "dim": self.dim,
            "eps": float(self.eps),
            "mean": [float(v) for v in self.mean.detach().cpu().tolist()],
            "std": [float(v) for v in self.std.detach().cpu().tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AudioLatentStats":
        mean = torch.tensor(data["mean"], dtype=torch.float32)
        std = torch.tensor(data["std"], dtype=torch.float32)
        return cls(
            mean=mean,
            std=std,
            eps=float(data.get("eps", 1e-5)),
            codec_name=str(data.get("codec_name", "dac_44k")),
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2))
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "AudioLatentStats":
        return cls.from_dict(json.loads(Path(path).read_text()))


def compute_audio_latent_stats(
    latents: Iterable[torch.Tensor],
    *,
    eps: float = 1e-5,
    codec_name: str = "dac_44k",
) -> AudioLatentStats:
    """Compute exact per-channel mean/std over an iterable of ``(..., D)`` latents."""
    count = 0
    total: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    for tensor in latents:
        if tensor.ndim < 2:
            raise ValueError(f"expected at least 2-D latent tensor, got {tuple(tensor.shape)}")
        flat = tensor.detach().to(device="cpu", dtype=torch.float64).reshape(-1, tensor.shape[-1])
        if not bool(torch.isfinite(flat).all()):
            raise ValueError("non-finite values in audio latents while computing stats")
        if total is None:
            total = flat.sum(dim=0)
            total_sq = (flat * flat).sum(dim=0)
        else:
            if flat.shape[-1] != total.shape[0]:
                raise ValueError(
                    f"inconsistent audio latent width: {flat.shape[-1]} vs {total.shape[0]}"
                )
            total = total + flat.sum(dim=0)
            total_sq = total_sq + (flat * flat).sum(dim=0)
        count += flat.shape[0]
    if count == 0 or total is None or total_sq is None:
        raise ValueError("cannot compute audio latent stats over an empty sequence")
    mean = total / count
    var = (total_sq / count - mean * mean).clamp(min=0.0)
    std = var.sqrt().clamp(min=float(eps))
    return AudioLatentStats(
        mean=mean.to(dtype=torch.float32),
        std=std.to(dtype=torch.float32),
        eps=float(eps),
        codec_name=codec_name,
    )


def normalize_audio_latents(
    latents: torch.Tensor, stats: AudioLatentStats
) -> torch.Tensor:
    """Standardize ``(..., D)`` DAC latents using per-channel ``stats``."""
    if latents.shape[-1] != stats.dim:
        raise ValueError(
            f"audio latent width {latents.shape[-1]} != stats dim {stats.dim}"
        )
    mean = stats.mean.to(device=latents.device, dtype=torch.float32)
    std = stats.std.to(device=latents.device, dtype=torch.float32)
    return ((latents.float() - mean) / std).to(dtype=latents.dtype)


def denormalize_audio_latents(
    latents: torch.Tensor, stats: AudioLatentStats
) -> torch.Tensor:
    """Invert :func:`normalize_audio_latents` before DAC decoding."""
    if latents.shape[-1] != stats.dim:
        raise ValueError(
            f"audio latent width {latents.shape[-1]} != stats dim {stats.dim}"
        )
    mean = stats.mean.to(device=latents.device, dtype=torch.float32)
    std = stats.std.to(device=latents.device, dtype=torch.float32)
    return (latents.float() * std + mean).to(dtype=latents.dtype)


def encode_stereo(
    codec: AudioCodec,
    waveform: torch.Tensor,
    stats: AudioLatentStats | None = None,
) -> torch.Tensor:
    """Encode stereo ``(B,2,T)`` into DiT-ready mid+side ``(B,T_lat,2D)``.

    When ``stats`` is provided, applies per-channel standardization so the
    returned latents are ~zero-mean unit-variance for flow matching.
    """
    mid, side = stereo_to_mid_side(waveform)
    mid_latent = codec.encode(mid)
    side_latent = codec.encode(side)
    if mid_latent.shape != side_latent.shape:
        raise ValueError("mid/side codec latent shapes differ")
    latents = torch.cat((mid_latent, side_latent), dim=-1)
    if stats is not None:
        latents = normalize_audio_latents(latents, stats)
    return latents


def decode_stereo(
    codec: AudioCodec,
    latents: torch.Tensor,
    stats: AudioLatentStats | None = None,
) -> torch.Tensor:
    """Decode mid+side DiT tokens back to stereo ``(B,2,T)``."""
    if latents.ndim != 3 or latents.shape[-1] != codec.spec.dit_token_dim:
        raise ValueError(
            f"expected stereo latents (B,T_lat,{codec.spec.dit_token_dim}), "
            f"got {tuple(latents.shape)}"
        )
    if stats is not None:
        latents = denormalize_audio_latents(latents, stats)
    mid_latent, side_latent = latents.split(codec.spec.latent_dim, dim=-1)
    return mid_side_to_stereo(codec.decode(mid_latent), codec.decode(side_latent))


class MockAudioCodec:
    """Deterministic CPU codec honoring a spec's shapes, for tests and dry-runs.

    Encode average-pools each hop window and projects it into ``latent_dim``
    with a seeded fixed matrix; decode applies the transpose and repeats each
    frame across its hop window. Not a generative model — just a shape-true,
    reproducible stand-in so CPU tests never download weights.
    """

    def __init__(self, spec: AudioCodecSpec = DAC_44K, seed: int = 0):
        self.spec = spec
        gen = torch.Generator().manual_seed(seed)
        self._proj = torch.randn(1, spec.hop_length, spec.latent_dim, generator=gen)
        self._proj /= math.sqrt(spec.hop_length)

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError(
                f"expected mono waveform (B, 1, T), got {tuple(waveform.shape)}"
            )
        batch, _, samples = waveform.shape
        if samples % self.spec.hop_length != 0:
            raise ValueError(
                f"waveform length {samples} is not a multiple of hop {self.spec.hop_length}"
            )
        frames = samples // self.spec.hop_length
        windows = waveform.reshape(batch, frames, self.spec.hop_length)
        return torch.einsum("bfh,hd->bfd", windows, self._proj[0])

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 3 or latents.shape[-1] != self.spec.latent_dim:
            raise ValueError(
                f"expected latents (B, T_lat, {self.spec.latent_dim}), "
                f"got {tuple(latents.shape)}"
            )
        batch, frames, _ = latents.shape
        windows = torch.einsum("bfd,hd->bfh", latents, self._proj[0])
        return windows.reshape(batch, 1, frames * self.spec.hop_length)


class AudioLatentCompressor(nn.Module):
    """Clean-room Apache-2.0 1-D latent bottleneck over MIT DAC 44.1 kHz tokens.

    Compresses high-dimensional DAC stereo latents ``(B, T, 2048)`` at 86.13 Hz
    into a compact, unit-scale diffusion latent ``(B, T // stride, bottleneck_dim)``
    (e.g. 64 or 128 dims at 43.07 Hz when ``temporal_stride=2``). This gives a
    100% commercially clean (Apache-2.0 + MIT) alternative to community-license
    audio VAEs such as Stable Audio Open.
    """

    def __init__(
        self,
        in_dim: int = 2048,
        bottleneck_dim: int = 128,
        hidden_dim: int = 512,
        temporal_stride: int = 2,
    ):
        super().__init__()
        if temporal_stride not in {1, 2, 4}:
            raise ValueError(f"temporal_stride must be 1, 2, or 4, got {temporal_stride}")
        self.in_dim = int(in_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.temporal_stride = int(temporal_stride)

        enc_k = temporal_stride * 2 if temporal_stride > 1 else 3
        enc_pad = temporal_stride // 2 if temporal_stride > 1 else 1
        self.enc_conv = nn.Conv1d(
            self.in_dim, hidden_dim, kernel_size=enc_k, stride=temporal_stride, padding=enc_pad
        )
        self.enc_act = nn.SiLU()
        self.enc_proj = nn.Conv1d(hidden_dim, self.bottleneck_dim, kernel_size=1)
        self.bottleneck_norm = nn.LayerNorm(self.bottleneck_dim, elementwise_affine=False)

        self.dec_proj = nn.Conv1d(self.bottleneck_dim, hidden_dim, kernel_size=1)
        self.dec_act = nn.SiLU()
        if temporal_stride > 1:
            self.dec_conv = nn.ConvTranspose1d(
                hidden_dim, self.in_dim, kernel_size=enc_k, stride=temporal_stride, padding=enc_pad
            )
        else:
            self.dec_conv = nn.Conv1d(hidden_dim, self.in_dim, kernel_size=3, stride=1, padding=1)

    def encode(self, dac_latents: torch.Tensor) -> torch.Tensor:
        """Compress ``(B, T, in_dim)`` DAC latents to ``(B, T_out, bottleneck_dim)``."""
        if dac_latents.ndim != 3 or dac_latents.shape[-1] != self.in_dim:
            raise ValueError(
                f"expected (B, T, {self.in_dim}) DAC latents, got {tuple(dac_latents.shape)}"
            )
        h = self.enc_proj(self.enc_act(self.enc_conv(dac_latents.transpose(1, 2))))
        return self.bottleneck_norm(h.transpose(1, 2))

    def decode(self, z: torch.Tensor, *, target_length: int | None = None) -> torch.Tensor:
        """Reconstruct ``(B, T, in_dim)`` DAC latents from compressed ``(B, T_z, bottleneck_dim)``."""
        if z.ndim != 3 or z.shape[-1] != self.bottleneck_dim:
            raise ValueError(
                f"expected (B, T_z, {self.bottleneck_dim}) compressed latents, got {tuple(z.shape)}"
            )
        h = self.dec_conv(self.dec_act(self.dec_proj(z.transpose(1, 2)))).transpose(1, 2)
        if target_length is not None and h.shape[1] != target_length:
            if h.shape[1] > target_length:
                h = h[:, :target_length]
            else:
                pad = target_length - h.shape[1]
                h = torch.cat((h, h[:, -1:].expand(-1, pad, -1)), dim=1)
        return h

    def forward(self, dac_latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(reconstructed_dac_latents, compressed_z)``."""
        z = self.encode(dac_latents)
        recon = self.decode(z, target_length=dac_latents.shape[1])
        return recon, z
