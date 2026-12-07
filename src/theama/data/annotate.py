# SPDX-License-Identifier: Apache-2.0
"""CPU heuristics that fill the P0-3 quality flags on an A/V manifest.

No model weights, no GPU: numpy signal analysis plus the existing ffmpeg
decoders (:mod:`theama.data.decode`). Fills ``audio_caption``, ``has_bgm``,
``music_only`` (audio side) and ``burned_subtitles`` (video side) with
per-field provenance. Precedence per field: human sidecar > value already in
the manifest > heuristic. Ambiguous heuristic scores stay null (unknown).

Calibration caveat (docs/status.md): thresholds are tuned on synthetic
signals and PIL-rendered frames only. Known blind spots: diegetic music
counts as BGM, static bottom-of-frame text counts as subtitles, non-tonal
music is missed. Hand-label ~50 real licensed clips into a sidecar and
re-tune before trusting these flags at scale.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from theama.data.dataset import load_manifest
from theama.data.decode import decode_audio, decode_video
from theama.data.manifest_filter import NO_BGM_MARKER

DETECTOR_VERSION = "heuristic-v1"

FIELDS = ("audio_caption", "has_bgm", "music_only", "burned_subtitles")

_AUDIO_FIELDS = ("audio_caption", "has_bgm", "music_only")

# ---- heuristic tuning constants (synthetic-signal calibrated) --------------------

_WINDOW_S = 0.25          # tonal analysis window (docs: pitch-class profile)
_HOP_S = 0.02             # envelope hop for modulation / event detection
_CHROMA_MIN_HZ = 55.0     # ignore rumble below the lowest piano note
_CHROMA_MAX_HZ = 4000.0   # above this, pitch-class mapping aliases
_TONAL_TOP3_SHARE = 0.55  # top-3 pitch classes must hold this energy share
_MOD_DEPTH = 0.5          # per-window envelope on/off depth that marks speech
_MOD_BAND_HZ = (2.0, 8.0) # speech envelope modulation band
_VOICE_BAND_HZ = (80.0, 3400.0)  # wide enough for low-pitch voices (~140 Hz f0)
_SPEECH_MOD_RATIO = 0.5   # 2-8 Hz band energy share of the detrended envelope
_SPEECH_VOICE_SHARE = 0.5
_EVENT_FACTOR = 4.0       # peak must exceed this multiple of the median envelope
_MUSIC_TRUE_FRAC = 0.6    # tonal-window fraction: above -> has_bgm True
_MUSIC_FALSE_FRAC = 0.25  # below -> has_bgm False; between -> unknown (None)
_SILENCE_RMS = 1e-3
_LOUD_THRESHOLDS = ((0.03, "Quiet"), (0.6, "Moderate"))  # upper bound -> word
_EDGE_THRESHOLD = 30.0    # grayscale gradient magnitude for "bright stroke edges"
_SUB_BOTTOM_START = 0.75  # bottom band: densest column quarter of the frame
_SUB_MID_START, _SUB_MID_END = 0.375, 0.625
_SUB_MIN_DENSITY = 0.005  # absolute edge density a subtitle frame must exceed
_SUB_RATIO = 2.5          # bottom band must beat the mid band by this factor
_SUB_TRUE_FRAC = 0.4      # share of frames with subtitles: above -> True
_SUB_FALSE_FRAC = 0.1     # below -> False; between -> unknown (None)
_MIN_FRAMES = 32          # spatial minimum for the subtitle heuristic


def load_thresholds(obj) -> dict:
    """Validate a calibrated-thresholds object (or JSON path).

    Accepted shape: ``{"audio": {"music_lo": f, "music_hi": f},
    "subtitles": {"lo": f, "hi": f}}`` — either section optional, either
    bound optional within a section. ``None``/missing file sections yield
    ``{}`` (detector defaults apply).
    """
    if obj is None:
        return {}
    if isinstance(obj, (str, Path)):
        with Path(obj).open("r", encoding="utf-8") as fh:
            obj = json.load(fh)
    if not isinstance(obj, dict):
        raise ValueError("thresholds must be a dict or a JSON path")

    spec = {"audio": ("music_lo", "music_hi"), "subtitles": ("lo", "hi")}
    out: dict = {}
    for section, value in obj.items():
        if section not in spec:
            raise ValueError(f"unknown thresholds section: {section!r}")
        if not isinstance(value, dict):
            raise ValueError(f"thresholds section {section!r} must be an object")
        bounds = {}
        for key, bound in value.items():
            if key not in spec[section]:
                raise ValueError(f"unknown {section!r} threshold: {key!r}")
            if not isinstance(bound, (int, float)) or isinstance(bound, bool) \
                    or not math.isfinite(bound) or not 0.0 <= bound <= 1.0:
                raise ValueError(f"{section}.{key} must be a number in [0, 1]")
            bounds[key] = float(bound)
        names = spec[section]
        if names[0] in bounds and names[1] in bounds and bounds[names[0]] >= bounds[names[1]]:
            raise ValueError(f"{section}: {names[0]} must be smaller than {names[1]}")
        out[section] = bounds
    return out


# ---- audio heuristics ------------------------------------------------------------


@dataclass
class AudioAnalysis:
    has_bgm: bool | None
    music_only: bool | None
    speech: bool
    event_rate: float
    silent: bool
    loudness: str
    rms: float
    music_fraction: float = 0.0
    speech_mod_ratio: float = 0.0
    voice_band_share: float = 0.0

    @property
    def music_score(self) -> float:
        """Raw tonal-window fraction; the quantity the lo/hi thresholds cut."""
        return self.music_fraction


def _chroma_top3_share(frame: np.ndarray, sr: int) -> float:
    """Share of spectral energy held by the top-3 pitch classes of one window."""
    spec = np.abs(np.fft.rfft(frame))
    freqs = np.fft.rfftfreq(frame.size, d=1.0 / sr)
    band = (freqs >= _CHROMA_MIN_HZ) & (freqs <= _CHROMA_MAX_HZ)
    if not band.any():
        return 0.0
    energy = spec[band] ** 2
    classes = np.round(12.0 * np.log2(freqs[band] / 440.0)).astype(np.int64) % 12
    chroma = np.bincount(classes, weights=energy, minlength=12)
    total = chroma.sum()
    if total <= 0:
        return 0.0
    return float(np.sort(chroma)[-3:].sum() / total)


def _envelope(x: np.ndarray, sr: int, hop: int) -> np.ndarray:
    n = x.size // hop
    if n == 0:
        return np.sqrt(np.mean(x ** 2))[None]
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))


def _band_share(mag_env: np.ndarray, sr_env: float, lo: float, hi: float) -> float:
    """Energy share of a frequency band in a detrended envelope/spectrum."""
    centered = mag_env - mag_env.mean()
    total = float(np.sum(centered ** 2))
    if total <= 0:
        return 0.0
    spec = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(mag_env.size, d=1.0 / sr_env)
    band = (freqs >= lo) & (freqs <= hi)
    return float(np.sum(spec[band] ** 2) / np.sum(spec ** 2))


def analyze_audio(waveform: np.ndarray, sr: int, thresholds: dict | None = None) -> AudioAnalysis:
    """Heuristic audio analysis: BGM / music-only / speech / sharp events.

    ``thresholds`` (from :func:`load_thresholds`) may override the music
    lo/hi cut on the tonal-window fraction; defaults are the
    synthetic-signal-calibrated constants above.
    """
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("audio waveform is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio waveform has non-finite samples")
    if arr.ndim == 2:
        x = arr.mean(axis=0)
    elif arr.ndim == 1:
        x = arr
    else:
        raise ValueError(f"audio must be (N,) or (C, N), got shape {arr.shape}")
    sr = int(sr)
    if sr < 1:
        raise ValueError(f"bad sample rate: {sr}")

    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms < _SILENCE_RMS:
        return AudioAnalysis(False, False, False, 0.0, True, "Quiet", rms)

    for bound, word in _LOUD_THRESHOLDS:
        if rms < bound:
            loudness = word
            break
    else:
        loudness = "Loud"

    # Speech: 2-8 Hz envelope modulation x voice-band energy (docs heuristic).
    env = _envelope(x, sr, max(1, int(sr * _HOP_S)))
    mod_ratio = _band_share(env, 1.0 / _HOP_S, *_MOD_BAND_HZ)
    full = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    voice = (freqs >= _VOICE_BAND_HZ[0]) & (freqs <= _VOICE_BAND_HZ[1])
    total = float(np.sum(full ** 2))
    voice_share = float(np.sum(full[voice] ** 2) / total) if total > 0 else 0.0
    speech = mod_ratio >= _SPEECH_MOD_RATIO and voice_share >= _SPEECH_VOICE_SHARE

    # Sharp events: envelope peaks clearly above the running floor.
    threshold = float(np.median(env)) * _EVENT_FACTOR
    above = env > threshold
    events = 0
    in_run = False
    for flag in above:
        if flag and not in_run:
            events += 1
        in_run = bool(flag)
    duration = x.size / sr
    event_rate = events / duration if duration > 0 else 0.0

    # Music: sustained tonal pitch-class profile in unmodulated active windows.
    win = int(sr * _WINDOW_S)
    hop = max(1, int(sr * _HOP_S))
    active = 0
    music_candidates = 0
    if win > 0:
        for start in range(0, x.size - win + 1, win):
            w = x[start : start + win]
            wrms = float(np.sqrt(np.mean(w ** 2)))
            if wrms < max(_SILENCE_RMS, 0.02 * rms):
                continue  # near-silent window: excluded, not counted against music
            active += 1
            tonal = _chroma_top3_share(w, sr) >= _TONAL_TOP3_SHARE
            sub = _envelope(w, sr, hop)
            depth = (sub.max() - sub.min()) / (sub.max() + sub.min() + 1e-12)
            if tonal and depth < _MOD_DEPTH:
                music_candidates += 1
    music_fraction = music_candidates / active if active else 0.0
    audio_th = (thresholds or {}).get("audio", {})
    music_lo = audio_th.get("music_lo", _MUSIC_FALSE_FRAC)
    music_hi = audio_th.get("music_hi", _MUSIC_TRUE_FRAC)
    if music_fraction >= music_hi:
        has_bgm: bool | None = True
    elif music_fraction <= music_lo:
        has_bgm = False
    else:
        has_bgm = None
    music_only = None if has_bgm is None else (has_bgm and not speech)

    return AudioAnalysis(has_bgm, music_only, speech, event_rate, False, loudness,
                         rms, music_fraction, mod_ratio, voice_share)


def audio_caption_from_analysis(a: AudioAnalysis) -> str:
    """Coarse English template caption for the soundtrack (heuristic-v1)."""
    if a.silent:
        return f"Near silence. {NO_BGM_MARKER}"
    if a.has_bgm is True:
        if a.speech:
            return f"{a.loudness} audio with speech and background music."
        return f"{a.loudness} music only, no speech."
    if a.has_bgm is None:
        tail = " with speech." if a.speech else "."
        return f"{a.loudness} mixed audio; tonal content unclear{tail}"
    if a.speech:
        return f"{a.loudness} audio with speech. {NO_BGM_MARKER}"
    if a.event_rate >= 0.5:
        return f"{a.loudness} audio with several sharp sound events. {NO_BGM_MARKER}"
    return f"{a.loudness} ambient noise. {NO_BGM_MARKER}"


# ---- subtitle heuristic ----------------------------------------------------------


@dataclass
class SubtitleAnalysis:
    burned_subtitles: bool | None
    subtitle_frame_fraction: float


def analyze_subtitles(frames: np.ndarray, thresholds: dict | None = None) -> SubtitleAnalysis:
    """Detect burned-in subtitles: bright stroke edges in the bottom band,
    clearly above the mid-frame band, in a sustained share of frames.

    ``thresholds["subtitles"]`` may override the lo/hi frame-fraction cut.
    """
    arr = np.asarray(frames)
    if arr.ndim == 4:
        if arr.shape[-1] not in (1, 3):
            raise ValueError(f"frames must be (N,H,W) or (N,H,W,3), got {arr.shape}")
        gray = arr[..., :3].mean(axis=-1)
    elif arr.ndim == 3:
        gray = arr
    else:
        raise ValueError(f"frames must be (N,H,W) or (N,H,W,3), got {arr.shape}")
    n, h, w = gray.shape
    if n < 1 or h < _MIN_FRAMES or w < _MIN_FRAMES:
        raise ValueError(f"frames too small for the subtitle heuristic: {gray.shape}")

    subtitled = 0
    for i in range(n):
        gx, gy = np.gradient(gray[i].astype(np.float64))
        strong = np.hypot(gx, gy) > _EDGE_THRESHOLD
        bottom = strong[int(h * _SUB_BOTTOM_START) :, :].mean()
        mid = strong[int(h * _SUB_MID_START) : int(h * _SUB_MID_END), :].mean()
        if bottom > _SUB_MIN_DENSITY and bottom > _SUB_RATIO * (mid + 1e-9):
            subtitled += 1
    frac = subtitled / n
    sub_th = (thresholds or {}).get("subtitles", {})
    sub_lo = sub_th.get("lo", _SUB_FALSE_FRAC)
    sub_hi = sub_th.get("hi", _SUB_TRUE_FRAC)
    if frac >= sub_hi:
        burned: bool | None = True
    elif frac <= sub_lo:
        burned = False
    else:
        burned = None
    return SubtitleAnalysis(burned, frac)


# ---- manifest annotation ---------------------------------------------------------


@dataclass
class AnnotationReport:
    rows: int = 0
    invalid: int = 0
    decode_errors: int = 0
    thresholds: dict = field(default_factory=dict)
    filled: dict = field(default_factory=lambda: {
        f: {"sidecar": 0, "manifest": 0, "heuristic": 0, "unknown": 0} for f in FIELDS
    })

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "invalid": self.invalid,
            "decode_errors": self.decode_errors,
            "thresholds": self.thresholds,
            "filled": self.filled,
        }


def load_sidecar(path: str | Path) -> dict:
    """Human-reviewed overrides from a jsonl file.

    Each entry is stored under the raw ``video`` string plus alias keys
    (basename and resolved absolute path) so callers can look rows up however
    they key them; every alias maps to the same entry object.
    """
    sidecar: dict = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            video = obj.get("video")
            if not isinstance(video, str) or not video.strip():
                raise ValueError(f"sidecar line {lineno}: missing 'video' key")
            entry = {}
            for name in FIELDS:
                if name not in obj:
                    continue
                value = obj[name]
                if name == "audio_caption":
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(
                            f"sidecar line {lineno}: audio_caption must be a non-empty string"
                        )
                    entry[name] = value.strip()
                elif not isinstance(value, bool):
                    raise ValueError(f"sidecar line {lineno}: {name} must be a JSON boolean")
                else:
                    entry[name] = value
            for key in {video.strip(), Path(video).name,
                        str(Path(video.strip()).resolve())}:
                sidecar[key] = entry
    return sidecar


def _sidecar_get(sidecar: dict, video_path: Path):
    """Look up a sidecar entry by absolute path, resolved path or basename."""
    for key in (str(video_path), str(video_path.resolve()), video_path.name):
        if key in sidecar:
            return sidecar[key]
    return None


def annotate_manifest(
    manifest_path: str | Path,
    out_path: str | Path,
    *,
    sidecar: dict | None = None,
    fields: tuple = FIELDS,
    thresholds=None,
    decode_audio_fn=decode_audio,
    decode_video_fn=decode_video,
    seconds: float = 5.0,
    sample_rate: int = 44100,
    fps: int = 24,
    progress=None,
) -> AnnotationReport:
    """Fill ``fields`` on every valid manifest row and write the result.

    Per field, precedence is sidecar > manifest > heuristic; a heuristic that
    comes back ambiguous (or a decode failure) leaves the field unknown
    (absent from the output row) and is counted in ``filled[field]`` and/or
    ``decode_errors``. ``thresholds`` (dict or JSON path, see
    :func:`load_thresholds`) overrides the heuristic lo/hi cuts; heuristic
    annotations made under calibrated thresholds carry ``calibrated: true``.
    """
    src, out = Path(manifest_path), Path(out_path)
    if src.resolve() == out.resolve():
        raise ValueError("refusing to annotate a manifest in place; choose a new out path")
    unknown = [f for f in fields if f not in FIELDS]
    if unknown:
        raise ValueError(f"unknown fields: {unknown}; expected a subset of {FIELDS}")
    calibrated = load_thresholds(thresholds)
    audio_calibrated = bool(calibrated.get("audio"))
    video_calibrated = bool(calibrated.get("subtitles"))

    def note(msg: str) -> None:
        if progress is not None:
            progress(msg)

    report_src = load_manifest(src)  # tolerant; license red lines rejected here
    report = AnnotationReport(rows=len(report_src.samples),
                              invalid=len(report_src.errors),
                              thresholds=calibrated)
    sidecar = sidecar or {}

    need_audio = any(f in fields for f in _AUDIO_FIELDS)
    need_video = "burned_subtitles" in fields

    out_rows: list[dict] = []
    for sample in report_src.samples:
        row = {
            "video": str(sample.video_path),
            "audio": str(sample.audio_path),
            "caption": sample.caption,
            "source": sample.source,
        }
        for name in FIELDS:
            value = getattr(sample, name)
            if value is not None:
                row[name] = value
        annotation: dict = {}

        human = _sidecar_get(sidecar, sample.video_path) or {}

        pending_audio = need_audio and any(
            f not in row and f not in human
            for f in fields if f in _AUDIO_FIELDS
        )
        analysis = None
        if pending_audio:
            try:
                wave = decode_audio_fn(sample.audio_path, sample_rate=sample_rate,
                                       seconds=seconds)
                analysis = analyze_audio(wave, sample_rate, calibrated or None)
            except Exception:
                report.decode_errors += 1
                note(f"audio decode failed: {sample.audio_path}")

        pending_video = need_video and "burned_subtitles" not in row \
            and "burned_subtitles" not in human
        sub_analysis = None
        if pending_video:
            try:
                frames = decode_video_fn(sample.video_path, fps=fps, seconds=seconds)
                sub_analysis = analyze_subtitles(frames, calibrated or None)
            except Exception:
                report.decode_errors += 1
                note(f"video decode failed: {sample.video_path}")

        for name in fields:
            if name in human:
                row[name] = human[name]
                annotation[name] = {"source": "sidecar"}
                report.filled[name]["sidecar"] += 1
            elif name in row:
                annotation[name] = {"source": "manifest"}
                report.filled[name]["manifest"] += 1
            elif name in _AUDIO_FIELDS:
                if analysis is None:
                    report.filled[name]["unknown"] += 1
                    continue
                if name == "audio_caption":
                    value = audio_caption_from_analysis(analysis)
                else:
                    value = getattr(analysis, name)
                if value is None:
                    report.filled[name]["unknown"] += 1
                    continue
                row[name] = value
                annotation[name] = {
                    "source": DETECTOR_VERSION,
                    "score": {
                        "music": round(analysis.music_fraction, 4),
                        "speech_mod": round(analysis.speech_mod_ratio, 4),
                        "voice": round(analysis.voice_band_share, 4),
                    },
                }
                if audio_calibrated:
                    annotation[name]["calibrated"] = True
                report.filled[name]["heuristic"] += 1
            else:  # burned_subtitles
                if sub_analysis is None:
                    report.filled[name]["unknown"] += 1
                    continue
                if sub_analysis.burned_subtitles is None:
                    report.filled[name]["unknown"] += 1
                    continue
                row[name] = sub_analysis.burned_subtitles
                annotation[name] = {
                    "source": DETECTOR_VERSION,
                    "score": {"text_frames": round(sub_analysis.subtitle_frame_fraction, 4)},
                }
                if video_calibrated:
                    annotation[name]["calibrated"] = True
                report.filled[name]["heuristic"] += 1

        row["annotation"] = annotation
        out_rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report
