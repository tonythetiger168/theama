#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline physical media check for P0 #38; never certifies model/rights/QA.

Use on a private, immutable RunPod artifact after separately verifying the
checkpoint loads, GPU log, commercial rights and sync/content review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from array import array
from fractions import Fraction
from pathlib import Path


class EvidenceError(ValueError):
    pass


def _run(args: list[str], timeout: int = 90) -> bytes:
    result = subprocess.run(args, capture_output=True, check=False, timeout=timeout)
    if result.returncode:
        raise EvidenceError(f"{args[0]} returned {result.returncode}")
    return result.stdout


def validate_media(path: Path, *, sha256: str, width: int, height: int,
                   fps: float, seconds: float = 5.0) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise EvidenceError("expected SHA-256 is required")
    if not (0 < width <= 7680 and 0 < height <= 4320 and math.isfinite(fps)
            and 1 <= fps <= 120 and 4.9 <= seconds <= 5.1):
        raise EvidenceError("invalid expected five-second media specification")
    if not path.is_file() or path.is_symlink():
        raise EvidenceError("a local non-symlink MP4 is required")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise EvidenceError("media digest mismatch")
    data = json.loads(_run(["ffprobe", "-v", "error", "-show_streams",
                            "-show_format", "-of", "json", str(path)]))
    if "mp4" not in data.get("format", {}).get("format_name", "").split(","):
        raise EvidenceError("expected MP4 container")
    video = [s for s in data["streams"] if s["codec_type"] == "video"]
    audio = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if len(video) != 1 or len(audio) != 1:
        raise EvidenceError("expected one video and one audio stream")
    v, a = video[0], audio[0]
    if (v["width"], v["height"]) != (width, height):
        raise EvidenceError("video dimensions mismatch")
    measured_fps = float(Fraction(v["avg_frame_rate"]))
    if abs(measured_fps - fps) > 0.05:
        raise EvidenceError("video cadence mismatch")
    tolerance = max(0.10, 2 / fps)
    durations = [float(x.get("duration", "nan")) for x in (v, a)]
    if any(not math.isfinite(d) or abs(d - seconds) > tolerance for d in durations):
        raise EvidenceError("video/audio duration mismatch")
    if abs(durations[0] - durations[1]) > tolerance:
        raise EvidenceError("stream duration mismatch (not semantic lip-sync)")
    # Decode, not just inspect the MP4 header. Cap runtime and output size.
    decoded = json.loads(_run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                               "-count_frames", "-show_entries", "stream=nb_read_frames",
                               "-of", "json", str(path)]))
    count = int(decoded["streams"][0]["nb_read_frames"])
    if abs(count - round(seconds * fps)) > 2:
        raise EvidenceError("decoded frame count mismatch")
    _run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
          "-map", "0:v:0", "-an", "-f", "null", "-"])
    raw = _run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                "-t", "6", "-f", "s16le", "-"])
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if abs(len(samples) / 16000 - seconds) > tolerance:
        raise EvidenceError("decoded audio sample duration mismatch")
    # This rejects silent tracks, not random noise/fixtures or poor speech.
    rms = math.sqrt(sum(float(s) ** 2 for s in samples) / len(samples)) if samples else 0
    if rms < 20:
        raise EvidenceError("audio is silent or near-silent")
    return {"status": "MEDIA_EVIDENCE_VALIDATED", "production_eligible": False,
            "sha256": sha256, "width": width, "height": height,
            "fps": measured_fps, "decoded_frames": count,
            "video_seconds": durations[0], "audio_seconds": durations[1],
            "decoded_audio_seconds": len(samples) / 16000,
            "pending": ["checkpoint/GPU provenance", "voice/data/model rights",
                        "content and semantic A/V sync review", "release approval"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mp4", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--width", required=True, type=int)
    ap.add_argument("--height", required=True, type=int)
    ap.add_argument("--fps", required=True, type=float)
    args = ap.parse_args()
    try:
        print(json.dumps(validate_media(args.mp4, sha256=args.sha256, width=args.width,
                                        height=args.height, fps=args.fps), indent=2))
    except (EvidenceError, ValueError, OSError, KeyError, IndexError, TypeError,
            ZeroDivisionError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "FAIL", "production_eligible": False,
                          "error": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
