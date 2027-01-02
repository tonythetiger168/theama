# P0 #38 — Real A/V acceptance boundary

The five-second dry run exercises tensor contracts; its synthesized fixture WAVs
and frame counts are not real generation. The former Film real-mode path
created an untrained AudioDiT and the Avatar path used mock codecs/backbones.
Both are blocked rather than reporting false success. M1 Wan video-only
generation is unaffected. The registry audit is not proof of commercial rights.

Before enabling either real line, implement actual pinned local weight loads
and non-fixture conditioning/rendering, with a bounded run budget, no implicit
downloads, and a fresh output directory per job. Keep the two lines independently
verifiable. A successful dry run can never authorize a production route.

Collect the following in the private run bundle (do not commit credentials,
voice consent records, weights, private media, or generated artifacts):

- exact source commit, model/codec/checkpoint revisions and SHA-256 digests;
- reviewed model/data/voice provenance and scoped commercial rights records;
- GPU model/VRAM, seed, command, timestamps, duration, exit status, cost cap;
- actual Film and Avatar MP4s (not fixture), independent decoded frame count,
  dimensions/FPS, video/audio duration, stream metadata and content hashes;
- confirmation of actual trained audio and video/Avatar checkpoint loads;
- A/V sync, audible speech/content and per-line QA results against the requested
  prompt/voice with real output; for Avatar, lip-sync quality evidence;
- separate version-specific approval including any required blind quality gate.

Inspect original reports and artifacts before recording REAL_VIDEO, REAL_AUDIO
or REAL_AV. Missing/unverified evidence is NOT_RUN or FAIL, never REAL_AV.
Use CONTRACT_PASS solely for the dry run. Keep production routes off until
the real end-to-end evidence and rights review actually pass.

## Offline physical media gate

For each real Film/Avatar artifact, independently obtain the expected digest
from the private run record and use `python scripts/check_real_av_media.py
/path/to/output.mp4 --sha256 DIGEST --width 1280 --height 704 --fps 24`
with the actual approved target dimensions and cadence. It decodes video and
audio, checks hashes, frame count, duration, resolution and non-silence. Its
success status is **MEDIA_EVIDENCE_VALIDATED**, not REAL_AV or commercial
clearance. A synthetic clip can pass a physical check; real checkpoint loads,
GPU/provenance, rights and semantic sync/content approval remain mandatory.
