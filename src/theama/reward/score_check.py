# SPDX-License-Identifier: Apache-2.0
"""P1a: preflight validation for ``scores.jsonl`` (CPU, no torch).

``scripts/score_eval_set.py`` writes one row per scored candidate:

  success: {prompt_id, prompt, video, reward, overall, dims}
  failure: {prompt_id, prompt, video, reward, error}

``scripts/make_pref_pairs.py`` can only pair success rows. Before this
module the entry point parsed the file with a bare comprehension, so a
single failure row raised KeyError at startup (build_pairs and
coverage_report both index ``prompt_id``/``overall`` directly), and a
NaN/Inf ``overall`` — which Python's json parser accepts literally —
silently corrupted margin filtering and candidate ordering.

The validator here classifies every row so callers drop unusable rows
*with reasons* — fail-closed with visibility, the same contract as
``data/pair_latent_check.py`` — or gate on them
(``scripts/check_scores.py``).

Drop reasons are checked root-cause first:

  1. ``score_failed`` — the row carries ``error`` (the scorer recorded a
     failure; rerun score_eval_set to retry it — resume drops error rows).
  2. ``missing_keys`` — success-row keys absent or of the wrong type
     (stale or hand-made file). ``overall`` must be a real number
     (bool is rejected even though bool is an int subclass).
  3. ``non_finite_score`` — ``overall`` is NaN or ±Inf (passes isinstance
     but poisons margin comparisons and summary means).
  4. ``reward_mismatch`` — only when the caller passes ``reward``: the row
     was scored by a different reward model. Rows with no ``reward`` key
     predate per-row tagging and count as the historical default
     "videoreward" (same rule as ``reward/score.load_successful_scores``).
     Mixing reward models makes cross-row margins meaningless, so the
     gate can enforce a single scorer; with ``reward=None`` the check is
     off and the ``rewards`` histogram only makes mixing visible.
  5. ``duplicate_video`` — two usable rows name the same ``video`` path.
     score_eval_set writes its output file atomically per run, but merging
     per-shard files from parallel GPU workers (plain ``cat``) produces
     exactly this, and build_pairs would then compare a video against
     itself whenever the duplicates carry different ``overall`` values
     (the ``worst is best`` guard is object identity, and margin
     filtering does not catch a >margin self-pair). Later row wins —
     the same rule as ``score.load_successful_scores`` — so the earlier
     row is displaced into ``dropped_rows`` and never reaches
     ``usable_rows``.

Pure: no imports beyond the stdlib and no file reads of its own —
scores rows only *reference* video paths (make_pref_pairs never opens
them; encode_pairs has its own retry budget for missing media), so
unlike the pair-latent validator there is no on-disk check.
"""

from __future__ import annotations

import json
import math

REQUIRED_KEYS = ("prompt_id", "prompt", "video", "overall")

DROP_REASONS = (
    "score_failed",
    "missing_keys",
    "non_finite_score",
    "reward_mismatch",
    "duplicate_video",
)

# Rows without a per-row ``reward`` tag predate tagging; treat them as the
# historical default (mirrors score.load_successful_scores).
DEFAULT_REWARD = "videoreward"


def classify_row(row, reward: str | None = None) -> tuple[str | None, str]:
    """Classify one scores row. Returns (reason, detail); None = usable."""
    if not isinstance(row, dict):
        return "missing_keys", "row is not a JSON object"
    if "error" in row:
        return "score_failed", str(row.get("error", ""))
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        return "missing_keys", "missing: " + ",".join(missing)
    for key in ("prompt_id", "video"):
        if not isinstance(row[key], str) or not row[key]:
            return "missing_keys", f"{key} is not a non-empty string"
    if not isinstance(row["prompt"], str):
        return "missing_keys", "prompt is not a string"
    overall = row["overall"]
    if isinstance(overall, bool) or not isinstance(overall, (int, float)):
        return "missing_keys", "overall is not a number"
    if not math.isfinite(overall):
        return "non_finite_score", f"overall={overall}"
    if reward is not None and row.get("reward", DEFAULT_REWARD) != reward:
        return "reward_mismatch", f"reward={row.get('reward', DEFAULT_REWARD)}"
    return None, ""


def validate_scores(text: str, reward: str | None = None) -> dict:
    """Validate the whole scores.jsonl text. Deterministic, pure, file-free.

    Returns a report: ``rows`` (non-blank lines), ``bad_json_lines``,
    ``usable`` count, ``usable_rows`` (success rows in file order — what
    make_pref_pairs consumes), ``dropped`` (every reason key, zero-filled),
    ``dropped_rows`` (line/prompt_id/video/reason/detail per rejected row),
    and ``rewards`` (histogram of the ``reward`` tag across parsed rows,
    sorted by tag — visibility into mixed-scorer files even when the
    ``reward`` filter is off).

    Duplicate ``video`` paths among otherwise-usable rows are resolved
    later-row-wins: the earlier row is displaced into ``dropped_rows``
    with reason ``duplicate_video`` (its ``line`` is the original line,
    so displaced entries can appear out of line order) and only the
    last occurrence reaches ``usable_rows``. Rows rejected for any
    other reason never participate in duplicate accounting.
    """
    usable_rows: list[dict] = []
    dropped_rows: list[dict] = []
    counts = dict.fromkeys(DROP_REASONS, 0)
    rewards: dict[str, int] = {}
    rows = 0
    bad_json_lines = 0
    # video path -> index into ``kept`` for usable rows, so a duplicate
    # displaces the earlier row (later row wins, mirroring
    # score.load_successful_scores).
    seen: dict[str, int] = {}
    kept: list[tuple[int, dict] | None] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad_json_lines += 1
            continue
        if isinstance(row, dict):
            tag = row.get("reward", DEFAULT_REWARD)
            if isinstance(tag, str):
                rewards[tag] = rewards.get(tag, 0) + 1
        reason, detail = classify_row(row, reward=reward)
        if reason is None:
            video = row["video"]
            if video in seen:
                prev_idx = seen[video]
                prev = kept[prev_idx]
                assert prev is not None
                counts["duplicate_video"] += 1
                dropped_rows.append(
                    {
                        "line": prev[0],
                        "prompt_id": prev[1].get("prompt_id"),
                        "video": video,
                        "reason": "duplicate_video",
                        "detail": f"displaced by later row on line {lineno}",
                    }
                )
                kept[prev_idx] = None
            seen[video] = len(kept)
            kept.append((lineno, row))
        else:
            counts[reason] += 1
            dropped_rows.append(
                {
                    "line": lineno,
                    "prompt_id": row.get("prompt_id")
                    if isinstance(row, dict)
                    else None,
                    "video": row.get("video") if isinstance(row, dict) else None,
                    "reason": reason,
                    "detail": detail,
                }
            )
    usable_rows = [entry[1] for entry in kept if entry is not None]
    return {
        "rows": rows,
        "usable": len(usable_rows),
        "usable_rows": usable_rows,
        "dropped": counts,
        "dropped_rows": dropped_rows,
        "bad_json_lines": bad_json_lines,
        "rewards": dict(sorted(rewards.items())),
    }


def summarize(report: dict) -> dict:
    """Compact summary for CLI output / logs (drops the bulky row lists)."""
    return {
        "rows": report["rows"],
        "usable": report["usable"],
        "dropped": report["dropped"],
        "bad_json_lines": report["bad_json_lines"],
        "rewards": report["rewards"],
    }
