# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for ``theama.data.manifest_filter`` (P0-3 filtered writer).

``tests/test_m2_seedance_p0.py`` covers the happy paths (default keep-all,
drop+annotate, drop-unknown+music-only, relocate/refuse-in-place) and
``tests/test_m2_down_weight.py`` covers the down-weight happy-path chain.
This file pins the boundaries left unpinned on main, all CPU-only, no GPU,
no network, no real weights (paradigm mirrors
``tests/test_p1b_manifest_stats_boundaries.py``):

  * drop precedence: a row matching several enabled flags is counted under
    the first flag in ``FLAG_ORDER`` only;
  * ``drop_unknown`` reason keys follow the same flag order, and an explicit
    ``false`` flag value counts as known (kept), not unknown;
  * ``annotate_no_bgm`` skips unannotated (``None``) and ``true`` rows
    entirely — no ``audio_caption`` key is fabricated for them — and is
    idempotent for already-marked captions in a single pass;
  * an empty (or all-invalid) manifest still writes an empty out file;
  * known flag values propagate to output rows verbatim while unknown flags
    are omitted; a fully unannotated row carries no flag keys at all;
  * down-weight re-stamps a flagged row even when it already carries a
    weight from an earlier pass, leaves unflagged rows unstamped, keeps
    ``report.dropped`` empty, and shapes ``as_dict()`` exactly;
  * a dry run (``out_path=None``) counts drops without writing anything.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.manifest_filter import (  # noqa: E402
    NO_BGM_MARKER,
    FilterOptions,
    filter_manifest,
)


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


def _raw_rows(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_drop_precedence_first_flag_in_order_wins(tmp_path):
    # Row matches all three enabled flags; counted under burned_subtitles only.
    src = _write(tmp_path / "m.jsonl", [
        _row(0, burned_subtitles=True, has_bgm=True, music_only=True),
    ])
    report = filter_manifest(src, None, FilterOptions(
        drop_burned_subtitles=True, drop_bgm=True, drop_music_only=True))
    assert report.dropped == {"burned_subtitles": 1}
    assert report.kept == 0


def test_drop_unknown_reason_keys_follow_flag_order(tmp_path):
    src = _write(tmp_path / "m.jsonl", [
        _row(0),                                            # all flags None
        _row(1, burned_subtitles=False),                    # bgm/music_only None
        _row(2, burned_subtitles=False, has_bgm=False),     # music_only None
    ])
    report = filter_manifest(src, None, FilterOptions(
        drop_burned_subtitles=True, drop_bgm=True, drop_music_only=True,
        drop_unknown=True))
    assert report.dropped == {
        "burned_subtitles_unknown": 1,
        "has_bgm_unknown": 1,
        "music_only_unknown": 1,
    }
    assert report.kept == 0


def test_drop_unknown_keeps_explicit_false(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0, has_bgm=False)])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions(drop_bgm=True, drop_unknown=True))
    assert report.dropped == {} and report.kept == 1
    assert _raw_rows(out)[0]["has_bgm"] is False


def test_annotate_no_bgm_skips_unannotated_and_true_rows(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0), _row(1, has_bgm=True)])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions(annotate_no_bgm=True))
    assert report.annotated_no_bgm == 0
    rows = _raw_rows(out)
    # No audio_caption key is fabricated for None / True rows.
    assert "audio_caption" not in rows[0]
    assert "audio_caption" not in rows[1]


def test_annotate_no_bgm_already_marked_is_idempotent(tmp_path):
    src = _write(tmp_path / "m.jsonl", [
        _row(0, has_bgm=False, audio_caption=f"wind {NO_BGM_MARKER}"),
    ])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions(annotate_no_bgm=True))
    assert report.annotated_no_bgm == 0
    assert _raw_rows(out)[0]["audio_caption"] == f"wind {NO_BGM_MARKER}"


def test_empty_manifest_writes_empty_out_file(tmp_path):
    src = _write(tmp_path / "m.jsonl", [])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions(drop_bgm=True))
    assert report.as_dict() == {"kept": 0, "invalid": 0, "duplicates": 0,
                                "dropped": {}, "annotated_no_bgm": 0}
    assert out.exists() and out.read_text(encoding="utf-8") == ""


def test_all_invalid_manifest_writes_empty_out_file(tmp_path):
    src = _write(tmp_path / "m.jsonl", ["{broken"])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions())
    assert report.invalid == 1 and report.kept == 0
    assert out.exists() and out.read_text(encoding="utf-8") == ""


def test_known_flags_propagate_unknown_omitted(tmp_path):
    src = _write(tmp_path / "m.jsonl", [
        _row(0, has_bgm=False, burned_subtitles=True),
        _row(1),  # fully unannotated
    ])
    out = tmp_path / "out.jsonl"
    filter_manifest(src, out, FilterOptions())
    flagged, plain = _raw_rows(out)
    assert flagged["has_bgm"] is False and flagged["burned_subtitles"] is True
    assert "music_only" not in flagged
    assert all(k not in plain for k in ("burned_subtitles", "has_bgm", "music_only"))


def test_down_weight_restamps_flagged_row_with_prior_weight(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0, has_bgm=True, weight=0.9)])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out, FilterOptions(drop_bgm=True, down_weight=0.5))
    assert report.down_weighted == 1
    assert _raw_rows(out)[0]["weight"] == 0.5


def test_down_weight_report_shape_when_active(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0, has_bgm=True), _row(1)])
    report = filter_manifest(src, None, FilterOptions(drop_bgm=True, down_weight=0.5))
    # dropped stays empty under down-weighting; as_dict gains exactly one key.
    assert report.as_dict() == {"kept": 2, "invalid": 0, "duplicates": 0,
                                "dropped": {}, "annotated_no_bgm": 0,
                                "down_weighted": 1}


def test_down_weight_leaves_unflagged_rows_unstamped(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0), _row(1, has_bgm=True)])
    out = tmp_path / "out.jsonl"
    filter_manifest(src, out, FilterOptions(drop_bgm=True, down_weight=0.25))
    unflagged, flagged = _raw_rows(out)
    assert "weight" not in unflagged
    assert flagged["weight"] == 0.25


def test_dry_run_counts_drops_without_writing(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0, has_bgm=True), _row(1)])
    report = filter_manifest(src, None, FilterOptions(drop_bgm=True))
    assert report.dropped == {"has_bgm": 1} and report.kept == 1
    assert [p.name for p in tmp_path.iterdir()] == ["m.jsonl"]
