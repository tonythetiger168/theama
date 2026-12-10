# SPDX-License-Identifier: Apache-2.0
"""Edge tests for theama.data.manifest_filter (P0-3 quality-flag filter).

Provenance note (dedup discipline): this file was drafted independently
as a 12-pin boundary module, but tests/test_m2_manifest_filter_boundaries.py
(branch kimi/m2-manifest-filter-boundary-tests, blob 3fca93b4) landed first
and already pins the FLAG_ORDER first-match precedence, the unknown-reason
key ordering, explicit-False survival, annotate skipping for None/True rows,
the audio_caption-side idempotency, empty/all-invalid manifests, flag
propagation/omission, the down-weight restamp/report-shape/unstamped edges,
and the drop-counting dry run. The base suite
(tests/test_m2_seedance_p0.py) additionally pins the caption-fallback
annotation path, and tests/test_m2_down_weight.py pins the down_weight
happy paths. Those pins are ceded; this file keeps only the seven edges
that remain unpinned elsewhere:

* The True-flag scan beating the unknown (None) scan for the same row.
* drop_unknown being a no-op when no --drop-* flag is enabled.
* The in-place refusal resolving path aliases (sub/../m.jsonl) and
  firing *before* down_weight validation.
* Module-level down_weight type edges: bool True is rejected (the bool
  gate), int 1 is accepted and stamped as 1.0.
* The caption-side marker quirk: an already-marked caption yields no
  audio_caption key and no count.
* Dry runs counting down_weighted/annotated rows while writing nothing.

All tests are pure-CPU with synthetic manifests; no GPU, torch,
diffusers, or network access is required.
"""

import json
from pathlib import Path

import pytest

from theama.data.dataset import load_manifest
from theama.data.manifest_filter import (
    NO_BGM_MARKER,
    FilterOptions,
    filter_manifest,
)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _row(i: int, **kw) -> dict:
    row = {
        "video": f"v{i}.mp4",
        "audio": f"a{i}.wav",
        "caption": f"clip {i}",
        "source": "pexels",
    }
    row.update(kw)
    return row


def _flagged(tmp_path: Path, rows: list[dict]) -> Path:
    for i in range(len(rows)):
        (tmp_path / f"v{i}.mp4").touch()
        (tmp_path / f"a{i}.wav").touch()
    return _write(tmp_path / "m.jsonl", rows)


def test_true_flag_beats_unknown_of_earlier_flag(tmp_path):
    """The True scan runs before the unknown scan: a row with
    burned_subtitles=None but has_bgm=True drops under has_bgm even
    with drop_unknown enabled (the None never gets counted)."""
    src = _flagged(tmp_path, [_row(0, burned_subtitles=None, has_bgm=True)])
    report = filter_manifest(
        src, None,
        FilterOptions(drop_burned_subtitles=True, drop_bgm=True,
                      drop_unknown=True))
    assert report.dropped == {"has_bgm": 1}
    assert report.kept == 0


def test_drop_unknown_without_drop_flags_is_noop(tmp_path):
    """drop_unknown only scans *enabled* flags; with none enabled every
    None-flagged row is kept."""
    src = _flagged(tmp_path, [
        _row(0, burned_subtitles=None, has_bgm=None, music_only=None),
    ])
    report = filter_manifest(src, None, FilterOptions(drop_unknown=True))
    assert report.dropped == {}
    assert report.kept == 1


def test_in_place_refusal_resolves_path_aliases(tmp_path):
    """The refusal compares resolved paths: an out path spelled through
    a parent directory still collides with the source."""
    src = _flagged(tmp_path, [_row(0)])
    alias = tmp_path / "sub" / ".." / "m.jsonl"
    with pytest.raises(ValueError, match="in place"):
        filter_manifest(src, alias, FilterOptions())
    assert not (tmp_path / "sub").exists()  # nothing created on refusal


def test_in_place_refusal_fires_before_down_weight_validation(tmp_path):
    """Observed precedence: the in-place check runs first, so a bad
    down_weight is masked by the refusal message."""
    src = _flagged(tmp_path, [_row(0)])
    with pytest.raises(ValueError, match="in place"):
        filter_manifest(src, src,
                        FilterOptions(drop_bgm=True, down_weight=1.5))


def test_module_down_weight_bool_rejected_and_int_one_accepted(tmp_path):
    """Module-level type edges: bool True trips the explicit bool gate;
    int 1 is cast to 1.0 and stamps the flagged row at the upper edge."""
    src = _flagged(tmp_path, [_row(0, has_bgm=True), _row(1)])
    with pytest.raises(ValueError, match=r"down_weight must be in \(0, 1\]"):
        filter_manifest(src, None,
                        FilterOptions(drop_bgm=True, down_weight=True))
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out,
                             FilterOptions(drop_bgm=True, down_weight=1))
    assert report.down_weighted == 1
    samples = load_manifest(out, strict=True).samples
    assert samples[0].weight == 1.0
    assert samples[1].weight is None


def test_caption_side_marker_quirk_no_audio_caption_key(tmp_path):
    """Observed quirk: when the marker is already present on the caption
    side (no audio_caption), _annotate_no_bgm returns False *without*
    assigning the key — the emitted row has no audio_caption at all and
    the counter stays at zero."""
    src = _flagged(tmp_path, [
        _row(0, has_bgm=False, caption=f"talking heads {NO_BGM_MARKER}"),
    ])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out,
                             FilterOptions(annotate_no_bgm=True))
    assert report.annotated_no_bgm == 0
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert "audio_caption" not in row
    assert row["caption"] == f"talking heads {NO_BGM_MARKER}"


def test_dry_run_counts_down_weight_and_annotation(tmp_path):
    """out=None is a dry run: down_weighted and annotated rows are both
    counted (annotation mutates the in-memory row) and no file appears.
    The drop-counting dry run is pinned by the sibling boundary file;
    this pin covers the down_weight/annotate counters."""
    src = _flagged(tmp_path, [
        _row(0, has_bgm=True),
        _row(1, has_bgm=False),
    ])
    report = filter_manifest(
        src, None,
        FilterOptions(drop_bgm=True, annotate_no_bgm=True,
                      down_weight=0.5))
    assert report.dropped == {}
    assert report.down_weighted == 1
    assert report.annotated_no_bgm == 1
    assert report.kept == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "a0.wav", "a1.wav", "m.jsonl", "v0.mp4", "v1.mp4",
    ]  # nothing written beyond the fixture
