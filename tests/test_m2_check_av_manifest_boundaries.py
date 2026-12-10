# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/check_av_manifest.py (P1b data-engine gate).

Pins the edge behaviour of the tolerant manifest loader through the CLI:
blank-line skipping with physical lineno accounting, case-insensitive and
substring red-line matching (observed quirks), duplicate-key semantics
(resolved (video, audio) pair, first occurrence wins, bad rows never join
the dedup set), value stripping, non-dict rows, and the 120-char raw
snippet truncation boundary. Pure CPU, no GPU/torch decode/network —
mirrors tests/test_p1b_manifest_stats_boundaries.py in style.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "check_av_manifest", ROOT / "scripts" / "check_av_manifest.py"
)
cam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cam)


def _row(video="clip.mp4", audio="clip.wav", caption="a caption", source="pexels"):
    return {"video": video, "audio": audio, "caption": caption, "source": source}


def _write_manifest(path: Path, lines) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_main(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_av_manifest.py", *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cam.main()
    return rc, out.getvalue(), err.getvalue()


def test_blank_lines_skipped_lineno_stays_physical(tmp_path, monkeypatch):
    """Blank lines are skipped silently and error lineno still counts
    physical lines — first nail for lineno accounting across blanks."""
    manifest = tmp_path / "av.jsonl"
    _write_manifest(
        manifest,
        [json.dumps(_row()), "", "   ", "{bad"],
    )
    rc, out, err = _run_main(
        ["--manifest", str(manifest), "--show-errors"], monkeypatch
    )
    assert rc == 1
    summary = json.loads(out)
    assert summary["samples"] == 1
    assert summary["errors"] == 1  # blanks are not errors
    first = json.loads(err.splitlines()[0])
    assert first["lineno"] == 4
    assert first["kind"] == "json"


def test_forbidden_source_match_is_case_insensitive(tmp_path, monkeypatch):
    """Uppercase red-line source still rejected — check_source lowercases
    before matching; first nail for case-insensitivity."""
    manifest = tmp_path / "av.jsonl"
    _write_manifest(
        manifest,
        [json.dumps(_row(video="m.mp4", audio="m.wav", source="MiniMax-H3-Demo"))],
    )
    rc, out, err = _run_main(
        ["--manifest", str(manifest), "--show-errors"], monkeypatch
    )
    assert rc == 1
    summary = json.loads(out)
    assert summary["samples"] == 0
    assert summary["forbidden_rejected"] == 1
    first = json.loads(err.splitlines()[0])
    assert first["kind"] == "forbidden_source"
    assert "incl. 1 license-red-line source(s)" in err


def test_forbidden_substring_quirk_observed(tmp_path, monkeypatch):
    """Observed quirk nail: matching is raw substring, so an innocent-looking
    source containing a forbidden token (``beach3-demo`` ⊃ ``h3-``) is also
    rejected — pinned as observed behaviour, not a bug fix request."""
    manifest = tmp_path / "av.jsonl"
    _write_manifest(
        manifest,
        [
            json.dumps(_row(video="b.mp4", audio="b.wav", source="beach3-demo")),
            json.dumps(_row(video="ok.mp4", audio="ok.wav", source="pixabay")),
        ],
    )
    rc, out, err = _run_main(["--manifest", str(manifest)], monkeypatch)
    assert rc == 1
    summary = json.loads(out)
    assert summary["samples"] == 1
    assert summary["forbidden_rejected"] == 1
    assert summary["sources"] == {"pixabay": 1}


def test_duplicate_key_ignores_caption_and_source_first_wins(tmp_path, monkeypatch):
    """Dedup key is the resolved (video, audio) pair only: identical paths
    with different caption AND source collapse, first occurrence wins — its
    source is the one reported in the summary. First nail."""
    manifest = tmp_path / "av.jsonl"
    _write_manifest(
        manifest,
        [
            json.dumps(_row(caption="first caption", source="pexels")),
            json.dumps(_row(caption="second caption", source="mixkit")),
        ],
    )
    rc, out, err = _run_main(["--manifest", str(manifest)], monkeypatch)
    assert rc == 0
    assert err == ""
    summary = json.loads(out)
    assert summary["samples"] == 1
    assert summary["duplicates"] == 1
    assert summary["sources"] == {"pexels": 1}  # first occurrence wins


def test_relative_and_absolute_paths_collapse_to_duplicate(tmp_path, monkeypatch):
    """Dedup happens on RESOLVED paths: a relative row and an absolute row
    pointing at the same files are duplicates — first nail for the
    resolve-then-dedup ordering."""
    manifest = tmp_path / "av.jsonl"
    abs_v = str(tmp_path / "dup.mp4")
    abs_a = str(tmp_path / "dup.wav")
    _write_manifest(
        manifest,
        [
            json.dumps(_row(video="dup.mp4", audio="dup.wav")),
            json.dumps(_row(video=abs_v, audio=abs_a, source="mixkit")),
        ],
    )
    rc, out, err = _run_main(["--manifest", str(manifest)], monkeypatch)
    assert rc == 0
    summary = json.loads(out)
    assert summary["samples"] == 1
    assert summary["duplicates"] == 1


def test_bad_rows_never_join_dedup_set(tmp_path, monkeypatch):
    """A repeated INVALID row counts two errors and zero duplicates — only
    accepted samples populate the dedup set. First nail."""
    manifest = tmp_path / "av.jsonl"
    bad = _row(video="bad.mp4", audio="bad.wav")
    del bad["caption"]
    line = json.dumps(bad)
    _write_manifest(manifest, [line, line])
    rc, out, err = _run_main(["--manifest", str(manifest)], monkeypatch)
    assert rc == 1
    summary = json.loads(out)
    assert summary["samples"] == 0
    assert summary["errors"] == 2
    assert summary["duplicates"] == 0


def test_values_stripped_whitespace_only_rejected(tmp_path, monkeypatch):
    """Values are stripped: ``source: " pexels "`` lands under the trimmed
    key in the sources summary, while a whitespace-only caption is a schema
    rejection — first nail for both halves of the strip rule."""
    manifest = tmp_path / "av.jsonl"
    padded = _row(video="p.mp4", audio="p.wav", source="  pexels  ")
    blank_caption = _row(video="w.mp4", audio="w.wav", caption="   ")
    _write_manifest(manifest, [json.dumps(padded), json.dumps(blank_caption)])
    rc, out, err = _run_main(
        ["--manifest", str(manifest), "--show-errors"], monkeypatch
    )
    assert rc == 1
    summary = json.loads(out)
    assert summary["samples"] == 1
    assert summary["sources"] == {"pexels": 1}  # trimmed key
    first = json.loads(err.splitlines()[0])
    assert first["kind"] == "schema"
    assert "'caption' must be a non-empty string" in first["message"]


def test_non_dict_json_row_maps_to_schema_kind(tmp_path, monkeypatch):
    """A syntactically valid JSON array row is a SCHEMA error (not json):
    kind mapping follows the ValueError path, message names the type.
    First nail for the non-dict branch."""
    manifest = tmp_path / "av.jsonl"
    _write_manifest(manifest, ["[1, 2]"])
    rc, out, err = _run_main(
        ["--manifest", str(manifest), "--show-errors"], monkeypatch
    )
    assert rc == 1
    assert json.loads(out)["errors"] == 1
    first = json.loads(err.splitlines()[0])
    assert first["kind"] == "schema"
    assert "row must be a JSON object, got list" in first["message"]


def test_raw_snippet_truncation_boundary(tmp_path, monkeypatch):
    """Raw snippet boundary: a 120-char line passes through untruncated;
    121 chars is cut to 119 + ellipsis (total 120). First nail for both
    sides of the _RAW_SNIPPET edge."""
    manifest = tmp_path / "av.jsonl"
    line_120 = "{" + "a" * 119  # exactly 120 chars, invalid JSON
    line_121 = "{" + "a" * 120  # 121 chars
    assert len(line_120) == 120 and len(line_121) == 121
    _write_manifest(manifest, [line_120, line_121])
    rc, out, err = _run_main(
        ["--manifest", str(manifest), "--show-errors"], monkeypatch
    )
    assert rc == 1
    rows = [json.loads(l) for l in err.splitlines()[:2]]
    assert rows[0]["raw"] == line_120  # no ellipsis at exactly 120
    assert rows[1]["raw"] == line_121[:119] + "…"
    assert len(rows[1]["raw"]) == 120


def test_mixed_schema_and_forbidden_summary_counts(tmp_path, monkeypatch):
    """Mixed rejections: forbidden_rejected counts only forbidden_source
    rows while the stderr line reports the red-line subset — first nail
    for the mixed-kind summary."""
    manifest = tmp_path / "av.jsonl"
    bad_schema = _row(video="s.mp4", audio="s.wav")
    del bad_schema["audio"]
    _write_manifest(
        manifest,
        [
            json.dumps(bad_schema),
            json.dumps(_row(video="h.mp4", audio="h.wav", source="ltx-demo")),
        ],
    )
    rc, out, err = _run_main(["--manifest", str(manifest)], monkeypatch)
    assert rc == 1
    summary = json.loads(out)
    assert summary["errors"] == 2
    assert summary["forbidden_rejected"] == 1
    assert "manifest rejected 2 row(s) incl. 1 license-red-line source(s)" in err
