# SPDX-License-Identifier: Apache-2.0
"""Extra boundary pins for the P0-3b down-weighting chain (PR #16 follow-up).

Companion to tests/test_m2_down_weight_boundaries.py (same branch, landed
first) — this file carries only the edges that file does not pin:

- filter level: int 1 accepted and coerced to a float stamp; bool True/False
  rejected before the range check; NaN/±Inf rejected while 1e-9 is inside
  (0, 1]; --drop-unknown alone does not satisfy the --drop-* requirement
  (observed); pre-stamped flagged rows are counted in down_weighted and
  overridden while unflagged stamps survive.
- parse_manifest_row: 1e-9 accepted; NaN/Inf fall the range check with the
  distinct "in (0, 1], got" message.
- loader: str / NaN cache stamps drop as bad_weight while an explicit null
  stamp is skipped (row kept, no weight key).
- CLI: --drop-unknown alone still exits 1; written vs dry-run summary
  shapes ('written' key present only with --write-filtered).

Pure CPU, no GPU/network — mirrors tests/test_p1b_manifest_stats_boundaries.py
in style. Overlapping edges (CLI 1.0 upper edge / out-of-range / argparse
exit 2, collate order/dtype/single-row, all-ones collapse, train_step shape
guards) are pinned in tests/test_m2_down_weight_boundaries.py and are not
duplicated here.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.av_latent_cache import plan_av_encoding, run_av_encoding  # noqa: E402
from theama.data.dataset import load_manifest, parse_manifest_row  # noqa: E402
from theama.data.joint_latent_loader import load_joint_latent_records  # noqa: E402
from theama.data.latent_cache import save_latent_atomic  # noqa: E402
from theama.data.manifest_filter import FilterOptions, filter_manifest  # noqa: E402
from theama.data.text_cache import plan_text_encoding, run_text_encoding  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "check_av_manifest", ROOT / "scripts" / "check_av_manifest.py"
)
cam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cam)

VID_SHAPE = (1, 4, 2, 3, 3)
AUD_SHAPE = (1, 6, 16)
TXT_SHAPE = (8, 16)
AV_MODEL = "wan2.2-vae+dac"
TXT_MODEL = "umT5-xxl"


# ---- shared helpers --------------------------------------------------------


def _write_manifest(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _row(i: int, **flags) -> dict:
    row = {
        "video": f"/media/v{i}.mp4",
        "audio": f"/media/a{i}.wav",
        "caption": f"clip {i}",
        "source": f"pexels:{i}",
    }
    row.update(flags)
    return row


def _bgm_pair(tmp_path: Path) -> Path:
    return _write_manifest(tmp_path / "in.jsonl", [
        _row(0, has_bgm=False),
        _row(1, has_bgm=True),
    ])


def _run_cli(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_av_manifest.py", *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cam.main()
    return rc, out.getvalue(), err.getvalue()


# ---- filter-level edges ------------------------------------------------------


def test_filter_down_weight_int_one_coerced_to_float_stamp(tmp_path):
    """int 1 sits on the inclusive upper edge; the stamp is written and
    re-parsed as float 1.0 (CLI 1.0 string pin lives in the sibling file)."""
    out = tmp_path / "out.jsonl"
    report = filter_manifest(
        _bgm_pair(tmp_path), out, FilterOptions(drop_bgm=True, down_weight=1)
    )
    assert report.kept == 2 and report.down_weighted == 1
    samples = load_manifest(out, strict=True).samples
    by_caption = {s.caption: s for s in samples}
    assert by_caption["clip 1"].weight == 1.0
    assert isinstance(by_caption["clip 1"].weight, float)
    assert by_caption["clip 0"].weight is None


def test_filter_down_weight_bool_rejected_before_range_check(tmp_path):
    """True would pass 0 < w <= 1 numerically — the isinstance(bool) guard
    is what rejects it; False is rejected by the same guard."""
    for bad in (True, False):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            filter_manifest(_bgm_pair(tmp_path), None,
                            FilterOptions(drop_bgm=True, down_weight=bad))


def test_filter_down_weight_nan_inf_rejected_tiny_positive_accepted(tmp_path):
    """NaN/±Inf fail the 0 < w <= 1 comparison at the FilterOptions level
    (the CLI surface pin is in the sibling file); 1e-9 stays inside (0, 1]."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            filter_manifest(_bgm_pair(tmp_path), None,
                            FilterOptions(drop_bgm=True, down_weight=bad))
    report = filter_manifest(_bgm_pair(tmp_path), None,
                             FilterOptions(drop_bgm=True, down_weight=1e-9))
    assert report.down_weighted == 1


def test_filter_down_weight_drop_unknown_alone_does_not_qualify(tmp_path):
    """Observed: the 'at least one --drop-*' guard only counts the three
    quality flags — drop-unknown alone with down_weight still raises."""
    with pytest.raises(ValueError, match="at least one --drop-"):
        filter_manifest(_bgm_pair(tmp_path), None,
                        FilterOptions(drop_unknown=True, down_weight=0.5))


def test_filter_down_weighted_counts_prestamped_flagged_override(tmp_path):
    """A flagged row already carrying a stamp is counted in down_weighted
    and overridden; an unflagged pre-stamped row keeps its earlier stamp
    and is not counted — accounting complement to the stamp-preservation
    pin in tests/test_m2_down_weight.py."""
    src = _write_manifest(tmp_path / "in.jsonl", [
        _row(0, has_bgm=True, weight=0.1),
        _row(1, has_bgm=False, weight=0.1),
    ])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out,
                             FilterOptions(drop_bgm=True, down_weight=0.5))
    assert report.down_weighted == 1
    samples = load_manifest(out, strict=True).samples
    by_caption = {s.caption: s for s in samples}
    assert by_caption["clip 0"].weight == 0.5  # overridden
    assert by_caption["clip 1"].weight == 0.1  # earlier stamp survives


# ---- parse-level edges -------------------------------------------------------


def test_parse_manifest_row_weight_tiny_and_non_finite():
    """1e-9 is inside (0, 1]; NaN/Inf fall the range check with the distinct
    'in (0, 1], got' message (bool/type pins live in the sibling file)."""
    base = {"video": "v.mp4", "audio": "a.wav", "caption": "c", "source": "pexels:1"}
    kwargs = {"lineno": 1, "base_dir": Path(".")}
    assert parse_manifest_row({**base, "weight": 1e-9}, **kwargs).weight == 1e-9
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"in \(0, 1\], got"):
            parse_manifest_row({**base, "weight": bad}, **kwargs)


# ---- loader-level edges ------------------------------------------------------


def _samples(n: int, weights: dict[int, float] | None = None) -> list[dict]:
    weights = weights or {}
    out = []
    for i in range(n):
        sample = {
            "video": f"/media/v{i}.mp4",
            "audio": f"/media/a{i}.wav",
            "caption": f"clip {i}",
            "source": f"pexels:{i}",
        }
        if i in weights:
            sample["weight"] = weights[i]
        out.append(sample)
    return out


def _run_caches(tmp_path: Path, samples: list[dict]) -> tuple[Path, Path]:
    def av_encode(sample, video_dest, audio_dest):
        save_latent_atomic(torch.randn(*VID_SHAPE), video_dest)
        save_latent_atomic(torch.randn(*AUD_SHAPE), audio_dest)

    def text_encode(sample, dest):
        save_latent_atomic(torch.randn(*TXT_SHAPE), dest)
        return 5

    av_dir, text_dir = tmp_path / "av", tmp_path / "text"
    av_dir.mkdir()
    text_dir.mkdir()
    run_av_encoding(plan_av_encoding(samples, av_dir, AV_MODEL),
                    av_encode, progress=lambda *_: None)
    run_text_encoding(plan_text_encoding(samples, text_dir, TXT_MODEL),
                      text_encode, progress=lambda *_: None)
    return av_dir, text_dir


def test_loader_bad_weight_str_nan_and_null_skipped(tmp_path):
    """str and NaN cache stamps each drop their row as bad_weight, while an
    explicit null stamp is ignored (row kept, no weight key) — bool/0 and
    the inclusive 1.0 edge are pinned in the sibling file."""
    av_dir, text_dir = _run_caches(tmp_path, _samples(3, weights={0: 0.25}))
    manifest = av_dir / "av_latents.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[0]["weight"] = "0.5"
    rows[1]["weight"] = float("nan")  # json round-trip keeps NaN (extension)
    rows[2]["weight"] = None
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    join = load_joint_latent_records(av_dir, text_dir)
    assert join.dropped == {"bad_weight": 2}
    assert [r["index"] for r in join.records] == [2]
    assert "weight" not in join.records[0]


# ---- CLI-level edges ---------------------------------------------------------


def test_cli_down_weight_drop_unknown_alone_exit_1(tmp_path, monkeypatch):
    """The filter-level drop-unknown guard echoes through the CLI."""
    manifest = _bgm_pair(tmp_path)
    rc, out, err = _run_cli(
        ["--manifest", str(manifest), "--drop-unknown", "--down-weight", "0.25"],
        monkeypatch,
    )
    assert rc == 1
    assert "at least one --drop-" in err


def test_cli_down_weight_written_vs_dry_run_summary_shapes(tmp_path, monkeypatch):
    """Written run carries filter.down_weighted plus 'written'; a dry run
    (no --write-filtered) still surfaces the filter summary (non-default
    options trigger filtering) but omits 'written'."""
    manifest = _bgm_pair(tmp_path)
    out_path = tmp_path / "filtered.jsonl"
    rc, out, err = _run_cli(
        ["--manifest", str(manifest), "--drop-bgm", "--down-weight", "0.5",
         "--write-filtered", str(out_path)],
        monkeypatch,
    )
    assert rc == 0
    summary = json.loads(out)
    assert summary["filter"]["down_weighted"] == 1
    assert summary["filter"]["written"] == str(out_path)

    rc, out, err = _run_cli(
        ["--manifest", str(manifest), "--drop-bgm", "--down-weight", "0.5"],
        monkeypatch,
    )
    assert rc == 0
    summary = json.loads(out)
    assert summary["filter"]["down_weighted"] == 1
    assert "written" not in summary["filter"]
