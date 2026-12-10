# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for the P1b joint-cache preflight gate
(data/joint_cache_check.py + scripts/check_joint_latents.py).

test_m2_check_joint_latents.py covers the happy paths: category counting,
zero-fill, determinism, clean exit 0, dropped/error-row failures,
--allow-dropped relaxation, corrupt-.pt detection, deterministic
stdout/--json-out. This file pins the boundaries the base suite leaves
unpinned — every expectation below was probed against the real module and
the real CLI before being written down (quirks are pinned as observed
values, not endorsed):

* profiler precedence chain: ``error`` key *presence* wins even when its
  value is falsy; ``error`` beats invalid index; invalid index beats
  model mismatch; ``skipped`` truthy/falsy gate; non-dict JSON lines are
  bad JSON lines; a row with no ``model`` key mismatches.
* zero_filled_dropped: unknown reasons are dropped, values are coerced
  via int() (string "2" -> 2, float 1.9 -> 1).
* CLI: argparse exit 2 for missing required flags; a cache path that is
  a file fails with the OSError text and empty stdout; --av-model pin
  mismatch is *not* an exception — it surfaces as model_mismatch_rows +
  missing_av_row drops + zero-served; --validate-files is skipped
  entirely when problems already exist; --json-out is not written on
  failure; multi-problem stderr order (dropped line with sorted reasons,
  then per-manifest lines); caption_mismatch / skipped_av_row reasons;
  --json-out pointing at a directory is an *unhandled* IsADirectoryError
  (exit 1 with a traceback — pinned as an observed value); the summary
  key shape and trailing newline.

All CPU, stdlib + torch CPU only — no GPU, no encoders, no network, no
real weights. Fake caches are manifest + meta.json (+ tiny .pt for the
validate-files pin), mirroring the base harness.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.joint_cache_check import (  # noqa: E402
    JOIN_DROP_REASONS,
    PROFILE_KEYS,
    profile_manifest,
    zero_filled_dropped,
)

_spec = importlib.util.spec_from_file_location(
    "check_joint_latents", ROOT / "scripts" / "check_joint_latents.py"
)
cjl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cjl)

AV_MODEL = "wan2.2-vae+dac"
TXT_MODEL = "umT5-xxl"

ZERO_SERVED = (
    "zero served records — run encode_av_latents and encode_texts "
    "first, and check the model filters\n"
)


def _av_row(i: int, model: str = AV_MODEL, caption: str | None = None) -> dict:
    return {
        "index": i,
        "model": model,
        "caption": caption if caption is not None else f"第 {i} 段",
        "source": f"pexels:{i}",
        "video_latent": f"v{i}.pt",
        "audio_latent": f"a{i}.pt",
        "reused": True,
    }


def _text_row(i: int, model: str = TXT_MODEL, caption: str | None = None) -> dict:
    return {
        "index": i,
        "model": model,
        "caption": caption if caption is not None else f"第 {i} 段",
        "text_latent": f"t{i}.pt",
        "seq_len": 4,
        "reused": True,
    }


def _to_text(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _write_cache(base: Path, name: str, manifest: str, model: str, rows: list[dict]):
    d = base / name
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"model": model}))
    (d / manifest).write_text(_to_text(rows), encoding="utf-8")
    return d


def _write_caches(tmp_path: Path, av_rows: list[dict], text_rows: list[dict]):
    av = _write_cache(tmp_path, "av", "av_latents.jsonl", AV_MODEL, av_rows)
    text = _write_cache(tmp_path, "text", "text_latents.jsonl", TXT_MODEL, text_rows)
    return av, text


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_joint_latents.py"), *cli_args],
        capture_output=True,
        text=True,
    )


# ---- profiler precedence boundaries ------------------------------------------


def test_error_key_presence_wins_over_falsy_value():
    # ``"error" in row`` is a key-presence test: error=None still counts
    # as an encode-error row.
    prof = profile_manifest(_to_text([{**_av_row(0), "error": None}]), AV_MODEL)
    assert prof["error_rows"] == 1
    assert prof["kept_rows"] == 0


def test_error_beats_invalid_index():
    # A row with both an error key and a non-integer index lands in
    # error_rows only (root-cause-first precedence).
    row = {"index": "0", "model": AV_MODEL, "error": "boom"}
    prof = profile_manifest(_to_text([row]), AV_MODEL)
    assert prof["error_rows"] == 1
    assert prof["invalid_index_rows"] == 0


def test_invalid_index_beats_model_mismatch():
    # A float index recorded under the wrong model counts as an invalid
    # index, not a model mismatch.
    row = {"index": 1.5, "model": "older-encoder"}
    prof = profile_manifest(_to_text([row]), AV_MODEL)
    assert prof["invalid_index_rows"] == 1
    assert prof["model_mismatch_rows"] == 0


def test_skipped_falsy_passes_through():
    rows = [{**_av_row(0), "skipped": False}, {**_av_row(1), "skipped": 0}]
    prof = profile_manifest(_to_text(rows), AV_MODEL)
    assert prof["kept_rows"] == 2
    assert prof["skipped_rows"] == 0


def test_skipped_truthy_nonbool_counts():
    rows = [{**_av_row(0), "skipped": "yes"}, {**_av_row(1), "skipped": 1}]
    prof = profile_manifest(_to_text(rows), AV_MODEL)
    assert prof["kept_rows"] == 2
    assert prof["skipped_rows"] == 2


def test_non_dict_json_lines_are_bad_json():
    text = '[1, 2, 3]\n"just a string"\n42\n' + _to_text([_av_row(0)])
    prof = profile_manifest(text, AV_MODEL)
    assert prof["total_rows"] == 4
    assert prof["bad_json_lines"] == 3
    assert prof["kept_rows"] == 1


def test_missing_model_key_counts_as_mismatch():
    prof = profile_manifest(_to_text([{"index": 0}]), AV_MODEL)
    assert prof["model_mismatch_rows"] == 1
    assert prof["kept_rows"] == 0


# ---- zero_filled_dropped boundaries -------------------------------------------


def test_zero_filled_drops_unknown_reason_and_coerces_str():
    filled = zero_filled_dropped({"bogus_reason": 5, "missing_av_row": "2"})
    assert list(filled) == list(JOIN_DROP_REASONS)
    assert filled["missing_av_row"] == 2
    assert sum(filled.values()) == 2


def test_zero_filled_truncates_float_values():
    filled = zero_filled_dropped({"missing_av_row": 1.9})
    assert filled["missing_av_row"] == 1


# ---- CLI boundaries ------------------------------------------------------------


def test_cli_missing_required_flags_exit_2():
    assert _run_cli("--text-cache", "x").returncode == 2
    assert _run_cli("--av-cache", "x").returncode == 2


def test_cli_cache_path_is_file_exit_1_empty_stdout(tmp_path):
    av, text = _write_caches(tmp_path, [_av_row(0)], [_text_row(0)])
    proc = _run_cli("--av-cache", str(av / "meta.json"), "--text-cache", str(text))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "Not a directory" in proc.stderr
    assert "av_latents.jsonl" in proc.stderr


def test_cli_av_model_pin_mismatch_surfaces_as_drops(tmp_path):
    av, text = _write_caches(tmp_path, [_av_row(0), _av_row(1)], [_text_row(0), _text_row(1)])
    proc = _run_cli(
        "--av-cache", str(av), "--text-cache", str(text), "--av-model", "nope"
    )
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)  # summary is still printed on stdout
    assert summary["av_model"] == "nope"
    assert summary["served"] == 0
    assert summary["av_manifest"]["model_mismatch_rows"] == 2
    assert summary["dropped"]["missing_av_row"] == 2
    assert proc.stderr == ZERO_SERVED + "2 dropped row(s): missing_av_row=2\n"


def test_cli_validate_files_skipped_when_problems_exist(tmp_path):
    # Dropped row present -> the validate-files pass never runs and the
    # summary carries no validated_latents key.
    av, text = _write_caches(tmp_path, [_av_row(0), _av_row(1)], [_text_row(0)])
    proc = _run_cli(
        "--av-cache", str(av), "--text-cache", str(text), "--validate-files"
    )
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)
    assert "validated_latents" not in summary
    assert proc.stderr == "1 dropped row(s): missing_text_row=1\n"


def test_cli_json_out_not_written_on_problems(tmp_path):
    av, text = _write_caches(tmp_path, [_av_row(0), _av_row(1)], [_text_row(0)])
    out = tmp_path / "summary.json"
    proc = _run_cli(
        "--av-cache", str(av), "--text-cache", str(text), "--json-out", str(out)
    )
    assert proc.returncode == 1
    assert not out.exists()
    assert json.loads(proc.stdout)["served"] == 1  # stdout still carries the payload


def test_cli_multi_problem_stderr_order(tmp_path):
    # Dropped summary line (reasons in zero_filled_dropped order) precedes
    # the per-manifest encode-error line.
    bad = {**_av_row(1), "error": "simulated VAE failure"}
    av, text = _write_caches(
        tmp_path, [_av_row(0), bad, _av_row(2)], [_text_row(0), _text_row(1)]
    )
    proc = _run_cli("--av-cache", str(av), "--text-cache", str(text))
    assert proc.returncode == 1
    assert proc.stderr == (
        "2 dropped row(s): missing_av_row=1, missing_text_row=1\n"
        "av manifest has 1 encode-error row(s) — re-run the encode script "
        "to repair them\n"
    )


def test_cli_caption_mismatch_reason(tmp_path):
    av, text = _write_caches(
        tmp_path, [_av_row(0, caption="甲")], [_text_row(0, caption="乙")]
    )
    proc = _run_cli("--av-cache", str(av), "--text-cache", str(text))
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["dropped"]["caption_mismatch"] == 1
    assert proc.stderr == ZERO_SERVED + "1 dropped row(s): caption_mismatch=1\n"


def test_cli_skipped_av_row_reason_and_allow_still_fails_on_zero(tmp_path):
    av, text = _write_caches(
        tmp_path, [{**_av_row(0), "skipped": True}], [_text_row(0)]
    )
    strict = _run_cli("--av-cache", str(av), "--text-cache", str(text))
    assert strict.returncode == 1
    assert json.loads(strict.stdout)["dropped"]["skipped_av_row"] == 1
    assert strict.stderr == ZERO_SERVED + "1 dropped row(s): skipped_av_row=1\n"
    # --allow-dropped relaxes the dropped line but zero served always fails.
    relaxed = _run_cli(
        "--av-cache", str(av), "--text-cache", str(text), "--allow-dropped"
    )
    assert relaxed.returncode == 1
    assert relaxed.stderr == ZERO_SERVED


def test_cli_validate_files_two_records_counts_six(tmp_path):
    av_dir, text_dir = tmp_path / "av", tmp_path / "text"
    av_rows, text_rows = [], []
    av_dir.mkdir()
    text_dir.mkdir()
    for i in range(2):
        torch.save(torch.zeros(1, 4, 2, 3, 3), av_dir / f"v{i}.pt")
        torch.save(torch.zeros(1, 6, 16), av_dir / f"a{i}.pt")
        torch.save(torch.zeros(8, 16), text_dir / f"t{i}.pt")
        av_rows.append(
            {
                **_av_row(i),
                "video_latent": str(av_dir / f"v{i}.pt"),
                "audio_latent": str(av_dir / f"a{i}.pt"),
            }
        )
        text_rows.append({**_text_row(i), "text_latent": str(text_dir / f"t{i}.pt")})
    (av_dir / "meta.json").write_text(json.dumps({"model": AV_MODEL}))
    (av_dir / "av_latents.jsonl").write_text(_to_text(av_rows), encoding="utf-8")
    (text_dir / "meta.json").write_text(json.dumps({"model": TXT_MODEL}))
    (text_dir / "text_latents.jsonl").write_text(_to_text(text_rows), encoding="utf-8")
    proc = _run_cli(
        "--av-cache", str(av_dir), "--text-cache", str(text_dir), "--validate-files"
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["validated_latents"] == 6  # 2 records x 3 files


def test_cli_json_out_to_directory_unhandled_isadir(tmp_path):
    # Observed value: write_text on a directory is not caught by the CLI —
    # the traceback surfaces IsADirectoryError and the exit code is 1.
    av, text = _write_caches(tmp_path, [_av_row(0)], [_text_row(0)])
    proc = _run_cli(
        "--av-cache", str(av), "--text-cache", str(text), "--json-out", str(tmp_path)
    )
    assert proc.returncode == 1
    assert "IsADirectoryError" in proc.stderr


def test_cli_bad_json_line_stderr_order(tmp_path):
    # zero-served first, then the dropped summary, then the bad-JSON line.
    av, text = _write_caches(tmp_path, [_av_row(0), _av_row(1)], [_text_row(0), _text_row(1)])
    (av / "av_latents.jsonl").write_text("{broken json\n", encoding="utf-8")
    proc = _run_cli("--av-cache", str(av), "--text-cache", str(text))
    assert proc.returncode == 1
    assert proc.stderr == (
        ZERO_SERVED
        + "2 dropped row(s): missing_av_row=2\n"
        + "av manifest has 1 bad JSON line(s)\n"
    )


def test_cli_summary_key_shape_and_trailing_newline(tmp_path):
    av, text = _write_caches(tmp_path, [_av_row(0)], [_text_row(0)])
    proc = _run_cli("--av-cache", str(av), "--text-cache", str(text))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.endswith("}\n")
    summary = json.loads(proc.stdout)
    assert sorted(summary) == [
        "av_cache",
        "av_manifest",
        "av_model",
        "dropped",
        "served",
        "text_cache",
        "text_manifest",
        "text_model",
    ]
    assert sorted(summary["av_manifest"]) == sorted(PROFILE_KEYS)


def test_cli_model_pins_matching_meta_pass_through(tmp_path):
    av, text = _write_caches(tmp_path, [_av_row(0)], [_text_row(0)])
    proc = _run_cli(
        "--av-cache",
        str(av),
        "--text-cache",
        str(text),
        "--av-model",
        AV_MODEL,
        "--text-model",
        TXT_MODEL,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["av_model"] == AV_MODEL
    assert summary["text_model"] == TXT_MODEL
    assert summary["served"] == 1
