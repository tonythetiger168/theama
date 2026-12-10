# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/train_dpo.py (P1a DPO training entry point).

The base suite tests/test_p1a_train_dpo.py pins the happy paths (missing
pairs file, all-rows-dropped refusal, bad-JSON substring, training on
usable rows only, config section forwarding, default config, rerun
byte-identical stdout). This suite pins the boundaries it leaves open —
every expected value below was probed against the REAL script + REAL
validator before being written down (先實測後落稿):

  * argparse edge shapes: the combined "required: --pairs, --out" listing
    when both flags are missing, and each single-missing variant.
  * config surface: a missing --config file raises FileNotFoundError
    *before* the pairs file is ever opened (read order pinned), a config
    without a "dpo" key raises KeyError("dpo"), "dpo: null" / "dpo: hello"
    are forwarded to DPOWanTrainer(cfg) VERBATIM (no type validation),
    and unparseable YAML propagates the yaml error uncaught.
  * pairs-file surface: an empty file and a blank-lines-only file both
    exit 1 with EXACTLY "no usable pairs\n" (zero rows -> the "pairs
    manifest:" warning line is skipped entirely), a bad-JSON-only file
    emits the full zero-filled dropped dict before the refusal, a
    directory (and the empty-string path quirk -> Path(".") -> "Is a
    directory: '.'") is caught by the OSError handler -> exit 1.
  * classification passthrough at CLI level: "error": null still counts
    as encode_failed (presence, not truthiness), a non-dict JSON row
    (list) counts as missing_keys without crashing, and a row whose
    lose_latent alone is missing counts as missing_latent_file.
  * trainer handoff: non-dict metrics (list / None / string) are printed
    as-is via json.dumps(indent=2), non-ASCII metrics are ensure_ascii
    escaped, NaN serializes as bare NaN (non-strict JSON quirk), and a
    trainer exception propagates with no partial stdout.

CPU-only: no GPU, no torch, no network, no real weights — theama.train.dpo
is faked in sys.modules (or set to None as an import tripwire) exactly as
in the base suite; the YAML parse and pair_latent_check validator run for
real. Deliberately does NOT duplicate validator unit coverage
(test_p1a_pair_latent_check.py owns it) or base-suite happy paths.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "train_dpo_cli", ROOT / "scripts" / "train_dpo.py"
)
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)  # inserts ROOT/src into sys.path itself

METRICS = {"final_loss": 0.125, "steps": 500}

ZERO_DROPPED = (
    '{"encode_failed": 0, "missing_keys": 0, '
    '"missing_latent_file": 0, "skipped_budget_exhausted": 0}'
)


def _success_row(tmp_path: Path, idx: int) -> dict:
    win = tmp_path / "latents" / f"pair{idx}_win.pt"
    lose = tmp_path / "latents" / f"pair{idx}_lose.pt"
    win.parent.mkdir(parents=True, exist_ok=True)
    win.write_bytes(b"\x00fake")
    lose.write_bytes(b"\x00fake")
    return {
        "index": idx,
        "prompt_id": f"p{idx:02d}",
        "prompt": f"prompt {idx}",
        "model": "ti2v-5b",
        "win_latent": str(win),
        "lose_latent": str(lose),
        "reused": False,
    }


def _write_pairs(path: Path, lines) -> None:
    text = "".join(
        (json.dumps(r) if isinstance(r, dict) else r) + "\n" for r in lines
    )
    path.write_text(text, encoding="utf-8")


def _write_config(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


_DEFAULT = object()


def _fake_trainer_module(monkeypatch, metrics=_DEFAULT, raise_exc=None):
    calls = {"init": [], "train": []}

    class FakeDPOWanTrainer:
        def __init__(self, cfg):
            calls["init"].append(cfg)

        def train(self, pairs, out):
            calls["train"].append((pairs, out))
            if raise_exc is not None:
                raise raise_exc
            return dict(METRICS) if metrics is _DEFAULT else metrics

    mod = types.ModuleType("theama.train.dpo")
    mod.DPOWanTrainer = FakeDPOWanTrainer
    monkeypatch.setitem(sys.modules, "theama.train.dpo", mod)
    return calls


def _run(monkeypatch, tmp_path, capsys, argv, fake="ok", **fake_kw):
    """Run td.main() with argv; return (exit_code, trainer_call_log)."""
    monkeypatch.setattr(sys, "argv", ["train_dpo.py", *argv])
    calls = None
    if fake == "ok":
        calls = _fake_trainer_module(monkeypatch, **fake_kw)
    elif fake == "none":  # import tripwire: any trainer import would raise
        monkeypatch.setitem(sys.modules, "theama.train.dpo", None)
    code = td.main()
    return code, calls


def _argv(tmp_path, pairs, *extra):
    return ["--pairs", str(pairs), "--out", str(tmp_path / "run1"), *extra]


# ------------------------------------------------------------- argparse


def _argparse(argv, capsys):
    """Helper: run main() under argv, propagating the SystemExit."""
    old = sys.argv
    sys.argv = ["train_dpo.py", *argv]
    try:
        td.main()
    finally:
        sys.argv = old


def test_argparse_missing_both(capsys):
    with pytest.raises(SystemExit) as ei:
        _argparse([], capsys)
    assert ei.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "usage: train_dpo.py [-h] [--config CONFIG] --pairs PAIRS --out OUT\n"
        "train_dpo.py: error: the following arguments are required: "
        "--pairs, --out\n"
    )


def test_argparse_missing_out_only(capsys):
    with pytest.raises(SystemExit) as ei:
        _argparse(["--pairs", "p.jsonl"], capsys)
    assert ei.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(
        "error: the following arguments are required: --out\n"
    )
    assert "--pairs," not in captured.err


def test_argparse_missing_pairs_only(capsys):
    with pytest.raises(SystemExit) as ei:
        _argparse(["--out", "o"], capsys)
    assert ei.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(
        "error: the following arguments are required: --pairs\n"
    )


# -------------------------------------------------------- config surface


def test_missing_config_file_raises_before_trainer_import(
    monkeypatch, tmp_path, capsys
):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError) as ei:
        _run(
            monkeypatch, tmp_path, capsys,
            _argv(tmp_path, pairs, "--config", str(missing)),
            fake="none",
        )
    assert str(missing) in str(ei.value)
    assert "[Errno 2]" in str(ei.value)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""  # nothing printed before the raise


def test_config_read_precedes_pairs_read(monkeypatch, tmp_path, capsys):
    # BOTH files missing -> the CONFIG error wins: --config is read at the
    # top of main() before the pairs file is opened.
    missing_cfg = tmp_path / "nope.yaml"
    missing_pairs = tmp_path / "nope.jsonl"
    with pytest.raises(FileNotFoundError) as ei:
        _run(
            monkeypatch, tmp_path, capsys,
            _argv(tmp_path, missing_pairs, "--config", str(missing_cfg)),
            fake="none",
        )
    assert "nope.yaml" in str(ei.value)
    assert "nope.jsonl" not in str(ei.value)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_config_without_dpo_key_raises_keyerror(
    monkeypatch, tmp_path, capsys
):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    cfg = _write_config(tmp_path / "c.yaml", json.dumps({"other": 1}))
    with pytest.raises(KeyError) as ei:
        _run(
            monkeypatch, tmp_path, capsys,
            _argv(tmp_path, pairs, "--config", str(cfg)),
            fake="none",
        )
    assert ei.value.args[0] == "dpo"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_config_dpo_null_forwarded_verbatim(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    cfg = _write_config(tmp_path / "c.yaml", "dpo: null\n")
    code, calls = _run(
        monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs, "--config", str(cfg))
    )
    assert code == 0
    assert calls["init"] == [None]  # no defaulting, no type validation


def test_config_dpo_string_forwarded_verbatim(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    cfg = _write_config(tmp_path / "c.yaml", "dpo: hello\n")
    code, calls = _run(
        monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs, "--config", str(cfg))
    )
    assert code == 0
    assert calls["init"] == ["hello"]


def test_config_bad_yaml_propagates(monkeypatch, tmp_path, capsys):
    import yaml

    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    cfg = _write_config(tmp_path / "c.yaml", "dpo: [unclosed\n")
    with pytest.raises(yaml.YAMLError):
        _run(
            monkeypatch, tmp_path, capsys,
            _argv(tmp_path, pairs, "--config", str(cfg)),
            fake="none",
        )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


# ---------------------------------------------------------- pairs surface


def test_empty_pairs_file_exact_stderr(monkeypatch, tmp_path, capsys):
    pairs = _write_config(tmp_path / "empty.jsonl", "")
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    # Zero rows -> the "pairs manifest:" warning is skipped entirely.
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "no usable pairs\n"


def test_blank_lines_only_pairs_exact_stderr(monkeypatch, tmp_path, capsys):
    pairs = _write_config(tmp_path / "blank.jsonl", "   \n\n\t\n")
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "no usable pairs\n"


def test_bad_json_only_exact_two_line_stderr(monkeypatch, tmp_path, capsys):
    pairs = _write_config(tmp_path / "bad.jsonl", "{nope\n")
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    # dropped counts are zero-filled and printed BEFORE the refusal line.
    assert captured.err == (
        f"pairs manifest: 0/1 rows usable; dropped {ZERO_DROPPED}, "
        "1 bad JSON line(s)\n"
        "no usable pairs\n"
    )


def test_pairs_path_is_directory_exit_1(monkeypatch, tmp_path, capsys):
    target = tmp_path / "a_dir"
    target.mkdir()
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, target), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"[Errno 21] Is a directory: '{target}'\n"


def test_pairs_empty_string_resolves_to_cwd_directory(
    monkeypatch, tmp_path, capsys
):
    # Quirk pin: Path("") normalizes to Path("."), so the empty string is
    # NOT a FileNotFoundError — it is IsADirectoryError on ".".
    code, _ = _run(
        monkeypatch, tmp_path, capsys, ["--pairs", "", "--out", "o"], fake="none"
    )
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[Errno 21] Is a directory: '.'\n"


# ------------------------------------------- classification passthrough


def test_error_null_still_counts_encode_failed(monkeypatch, tmp_path, capsys):
    # Presence, not truthiness: {"error": null} is an encode failure row.
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [{"index": 5, "error": None, "prompt": "x"}])
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'pairs manifest: 0/1 rows usable; dropped '
        '{"encode_failed": 1, "missing_keys": 0, '
        '"missing_latent_file": 0, "skipped_budget_exhausted": 0}\n'
        "no usable pairs\n"
    )


def test_non_dict_json_row_counts_missing_keys(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, ['["a", 1]'])
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'pairs manifest: 0/1 rows usable; dropped '
        '{"encode_failed": 0, "missing_keys": 1, '
        '"missing_latent_file": 0, "skipped_budget_exhausted": 0}\n'
        "no usable pairs\n"
    )


def test_lose_only_missing_counts_missing_latent_file(
    monkeypatch, tmp_path, capsys
):
    row = _success_row(tmp_path, 1)
    Path(row["lose_latent"]).unlink()
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [row])
    code, _ = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), fake="none")
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'pairs manifest: 0/1 rows usable; dropped '
        '{"encode_failed": 0, "missing_keys": 0, '
        '"missing_latent_file": 1, "skipped_budget_exhausted": 0}\n'
        "no usable pairs\n"
    )


# ------------------------------------------------------ trainer handoff


def test_usable_row_extra_keys_forwarded_verbatim(
    monkeypatch, tmp_path, capsys
):
    row = _success_row(tmp_path, 0)
    row["extra"] = {"k": 1}
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [row])
    code, calls = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs))
    assert code == 0
    assert calls["train"][0][0] == [row]  # untouched, in file order
    assert calls["train"][0][1] == str(tmp_path / "run1")


def test_metrics_non_ascii_ensure_ascii_escaped(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    _run(
        monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs),
        metrics={"note": "中文 ✓", "v": 0.5},
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == (
        '{\n  "note": "\\u4e2d\\u6587 \\u2713",\n  "v": 0.5\n}\n'
    )


def test_metrics_list_printed_as_is(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), metrics=[1, 2])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == "[\n  1,\n  2\n]\n"


def test_metrics_none_prints_null(monkeypatch, tmp_path, capsys):
    # The trainer returning None is printed as bare "null" — no guard.
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs), metrics=None)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == "null\n"


def test_metrics_nan_serializes_bare_nan(monkeypatch, tmp_path, capsys):
    # Non-strict JSON quirk: json.dumps(allow_nan=True) default.
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    _run(
        monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs),
        metrics={"loss": float("nan")},
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == '{\n  "loss": NaN\n}\n'


def test_trainer_exception_propagates_no_partial_stdout(
    monkeypatch, tmp_path, capsys
):
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, [_success_row(tmp_path, 0)])
    with pytest.raises(RuntimeError, match="gpu boom"):
        _run(
            monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs),
            raise_exc=RuntimeError("gpu boom"),
        )
    captured = capsys.readouterr()
    assert captured.out == ""  # metrics print never reached
    assert captured.err == ""  # nothing dropped -> warning never printed


def test_mixed_manifest_exact_stderr_and_usable_only(
    monkeypatch, tmp_path, capsys
):
    good = _success_row(tmp_path, 2)
    stale = _success_row(tmp_path, 3)
    Path(stale["lose_latent"]).unlink()
    bad_keys = {"index": 9, "prompt": "z"}
    pairs = tmp_path / "p.jsonl"
    _write_pairs(pairs, ["{bad", good, bad_keys, stale])
    code, calls = _run(monkeypatch, tmp_path, capsys, _argv(tmp_path, pairs))
    assert code == 0
    assert calls["train"][0][0] == [good]
    captured = capsys.readouterr()
    assert json.loads(captured.out) == METRICS
    # sort_keys ordering + bad-JSON suffix, exact single line.
    assert captured.err == (
        'pairs manifest: 1/4 rows usable; dropped '
        '{"encode_failed": 0, "missing_keys": 1, '
        '"missing_latent_file": 1, "skipped_budget_exhausted": 0}, '
        "1 bad JSON line(s)\n"
    )
