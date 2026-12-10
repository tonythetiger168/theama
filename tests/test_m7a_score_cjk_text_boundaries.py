# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/score_cjk_text.py (M7a CPU scorer).

Base suite test_m7a_score_cjk_text_cli.py pins the main() happy path
(binary/pack preflights, default locations, --psm, missing-image contract,
--strict, resume compaction, provenance warn/backfill, defaults), and
test_m7a_script_split.py pins the zh-Hans/zh-Hant pack routing
(LANG_FOR_SCRIPT, row_ocr_langs, keep_scored_row, per_script_stats,
missing-script-pack abort). Both leave the module-level helpers and a set
of CLI edges unpinned — this file pins them:

- normalize(): NFKC folding, punctuation stripping, full-width space.
- char_recall(): empty-expected guard, multiset (duplicate) semantics,
  extra OCR characters ignored.
- tesseract_languages(): header-line skip, blank/whitespace handling.
- ocr_image(): non-zero exit -> RuntimeError exact message.
- load_gen_manifest(): malformed line warns and skips, non-dict / id-less
  lines skip silently, duplicate id later-wins, empty file -> {} not None.
- build_summary(): all-failed zero rates + exact key order, manifest rows
  without model/repo keys, extra manifest ids never count as no_provenance.
- CLI: loader rejection propagates before any output file, argparse exit 2
  exact messages, missing images dir scores per-row errors, --out with a
  missing parent dir raises unhandled, malformed resume line propagates
  JSONDecodeError, a kept "ghost" row (id absent from the seed) lifts the
  scored count above total yet exits 0, --strict mid-loop keeps already
  written rows, provenance backfill never overwrites an existing model,
  a manifest mixing a real model with a model-less row crashes sorted(),
  the script-pack abort and mixed-models warning exact stderr forms, rows
  absent from the manifest land in no_provenance (and their records carry
  no "model" key), and --psm passes any int through unvalidated.

All pins are CPU-only: tesseract is never invoked (shutil.which /
tesseract_languages / ocr_image monkeypatched; subprocess.run patched for
the parser tests). Every expected value was measured against the real
script before being written down (先實測後落稿); surprising behaviors are
pinned as observed values, not adjudicated.
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_score_script():
    """Import scripts/score_cjk_text.py without executing main (CPU-safe:
    tesseract is only invoked inside main)."""
    import importlib.util

    path = ROOT / "scripts" / "score_cjk_text.py"
    spec = importlib.util.spec_from_file_location("score_cjk_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_seed(path, rows):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8")


def _seed_row(id, **extra):
    row = {"id": id, "category": "poster", "prompt": "海報中央寫「夜雨偵探」",
           "expected_text": "夜雨偵探"}
    row.update(extra)
    return row


def _prime_cli(mod, monkeypatch, packs=("chi_tra", "chi_sim", "eng"),
               ocr="夜雨偵探"):
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(mod, "tesseract_languages", lambda: set(packs))
    monkeypatch.setattr(mod, "ocr_image", lambda path, langs, psm: ocr)


def _setup(tmp_path, rows, images=True):
    seed = tmp_path / "seed.jsonl"
    _write_seed(seed, rows)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    if images is True:
        for r in rows:
            (img_dir / f"{r['id']}.png").write_bytes(b"fake-png")
    return seed, img_dir


def _argv(img_dir, seed, *extra):
    return ["score_cjk_text.py", "--images", str(img_dir),
            "--eval-set", str(seed), *extra]


def _read_rows(path):
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines()]


# -- module-level helpers ----------------------------------------------------


def test_normalize_nfkc_punctuation_and_fullwidth_space():
    mod = _load_score_script()
    # Full-width alphanumerics fold to ASCII; CJK punctuation, ASCII
    # punctuation and the U+3000 ideographic space are all dropped.
    assert mod.normalize("ＡＢ１２３　夜雨「偵探」，。！？ a b") == "AB123夜雨偵探ab"


def test_char_recall_empty_expected_returns_zero():
    mod = _load_score_script()
    assert mod.char_recall("", "夜雨") == 0.0


def test_char_recall_multiset_duplicate_semantics():
    mod = _load_score_script()
    # Each expected character consumes one OCR pool slot: the second 雨
    # finds no remaining pool entry, so 2 of 3 expected characters hit.
    assert mod.char_recall("雨雨夜", "夜雨") == pytest.approx(2 / 3)


def test_char_recall_ignores_extra_ocr_characters():
    mod = _load_score_script()
    assert mod.char_recall("夜雨", "x夜y雨z") == 1.0


def test_tesseract_languages_skips_header_and_blank_lines(monkeypatch):
    mod = _load_score_script()
    fake = SimpleNamespace(
        stdout="List of available languages in /usr/share/tessdata (3):\n"
               "chi_sim\n\n eng \nchi_tra\n",
        returncode=0)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: fake)
    assert mod.tesseract_languages() == {"chi_sim", "chi_tra", "eng"}


def test_ocr_image_nonzero_exit_raises_exact_message(monkeypatch):
    mod = _load_score_script()
    fake = SimpleNamespace(stdout="", returncode=1,
                           stderr="read_params_file: Can't open xyz")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: fake)
    with pytest.raises(RuntimeError) as excinfo:
        mod.ocr_image(Path("x.png"), "chi_sim+eng", 11)
    assert str(excinfo.value) == \
        "tesseract exited 1: read_params_file: Can't open xyz"


def test_load_gen_manifest_skips_bad_lines_and_later_id_wins(
        tmp_path, capsys):
    mod = _load_score_script()
    (tmp_path / "manifest.jsonl").write_text(
        'not json\n'
        '[1, 2]\n'
        '{"model": "m"}\n'
        '{"id": "a", "model": "m1"}\n'
        '{"id": "a", "model": "m2"}\n'
        '\n', encoding="utf-8")
    rows = mod.load_gen_manifest(tmp_path)
    # Malformed JSON warns; non-dict and id-less lines skip silently;
    # the later duplicate id overwrites the earlier one.
    assert rows == {"a": {"id": "a", "model": "m2"}}
    assert capsys.readouterr().err == \
        "[warn] skipping malformed manifest line in manifest.jsonl\n"


def test_load_gen_manifest_empty_file_returns_empty_dict_not_none(tmp_path):
    mod = _load_score_script()
    (tmp_path / "manifest.jsonl").write_text("", encoding="utf-8")
    assert mod.load_gen_manifest(tmp_path) == {}
    assert mod.load_gen_manifest(tmp_path / "no_such_dir") is None


def test_build_summary_all_failed_zero_rates_and_key_order():
    mod = _load_score_script()
    rows = [SimpleNamespace(id="a", category="poster", script=None),
            SimpleNamespace(id="b", category="sign", script=None)]
    scored = {
        "a": {"id": "a", "category": "poster",
              "error": "FileNotFoundError: missing a.png"},
        "b": {"id": "b", "category": "sign", "error": "RuntimeError: boom"},
    }
    summary = mod.build_summary(rows, scored, "chi_tra+eng", 11, None)
    assert list(summary.keys()) == [
        "scorer", "ocr_langs", "psm", "total", "scored", "failed",
        "exact_hit_rate", "mean_char_recall", "per_category_char_recall"]
    assert summary["scored"] == 0
    assert summary["failed"] == ["a", "b"]  # insertion (file) order
    assert summary["exact_hit_rate"] == 0.0
    assert summary["mean_char_recall"] == 0.0
    assert summary["per_category_char_recall"] == {}


def test_build_summary_manifest_without_model_or_repo_keys():
    mod = _load_score_script()
    rows = [SimpleNamespace(id="a", category="poster", script=None)]
    scored = {"a": {"id": "a", "category": "poster", "exact_hit": True,
                    "char_recall": 0.66667}}
    manifest = {"z": {"id": "z", "repo_id": "R/x"}, "a": {"id": "a"}}
    summary = mod.build_summary(rows, scored, "chi_tra+eng", 6, manifest)
    assert summary["models"] == []       # no row carried a model
    assert summary["model"] is None      # len(models) != 1
    assert summary["repo_ids"] == ["R/x"]
    # Manifest ids that were never scored never count as no_provenance.
    assert "no_provenance" not in summary
    assert summary["mean_char_recall"] == 0.6667


# -- CLI edges ---------------------------------------------------------------


def test_cli_seed_row_with_empty_expected_text_rejected_before_output(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001", expected_text="")])
    _prime_cli(mod, monkeypatch)
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    with pytest.raises(ValueError, match="must be a non-empty string"):
        mod.main()
    assert not (img_dir / "text_scores.jsonl").exists()


def test_cli_argparse_exit_2_exact_messages(tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    monkeypatch.setattr(sys, "argv", ["score_cjk_text.py"])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.endswith(
        "score_cjk_text.py: error: the following arguments are required: "
        "--images\n")
    monkeypatch.setattr(sys, "argv", ["score_cjk_text.py", "--images", "i",
                                      "--psm", "abc"])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.endswith(
        "score_cjk_text.py: error: argument --psm: invalid int value: "
        "'abc'\n")


def test_cli_missing_images_dir_scores_per_row_errors(
        tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")], images=False)
    _prime_cli(mod, monkeypatch)
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 1
    assert capsys.readouterr().err == \
        "T2I-X-001: FAILED (FileNotFoundError: missing T2I-X-001.png)\n"
    rows = _read_rows(img_dir / "text_scores.jsonl")
    assert sorted(rows[0].keys()) == ["category", "error", "id", "image",
                                      "scorer"]


def test_cli_out_nested_missing_parent_raises_unhandled(
        tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")])
    _prime_cli(mod, monkeypatch)
    nested = tmp_path / "no" / "such" / "scores.jsonl"
    monkeypatch.setattr(sys, "argv",
                        _argv(img_dir, seed, "--out", str(nested)))
    with pytest.raises(FileNotFoundError):
        mod.main()
    # The append-mode open fails before any per-row stdout or output file.
    assert capsys.readouterr().out == ""
    assert not nested.exists()


def test_cli_resume_malformed_line_propagates_jsondecodeerror(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")])
    _prime_cli(mod, monkeypatch)
    (img_dir / "text_scores.jsonl").write_text("not json\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    with pytest.raises(json.JSONDecodeError,
                       match=re.escape("Expecting value: line 1 column 1 "
                                       "(char 0)")):
        mod.main()


def test_cli_ghost_kept_row_lifts_scored_above_total_and_exits_0(
        tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")])
    _prime_cli(mod, monkeypatch)
    # A prior row whose id is no longer in the seed is still kept (resume
    # filters on scorer version only) and counts toward summary.scored.
    ghost = {"id": "GHOST", "category": "poster", "scorer": "cjk-text-1",
             "ocr_langs": "chi_tra+eng", "exact_hit": True,
             "char_recall": 1.0}
    (img_dir / "text_scores.jsonl").write_text(
        json.dumps(ghost, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 0
    assert "wrote 2 rows" in capsys.readouterr().out
    summary = json.loads(
        (img_dir / "text_scores.summary.json").read_text(encoding="utf-8"))
    assert summary["total"] == 1
    assert summary["scored"] == 2  # observed: kept ghost rows count


def test_cli_strict_mid_loop_keeps_written_rows_and_skips_summary(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(
        tmp_path, [_seed_row("T2I-X-001"), _seed_row("T2I-X-002")],
        images=False)
    (img_dir / "T2I-X-001.png").write_bytes(b"fake-png")  # row 2 missing
    _prime_cli(mod, monkeypatch)
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed, "--strict"))
    with pytest.raises(FileNotFoundError, match="missing T2I-X-002.png"):
        mod.main()
    # Row 1 was appended and flushed before the raise; no summary sidecar.
    rows = _read_rows(img_dir / "text_scores.jsonl")
    assert [r["id"] for r in rows] == ["T2I-X-001"]
    assert "error" not in rows[0]
    assert not (img_dir / "text_scores.summary.json").exists()


def test_cli_manifest_backfill_never_overwrites_existing_model(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")])
    _prime_cli(mod, monkeypatch)
    (img_dir / "manifest.jsonl").write_text(
        json.dumps({"id": "T2I-X-001", "model": "new-model",
                    "repo_id": "R/x"}) + "\n", encoding="utf-8")
    prior = {"id": "T2I-X-001", "category": "poster", "scorer": "cjk-text-1",
             "ocr_langs": "chi_tra+eng", "exact_hit": True,
             "char_recall": 1.0, "model": "old-model"}
    (img_dir / "text_scores.jsonl").write_text(
        json.dumps(prior, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 0
    rows = _read_rows(img_dir / "text_scores.jsonl")
    assert rows[0]["model"] == "old-model"  # setdefault, not assignment


def test_cli_manifest_mixed_model_and_modelless_row_crashes_sorted(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(
        tmp_path, [_seed_row("T2I-X-001"), _seed_row("T2I-X-002")])
    _prime_cli(mod, monkeypatch)
    (img_dir / "manifest.jsonl").write_text(
        json.dumps({"id": "T2I-X-001", "model": "qwen"}) + "\n"
        + json.dumps({"id": "T2I-X-002"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    # {None, "qwen"} has len > 1, so the mixed-models branch sorts a
    # None/str set — observed to raise before any scoring happens.
    with pytest.raises(TypeError, match=re.escape(
            "'<' not supported between instances of 'str' and 'NoneType'")):
        mod.main()
    assert not (img_dir / "text_scores.jsonl").exists()


def test_cli_script_pack_missing_abort_exact_stderr(
        tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001", script="hans")])
    _prime_cli(mod, monkeypatch, packs=("chi_tra", "eng"))
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 1
    assert capsys.readouterr().err == (
        "seed rows carry script tags needing tesseract packs ['chi_sim'] "
        "(have: ['chi_tra', 'eng']) — install tesseract-ocr-chi-sim / "
        "tesseract-ocr-chi-tra\n")
    assert not (img_dir / "text_scores.jsonl").exists()


def test_cli_mixed_models_warning_exact_stderr(tmp_path, monkeypatch, capsys):
    mod = _load_score_script()
    seed, img_dir = _setup(
        tmp_path, [_seed_row("T2I-X-001"), _seed_row("T2I-X-002")])
    _prime_cli(mod, monkeypatch)
    (img_dir / "manifest.jsonl").write_text(
        json.dumps({"id": "T2I-X-001", "model": "z-image-turbo",
                    "repo_id": "Z/b"}) + "\n"
        + json.dumps({"id": "T2I-X-002", "model": "qwen-image-2512",
                      "repo_id": "Q/a"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 0
    assert capsys.readouterr().err == (
        "[warn] manifest mixes models ['qwen-image-2512', 'z-image-turbo'] "
        "— this summary aggregates them; score each model in its own dir\n")


def test_cli_row_without_manifest_entry_lands_in_no_provenance(
        tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(
        tmp_path, [_seed_row("T2I-X-001"), _seed_row("T2I-X-002")],
        images=False)
    (img_dir / "T2I-X-001.png").write_bytes(b"fake-png")  # row 2 missing
    _prime_cli(mod, monkeypatch)
    (img_dir / "manifest.jsonl").write_text(
        json.dumps({"id": "T2I-X-002", "model": "m", "repo_id": "R/x"})
        + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed))
    assert mod.main() == 1
    rows = _read_rows(img_dir / "text_scores.jsonl")
    # Scored row has no manifest entry -> no "model" key on the record.
    assert "model" not in rows[0]
    summary = json.loads(
        (img_dir / "text_scores.summary.json").read_text(encoding="utf-8"))
    assert summary["no_provenance"] == ["T2I-X-001"]
    assert summary["failed"] == ["T2I-X-002"]


def test_cli_negative_psm_passes_through_unvalidated(tmp_path, monkeypatch):
    mod = _load_score_script()
    seed, img_dir = _setup(tmp_path, [_seed_row("T2I-X-001")])
    calls = []
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(mod, "tesseract_languages",
                        lambda: {"chi_tra", "eng"})
    monkeypatch.setattr(mod, "ocr_image",
                        lambda path, langs, psm: calls.append(psm)
                        or "夜雨偵探")
    monkeypatch.setattr(sys, "argv", _argv(img_dir, seed, "--psm", "-1"))
    assert mod.main() == 0
    assert calls == [-1]  # observed: argparse int is passed through as-is
    rec = _read_rows(img_dir / "text_scores.jsonl")[0]
    assert rec["psm"] == -1
