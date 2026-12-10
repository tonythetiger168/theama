# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.data.annotation_review + the two review CLIs.

Covers the edges the happy-path suite (test_m2_annotation_review.py) leaves
unpinned: loader blank-line/absolute/non-dict/missing-key behaviour, sampler
n==len identity and single-draw bucket choice, suggest_thresholds empty /
single-class / exact-minimum / precision extremes with undecided counting,
calibrate's basename fallback, id-based unmatched dedup, non-bool label
exclusion, the bool-score quirk (isinstance(bool, float) chain), caption-edit
edges, write_review_page's caption fallback chain with payload escaping and
empty-row pages, plus both CLIs' failure/edge exits. All CPU, no network,
no GPU, no real weights. Mirrors test_p1b_manifest_stats_boundaries.py.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotation_review import (  # noqa: E402
    AnnotatedRow,
    calibrate,
    load_annotated_rows,
    select_review_sample,
    suggest_thresholds,
    write_review_page,
)


def _annotated_row(i: int, music: float, text: float, *, annotation: bool = True) -> dict:
    has_bgm = True if music >= 0.55 else (False if music <= 0.25 else None)
    subs = True if text >= 0.4 else (False if text <= 0.1 else None)
    row = {
        "video": f"media/v{i}.mp4", "audio": f"media/a{i}.wav",
        "caption": f"clip {i}", "source": "pexels",
        "has_bgm": has_bgm, "music_only": False, "burned_subtitles": subs,
    }
    if annotation:
        row["annotation"] = {
            "has_bgm": {"source": "heuristic-v1", "score": {"music": music}},
            "burned_subtitles": {"source": "heuristic-v1", "score": {"text_frames": text}},
        }
    return row


def _manifest(tmp_path: Path, rows: list[dict], *, name: str = "annotated.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _key(tmp_path: Path, i: int) -> str:
    return str((tmp_path / "media" / f"v{i}.mp4").resolve())


# ---- load_annotated_rows -----------------------------------------------------


def test_load_rows_skips_blanks_and_resolves_paths(tmp_path):
    # blank and whitespace-only lines are skipped, not errors
    rows = [_annotated_row(0, 0.9, 0.0), _annotated_row(1, 0.0, 0.9)]
    path = _manifest(tmp_path, rows)
    path.write_text("\n".join(["", json.dumps(rows[0]), "   ", json.dumps(rows[1])]) + "\n")
    loaded = load_annotated_rows(path)
    assert len(loaded) == 2
    # relative video is resolved against the manifest's own directory
    assert loaded[0].video_key == _key(tmp_path, 0)
    # absolute video stays absolute through the same resolve() pass
    abs_row = _manifest(tmp_path, [{"video": str(tmp_path / "x.mp4"), "audio": "a.wav"}],
                        name="abs.jsonl")
    assert load_annotated_rows(abs_row)[0].video_key == str((tmp_path / "x.mp4").resolve())


def test_load_rows_bad_json_shapes_pin_observed(tmp_path):
    # non-dict JSON row: json.loads succeeds, then obj["video"] raises TypeError
    list_row = tmp_path / "list.jsonl"
    list_row.write_text(json.dumps([1, 2]) + "\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_annotated_rows(list_row)
    # dict row without "video" -> KeyError, pinned as observed
    no_key = tmp_path / "nokey.jsonl"
    no_key.write_text(json.dumps({"audio": "a.wav"}) + "\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_annotated_rows(no_key)


# ---- select_review_sample ----------------------------------------------------


def test_select_sample_exact_len_identity_and_single_draw(tmp_path):
    rows = [_annotated_row(i, 0.9, 0.0) for i in range(3)] + \
           [_annotated_row(3 + i, 0.0, 0.9) for i in range(2)]
    loaded = load_annotated_rows(_manifest(tmp_path, rows))
    # n >= len(rows) short-circuits to the full list in original order (no rng)
    assert select_review_sample(loaded, len(loaded), seed=0) == loaded
    assert select_review_sample(loaded, len(loaded), seed=7) == loaded
    # n=1 across two buckets: base=0, remainder goes to the largest bucket
    single = select_review_sample(loaded, 1, seed=0)
    assert len(single) == 1 and single[0].label("has_bgm") is True
    assert single == select_review_sample(loaded, 1, seed=0)  # deterministic draw


# ---- suggest_thresholds -------------------------------------------------------


def test_suggest_thresholds_class_presence_boundaries():
    # no pairs at all -> insufficient with zero counts
    assert suggest_thresholds([]) == {
        "status": "insufficient", "false_labels": 0, "true_labels": 0}
    # one class only -> insufficient, counts reported per class
    only_false = suggest_thresholds([(0.1, False)] * 5)
    assert only_false["status"] == "insufficient"
    assert only_false["false_labels"] == 5 and only_false["true_labels"] == 0
    # exactly min_per_class per class is enough; min_per_class-1 is not
    pairs = [(s, False) for s in (0.0, 0.1, 0.2, 0.3, 0.4)] + \
            [(s, True) for s in (0.5, 0.6, 0.7, 0.8, 0.9)]
    ok = suggest_thresholds(pairs)
    assert ok["status"] == "ok" and ok["lo"] == 0.4 and ok["hi"] == 0.5
    assert suggest_thresholds(pairs[:9])["status"] == "insufficient"
    # a larger min_per_class requirement demotes the same data to insufficient
    assert suggest_thresholds(pairs, min_per_class=6)["status"] == "insufficient"


def test_suggest_thresholds_precision_extremes_and_undecided():
    false = [round(0.09 * i, 2) for i in range(10)]   # 0.0 .. 0.81
    true = [round(0.9 + 0.01 * i, 2) for i in range(10)]  # 0.9 .. 0.99
    pairs = [(s, False) for s in false] + [(s, True) for s in true]
    # precision 0.9: lo=false[idx 8]=0.72, hi=true[idx 1]=0.91; the leftover
    # false 0.81 and true 0.9 sit strictly between -> undecided=2, coverage 1-2/20
    mid = suggest_thresholds(pairs, precision=0.9)
    assert mid == {"status": "ok", "lo": 0.72, "hi": 0.91, "coverage": 0.9}
    # precision 1.0: lo is the largest false, hi the smallest true, nothing
    # can sit strictly between them -> undecided=0, coverage 1.0
    full = suggest_thresholds(pairs, precision=1.0)
    assert full == {"status": "ok", "lo": 0.81, "hi": 0.9, "coverage": 1.0}
    # precision outside (0, 1] is not validated: the index arithmetic only
    # lower-clamps, so both 0 and >1 walk off the sorted list -> IndexError,
    # pinned as observed (callers pass argparse floats straight through)
    with pytest.raises(IndexError):
        suggest_thresholds(pairs, precision=2.0)
    with pytest.raises(IndexError):
        suggest_thresholds(pairs, precision=0.0)


# ---- calibrate ----------------------------------------------------------------


def test_calibrate_basename_fallback_and_unmatched_dedup(tmp_path):
    rows = load_annotated_rows(_manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)]))
    # review.html exports absolute keys, annotate's --sidecar uses basenames:
    # a basename-keyed sidecar still matches (lookup falls back to Path.name)
    entry = {"has_bgm": True}
    rep = calibrate(rows, {"v0.mp4": entry})
    assert rep["reviewed"] == 1 and rep["unmatched_sidecar"] == 0
    # load_sidecar aliases raw + basename + resolved to the SAME entry object:
    # two keys pointing at one object match once and count zero unmatched (id dedup)
    rep2 = calibrate(rows, {"v0.mp4": entry, "alias.mp4": entry})
    assert rep2["reviewed"] == 1 and rep2["unmatched_sidecar"] == 0
    # two distinct-but-equal dicts under two keys: only the matched one is
    # consumed; the other counts as one unmatched sidecar row
    rep3 = calibrate(rows, {"v0.mp4": {"has_bgm": True}, "other.mp4": {"has_bgm": True}})
    assert rep3["reviewed"] == 1 and rep3["unmatched_sidecar"] == 1


def test_calibrate_label_and_score_edges(tmp_path):
    rows = load_annotated_rows(_manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)]))
    # non-bool sidecar labels are excluded from both confusion and accuracy
    rep = calibrate(rows, {"v0.mp4": {"has_bgm": "true"}})
    assert rep["reviewed"] == 1
    assert rep["fields"]["has_bgm"]["confusion"] == {}
    assert rep["fields"]["has_bgm"]["heuristic_accuracy"] is None
    assert "suggestion" not in rep["fields"]["has_bgm"]
    # bool scores ride through isinstance(True, (int, float)) and become 1.0:
    # pinned as observed quirk (sidecar loaders reject bools; raw dicts do not)
    trues = [AnnotatedRow(row={"video": f"t{i}", "has_bgm": True,
                               "annotation": {"has_bgm": {"score": {"music": True}}}},
                          video_key=f"t{i}") for i in range(5)]
    falses = [AnnotatedRow(row={"video": f"f{i}", "has_bgm": False,
                                "annotation": {"has_bgm": {"score": {"music": 0}}}},
                           video_key=f"f{i}") for i in range(5)]
    side = {f"t{i}": {"has_bgm": True} for i in range(5)}
    side.update({f"f{i}": {"has_bgm": False} for i in range(5)})
    rep2 = calibrate(trues + falses, side)
    sug = rep2["fields"]["has_bgm"]["suggestion"]
    assert sug["status"] == "ok" and sug["lo"] == 0.0 and sug["hi"] == 1.0
    # a missing or non-dict score contributes no pair, leaving no suggestion
    row_ns = AnnotatedRow(row={"video": "n0", "has_bgm": True, "annotation": {}},
                          video_key="n0")
    rep3 = calibrate([row_ns], {"n0": {"has_bgm": True}})
    assert rep3["fields"]["has_bgm"]["confusion"] == {"True->True": 1}
    assert "suggestion" not in rep3["fields"]["has_bgm"]


def test_calibrate_caption_edited_and_thresholds_gating(tmp_path):
    rows = load_annotated_rows(_manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)]))
    # non-string sidecar caption is ignored by the edit counter
    assert calibrate(rows, {"v0.mp4": {"audio_caption": None}})["audio_caption_edited"] == 0
    # a row without the audio_caption key vs a string sidecar caption counts
    # as an edit (entry["audio_caption"] != row.get("audio_caption") -> None),
    # pinned as observed
    rep = calibrate(rows, {"v0.mp4": {"audio_caption": "Rewritten caption."}})
    assert rep["audio_caption_edited"] == 1
    # overlap suggestion never reaches report["thresholds"]
    mixed = [(0.5, True), (0.5, False)] * 5
    rows_m = []
    side_m = {}
    for i, (score, human) in enumerate(mixed):
        rows_m.append(AnnotatedRow(
            row={"video": f"w{i}", "has_bgm": None,
                 "annotation": {"has_bgm": {"score": {"music": score}}}},
            video_key=f"w{i}"))
        side_m[f"w{i}"] = {"has_bgm": human}
    rep2 = calibrate(rows_m, side_m)
    assert rep2["fields"]["has_bgm"]["suggestion"]["status"] == "overlap"
    assert rep2["thresholds"] == {}


# ---- write_review_page --------------------------------------------------------


def test_write_review_page_caption_fallback_and_escaping(tmp_path):
    # audio_caption fallback chain: audio_caption -> caption -> ""; an absent
    # audio_caption key falls through to caption, pinned as observed
    row = AnnotatedRow(row={"video": "v.mp4", "caption": "cap <tag>", "has_bgm": True},
                       video_key=str((tmp_path / "v.mp4").resolve()))
    out = tmp_path / "review"
    page = write_review_page([row], out)
    items = json.loads((out / "review_items.json").read_text(encoding="utf-8"))
    assert items[0]["audio_caption"] == "cap <tag>"
    # payload is JSON-embedded with "<" escaped, never raw HTML
    text = page.read_text(encoding="utf-8")
    assert "\\u003c" in text and "cap <tag>" not in text
    # both keys absent -> empty string caption
    bare = AnnotatedRow(row={"video": "w.mp4", "has_bgm": False},
                        video_key=str((tmp_path / "w.mp4").resolve()))
    out2 = tmp_path / "review2"
    write_review_page([bare], out2)
    items2 = json.loads((out2 / "review_items.json").read_text(encoding="utf-8"))
    assert items2[0]["audio_caption"] == ""
    # empty sample still produces a working page with an empty ITEMS array
    out3 = tmp_path / "review3"
    page3 = write_review_page([], out3)
    assert json.loads((out3 / "review_items.json").read_text(encoding="utf-8")) == []
    assert "const ITEMS = [];" in page3.read_text(encoding="utf-8")


# ---- CLIs ---------------------------------------------------------------------


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(name: str, argv: list[str], monkeypatch) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", [name, *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = _script(name).main()
    return rc, out.getvalue(), err.getvalue()


def test_make_review_sheet_cli_edges(tmp_path, monkeypatch):
    # empty manifest -> exit 1 with the explicit message
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    rc, _, err = _run("make_review_sheet", ["--manifest", str(empty),
                                            "--out", str(tmp_path / "o1")], monkeypatch)
    assert rc == 1 and "manifest has no valid rows" in err
    # rows without any annotation: warning on stderr, but still exit 0 and sample
    noann = _manifest(tmp_path, [_annotated_row(i, 0.9, 0.0, annotation=False)
                                 for i in range(3)], name="noann.jsonl")
    rc, out, err = _run("make_review_sheet", ["--manifest", str(noann),
                                              "--out", str(tmp_path / "o2")], monkeypatch)
    assert rc == 0 and "run annotate_av_manifest.py first" in err
    assert json.loads(out)["sampled"] == 3
    # --n 0: select_review_sample's ValueError propagates out of main (pin observed)
    one = _manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)], name="one.jsonl")
    monkeypatch.setattr(sys, "argv", ["make_review_sheet", "--manifest", str(one),
                                      "--out", str(tmp_path / "o3"), "--n", "0"])
    with pytest.raises(ValueError, match="sample size must be positive"):
        _script("make_review_sheet").main()


def test_calibrate_annotations_cli_edges(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, [_annotated_row(i, 0.9, 0.0) for i in range(2)])
    side = tmp_path / "review.jsonl"
    side.write_text("".join(
        json.dumps({"video": _key(tmp_path, i), "has_bgm": True}) + "\n"
        for i in range(2)), encoding="utf-8")
    # insufficient labels -> thresholds {} : the write path is NOT created and
    # the report carries no "written" key, yet exit stays 0 (reviewed > 0)
    target = tmp_path / "thresholds.json"
    rc, out, _ = _run("calibrate_annotations",
                      ["--manifest", str(manifest), "--sidecar", str(side),
                       "--write-thresholds", str(target)], monkeypatch)
    report = json.loads(out)
    assert rc == 0 and report["thresholds"] == {}
    assert "written" not in report and not target.exists()
    # missing sidecar -> exit 1 via the load guard
    rc, _, _ = _run("calibrate_annotations",
                    ["--manifest", str(manifest), "--sidecar", str(tmp_path / "nope.jsonl")],
                    monkeypatch)
    assert rc == 1
    # --precision 1.0 passes through to the suggestion layer
    manifest2 = _manifest(tmp_path, [_annotated_row(i, 0.1 if i < 5 else 0.9, 0.0)
                                     for i in range(10)], name="m2.jsonl")
    side2 = tmp_path / "review2.jsonl"
    side2.write_text("".join(
        json.dumps({"video": _key(tmp_path, i), "has_bgm": i >= 5}) + "\n"
        for i in range(10)), encoding="utf-8")
    rc, out, _ = _run("calibrate_annotations",
                      ["--manifest", str(manifest2), "--sidecar", str(side2),
                       "--precision", "1.0"], monkeypatch)
    assert rc == 0
    sug = json.loads(out)["fields"]["has_bgm"]["suggestion"]
    assert sug == {"status": "ok", "lo": 0.1, "hi": 0.9, "coverage": 1.0}
