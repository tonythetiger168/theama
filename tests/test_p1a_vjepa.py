# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2.1 scorer + human-pair validation (CPU, tiny fake models)."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from theama.reward import human_pairs as hp  # noqa: E402
from theama.reward import vjepa  # noqa: E402
from theama.reward.vjepa import (  # noqa: E402
    VJEPAConfig,
    VJEPAScorer,
    motion_amount,
    window_starts,
)


def test_config_tag_and_rejections():
    assert VJEPAConfig().tag == "vjepa21_giant_fps4_c8_t4_s2"
    assert VJEPAConfig(fps=8).tag != VJEPAConfig().tag
    for bad in ({"variant": "large"}, {"context_frames": 3}, {"target_frames": 0},
                {"stride": 0}, {"fps": 0}):
        with pytest.raises(ValueError):
            VJEPAConfig(**bad)


def test_windows_and_motion():
    assert window_starts(20, 12, 2) == [0, 2, 4, 6, 8]
    with pytest.raises(ValueError):
        window_starts(11, 12, 2)
    still = np.zeros((3, 4, 4, 3), np.uint8)
    flicker = still.copy()
    flicker[1] = 255
    assert motion_amount(still) == 0.0
    assert motion_amount(flicker) == pytest.approx(1.0)


def test_repo_must_be_pinned(tmp_path):
    with pytest.raises(RuntimeError, match=vjepa.VJEPA_COMMIT):
        VJEPAScorer(tmp_path, tmp_path / "x.pt").build()


def _fake_scorer(monkeypatch, sign):
    """Encoder returns four levels of features; predictor returns ``sign`` times
    the (normalised) true target, so surprise is exactly 0 or 2."""
    torch = pytest.importorskip("torch")
    width = 8
    monkeypatch.setitem(vjepa.VARIANTS, "giant", ("x", "x", width))
    table = torch.randn(1, 6 * 4, 4 * width, generator=torch.Generator().manual_seed(0))
    calls = []

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x, masks=None, training=False):
            assert training and x.shape == (1, 3, 12, 32, 32)
            calls.append(masks)
            return table if masks is None else table[:, masks[0][0]]

    class Predictor(torch.nn.Module):
        def forward(self, seen, ctx, tgt, mod, mask_index):
            assert seen.shape[1] == ctx[0].shape[1] == 16
            assert tgt[0][0].tolist() == list(range(16, 24))
            levels = table[:, tgt[0][0]].split(width, -1)
            out = [torch.nn.functional.layer_norm(v, (width,)) for v in levels]
            return sign * torch.cat(out, -1), None

    scorer = VJEPAScorer(".", "x", device="cpu")
    scorer.set_models(Encoder(), Predictor())
    return scorer, calls


@pytest.mark.parametrize("sign, expected", [(1, 0.0), (-1, 2.0)])
def test_surprise_direction(monkeypatch, sign, expected):
    scorer, calls = _fake_scorer(monkeypatch, sign)
    res = scorer.score_frames(np.zeros((14, 32, 32, 3), np.uint8))
    assert res.dims["surprise"] == pytest.approx(expected, abs=1e-5)
    assert res.overall == pytest.approx(-expected, abs=1e-5)
    # Two windows; each encodes the full window once and the context once.
    assert [m is None for m in calls] == [True, False] * 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_load_frames_crops_without_padding(tmp_path):
    clip = tmp_path / "c.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=640x352:rate=24:duration=5.06", str(clip)], check=True)
    frames = vjepa.load_frames(clip, 4)
    assert frames.shape == (20, 384, 384, 3)
    assert not np.array_equal(frames[-1], frames[-2])


# ---- human pairs -----------------------------------------------------------

TAG = "vjepa21_test"


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _data(n, scorer):
    """n pairs; the human winner alternates between more and less motion."""
    scores, labels = [], []
    for i in range(n):
        win_motion, lose_motion = (0.4, 0.2) if i % 2 else (0.2, 0.4)
        a, b = f"p{i}/a.mp4", f"p{i}/b.mp4"
        for video, motion, won in ((a, win_motion, True), (b, lose_motion, False)):
            scores.append({"prompt_id": f"p{i}", "prompt": f"x {i}", "video": video,
                           "video_sha256": _sha(video), "reward": TAG,
                           "overall": scorer(motion, won), "dims": {"motion": motion}})
        labels.append({"prompt_id": f"p{i}", "prompt": f"x {i}", "video_a": a, "video_b": b,
                       "sha256_a": _sha(a), "sha256_b": _sha(b), "choice": "a"})
    return scores, labels


def _set_prompt(scores, labels, i, prompt):
    for row in (*scores[2 * i : 2 * i + 2], labels[i]):
        row["prompt"] = prompt


def _swap(row, choice):
    return {**row, "sha256_a": row["sha256_b"], "sha256_b": row["sha256_a"], "choice": choice}


def _freeze(labels):
    """Manifest text for these pairs, and the labels.jsonl text tied to it."""
    text = json.dumps({"pairs": [{k: v for k, v in r.items() if k != "choice"} for r in labels]})
    rows = [{**r, "manifest_sha256": _sha(text)} for r in labels]
    return text, "\n".join(map(json.dumps, rows))


def test_good_scorer_passes_and_small_sample_does_not():
    good = hp.evaluate(*_data(100, lambda m, won: float(won)), TAG)
    assert good["passed"] and good["motion_balanced_accuracy"] == 1.0
    assert not hp.evaluate(*_data(98, lambda m, won: float(won)), TAG)["passed"]


def test_stillness_scorer_fails_even_with_high_accuracy():
    scores, labels = _data(200, lambda m, won: -m)
    # Keep every "winner moves less" pair and only 20 of the others.
    labels = [r for i, r in enumerate(labels) if i % 2 == 0 or i < 40]
    report = hp.evaluate(scores, labels, TAG)
    assert report["accuracy"] > 0.8
    assert report["motion_balanced_accuracy"] == 0.5
    assert not report["passed"]


def test_equal_scores_are_misses_and_missing_scores_block():
    assert hp.evaluate(*_data(100, lambda m, won: 1.0), TAG)["accuracy"] == 0.0
    scores, labels = _data(110, lambda m, won: float(won))
    report = hp.evaluate(scores[2:], labels, TAG)
    assert report["missing_scores"] == 1 and not report["passed"]


def test_labels_must_match_the_frozen_manifest():
    _, labels = _data(3, lambda m, won: 0.0)
    labels.append(_swap(labels[0], "b"))
    manifest, text = _freeze(labels)
    assert len(hp.parse_labels(text + "\n\n", manifest)) == 4
    rows = [json.loads(x) for x in text.splitlines()]

    def broken(**change):
        return "\n".join(map(json.dumps, [{**rows[0], **change}, *rows[1:]]))

    without_digest = {k: v for k, v in rows[0].items() if k != "sha256_a"}
    for bad in (
        broken(choice="c"),
        broken(sha256_a=_sha("replaced clip")),
        broken(sha256_a="abc"),
        broken(sha256_a=rows[0]["sha256_b"]),
        broken(prompt="edited prompt"),
        broken(manifest_sha256=_sha("other")),
        "\n".join(map(json.dumps, [without_digest, *rows[1:]])),
        "\n".join(map(json.dumps, rows[1:])),  # one pair left out
        text + "\n" + json.dumps(rows[0]),  # one pair judged twice
        "{", "[]",
    ):
        with pytest.raises(ValueError):
            hp.parse_labels(bad, manifest)
    with pytest.raises(ValueError):
        hp.parse_labels(text, manifest + " ")


def test_join_uses_bytes_and_prompt_not_path():
    scores, labels = _data(100, lambda m, won: float(won))
    for row in scores:
        row["video"] = "/moved/" + row["video"]
    assert hp.evaluate(scores, labels, TAG)["passed"]
    for field, value in (("video_sha256", _sha("new bytes")), ("prompt", "edited")):
        changed = [{**scores[0], field: value}, *scores[1:]]
        report = hp.evaluate(changed, labels, TAG)
        assert report["missing_scores"] == 1 and not report["passed"]


def test_sample_pairs_same_prompt_unique_and_reproducible():
    items = [(f"p{p}", f"p{p}/{c}.mp4", f"prompt {p}", _sha(f"{p}{c}"))
             for p in range(5) for c in range(4)]
    pairs = hp.sample_pairs(items, 20, seed=1)
    assert pairs == hp.sample_pairs(items, 20, seed=1)
    assert len({frozenset((p["video_a"], p["video_b"])) for p in pairs}) == 20
    assert all(p["video_a"].split("/")[0] == p["video_b"].split("/")[0] for p in pairs)
    assert len(hp.sample_pairs(items, 999)) == 30
    # The same bytes under a new path, or under another prompt, add nothing.
    copies = [("p0", "p0/copy.mp4", "prompt 0", _sha("00")),
              ("p1", "p1/copy.mp4", "prompt 1", _sha("00"))]
    assert len(hp.sample_pairs(items + copies, 999)) == 30


def test_page_escapes_prompt():
    page = hp.render_page([{"prompt": "</script><b>"}], "k", "m")
    assert page.count("</script>") == 1


# ---- CLIs ------------------------------------------------------------------


def _run(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    return module.main()


def test_pref_pairs_refuse_vjepa_until_validated(tmp_path, monkeypatch):
    import make_pref_pairs
    import validate_scorer

    scores, labels = _data(100, lambda m, won: float(won))
    for row in scores:  # real files, because pairing re-hashes them
        path = tmp_path / row["video"]
        path.parent.mkdir(exist_ok=True)
        path.write_text(row["video"])
        row["video"] = str(path)
    s, lab, man, rep, out = (tmp_path / n for n in ("s", "l", "m", "r", "p"))
    s.write_text("\n".join(map(json.dumps, scores)))
    base = ("--scores", s, "--out", out)
    human = ("--validation-scores", s, "--validation-labels", lab, "--validation-manifest", man)
    check = ("--scores", s, "--labels", lab, "--manifest", man, "--out", rep)
    assert _run(monkeypatch, make_pref_pairs, *base) == 1

    def judge(rows):
        manifest, text = _freeze(rows)
        man.write_text(manifest)
        lab.write_text(text)

    judge(labels[:50])
    assert _run(monkeypatch, validate_scorer, *check) == 1
    assert _run(monkeypatch, make_pref_pairs, *base, *human) == 1
    assert not out.exists()

    judge(labels)
    assert _run(monkeypatch, make_pref_pairs, *base, *human[:4]) == 1
    assert _run(monkeypatch, validate_scorer, *check) == 0
    assert json.loads(rep.read_text())["manifest_sha256"] == _sha(man.read_text())
    assert _run(monkeypatch, make_pref_pairs, *base, *human) == 0
    pair = json.loads(out.read_text().splitlines()[0])
    assert pair["win_sha256"] == _sha("p0/a.mp4")
    # Validation of one version does not clear scores made by another.
    other = tmp_path / "other.jsonl"
    other.write_text("\n".join(json.dumps({**r, "reward": TAG + "_new"}) for r in scores))
    assert _run(monkeypatch, make_pref_pairs, "--scores", other, "--out", out, *human) == 1
    # Replacing a clip in place blocks pairing, and blocks encoding older pairs.
    Path(scores[0]["video"]).write_text("other bytes")
    out2 = tmp_path / "second.jsonl"
    assert _run(monkeypatch, make_pref_pairs, "--scores", s, "--out", out2, *human) == 1
    assert not out2.exists()
    import encode_pairs

    assert _run(monkeypatch, encode_pairs, "--pairs", out, "--out", tmp_path / "lat") == 1
    assert not (tmp_path / "lat").exists()


def test_tag_follows_weights_and_code(tmp_path, monkeypatch):
    ckpt, code = tmp_path / "w.pt", tmp_path / "code.py"
    ckpt.write_bytes(b"one")
    code.write_text("v1")
    monkeypatch.setattr(vjepa, "__file__", str(code))
    tags = [vjepa.reward_tag(VJEPAConfig(), ckpt)]
    assert tags[0] == vjepa.reward_tag(VJEPAConfig(), ckpt)
    ckpt.write_bytes(b"two")
    tags.append(vjepa.reward_tag(VJEPAConfig(), ckpt))
    code.write_text("v2")
    tags.append(vjepa.reward_tag(VJEPAConfig(), ckpt))
    assert len(set(tags)) == 3
    assert all(t.startswith(VJEPAConfig().tag) for t in tags)


def test_many_pairs_from_few_prompts_do_not_pass():
    scores, labels = _data(120, lambda m, won: float(won))
    for i in range(120):
        _set_prompt(scores, labels, i, f"x {i % 5}")  # five sources under 120 ids
    report = hp.evaluate(scores, labels, TAG)
    assert report["independent_prompts"] == 5 and not report["passed"]


def test_interval_blocks_results_carried_by_a_few_prompts():
    # Right on 14 prompts and wrong on 7, on both motion sides: 67% agreement,
    # but the prompts disagree too much to rule out chance.
    scores, labels = _data(210, lambda m, won: float(won))
    for i in range(210):
        group = i // 2 % 21
        _set_prompt(scores, labels, i, f"x {group}")
        if group >= 14:
            for row in scores[2 * i : 2 * i + 2]:
                row["overall"] *= -1
    report = hp.evaluate(scores, labels, TAG)
    assert report["motion_balanced_accuracy"] == pytest.approx(2 / 3)
    assert report["reasons"] == ["95% interval does not exclude chance"]


def test_repeats_measure_consistency_without_adding_evidence():
    scores, labels = _data(100, lambda m, won: float(won))
    again = [_swap(r, c) for r, c in zip(labels[:4], ("b", "b", "b", "a"))]
    report = hp.evaluate(scores, labels + again, TAG)
    assert report["pairs"] == 100
    assert (report["repeat_pairs"], report["repeat_agreement"]) == (4, 0.75)
    assert hp.add_repeats(labels, 3)[100]["video_a"].endswith("b.mp4")


class FakeScorer:
    """Stands in for the model; the score depends only on the clip's bytes."""

    seen: list = []
    broken: set = set()

    def __init__(self, *args):
        pass

    def load(self):
        pass

    def score(self, video, prompt):
        self.seen.append(Path(video).name)
        if Path(video).name in self.broken:
            raise RuntimeError("boom")
        value = hashlib.sha256(Path(video).read_bytes()).digest()[0] / 256
        return vjepa.ScoreResult(-value, {"surprise": value, "motion": value})


@pytest.fixture
def clips(tmp_path, monkeypatch):
    """One prompt with two clips, and a function that scores them."""
    import score_vjepa

    prompts, ckpt, videos = tmp_path / "prompts.jsonl", tmp_path / "w.pt", tmp_path / "v"
    prompts.write_text(json.dumps({"id": "p1", "prompt": "x"}))
    ckpt.write_bytes(b"weights")
    (videos / "p1").mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (videos / "p1" / name).write_text(name)
    monkeypatch.setattr(FakeScorer, "seen", [])
    monkeypatch.setattr(FakeScorer, "broken", set())
    monkeypatch.setattr(score_vjepa, "VJEPAScorer", FakeScorer)

    def score(*extra):
        return _run(monkeypatch, score_vjepa, "--videos", videos, "--prompts", prompts,
                    "--vjepa-repo", "r", "--checkpoint", ckpt, *extra)

    return videos, prompts, score


def _rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_score_cli_retries_failures_and_resumes(clips):
    videos, _, score = clips
    FakeScorer.broken.add("b.mp4")
    assert score() == 1
    FakeScorer.broken.clear()
    assert score() == 0
    assert FakeScorer.seen == ["a.mp4", "b.mp4", "b.mp4"]
    rows = _rows(videos / "scores.vjepa.jsonl")
    assert len(rows) == 2 and all("error" not in r for r in rows)
    # Other settings must not overwrite these scores.
    assert score("--fps", "8") == 1


def test_score_cli_rescores_replaced_clip_and_keeps_history(clips):
    videos, prompts, score = clips
    out, stale = videos / "scores.vjepa.jsonl", videos / "scores.vjepa.stale.jsonl"
    assert score() == 0
    old = {Path(r["video"]).name: r for r in _rows(out)}
    clip = videos / "p1" / "a.mp4"
    clip.write_text("a.mp4")  # same bytes written again: nothing to do
    assert score() == 0
    assert FakeScorer.seen == ["a.mp4", "b.mp4"] and not stale.exists()

    clip.write_text("replaced")
    assert score() == 0
    assert FakeScorer.seen[2:] == ["a.mp4"]
    new = {Path(r["video"]).name: r for r in _rows(out)}
    assert new["a.mp4"]["video_sha256"] == _sha("replaced")
    assert new["a.mp4"]["overall"] != old["a.mp4"]["overall"]
    assert new["b.mp4"] == old["b.mp4"]
    assert _rows(stale) == [old["a.mp4"]]

    prompts.write_text(json.dumps({"id": "p1", "prompt": "edited"}))
    assert score() == 0
    assert FakeScorer.seen[3:] == ["a.mp4", "b.mp4"]


def test_score_cli_rejects_clip_replaced_while_scoring(clips, monkeypatch):
    videos, _, score = clips
    real = FakeScorer.score

    def swap(self, video, prompt):
        result = real(self, video, prompt)
        Path(video).write_text("swapped " + video)
        return result

    monkeypatch.setattr(FakeScorer, "score", swap)
    assert score() == 1
    assert all("changed while" in r["error"] for r in _rows(videos / "scores.vjepa.jsonl"))


def _sheet(monkeypatch, videos, prompts, *extra):
    import make_compare_sheet

    return _run(monkeypatch, make_compare_sheet, "--videos", videos, "--prompts", prompts, *extra)


def test_compare_sheet_freezes_clips(clips, monkeypatch):
    videos, prompts, _ = clips
    (videos / "p1" / "copy.mp4").write_text("a.mp4")  # duplicate bytes
    assert _sheet(monkeypatch, videos, prompts, "--repeats", "0", "--count", "9") == 0
    manifest = videos / "compare.manifest.json"
    (pair,) = json.loads(manifest.read_text())["pairs"]
    assert {pair["sha256_a"], pair["sha256_b"]} == {_sha("a.mp4"), _sha("b.mp4")}
    assert _sha(manifest.read_text()) in (videos / "compare.html").read_text()
    (videos / "p1" / "a.mp4").write_text("replaced")
    assert (videos / "compare_media" / f"{_sha('a.mp4')}.mp4").read_text() == "a.mp4"
    # A frozen holdout is never overwritten.
    before = manifest.read_text()
    assert _sheet(monkeypatch, videos, prompts) == 1
    assert manifest.read_text() == before


def test_compare_sheet_needs_two_different_clips(clips, monkeypatch):
    videos, prompts, _ = clips
    (videos / "p1" / "b.mp4").write_text("a.mp4")
    assert _sheet(monkeypatch, videos, prompts) == 1


def _browser_available():
    if not shutil.which("node") or not shutil.which("ffmpeg"):
        return False
    probe = subprocess.run(["node", "-e", "require('playwright')"], capture_output=True)
    return probe.returncode == 0


@pytest.mark.skipif(not _browser_available(), reason="node playwright or ffmpeg missing")
def test_replaced_clip_never_meets_old_answers_in_browser(clips, monkeypatch, tmp_path):
    """Real page, real localStorage: score, judge, replace a clip in place."""
    videos, prompts, score = clips

    def clip(name, color):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=64x64:d=0.5",
             "-c:v", "libvpx", "-f", "webm", str(videos / "p1" / name)], check=True)

    def judge(page, labels, *choices):
        done = subprocess.run(
            ["node", str(ROOT / "tests" / "compare_page.cjs"), str(tmp_path / "profile"),
             str(page), str(labels), *choices], capture_output=True, text=True, check=True)
        return json.loads(done.stdout)

    clip("a.mp4", "red")
    clip("b.mp4", "blue")
    assert score() == 0
    assert _sheet(monkeypatch, videos, prompts, "--repeats", "1") == 0
    labels = tmp_path / "labels.jsonl"
    first = judge(videos / "compare.html", labels, "a", "b")
    assert first == {"answered_before": 0, "played": True, "answered_after_reload": 2}

    def check(sheet="compare"):
        return hp.validate_text((videos / "scores.vjepa.jsonl").read_text(), labels.read_text(),
                                (videos / f"{sheet}.manifest.json").read_text())

    report = check()
    assert (report["missing_scores"], report["pairs"], report["repeat_agreement"]) == (0, 1, 1.0)

    clip("a.mp4", "green")  # same path, new bytes
    assert score() == 0
    assert check()["missing_scores"] == 1  # the old answer does not reach the new clip
    # The old page still plays the clips that were judged, with its own answers.
    assert judge(videos / "compare.html", labels)["answered_before"] == 2
    # A new sheet starts empty in the same browser profile.
    out = videos / "second.html"
    assert _sheet(monkeypatch, videos, prompts, "--repeats", "1", "--out", out) == 0
    assert judge(out, labels, "a", "b")["answered_before"] == 0
    assert check("second")["missing_scores"] == 0
    with pytest.raises(ValueError):
        check("compare")
