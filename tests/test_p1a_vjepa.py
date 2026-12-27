# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2.1 scorer + human-pair validation (CPU, tiny fake models)."""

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


def _data(n, scorer):
    """n pairs; the human winner alternates between more and less motion."""
    scores, labels = [], []
    for i in range(n):
        win_motion, lose_motion = (0.4, 0.2) if i % 2 else (0.2, 0.4)
        a, b = f"p{i}/a.mp4", f"p{i}/b.mp4"
        for video, motion, won in ((a, win_motion, True), (b, lose_motion, False)):
            scores.append({"prompt_id": f"p{i}", "prompt": f"x {i}", "video": video, "reward": TAG,
                           "overall": scorer(motion, won), "dims": {"motion": motion}})
        labels.append({"prompt_id": f"p{i}", "video_a": a, "video_b": b, "choice": "a"})
    return scores, labels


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


def test_parse_labels_rejects_bad_rows():
    row = {"prompt_id": "p", "video_a": "a", "video_b": "b", "choice": "a"}
    flipped = {**row, "video_a": "b", "video_b": "a"}
    assert len(hp.parse_labels(json.dumps(row) + "\n\n")) == 1
    assert len(hp.parse_labels(json.dumps(row) + "\n" + json.dumps(flipped))) == 2
    for bad in (json.dumps({**row, "choice": "c"}), "{", "[]",
                json.dumps(row) + "\n" + json.dumps(row)):
        with pytest.raises(ValueError):
            hp.parse_labels(bad)


def test_sample_pairs_same_prompt_unique_and_reproducible():
    items = [(f"p{p}", f"p{p}/{c}.mp4", f"prompt {p}") for p in range(5) for c in range(4)]
    pairs = hp.sample_pairs(items, 20, seed=1)
    assert pairs == hp.sample_pairs(items, 20, seed=1)
    assert len({frozenset((p["video_a"], p["video_b"])) for p in pairs}) == 20
    assert all(p["video_a"].split("/")[0] == p["video_b"].split("/")[0] for p in pairs)
    assert len(hp.sample_pairs(items, 999)) == 30


def test_page_escapes_prompt():
    page = hp.render_page([{"prompt": "</script><b>"}], "k")
    assert page.count("</script>") == 1


# ---- CLIs ------------------------------------------------------------------


def _run(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    return module.main()


def test_pref_pairs_refuse_vjepa_until_validated(tmp_path, monkeypatch):
    import make_pref_pairs
    import validate_scorer

    scores, labels = _data(100, lambda m, won: float(won))
    s, lab, rep, out = (tmp_path / n for n in ("s.jsonl", "l.jsonl", "r.json", "p.jsonl"))
    s.write_text("\n".join(map(json.dumps, scores)))
    base = ("--scores", s, "--out", out)
    human = ("--validation-scores", s, "--validation-labels", lab)
    assert _run(monkeypatch, make_pref_pairs, *base) == 1

    lab.write_text("\n".join(map(json.dumps, labels[:50])))
    check = ("--scores", s, "--labels", lab, "--out", rep)
    assert _run(monkeypatch, validate_scorer, *check) == 1
    assert _run(monkeypatch, make_pref_pairs, *base, *human) == 1
    assert not out.exists()

    lab.write_text("\n".join(map(json.dumps, labels)))
    assert _run(monkeypatch, validate_scorer, *check) == 0
    assert len(json.loads(rep.read_text())["labels_sha256"]) == 64
    assert _run(monkeypatch, make_pref_pairs, *base, *human) == 0
    # Validation of one version does not clear scores made by another.
    other = tmp_path / "other.jsonl"
    other.write_text("\n".join(json.dumps({**r, "reward": TAG + "_new"}) for r in scores))
    assert _run(monkeypatch, make_pref_pairs, "--scores", other, "--out", out, *human) == 1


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
    for i, row in enumerate(scores):
        row["prompt"] = f"x {i // 2 % 5}"  # five sources under 120 ids
    report = hp.evaluate(scores, labels, TAG)
    assert report["independent_prompts"] == 5 and not report["passed"]


def test_interval_blocks_results_carried_by_a_few_prompts():
    # Right on 14 prompts and wrong on 7, on both motion sides: 67% agreement,
    # but the prompts disagree too much to rule out chance.
    scores, labels = _data(210, lambda m, won: float(won))
    for i in range(210):
        group = i // 2 % 21
        for row in scores[2 * i : 2 * i + 2]:
            row["prompt"] = f"x {group}"
            if group >= 14:
                row["overall"] *= -1
    report = hp.evaluate(scores, labels, TAG)
    assert report["motion_balanced_accuracy"] == pytest.approx(2 / 3)
    assert report["reasons"] == ["95% interval does not exclude chance"]


def test_repeats_measure_consistency_without_adding_evidence():
    scores, labels = _data(100, lambda m, won: float(won))
    swapped = [{**r, "video_a": r["video_b"], "video_b": r["video_a"]} for r in labels[:4]]
    again = [{**r, "choice": c} for r, c in zip(swapped, ("b", "b", "b", "a"))]
    report = hp.evaluate(scores, labels + again, TAG)
    assert report["pairs"] == 100
    assert (report["repeat_pairs"], report["repeat_agreement"]) == (4, 0.75)
    assert hp.add_repeats(labels, 3)[100]["video_a"].endswith("b.mp4")


def test_score_cli_retries_failures_and_resumes(tmp_path, monkeypatch):
    import score_vjepa

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "p1", "prompt": "x"}))
    videos = tmp_path / "v"
    (videos / "p1").mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (videos / "p1" / name).touch()
    ckpt = tmp_path / "w.pt"
    ckpt.write_bytes(b"weights")
    seen, broken = [], {"b.mp4"}

    class Fake:
        def __init__(self, *a):
            pass

        def load(self):
            pass

        def score(self, video, prompt):
            seen.append(Path(video).name)
            if Path(video).name in broken:
                raise RuntimeError("boom")
            return vjepa.ScoreResult(-0.5, {"surprise": 0.5, "motion": 0.1})

    monkeypatch.setattr(score_vjepa, "VJEPAScorer", Fake)
    argv = ("--videos", videos, "--prompts", prompts, "--vjepa-repo", "r",
            "--checkpoint", ckpt)
    assert _run(monkeypatch, score_vjepa, *argv) == 1
    broken.clear()
    assert _run(monkeypatch, score_vjepa, *argv) == 0
    assert seen == ["a.mp4", "b.mp4", "b.mp4"]
    rows = [json.loads(x) for x in (videos / "scores.vjepa.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all("error" not in r for r in rows)
    # Other settings must not overwrite these scores.
    assert _run(monkeypatch, score_vjepa, *argv, "--fps", "8") == 1


def test_compare_sheet_cli(tmp_path, monkeypatch):
    import make_compare_sheet

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "p1", "prompt": "x"}))
    argv = ("--videos", tmp_path, "--prompts", prompts)
    assert _run(monkeypatch, make_compare_sheet, *argv) == 1
    (tmp_path / "p1").mkdir()
    for name in ("a #1.mp4", "b.mp4"):
        (tmp_path / "p1" / name).touch()
    assert _run(monkeypatch, make_compare_sheet, *argv) == 0
    assert "p1/a%20%231.mp4" in (tmp_path / "compare.html").read_text()
