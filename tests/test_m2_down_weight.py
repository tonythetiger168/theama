# SPDX-License-Identifier: Apache-2.0
"""CPU tests for manifest down-weighting (docs/seedance-lessons.md P0-3 follow-up).

Chain under test: ``manifest_filter --down-weight`` keeps flagged rows and
stamps ``weight`` in (0, 1] instead of dropping -> ``load_manifest`` parses
and validates it -> ``encode_av_latents.py`` carries it into the AV cache
manifest rows -> ``load_joint_latent_records`` / collation surface it as a
batch tensor -> ``JointAVTrainer.train_step`` applies it per-row to the
loss mean. Unweighted batches keep the exact pre-weighting contract.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.av_latent_cache import (  # noqa: E402
    plan_av_encoding,
    run_av_encoding,
)
from theama.data.dataset import load_manifest, parse_manifest_row  # noqa: E402
from theama.data.joint_latent_loader import (  # noqa: E402
    JointLatentDataset,
    collate_joint_latent,
    load_joint_latent_records,
)
from theama.data.latent_cache import save_latent_atomic  # noqa: E402
from theama.data.manifest_filter import (  # noqa: E402
    FilterOptions,
    filter_manifest,
)
from theama.data.text_cache import (  # noqa: E402
    plan_text_encoding,
    run_text_encoding,
)
from theama.train.joint_av_runner import StubVideoBackbone  # noqa: E402
from theama.train.train_joint_av import JointAVTrainer  # noqa: E402
from theama.model.audio_dit import AudioDiT  # noqa: E402

VID_SHAPE = (1, 4, 2, 3, 3)
AUD_SHAPE = (1, 6, 16)
TXT_SHAPE = (8, 16)
AV_MODEL = "wan2.2-vae+dac"
TXT_MODEL = "umT5-xxl"
DIMS = dict(dim=32, layers=4, heads=4, video_dim=4, bridge_every=2, latent_dim=16)
VID_DIM = 4
LATENT = DIMS["latent_dim"]


# ---- filter ------------------------------------------------------------------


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


def _flagged(tmp_path: Path) -> Path:
    return _write_manifest(tmp_path / "in.jsonl", [
        _row(0, burned_subtitles=False, has_bgm=False, music_only=False),
        _row(1, burned_subtitles=False, has_bgm=True, music_only=False),
        _row(2, burned_subtitles=True, has_bgm=False, music_only=False),
        _row(3, burned_subtitles=False, has_bgm=False, music_only=True),
        _row(4, burned_subtitles=False, has_bgm=False, music_only=False),
        _row(5),  # unannotated flags
    ])


def test_down_weight_keeps_flagged_rows_and_stamps_weight(tmp_path):
    out = tmp_path / "out.jsonl"
    report = filter_manifest(
        _flagged(tmp_path), out,
        FilterOptions(drop_bgm=True, down_weight=0.25),
    )
    assert report.kept == 6 and report.dropped == {}
    assert report.down_weighted == 1  # the single has_bgm=True row
    assert report.as_dict()["down_weighted"] == 1
    samples = load_manifest(out, strict=True).samples
    by_caption = {s.caption: s for s in samples}
    assert by_caption["clip 1"].weight == 0.25
    assert by_caption["clip 2"].weight is None  # burned_subtitles flag not enabled
    assert by_caption["clip 0"].weight is None  # unflagged rows carry no stamp


def test_down_weight_report_omits_key_when_unused(tmp_path):
    report = filter_manifest(_flagged(tmp_path), None, FilterOptions(drop_bgm=True))
    assert "down_weighted" not in report.as_dict()
    assert report.dropped == {"has_bgm": 1}


def test_down_weight_covers_all_enabled_drop_flags_and_unknowns(tmp_path):
    out = tmp_path / "out.jsonl"
    report = filter_manifest(
        _flagged(tmp_path), out,
        FilterOptions(drop_burned_subtitles=True, drop_bgm=True, drop_music_only=True,
                      drop_unknown=True, down_weight=0.5),
    )
    # Flagged: row1 (has_bgm), row2 (burned), row3 (music_only); row5 is
    # fully unannotated so --drop-unknown weights it too (existing semantics).
    assert report.kept == 6 and report.down_weighted == 4
    samples = load_manifest(out, strict=True).samples
    assert sum(1 for s in samples if s.weight == 0.5) == 4


def test_down_weight_requires_a_drop_flag_and_valid_range(tmp_path):
    with pytest.raises(ValueError, match="at least one --drop-"):
        filter_manifest(_flagged(tmp_path), None,
                        FilterOptions(down_weight=0.25))
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        filter_manifest(_flagged(tmp_path), None,
                        FilterOptions(drop_bgm=True, down_weight=0.0))
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        filter_manifest(_flagged(tmp_path), None,
                        FilterOptions(drop_bgm=True, down_weight=1.5))


def test_down_weight_preserves_existing_stamps_on_unflagged_rows(tmp_path):
    src = _write_manifest(tmp_path / "in.jsonl", [
        _row(0, weight=0.1),
        _row(1, has_bgm=True),
    ])
    out = tmp_path / "out.jsonl"
    filter_manifest(src, out,
                    FilterOptions(drop_bgm=True, down_weight=0.5))
    samples = load_manifest(out, strict=True).samples
    assert samples[0].weight == 0.1  # earlier pass / hand stamp survives
    assert samples[1].weight == 0.5  # flagged now overrides


# ---- manifest parsing ----------------------------------------------------------


def test_parse_manifest_row_validates_weight():
    base = {"video": "v.mp4", "audio": "a.wav", "caption": "c", "source": "pexels:1"}
    kwargs = {"lineno": 1, "base_dir": Path(".")}
    assert parse_manifest_row({**base, "weight": 0.3}, **kwargs).weight == 0.3
    for bad in (0, -0.5, 1.5, True, "0.5"):
        with pytest.raises(ValueError, match="weight"):
            parse_manifest_row({**base, "weight": bad}, **kwargs)
    assert parse_manifest_row(base, **kwargs).weight is None


# ---- cache + loader chain ------------------------------------------------------


def _samples(n: int = 3, weights: dict[int, float] | None = None) -> list[dict]:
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


def _av_encode_fn():
    def encode(sample, video_dest, audio_dest):
        save_latent_atomic(torch.randn(*VID_SHAPE), video_dest)
        save_latent_atomic(torch.randn(*AUD_SHAPE), audio_dest)

    return encode


def _text_encode_fn():
    def encode(sample, dest):
        save_latent_atomic(torch.randn(*TXT_SHAPE), dest)
        return 5

    return encode


def _run_caches(tmp_path: Path, samples: list[dict]) -> tuple[Path, Path]:
    av_dir, text_dir = tmp_path / "av", tmp_path / "text"
    av_dir.mkdir()
    text_dir.mkdir()
    run_av_encoding(
        plan_av_encoding(samples, av_dir, AV_MODEL),
        _av_encode_fn(),
        progress=lambda *_: None,
    )
    run_text_encoding(
        plan_text_encoding(samples, text_dir, TXT_MODEL),
        _text_encode_fn(),
        progress=lambda *_: None,
    )
    return av_dir, text_dir


def test_weight_flows_cache_manifest_to_collate(tmp_path):
    av_dir, text_dir = _run_caches(tmp_path, _samples(weights={1: 0.25}))
    join = load_joint_latent_records(av_dir, text_dir)
    assert join.dropped == {}
    assert join.records[1]["weight"] == 0.25
    assert "weight" not in join.records[0]

    dataset = JointLatentDataset(join)
    assert dataset[1]["weight"] == 0.25
    assert "weight" not in dataset[0]

    batch = collate_joint_latent([dataset[0], dataset[1]])
    assert batch["weight"].shape == (2,)
    assert batch["weight"].tolist() == [1.0, 0.25]
    plain = collate_joint_latent([dataset[0]])
    assert "weight" not in plain


def test_loader_drops_bad_weight_rows(tmp_path):
    av_dir, text_dir = _run_caches(tmp_path, _samples(weights={1: 0.25}))
    manifest = av_dir / "av_latents.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[2]["weight"] = 1.7  # corrupt stamp on sample 2
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    join = load_joint_latent_records(av_dir, text_dir)
    assert join.dropped == {"bad_weight": 1}
    assert [r["index"] for r in join.records] == [0, 1]


# ---- trainer -------------------------------------------------------------------


class _TinyVideoBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(VID_DIM, VID_DIM)

    def predict_velocity(self, tokens, t, cond):
        del cond
        return self.proj(tokens) + t[:, None, None].to(tokens.dtype)


def _audio() -> AudioDiT:
    return AudioDiT(**DIMS)


def _trainer() -> JointAVTrainer:
    return JointAVTrainer(_TinyVideoBackbone(), _audio(), {"phase": "full", "lr": 0.0})


def _fixed_batch(batch_size: int = 2) -> dict:
    return {
        "audio_latent": torch.randn(batch_size, 6, LATENT),
        "video_tokens": torch.randn(batch_size, 4, VID_DIM),
        "cond": torch.randn(batch_size, DIMS["dim"]),
        "audio_noise": torch.randn(batch_size, 6, LATENT),
        "video_noise": torch.randn(batch_size, 4, VID_DIM),
    }


def _fresh_trainer_and_batch():
    """Identically-seeded trainer + batch pair, so steps are comparable."""
    torch.manual_seed(11)
    trainer = _trainer()
    torch.manual_seed(22)
    return trainer, _fixed_batch()


def test_weighted_loss_is_per_row_weighted_mean():
    import numpy as np

    metrics = {}
    for key, weight in (("none", None), ("hi", [1.0, 0.5]), ("lo", [0.5, 1.0])):
        trainer, batch = _fresh_trainer_and_batch()
        if weight is not None:
            batch["weight"] = torch.tensor(weight)
        metrics[key] = trainer.train_step(batch)["audio_loss"]

    # Solve the 2x2 linear system for the per-row losses r0, r1.
    m = np.array([[1 / 1.5, 0.5 / 1.5], [0.5 / 1.5, 1 / 1.5]])
    r0, r1 = np.linalg.solve(m, [metrics["hi"], metrics["lo"]])
    assert metrics["none"] == pytest.approx((r0 + r1) / 2, rel=1e-5)
    # And the weighting actually moved the reported loss.
    assert metrics["hi"] != pytest.approx(metrics["lo"], abs=1e-6)


def test_ones_weight_matches_unweighted_and_validation_is_strict():
    trainer, batch = _fresh_trainer_and_batch()
    plain = trainer.train_step(batch)["loss"]

    trainer, batch = _fresh_trainer_and_batch()
    batch["weight"] = torch.ones(2)
    assert trainer.train_step(batch)["loss"] == pytest.approx(plain, rel=1e-6)

    for bad_weight, match in (
        (torch.zeros(2), r"\(0, 1\]"),
        (torch.tensor([0.5, 1.5]), r"\(0, 1\]"),
        (torch.tensor([0.5, float("nan")]), "finite"),
        (torch.ones(2, 1), r"\(B,\)"),
    ):
        trainer, batch = _fresh_trainer_and_batch()
        batch["weight"] = bad_weight
        with pytest.raises(ValueError, match=match):
            trainer.train_step(batch)
