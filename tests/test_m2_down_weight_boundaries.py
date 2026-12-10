# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for manifest down-weighting (complements test_m2_down_weight.py).

The happy-path chain is covered there; this file pins the edges of each link:
CLI ``--down-weight`` validation surface, ``FilterReport.down_weighted`` key
omission at zero, ``parse_manifest_row`` weight type/boundary quirks, loader
``bad_weight`` boundaries and counting, collate key-omission / order / dtype
contract, and ``train_step`` weight-tensor shape/type validation plus the
uniform-weights equivalence invariant. Pure CPU: no GPU / network / real
weights (pattern mirrors test_p1b_manifest_stats_boundaries.py).
"""

import json
import subprocess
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
from theama.data.dataset import parse_manifest_row  # noqa: E402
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
from theama.model.audio_dit import AudioDiT  # noqa: E402
from theama.train.joint_av_runner import StubVideoBackbone  # noqa: E402
from theama.train.train_joint_av import JointAVTrainer  # noqa: E402

assert StubVideoBackbone is not None  # import parity with test_m2_down_weight

VID_SHAPE = (1, 4, 2, 3, 3)
AUD_SHAPE = (1, 6, 16)
TXT_SHAPE = (8, 16)
AV_MODEL = "wan2.2-vae+dac"
TXT_MODEL = "umT5-xxl"
DIMS = dict(dim=32, layers=4, heads=4, video_dim=4, bridge_every=2, latent_dim=16)
VID_DIM = 4
LATENT = DIMS["latent_dim"]
CLI = ROOT / "scripts" / "check_av_manifest.py"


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


# ---- CLI surface ----------------------------------------------------------------


def test_cli_down_weight_accepts_upper_boundary_one(tmp_path):
    src = _write_manifest(tmp_path / "in.jsonl", [_row(0), _row(1, has_bgm=True)])
    out = tmp_path / "out.jsonl"
    proc = subprocess.run(
        [sys.executable, str(CLI), "--manifest", str(src),
         "--drop-bgm", "--down-weight", "1.0", "--write-filtered", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["filter"]["down_weighted"] == 1
    stamped = [json.loads(line) for line in out.read_text().splitlines()]
    by_caption = {r["caption"]: r for r in stamped}
    assert by_caption["clip 1"]["weight"] == 1.0  # (0, 1] upper edge inclusive
    assert "weight" not in by_caption["clip 0"]


def test_cli_down_weight_rejects_out_of_range_nan_and_inf(tmp_path):
    src = _write_manifest(tmp_path / "in.jsonl", [_row(0, has_bgm=True)])
    for bad in ("0", "-0.5", "1.5", "nan", "inf"):
        proc = subprocess.run(
            [sys.executable, str(CLI), "--manifest", str(src),
             "--drop-bgm", "--down-weight", bad],
            capture_output=True, text=True,
        )
        assert proc.returncode == 1, (bad, proc.stdout, proc.stderr)
        assert "down_weight must be in (0, 1]" in proc.stderr


def test_cli_down_weight_requires_drop_flag_and_float_arg(tmp_path):
    src = _write_manifest(tmp_path / "in.jsonl", [_row(0, has_bgm=True)])
    proc = subprocess.run(
        [sys.executable, str(CLI), "--manifest", str(src), "--down-weight", "0.5"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    assert "at least one --drop-" in proc.stderr
    # argparse type=float surfaces a non-numeric value as exit 2.
    proc = subprocess.run(
        [sys.executable, str(CLI), "--manifest", str(src),
         "--drop-bgm", "--down-weight", "abc"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "invalid float value" in proc.stderr


# ---- filter report ---------------------------------------------------------------


def test_report_omits_down_weighted_key_when_nothing_flagged(tmp_path):
    # down_weight is active and valid, but zero rows match the flag: the
    # down_weighted counter stays 0 and as_dict() omits the key (falsy gate),
    # identical to a run without --down-weight.
    src = _write_manifest(tmp_path / "in.jsonl",
                          [_row(0, has_bgm=False), _row(1, has_bgm=False)])
    out = tmp_path / "out.jsonl"
    report = filter_manifest(src, out,
                             FilterOptions(drop_bgm=True, down_weight=0.5))
    assert report.kept == 2 and report.dropped == {} and report.down_weighted == 0
    assert "down_weighted" not in report.as_dict()
    stamped = [json.loads(line) for line in out.read_text().splitlines()]
    assert all("weight" not in r for r in stamped)


# ---- manifest parsing ------------------------------------------------------------


def test_parse_manifest_row_weight_type_and_boundary_quirks():
    base = {"video": "v.mp4", "audio": "a.wav", "caption": "c", "source": "pexels:1"}
    kwargs = {"lineno": 1, "base_dir": Path(".")}
    # int 1 is a valid number at the inclusive upper edge; stored as float.
    assert parse_manifest_row({**base, "weight": 1}, **kwargs).weight == 1.0
    assert parse_manifest_row({**base, "weight": 1.0}, **kwargs).weight == 1.0
    # Explicit JSON null is the absence of a stamp, not an error.
    assert parse_manifest_row({**base, "weight": None}, **kwargs).weight is None
    # bool False is rejected like True (bool gate precedes the range check).
    with pytest.raises(ValueError, match="must be a number"):
        parse_manifest_row({**base, "weight": False}, **kwargs)
    # Non-scalar JSON types are not numbers.
    for bad in ({}, [], [0.5]):
        with pytest.raises(ValueError, match="must be a number"):
            parse_manifest_row({**base, "weight": bad}, **kwargs)


# ---- loader / collate -------------------------------------------------------------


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


def _corrupt_av_weights(av_dir: Path, stamps: dict[int, object]) -> None:
    manifest = av_dir / "av_latents.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for idx, value in stamps.items():
        rows[idx]["weight"] = value
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_loader_bad_weight_boundaries_and_count(tmp_path):
    av_dir, text_dir = _run_caches(tmp_path, _samples())
    # bool True and 0 are rejected like the 1.7 case already pinned; the
    # inclusive upper edge 1.0 is kept, and each bad row counts separately.
    _corrupt_av_weights(av_dir, {0: True, 1: 1.0, 2: 0})
    join = load_joint_latent_records(av_dir, text_dir)
    assert join.dropped == {"bad_weight": 2}
    assert [r["index"] for r in join.records] == [1]
    assert join.records[0]["weight"] == 1.0


def test_collate_omits_weight_when_all_stamped_one(tmp_path):
    # Explicit 1.0 stamps surface on records/items, but a batch whose weights
    # are all 1.0 keeps the exact pre-weighting contract: no "weight" key.
    av_dir, text_dir = _run_caches(tmp_path, _samples(n=2, weights={0: 1.0, 1: 1.0}))
    join = load_joint_latent_records(av_dir, text_dir)
    assert join.dropped == {}
    dataset = JointLatentDataset(join)
    assert dataset[0]["weight"] == 1.0 and dataset[1]["weight"] == 1.0
    batch = collate_joint_latent([dataset[0], dataset[1]])
    assert "weight" not in batch


def test_collate_weight_order_dtype_and_single_row(tmp_path):
    av_dir, text_dir = _run_caches(tmp_path, _samples(weights={0: 0.25}))
    join = load_joint_latent_records(av_dir, text_dir)
    dataset = JointLatentDataset(join)
    # Stamped-first order is preserved (mirror of the [1.0, 0.25] pin).
    batch = collate_joint_latent([dataset[0], dataset[2], dataset[1]])
    assert batch["weight"].tolist() == [0.25, 1.0, 1.0]
    assert batch["weight"].dtype == torch.float32
    single = collate_joint_latent([dataset[0]])
    assert single["weight"].shape == (1,)
    assert single["weight"].tolist() == [0.25]


# ---- trainer ----------------------------------------------------------------------


class _TinyVideoBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(VID_DIM, VID_DIM)

    def predict_velocity(self, tokens, t, cond):
        del cond
        return self.proj(tokens) + t[:, None, None].to(tokens.dtype)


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
    trainer = JointAVTrainer(_TinyVideoBackbone(), AudioDiT(**DIMS),
                             {"phase": "full", "lr": 0.0})
    torch.manual_seed(22)
    return trainer, _fixed_batch()


def test_train_step_rejects_wrong_batch_size_and_non_tensor_weight():
    trainer, batch = _fresh_trainer_and_batch()
    batch["weight"] = torch.tensor([1.0, 0.5, 1.0])  # (3,) for B=2
    with pytest.raises(ValueError, match=r"\(B,\)"):
        trainer.train_step(batch)
    trainer, batch = _fresh_trainer_and_batch()
    batch["weight"] = [1.0, 0.5]  # right length but not a tensor
    with pytest.raises(ValueError, match=r"\(B,\)"):
        trainer.train_step(batch)


def test_train_step_uniform_weights_match_unweighted():
    # A constant weight c < 1 scales numerator and denominator equally, so the
    # weighted mean collapses to the plain mean (denom clamp is not hit at c=0.5).
    trainer, batch = _fresh_trainer_and_batch()
    plain = trainer.train_step(batch)["loss"]
    trainer, batch = _fresh_trainer_and_batch()
    batch["weight"] = torch.full((2,), 0.5)
    assert trainer.train_step(batch)["loss"] == pytest.approx(plain, rel=1e-6)
    # float64 weights are cast to the prediction dtype and behave identically.
    # Each trainer must step immediately after its fresh pair is built: the
    # step consumes the global RNG stream, so building both pairs first would
    # shift the second pair's sampling state (observed, pinned as discipline).
    trainer, batch = _fresh_trainer_and_batch()
    batch["weight"] = torch.tensor([1.0, 0.5], dtype=torch.float64)
    loss64 = trainer.train_step(batch)["loss"]
    trainer32, batch32 = _fresh_trainer_and_batch()
    batch32["weight"] = torch.tensor([1.0, 0.5], dtype=torch.float32)
    assert loss64 == pytest.approx(
        trainer32.train_step(batch32)["loss"], rel=1e-6)
