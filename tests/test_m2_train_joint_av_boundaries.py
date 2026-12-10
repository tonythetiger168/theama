# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/train_joint_av.py CLI (P1b/M2 train entry).

The base suite ``tests/test_m2_train_joint_av_cli.py`` pins the happy-path
wiring of ``_real`` (backbone args, cond-pooler dims, loader calls, the
args -> RunnerConfig mapping, device detection, config override) plus the
cache-gating variants ``both`` and ``text``. This file pins the edges the
base suite leaves open:

- argparse diagnostics verbatim (required --out, invalid dtype choice,
  invalid int, unrecognized flag, prog name taken from argv[0]), the third
  cache-gating variant (only --text-cache given), the
  --audio-text-cache/--manifest gate, and the gate ordering (the cache
  check fires before the audio-text check).
- config-load failure taxonomy: missing file (raised before the backbone
  print), YAML parser error, non-mapping top levels (list / null / scalar),
  and the missing model / video / adapter / training keys with their exact
  exception types, messages, and stdout ordering.
- falsy-string quirks: --device "" falls back to detection (``or`` default)
  while --video-weights "" and --resume "" pass through verbatim; negative
  --seed and repeated --seed (last wins) pass through unvalidated.
- no-validation pass-throughs: --steps 0 / -3, --batch-size 0,
  --num-workers -1, --log-every 0, --save-every 0, --bridge-steps 0 (stays
  0, not the None default).
- training.task_mix rides raw into RunnerConfig and task_seed mirrors
  --seed; --manifest / --audio-text-cache join kwargs reach
  load_joint_latent_records exactly, and manifest_texts is called with the
  manifest path; only one torch.manual_seed call happens per run.
- --smoke precedence: wins over the cache gate and over the
  audio-text/manifest gate (gating code never runs).
- repo default config (configs/m2_joint_av.yaml) real-file integration:
  adapter "t2v-a14b", cond pooler 4096 -> 1024, task_mix None.

All expected values were measured against the real CLI / module first
(probe-driven), then pinned here. CPU only, no GPU, no network, no Wan
weights: the WanVideoAdapter.from_pretrained / joint-cache loader /
manifest_texts / JointAVRunner edges are faked exactly like the base suite
(the --smoke tests install no runner fake, so the real smoke path runs).
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "train_joint_av_cli_boundaries", ROOT / "scripts" / "train_joint_av.py"
)
tja = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tja)  # inserts ROOT/src into sys.path itself

from theama.data import joint_latent_loader  # noqa: E402
from theama.model import wan_adapter  # noqa: E402
from theama.train import joint_av_runner  # noqa: E402
from theama.train.joint_av_runner import StubVideoBackbone  # noqa: E402

TINY_CFG = {
    "model": {
        "audio": {
            "dim": 32, "layers": 2, "heads": 4, "video_dim": 4,
            "bridge_every": 1, "latent_dim": 16,
        },
        "video": {
            "adapter": "t2v-a14b", "text_dim": 24,
            "bridge_location": "latent_pre_backbone",
        },
    },
    "training": {
        "phase": "bridge", "lr": 0.001,
        "bridge_lora_rank": 4, "bridge_lora_alpha": 8,
    },
}


class _FakeRecords:
    """Stand-in for JointLatentRecords: len() + dropped are all _real reads."""

    def __init__(self, n: int = 3, dropped: int = 0):
        self._n = n
        self.dropped = dropped

    def __len__(self) -> int:
        return self._n


def _write_config(tmp_path: Path, cfg: dict | str | None = None,
                  name: str = "m2_tiny.yaml") -> Path:
    path = tmp_path / name
    if cfg is None:
        text = yaml.safe_dump(TINY_CFG)
    elif isinstance(cfg, str):
        text = cfg
    else:
        text = yaml.safe_dump(cfg)
    path.write_text(text, encoding="utf-8")
    return path


def _install_fakes(monkeypatch, *, records_n=3, dropped=0, summary=None):
    """Patch the GPU/IO edges; return the call log.

    Differs from the base-suite fakes in two ways: load_joint_latent_records
    accepts **kwargs (the manifest join-kwargs reach it), and
    manifest_texts is faked with a sentinel return.
    """
    calls: dict = {
        "from_pretrained": [], "load_records": [], "build_loader": [],
        "runner_init": [], "runner_train": 0, "seeds": [], "manifest_texts": [],
    }
    stub = StubVideoBackbone()
    calls["stub"] = stub
    sentinel_loader = object()
    calls["loader"] = sentinel_loader

    @classmethod
    def fake_from_pretrained(cls, name, model_path=None, device=None, dtype=None):
        calls["from_pretrained"].append(
            {"name": name, "model_path": model_path, "device": device, "dtype": dtype}
        )
        return stub

    def fake_load_records(av_cache, text_cache, **kwargs):
        calls["load_records"].append(
            {"av": av_cache, "txt": text_cache, "kwargs": kwargs}
        )
        return _FakeRecords(records_n, dropped)

    def fake_build_loader(records, batch_size, num_workers, cond_pooler):
        calls["build_loader"].append(
            {"records": records, "batch_size": batch_size,
             "num_workers": num_workers, "cond_pooler": cond_pooler}
        )
        return sentinel_loader

    def fake_manifest_texts(path):
        calls["manifest_texts"].append(path)
        return {"sentinel": path}

    class FakeRunner:
        def __init__(self, trainer, batches, cfg):
            calls["runner_init"].append({"trainer": trainer, "batches": batches, "cfg": cfg})

        def train(self):
            calls["runner_train"] += 1
            return summary or {"final_phase": "full", "steps_completed": 1,
                               "resumed_from": None}

    monkeypatch.setattr(
        wan_adapter.WanVideoAdapter, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(joint_latent_loader, "load_joint_latent_records", fake_load_records)
    monkeypatch.setattr(
        joint_latent_loader, "build_joint_latent_dataloader", fake_build_loader
    )
    monkeypatch.setattr(joint_latent_loader, "manifest_texts", fake_manifest_texts)
    monkeypatch.setattr(joint_av_runner, "JointAVRunner", FakeRunner)
    monkeypatch.setattr(torch, "manual_seed", lambda s: calls["seeds"].append(s))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return calls


def _argv(tmp_path: Path, extra=(), cfg=TINY_CFG, out="run") -> list[str]:
    return [
        "train_joint_av.py",
        "--config", str(_write_config(tmp_path, cfg)),
        "--av-cache", str(tmp_path / "av_cache"),
        "--text-cache", str(tmp_path / "text_cache"),
        "--out", str(tmp_path / out),
        *extra,
    ]


def _run(monkeypatch, tmp_path, extra=(), cfg=TINY_CFG):
    """Run main() on the faked _real path; return (exit_code, calls)."""
    calls = _install_fakes(monkeypatch)
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, extra, cfg))
    code = tja.main()
    return code, calls


def _run_expecting_error(monkeypatch, argv):
    """Run main() expecting SystemExit; return stderr via capsys reader."""
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        tja.main()
    assert excinfo.value.code == 2


def _last_stderr_line(capsys) -> str:
    err = capsys.readouterr().err
    return err.splitlines()[-1] if err else ""


# ------------------------------------------------------------------ argparse


def test_argparse_missing_out_exact(monkeypatch, tmp_path, capsys):
    argv = ["train_joint_av.py", "--config", str(_write_config(tmp_path)), "--smoke"]
    _run_expecting_error(monkeypatch, argv)
    err = capsys.readouterr().err
    assert err.splitlines()[0] == (
        "usage: train_joint_av.py [-h] [--config CONFIG] [--av-cache AV_CACHE]"
    )
    assert err.splitlines()[-1] == (
        "train_joint_av.py: error: the following arguments are required: --out"
    )
    assert capsys.readouterr().out == ""


def test_argparse_dtype_invalid_choice_exact(monkeypatch, tmp_path, capsys):
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "run"), "--smoke", "--dtype", "fp16",
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: argument --dtype: "
        "invalid choice: 'fp16' (choose from fp32, bf16)"
    )


def test_argparse_steps_invalid_int_exact(monkeypatch, tmp_path, capsys):
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "run"), "--steps", "abc", "--smoke",
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: argument --steps: invalid int value: 'abc'"
    )


def test_argparse_unknown_flag_exact(monkeypatch, tmp_path, capsys):
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "run"), "--bogus", "--smoke",
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: unrecognized arguments: --bogus"
    )


def test_argparse_prog_name_follows_argv0(monkeypatch, tmp_path, capsys):
    """argparse prog = basename(argv[0]); pin a custom argv[0]."""
    argv = ["prog_x", "--smoke"]
    _run_expecting_error(monkeypatch, argv)
    err = capsys.readouterr().err
    assert err.splitlines()[0] == (
        "usage: prog_x [-h] [--config CONFIG] [--av-cache AV_CACHE]"
    )
    assert err.splitlines()[-1] == (
        "prog_x: error: the following arguments are required: --out"
    )


# --------------------------------------------------------------- gating edges


def test_gating_only_text_cache_third_variant(monkeypatch, tmp_path, capsys):
    """Base pins drop=both and drop=text; pin the missing av-only variant."""
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "run"),
        "--text-cache", str(tmp_path / "text_cache"),
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: --av-cache and --text-cache are required "
        "without --smoke"
    )


def test_gating_audio_text_requires_manifest_exact(monkeypatch, tmp_path, capsys):
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--av-cache", str(tmp_path / "av_cache"),
        "--text-cache", str(tmp_path / "text_cache"),
        "--out", str(tmp_path / "run"),
        "--audio-text-cache", str(tmp_path / "audio_text_cache"),
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: --audio-text-cache requires --manifest "
        "(audio caption cross-check)"
    )


def test_gating_cache_error_wins_over_audio_text(monkeypatch, tmp_path, capsys):
    """--audio-text-cache with neither caches nor manifest: the cache gate
    fires first (it is checked before the audio-text gate)."""
    argv = [
        "train_joint_av.py", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "run"),
        "--audio-text-cache", str(tmp_path / "audio_text_cache"),
    ]
    _run_expecting_error(monkeypatch, argv)
    assert _last_stderr_line(capsys) == (
        "train_joint_av.py: error: --av-cache and --text-cache are required "
        "without --smoke"
    )


# ----------------------------------------------------------- config taxonomy


def test_config_missing_file_before_backbone_print(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", [
        "train_joint_av.py", "--config", str(tmp_path / "does_not_exist.yaml"),
        "--av-cache", str(tmp_path / "av_cache"),
        "--text-cache", str(tmp_path / "text_cache"),
        "--out", str(tmp_path / "run"),
    ])
    with pytest.raises(FileNotFoundError, match=r"\[Errno 2\] No such file or directory:"):
        tja.main()
    # config is read before the "loading frozen Wan backbone" print
    assert capsys.readouterr().out == ""


def test_config_bad_yaml_propagates(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg="key: [unclosed\n"))
    with pytest.raises(yaml.YAMLError) as excinfo:
        tja.main()
    assert "while parsing a flow sequence" in str(excinfo.value)
    assert capsys.readouterr().out == ""


def test_config_top_level_list_typeerror(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg="- a\n- b\n"))
    with pytest.raises(TypeError, match="list indices must be integers or slices, not str"):
        tja.main()


def test_config_top_level_null_typeerror(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg=""))
    with pytest.raises(TypeError, match="'NoneType' object is not subscriptable"):
        tja.main()


def test_config_top_level_scalar_typeerror(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg="foo\n"))
    with pytest.raises(TypeError, match="string indices must be integers, not 'str'"):
        tja.main()


def test_config_missing_model_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg={"training": {"phase": "bridge"}}))
    with pytest.raises(KeyError, match="'model'"):
        tja.main()
    assert capsys.readouterr().out == ""


def test_config_missing_video_key(monkeypatch, tmp_path, capsys):
    cfg = {"model": {"audio": {"dim": 32}}, "training": {"phase": "bridge"}}
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg=cfg))
    with pytest.raises(KeyError, match="'video'"):
        tja.main()
    assert capsys.readouterr().out == ""


def test_config_missing_adapter_key(monkeypatch, tmp_path, capsys):
    cfg = {
        "model": {
            "audio": {"dim": 32, "layers": 2, "heads": 4, "video_dim": 4,
                      "bridge_every": 1, "latent_dim": 16},
            "video": {"text_dim": 24},
        },
        "training": {"phase": "bridge"},
    }
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg=cfg))
    # KeyError surfaces at the backbone print itself (video_cfg["adapter"])
    with pytest.raises(KeyError, match="'adapter'"):
        tja.main()
    assert capsys.readouterr().out == ""


def test_config_missing_training_key_after_backbone_print(
    monkeypatch, tmp_path, capsys
):
    cfg = {
        "model": {
            "audio": {"dim": 32, "layers": 2, "heads": 4, "video_dim": 4,
                      "bridge_every": 1, "latent_dim": 16},
            "video": {"adapter": "t2v-a14b", "text_dim": 24,
                      "bridge_location": "latent_pre_backbone"},
        },
    }
    _install_fakes(monkeypatch)  # trainer_config raises before runner init
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, cfg=cfg))
    with pytest.raises(KeyError, match="'training'"):
        tja.main()
    assert capsys.readouterr().out == "loading frozen Wan backbone: t2v-a14b\n"


# ---------------------------------------------------------- falsy quirks


def test_device_empty_string_falsy_fallback(monkeypatch, tmp_path):
    """--device "" is falsy -> `args.device or detected` falls back to cpu."""
    code, calls = _run(monkeypatch, tmp_path, extra=["--device", ""])
    assert code == 0
    assert calls["runner_init"][0]["cfg"].device == "cpu"
    assert calls["from_pretrained"][0]["device"] == "cpu"


def test_video_weights_empty_string_verbatim(monkeypatch, tmp_path):
    """--video-weights "" has no fallback: model_path passes through as ""."""
    code, calls = _run(monkeypatch, tmp_path, extra=["--video-weights", ""])
    assert code == 0
    assert calls["from_pretrained"][0]["model_path"] == ""


def test_resume_empty_string_verbatim(monkeypatch, tmp_path):
    code, calls = _run(monkeypatch, tmp_path, extra=["--resume", ""])
    assert code == 0
    assert calls["runner_init"][0]["cfg"].resume == ""


def test_resume_explicit_path_verbatim(monkeypatch, tmp_path):
    code, calls = _run(monkeypatch, tmp_path, extra=["--resume", "/x/ck.pt"])
    assert code == 0
    assert calls["runner_init"][0]["cfg"].resume == "/x/ck.pt"


def test_seed_negative_passes_verbatim(monkeypatch, tmp_path):
    code, calls = _run(monkeypatch, tmp_path, extra=["--seed", "-1"])
    assert code == 0
    assert calls["seeds"] == [-1]
    assert calls["runner_init"][0]["cfg"].task_seed == -1


def test_seed_repeated_last_wins(monkeypatch, tmp_path):
    code, calls = _run(monkeypatch, tmp_path, extra=["--seed", "5", "--seed", "9"])
    assert code == 0
    assert calls["seeds"] == [9]
    assert calls["runner_init"][0]["cfg"].task_seed == 9


# -------------------------------------------------- no-validation pass-through


@pytest.mark.parametrize("value", ["0", "-3"])
def test_steps_zero_and_negative_verbatim(monkeypatch, tmp_path, value):
    code, calls = _run(monkeypatch, tmp_path, extra=["--steps", value])
    assert code == 0
    assert calls["runner_init"][0]["cfg"].max_steps == int(value)


def test_batch_size_zero_num_workers_negative_verbatim(monkeypatch, tmp_path):
    code, calls = _run(
        monkeypatch, tmp_path, extra=["--batch-size", "0", "--num-workers", "-1"]
    )
    assert code == 0
    assert calls["build_loader"][0]["batch_size"] == 0
    assert calls["build_loader"][0]["num_workers"] == -1


def test_log_every_save_every_zero_verbatim(monkeypatch, tmp_path):
    code, calls = _run(
        monkeypatch, tmp_path, extra=["--log-every", "0", "--save-every", "0"]
    )
    assert code == 0
    run_cfg = calls["runner_init"][0]["cfg"]
    assert run_cfg.log_every == 0
    assert run_cfg.save_every == 0


def test_bridge_steps_zero_stays_zero_not_default(monkeypatch, tmp_path):
    """--bridge-steps 0 is falsy but passed verbatim (no `or None` fallback)."""
    code, calls = _run(monkeypatch, tmp_path, extra=["--bridge-steps", "0"])
    assert code == 0
    assert calls["runner_init"][0]["cfg"].bridge_steps == 0


# ------------------------------------------------------- task_mix / task_seed


def test_task_mix_raw_dict_and_task_seed_passthrough(monkeypatch, tmp_path):
    cfg = dict(TINY_CFG)
    cfg["training"] = dict(TINY_CFG["training"], task_mix={"t2va": 1.0, "v2a": 0.5})
    code, calls = _run(monkeypatch, tmp_path, extra=["--seed", "123"], cfg=cfg)
    assert code == 0
    run_cfg = calls["runner_init"][0]["cfg"]
    assert run_cfg.task_mix == {"t2va": 1.0, "v2a": 0.5}  # raw, unnormalized
    assert run_cfg.task_seed == 123
    assert calls["seeds"] == [123]


# ------------------------------------------------------------- manifest join


def test_manifest_only_sends_texts_kwarg(monkeypatch, tmp_path):
    code, calls = _run(monkeypatch, tmp_path, extra=["--manifest", "/tmp/m.jsonl"])
    assert code == 0
    assert calls["manifest_texts"] == ["/tmp/m.jsonl"]
    kwargs = calls["load_records"][0]["kwargs"]
    assert kwargs == {"texts": {"sentinel": "/tmp/m.jsonl"}}
    assert "audio_text_dir" not in kwargs


def test_audio_text_cache_with_manifest_sends_two_kwargs(monkeypatch, tmp_path):
    code, calls = _run(
        monkeypatch, tmp_path,
        extra=["--audio-text-cache", "/tmp/atc", "--manifest", "/tmp/m.jsonl"],
    )
    assert code == 0
    assert calls["manifest_texts"] == ["/tmp/m.jsonl"]
    assert calls["load_records"][0]["kwargs"] == {
        "audio_text_dir": "/tmp/atc", "texts": {"sentinel": "/tmp/m.jsonl"}
    }
    # exactly one manual_seed call per run (train_joint_av.py line 144)
    assert calls["seeds"] == [0]


# --------------------------------------------------------------- smoke order


def test_smoke_wins_over_missing_caches(monkeypatch, tmp_path, capsys):
    """--smoke bypasses the cache gate entirely (checked first)."""
    monkeypatch.setattr(
        sys, "argv", ["train_joint_av.py", "--smoke", "--out", str(tmp_path / "s1")]
    )
    assert tja.main() == 0
    assert "TRAIN_JOINT_AV_SMOKE_OK" in capsys.readouterr().out


def test_smoke_wins_over_audio_text_gating(monkeypatch, tmp_path, capsys):
    """--smoke wins even with --audio-text-cache and no --manifest."""
    monkeypatch.setattr(sys, "argv", [
        "train_joint_av.py", "--smoke", "--out", str(tmp_path / "s2"),
        "--av-cache", str(tmp_path / "av_cache"),
        "--audio-text-cache", str(tmp_path / "audio_text_cache"),
    ])
    assert tja.main() == 0
    assert "TRAIN_JOINT_AV_SMOKE_OK" in capsys.readouterr().out


# ----------------------------------------------- repo default config (real file)


def test_default_config_real_file_integration(monkeypatch, tmp_path):
    """No --config: the repo default configs/m2_joint_av.yaml is loaded.

    Real-file integration: adapter "t2v-a14b", cond pooler 4096 -> 1024
    (video.text_dim -> audio.dim), task_mix commented out -> None. Costly
    (~1.5 s, 12-layer 1024-dim AudioDiT on CPU) but pinned once.
    """
    calls = _install_fakes(monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_joint_av.py",
        "--av-cache", str(tmp_path / "av_cache"),
        "--text-cache", str(tmp_path / "text_cache"),
        "--out", str(tmp_path / "run"),
    ])
    assert tja.main() == 0
    assert calls["from_pretrained"][0]["name"] == "t2v-a14b"
    trainer = calls["runner_init"][0]["trainer"]
    assert trainer.audio.cond_pooler.in_features == 4096
    assert trainer.audio.cond_pooler.out_features == 1024
    assert calls["runner_init"][0]["cfg"].task_mix is None
