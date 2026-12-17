# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for the P1a reward-model registry (reward/config.py).

Base coverage in test_p1a.py pins the whitelist loop, a bare KeyError on
unknown names, and three fields of the videoreward entry. This suite pins
the module-level boundary semantics the base file leaves open:

- ALLOWED_LICENSES: exact tuple value and type.
- RewardSpec: frozen dataclass — field names/order, FrozenInstanceError
  message, hashability, value equality, repr, field types.
- REWARD_MODELS registry: exact key set, full videoreward spec values
  (license-sensitive anchor: Apache-2.0 only, NC lines never registered),
  identity stability, live-dict lookup.
- get_reward_spec: exact KeyError message + args + suppressed context for
  unknown names (incl. sorted multi-key rendering and None key), and the
  license gate's exact ValueError message via an injected non-allowed spec
  (registry dict is mutated under monkeypatch and restored after each test).

Pure CPU: no GPU, no network, no weights — the registry is static data.
"""

from __future__ import annotations

import dataclasses

import pytest

from theama.reward.config import (
    ALLOWED_LICENSES,
    REWARD_MODELS,
    RewardSpec,
    get_reward_spec,
)


# ---------------------------------------------------------------------------
# ALLOWED_LICENSES
# ---------------------------------------------------------------------------


class TestAllowedLicenses:
    def test_exact_value(self):
        assert ALLOWED_LICENSES == ("Apache-2.0", "MIT")

    def test_is_tuple(self):
        assert type(ALLOWED_LICENSES) is tuple


# ---------------------------------------------------------------------------
# RewardSpec dataclass
# ---------------------------------------------------------------------------


class TestRewardSpec:
    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(RewardSpec)] == [
            "name",
            "repo_id",
            "license",
            "base",
            "vram_gb",
            "multi_dim",
        ]

    def test_frozen_blocks_assignment_with_exact_message(self):
        spec = get_reward_spec("videoreward")
        with pytest.raises(dataclasses.FrozenInstanceError) as exc:
            spec.license = "MIT"
        assert str(exc.value) == "cannot assign to field 'license'"

    def test_frozen_is_hashable(self):
        # frozen=True + eq=True => hashable (contrast: mutable ImageConfig is not)
        assert isinstance(hash(get_reward_spec("videoreward")), int)

    def test_eq_by_value(self):
        twin = RewardSpec(
            "videoreward",
            "KlingTeam/VideoReward",
            "Apache-2.0",
            base="Qwen2-VL-2B",
            vram_gb=5,
            multi_dim=True,
        )
        assert twin == get_reward_spec("videoreward")

    def test_ne_on_field_change(self):
        spec = get_reward_spec("videoreward")
        other = dataclasses.replace(spec, vram_gb=6)
        assert other != spec

    def test_repr_exact(self):
        assert repr(get_reward_spec("videoreward")) == (
            "RewardSpec(name='videoreward', repo_id='KlingTeam/VideoReward', "
            "license='Apache-2.0', base='Qwen2-VL-2B', vram_gb=5, multi_dim=True)"
        )


# ---------------------------------------------------------------------------
# REWARD_MODELS registry
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_key_set_exact(self):
        # license-sensitive anchor: the registry holds only the Apache-2.0
        # VideoReward entry — no NC / community-license reward models.
        assert list(REWARD_MODELS) == ["videoreward"]

    def test_videoreward_spec_full(self):
        spec = REWARD_MODELS["videoreward"]
        assert spec.name == "videoreward"
        assert spec.repo_id == "KlingTeam/VideoReward"
        assert spec.license == "Apache-2.0"
        assert spec.base == "Qwen2-VL-2B"
        assert spec.vram_gb == 5
        assert spec.multi_dim is True

    def test_field_types(self):
        spec = REWARD_MODELS["videoreward"]
        assert type(spec.vram_gb) is int
        assert type(spec.multi_dim) is bool

    def test_registry_object_identity_stable(self):
        assert REWARD_MODELS["videoreward"] is REWARD_MODELS["videoreward"]

    def test_registry_is_plain_dict(self):
        assert type(REWARD_MODELS) is dict


# ---------------------------------------------------------------------------
# get_reward_spec — happy path
# ---------------------------------------------------------------------------


class TestGetRewardSpecHappyPath:
    def test_returns_registered_object_by_identity(self):
        assert get_reward_spec("videoreward") is REWARD_MODELS["videoreward"]

    def test_lookup_is_live_on_the_module_dict(self, monkeypatch):
        spec = RewardSpec("mitrm", "Acme/MIT-Reward", "MIT",
                          base="X", vram_gb=1, multi_dim=False)
        monkeypatch.setitem(REWARD_MODELS, "mitrm", spec)
        assert get_reward_spec("mitrm") is spec


# ---------------------------------------------------------------------------
# get_reward_spec — unknown name
# ---------------------------------------------------------------------------


class TestUnknownName:
    def test_keyerror_args_exact(self):
        with pytest.raises(KeyError) as exc:
            get_reward_spec("minimax-h3-reward")
        assert exc.value.args == (
            "unknown reward model 'minimax-h3-reward'; "
            "registered: ['videoreward']",
        )

    def test_keyerror_str_double_quotes(self):
        with pytest.raises(KeyError) as exc:
            get_reward_spec("nope")
        assert str(exc.value) == (
            '"unknown reward model \'nope\'; registered: [\'videoreward\']"'
        )

    def test_context_suppressed(self):
        with pytest.raises(KeyError) as exc:
            get_reward_spec("nope")
        assert exc.value.__cause__ is None
        assert exc.value.__suppress_context__ is True

    def test_registered_list_sorted_across_injected_keys(self, monkeypatch):
        spec = RewardSpec("aaa-first", "Acme/Z", "MIT",
                          base="X", vram_gb=1, multi_dim=False)
        monkeypatch.setitem(REWARD_MODELS, "aaa-first", spec)
        with pytest.raises(KeyError) as exc:
            get_reward_spec("zzz")
        assert exc.value.args[0] == (
            "unknown reward model 'zzz'; registered: ['aaa-first', 'videoreward']"
        )

    def test_none_key_rendered_bare(self):
        with pytest.raises(KeyError) as exc:
            get_reward_spec(None)
        assert exc.value.args[0] == (
            "unknown reward model None; registered: ['videoreward']"
        )


# ---------------------------------------------------------------------------
# get_reward_spec — license gate
# ---------------------------------------------------------------------------


class TestLicenseGate:
    def test_non_allowed_license_value_error_exact(self, monkeypatch):
        spec = RewardSpec("badnc", "Some/NC-Reward", "CC-BY-NC-4.0",
                          base="X", vram_gb=1, multi_dim=False)
        monkeypatch.setitem(REWARD_MODELS, "badnc", spec)
        with pytest.raises(ValueError) as exc:
            get_reward_spec("badnc")
        assert str(exc.value) == (
            "reward model 'badnc' is licensed CC-BY-NC-4.0; "
            "only ('Apache-2.0', 'MIT') are allowed in this repo"
        )

    def test_gate_message_interpolates_allowed_licenses(self, monkeypatch):
        spec = RewardSpec("badnc", "Some/NC-Reward", "Proprietary",
                          base="X", vram_gb=1, multi_dim=False)
        monkeypatch.setitem(REWARD_MODELS, "badnc", spec)
        with pytest.raises(ValueError) as exc:
            get_reward_spec("badnc")
        assert repr(ALLOWED_LICENSES) in str(exc.value)

    def test_gate_applies_only_to_requested_name(self, monkeypatch):
        # A non-allowed entry sitting in the registry does not poison
        # lookups of other (allowed) names.
        spec = RewardSpec("badnc", "Some/NC-Reward", "Proprietary",
                          base="X", vram_gb=1, multi_dim=False)
        monkeypatch.setitem(REWARD_MODELS, "badnc", spec)
        assert get_reward_spec("videoreward") is REWARD_MODELS["videoreward"]
