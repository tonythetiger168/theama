#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, synthetic CPU rubric fixtures; NOT a video/model quality gate.

The 100-case core is a strict subset of the 800-case suite. Each scene has
one positive and one negative case. All records are evaluation-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

VERSION = "world-physics-v1"
BENCH_VERSION = "worldphysicsbench-synthetic-v1"
FAMILIES = {
    "human": (50, "body_contact"),
    "road": (100, "vehicle_motion"),
    "flight": (50, "flight_motion"),
    "collision": (100, "body_contact"),
    "identity": (100, "identity_unique"),
    "optics": (50, "optics"),
    "scene": (100, "scene_continuity"),
    "voice": (100, "voice_dialogue"),
    "fantasy": (50, "world_exception"),
    "long-shot": (100, "scene_continuity"),
}
RULES = {"identity_unique", "optics", "body_contact", "vehicle_motion",
         "road_environment", "flight_motion", "scene_continuity",
         "voice_dialogue", "world_exception"}
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def check_contract(path):
    raw = Path(path).read_bytes()
    contract = json.loads(raw.decode("utf-8"))
    if (contract.get("version") != VERSION or set(contract.get("ruleIds", [])) != RULES
            or contract.get("review", {}).get("windowMs") != 1000
            or contract.get("review", {}).get("unknownBlocks") is not True
            or contract.get("review", {}).get("requireAssetSha256") is not True):
        raise ValueError("incompatible world physics contract")
    return hashlib.sha256(raw).hexdigest()


def observation(family, index, good):
    """Construct positive/negative fixtures independently of the evaluator."""
    q = (index + 1) / 100
    if family == "human":
        return {"support_min": -q, "support_max": q, "com": 0 if good else 2*q,
                "grounded": True}
    if family == "road":
        if index % 2 == 0:
            return {"mode": "lane", "lane_direction": 1, "world_dx": q+1 if good else -q-1,
                    "grade": q, "max_grade": 0.6, "calibrated": True}
        # camera delta changes sign/magnitude; world velocity is observed minus camera.
        camera = (-1 if index % 4 == 1 else 1) * (2 + q)
        direction = -1 if index % 8 in (1, 3) else 1
        return {"mode": "vehicle", "camera_dx": camera, "observed_dx": camera + direction*(q+1)*(1 if good else -1),
                "heading": 1, "gear": "R" if direction < 0 else "D", "calibrated": True}
    if family == "flight":
        return {"mass": 1+q, "gravity": 9.81, "lift": (1+q)*(10 if good else 3),
                "mode": "hover"}
    if family == "collision":
        return {"center_a": 0, "center_b": 2*q+(0.1 if good else -q),
                "radius_a": q, "radius_b": q}
    if family == "identity":
        return {"actor_ids": [f"cast-{index}", f"extra-{index}" if good else f"cast-{index}"]}
    if family == "optics":
        return {"object_x": q, "mirror_x": 2, "reflection_x": 4-q+(0 if good else 0.2)}
    if family == "scene":
        return {"before_id": f"actor-{index}", "after_id": f"actor-{index}" if good else "other",
                "before_x": q, "after_x": q, "max_jump": 0.05}
    if family == "voice":
        return {"expected_speaker": f"actor-{index}", "speaker": f"actor-{index}" if good else "other",
                "expected_text": f"line-{index}", "text": f"line-{index}", "expected_language": "zh-Hant",
                "language": "zh-Hant", "expected_ms": index*10, "actual_ms": index*10+20}
    if family == "fantasy":
        return {"actor": f"actor-{index}", "shot": f"shot-{index}", "action": "levitate",
                "rule": "body_contact", "claims_approved": True,
                "approval_id": f"fixture-approval-{index}" if good else "unapproved"}
    if family == "long-shot":
        return {"timestamps_ms": [0, 1000, 2000, 3000 if good else 3100, 4000],
                "actor_ids": [f"actor-{index}"]*5, "duration_ms": 4000}
    raise ValueError(f"unknown family: {family}")


def fixture_approvals(index):
    # Independent, synthetic approval registry; model-supplied claims are ignored.
    return {f"fixture-approval-{index}": (f"actor-{index}", f"shot-{index}",
                                          "levitate", "body_contact")}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def strings(values):
    return type(values) is list and bool(values) and all(type(x) is str and x.strip() for x in values)


def oracle(family, obs, approvals=None):
    """Independent formula/rule evaluator. Missing or ambiguous inputs abstain."""
    def nums(*keys):
        values = [obs[k] for k in keys]
        if not all(finite(v) for v in values):
            raise ValueError("non-finite observation")
        return values

    try:
        if family == "human":
            lo, hi, com = nums("support_min", "support_max", "com")
            if lo > hi or obs["grounded"] is not True:
                return "unknown"
            ok = lo <= com <= hi
        elif family == "road":
            if obs["calibrated"] is not True:
                return "unknown"
            if obs["mode"] == "lane":
                lane, dx, grade, maximum = nums("lane_direction", "world_dx", "grade", "max_grade")
                if lane not in (-1, 1) or maximum <= 0 or abs(dx) < 0.05:
                    return "unknown"
                ok = lane*dx > 0 and abs(grade) <= maximum
            elif obs["mode"] == "vehicle":
                cam, delta, heading = nums("camera_dx", "observed_dx", "heading")
                if heading not in (-1, 1) or obs["gear"] not in ("D", "R"):
                    return "unknown"
                world = (delta-cam)*heading
                if not finite(world) or abs(world) < 0.05:
                    return "unknown"
                ok = world > 0 if obs["gear"] == "D" else world < 0
            else:
                return "unknown"
        elif family == "flight":
            mass, g, lift = nums("mass", "gravity", "lift")
            if min(mass, g) <= 0 or lift < 0 or obs["mode"] != "hover":
                return "unknown"
            weight = mass*g
            if not finite(weight):
                return "unknown"
            ok = abs(lift-weight) <= weight*0.05
        elif family == "collision":
            a, b, ra, rb = nums("center_a", "center_b", "radius_a", "radius_b")
            if min(ra, rb) <= 0:
                return "unknown"
            separation, contact = abs(a-b), ra+rb
            if not finite(separation) or not finite(contact):
                return "unknown"
            ok = separation >= contact
        elif family == "identity":
            ids = obs["actor_ids"]
            if not strings(ids):
                return "unknown"
            ok = len(ids) == len(set(ids))
        elif family == "optics":
            x, mirror, reflected = nums("object_x", "mirror_x", "reflection_x")
            ok = abs(reflected-(2*mirror-x)) <= 0.01
        elif family == "scene":
            before, after, jump = nums("before_x", "after_x", "max_jump")
            if jump < 0 or not strings([obs["before_id"], obs["after_id"]]):
                return "unknown"
            ok = obs["before_id"] == obs["after_id"] and abs(after-before) <= jump
        elif family == "voice":
            expected, actual = nums("expected_ms", "actual_ms")
            keys = ("speaker", "text", "language")
            if min(expected, actual) < 0 or not strings([obs[k] for k in keys] + [obs["expected_"+k] for k in keys]):
                return "unknown"
            ok = abs(actual-expected) <= 80 and all(obs[k] == obs["expected_"+k] for k in keys)
        elif family == "fantasy":
            scope = tuple(obs[k] for k in ("actor", "shot", "action", "rule"))
            if not strings(list(scope)) or not strings([obs["approval_id"]]):
                return "unknown"
            # Only a host-provided registry may grant an exception.
            ok = (approvals or {}).get(obs["approval_id"]) == scope
        elif family == "long-shot":
            ticks, ids, duration = obs["timestamps_ms"], obs["actor_ids"], obs["duration_ms"]
            if (type(ticks) is not list or len(ticks) < 2 or not all(type(t) is int and 0 <= t <= 2**53-1 for t in ticks)
                    or type(duration) is not int or not 0 < duration <= 2**53-1
                    or not strings(ids) or len(ids) != len(ticks)):
                return "unknown"
            ok = ticks[0] == 0 and ticks[-1] == duration and all(b-a == 1000 for a,b in zip(ticks,ticks[1:])) and len(set(ids)) == 1
        else:
            return "unknown"
        return "pass" if ok else "fail"
    except (KeyError, TypeError, ValueError, OverflowError):
        return "unknown"


def cases(tier):
    if tier not in (100, 800):
        raise ValueError("tier must be 100 or 800")
    out = []
    for family, (count, rule) in FAMILIES.items():
        for index in range(5 if tier == 100 else count//2):
            scene_id = f"{family}-{index:03d}"
            # Keep paired examples together; calibration and heldout do not share scenes.
            split = "calibration" if index % 5 == 0 else "heldout"
            for good in (True, False):
                obs = observation(family, index, good)
                out.append({"case_id": f"{scene_id}-{'positive' if good else 'negative'}",
                            "scene_id": scene_id, "family": family,
                            "rule_id": "road_environment" if family == "road" and index % 2 == 0 else rule,
                            "contract_version": VERSION, "benchmark_version": BENCH_VERSION,
                            "split": split, "source": "synthetic_numeric_fixture",
                            "evaluation_only": True, "training_allowed": False,
                            "observation": obs, "fixture_sha256": digest(obs),
                            "expected": "pass" if good else "fail"})
    return out


def validate_training_intake(record):
    """Benchmark outputs never enter training. Existing real-data gates are untouched."""
    if record.get("benchmark_version") == BENCH_VERSION or record.get("evaluation_only") is not False:
        raise ValueError("evaluation-only material must not enter training")
    # No third-party rights adjudication is implemented here; fail closed.
    raise ValueError("external training intake requires existing independent license/provenance gate")


def score_predictions(rows, predictions, split="heldout"):
    """CPU rubric scoring with abstention. No missing/unknown prediction is a pass.

    Score is balanced accuracy across families on all selected fixtures (unknown
    contributes zero); coverage and conditional accuracy are reported separately.
    This evaluates structured predictions, NOT generated videos.
    """
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError("empty/unknown split")
    allowed_ids = {row["case_id"] for row in rows}
    if len(allowed_ids) != len(rows):
        raise ValueError("duplicate fixture IDs")
    if any(row["expected"] not in ("pass", "fail") for row in rows):
        raise ValueError("invalid fixture label")
    if set(predictions) - allowed_ids:
        raise ValueError("unknown prediction IDs")
    if any(value not in ("pass", "fail", "unknown") for value in predictions.values()):
        raise ValueError("invalid prediction")
    per_family = {}
    for row in selected:
        counts = per_family.setdefault(row["family"], Counter())
        predicted = predictions.get(row["case_id"], "unknown")
        if predicted not in ("pass", "fail", "unknown"):
            raise ValueError("invalid prediction")
        counts["total"] += 1
        counts["abstained"] += predicted == "unknown"
        counts["correct"] += predicted == row["expected"]
    correct = sum(v["correct"] for v in per_family.values())
    n = len(selected)
    abstained = sum(v["abstained"] for v in per_family.values())
    return {"split": split, "total": n, "correct": correct, "abstained": abstained,
            "coverage": (n-abstained)/n, "conditional_accuracy": correct/(n-abstained) if n>abstained else None,
            "macro_accuracy": sum(v["correct"]/v["total"] for v in per_family.values())/len(per_family),
            "families": {k: dict(v) for k,v in per_family.items()}, "training_allowed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", type=int, choices=(100,800), default=100)
    parser.add_argument("--contract", type=Path, default=ROOT/"docs/world-physics-v1.json")
    parser.add_argument("--out", type=Path, help="new JSON report (does not overwrite)")
    args = parser.parse_args()
    sha = check_contract(args.contract)
    rows = cases(args.tier)
    predictions = {}
    for row in rows:
        index = int(row["scene_id"].rsplit("-",1)[1])
        predictions[row["case_id"]] = oracle(row["family"], row["observation"], fixture_approvals(index))
    report = {"version": BENCH_VERSION, "contract_sha256": sha, "tier": args.tier,
              "scope": "synthetic numeric fixture oracle self-check only", "cases": rows,
              "scores": {s: score_predictions(rows, predictions, s) for s in ("calibration", "heldout")}}
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps({k: v for k,v in report.items() if k != "cases"}, indent=2))
    return 0 if all(predictions[r["case_id"]] == r["expected"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
