"""Offline acceptance reference, not a production integration.

Complement WorldPhysicsBench and engine RFC with paired evaluation semantics; compare same original prompt and input seed across candidate engines; report coverage, failure, A/V consistency and quality, no claim of superiority from synthetic fixtures.
Related work: #19 #25 #26.
Run: python3 benchmarks/closed_loop_acceptance_v1.py
All examples are synthetic. No network, provider, paid compute, or production data.
"""

def paired_quality(baseline, candidate):
    if set(baseline) != set(candidate) or not baseline:
        raise ValueError("unmatched benchmark")
    if any(type(v) is not bool for v in list(baseline.values()) + list(candidate.values())):
        raise ValueError("unverified observation")
    n = len(baseline)
    return {"cases": n, "baseline_pass": sum(baseline.values()),
            "candidate_pass": sum(candidate.values()),
            "regressions": sum(baseline[k] and not candidate[k] for k in baseline)}

def test():
    a = {"gravity": True, "sync": False}
    assert paired_quality(a, {"gravity": True, "sync": True})["candidate_pass"] == 2
    assert paired_quality(a, {"gravity": False, "sync": True})["regressions"] == 1
    for bad in [{"gravity": True}, {"gravity": True, "sync": None}]:
        try:
            paired_quality(a, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete evidence accepted")

if __name__ == "__main__":
    test()
    print("synthetic acceptance reference: PASS")
