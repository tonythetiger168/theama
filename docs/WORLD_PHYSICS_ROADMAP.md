# Cross-repo world-conditioned video roadmap

P0 — Keep current M1 VBench and M2 real-data A/V acceptance gates; 50/50 probe-valid is not quality parity. Add WorldPhysicsBench staged 100 core -> 800 cases: human 50, road 100, flight 50, collision 100, identity 100, optics 50, scene 100, voice 100, fantasy 50, long-shot 100. Positive/negative pairs, camera confounds, scoped exceptions and held-out scenes.
P0 — Rights gate: existing H3/LTX restrictions remain; third-party generated clips evaluation-only unless affirmative model-training rights and provenance independently documented. Synthetic geometry and consented/licensed source only; dataset split by scene/source, no eval leakage.
P1 — Physics reward with rubric labels, uncertainty/abstention, calibrated held-out labels, DPO/LoRA ablations on existing Wan TI2V 5B; compare prompt-only vs pose/depth/flow/camera/world-state conditioning. Do not claim reward model trained.
P2 — Scale to existing A14B MoE (27B total/14B active), 30s Extend, 4K then 8K, Audio DiT cross-attention; 1–2B toy research optional, no from-scratch large pretrain promise. Measure quality, motion, A/V sync, speed, peak memory, cost; compare dated Seedance versions only when licensed and accessible. Maintain current roadmap and GPU budget guard.

## Shared acceptance protocol
- Versioned world-physics-v1 rule IDs, immutable asset hashes, timestamps and evidence; unknown blocks automatic acceptance; coverage is not semantic proof.
- P0 first; P1/P2 follow-up implementation tracked separately if large. No direct main writes, merge, deploy, paid API or GPU activation. No private footage or credentials in public repos.
- Fixed benchmark versions, seeds, duration/resolution/candidate budget, independent blind labels; report pass yield, accepted-minute cost, latency, confidence intervals and failure categories. Seedance 3.0 is a future target, not verified parity or a claimed release.
- CPU tests and existing regression gates required before review; real GPU/quality acceptance requires separate approval.
