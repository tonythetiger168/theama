# SPDX-License-Identifier: Apache-2.0
"""Validate a scorer against blind human A/B choices (pure logic, CPU).

Gate (docs/vjepa-evaluation.md): at least 100 decided same-prompt pairs, and
at least 65% motion-balanced agreement. Motion-balanced means the average of
the agreement on pairs where the human preferred the clip with more motion and
on pairs where they preferred the clip with less. A scorer that only rewards
stillness gets 50% on it, however good its plain accuracy looks.
"""

from __future__ import annotations

import html
import json
import random
from itertools import combinations

MIN_PAIRS = 100
MIN_ACCURACY = 0.65
MIN_PER_MOTION_SIDE = 20
CHOICES = ("a", "b", "tie")


def sample_pairs(items: list[tuple[str, str, str]], count: int, seed: int = 0) -> list[dict]:
    """Pick random same-prompt pairs from ``(prompt_id, video, prompt)``.

    Never uses scores: picking best-vs-worst would flatter the scorer. Prompts
    take turns so that none dominates, and the A/B sides are shuffled.
    """
    rng = random.Random(seed)
    by_prompt: dict[str, list[tuple[str, str]]] = {}
    for prompt_id, video, prompt in items:
        by_prompt.setdefault(prompt_id, []).append((video, prompt))
    queues = []
    for prompt_id in sorted(by_prompt):
        pairs = list(combinations(sorted(by_prompt[prompt_id]), 2))
        rng.shuffle(pairs)
        if pairs:
            queues.append((prompt_id, pairs))
    rng.shuffle(queues)
    out: list[dict] = []
    while queues and len(out) < count:
        for prompt_id, pairs in queues:
            if len(out) == count:
                break
            (a, prompt), (b, _) = rng.sample(pairs.pop(), 2)
            out.append({"prompt_id": prompt_id, "prompt": prompt, "video_a": a, "video_b": b})
        queues = [q for q in queues if q[1]]
    return out


def parse_labels(text: str) -> list[dict]:
    """Parse labels.jsonl; malformed or repeated pairs raise ``ValueError``."""
    rows, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            a, b, choice, prompt_id = (
                row["video_a"], row["video_b"], row["choice"], row["prompt_id"]
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"labels line {number}: {type(exc).__name__}: {exc}") from exc
        if choice not in CHOICES or a == b:
            raise ValueError(f"labels line {number}: bad choice or identical videos")
        key = frozenset((a, b))
        if key in seen:
            raise ValueError(f"labels line {number}: pair labelled twice")
        seen.add(key)
        rows.append({"prompt_id": prompt_id, "video_a": a, "video_b": b, "choice": choice})
    return rows


def _rate(hits: list[bool]) -> float | None:
    return sum(hits) / len(hits) if hits else None


def evaluate(scores: list[dict], labels: list[dict], reward: str) -> dict:
    """Agreement report for one scorer. An equal score counts as a miss."""
    by_video = {r["video"]: r for r in scores if r.get("reward") == reward}
    hits: list[bool] = []
    more_motion: list[bool] = []
    less_motion: list[bool] = []
    ties = 0
    missing = 0
    for row in labels:
        if row["choice"] == "tie":
            ties += 1
            continue
        a, b = by_video.get(row["video_a"]), by_video.get(row["video_b"])
        if a is None or b is None:
            missing += 1
            continue
        if not a["prompt_id"] == b["prompt_id"] == row["prompt_id"]:
            raise ValueError(f"pair mixes prompts: {row['video_a']} / {row['video_b']}")
        win, lose = (a, b) if row["choice"] == "a" else (b, a)
        hit = win["overall"] > lose["overall"]
        hits.append(hit)
        delta = win["dims"]["motion"] - lose["dims"]["motion"]
        if delta > 0:
            more_motion.append(hit)
        elif delta < 0:
            less_motion.append(hit)

    sides = (_rate(more_motion), _rate(less_motion))
    balanced = None if None in sides else sum(sides) / 2
    accuracy = _rate(hits)
    reasons = []
    if missing:
        reasons.append(f"{missing} labelled pair(s) have no score")
    if len(hits) < MIN_PAIRS:
        reasons.append(f"{len(hits)} decided pairs, need {MIN_PAIRS}")
    if min(len(more_motion), len(less_motion)) < MIN_PER_MOTION_SIDE:
        reasons.append(f"need {MIN_PER_MOTION_SIDE} pairs on each motion side")
    if accuracy is None or accuracy < MIN_ACCURACY:
        reasons.append(f"accuracy below {MIN_ACCURACY}")
    if balanced is None or balanced < MIN_ACCURACY:
        reasons.append(f"motion-balanced accuracy below {MIN_ACCURACY}")
    return {
        "reward": reward,
        "passed": not reasons,
        "reasons": reasons,
        "pairs": len(hits),
        "ties": ties,
        "missing_scores": missing,
        "accuracy": accuracy,
        "motion_balanced_accuracy": balanced,
        "winner_moves_more": {"pairs": len(more_motion), "accuracy": sides[0]},
        "winner_moves_less": {"pairs": len(less_motion), "accuracy": sides[1]},
    }


def unvalidated_rewards(rows: list[dict], report: dict | None, prefix: str) -> list[str]:
    """Reward tags starting with ``prefix`` that ``report`` does not clear."""
    cleared = report.get("reward") if report and report.get("passed") is True else None
    tags = {str(r.get("reward", "")) for r in rows}
    return sorted(t for t in tags if t.startswith(prefix) and t != cleared)


_PAGE = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>影片比較</title>
<style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:1rem}
.v{display:grid;grid-template-columns:1fr 1fr;gap:1rem}video{width:100%}
button{font-size:1rem;padding:.6rem 1rem;margin:.5rem .5rem 0 0}</style>
<h1>哪一支的動作比較合理？</h1>
<p>只看動作與物理是否合理，不看畫面美不美。真的分不出來再選「分不出來」。</p>
<p id="n"></p><p id="p"></p>
<div class="v"><div>A<video id="a" controls loop muted autoplay playsinline></video></div>
<div>B<video id="b" controls loop muted autoplay playsinline></video></div></div>
<button data-c="a">A 較合理</button><button data-c="b">B 較合理</button>
<button data-c="tie">分不出來</button><button id="back">上一組</button>
<button id="save">下載結果</button>
<script>
const P=__PAIRS__,K="theama-pairs-__KEY__",$=i=>document.getElementById(i);
let L={};try{L=JSON.parse(localStorage.getItem(K))||{}}catch(e){}
let i=P.findIndex((_,j)=>!L[j]);if(i<0)i=P.length-1;
function show(){$("n").textContent=`第 ${i+1} / ${P.length} 組，已完成 ${Object.keys(L).length} 組`;
$("p").textContent=P[i].prompt;$("a").src=P[i].src_a;$("b").src=P[i].src_b}
document.querySelectorAll("[data-c]").forEach(b=>b.onclick=()=>{L[i]=b.dataset.c;
try{localStorage.setItem(K,JSON.stringify(L))}catch(e){}
if(i<P.length-1)i++;show()});
$("back").onclick=()=>{if(i)i--;show()};
$("save").onclick=()=>{const t=P.map((p,j)=>L[j]&&JSON.stringify({prompt_id:p.prompt_id,
video_a:p.video_a,video_b:p.video_b,choice:L[j]})).filter(Boolean).join("\\n")+"\\n";
const u=document.createElement("a");u.href=URL.createObjectURL(new Blob([t]));
u.download="labels.jsonl";u.click()};show();
</script></html>
"""


def render_page(pairs: list[dict], key: str) -> str:
    """Offline comparison page. Shows no scores and no file names."""
    # "<" is escaped so that a prompt cannot close the script element.
    data = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
    return _PAGE.replace("__KEY__", html.escape(key)).replace("__PAIRS__", data)
