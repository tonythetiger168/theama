# SPDX-License-Identifier: Apache-2.0
"""Validate a scorer against blind human A/B choices (pure logic, CPU).

Gate (docs/vjepa-evaluation.md): at least 100 decided same-prompt pairs from at
least 20 different prompts, and at least 65% plain and motion-balanced
agreement. Pairs sharing a prompt are not independent, so the 95% interval
resamples whole prompts and its lower end must be above 50%. Motion-balanced means the average of
the agreement on pairs where the human preferred the clip with more motion and
on pairs where they preferred the clip with less. A scorer that only rewards
stillness gets 50% on it, however good its plain accuracy looks.
"""

from __future__ import annotations

import hashlib
import json
import random
from itertools import combinations
from urllib.parse import quote

from .media import is_sha256
from .score_check import validate_scores

MIN_PAIRS = 100
MIN_ACCURACY = 0.65
MIN_PER_MOTION_SIDE = 20
MIN_PROMPTS = 20
BOOTSTRAP = 2000
CHOICES = ("a", "b", "tie")


def sample_pairs(
    items: list[tuple[str, str, str, str]], count: int, seed: int = 0
) -> list[dict]:
    """Pick random same-prompt pairs from ``(prompt_id, video, prompt, sha256)``.

    Never uses scores: picking best-vs-worst would flatter the scorer. Prompts
    take turns so that none dominates, and the A/B sides are shuffled. Clips
    with identical bytes count as one clip, whatever their path or prompt id.
    """
    rng = random.Random(seed)
    by_prompt: dict[str, list[tuple[str, str, str]]] = {}
    used: set[str] = set()
    for prompt_id, video, prompt, sha in sorted(items):
        if sha not in used:
            used.add(sha)
            by_prompt.setdefault(prompt_id, []).append((video, prompt, sha))
    queues = []
    for prompt_id in sorted(by_prompt):
        pairs = list(combinations(by_prompt[prompt_id], 2))
        rng.shuffle(pairs)
        if pairs:
            queues.append((prompt_id, pairs))
    rng.shuffle(queues)
    out: list[dict] = []
    while queues and len(out) < count:
        for prompt_id, pairs in queues:
            if len(out) == count:
                break
            (a, prompt, sha_a), (b, _, sha_b) = rng.sample(pairs.pop(), 2)
            out.append({"prompt_id": prompt_id, "prompt": prompt, "video_a": a, "video_b": b,
                        "sha256_a": sha_a, "sha256_b": sha_b})
        queues = [q for q in queues if q[1]]
    return out


def add_repeats(pairs: list[dict], count: int, seed: int = 0) -> list[dict]:
    """Append ``count`` earlier pairs with the sides swapped, to measure whether
    the person judging agrees with themselves."""
    again = random.Random(seed).sample(pairs, min(count, len(pairs)))
    return pairs + [
        {**p, "video_a": p["video_b"], "video_b": p["video_a"],
         "sha256_a": p["sha256_b"], "sha256_b": p["sha256_a"]}
        for p in again
    ]


def _identity(row: dict) -> tuple:
    """What was compared, side by side. Paths are deliberately left out."""
    return row["prompt_id"], row["prompt"], row["sha256_a"], row["sha256_b"]


def _checked_rows(rows, where: str) -> list[dict]:
    seen = set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) for k in ("prompt_id", "prompt")
        ):
            raise ValueError(f"{where} {number}: missing prompt_id or prompt")
        if not is_sha256(row.get("sha256_a")) or not is_sha256(row.get("sha256_b")):
            raise ValueError(f"{where} {number}: missing or malformed clip digest")
        if row["sha256_a"] == row["sha256_b"]:
            raise ValueError(f"{where} {number}: identical clips")
        if _identity(row) in seen:
            raise ValueError(f"{where} {number}: pair repeated")
        seen.add(_identity(row))
    return rows


def parse_manifest(text: str) -> list[dict]:
    """Pairs frozen by make_compare_sheet.py before anyone judged them."""
    try:
        pairs = json.loads(text)["pairs"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"bad manifest: {type(exc).__name__}: {exc}") from exc
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("bad manifest: no pairs")
    return _checked_rows(pairs, "manifest pair")


def parse_labels(text: str, manifest_text: str) -> list[dict]:
    """Parse labels.jsonl against the frozen manifest it was made from.

    Every label must name this manifest revision, and every manifest pair must
    be labelled, so inconvenient pairs cannot be left out. Anything else raises
    ``ValueError``.
    """
    revision = text_sha256(manifest_text)
    expected = {_identity(p) for p in parse_manifest(manifest_text)}
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"labels line {number}: {exc}") from exc
        rows.append(row)
    for number, row in enumerate(_checked_rows(rows, "label"), 1):
        if row.get("choice") not in CHOICES:
            raise ValueError(f"label {number}: bad choice")
        if row.get("manifest_sha256") != revision:
            raise ValueError(f"label {number}: made from another manifest revision")
        if _identity(row) not in expected:
            raise ValueError(f"label {number}: pair is not in the manifest")
    if len(rows) != len(expected):
        raise ValueError(f"{len(expected) - len(rows)} manifest pair(s) not labelled")
    return rows


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rate(hits: list[bool]) -> float | None:
    return sum(hits) / len(hits) if hits else None


def _balanced(outcomes: list[tuple[str, bool, float]]) -> tuple:
    """Agreement where the human's winner moves more, where it moves less, and
    their average (None unless both sides have pairs)."""
    more = [hit for _, hit, delta in outcomes if delta > 0]
    less = [hit for _, hit, delta in outcomes if delta < 0]
    rates = (_rate(more), _rate(less))
    return more, less, None if None in rates else sum(rates) / 2


def _interval(outcomes: list[tuple[str, bool, float]]) -> list[float] | None:
    """95% bootstrap interval of balanced agreement, resampling whole prompts."""
    groups: dict[str, list] = {}
    for item in outcomes:
        groups.setdefault(item[0], []).append(item)
    if len(groups) < 2:
        return None
    rng = random.Random(0)
    pool = [groups[k] for k in sorted(groups)]
    values = []
    for _ in range(BOOTSTRAP):
        value = _balanced([o for g in rng.choices(pool, k=len(pool)) for o in g])[2]
        if value is not None:
            values.append(value)
    if len(values) < BOOTSTRAP / 2:
        return None
    values.sort()
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values))]]


def evaluate(scores: list[dict], labels: list[dict], reward: str) -> dict:
    """Agreement report for one scorer. An equal score counts as a miss.

    Scores and labels are joined on prompt and clip digest, never on path, so a
    replaced file cannot inherit a judgement and a moved file keeps it.
    """
    by_clip = {
        (r["prompt_id"], r["prompt"], r.get("video_sha256")): r
        for r in scores if r.get("reward") == reward
    }
    first: dict[frozenset, str] = {}
    repeats: list[bool] = []
    outcomes: list[tuple[str, bool, float]] = []
    ties = 0
    missing = 0
    for row in labels:
        winner = "tie" if row["choice"] == "tie" else row["sha256_" + row["choice"]]
        key = frozenset((row["sha256_a"], row["sha256_b"]))
        if key in first:  # consistency repeat: never counted as new evidence
            repeats.append(first[key] == winner)
            continue
        first[key] = winner
        if winner == "tie":
            ties += 1
            continue
        a, b = (
            by_clip.get((row["prompt_id"], row["prompt"], row[side]))
            for side in ("sha256_a", "sha256_b")
        )
        if a is None or b is None:
            missing += 1
            continue
        win, lose = (a, b) if row["choice"] == "a" else (b, a)
        # Group by prompt text: one prompt under two ids is still one source.
        outcomes.append((
            " ".join(a["prompt"].split()),
            win["overall"] > lose["overall"],
            win["dims"]["motion"] - lose["dims"]["motion"],
        ))

    more, less, balanced = _balanced(outcomes)
    accuracy = _rate([hit for _, hit, _ in outcomes])
    prompts = len({prompt for prompt, _, _ in outcomes})
    interval = _interval(outcomes)
    reasons = []
    if missing:
        reasons.append(f"{missing} labelled pair(s) have no score for these exact clips")
    if len(outcomes) < MIN_PAIRS:
        reasons.append(f"{len(outcomes)} decided pairs, need {MIN_PAIRS}")
    if prompts < MIN_PROMPTS:
        reasons.append(f"{prompts} independent prompts, need {MIN_PROMPTS}")
    if min(len(more), len(less)) < MIN_PER_MOTION_SIDE:
        reasons.append(f"need {MIN_PER_MOTION_SIDE} pairs on each motion side")
    if accuracy is None or accuracy < MIN_ACCURACY:
        reasons.append(f"accuracy below {MIN_ACCURACY}")
    if balanced is None or balanced < MIN_ACCURACY:
        reasons.append(f"motion-balanced accuracy below {MIN_ACCURACY}")
    if interval is None or interval[0] <= 0.5:
        reasons.append("95% interval does not exclude chance")
    return {
        "reward": reward,
        "passed": not reasons,
        "reasons": reasons,
        "pairs": len(outcomes),
        "independent_prompts": prompts,
        "ties": ties,
        "missing_scores": missing,
        "accuracy": accuracy,
        "motion_balanced_accuracy": balanced,
        "motion_balanced_ci95": interval,
        "winner_moves_more": {"pairs": len(more), "accuracy": _rate(more)},
        "winner_moves_less": {"pairs": len(less), "accuracy": _rate(less)},
        "repeat_pairs": len(repeats),
        "repeat_agreement": _rate(repeats),
    }


def validate_text(scores_text: str, labels_text: str, manifest_text: str) -> dict:
    """Run the gate from raw file contents and record their digests."""
    rows = validate_scores(scores_text)["usable_rows"]
    tags = {r.get("reward") for r in rows}
    if len(tags) != 1:
        raise ValueError(f"scores must come from exactly one scorer, found {len(tags)}")
    report = evaluate(rows, parse_labels(labels_text, manifest_text), tags.pop())
    report["scores_sha256"] = text_sha256(scores_text)
    report["labels_sha256"] = text_sha256(labels_text)
    report["manifest_sha256"] = text_sha256(manifest_text)
    return report


def unvalidated_rewards(rows: list[dict], report: dict | None, prefix: str) -> list[str]:
    """Reward tags starting with ``prefix`` that ``report`` does not clear."""
    cleared = report["reward"] if report and report["passed"] is True else None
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
const P=__PAIRS__,R="__REVISION__",K="theama-pairs-"+R,$=i=>document.getElementById(i);
let L={};try{L=JSON.parse(localStorage.getItem(K))||{}}catch(e){}
let i=P.findIndex((_,j)=>!L[j]);if(i<0)i=P.length-1;
function show(){$("n").textContent=`第 ${i+1} / ${P.length} 組，已完成 ${Object.keys(L).length} 組`;
$("p").textContent=P[i].prompt;
for(const s of "ab")$(s).src="__MEDIA__/"+P[i]["sha256_"+s]+".mp4"}
document.querySelectorAll("[data-c]").forEach(b=>b.onclick=()=>{L[i]=b.dataset.c;
try{localStorage.setItem(K,JSON.stringify(L))}catch(e){}
if(i<P.length-1)i++;show()});
$("back").onclick=()=>{if(i)i--;show()};
$("save").onclick=()=>{const t=P.map((p,j)=>L[j]&&JSON.stringify({prompt_id:p.prompt_id,
prompt:p.prompt,video_a:p.video_a,video_b:p.video_b,sha256_a:p.sha256_a,sha256_b:p.sha256_b,
manifest_sha256:R,choice:L[j]})).filter(Boolean).join("\\n")+"\\n";
const u=document.createElement("a");u.href=URL.createObjectURL(new Blob([t]));
u.download="labels.jsonl";u.click()};show();
</script></html>
"""


def render_page(pairs: list[dict], revision: str, media: str) -> str:
    """Offline comparison page. Shows no scores and no file names.

    Clips are loaded by digest from the ``media`` folder, and saved answers are
    stored under the manifest revision, so a new clip never meets old answers.
    """
    # "<" is escaped so that a prompt cannot close the script element.
    data = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
    page = _PAGE.replace("__REVISION__", revision).replace("__MEDIA__", quote(media))
    return page.replace("__PAIRS__", data)
