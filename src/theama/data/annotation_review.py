# SPDX-License-Identifier: Apache-2.0
"""Human-review + calibration loop for the CPU manifest annotator.

Flow (docs/status.md): run ``annotate_av_manifest.py`` on a licensed manifest,
open ``make_review_sheet.py``'s offline review.html next to the media, label
~50 clips (stratified so rare buckets are covered), export review.jsonl, then
``calibrate_annotations.py`` turns those labels into confusion tables and
calibrated lo/hi thresholds that ``annotate_av_manifest.py --thresholds``
feeds back into the heuristics.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCORE_KEYS = {"has_bgm": "music", "burned_subtitles": "text_frames"}
REVIEW_FIELDS = ("has_bgm", "music_only", "burned_subtitles")


@dataclass
class AnnotatedRow:
    """One row of an annotated manifest, with its resolved absolute video key."""

    row: dict
    video_key: str

    def label(self, field: str) -> bool | None:
        """Heuristic label for a quality flag (True/False/None = unknown)."""
        return self.row.get(field)


def load_annotated_rows(path: str | Path) -> list:
    """Load an annotator-output manifest into :class:`AnnotatedRow` objects."""
    src = Path(path)
    rows = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            video = Path(obj["video"])
            absolute = video if video.is_absolute() else (src.parent / video)
            rows.append(AnnotatedRow(row=obj, video_key=str(absolute.resolve())))
    return rows


def select_review_sample(rows: list, n: int, seed: int = 0) -> list:
    """Deterministic stratified sample over the (has_bgm, burned_subtitles)
    label pairs, so rare buckets (positives, unknowns) are always covered."""
    if n < 1:
        raise ValueError(f"sample size must be positive, got {n}")
    if n >= len(rows):
        return list(rows)

    buckets: dict = {}
    for row in rows:
        buckets.setdefault((row.label("has_bgm"), row.label("burned_subtitles")), []).append(row)

    base = n // len(buckets)
    alloc = {key: min(len(bucket), base) for key, bucket in buckets.items()}
    remainder = n - sum(alloc.values())
    by_headroom = sorted(
        buckets,
        key=lambda k: (-(len(buckets[k]) - alloc[k]), str(k)),
    )
    while remainder > 0:
        progressed = False
        for key in by_headroom:
            if remainder == 0:
                break
            if alloc[key] < len(buckets[key]):
                alloc[key] += 1
                remainder -= 1
                progressed = True
        if not progressed:
            break

    rng = random.Random(seed)
    chosen: list = []
    for key in buckets:  # insertion order: deterministic draw sequence
        bucket = buckets[key]
        take = alloc[key]
        chosen.extend(rng.sample(bucket, take) if take < len(bucket) else list(bucket))
    order = {id(r): i for i, r in enumerate(rows)}
    chosen.sort(key=lambda r: order[id(r)])
    return chosen


_PAGE = """<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="utf-8">
<title>Theama annotation review</title>
<style>
body { font-family: sans-serif; margin: 2em; }
.clip { border: 1px solid #ccc; border-radius: 8px; padding: 1em; margin-bottom: 1em; }
video { width: 320px; display: block; margin-bottom: 0.5em; }
label { margin-right: 0.8em; }
textarea { width: 40em; height: 3em; display: block; margin-top: 0.5em; }
</style>
</head>
<body>
<h1>Theama annotation review</h1>
<p>Play each clip, answer the three flags, fix the audio caption if needed.
Answers autosave in this browser.</p>
<div id="rows"></div>
<button id="export">下載 review.jsonl</button>
<script>
const ITEMS = __ITEMS__;
const FIELDS = ["has_bgm", "music_only", "burned_subtitles"];
const SAVE_KEY = "theama-review-v1";

function loadSave() {
  try { return JSON.parse(localStorage.getItem(SAVE_KEY) || "{}"); }
  catch (e) { return {}; }
}
const saved = loadSave();

function val(name) {
  const el = document.querySelector("input[name=\\"" + name + "\\"]:checked");
  if (!el) return null;
  return el.value === "true" ? true : (el.value === "false" ? false : null);
}

function persist(item, field, value) {
  const entry = saved[item.video_key] || {};
  entry[field] = value;
  saved[item.video_key] = entry;
  try { localStorage.setItem(SAVE_KEY, JSON.stringify(saved)); } catch (e) {}
}

const container = document.getElementById("rows");
ITEMS.forEach(function (item, i) {
  const div = document.createElement("div");
  div.className = "clip";
  div.id = "c" + i;

  const title = document.createElement("div");
  title.textContent = (i + 1) + ". " + item.video_src;
  div.appendChild(title);

  const video = document.createElement("video");
  video.src = item.video_src;
  video.controls = true;
  div.appendChild(video);

  const prior = saved[item.video_key] || {};
  FIELDS.forEach(function (field) {
    const group = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = field + ": ";
    group.appendChild(label);
    const suggested = field in prior ? prior[field] : item.suggested[field];
    [["true", "true"], ["false", "false"], ["unknown", "unknown?"]].forEach(function (opt) {
      const input = document.createElement("input");
      input.type = "radio";
      input.name = field + i;
      input.value = opt[0];
      if (String(suggested) === opt[0]) input.checked = true;
      input.addEventListener("change", function () { persist(item, field, val(field + i)); });
      group.appendChild(input);
      const lab = document.createElement("label");
      lab.htmlFor = "";
      lab.textContent = " " + opt[1] + " ";
      group.appendChild(lab);
    });
    div.appendChild(group);
  });

  const cap = document.createElement("textarea");
  cap.value = "audio_caption" in prior ? prior.audio_caption : item.audio_caption;
  cap.addEventListener("change", function () { persist(item, "audio_caption", cap.value); });
  div.appendChild(cap);

  container.appendChild(div);
});

document.getElementById("export").addEventListener("click", function () {
  const lines = ITEMS.map(function (item, i) {
    return JSON.stringify({
      video: item.video_key,
      has_bgm: val("has_bgm" + i),
      music_only: val("music_only" + i),
      burned_subtitles: val("burned_subtitles" + i),
      audio_caption: document.querySelector("#c" + i + " textarea").value
    });
  });
  const blob = new Blob([lines.join("\\n") + "\\n"], { type: "application/jsonl" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "review.jsonl";
  a.click();
  URL.revokeObjectURL(url);
});
</script>
</body>
</html>
"""


def write_review_page(rows: list, out_dir: str | Path) -> Path:
    """Write review.html (+ review_items.json) next to the media and return
    the page path. Media paths are relative to ``out_dir``; captions are
    embedded via DOM textContent / escaped JSON, never raw HTML."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for row in rows:
        items.append({
            "video_src": os.path.relpath(row.video_key, out),
            "video_key": row.video_key,
            "suggested": {f: row.label(f) for f in REVIEW_FIELDS},
            "audio_caption": row.row.get("audio_caption") or row.row.get("caption") or "",
        })
    (out / "review_items.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    page = out / "review.html"
    page.write_text(_PAGE.replace("__ITEMS__", payload), encoding="utf-8")
    return page


def suggest_thresholds(
    pairs: list,
    precision: float = 0.9,
    min_per_class: int = 5,
) -> dict:
    """Suggest lo/hi score thresholds from (score, human label) pairs.

    ``lo`` = smallest score covering ``precision`` of the negative class,
    ``hi`` = largest score covering ``precision`` of the positive class.
    Status is ``insufficient`` (too few labels), ``overlap`` (classes are not
    separable at this precision) or ``ok``.
    """
    false_scores = [s for s, human in pairs if human is False]
    true_scores = [s for s, human in pairs if human is True]
    if len(false_scores) < min_per_class or len(true_scores) < min_per_class:
        return {"status": "insufficient",
                "false_labels": len(false_scores), "true_labels": len(true_scores)}

    false_scores.sort()
    true_scores.sort()
    # smallest s such that >= precision fraction of false scores are <= s
    idx_false = max(0, int(precision * len(false_scores) + 0.9999999) - 1)
    idx_true = max(0, len(true_scores) - int(precision * len(true_scores) + 0.9999999))
    lo = false_scores[idx_false]
    hi = true_scores[idx_true]
    if lo >= hi:
        return {"status": "overlap", "lo": lo, "hi": hi}

    undecided = sum(1 for s, _ in pairs if lo < s < hi)
    coverage = 1.0 - (undecided / len(pairs) if pairs else 0.0)
    return {"status": "ok", "lo": lo, "hi": hi, "coverage": coverage}


def calibrate(rows: list, sidecar: dict, *, precision: float = 0.9,
              min_per_class: int = 5) -> dict:
    """Compare heuristic labels against human sidecar labels.

    ``sidecar`` may be keyed by absolute video path (review.html export) or
    by basename (annotate_av_manifest.py --sidecar format).
    """
    def lookup(key: str):
        if key in sidecar:
            return sidecar[key]
        base = Path(key).name
        if base in sidecar:
            return sidecar[base]
        return None

    matched = [(row, entry) for row in rows
               if (entry := lookup(row.video_key)) is not None]
    matched_ids = {id(entry) for _, entry in matched}
    unmatched = len({id(v) for v in sidecar.values()} - matched_ids)

    fields: dict = {}
    for field in REVIEW_FIELDS:
        labeled = [(row, entry[field]) for row, entry in matched
                   if isinstance(entry.get(field), bool)]
        confusion = Counter(
            f"{row.label(field)}->{human}" for row, human in labeled)
        decided = [(row, human) for row, human in labeled
                   if row.label(field) is not None]
        accuracy = (sum(1 for row, human in decided
                        if row.label(field) == human) / len(decided)) if decided else None
        field_report: dict = {"confusion": dict(confusion),
                              "heuristic_accuracy": accuracy}
        score_key = SCORE_KEYS.get(field)
        if score_key and labeled:
            pairs = []
            for row, human in labeled:
                score = row.row.get("annotation", {}).get(field, {}).get("score")
                value = score.get(score_key) if isinstance(score, dict) else None
                if isinstance(value, (int, float)):
                    pairs.append((float(value), human))
            if pairs:
                field_report["suggestion"] = suggest_thresholds(
                    pairs, precision, min_per_class)
        fields[field] = field_report

    edited = sum(
        1 for row, entry in matched
        if isinstance(entry.get("audio_caption"), str)
        and entry["audio_caption"] != row.row.get("audio_caption"))

    thresholds: dict = {}
    bgm = fields["has_bgm"].get("suggestion") or {}
    if bgm.get("status") == "ok":
        thresholds["audio"] = {"music_lo": bgm["lo"], "music_hi": bgm["hi"]}
    subs = fields["burned_subtitles"].get("suggestion") or {}
    if subs.get("status") == "ok":
        thresholds["subtitles"] = {"lo": subs["lo"], "hi": subs["hi"]}

    return {
        "reviewed": len(matched),
        "unmatched_sidecar": unmatched,
        "fields": fields,
        "audio_caption_edited": edited,
        "thresholds": thresholds,
    }
