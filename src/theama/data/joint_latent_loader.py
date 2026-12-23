# SPDX-License-Identifier: Apache-2.0
"""Training-side joint latent loader: cache manifests -> JointAVTrainer batches.

The P1b data engine produces two caches *ahead* of training so the hot loop
never touches ffmpeg or the encoders:

  * AV latents (:mod:`theama.data.av_latent_cache`):
    ``sample{index:04d}_video.pt`` (1,C,F,H,W),
    ``sample{index:04d}_audio.pt`` (1,Ta,Da), manifest ``av_latents.jsonl``;
  * text embeddings (:mod:`theama.data.text_cache`):
    ``text_{sha256(caption)[:16]}.pt`` (L,Dt), manifest ``text_latents.jsonl``.

This module joins the two manifests on sample index and assembles the batch
dict that :meth:`theama.train.train_joint_av.JointAVTrainer.train_step`
consumes::

    video_tokens (B,C,F,H,W)  <- stacked video latents (leading 1 squeezed)
    audio_latent (B,Ta,Da)    <- stacked audio latents (leading 1 squeezed)
    video_cond   (B,L,Dt)     <- stacked umT5 text embeddings
    text_mask    (B,L) bool   <- True on real tokens (from seq_len; all True
                                 when the row predates seq_len recording)
    cond         (B,D)        <- only when a cond_pooler is supplied:
                                 cond_pooler(masked_mean_pool(audio text, mask))

Optional audio-branch text (docs/seedance-lessons.md P0-1): with
``audio_text_dir`` (a second text cache encoded with
``encode_texts.py --field audio``) the batch also carries::

    audio_cond_text (B,L,Dt)  <- umT5 embeddings of audio_caption (or caption)
    audio_text_mask (B,L)     <- True on real tokens

and the audio ``cond`` is pooled from those instead of ``video_cond``; the
video backbone keeps the main caption. Without it, batches are unchanged.

Join safety rules (fail-closed, mirroring the caches' own guards):

  * only rows that are successful in BOTH manifests are served — an encode
    failure on either side excludes the sample until the next encode run;
  * rows are model-filtered (defaults: each cache's own meta.json model), so
    latents from different encoder configs never mix in one batch;
  * the AV row's caption must equal the text row's caption — the AV drift
    guard intentionally ignores caption edits, so this cross-check is the
    loader-side backstop against pairing a video with the previous caption's
    embedding;
  * rows either cache planned as *skipped* (retry budget exhausted — the
    encoder never ran, so the row carries no latent keys) are dropped with
    explicit ``skipped_av_row`` / ``skipped_text_row`` reasons: never
    served, and never misreported as ``missing_keys``;
  * every served .pt is validated (ndim + finite) at dataset construction
    and re-checked for finiteness on every __getitem__ — NaN latents must
    never reach a loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from theama.data.av_latent_cache import MANIFEST_NAME as AV_MANIFEST_NAME
from theama.data.latent_cache import (
    is_valid_latent,
    load_reusable_rows,
    read_cache_meta,
)
from theama.data.text_cache import MANIFEST_NAME as TEXT_MANIFEST_NAME
from theama.data.joint_training_rights import JointRightsContext
from theama.data.training_rights import TrainingRightsError

__all__ = [
    "JointLatentCacheError",
    "JointLatentJoin",
    "load_joint_latent_records",
    "manifest_texts",
    "JointLatentDataset",
    "masked_mean_pool",
    "collate_joint_latent",
    "build_joint_latent_dataloader",
]


class JointLatentCacheError(RuntimeError):
    """A served cache entry is missing, corrupt, or non-finite."""


# ---- manifest join -----------------------------------------------------------


@dataclass
class JointLatentJoin:
    """Result of joining the AV and text manifests on sample index."""

    records: list[dict]
    dropped: dict[str, int] = field(default_factory=dict)
    av_model: str = ""
    text_model: str = ""

    def __len__(self) -> int:
        return len(self.records)


def _resolve_model(cache_dir: Path, model: str | None, which: str) -> str:
    if model:
        return model
    meta_model = read_cache_meta(cache_dir).get("model")
    if not meta_model:
        raise ValueError(
            f"pass {which}_model explicitly or run the {which} cache first "
            f"(no meta.json model in {cache_dir})"
        )
    return str(meta_model)


def manifest_texts(manifest_path: str | Path) -> dict[int, tuple[str, str]]:
    """``{index: (caption, audio_text)}`` in the order the encode scripts use.

    Indices match the caches only when the caches were encoded from this
    same manifest (the encode scripts enumerate ``load_manifest`` samples).
    """
    from theama.data.dataset import load_manifest

    report = load_manifest(manifest_path)
    return {i: (s.caption, s.audio_text) for i, s in enumerate(report.samples)}


def load_joint_latent_records(
    av_dir: str | Path,
    text_dir: str | Path,
    *,
    av_model: str | None = None,
    text_model: str | None = None,
    audio_text_dir: str | Path | None = None,
    audio_text_model: str | None = None,
    texts: dict[int, tuple[str, str]] | None = None,
) -> JointLatentJoin:
    """Join both cache manifests into per-sample latent records.

    ``av_model`` / ``text_model`` default to each cache's own meta.json model
    (the value the encoder run recorded); pass them explicitly to pin a
    specific encoder config. Only indices with a successful, model-matching
    row in both manifests — and agreeing captions — produce a record. Rows a
    cache planned as *skipped* (retry budget exhausted) are dropped with the
    explicit ``skipped_av_row`` / ``skipped_text_row`` reasons.

    ``audio_text_dir`` joins a third cache (audio-branch text). Pass
    ``texts`` (from :func:`manifest_texts`) to cross-check it: the AV row's
    caption must equal the manifest caption at that index
    (``manifest_caption_mismatch``) and the audio text row must equal the
    manifest's audio text (``audio_caption_mismatch``). The audio text cache
    is content-addressed but its rows only know their own text, so without
    ``texts`` a stale audio cache cannot be detected — the training CLI
    therefore requires ``--manifest`` alongside ``--audio-text-cache``.
    """
    av_dir, text_dir = Path(av_dir), Path(text_dir)
    av_model = _resolve_model(av_dir, av_model, "av")
    text_model = _resolve_model(text_dir, text_model, "text")
    av_rows = load_reusable_rows(av_dir / AV_MANIFEST_NAME, model=av_model)
    text_rows = load_reusable_rows(text_dir / TEXT_MANIFEST_NAME, model=text_model)
    audio_rows: dict[int, dict] | None = None
    if audio_text_dir is not None:
        audio_text_dir = Path(audio_text_dir)
        audio_text_model = _resolve_model(audio_text_dir, audio_text_model, "audio_text")
        audio_rows = load_reusable_rows(
            audio_text_dir / TEXT_MANIFEST_NAME, model=audio_text_model
        )

    join = JointLatentJoin(records=[], av_model=av_model, text_model=text_model)

    def _drop(reason: str) -> None:
        join.dropped[reason] = join.dropped.get(reason, 0) + 1

    for index in sorted(set(av_rows) | set(text_rows)):
        av_row = av_rows.get(index)
        text_row = text_rows.get(index)
        if av_row is None:
            _drop("missing_av_row")
            continue
        if text_row is None:
            _drop("missing_text_row")
            continue
        if av_row.get("skipped"):
            # Retry budget exhausted on the AV side: the encoder never ran,
            # so the row has no latent keys. Report the true cause.
            _drop("skipped_av_row")
            continue
        if text_row.get("skipped"):
            _drop("skipped_text_row")
            continue
        if av_row.get("caption") != text_row.get("caption"):
            _drop("caption_mismatch")
            continue
        keys = ("video_latent", "audio_latent")
        if any(not av_row.get(k) for k in keys) or not text_row.get("text_latent"):
            _drop("missing_keys")
            continue
        weight = av_row.get("weight")
        if weight is not None:
            # Stamped by theama.data.manifest_filter --down-weight; joined here
            # and applied per-row to the losses by the joint trainer.
            if (isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not 0.0 < float(weight) <= 1.0):
                _drop("bad_weight")
                continue
            weight = float(weight)
        audio_row = None
        if audio_rows is not None:
            audio_row = audio_rows.get(index)
            if audio_row is None:
                _drop("missing_audio_text_row")
                continue
            if audio_row.get("skipped"):
                _drop("skipped_audio_text_row")
                continue
            if not audio_row.get("text_latent"):
                _drop("missing_keys")
                continue
        if texts is not None:
            expected = texts.get(index)
            if expected is None or expected[0] != av_row.get("caption"):
                _drop("manifest_caption_mismatch")
                continue
            if audio_row is not None and audio_row.get("caption") != expected[1]:
                _drop("audio_caption_mismatch")
                continue
        record = {
            "index": index,
            "caption": av_row["caption"],
            "source": av_row.get("source", ""),
            "video_latent": av_row["video_latent"],
            "audio_latent": av_row["audio_latent"],
            "text_latent": text_row["text_latent"],
        }
        if weight is not None:
            record["weight"] = weight
        seq_len = text_row.get("seq_len")
        if isinstance(seq_len, int) and not isinstance(seq_len, bool):
            record["seq_len"] = seq_len
        if audio_row is not None:
            record["audio_text"] = audio_row["caption"]
            record["audio_text_latent"] = audio_row["text_latent"]
            audio_seq_len = audio_row.get("seq_len")
            if isinstance(audio_seq_len, int) and not isinstance(audio_seq_len, bool):
                record["audio_seq_len"] = audio_seq_len
        join.records.append(record)
    return join


# ---- dataset -----------------------------------------------------------------


def _load_finite(path: str | Path, *, index: int, kind: str) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise JointLatentCacheError(
            f"sample {index}: {kind} latent unreadable ({path}): {exc}"
        ) from exc
    if not torch.is_tensor(tensor) or not bool(torch.isfinite(tensor).all()):
        raise JointLatentCacheError(
            f"sample {index}: {kind} latent is not a finite tensor ({path})"
        )
    return tensor


class JointLatentDataset(Dataset):
    """Serves joined latent records as per-sample tensors for collation.

    With ``validate=True`` (default) every referenced .pt is checked up front
    (loadable, finite, expected ndim) and the first failures abort
    construction with a :class:`JointLatentCacheError` naming the offending
    indices — a multi-hour training launch must fail fast on a corrupt cache,
    not mid-epoch. Regardless of ``validate``, ``__getitem__`` re-checks
    finiteness on every load.
    """

    def __init__(self, records: JointLatentJoin | list[dict], *, validate: bool = True,
                 rights_context=None):
        if isinstance(records, JointLatentJoin):
            self.join = records
            records = records.records
        else:
            self.join = None
        if not records:
            raise ValueError(
                "joint latent join produced zero records — run encode_av_latents "
                "and encode_texts first, and check the model filters"
            )
        self.records = list(records)
        if rights_context is not None and type(rights_context) is not JointRightsContext:
            raise TrainingRightsError("trusted JointRightsContext required")
        # The verified/unverified mode and host context cannot change mid-dataset.
        self._bound_rights_context = rights_context
        self.rights_context = rights_context
        if validate and rights_context is not None:
            for idx in range(len(self.records)):
                self[idx]
        elif validate:
            bad: list[str] = []
            for record in self.records:
                index = record["index"]
                if not is_valid_latent(record["video_latent"], ndim=5):
                    bad.append(f"{index}:video")
                if not is_valid_latent(record["audio_latent"], ndim=3):
                    bad.append(f"{index}:audio")
                if not is_valid_latent(record["text_latent"], ndim=2):
                    bad.append(f"{index}:text")
                if "audio_text_latent" in record and not is_valid_latent(
                    record["audio_text_latent"], ndim=2
                ):
                    bad.append(f"{index}:audio_text")
            if bad:
                preview = ", ".join(bad[:5]) + (" ..." if len(bad) > 5 else "")
                raise JointLatentCacheError(
                    f"{len(bad)} cached latent(s) failed validation: {preview} — "
                    "re-run the encode scripts to repair them"
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        record = dict(self.records[idx])
        index = record["index"]
        context = self.rights_context
        if context is not self._bound_rights_context:
            raise TrainingRightsError("trusted JointRightsContext required: context changed after construction")
        if context is not None and type(context) is not JointRightsContext:
            raise TrainingRightsError("trusted JointRightsContext required")
        if context is not None:
            verified, evidence, digest = context.load(record)
            video, audio, text = (verified[k] for k in ("video_latent", "audio_latent", "text_latent"))
        else:
            video = _load_finite(record["video_latent"], index=index, kind="video")
            audio = _load_finite(record["audio_latent"], index=index, kind="audio")
            text = _load_finite(record["text_latent"], index=index, kind="text")
        if video.ndim != 5 or video.shape[0] != 1:
            raise JointLatentCacheError(
                f"sample {index}: video latent must be (1,C,F,H,W), got {tuple(video.shape)}"
            )
        if audio.ndim != 3 or audio.shape[0] != 1:
            raise JointLatentCacheError(
                f"sample {index}: audio latent must be (1,Ta,Da), got {tuple(audio.shape)}"
            )
        if text.ndim != 2:
            raise JointLatentCacheError(
                f"sample {index}: text latent must be (L,D), got {tuple(text.shape)}"
            )
        item = {
            "index": index,
            "caption": record["caption"],
            "source": record["source"],
            "video_latent": video[0],
            "audio_latent": audio[0],
            "text_latent": text,
            # Rows predating seq_len recording treat the full length as real.
            "seq_len": int(record.get("seq_len", text.shape[0])),
        }
        if "weight" in record:
            item["weight"] = float(record["weight"])
        if "audio_text_latent" in record:
            audio_text = (verified["audio_text_latent"] if context is not None
                          else _load_finite(record["audio_text_latent"], index=index, kind="audio_text"))
            if audio_text.ndim != 2:
                raise JointLatentCacheError(
                    f"sample {index}: audio text latent must be (L,D), "
                    f"got {tuple(audio_text.shape)}"
                )
            item["audio_text_latent"] = audio_text
            item["audio_seq_len"] = int(record.get("audio_seq_len", audio_text.shape[0]))
        if context is not None:
            item["training_evidence_id"] = evidence
            item["training_manifest_sha256"] = digest
        return item


# ---- collation ---------------------------------------------------------------


def masked_mean_pool(text_latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool (B,L,D) embeddings over real tokens only; mask is (B,L) bool.

    Padded positions contribute exactly zero, so pooled conditioning is
    invariant to the cache's padding length. Rows with seq_len 0 divide by
    one (clamp) and pool to zeros rather than NaN.
    """
    if text_latents.ndim != 3 or mask.ndim != 2:
        raise ValueError("expected text_latents (B,L,D) and mask (B,L)")
    weights = mask.to(dtype=text_latents.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp(min=1.0)
    return (text_latents * weights).sum(dim=1) / denom


def collate_joint_latent(
    samples: list[dict[str, object]],
    *,
    cond_pooler=None,
) -> dict[str, object]:
    """Stack dataset items into one JointAVTrainer batch.

    Per-sample shapes are exact by construction (fixed encode config), so a
    mismatch here is a bug and raises loudly — never pad silently. ``seq_len``
    is clamped to [0, L]. With ``cond_pooler`` (e.g. the training script's
    text->audio-dim projection) the batch gains ``cond``; without it the key
    is absent and ``train_step`` will name it in its missing-keys error.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")
    videos = [s["video_latent"] for s in samples]
    audios = [s["audio_latent"] for s in samples]
    texts = [s["text_latent"] for s in samples]
    first = (videos[0].shape, audios[0].shape, texts[0].shape)
    for i, (v, a, t) in enumerate(zip(videos, audios, texts)):
        if (v.shape, a.shape, t.shape) != first:
            raise ValueError(
                f"shape mismatch in batch item {i}: video {tuple(v.shape)} vs "
                f"{tuple(first[0])}, audio {tuple(a.shape)} vs {tuple(first[1])}, "
                f"text {tuple(t.shape)} vs {tuple(first[2])}"
            )
    seq_len = texts[0].shape[0]
    seq_lens = torch.tensor(
        [max(0, min(int(s["seq_len"]), seq_len)) for s in samples],
        dtype=torch.long,
    )
    mask = torch.arange(seq_len)[None, :] < seq_lens[:, None]
    video_cond = torch.stack(texts)
    batch: dict[str, object] = {
        "video_tokens": torch.stack(videos),
        "audio_latent": torch.stack(audios),
        "video_cond": video_cond,
        "text_mask": mask,
        "index": [s["index"] for s in samples],
        "caption": [s["caption"] for s in samples],
        "source": [s["source"] for s in samples],
    }
    has_rights = ["training_evidence_id" in s or "training_manifest_sha256" in s for s in samples]
    if any(has_rights):
        if not all("training_evidence_id" in s and "training_manifest_sha256" in s for s in samples):
            raise ValueError("batch mixes verified and unverified training inputs")
        batch["training_evidence_id"] = [s["training_evidence_id"] for s in samples]
        batch["training_manifest_sha256"] = [s["training_manifest_sha256"] for s in samples]
    weights = [s.get("weight", 1.0) for s in samples]
    if any(w != 1.0 for w in weights):
        # Down-weighted rows (manifest_filter --down-weight): present only when
        # at least one row is stamped, so unweighted batches keep the exact
        # pre-weighting batch contract.
        batch["weight"] = torch.tensor(weights, dtype=torch.float32)
    has_audio_text = ["audio_text_latent" in s for s in samples]
    if any(has_audio_text):
        if not all(has_audio_text):
            raise ValueError("batch mixes samples with and without audio_text_latent")
        audio_texts = [s["audio_text_latent"] for s in samples]
        for i, a in enumerate(audio_texts):
            if a.shape != audio_texts[0].shape:
                raise ValueError(
                    f"audio text shape mismatch in batch item {i}: "
                    f"{tuple(a.shape)} vs {tuple(audio_texts[0].shape)}"
                )
        a_len = audio_texts[0].shape[0]
        a_lens = torch.tensor(
            [max(0, min(int(s["audio_seq_len"]), a_len)) for s in samples],
            dtype=torch.long,
        )
        batch["audio_cond_text"] = torch.stack(audio_texts)
        batch["audio_text_mask"] = torch.arange(a_len)[None, :] < a_lens[:, None]
    if cond_pooler is not None:
        if "audio_cond_text" in batch:
            pooled = masked_mean_pool(batch["audio_cond_text"], batch["audio_text_mask"])
        else:
            pooled = masked_mean_pool(video_cond, mask)
        batch["cond"] = cond_pooler(pooled)
    return batch


def build_joint_latent_dataloader(
    records: JointLatentJoin | list[dict] | JointLatentDataset,
    *,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = True,
    cond_pooler=None,
    validate: bool = True,
) -> DataLoader:
    """One-call DataLoader over the joined latent caches.

    ``drop_last`` defaults to True: fixed-shape collation means a ragged
    final batch is only a wasted partial step. Keep ``num_workers=0`` unless
    the cache lives on fast local storage — latent loads are the bottleneck,
    not decode.
    """
    dataset = (
        records
        if isinstance(records, JointLatentDataset)
        else JointLatentDataset(records, validate=validate)
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=partial(collate_joint_latent, cond_pooler=cond_pooler),
        drop_last=drop_last,
    )
