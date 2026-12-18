"""Persist features for flagged photos so user decisions become training signal.

Scan suggests deletions; the user later rescues or deletes those photos in
Review / the "To Delete" album. Before this store existed, that feedback was
unusable at Train time:

  * deleted photos leave the Photos library, so Train could not resolve them;
  * rescued photos are already favorited, so they added nothing new.

Features are cheap (768 floats), so Scan now saves one per flagged photo,
keyed by backbone+preprocess. Train reads them back: confirmed deletions become
hard negatives (same population the scanner ranks), rescues stay positives.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from photo_scanner.paths import CACHE_DIR, CONFIG_PATH

FLAGGED_FEATURES_FILE = CACHE_DIR / "flagged_features.pkl"

CAPTION_MIN_EXAMPLES = 20
CAPTION_SMOOTHING = 5.0
CAPTION_SHIFT_PER_LOG_ODDS = 0.1
CAPTION_MAX_SHIFT = 0.2
MIN_RESCUE_KEEP_RATE = 0.8

# uuid -> record dict
FlaggedRecord = dict
# store_key -> uuid -> record
FlaggedStore = dict


def store_key(backbone: str, preprocess: str) -> str:
    """Namespace records by backbone+preprocess so stale features are ignored."""
    return f"{backbone}|{preprocess}"


def load_flagged_features() -> FlaggedStore:
    """Load the flagged-features store. Corrupt/absent file -> empty store."""
    if not FLAGGED_FEATURES_FILE.exists():
        return {}
    try:
        with open(FLAGGED_FEATURES_FILE, "rb") as f:
            data = pickle.load(f)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _write_store(store: FlaggedStore) -> None:
    tmp = FLAGGED_FEATURES_FILE.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(store, f)
    tmp.replace(FLAGGED_FEATURES_FILE)


def record_flagged_batch(
    entries: Iterable[tuple[str, np.ndarray, float]],
    backbone: str,
    preprocess: str,
    window: Optional[int] = None,
    captions: Optional[dict[str, str]] = None,
) -> int:
    """Append flagged-photo features for the current backbone.

    entries: (uuid, feature_vector, score). Newest write per uuid wins.
    window: review window the photo was shown in, kept for dataset building.
    captions: uuid -> caption text; stale captions carry forward on rewrite.
    Returns the number of records stored.
    """
    entries = list(entries)
    if not entries:
        return 0
    store = load_flagged_features()
    slot = store.setdefault(store_key(backbone, preprocess), {})
    now = datetime.now(timezone.utc).isoformat()
    stored = 0
    for uuid, feature, score in entries:
        if not uuid:
            continue
        existing = slot.get(uuid)
        if existing is not None and str(existing.get("when", "")) >= now:
            continue
        record = {
            "feature": np.asarray(feature, dtype=np.float32),
            "score": float(score),
            "when": now,
        }
        caption = None
        if captions:
            raw = captions.get(uuid)
            if raw is not None:
                trimmed = str(raw).strip()
                if trimmed:
                    caption = trimmed
        if caption is None and existing is not None and "caption" in existing:
            caption = existing["caption"]
        if caption is not None:
            record["caption"] = caption
        if window is not None:
            record["window"] = int(window)
        slot[uuid] = record
        stored += 1
    _write_store(store)
    return stored


def embedding_backbone() -> str:
    """Backbone tag the saved preference model uses, else the default."""
    from photo_scanner.feature_extractor import DEFAULT_BACKBONE, saved_backbone_from_model

    return saved_backbone_from_model() or DEFAULT_BACKBONE


def record_photo_features(
    sources: dict[str, Path],
    scores: dict[str, float],
    *,
    window: int | None,
    batch_size: int = 32,
    captions: dict[str, str] | None = None,
    backbone: str | None = None,
) -> tuple[int, int]:
    """Embed photos and store a vector per UUID for later training.

    sources maps UUID -> readable image path. Used by the phone exporter and by
    review_gui commit to keep a vector for photos that may be deleted later.
    Returns (stored, embedded), where embedded counts distinct UUIDs that
    produced a vector.
    """
    from photo_scanner.feature_extractor import FeatureExtractor
    from photo_scanner.thumbs import EMBED_PREPROCESS

    uuid_by_path = {str(path): uuid for uuid, path in sources.items()}
    if not uuid_by_path:
        return 0, 0
    backbone = backbone or embedding_backbone()
    extractor = FeatureExtractor(model_name=backbone)
    features = extractor.extract_batch(list(uuid_by_path), batch_size=batch_size)
    entries = [
        (uuid_by_path[path], feature, scores.get(uuid_by_path[path], 0.0))
        for path, feature in features.items()
        if path in uuid_by_path
    ]
    stored = record_flagged_batch(
        entries, backbone, EMBED_PREPROCESS, window=window, captions=captions
    )
    embedded = len({uuid for uuid, _, _ in entries})
    return stored, embedded


def flagged_for_backbone(backbone: str, preprocess: str) -> dict[str, FlaggedRecord]:
    """Records usable with the given backbone/preprocess (others ignored)."""
    return load_flagged_features().get(store_key(backbone, preprocess), {})


@lru_cache(maxsize=1)
def _caption_rules(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Read optional local tag mappings once per scan or training run."""
    if not path.exists():
        return {}, {}
    config = json.loads(path.read_text(encoding="utf-8"))
    prefixes = config.get("caption_prefixes", {})
    aliases = config.get("caption_aliases", {})
    for rules in (prefixes, aliases):
        if not isinstance(rules, dict) or not all(
            key.strip() and isinstance(value, str) and value.strip()
            for key, value in rules.items()
        ):
            raise ValueError(f"{path}: caption rules must map nonempty strings to tags")
    return prefixes, aliases


def caption_tags(caption: Optional[str]) -> list[str]:
    """Split a caption on ';' into unique, lowercased, whitespace-collapsed tags.

    Local aliases and first-word prefixes share one learned offset per tag.
    """
    if not caption:
        return []
    prefixes, aliases = _caption_rules(CONFIG_PATH)
    tags: list[str] = []
    seen: set[str] = set()
    for part in str(caption).split(";"):
        tag = " ".join(part.lower().split())
        if not tag:
            continue
        if tag in aliases:
            tag = aliases[tag]
        elif prefixes and (word := re.match(r"\w+", tag)):
            tag = prefixes.get(word[0], tag)
        if tag in seen:
            continue
        seen.add(tag)
        tags.append(tag)
    return tags


def learn_caption_offsets(
    records: dict[str, FlaggedRecord],
    kept_uuids: Iterable[str],
    deleted_uuids: Iterable[str],
) -> dict[str, float]:
    """Learn per-caption-tag threshold offsets from labeled flagged records.

    Positive offset means the tag was deleted more than the baseline (raise
    the threshold); negative means it was rescued more than the baseline.
    """
    from learn_from_feedback import normalize_uuid

    kept = {normalize_uuid(uuid) for uuid in kept_uuids}
    deleted = {normalize_uuid(uuid) for uuid in deleted_uuids}
    kept.discard("")
    deleted.discard("")
    tag_kept: dict[str, int] = {}
    tag_deleted: dict[str, int] = {}
    total_kept = 0
    total_deleted = 0
    for raw_uuid, record in records.items():
        uuid = normalize_uuid(raw_uuid)
        if not uuid:
            continue
        caption = record.get("caption") if isinstance(record, dict) else None
        if not caption:
            continue
        if uuid in kept:
            bucket = tag_kept
            total_kept += 1
        elif uuid in deleted:
            bucket = tag_deleted
            total_deleted += 1
        else:
            continue
        for tag in caption_tags(caption):
            bucket[tag] = bucket.get(tag, 0) + 1
    if total_kept + total_deleted == 0:
        return {}
    base_p = (total_deleted + CAPTION_SMOOTHING) / (
        total_kept + total_deleted + 2 * CAPTION_SMOOTHING
    )
    base_logit = math.log(base_p / (1 - base_p))
    offsets: dict[str, float] = {}
    for tag in set(tag_kept) | set(tag_deleted):
        tag_k = tag_kept.get(tag, 0)
        tag_d = tag_deleted.get(tag, 0)
        if tag_k + tag_d < CAPTION_MIN_EXAMPLES:
            continue
        tag_p = (tag_d + CAPTION_SMOOTHING * base_p) / (
            tag_k + tag_d + CAPTION_SMOOTHING
        )
        tag_logit = math.log(tag_p / (1 - tag_p))
        offset = CAPTION_SHIFT_PER_LOG_ODDS * (tag_logit - base_logit)
        offsets[tag] = max(-CAPTION_MAX_SHIFT, min(CAPTION_MAX_SHIFT, offset))
    return offsets


def caption_threshold_delta(caption: Optional[str], offsets: dict[str, float]) -> float:
    """Sum learned offsets for a caption's tags, clamped to the max shift."""
    if not caption or not offsets:
        return 0.0
    delta = sum(offsets.get(tag, 0.0) for tag in caption_tags(caption))
    return max(-CAPTION_MAX_SHIFT, min(CAPTION_MAX_SHIFT, delta))


def effective_threshold(
    threshold: float,
    caption: Optional[str],
    offsets: dict[str, float],
) -> float:
    """Apply a caption's learned threshold delta to the base threshold."""
    value = float(threshold) + caption_threshold_delta(caption, offsets)
    return min(1.0, max(0.0, value))


def calibrate_threshold(
    keep_scores: Iterable[float],
    delete_scores: Iterable[float],
) -> Optional[float]:
    """Pick the flag threshold that catches the most deletions while keeping rescues.

    Flag rule: score < t. `keep_scores` are photos the user rescued (must NOT
    be flagged), `delete_scores` are photos the user actually deleted (should
    be flagged). At least MIN_RESCUE_KEEP_RATE of rescues must stay unflagged;
    within that floor, maximize deletion recall, breaking ties by considering
    fewer rescues (lower threshold). Returns None when either side is empty.
    """
    keep = np.asarray(list(keep_scores), dtype=float)
    dele = np.asarray(list(delete_scores), dtype=float)
    keep = keep[np.isfinite(keep)]
    dele = dele[np.isfinite(dele)]
    if keep.size == 0 or dele.size == 0:
        return None

    values = np.unique(np.concatenate([keep, dele]))
    candidates = np.concatenate([[values[0] - 1e-6], (values[:-1] + values[1:]) / 2.0, [values[-1]]])
    best: tuple[float, float] | None = None
    best_t: float | None = None
    for t in candidates:
        tp = int(np.sum(dele < t))
        fp = int(np.sum(keep < t))
        keep_rate = 1.0 - fp / keep.size
        if keep_rate + 1e-12 < MIN_RESCUE_KEEP_RATE:
            continue
        recall = tp / dele.size
        score = (recall, keep_rate)
        if best is None or score > best:
            best = score
            best_t = float(t)
    if best_t is None:
        # Floor unattainable only when all rescues are pinned below every
        # candidate; keep everything rather than flagging them all.
        return float(values[0] - 1e-6)
    return best_t
