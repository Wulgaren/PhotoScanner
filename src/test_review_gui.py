"""Unit tests for review GUI skip helpers and the local review server."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import review_gui
from export_review_site import photos_by_series
from photo_scanner import feedback_features
from photo_scanner.thumbs import EMBED_PREPROCESS
from review_gui import (
    LocalReview,
    build_skip_keys,
    caption_matches,
    embed_missing,
    inject_local_script,
    parse_skip_terms,
    phone_reviewed_through,
    score_below_threshold,
)


def dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def photo(uuid: str, date: str, score: float, series_id: int = 0) -> dict:
    return {
        "uuid": uuid,
        "path": f"/library/{uuid}.jpg",
        "date": date,
        "score": score,
        "series_id": series_id,
    }


def test_parse_skip_terms_splits_lowercases_and_collapses():
    assert parse_skip_terms("Coast, city  park,,g(y)") == [
        "coast",
        "city park",
        "g(y)",
    ]
    assert parse_skip_terms("") == []


def test_caption_matches_terms_against_semicolon_tags():
    terms = parse_skip_terms("coast, ar, lake view, g(y), blue sky, pine wood path")
    assert caption_matches("coast north", terms)
    assert caption_matches("coast", terms)
    assert caption_matches("desert dunes; coast south", terms)
    assert caption_matches("ar", terms)
    assert not caption_matches("old car", terms)
    assert not caption_matches("vintage car", terms)
    assert caption_matches("lake view", terms)
    assert not caption_matches("view point", terms)
    assert not caption_matches("lake sunset", terms)
    assert caption_matches("g(y) square", terms)
    assert caption_matches("Blue Sky  Clouds", terms)
    assert not caption_matches("pine wood trees", terms)
    assert not caption_matches("", terms)


def test_build_skip_keys_groups_each_reason():
    photos = [
        photo("A", "2024-01-01T00:00:00+00:00", 0.2),
        photo("B", "2024-02-01T00:00:00+00:00", 0.2),
        photo("C", "2024-03-01T00:00:00+00:00", 0.2),
        {"uuid": "D", "path": "/library/D.jpg", "score": 0.2, "series_id": 0},
    ]
    keys = build_skip_keys(
        photos,
        terms=parse_skip_terms("coast"),
        captions={"A": "coast north"},
        decided_uuids={"B"},
        reviewed_through=dt("2024-01-15T00:00:00+00:00"),
    )
    assert keys["caption"] == {"u:A"}
    assert keys["decided"] == {"u:B"}
    assert keys["phone"] == {"u:A"}


def test_build_skip_keys_skips_no_phone_without_reviewed_through():
    photos = [photo("A", "2024-01-01T00:00:00+00:00", 0.2)]
    keys = build_skip_keys(
        photos, terms=[], captions={}, decided_uuids=set(), reviewed_through=None
    )
    assert keys == {"caption": set(), "decided": set(), "phone": set()}


def test_phone_reviewed_through_reads_window_end(tmp_path):
    assert phone_reviewed_through(tmp_path) is None
    (tmp_path / "data.json").write_text(
        json.dumps({"window": {"end": "2024-01-05T00:00:00+00:00"}})
    )
    assert phone_reviewed_through(tmp_path) == dt("2024-01-05T00:00:00+00:00")


def test_phone_reviewed_through_fails_loud_without_window_end(tmp_path):
    (tmp_path / "data.json").write_text(json.dumps({"photos": []}))
    with pytest.raises(ValueError):
        phone_reviewed_through(tmp_path)


def test_phone_cutoff_excludes_first_photo_of_next_window():
    # The phone exporter sets window.end to the first photo of the next window.
    photos = [
        photo("A", "2024-01-14T23:59:59+00:00", 0.2),
        photo("B", "2024-01-15T00:00:00+00:00", 0.2),
    ]
    keys = build_skip_keys(
        photos,
        terms=[],
        captions={},
        decided_uuids=set(),
        reviewed_through=dt("2024-01-15T00:00:00+00:00"),
    )
    assert keys["phone"] == {"u:A"}


def test_score_below_threshold_applies_caption_offsets():
    captions = {"A": "coast north", "B": "city park"}

    # Negative offset lowers the effective threshold: mid-score is no longer below.
    assert (
        score_below_threshold(
            photo("A", "2024-01-01T00:00:00+00:00", 0.4),
            0.5,
            captions,
            {"coast north": -0.15},
        )
        is False
    )
    # Positive offset raises it: just above base is now below.
    assert (
        score_below_threshold(
            photo("B", "2024-01-01T00:00:00+00:00", 0.55),
            0.5,
            captions,
            {"city park": 0.18},
        )
        is True
    )
    # None score never counts as below.
    assert score_below_threshold(
        {"uuid": "A", "score": None}, 0.5, captions, {"coast north": 0.2}
    ) is False
    # No caption or unknown caption keeps the base threshold.
    assert (
        score_below_threshold(
            photo("C", "2024-01-01T00:00:00+00:00", 0.4),
            0.5,
            captions,
            {"coast north": -0.15},
        )
        is True
    )
    assert (
        score_below_threshold(
            photo("Z", "2024-01-01T00:00:00+00:00", 0.6),
            0.5,
            captions,
            {"coast north": 0.2},
        )
        is False
    )


def test_data_premark_applies_caption_offset():
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.35, series_id=1)
    sibling = photo("S", "2024-01-01T00:00:00+00:00", 0.9, series_id=1)
    review = LocalReview(
        [a],
        photos_by_series([a, sibling]),
        threshold=0.5,
        page_size=10,
        captions={"A": "coast north"},
        caption_offsets={"coast north": -0.15},
        results_path=Path("r.json"),
        scan_date="x",
    )
    data = review.data()
    assert data["photos"][0]["default_delete"] is False


def test_data_builds_window_and_premarks():
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    b = photo("B", "2024-01-02T00:00:00+00:00", 0.45, series_id=2)
    c = photo("C", "2024-01-03T00:00:00+00:00", 0.3, series_id=3)
    sibling_a = photo("SA", "2024-01-01T00:00:00+00:00", 0.9, series_id=1)
    sibling_b = photo("SB", "2024-01-02T00:00:00+00:00", 0.9, series_id=2)
    sibling_c = photo("SC", "2024-01-03T00:00:00+00:00", 0.9, series_id=3)
    series = photos_by_series([a, b, c, sibling_a, sibling_b, sibling_c])

    review = LocalReview(
        [a, b, c],
        series,
        threshold=0.5,
        page_size=2,
        captions={},
        results_path=Path("scan_results_1.json"),
        scan_date="2024-01-01",
    )
    data = review.data()

    assert [item["id"] for item in data["photos"]] == ["A", "B"]
    assert data["photos"][0]["thumb"] == "thumbs/A.jpg"
    assert data["photos"][0]["default_delete"] is True
    assert data["photos"][1]["default_delete"] is False
    assert data["window"]["total"] == 2
    assert data["count"] == 2
    assert data["results_file"] == "scan_results_1.json"


def test_data_does_not_premark_sole_shot():
    sole = photo("S", "2024-01-01T00:00:00+00:00", 0.1, series_id=9)
    review = LocalReview(
        [sole],
        photos_by_series([sole]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )
    data = review.data()
    assert data["photos"][0]["default_delete"] is False


def test_data_window_label_none_when_last_photo_undated():
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    b = photo("B", "2024-01-02T00:00:00+00:00", 0.2, series_id=2)
    b["date"] = None
    review = LocalReview(
        [a, b],
        photos_by_series([a, b]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )
    data = review.data()
    assert data["window"]["label"] is None
    assert [item["id"] for item in data["photos"]] == ["A", "B"]


def test_save_happy_path(monkeypatch):
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    b = photo("B", "2024-01-02T00:00:00+00:00", 0.2, series_id=2)
    c = photo("C", "2024-01-03T00:00:00+00:00", 0.2, series_id=3)
    review = LocalReview(
        [a, b, c],
        photos_by_series([a, b, c]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )

    album_calls: list[tuple] = []
    recorded_calls: list[tuple] = []
    kept_calls: list[list] = []
    monkeypatch.setattr(
        review_gui,
        "add_photos_to_album",
        lambda uuids, album: album_calls.append((uuids, album)) or True,
    )
    monkeypatch.setattr(
        review_gui,
        "record_added_photos",
        lambda uuids, path: recorded_calls.append((uuids, path)),
    )
    monkeypatch.setattr(
        review_gui,
        "record_review_kept",
        lambda uuids: kept_calls.append(uuids) or 0,
    )
    monkeypatch.setattr(review_gui, "embed_missing", lambda photos, captions=None: None)

    result = review.save(review.fingerprint(), ["A", "B"], ["A"])

    assert result["ok"] is True
    assert result["deleted"] == 1
    assert result["kept"] == 1
    assert result["remaining"] == 1
    assert album_calls == [(["A"], "To Delete")]
    assert kept_calls == [["B"]]
    assert recorded_calls == [(["A"], "r.json")]
    assert review.window_photos()[0]["uuid"] == "C"


def test_save_rejects_id_outside_window_and_calls_nothing(monkeypatch):
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    review = LocalReview(
        [a],
        photos_by_series([a]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )

    calls: list[tuple] = []
    monkeypatch.setattr(
        review_gui, "add_photos_to_album", lambda *args: calls.append(args) or True
    )
    monkeypatch.setattr(
        review_gui, "record_added_photos", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(
        review_gui, "record_review_kept", lambda *args: calls.append(args) or 0
    )
    monkeypatch.setattr(review_gui, "embed_missing", lambda *args: calls.append(args))

    result = review.save(review.fingerprint(), ["A", "Z"], [])

    assert result["ok"] is False
    assert calls == []
    assert review.window_photos()[0]["uuid"] == "A"


def test_save_album_failure_leaves_queue_unchanged(monkeypatch):
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    b = photo("B", "2024-01-02T00:00:00+00:00", 0.2, series_id=2)
    review = LocalReview(
        [a, b],
        photos_by_series([a, b]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )

    monkeypatch.setattr(review_gui, "add_photos_to_album", lambda uuids, album: False)
    monkeypatch.setattr(review_gui, "record_added_photos", lambda *args: None)
    monkeypatch.setattr(review_gui, "record_review_kept", lambda uuids: 0)
    monkeypatch.setattr(review_gui, "embed_missing", lambda photos, captions=None: None)

    result = review.save(review.fingerprint(), ["A"], ["A"])

    assert result == {"ok": False, "error": "Could not add photos to To Delete"}
    assert [p["uuid"] for p in review.window_photos()] == ["A", "B"]


def test_embed_missing_embeds_only_missing_uuids(tmp_path, monkeypatch):
    store_path = tmp_path / "flagged_features.pkl"
    monkeypatch.setattr(feedback_features, "FLAGGED_FEATURES_FILE", store_path)
    monkeypatch.setattr(review_gui, "embedding_backbone", lambda: "test-bb")
    feedback_features.record_flagged_batch(
        [("A", np.zeros(4, dtype=np.float32), 0.2)],
        "test-bb",
        EMBED_PREPROCESS,
    )
    store_key = feedback_features.store_key("test-bb", EMBED_PREPROCESS)
    before = feedback_features.load_flagged_features()[store_key]["A"]

    image = tmp_path / "img.jpg"
    image.write_bytes(b"x")
    monkeypatch.setattr(
        review_gui, "resolve_readable_image", lambda path, uuid=None: image
    )

    calls: list[tuple] = []

    def fake_record(sources, scores, *, window, batch_size=32, captions=None):
        calls.append((sources, scores, window, captions))
        return len(sources), len(sources)

    monkeypatch.setattr(review_gui, "record_photo_features", fake_record)

    embed_missing(
        [
            photo("A", "2024-01-01T00:00:00+00:00", 0.2),
            photo("B", "2024-01-02T00:00:00+00:00", 0.3),
        ],
        captions={"B": "coast north"},
    )

    assert len(calls) == 1
    sources, scores, window, captions = calls[0]
    assert set(sources) == {"B"}
    assert window is None
    assert captions == {"B": "coast north"}

    after = feedback_features.load_flagged_features()[store_key]["A"]
    assert after["when"] == before["when"]
    np.testing.assert_array_equal(after["feature"], before["feature"])


def test_inject_local_script_orders_local_before_app():
    out = inject_local_script('<script src="app.js"></script>', "abc123")

    assert 'window.PHOTOSCANNER_LOCAL = {"fingerprint": "abc123"};' in out
    assert out.index("PHOTOSCANNER_LOCAL") < out.index('src="app.js"')
    assert out.index('src="local.js"') < out.index('src="app.js"')


def test_inject_local_script_requires_app_tag():
    with pytest.raises(ValueError):
        inject_local_script("<html><body></body></html>", "abc123")


def test_save_rejects_a_stale_window_fingerprint(monkeypatch):
    a = photo("A", "2024-01-01T00:00:00+00:00", 0.2, series_id=1)
    review = LocalReview(
        [a],
        photos_by_series([a]),
        threshold=0.5,
        page_size=10,
        captions={},
        results_path=Path("r.json"),
        scan_date="x",
    )
    calls: list[tuple] = []
    monkeypatch.setattr(review_gui, "embed_missing", lambda *args: calls.append(args))

    result = review.save("old-window", ["A"], [])

    assert result["ok"] is False
    assert "reload" in result["error"]
    assert calls == []
