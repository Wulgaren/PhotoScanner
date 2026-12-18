"""Unit tests for chronological phone-review window helpers (no torch)."""

from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np
import pytest

from export_review_site import (
    build_item,
    capture_features,
    format_window_label,
    is_video_path,
    load_captions,
    load_hidden_uuids,
    load_video_uuids,
    plan_window,
    resolve_window,
    should_premark,
)
from learn_from_feedback import parse_uuid_text


def dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def photo(uuid: str, date: str, score: float) -> dict:
    return {
        "uuid": uuid,
        "path": f"/library/{uuid}.jpg",
        "date": date,
        "score": score,
        "series_id": 0,
    }


def test_plan_window_starts_after_previous_end_and_takes_size():
    photos = [
        photo("A", "2024-01-01T00:00:00+00:00", 0.9),
        photo("B", "2024-01-02T00:00:00+00:00", 0.9),
        photo("C", "2024-01-03T00:00:00+00:00", 0.9),
        photo("D", "2024-01-04T00:00:00+00:00", 0.9),
        photo("E", "2024-01-05T00:00:00+00:00", 0.9),
    ]
    plan = plan_window(
        photos,
        index=3,
        size=2,
        start=dt("2024-01-03T00:00:00+00:00"),
    )
    assert [p["uuid"] for p in plan["photos"]] == ["C", "D"]
    assert plan["window"]["total"] == 4
    assert plan["window"]["label"] == "Jan 3 – Jan 4, 2024"
    assert plan["window"]["end"] == "2024-01-05T00:00:00+00:00"


def test_plan_window_resumes_after_cursor_on_identical_timestamps():
    when = "2024-01-01T00:00:00+00:00"
    photos = [
        photo("A", when, 0.9),
        photo("B", when, 0.8),
        photo("C", when, 0.7),
        photo("D", when, 0.6),
    ]
    plan = plan_window(
        photos,
        index=4,
        size=2,
        start=dt(when),
        after_uuid="d",
    )
    assert [p["uuid"] for p in plan["photos"]] == ["C", "B"]
    assert plan["window"]["cursor"] == "B"


def test_should_premark_uses_plain_threshold_even_for_best_shots():
    assert should_premark(0.499, 0.5) is True
    assert should_premark(0.5, 0.5) is False
    assert should_premark(None, 0.5) is False


def test_format_window_label_same_and_cross_year():
    assert (
        format_window_label(
            dt("2023-11-18T00:00:00+00:00"), dt("2023-12-18T00:00:00+00:00")
        )
        == "Nov 18 – Dec 17, 2023"
    )
    assert (
        format_window_label(
            dt("2023-12-18T00:00:00+00:00"), dt("2024-01-18T00:00:00+00:00")
        )
        == "Dec 18, 2023 – Jan 17, 2024"
    )


def test_resolve_window_starts_at_one_then_advances():
    assert resolve_window(
        None, requested_index=None, next_window=False, size=1000
    ) == (1, 1000)

    existing = {"index": 2, "size": 1000}
    with pytest.raises(ValueError):
        resolve_window(
            existing, requested_index=None, next_window=False, size=1000
        )
    assert resolve_window(
        existing, requested_index=None, next_window=True, size=1000
    ) == (3, 1000)
    assert resolve_window(
        {"index": 2}, requested_index=None, next_window=True, size=1000
    ) == (3, 1000)
    assert resolve_window(
        existing, requested_index=4, next_window=False, size=500
    ) == (4, 500)


def test_video_paths_are_rejected():
    assert is_video_path("/library/A.MOV")
    assert is_video_path("/library/B.mp4")
    assert not is_video_path("/library/B.HEIC")
    assert not is_video_path(None)


def test_load_video_uuids_reads_photos_media_kind(tmp_path):
    lib = tmp_path / "Photos Library.photoslibrary"
    db_dir = lib / "database"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "Photos.sqlite")
    conn.execute("CREATE TABLE ZASSET (ZUUID TEXT, ZKIND INTEGER)")
    conn.executemany(
        "INSERT INTO ZASSET VALUES (?, ?)",
        [("video-1", 1), ("photo-1", 0), ("video-2", 1)],
    )
    conn.commit()
    conn.close()
    assert load_video_uuids(lib) == {"VIDEO-1", "VIDEO-2"}


def test_load_hidden_uuids_reads_photos_hidden_flag(tmp_path):
    lib = tmp_path / "Photos Library.photoslibrary"
    db_dir = lib / "database"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "Photos.sqlite")
    conn.execute("CREATE TABLE ZASSET (ZUUID TEXT, ZHIDDEN INTEGER)")
    conn.executemany(
        "INSERT INTO ZASSET VALUES (?, ?)",
        [("hidden-1", 1), ("photo-1", 0), ("hidden-2", 1), ("photo-2", None)],
    )
    conn.commit()
    conn.close()
    assert load_hidden_uuids(lib) == {"HIDDEN-1", "HIDDEN-2"}


def test_load_captions_reads_non_empty_photos_descriptions(tmp_path):
    lib = tmp_path / "Photos Library.photoslibrary"
    db_dir = lib / "database"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "Photos.sqlite")
    conn.execute("CREATE TABLE ZASSET (Z_PK INTEGER, ZUUID TEXT, ZADDITIONALATTRIBUTES INTEGER)")
    conn.execute(
        "CREATE TABLE ZADDITIONALASSETATTRIBUTES (Z_PK INTEGER, ZASSETDESCRIPTION INTEGER)"
    )
    conn.execute("CREATE TABLE ZASSETDESCRIPTION (Z_PK INTEGER, ZLONGDESCRIPTION TEXT)")
    conn.executemany(
        "INSERT INTO ZASSET VALUES (?, ?, ?)",
        [(1, "aaaa-1", 10), (2, "bbbb-2", 20), (3, "cccc-3", 30)],
    )
    conn.executemany(
        "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (?, ?)",
        [(10, 100), (20, 200), (30, 300)],
    )
    conn.executemany(
        "INSERT INTO ZASSETDESCRIPTION VALUES (?, ?)",
        [(100, "  coast north  "), (200, "   "), (300, None)],
    )
    conn.commit()
    conn.close()

    assert load_captions(lib) == {"AAAA-1": "coast north"}


def test_build_item_includes_caption_only_when_present(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "export_review_site.ensure_site_thumb", lambda photo, dest: True
    )
    photo = {
        "uuid": "aaaa-1/L0/001",
        "date": "2023-11-18T08:23:18+01:00",
        "score": 0.2,
        "series_id": 0,
    }
    item = build_item(photo, {}, 0.5, tmp_path, {"AAAA-1": "coast north"})
    assert item is not None
    assert item["caption"] == "coast north"

    bare = build_item(photo, {}, 0.5, tmp_path, {})
    assert bare is not None
    assert "caption" not in bare


def test_build_item_applies_caption_threshold_offset(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "export_review_site.ensure_site_thumb", lambda photo, dest: True
    )
    photo = {
        "uuid": "aaaa-1/L0/001",
        "date": "2023-11-18T08:23:18+01:00",
        "score": 0.4,
        "series_id": 0,
    }
    captions = {"AAAA-1": "coast north"}
    item = build_item(
        photo,
        {},
        0.5,
        tmp_path,
        captions,
        caption_offsets={"coast north": -0.15},
    )
    assert item is not None
    assert item["default_delete"] is False
    plain = build_item(photo, {}, 0.5, tmp_path, captions)
    assert plain is not None
    assert plain["default_delete"] is True

    photo = dict(photo, score=0.55)
    captions = {"AAAA-1": "city park"}
    item = build_item(
        photo,
        {},
        0.5,
        tmp_path,
        captions,
        caption_offsets={"city park": 0.18},
    )
    assert item is not None
    assert item["default_delete"] is True


def test_capture_features_forwards_captions(tmp_path, monkeypatch):
    import export_review_site as site
    from photo_scanner import feedback_features

    image = tmp_path / "img.jpg"
    image.write_bytes(b"x")
    monkeypatch.setattr(
        site, "resolve_readable_image", lambda path, uuid=None: image
    )
    calls = []

    def fake_record(sources, scores, *, window, batch_size=32, captions=None):
        calls.append((sources, scores, window, captions))
        return len(sources), len(sources)

    monkeypatch.setattr(feedback_features, "record_photo_features", fake_record)

    stored, missing = capture_features(
        [photo("A", "2024-01-01T00:00:00+00:00", 0.4)],
        3,
        tmp_path,
        captions={"A": "coast north"},
    )
    assert (stored, missing) == (1, 0)
    assert len(calls) == 1
    sources, scores, window, captions = calls[0]
    assert set(sources) == {"A"}
    assert window == 3
    assert captions == {"A": "coast north"}


def test_rescore_photos_updates_scores_in_place(monkeypatch, tmp_path):
    import export_review_site as site

    img_a = tmp_path / "a.jpg"
    img_b = tmp_path / "b.jpg"
    img_c = tmp_path / "c-thumb.jpg"
    for path in (img_a, img_b, img_c):
        path.write_bytes(b"x")
    readable = {"/library/a.jpg": img_a, "/library/b.jpg": img_b}
    monkeypatch.setattr(
        site,
        "resolve_readable_image",
        lambda path, uuid=None: readable.get(path),
    )
    fallback_calls = []
    index = {"C": ("/library/c.jpg", "C")}

    def fake_resolve_scorable_image(
        uuid, *, path=None, uuid_to_path=None, path_edited=None, derivatives=None
    ):
        fallback_calls.append((uuid, path, uuid_to_path))
        if uuid == "C":
            return str(img_c), "/library/c.jpg", "thumb"
        return None

    monkeypatch.setattr(
        site, "build_uuid_to_path_index", lambda: index
    )
    monkeypatch.setattr(site, "saved_backbone_from_model", lambda: "saved-backbone")
    monkeypatch.setattr(site, "resolve_scorable_image", fake_resolve_scorable_image)

    calls = {}

    class FakeExtractor:
        def __init__(self, *, model_name, max_edge):
            calls["extractor"] = (model_name, max_edge)

        def extract_batch(self, paths, batch_size=32):
            calls["paths"] = list(paths)
            return {str(path): np.array([1.0, 2.0]) for path in paths}

    class FakeScorer:
        def __init__(self, extractor):
            self.extractor = extractor

        def load(self, path):
            calls["loaded"] = path

        def score(self, features):
            calls["features"] = features
            return np.array([0.25, 0.75, 0.5])

    monkeypatch.setattr(site, "FeatureExtractor", FakeExtractor)
    monkeypatch.setattr(site, "AestheticScorer", FakeScorer)

    photos = [
        {"uuid": "A", "path": "/library/a.jpg", "score": 0.1},
        {"uuid": "B", "path": "/library/b.jpg", "score": 0.2},
        {"uuid": "C", "path": "/library/c.jpg", "score": None},
        {"uuid": "D", "path": "/library/d.jpg", "score": None},
    ]
    updated = site.rescore_photos(photos)

    assert updated == 3
    assert photos[0]["score"] == 0.25
    assert photos[1]["score"] == 0.75
    assert photos[2]["score"] == 0.5
    assert isinstance(photos[0]["score"], float)
    assert photos[3]["score"] is None
    assert calls["loaded"] == site.MODEL_PATH
    assert set(calls["paths"]) == {str(img_a), str(img_b), str(img_c)}
    assert calls["features"].shape == (3, 2)
    assert ("C", "/library/c.jpg", index) in fallback_calls
    assert ("D", "/library/d.jpg", index) in fallback_calls
    assert calls["extractor"] == ("saved-backbone", site.EMBED_MAX_EDGE)


def test_parse_uuid_text_accepts_lines_commas_json_comments_and_dedupes():
    text = """
    # saved on phone
    aaaa-1,
    BBBB-2
    {"ids": ["cccc-3", "aaaa-1"]}
    "dddd-4"
    """
    assert parse_uuid_text(text) == ["AAAA-1", "BBBB-2", "CCCC-3", "DDDD-4"]


def test_parse_uuid_text_strips_points_suffix_and_ignores_empty():
    assert parse_uuid_text("abc/L0/001\n\n,,") == ["ABC"]
