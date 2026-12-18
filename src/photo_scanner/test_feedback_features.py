"""Unit tests for flagged-feature storage and threshold calibration (no torch)."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from photo_scanner import feedback_features as ff


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ff, "FLAGGED_FEATURES_FILE", tmp_path / "flagged_features.pkl")
    return ff


def test_record_and_load_roundtrip(store):
    feat = np.arange(768, dtype=np.float32)
    n = store.record_flagged_batch([("UUID-1", feat, 0.2)], "backboneA", "max_edge_900")
    assert n == 1
    loaded = store.flagged_for_backbone("backboneA", "max_edge_900")
    assert set(loaded) == {"UUID-1"}
    np.testing.assert_array_equal(loaded["UUID-1"]["feature"], feat)
    assert loaded["UUID-1"]["score"] == pytest.approx(0.2)


def test_backbones_are_namespaced(store):
    store.record_flagged_batch([("U1", np.zeros(4), 0.1)], "backboneA", "max_edge_900")
    store.record_flagged_batch([("U1", np.ones(4), 0.9)], "backboneB", "max_edge_900")
    a = store.flagged_for_backbone("backboneA", "max_edge_900")["U1"]
    b = store.flagged_for_backbone("backboneB", "max_edge_900")["U1"]
    assert a["score"] == pytest.approx(0.1)
    assert b["score"] == pytest.approx(0.9)


def test_newest_write_wins(store):
    store.record_flagged_batch([("U1", np.zeros(4), 0.1)], "b", "p")
    # A later batch replaces the record (same uuids rescanned with a new model)
    store.record_flagged_batch([("U1", np.ones(4), 0.8)], "b", "p")
    loaded = store.flagged_for_backbone("b", "p")["U1"]
    assert loaded["score"] == pytest.approx(0.8)


def test_record_photo_features_stores_only_embedded_ids(store, tmp_path, monkeypatch):
    sources = {f"UUID-{i}": tmp_path / f"{i}.jpg" for i in range(1, 4)}

    class FakeExtractor:
        def __init__(self, *args, **kwargs):
            pass

        def extract_batch(self, paths, batch_size=32):
            return {
                str(path): np.ones(768, dtype=np.float32)
                for path in paths
                if not str(path).endswith("3.jpg")
            }

    monkeypatch.setattr(
        "photo_scanner.feature_extractor.FeatureExtractor", FakeExtractor
    )

    stored, embedded = ff.record_photo_features(
        sources, {"UUID-1": 0.2}, window=None, batch_size=8
    )
    assert (stored, embedded) == (2, 2)
    loaded = next(iter(store.load_flagged_features().values()))
    assert set(loaded) == {"UUID-1", "UUID-2"}
    assert all("window" not in rec for rec in loaded.values())


def test_corrupt_store_is_ignored(store, tmp_path):
    (tmp_path / "flagged_features.pkl").write_bytes(b"not-a-pickle")
    assert store.load_flagged_features() == {}


def test_calibrate_threshold_separates_clean_case(store):
    keep = [0.9, 0.8, 0.7, 0.95]
    delete = [0.1, 0.2, 0.15]
    t = store.calibrate_threshold(keep, delete)
    assert t is not None
    assert all(s >= t for s in keep)
    assert all(s < t for s in delete)


def test_calibrate_threshold_needs_both_sides(store):
    assert store.calibrate_threshold([], [0.2]) is None
    assert store.calibrate_threshold([0.9], []) is None


def test_calibrate_threshold_prefers_useful_over_degenerate(store):
    # 90 rescues at 0.5+, 10 deletions at 0.45+: a threshold that flags
    # everything (below 0.9) has recall 1.0 but terrible precision.
    keep = [0.55 + 0.004 * i for i in range(90)]
    delete = [0.45 + 0.004 * i for i in range(10)]
    t = store.calibrate_threshold(keep, delete)
    assert t is not None
    flagged_keep = sum(s < t for s in keep)
    flagged_delete = sum(s < t for s in delete)
    assert flagged_delete >= 8          # catches nearly all real deletions
    assert flagged_keep <= 5            # without drowning them in rescues


def test_calibrate_threshold_keeps_rescue_floor(store):
    # With score < t flagging: a pure F1 cut would raise t to catch all
    # deletions, flagging the 70 low rescues (only 30% kept). The keep floor
    # allows flagging at most 20 rescues, so it settles just below 0.2.
    keep = [0.2] * 70 + [0.9] * 30
    delete = [0.1 + 0.004 * i for i in range(100)]
    t = store.calibrate_threshold(keep, delete)
    assert t is not None
    flagged_keep = sum(s < t for s in keep)
    flagged_delete = sum(s < t for s in delete)
    assert flagged_keep == 0
    assert 1 - flagged_keep / len(keep) >= store.MIN_RESCUE_KEEP_RATE
    assert flagged_delete >= 20


def test_calibrate_threshold_centres_a_wide_tie(store):
    # Perfect separation: every cut between the classes scores F1=1.0.
    # Returning the lowest edge yields a near-zero threshold that flags nothing.
    keep = [0.90 + 0.001 * i for i in range(20)]
    delete = [0.001 * i for i in range(1, 21)]
    t = store.calibrate_threshold(keep, delete)
    assert t is not None
    assert 0.2 < t < 0.8                # centre of the gap, not 1e-6
    assert all(s >= t for s in keep)
    assert all(s < t for s in delete)


def test_caption_stored_and_carried_forward(store):
    store.record_flagged_batch(
        [("U1", np.zeros(4), 0.1), ("U2", np.zeros(4), 0.2)],
        "b", "p",
        captions={"U1": "  coast north  "},
    )
    loaded = store.flagged_for_backbone("b", "p")
    assert loaded["U1"]["caption"] == "coast north"
    assert "caption" not in loaded["U2"]

    # Rewriting without a caption keeps the previously stored one.
    store.record_flagged_batch([("U1", np.ones(4), 0.3)], "b", "p")
    loaded = store.flagged_for_backbone("b", "p")
    assert loaded["U1"]["caption"] == "coast north"
    assert loaded["U1"]["score"] == pytest.approx(0.3)

    # A blank new caption also keeps the old one.
    store.record_flagged_batch(
        [("U1", np.ones(4), 0.4)], "b", "p", captions={"U1": "   "}
    )
    assert store.flagged_for_backbone("b", "p")["U1"]["caption"] == "coast north"

    # A non-blank new caption replaces it.
    store.record_flagged_batch(
        [("U1", np.ones(4), 0.5)], "b", "p", captions={"U1": "city park"}
    )
    assert store.flagged_for_backbone("b", "p")["U1"]["caption"] == "city park"


def test_record_photo_features_passes_captions(store, tmp_path, monkeypatch):
    sources = {"UUID-1": tmp_path / "1.jpg"}

    class FakeExtractor:
        def __init__(self, *args, **kwargs):
            pass

        def extract_batch(self, paths, batch_size=32):
            return {str(path): np.ones(768, dtype=np.float32) for path in paths}

    monkeypatch.setattr(
        "photo_scanner.feature_extractor.FeatureExtractor", FakeExtractor
    )
    ff.record_photo_features(
        sources, {"UUID-1": 0.2}, window=3, captions={"UUID-1": " coast "}
    )
    loaded = next(iter(store.load_flagged_features().values()))
    assert loaded["UUID-1"]["caption"] == "coast"


def test_record_photo_features_uses_explicit_backbone(store, tmp_path, monkeypatch):
    from photo_scanner.thumbs import EMBED_PREPROCESS

    sources = {"UUID-1": tmp_path / "1.jpg"}
    seen = {}

    class FakeExtractor:
        def __init__(self, *args, **kwargs):
            seen["model_name"] = kwargs.get("model_name")

        def extract_batch(self, paths, batch_size=32):
            return {str(path): np.ones(4, dtype=np.float32) for path in paths}

    monkeypatch.setattr(
        "photo_scanner.feature_extractor.FeatureExtractor", FakeExtractor
    )
    ff.record_photo_features(
        sources, {"UUID-1": 0.3}, window=2, backbone="custom-backbone"
    )
    assert seen["model_name"] == "custom-backbone"
    assert set(ff.flagged_for_backbone("custom-backbone", EMBED_PREPROCESS)) == {
        "UUID-1"
    }


@pytest.fixture
def caption_rules(monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        '{"caption_prefixes":{"coast":"coast","cost":"coast"},'
        '"caption_aliases":{"island bay":"coast"}}'
    )
    monkeypatch.setattr(ff, "CONFIG_PATH", config)


def test_caption_tags_normalizes_and_dedupes(caption_rules):
    assert ff.caption_tags("  COAST   North ; ; travel;coast north ") == [
        "coast",
        "travel",
    ]
    assert ff.caption_tags("island bay; coast-east; island bay west") == [
        "coast", "island bay west"
    ]
    assert ff.caption_tags("coast south; coast east; cost west; coast nort") == [
        "coast",
    ]
    assert ff.caption_tags("") == []
    assert ff.caption_tags(None) == []


def test_learn_caption_offsets_formula_and_min_examples(caption_rules):
    records = {}
    kept = set()
    deleted = set()
    for i in range(20):
        kept.add(f"keep-{i}")
        caption = "COAST  NORTH; travel" if i < 10 else "coast north"
        records[f"KEEP-{i}/L0/001"] = {"caption": caption}
    for i in range(20):
        deleted.add(f"DEL-{i}")
        caption = (
            "city park; City  Park ; anime"
            if i == 0
            else "city park; anime"
        )
        records[f"DEL-{i}/L0/001"] = {"caption": caption}
    records["UNLABELED-1"] = {"caption": "coast north"}
    records["NOCAP-1"] = {}
    kept.add("NOCAP-1")
    deleted.add("NOCAP-1")

    offsets = ff.learn_caption_offsets(records, kept, deleted)
    base_p = (20 + ff.CAPTION_SMOOTHING) / (20 + 20 + 2 * ff.CAPTION_SMOOTHING)
    base_logit = math.log(base_p / (1 - base_p))

    def expected(tag_kept, tag_deleted):
        tag_p = (tag_deleted + ff.CAPTION_SMOOTHING * base_p) / (
            tag_kept + tag_deleted + ff.CAPTION_SMOOTHING
        )
        raw = ff.CAPTION_SHIFT_PER_LOG_ODDS * (
            math.log(tag_p / (1 - tag_p)) - base_logit
        )
        return max(-ff.CAPTION_MAX_SHIFT, min(ff.CAPTION_MAX_SHIFT, raw))

    expected_kept = expected(20, 0)
    expected_deleted = expected(0, 20)
    assert offsets["coast"] == pytest.approx(expected_kept)
    assert offsets["coast"] < 0
    assert "coast north" not in offsets
    assert offsets["city park"] == pytest.approx(expected_deleted)
    assert offsets["anime"] == pytest.approx(expected_deleted)
    assert offsets["city park"] > 0
    assert "travel" not in offsets
    assert "unlabeled tag" not in offsets
    assert ff.learn_caption_offsets({}, set(), set()) == {}


def test_learn_caption_offsets_keeps_sign_under_skewed_baseline():
    records = {}
    kept = set()
    deleted = set()
    for i in range(5):
        kept.add(f"K{i}")
        records[f"K{i}"] = {"caption": "keep tag"}
    for i in range(20):
        deleted.add(f"D{i}")
        records[f"D{i}"] = {"caption": "hot tag"}
    for i in range(80):
        deleted.add(f"O{i}")
        records[f"O{i}"] = {"caption": "other tag"}

    offsets = ff.learn_caption_offsets(records, kept, deleted)
    assert offsets["hot tag"] > 0
    assert offsets["other tag"] > 0


def test_caption_threshold_delta_and_effective_threshold(caption_rules):
    offsets = {"coast": -0.15, "travel": -0.1, "city park": 0.18}
    assert ff.caption_threshold_delta("coast north; travel", offsets) == pytest.approx(-0.2)
    assert ff.caption_threshold_delta(
        "coast north; city park", offsets
    ) == pytest.approx(0.03)
    assert ff.caption_threshold_delta("unknown", offsets) == 0.0
    assert ff.caption_threshold_delta("", offsets) == 0.0
    assert ff.caption_threshold_delta("coast south", {}) == 0.0

    assert ff.effective_threshold(0.5, "coast north", offsets) == pytest.approx(0.35)
    assert ff.effective_threshold(0.5, "coast south", offsets) == pytest.approx(0.35)
    assert ff.effective_threshold(0.5, "Island  Bay", offsets) == pytest.approx(0.35)
    assert ff.effective_threshold(0.5, "unknown", offsets) == pytest.approx(0.5)
    assert ff.effective_threshold(0.5, None, offsets) == pytest.approx(0.5)
    assert ff.effective_threshold(
        0.5, "city park", {"city park": 5.0}
    ) == pytest.approx(0.7)
    assert ff.effective_threshold(0.1, "coast north", offsets) == 0.0
    assert ff.effective_threshold(0.95, "city park", offsets) == 1.0


def test_caption_offsets_from_model_roundtrip(tmp_path):
    from photo_scanner import feature_extractor as fe

    path = tmp_path / "aesthetic_model.pkl"
    with open(path, "wb") as f:
        pickle.dump({"caption_offsets": {"coast north": -0.15, "city": 0.12}}, f)
    offsets = fe.caption_offsets_from_model(path)
    assert set(offsets) == {"coast north", "city"}
    assert offsets["coast north"] == pytest.approx(-0.15)
    assert offsets["city"] == pytest.approx(0.12)

    assert fe.caption_offsets_from_model(tmp_path / "missing.pkl") == {}

    bad = tmp_path / "bad.pkl"
    with open(bad, "wb") as f:
        pickle.dump({"caption_offsets": ["not", "a", "dict"]}, f)
    assert fe.caption_offsets_from_model(bad) == {}


def test_aesthetic_scorer_roundtrips_caption_offsets(tmp_path):
    from photo_scanner import feature_extractor as fe

    class FakeExtractor:
        model_name = "test-backbone"
        feature_dim = 4

    scorer = fe.AestheticScorer(FakeExtractor())
    scorer.caption_offsets = {"coast north": -0.15}
    path = tmp_path / "model.pkl"
    scorer.save(path)

    loaded = fe.AestheticScorer(FakeExtractor())
    loaded.load(path)
    assert loaded.caption_offsets == {"coast north": -0.15}



def test_record_photo_features_defaults_to_embedding_backbone(
    store, tmp_path, monkeypatch
):
    from photo_scanner.thumbs import EMBED_PREPROCESS

    sources = {"UUID-1": tmp_path / "1.jpg"}
    seen = {}

    class FakeExtractor:
        def __init__(self, *args, **kwargs):
            seen["model_name"] = kwargs.get("model_name")

        def extract_batch(self, paths, batch_size=32):
            return {str(path): np.ones(4, dtype=np.float32) for path in paths}

    monkeypatch.setattr(
        "photo_scanner.feature_extractor.FeatureExtractor", FakeExtractor
    )
    monkeypatch.setattr(ff, "embedding_backbone", lambda: "default-backbone")
    ff.record_photo_features(sources, {"UUID-1": 0.3}, window=2)
    assert seen["model_name"] == "default-backbone"
    assert set(ff.flagged_for_backbone("default-backbone", EMBED_PREPROCESS)) == {
        "UUID-1"
    }
