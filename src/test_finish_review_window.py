"""Unit tests for finish_review_window pure helpers (no Photos/Selenium)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from finish_review_window import pick_full_scan, split_window_ids, window_photo_ids


def test_window_photo_ids_normalizes_uuid_or_id():
    photos = [
        {"uuid": "aaaa-1/L0/001"},
        {"id": "bbbb-2/L0/001"},
        {"uuid": None, "id": "aaaa-1/L0/001"},
        {"uuid": "", "id": ""},
    ]
    assert window_photo_ids(photos) == ["AAAA-1", "BBBB-2"]


def test_split_window_ids_splits_and_preserves_window_order():
    window_ids = ["A", "B", "C", "D"]
    deletions, kept = split_window_ids(window_ids, ["c/L0/001", "A", "C"])
    assert deletions == ["C", "A"]
    assert kept == ["B", "D"]


def test_split_window_ids_fails_with_unknown_uuid_list():
    with pytest.raises(ValueError) as excinfo:
        split_window_ids(["A", "B"], ["A", "z-1", "q-2"])
    message = str(excinfo.value)
    assert "Z-1" in message
    assert "Q-2" in message


def test_pick_full_scan_picks_newest_containing_cursor(tmp_path):
    old_match = tmp_path / "scan_results_old.json"
    new_match = tmp_path / "scan_results_new.json"
    newer_other = tmp_path / "scan_results_other.json"
    broken = tmp_path / "scan_results_broken.json"

    old_match.write_text(json.dumps({"photos": [{"uuid": "aaaa-1/L0/001"}]}))
    new_match.write_text(json.dumps({"photos": [{"id": "aaaa-1/L0/001"}]}))
    newer_other.write_text(json.dumps({"photos": [{"uuid": "bbbb-2"}]}))
    broken.write_text("{not json")

    for path, stamp in (
        (old_match, 1000),
        (new_match, 2000),
        (newer_other, 3000),
        (broken, 4000),
    ):
        os.utime(path, (stamp, stamp))

    assert pick_full_scan(tmp_path, "aaaa-1/L0/001") == new_match
    assert pick_full_scan(tmp_path, "BBBB-2") == newer_other
    assert pick_full_scan(tmp_path, "MISSING-9") is None
    assert pick_full_scan(tmp_path, None) is None


def test_pick_full_scan_ignores_non_dict_and_missing_photos(tmp_path):
    newer = tmp_path / "scan_results_list.json"
    newer.write_text(json.dumps([1, 2, 3]))
    os.utime(newer, (3000, 3000))
    no_photos = tmp_path / "scan_results_no_photos.json"
    no_photos.write_text(json.dumps({"photos": "nope"}))
    os.utime(no_photos, (2000, 2000))
    older = tmp_path / "scan_results_ok.json"
    older.write_text(json.dumps({"photos": [{"uuid": "CURSOR-1"}]}))
    os.utime(older, (1000, 1000))

    assert pick_full_scan(tmp_path, "cursor-1") == older


import argparse
from types import SimpleNamespace

import finish_review_window as fr
from finish_review_window import (
    append_reviewed_mega_manifest,
    load_photo_metadata,
    map_photos_to_mega,
)


def _setup_finish(
    monkeypatch,
    tmp_path,
    *,
    uuids_text,
    confirm_answers=(),
    existing=None,
    added_history=(),
    album_uuids=None,
    after_delete_existing=None,
    after_delete_album=None,
    move_adds=True,
    backed_up=False,
    cursor="CURSOR-1",
    scan_ok=True,
    bump_model=True,
    threshold=0.6,
):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("app")
    window = {"index": 11, "total": 70, "label": "Apr 19 – May 1, 2024", "size": 1000}
    if cursor is not None:
        window["cursor"] = cursor
    photos = [
        {"uuid": "A-1", "score": 0.2},
        {"uuid": "B-2", "score": 0.9},
    ]
    (site / "data.json").write_text(json.dumps({"window": window, "photos": photos}))
    uuids_file = tmp_path / "to-delete.txt"
    uuids_file.write_text(uuids_text)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"x")
    os.utime(model, (1000, 1000))
    scan = tmp_path / "scan_results_full.json"
    scan.write_text("{}")

    state = {
        "existing": set(existing or ()),
        "album": set(album_uuids or ()),
        "moved": set(),
    }
    calls = {
        "ensure": [],
        "moves": [],
        "added_records": [],
        "kept_records": [],
        "exist_checks": [],
        "album_checks": [],
        "questions": [],
        "commands": [],
        "mega": {},
    }

    monkeypatch.setattr(fr, "MODEL_PATH", model)
    monkeypatch.setattr(fr, "saved_backbone_from_model", lambda: "backbone-x")
    monkeypatch.setattr(
        fr, "recommended_threshold_from_model", lambda: threshold
    )
    monkeypatch.setattr(
        fr, "pick_full_scan", lambda results_dir, cursor: scan if scan_ok else None
    )
    monkeypatch.setattr(
        fr,
        "ensure_window_features",
        lambda window, photos, site_dir, backbone=None: calls["ensure"].append(
            {"window": window, "photos": photos, "site_dir": site_dir, "backbone": backbone}
        ),
    )
    monkeypatch.setattr(
        fr,
        "load_feedback_history",
        lambda: {"added_to_album": {uid: {} for uid in added_history}},
    )

    def fake_move(uuids, album_name="To Delete", source="phone review", dry_run=False):
        calls["moves"].append((list(uuids), album_name, source))
        if not move_adds:
            return 0
        added = set(uuids) & state["existing"]
        state["album"] |= added
        state["moved"] |= added
        return len(added)

    monkeypatch.setattr(fr, "move_uuids_to_album", fake_move)
    monkeypatch.setattr(
        fr,
        "record_added_photos",
        lambda uuids, source: calls["added_records"].append((list(uuids), source)),
    )
    monkeypatch.setattr(
        fr,
        "record_review_kept",
        lambda uuids: calls["kept_records"].append(list(uuids)),
    )

    def fake_check(uuids):
        wanted = {str(uid).upper() for uid in uuids}
        calls["exist_checks"].append(wanted)
        alive = state["existing"] & wanted
        return set(alive), wanted - alive

    monkeypatch.setattr(fr, "check_photos_exist", fake_check)

    def fake_album(name):
        calls["album_checks"].append(name)
        return set(state["album"])

    monkeypatch.setattr(fr, "get_album_photo_uuids", fake_album)

    def fake_metadata(uuids):
        calls["mega"]["uuids"] = list(uuids)
        return [
            {
                "uuid": uid,
                "local": f"{uid}.jpg",
                "local_size": 100,
                "local_mtime": 123,
            }
            for uid in uuids
        ]

    def fake_list_remote(remote_root):
        calls["mega"]["remote_root"] = remote_root
        return [
            {
                "name": f"{uid}.jpg",
                "path": f"/Pictures/Other/{uid}.jpg",
                "handle": f"H:{uid}",
                "size": 100,
                "mtime": 123,
                "folder": "/Pictures/Other",
            }
            for uid in calls["mega"].get("uuids", [])
        ]

    def fake_map(entries, remote_files, remote_root):
        calls["mega"]["mapped_input"] = (entries, remote_files, remote_root)
        return [
            {
                **entry,
                "status": "mapped",
                "remote": f"/Pictures/Other/{entry['local']}",
                "remote_handle": f"H:{entry['uuid']}",
                "remote_size": entry["local_size"],
                "remote_mtime": entry["local_mtime"],
                "match": "name+size+mtime",
            }
            for entry in entries
        ]

    def fake_append(path, entries, remote_root="/Pictures/Other"):
        calls["mega"]["manifest_path"] = path
        calls["mega"]["entries"] = list(entries)
        mapped = sum(1 for entry in entries if entry["status"] == "mapped")
        return {"summary": {"mapped": mapped, "missing": len(entries) - mapped}}

    def fake_upload(path, backup_dir, filename=None):
        calls["mega"]["upload"] = (path, backup_dir, filename)
        return f"{backup_dir}/{filename}"

    monkeypatch.setattr(fr, "load_photo_metadata", fake_metadata)
    monkeypatch.setattr(fr, "list_remote_files", fake_list_remote)
    monkeypatch.setattr(fr, "map_photos_to_mega", fake_map)
    monkeypatch.setattr(fr, "append_reviewed_mega_manifest", fake_append)
    monkeypatch.setattr(fr, "upload_backup", fake_upload)

    answers = iter(confirm_answers)

    def fake_confirm(question, default=False):
        calls["questions"].append(question)
        if question.startswith("Have you backed up"):
            return backed_up
        try:
            answer = next(answers)
        except StopIteration:
            raise AssertionError(f"unexpected prompt: {question}")
        if answer and question.startswith("Deleted those photos"):
            state["existing"] = set(after_delete_existing or ())
            if after_delete_album is not None:
                state["album"] = set(after_delete_album)
            else:
                state["album"] -= state["moved"]
        return answer

    monkeypatch.setattr(fr.Confirm, "ask", fake_confirm)

    def fake_run(cmd, cwd=None, check=False):
        calls["commands"].append(list(cmd))
        if Path(cmd[1]).name == "train_model.py" and bump_model:
            os.utime(model, (2000, 2000))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fr, "subprocess", SimpleNamespace(run=fake_run))

    args = argparse.Namespace(
        site_dir=site,
        uuids_file=uuids_file,
        album="To Delete",
        cutoff_date="2023-11-18",
        model=None,
    )
    return args, calls, site, scan


def test_run_finish_all_kept_skips_album_then_trains_and_exports(monkeypatch, tmp_path):
    args, calls, site, scan = _setup_finish(
        monkeypatch, tmp_path, uuids_text="# nothing marked\n", confirm_answers=[True]
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["moves"] == []
    assert calls["exist_checks"] == []
    assert calls["added_records"] == []
    assert calls["album_checks"] == []
    assert calls["kept_records"] == [["A-1", "B-2"]]
    assert calls["ensure"][0]["backbone"] == "backbone-x"
    assert len(calls["questions"]) == 1
    assert "Finished the whole window?" in calls["questions"][0]

    names = [Path(cmd[1]).name for cmd in calls["commands"]]
    assert names == [
        "learn_from_feedback.py",
        "train_model.py",
        "export_review_site.py",
    ]
    assert "--yes" in calls["commands"][0]
    assert "--model" in calls["commands"][1]
    export = calls["commands"][2]
    assert "--results" in export and str(scan) in export
    assert "--out" in export and str(site) in export
    assert "--next-window" in export
    assert "--threshold" in export and "0.600000" in export
    assert "--rescore" in export
    assert "--push" in export and "--squash-history" in export


def test_run_finish_fresh_deletion_then_trains_and_exports(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="a-1/L0/001\n",
        confirm_answers=[True, True],
        existing={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["moves"] == [(["A-1"], "To Delete", "phone review: to-delete.txt")]
    assert calls["added_records"] == []
    assert calls["kept_records"] == [["B-2"]]
    assert len(calls["commands"]) == 3


def test_run_finish_treats_marked_photos_left_in_photos_as_rescued(
    monkeypatch, tmp_path
):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True, True],
        existing={"A-1"},
        after_delete_existing={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["moves"] == [(["A-1"], "To Delete", "phone review: to-delete.txt")]
    assert calls["kept_records"] == [["A-1", "B-2"]]
    assert len(calls["commands"]) == 3


def test_run_finish_retry_keeps_rescued_and_does_not_readd(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True],
        existing={"A-1"},
        added_history={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["moves"] == []
    assert len(calls["questions"]) == 1
    assert calls["kept_records"] == [["A-1", "B-2"]]
    assert len(calls["commands"]) == 3


def test_run_finish_retry_when_marked_photos_already_deleted(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True],
        existing=set(),
        added_history={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["moves"] == []
    assert calls["added_records"] == [(["A-1"], "phone review: to-delete.txt")]
    assert calls["kept_records"] == [["B-2"]]
    assert len(calls["questions"]) == 1
    assert len(calls["commands"]) == 3


def test_run_finish_fails_when_unadded_photos_still_exist(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        existing={"A-1"},
        move_adds=False,
    )
    code = fr.run_finish(args)
    assert code == 1
    assert calls["added_records"] == []
    assert calls["kept_records"] == []
    assert calls["commands"] == []
    assert len(calls["questions"]) == 0


def test_run_finish_ignores_unrelated_album_leftovers(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True, True],
        existing={"A-1"},
        album_uuids={"OTHER-9"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["album_checks"] == ["To Delete", "To Delete"]
    assert calls["kept_records"] == [["B-2"]]
    assert len(calls["commands"]) == 3


def test_run_finish_fails_when_marked_photo_remains_in_album(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True, True],
        existing={"A-1"},
        after_delete_existing=set(),
        after_delete_album={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 1
    assert calls["kept_records"] == []
    assert calls["commands"] == []


def test_run_finish_stops_when_window_not_finished(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True, False],
        existing={"A-1"},
    )
    code = fr.run_finish(args)
    assert code == 0
    assert calls["kept_records"] == []
    assert calls["commands"] == []


def test_run_finish_rejects_missing_cursor_before_photos(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch, tmp_path, uuids_text="A-1\n", cursor=None
    )
    code = fr.run_finish(args)
    assert code == 1
    assert calls["ensure"] == []
    assert calls["moves"] == []
    assert calls["questions"] == []
    assert calls["commands"] == []


def test_run_finish_rejects_missing_scan_before_photos(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch, tmp_path, uuids_text="A-1\n", scan_ok=False
    )
    code = fr.run_finish(args)
    assert code == 1
    assert calls["ensure"] == []
    assert calls["moves"] == []
    assert calls["commands"] == []


def test_run_finish_does_not_export_when_model_not_updated(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="# none\n",
        confirm_answers=[True],
        bump_model=False,
    )
    code = fr.run_finish(args)
    assert code == 1
    names = [Path(cmd[1]).name for cmd in calls["commands"]]
    assert names == ["learn_from_feedback.py", "train_model.py"]


def test_run_finish_backed_up_maps_photos_before_delete(monkeypatch, tmp_path):
    args, calls, _, _ = _setup_finish(
        monkeypatch,
        tmp_path,
        uuids_text="A-1\n",
        confirm_answers=[True, True],
        existing={"A-1"},
        backed_up=True,
    )
    code = fr.run_finish(args)
    assert code == 0
    backup_q = calls["questions"].index(
        "Have you backed up these 1 marked photos to MEGA?"
    )
    delete_q = next(
        i
        for i, q in enumerate(calls["questions"])
        if q.startswith("Deleted those photos")
    )
    assert backup_q < delete_q
    assert calls["mega"]["uuids"] == ["A-1"]
    assert calls["mega"]["remote_root"] == fr.MEGA_REMOTE_ROOT
    assert [entry["window"] for entry in calls["mega"]["entries"]] == [11]
    assert calls["mega"]["manifest_path"] == fr.REVIEWED_MEGA_MANIFEST
    assert calls["mega"]["upload"] == (
        fr.REVIEWED_MEGA_MANIFEST,
        fr.MEGA_BACKUP_DIR,
        fr.REVIEWED_MEGA_MANIFEST.name,
    )
    assert len(calls["commands"]) == 3


def test_map_photos_to_mega_matches_modes_and_missing():
    remote_files = [
        {
            "name": "IMG_1.jpg",
            "path": "/Pictures/Other/IMG_1.jpg",
            "handle": "H:1",
            "size": 100,
            "mtime": 1000,
            "folder": "/Pictures/Other",
        },
        {
            "name": "renamed.jpg",
            "path": "/Pictures/Other/renamed.jpg",
            "handle": "H:2",
            "size": 200,
            "mtime": 2000,
            "folder": "/Pictures/Other",
        },
        {
            "name": "IMG_3.jpg",
            "path": "/Pictures/Other/IMG_3.jpg",
            "handle": "H:3",
            "size": 999,
            "mtime": 3000,
            "folder": "/Pictures/Other",
        },
        {
            "name": "IMG_5.jpg",
            "path": "/Pictures/Other/IMG_5.jpg",
            "handle": "H:5",
            "size": 500,
            "mtime": 4000,
            "folder": "/Pictures/Other",
        },
    ]
    entries = [
        {"uuid": "U1", "local": "IMG_1.jpg", "local_size": 100, "local_mtime": 1000},
        {"uuid": "U2", "local": "old.jpg", "local_size": 200, "local_mtime": 2000},
        {"uuid": "U3", "local": "IMG_3.jpg", "local_size": 300, "local_mtime": 3000},
        {"uuid": "U4", "local": "gone.jpg", "local_size": 400, "local_mtime": 4000},
        {"uuid": "U5", "local": "IMG_5.jpg", "local_size": 500, "local_mtime": 9999},
    ]
    mapped = map_photos_to_mega(entries, remote_files)
    assert mapped[0]["status"] == "mapped"
    assert mapped[0]["match"] == "name+size+mtime"
    assert mapped[0]["remote"] == "/Pictures/Other/IMG_1.jpg"
    assert mapped[1]["status"] == "mapped"
    assert mapped[1]["match"] == "size+mtime"
    assert mapped[1]["remote"] == "/Pictures/Other/renamed.jpg"
    assert mapped[2]["status"] == "missing"
    assert mapped[2]["reason"] == "name_exists_with_different_content"
    assert mapped[3]["status"] == "missing"
    assert mapped[3]["reason"] == "not_found_on_mega"
    assert mapped[4]["status"] == "mapped"
    assert mapped[4]["match"] == "name+size"


def test_append_reviewed_mega_manifest_upserts_by_uuid(tmp_path):
    manifest_path = tmp_path / "reviewed_photos_mega_map.json"
    first = [
        {
            "uuid": "U1",
            "local": "a.jpg",
            "status": "mapped",
            "remote": "/Pictures/Other/a.jpg",
            "match": "name+size+mtime",
        },
        {
            "uuid": "U2",
            "local": "b.jpg",
            "status": "missing",
            "remote": None,
            "reason": "not_found_on_mega",
        },
    ]
    manifest = append_reviewed_mega_manifest(manifest_path, first)
    assert manifest["summary"]["local_files"] == 2
    assert manifest["summary"]["mapped"] == 1
    assert manifest["summary"]["missing"] == 1

    second = [
        {
            "uuid": "U1",
            "local": "a.jpg",
            "status": "missing",
            "remote": None,
            "reason": "not_found_on_mega",
        },
        {
            "uuid": "U3",
            "local": "c.jpg",
            "status": "mapped",
            "remote": "/Pictures/Other/c.jpg",
            "match": "size+mtime",
        },
    ]
    manifest = append_reviewed_mega_manifest(manifest_path, second)
    assert [entry["uuid"] for entry in manifest["entries"]] == ["U1", "U2", "U3"]
    assert manifest["entries"][0]["status"] == "missing"
    assert manifest["summary"]["mapped"] == 1
    assert manifest["summary"]["missing"] == 2
    assert manifest["summary"]["matched_by_key_only"] == 1
    assert manifest["summary"]["missing_not_found_on_mega"] == 2
    stored = json.loads(manifest_path.read_text())
    assert stored["remote_root"] == "/Pictures/Other"
    assert len(stored["entries"]) == 3


def test_load_photo_metadata_reads_photos_sqlite(tmp_path):
    import sqlite3

    lib = tmp_path / "Test.photoslibrary"
    db_dir = lib / "database"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "Photos.sqlite")
    conn.execute(
        "CREATE TABLE ZASSET (Z_PK INTEGER, ZUUID TEXT, ZFILENAME TEXT, "
        "ZDIRECTORY TEXT, ZMODIFICATIONDATE REAL)"
    )
    conn.execute(
        "CREATE TABLE ZADDITIONALASSETATTRIBUTES (Z_PK INTEGER, ZASSET INTEGER, "
        "ZORIGINALFILENAME TEXT, ZORIGINALFILESIZE INTEGER)"
    )
    conn.execute(
        "INSERT INTO ZASSET VALUES (1, 'CLOUD-1', 'CLOUD-1.jpeg', 'C', ?)",
        (2000 - fr.PHOTOS_COCOA_EPOCH_OFFSET,),
    )
    conn.execute(
        "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (1, 1, 'IMG_CLOUD.JPG', 999)"
    )
    conn.execute(
        "INSERT INTO ZASSET VALUES (2, 'LOCAL-1', 'LOCAL-1.jpeg', 'L', ?)",
        (1000 - fr.PHOTOS_COCOA_EPOCH_OFFSET,),
    )
    conn.execute(
        "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (2, 2, 'IMG_LOCAL.JPG', 12345)"
    )
    conn.commit()
    conn.close()
    orig_dir = lib / "originals" / "L"
    orig_dir.mkdir(parents=True)
    local_file = orig_dir / "LOCAL-1.jpeg"
    local_file.write_bytes(b"abcd")
    os.utime(local_file, (1005, 1005))

    metadata = load_photo_metadata(["local-1/L0/001", "CLOUD-1"], library=lib)
    assert metadata == [
        {
            "uuid": "LOCAL-1",
            "local": "IMG_LOCAL.JPG",
            "local_size": 4,
            "local_mtime": 1005,
        },
        {
            "uuid": "CLOUD-1",
            "local": "IMG_CLOUD.JPG",
            "local_size": 999,
            "local_mtime": 2000,
        },
    ]


def test_ensure_window_features_embeds_missing_and_skips_have(monkeypatch, tmp_path):
    site = tmp_path / "site"
    (site / "thumbs").mkdir(parents=True)
    thumb = site / "thumbs" / "miss2.jpg"
    thumb.write_bytes(b"x")
    orig = tmp_path / "miss1-orig.jpg"
    orig.write_bytes(b"x")
    index = {
        "MISS-1": ("/lib/miss1.jpg", "MISS-1"),
        "MISS-2": ("/lib/miss2.jpg", "MISS-2"),
    }
    monkeypatch.setattr(
        fr,
        "flagged_for_backbone",
        lambda backbone, preprocess: {"HAVE-1": {"feature": []}},
    )
    monkeypatch.setattr(fr, "build_uuid_to_path_index", lambda: index)
    resolve_calls = []

    def fake_resolve(uid, *, path=None, uuid_to_path=None):
        resolve_calls.append((uid, path, uuid_to_path))
        if uid == "MISS-1":
            return str(orig), "/lib/miss1.jpg", "original"
        return None

    monkeypatch.setattr(fr, "resolve_scorable_image", fake_resolve)
    recorded = {}

    def fake_record(sources, scores, *, window, captions=None, backbone=None):
        recorded.update(
            sources=sources,
            scores=scores,
            window=window,
            captions=captions,
            backbone=backbone,
        )
        return 2, 2

    monkeypatch.setattr(fr, "record_photo_features", fake_record)
    monkeypatch.setattr(fr, "load_captions", lambda: {"MISS-1": "cap"})

    window = {"index": 7}
    photos = [
        {"uuid": "HAVE-1", "score": 0.8},
        {"uuid": "MISS-1", "score": 0.2},
        {"uuid": "MISS-2", "score": 0.4, "thumb": "thumbs/miss2.jpg"},
        {"uuid": "MISS-3", "score": 0.6, "thumb": "thumbs/none.jpg"},
    ]
    fr.ensure_window_features(window, photos, site, backbone="custom")

    assert resolve_calls == [
        ("MISS-1", "/lib/miss1.jpg", index),
        ("MISS-2", "/lib/miss2.jpg", index),
        ("MISS-3", None, index),
    ]
    assert recorded["sources"] == {"MISS-1": orig, "MISS-2": thumb}
    assert recorded["scores"] == {"MISS-1": 0.2, "MISS-2": 0.4}
    assert recorded["window"] == 7
    assert recorded["captions"] == {"MISS-1": "cap"}
    assert recorded["backbone"] == "custom"
