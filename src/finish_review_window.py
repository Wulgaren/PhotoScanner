#!/usr/bin/env python3
"""Finish a phone review window end to end.

Takes the Save IDs list from the phone review site, moves marked photos to an
album, records the rest as kept, then Learn → Train → rescore and publish the
next window.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.prompt import Confirm

from learn_from_feedback import (
    check_photos_exist,
    get_album_photo_uuids,
    load_feedback_history,
    normalize_uuid,
    normalize_uuid_set,
    parse_uuid_text,
    record_added_photos,
    record_review_kept,
)
from map_bad_photos_mega import (
    choose_remote,
    list_remote_files,
    normalize_name,
    upload_backup,
)
from move_to_album import move_uuids_to_album
from photo_scanner.feedback_features import (
    embedding_backbone,
    flagged_for_backbone,
    record_photo_features,
)
from photo_scanner.feature_extractor import (
    DEFAULT_BACKBONE,
    recommended_threshold_from_model,
    saved_backbone_from_model,
)
from photo_scanner.paths import CACHE_DIR, MODEL_PATH, OUTPUT_DIR, REPO_ROOT, SRC_DIR
from photo_scanner.photos_captions import load_captions
from photo_scanner.review_photos import default_photos_library
from photo_scanner.thumbs import (
    EMBED_PREPROCESS,
    build_uuid_to_path_index,
    resolve_scorable_image,
)

console = Console()

DEFAULT_SITE_DIR = REPO_ROOT.parent / "interactivephotoreview"
DEFAULT_ALBUM = "To Delete"
DEFAULT_CUTOFF_DATE = "2023-11-18"
MEGA_REMOTE_ROOT = "/Pictures/Other"
MEGA_BACKUP_DIR = "/Backup"
REVIEWED_MEGA_MANIFEST = CACHE_DIR / "reviewed_photos_mega_map.json"
PHOTOS_COCOA_EPOCH_OFFSET = 978307200


def window_photo_ids(photos: list[dict]) -> list[str]:
    """Normalized photo IDs from window items, keeping order."""
    ids: list[str] = []
    seen: set[str] = set()
    for item in photos:
        uid = normalize_uuid(item.get("uuid") or item.get("id"))
        if uid and uid not in seen:
            seen.add(uid)
            ids.append(uid)
    return ids


def split_window_ids(
    window_ids: list[str],
    deletion_uuids: list[str],
) -> tuple[list[str], list[str]]:
    """Split window IDs into (deletions, kept).

    Raises ValueError listing deletion UUIDs not present in the window.
    """
    window_set = set(window_ids)
    deletions: list[str] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for raw in deletion_uuids:
        uid = normalize_uuid(raw)
        if not uid or uid in seen:
            continue
        seen.add(uid)
        if uid not in window_set:
            unknown.append(uid)
        else:
            deletions.append(uid)
    if unknown:
        raise ValueError(
            f"Deletion UUIDs not in the current window: {', '.join(unknown)}"
        )
    deleted = set(deletions)
    kept = [uid for uid in window_ids if uid not in deleted]
    return deletions, kept


def load_window(site_dir: Path) -> tuple[dict, list[dict]]:
    """Read data.json and return (window, photos), failing loudly when absent."""
    data_path = site_dir / "data.json"
    if not data_path.is_file():
        raise ValueError(f"No data.json at {data_path}")
    try:
        payload = json.loads(data_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {data_path}: {exc}")
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{data_path} is empty or invalid")
    window = payload.get("window")
    if not isinstance(window, dict):
        raise ValueError(f"{data_path} has no window metadata")
    photos = payload.get("photos")
    if not isinstance(photos, list) or not photos:
        raise ValueError(f"{data_path} window has no photos")
    return window, photos


def pick_full_scan(
    results_dir: Path = OUTPUT_DIR,
    cursor: str | None = None,
) -> Path | None:
    """Newest scan_results_*.json whose photos include the window cursor UUID."""
    key = normalize_uuid(cursor)
    if not key:
        return None
    files = sorted(
        results_dir.glob("scan_results_*.json"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    for path in files:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        photos = data.get("photos")
        if not isinstance(photos, list):
            continue
        for photo in photos:
            if not isinstance(photo, dict):
                continue
            uid = normalize_uuid(photo.get("uuid") or photo.get("id"))
            if uid == key:
                return path
    return None


def load_photo_metadata(
    uuids: list[str], library: Path | None = None
) -> list[dict]:
    """Original filename, size and mtime from Photos.sqlite for each UUID."""
    requested: list[str] = []
    seen: set[str] = set()
    for raw in uuids:
        uid = normalize_uuid(raw)
        if uid and uid not in seen:
            seen.add(uid)
            requested.append(uid)
    if not requested:
        return []

    lib = library or default_photos_library()
    if lib is None:
        raise ValueError("Photos library not found")
    db_path = lib / "database" / "Photos.sqlite"
    if not db_path.is_file():
        raise ValueError(f"Photos.sqlite not found at {db_path}")

    placeholders = ",".join("?" for _ in requested)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                f"""
                SELECT a.ZUUID, b.ZORIGINALFILENAME, a.ZFILENAME, a.ZDIRECTORY,
                       b.ZORIGINALFILESIZE, a.ZMODIFICATIONDATE
                FROM ZASSET a
                LEFT JOIN ZADDITIONALASSETATTRIBUTES b ON b.ZASSET = a.Z_PK
                WHERE UPPER(a.ZUUID) IN ({placeholders})
                """,
                requested,
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Could not read Photos metadata: {exc}") from exc

    by_uuid: dict[str, dict] = {}
    for row in rows:
        uid = normalize_uuid(row[0])
        if not uid:
            continue
        filename = row[1] or row[2] or ""
        size = int(row[4]) if row[4] is not None else None
        mtime = (
            int(round(float(row[5]) + PHOTOS_COCOA_EPOCH_OFFSET))
            if row[5] is not None
            else None
        )
        if row[2] and row[3] is not None:
            original_path = lib / "originals" / str(row[3]) / str(row[2])
            try:
                if original_path.is_file():
                    stat = original_path.stat()
                    size = stat.st_size
                    mtime = int(stat.st_mtime)
            except OSError:
                pass
        if not filename:
            raise ValueError(f"Photo {uid} has no original filename in Photos.sqlite")
        if size is None or mtime is None:
            raise ValueError(f"Photo {uid} has no size or mtime in Photos.sqlite")
        by_uuid[uid] = {
            "uuid": uid,
            "local": filename,
            "local_size": int(size),
            "local_mtime": int(mtime),
        }

    missing = [uid for uid in requested if uid not in by_uuid]
    if missing:
        raise ValueError("No Photos metadata for: " + ", ".join(missing))
    return [by_uuid[uid] for uid in requested if uid in by_uuid]


def map_photos_to_mega(
    entries: list[dict],
    remote_files: list[dict],
    remote_root: str = MEGA_REMOTE_ROOT,
) -> list[dict]:
    """Match photo metadata to MEGA remote files by name and size/mtime."""
    by_name: dict[str, list[dict]] = {}
    by_key: dict[tuple[int, int], list[dict]] = {}
    for record in remote_files:
        by_name.setdefault(normalize_name(str(record["name"])), []).append(record)
        key = (int(record["size"]), int(record["mtime"]))
        by_key.setdefault(key, []).append(record)

    mapped_entries: list[dict] = []
    for entry in entries:
        local_name = str(entry["local"])
        local_key = (int(entry["local_size"]), int(entry["local_mtime"]))
        same_name = by_name.get(normalize_name(local_name), [])
        exact = [
            record
            for record in same_name
            if (int(record["size"]), int(record["mtime"])) == local_key
        ]
        chosen = None
        match = ""
        if exact:
            chosen = choose_remote(
                local_name, (local_name,), exact, remote_root
            )
            match = "name+size+mtime"
        elif by_key.get(local_key):
            chosen = choose_remote(
                local_name, (local_name,), by_key[local_key], remote_root
            )
            match = "size+mtime"
        else:
            same_size = [
                record for record in same_name if int(record["size"]) == local_key[0]
            ]
            if same_size:
                chosen = choose_remote(
                    local_name, (local_name,), same_size, remote_root
                )
                match = "name+size"

        result = {
            "uuid": normalize_uuid(entry.get("uuid")),
            "local": local_name,
            "local_size": local_key[0],
            "local_mtime": local_key[1],
        }
        if entry.get("window") is not None:
            result["window"] = entry["window"]
        if chosen is None:
            result.update(
                {
                    "status": "missing",
                    "remote": None,
                    "reason": (
                        "name_exists_with_different_content"
                        if same_name
                        else "not_found_on_mega"
                    ),
                }
            )
        else:
            result.update(
                {
                    "status": "mapped",
                    "remote": chosen["path"],
                    "remote_handle": chosen["handle"],
                    "remote_size": chosen["size"],
                    "remote_mtime": chosen["mtime"],
                    "match": match,
                }
            )
        mapped_entries.append(result)
    return mapped_entries


def load_reviewed_mega_manifest(path: Path = REVIEWED_MEGA_MANIFEST) -> list[dict]:
    """Read existing mapped-photo entries from the Reviewing MEGA manifest."""
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{path} has no entries list")
    return [entry for entry in entries if isinstance(entry, dict)]


def append_reviewed_mega_manifest(
    path: Path,
    entries: list[dict],
    remote_root: str = MEGA_REMOTE_ROOT,
) -> dict:
    """Upsert mapped entries by UUID and rewrite the summary."""
    existing = load_reviewed_mega_manifest(path)
    by_uuid: dict[str, dict] = {}
    order: list[str] = []
    for entry in existing:
        uid = normalize_uuid(entry.get("uuid"))
        if not uid:
            continue
        if uid not in by_uuid:
            order.append(uid)
        by_uuid[uid] = entry
    for entry in entries:
        uid = normalize_uuid(entry.get("uuid"))
        if not uid:
            continue
        if uid not in by_uuid:
            order.append(uid)
        by_uuid[uid] = entry

    merged = [by_uuid[uid] for uid in order]
    mapped = [entry for entry in merged if entry.get("status") == "mapped"]
    missing = [entry for entry in merged if entry.get("status") != "mapped"]
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "local_root": "Photos Library",
        "remote_root": remote_root,
        "summary": {
            "local_files": len(merged),
            "mapped": len(mapped),
            "missing": len(missing),
            "matched_by_name_and_key": sum(
                1 for entry in mapped if entry.get("match") == "name+size+mtime"
            ),
            "matched_by_key_only": sum(
                1 for entry in mapped if entry.get("match") == "size+mtime"
            ),
            "matched_by_name_and_size": sum(
                1 for entry in mapped if entry.get("match") == "name+size"
            ),
            "missing_name_exists_with_different_content": sum(
                1
                for entry in missing
                if entry.get("reason") == "name_exists_with_different_content"
            ),
            "missing_not_found_on_mega": sum(
                1
                for entry in missing
                if entry.get("reason") == "not_found_on_mega"
            ),
            "unique_remote_files": len({entry.get("remote") for entry in mapped}),
        },
        "entries": merged,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)
    return manifest


def ensure_window_features(
    window: dict,
    photos: list[dict],
    site_dir: Path,
    backbone: str | None = None,
) -> None:
    """Embed window photos that lack a stored feature vector for this backbone."""
    backbone = backbone or embedding_backbone()
    have = flagged_for_backbone(backbone, EMBED_PREPROCESS)
    uuid_to_path = build_uuid_to_path_index()
    sources: dict[str, Path] = {}
    scores: dict[str, float] = {}
    missing = 0
    for item in photos:
        uid = normalize_uuid(item.get("uuid") or item.get("id"))
        if not uid or uid in have:
            continue
        missing += 1
        entry = uuid_to_path.get(uid)
        resolved = resolve_scorable_image(
            uid,
            path=entry[0] if entry else None,
            uuid_to_path=uuid_to_path,
        )
        source = Path(resolved[0]) if resolved else None
        if source is None or not source.is_file():
            thumb = item.get("thumb")
            candidate = site_dir / str(thumb) if thumb else None
            source = candidate if candidate is not None and candidate.is_file() else None
        if source is None:
            continue
        sources[uid] = source
        score = item.get("score")
        scores[uid] = float(score) if score is not None else 0.0

    embedded = 0
    if sources:
        _, embedded = record_photo_features(
            sources,
            scores,
            window=int(window.get("index") or 0),
            captions=load_captions(),
            backbone=backbone,
        )
    console.print(
        f"[green]✓[/green] Embedded {embedded} new photo features "
        f"({missing - embedded} missing)"
    )


def run_finish(args: argparse.Namespace) -> int:
    console.print("\n[bold blue]PhotoScanner — Finish Review Window[/bold blue]\n")

    site_dir = args.site_dir.expanduser()
    uuids_file = args.uuids_file.expanduser()

    try:
        window, photos = load_window(site_dir)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    try:
        text = uuids_file.read_text()
    except OSError as exc:
        console.print(f"[red]Could not read {uuids_file}: {exc}[/red]")
        return 1

    deletion_uuids = parse_uuid_text(text)

    window_ids = window_photo_ids(photos)
    try:
        deletion_ids, kept_ids = split_window_ids(window_ids, deletion_uuids)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    console.print(
        f"Window [bold]{window.get('index')}/{window.get('total')}[/bold] · "
        f"{window.get('label')}"
    )
    console.print(
        f"Deletions: [red]{len(deletion_ids)}[/red] · "
        f"Kept: [green]{len(kept_ids)}[/green]"
    )

    model_name = args.model or saved_backbone_from_model() or DEFAULT_BACKBONE

    cursor_key = normalize_uuid(window.get("cursor"))
    if not cursor_key:
        console.print(
            "[red]Window data.json has no cursor UUID; cannot pick the scan.[/red]"
        )
        return 1
    full_scan = pick_full_scan(OUTPUT_DIR, window.get("cursor"))
    if full_scan is None:
        console.print(
            f"[red]No scan_results_*.json contains the window cursor "
            f"{cursor_key}.[/red]"
        )
        return 1

    ensure_window_features(window, photos, site_dir, model_name)

    source = f"phone review: {uuids_file.name}"
    final_kept_ids = kept_ids
    if deletion_ids:
        try:
            existing, _ = check_photos_exist(deletion_ids)
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            return 1
        try:
            in_album = get_album_photo_uuids(args.album)
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            return 1
        previously_added = normalize_uuid_set(
            load_feedback_history().get("added_to_album", {}).keys()
        )
        rescued_before = {
            uid
            for uid in deletion_ids
            if uid in existing
            and uid in previously_added
            and uid not in in_album
        }
        missing_before = [uid for uid in deletion_ids if uid not in existing]
        if missing_before:
            record_added_photos(missing_before, source)

        pending_existing = [
            uid for uid in deletion_ids if uid in existing and uid not in rescued_before
        ]
        to_add = [uid for uid in pending_existing if uid not in in_album]
        if to_add:
            added = move_uuids_to_album(
                to_add,
                album_name=args.album,
                source=source,
            )
            if added == 0:
                try:
                    still_there, _ = check_photos_exist(to_add)
                except RuntimeError as exc:
                    console.print(f"[red]{exc}[/red]")
                    return 1
                if still_there:
                    console.print(
                        f"[red]No photos were added to the album; "
                        f"{len(still_there)} marked photos still exist in Photos.[/red]"
                    )
                    return 1
                record_added_photos(to_add, source)
                console.print(
                    "[yellow]Marked photos are already gone; recorded them for Learn.[/yellow]"
                )

        if pending_existing:
            backed_up = Confirm.ask(
                f"Have you backed up these {len(pending_existing)} marked photos to MEGA?",
                default=False,
            )
            if backed_up:
                try:
                    metadata = load_photo_metadata(pending_existing)
                    for item in metadata:
                        item["window"] = window.get("index")
                    remote_files = list_remote_files(MEGA_REMOTE_ROOT)
                    mapped = map_photos_to_mega(
                        metadata, remote_files, MEGA_REMOTE_ROOT
                    )
                    manifest = append_reviewed_mega_manifest(
                        REVIEWED_MEGA_MANIFEST, mapped
                    )
                    destination = upload_backup(
                        REVIEWED_MEGA_MANIFEST,
                        MEGA_BACKUP_DIR,
                        filename=REVIEWED_MEGA_MANIFEST.name,
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    console.print(f"[red]MEGA backup check failed: {exc}[/red]")
                    return 1
                summary = manifest["summary"]
                console.print(
                    f"[green]✓[/green] MEGA mapped {summary['mapped']} · "
                    f"missing {summary['missing']} → {REVIEWED_MEGA_MANIFEST.name} "
                    f"({destination})"
                )
            else:
                console.print("[yellow]Skipped MEGA mapping.[/yellow]")

            confirmed = Confirm.ask(
                f"Deleted those photos from the '{args.album}' album in Photos?",
                default=False,
            )
            if not confirmed:
                console.print("[yellow]Nothing was trained.[/yellow]")
                return 0

            try:
                remaining = get_album_photo_uuids(args.album)
            except RuntimeError as exc:
                console.print(f"[red]{exc}[/red]")
                return 1
            still_marked = remaining & set(deletion_ids)
            if still_marked:
                console.print(
                    f"[red]{len(still_marked)} marked photos remain in the "
                    f"'{args.album}' album.[/red]"
                )
                return 1

        try:
            alive, _ = check_photos_exist(deletion_ids)
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            return 1
        if alive:
            console.print(
                f"[green]Rescued {len(alive)} marked photos that still exist in Photos.[/green]"
            )
        deleted_set = set(deletion_ids) - alive
        final_kept_ids = [uid for uid in window_ids if uid not in deleted_set]
        console.print(
            f"Confirmed deletions: [red]{len(deleted_set)}[/red] · "
            f"Rescues: [green]{len(alive)}[/green]"
        )

    kept_prompt = (
        f"Finished the whole window? Record the {len(final_kept_ids)} photos as kept?"
        if not final_kept_ids or not deletion_ids
        else f"Finished the whole window? Record the other {len(final_kept_ids)} photos as kept?"
    )
    if not Confirm.ask(kept_prompt, default=True):
        console.print(
            "[yellow]Window not marked finished; nothing was trained or exported.[/yellow]"
        )
        return 0
    record_review_kept(final_kept_ids)
    console.print(f"[green]✓[/green] Recorded {len(final_kept_ids)} kept photos")

    learn_cmd = [sys.executable, str(SRC_DIR / "learn_from_feedback.py"), "--yes"]
    if args.album != DEFAULT_ALBUM:
        learn_cmd += ["--album", args.album]
    learn = subprocess.run(learn_cmd, cwd=REPO_ROOT, check=False)
    if learn.returncode != 0:
        console.print(f"[red]Learn failed with exit code {learn.returncode}.[/red]")
        return 1

    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.is_file() else None
    train_cmd = [
        sys.executable,
        str(SRC_DIR / "train_model.py"),
        "--cutoff-date",
        args.cutoff_date,
        "--model",
        model_name,
    ]
    train = subprocess.run(train_cmd, cwd=REPO_ROOT, check=False)
    if train.returncode != 0:
        console.print(f"[red]Train failed with exit code {train.returncode}.[/red]")
        return 1
    new_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.is_file() else None
    if new_mtime is None or (model_mtime is not None and new_mtime <= model_mtime):
        console.print(
            "[red]Train did not update the saved preference model; "
            "not exporting the next window.[/red]"
        )
        return 1

    threshold = recommended_threshold_from_model()
    if threshold is None:
        console.print("[yellow]No calibrated threshold saved; using 0.5.[/yellow]")
        threshold = 0.5

    export_cmd = [
        sys.executable,
        str(SRC_DIR / "export_review_site.py"),
        "--results",
        str(full_scan),
        "--out",
        str(site_dir),
        "--next-window",
        "--threshold",
        f"{threshold:.6f}",
        "--rescore",
        "--push",
        "--squash-history",
    ]
    export = subprocess.run(export_cmd, cwd=REPO_ROOT, check=False)
    if export.returncode != 0:
        console.print(f"[red]Export failed with exit code {export.returncode}.[/red]")
        return 1

    console.print(f"[green]✓[/green] Published the next window from {full_scan.name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Finish a phone review window end to end"
    )
    parser.add_argument(
        "--uuids-file",
        type=Path,
        required=True,
        help="interactivephotoreview Save IDs text file",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=DEFAULT_SITE_DIR,
        help=f"Site repo folder (default: {DEFAULT_SITE_DIR})",
    )
    parser.add_argument(
        "--album",
        type=str,
        default=DEFAULT_ALBUM,
        help=f'Album name (default: "{DEFAULT_ALBUM}")',
    )
    parser.add_argument(
        "--cutoff-date",
        type=str,
        default=DEFAULT_CUTOFF_DATE,
        help=f"Train cutoff date (default: {DEFAULT_CUTOFF_DATE})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Backbone/model tag for Train (default: saved model's backbone)",
    )
    args = parser.parse_args()
    return run_finish(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
        raise SystemExit(130)
