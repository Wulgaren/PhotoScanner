"""Helpers for scan-result photos shared by review_gui.py and export_review_site.py."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from photo_scanner.paths import OUTPUT_DIR

console = Console()


def parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def chronological_key(photo: dict) -> tuple:
    """Sort key: dated photos oldest first, ties by score; undated last."""
    when = parse_datetime(photo.get("date"))
    score = photo.get("score")
    score_value = float(score) if score is not None else 0.0
    if when is None:
        return (1, datetime.max.replace(tzinfo=timezone.utc), score_value)
    return (0, when, score_value)


def chronological_photos(photos: list[dict]) -> list[dict]:
    """Dated photos oldest first, with ties ordered by score."""
    dated = [photo for photo in photos if parse_datetime(photo.get("date")) is not None]
    dated.sort(key=chronological_key)
    return dated


def photo_key(photo: dict) -> str:
    uid = (photo.get("uuid") or "").strip().upper()
    if uid:
        return f"u:{uid}"
    return f"p:{photo.get('path') or ''}"


def best_photo_index(photos: list[dict]) -> int:
    """Index of highest-scoring photo (already sorted desc by score in state)."""
    if not photos:
        return 0
    best_i = 0
    best_score = photos[0].get("score")
    if best_score is None:
        best_score = float("-inf")
    for i, p in enumerate(photos):
        score = p.get("score")
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def default_photos_library() -> Path | None:
    guess = Path.home() / "Pictures" / "Photos Library.photoslibrary"
    return guess if guess.exists() else None


def load_photos_library_uuids(library: Path | None = None) -> set[str] | None:
    """
    UUIDs currently in Photos.sqlite (including Recently Deleted).

    Returns None if the library DB cannot be read — caller should skip filtering.
    """
    lib = library or default_photos_library()
    if lib is None:
        return None
    db_path = lib / "database" / "Photos.sqlite"
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT ZUUID FROM ZASSET WHERE ZUUID IS NOT NULL")
            return {str(u).upper() for (u,) in rows if u}
        finally:
            conn.close()
    except sqlite3.Error as exc:
        console.print(f"[yellow]Photos DB unreadable ({exc}); not dropping gone assets[/yellow]")
        return None


def load_latest_results_path() -> Path | None:
    files = sorted(OUTPUT_DIR.glob("scan_results_*.json"), reverse=True)
    return files[0] if files else None


def photos_library_root(path: str | Path) -> Path | None:
    """Return *.photoslibrary root from an originals path, if present."""
    p = Path(path).resolve() if Path(path).exists() else Path(path)
    for parent in [p, *p.parents]:
        if parent.suffix == ".photoslibrary" or parent.name.endswith(".photoslibrary"):
            return parent
    return None


def resolve_readable_image(path: str, uuid: str | None = None) -> Path | None:
    """
    Find a local image file for a scan path.

    Favorites often live in iCloud only — originals missing on disk.
    Fall back to Photos derivatives when present.
    """
    src = Path(path)
    if src.exists() and src.is_file():
        return src

    uid = uuid or src.stem
    if not uid:
        return None

    lib = photos_library_root(path)
    if lib is None:
        # Path may point at a deleted/moved library; try default Pictures location
        guess = Path.home() / "Pictures" / "Photos Library.photoslibrary"
        lib = guess if guess.exists() else None
    if lib is None:
        return None

    folder = uid[0].upper()
    search_dirs = [
        lib / "resources" / "derivatives" / "masters" / folder,
        lib / "resources" / "derivatives" / folder,
        lib / "originals" / folder,
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        # Exact original-style name first, then derivative prefixes
        exact = list(directory.glob(f"{uid}.*"))
        prefixed = [p for p in directory.glob(f"{uid}_*") if p.is_file()]
        # Prefer larger master derivatives over tiny thumbs when both exist
        candidates = exact + sorted(prefixed, key=lambda p: p.stat().st_size, reverse=True)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return None
