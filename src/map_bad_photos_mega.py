#!/usr/bin/env python3
"""
Map every BadPhotos/ file to the copy uploaded under MEGA /Pictures/Other.

MEGA's folder upload merged files into Other, placed desktop-2026-12 files
under Other/untitled folder, and renamed some files on name collisions.
Matching by filename plus (size, modification time) finds the real remote
copy for each local file. Missing files are recorded as missing rather than
paired with an unrelated same-name remote file.

Run each time you want to refresh the manifest:

    python src/map_bad_photos_mega.py
    python src/map_bad_photos_mega.py --no-backup

The manifest is written to .cache/badphotos_mega_map.json (ignored by git)
and uploaded to /Backup/badphotos_mega_map.json on MEGA by default.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import unicodedata
from datetime import datetime
from pathlib import Path

from rich.console import Console

from photo_scanner.paths import BAD_PHOTOS_DIR, CACHE_DIR

console = Console()

DEFAULT_REMOTE_ROOT = "/Pictures/Other"
DEFAULT_BACKUP_DIR = "/Backup"
MANIFEST_FILENAME = "badphotos_mega_map.json"
MANIFEST_PATH = CACHE_DIR / MANIFEST_FILENAME
MEGA_APP_DIR = Path("/Applications/MEGAcmd.app/Contents/MacOS")

LISTING_LINE_RE = re.compile(
    r"^(?P<flags>\S+)\s+(?P<vers>\S+)\s+(?P<size>-|\d+)\s+"
    r"(?P<date>\d{2}[A-Za-z]{3}\d{4} \d{2}:\d{2}:\d{2}) "
    r"(?P<handle>H:\S+) (?P<name>.*)$"
)
DUPLICATE_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|\s+copy|\s+\d+)$", re.IGNORECASE)


def mega_binary(name: str) -> Path:
    """Find a MEGAcmd executable on PATH or inside the macOS app bundle."""
    found = shutil.which(name)
    if found:
        return Path(found)
    candidate = MEGA_APP_DIR / name
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"{name} not found. Install MEGAcmd or add it to PATH."
    )


def run_mega(binary: Path, args: list[str]) -> str:
    """Run a MEGAcmd command and fail loudly on errors."""
    try:
        result = subprocess.run(
            [str(binary), *args],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{binary.name} timed out after 120s") from exc
    if result.returncode != 0 or "cmd ERR" in result.stderr:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{binary.name} failed: {detail}")
    return result.stdout


def list_remote_files(remote_root: str) -> list[dict[str, object]]:
    """Recursively list files under remote_root with path, handle, size and mtime."""
    listing = run_mega(
        mega_binary("mega-ls"),
        ["-l", "--show-handles", "-R", remote_root],
    )
    records: list[dict[str, object]] = []
    folder = remote_root.rstrip("/")
    for line in listing.splitlines():
        match = LISTING_LINE_RE.match(line)
        if match and not match["flags"].startswith("d") and match["size"] != "-":
            date = datetime.strptime(match["date"], "%d%b%Y %H:%M:%S")
            name = match["name"]
            records.append(
                {
                    "path": f"{folder}/{name}",
                    "folder": folder,
                    "name": name,
                    "size": int(match["size"]),
                    "mtime": int(date.timestamp()),
                    "handle": match["handle"],
                }
            )
            continue
        if not match and line.endswith(":"):
            header = line[:-1].lstrip("/")
            if header:
                folder = f"/{header}"
    if not records:
        raise RuntimeError(f"No files found under {remote_root}")
    return records


def normalize_name(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def canonical_name(name: str) -> str:
    """Strip duplicate-copy suffixes like ' (1)', ' copy', ' 2' for similarity."""
    stem, suffix = Path(name).stem, Path(name).suffix
    while True:
        stripped = DUPLICATE_SUFFIX_RE.sub("", stem)
        if stripped == stem:
            break
        stem = stripped
    return normalize_name(stem + suffix)


def folder_matches_local(rel_parts: tuple[str, ...], remote_folder: str, root: str) -> bool:
    is_nested = len(rel_parts) > 1
    is_root_remote = remote_folder.rstrip("/") == root.rstrip("/")
    return is_nested != is_root_remote


def choose_remote(
    local_name: str,
    rel_parts: tuple[str, ...],
    candidates: list[dict[str, object]],
    remote_root: str,
) -> dict[str, object]:
    """Pick the most plausible remote copy among equal size+mtime candidates."""
    local_norm = normalize_name(local_name)
    local_canonical = canonical_name(local_name)

    def score(record: dict[str, object]) -> tuple[object, ...]:
        remote_name = str(record["name"])
        return (
            0 if normalize_name(remote_name) == local_norm else 1,
            0 if canonical_name(remote_name) == local_canonical else 1,
            0 if folder_matches_local(rel_parts, str(record["folder"]), remote_root) else 1,
            -difflib.SequenceMatcher(None, local_norm, normalize_name(remote_name)).ratio(),
            len(remote_name),
            str(record["path"]),
        )

    return min(candidates, key=score)


def build_manifest(local_root: Path, remote_root: str) -> dict[str, object]:
    """Match every local file to a MEGA record by name and (size, mtime)."""
    remote_files = list_remote_files(remote_root)
    by_name: dict[str, list[dict[str, object]]] = {}
    by_key: dict[tuple[int, int], list[dict[str, object]]] = {}
    for record in remote_files:
        by_name.setdefault(normalize_name(str(record["name"])), []).append(record)
        key = (int(record["size"]), int(record["mtime"]))
        by_key.setdefault(key, []).append(record)

    local_files = sorted(
        (path for path in local_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(local_root).as_posix(),
    )
    entries: list[dict[str, object]] = []
    matched_by_name = 0
    matched_by_key = 0
    missing_name_taken = 0
    missing_not_found = 0

    for path in local_files:
        relative = path.relative_to(local_root)
        local_name = path.name
        local_norm = normalize_name(local_name)
        local_key = (path.stat().st_size, int(path.stat().st_mtime))
        same_name = by_name.get(local_norm, [])
        exact = [
            record
            for record in same_name
            if (int(record["size"]), int(record["mtime"])) == local_key
        ]
        if exact:
            chosen = choose_remote(local_name, relative.parts, exact, remote_root)
            match = "name+size+mtime"
            matched_by_name += 1
        elif by_key.get(local_key):
            chosen = choose_remote(
                local_name, relative.parts, by_key[local_key], remote_root
            )
            match = "size+mtime"
            matched_by_key += 1
        else:
            reason = (
                "name_exists_with_different_content"
                if same_name
                else "not_found_on_mega"
            )
            if same_name:
                missing_name_taken += 1
            else:
                missing_not_found += 1
            entries.append(
                {
                    "status": "missing",
                    "local": relative.as_posix(),
                    "local_size": local_key[0],
                    "local_mtime": local_key[1],
                    "remote": None,
                    "reason": reason,
                }
            )
            continue

        entries.append(
            {
                "status": "mapped",
                "local": relative.as_posix(),
                "local_size": local_key[0],
                "local_mtime": local_key[1],
                "remote": chosen["path"],
                "remote_handle": chosen["handle"],
                "remote_size": chosen["size"],
                "remote_mtime": chosen["mtime"],
                "match": match,
            }
        )

    mapped_paths = {
        str(entry["remote"]) for entry in entries if entry["status"] == "mapped"
    }
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "local_root": str(local_root),
        "remote_root": remote_root,
        "summary": {
            "local_files": len(entries),
            "mapped": len(entries) - missing_name_taken - missing_not_found,
            "missing": missing_name_taken + missing_not_found,
            "matched_by_name_and_key": matched_by_name,
            "matched_by_key_only": matched_by_key,
            "missing_name_exists_with_different_content": missing_name_taken,
            "missing_not_found_on_mega": missing_not_found,
            "unique_remote_files": len(mapped_paths),
        },
        "entries": entries,
    }


def upload_backup(
    manifest_path: Path, backup_dir: str, filename: str = MANIFEST_FILENAME
) -> str:
    """Upload the manifest to MEGA, replacing the previous backup copy."""
    destination = f"{backup_dir.rstrip('/')}/{filename}"
    run_mega(mega_binary("mega-put"), [str(manifest_path), destination])
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map BadPhotos/ files to their MEGA /Pictures/Other copies"
    )
    parser.add_argument(
        "--dir",
        default=str(BAD_PHOTOS_DIR),
        help="Local BadPhotos folder (default: BadPhotos/)",
    )
    parser.add_argument(
        "--remote",
        default=DEFAULT_REMOTE_ROOT,
        help=f"MEGA folder that holds the upload (default: {DEFAULT_REMOTE_ROOT})",
    )
    parser.add_argument(
        "--manifest",
        default=str(MANIFEST_PATH),
        help=f"Local manifest path (default: {MANIFEST_PATH})",
    )
    parser.add_argument(
        "--backup-dir",
        default=DEFAULT_BACKUP_DIR,
        help=f"MEGA backup folder (default: {DEFAULT_BACKUP_DIR})",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Write the local manifest only; do not upload it to MEGA",
    )
    args = parser.parse_args()

    local_root = Path(args.dir).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    if not local_root.is_dir():
        console.print(f"[red]Folder not found: {local_root}[/red]")
        raise SystemExit(1)

    console.print("\n[bold blue]PhotoScanner — Map BadPhotos to MEGA[/bold blue]\n")
    console.print(f"Local: [cyan]{local_root}[/cyan]")
    console.print(f"MEGA: [cyan]{args.remote}[/cyan]")
    console.print("Listing MEGA files...")
    try:
        manifest = build_manifest(local_root, args.remote)
    except (FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1) from exc

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(manifest_path)

    summary = manifest["summary"]
    console.print(f"\nLocal files: [cyan]{summary['local_files']:,}[/cyan]")
    console.print(f"Mapped on MEGA: [green]{summary['mapped']:,}[/green]")
    console.print(f"  by name + size + mtime: {summary['matched_by_name_and_key']:,}")
    console.print(f"  by size + mtime (renamed on MEGA): {summary['matched_by_key_only']:,}")
    console.print(f"Missing on MEGA: [yellow]{summary['missing']:,}[/yellow]")
    console.print(
        f"  same name already exists with other content: "
        f"{summary['missing_name_exists_with_different_content']:,}"
    )
    console.print(
        f"  not found under {args.remote}: {summary['missing_not_found_on_mega']:,}"
    )
    console.print(
        f"Unique MEGA files needed: {summary['unique_remote_files']:,}"
    )
    console.print(f"\nManifest: [cyan]{manifest_path}[/cyan]")

    if args.no_backup:
        console.print("[dim]Backup skipped (--no-backup).[/dim]")
        return

    console.print(f"Uploading backup to {args.backup_dir.rstrip('/')}/{MANIFEST_FILENAME}...")
    try:
        destination = upload_backup(manifest_path, args.backup_dir)
    except (FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]Backup upload failed: {exc}[/red]")
        raise SystemExit(1) from exc
    console.print(f"[green]✓[/green] Manifest backed up to [cyan]{destination}[/cyan]")


if __name__ == "__main__":
    main()
