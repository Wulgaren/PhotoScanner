#!/usr/bin/env python3
"""
Learn from user feedback by checking which photos were rescued from the 'To Delete' album.
Photos that were removed from the album are considered "good" and added to training.
"""

import json
import re
import subprocess
from pathlib import Path
from datetime import datetime
import argparse
from rich.console import Console
import pickle

from photo_scanner.paths import CACHE_DIR, OUTPUT_DIR, ensure_data_dirs

console = Console()

ensure_data_dirs()
FEEDBACK_FILE = CACHE_DIR / 'feedback_history.json'


def normalize_uuid(uuid) -> str:
    """
    Normalize Photos UUIDs for comparison.
    AppleScript often returns ids like 'UUID/L0/001'; history/scan use bare UUID.
    """
    if not uuid:
        return ""
    return str(uuid).strip().split("/", 1)[0].upper()


_IGNORED_ID_TOKENS = {
    "id",
    "ids",
    "uuid",
    "uuids",
    "uid",
    "uids",
    "photo",
    "photos",
    "true",
    "false",
    "null",
}


def parse_uuid_text(text: str) -> list[str]:
    """
    Parse UUIDs pasted from the phone review save sheet.

    Accepts one per line, comma/space separated, a JSON array, or a JSON object
    with an ids/uuids key. Comments starting with # are ignored. Order is kept.
    """
    if not text:
        return []

    values: list[str] = []
    parsed = None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass

    def collect(value) -> None:
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            for entry in value:
                collect(entry)
        elif isinstance(value, dict):
            preferred = [
                value[key]
                for key in ("ids", "uuids", "uids", "uuid", "id")
                if key in value
            ]
            for entry in preferred or list(value.values()):
                collect(entry)

    if parsed is not None:
        collect(parsed)
    else:
        cleaned = "\n".join(
            line.split("#", 1)[0] for line in text.splitlines()
        )
        # Deliberately split on quotes/brackets too, but not "/" so
        # AppleScript ids such as UUID/L0/001 stay one token.
        values = [
            token
            for token in re.split(r"[,\s;\[\]{}()\"':]+", cleaned)
            if token
        ]

    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = normalize_uuid(value)
        if not key or key.lower() in _IGNORED_ID_TOKENS:
            continue
        if key.isdigit():
            continue
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def normalize_uuid_set(uuids) -> set:
    """Normalize an iterable of UUIDs, dropping empties."""
    return {normalize_uuid(u) for u in uuids if normalize_uuid(u)}


def get_album_photo_uuids(album_name: str) -> set:
    """Get all photo UUIDs currently in an album (normalized bare form)."""
    script = f'''
    tell application "Photos"
        if not (exists album "{album_name}") then
            return ""
        end if
        set theAlbum to album "{album_name}"
        set uuidList to {{}}
        repeat with theItem in media items of theAlbum
            set end of uuidList to id of theItem
        end repeat
        set AppleScript's text item delimiters to ","
        return uuidList as text
    end tell
    '''
    
    try:
        result = subprocess.run(
            ['osascript', '-e', script],
            check=True, capture_output=True, text=True
        )
        uuid_text = result.stdout.strip()
        if not uuid_text:
            return set()
        return normalize_uuid_set(uuid_text.split(','))
    except (subprocess.CalledProcessError, OSError) as e:
        detail = getattr(e, "stderr", None) or str(e)
        raise RuntimeError(f"Error reading album '{album_name}': {detail}") from e


def check_photos_exist(uuids: list) -> tuple[set, set]:
    """
    Check which photos still exist in the library.
    Returns (existing_uuids, deleted_uuids) with normalized bare UUIDs.
    """
    if not uuids:
        return set(), set()

    normalized = [normalize_uuid(u) for u in uuids]
    normalized = [u for u in normalized if u]
    if not normalized:
        return set(), set()

    existing = set()

    # Check in batches to avoid AppleScript limits
    batch_size = 50
    for i in range(0, len(normalized), batch_size):
        batch = normalized[i:i + batch_size]
        uuid_list = ', '.join(f'"{uuid}"' for uuid in batch)

        script = f'''
        tell application "Photos"
            set uuidList to {{{uuid_list}}}
            set existingList to {{}}
            repeat with theUUID in uuidList
                try
                    set theItem to media item id theUUID
                    set end of existingList to theUUID as text
                end try
            end repeat
            set AppleScript's text item delimiters to ","
            return existingList as text
        end tell
        '''

        try:
            result = subprocess.run(
                ['osascript', '-e', script],
                check=True, capture_output=True, text=True
            )
            existing_text = result.stdout.strip()
            if existing_text:
                existing.update(normalize_uuid_set(existing_text.split(',')))
        except (subprocess.CalledProcessError, OSError) as e:
            detail = getattr(e, "stderr", None) or str(e)
            raise RuntimeError(f"Error checking photos in library: {detail}") from e

    wanted = set(normalized)
    deleted = wanted - existing
    return existing, deleted


def load_feedback_history() -> dict:
    """Load history of photos we've added to the To Delete album."""
    if FEEDBACK_FILE.exists():
        with open(FEEDBACK_FILE) as f:
            return json.load(f)
    return {'added_to_album': {}, 'rescued': [], 'confirmed_delete': []}


def save_feedback_history(history: dict):
    """Save feedback history."""
    CACHE_DIR.mkdir(exist_ok=True)
    with open(FEEDBACK_FILE, 'w') as f:
        json.dump(history, f, indent=2, default=str)


def record_added_photos(uuids: list, scan_file: str):
    """Record that these photos were added to To Delete album."""
    history = load_feedback_history()
    timestamp = datetime.now().isoformat()
    
    for uuid in uuids:
        key = normalize_uuid(uuid)
        if not key:
            continue
        if key not in history['added_to_album']:
            history['added_to_album'][key] = {
                'added_date': timestamp,
                'scan_file': scan_file,
            }
    
    save_feedback_history(history)
    console.print(f"[dim]Recorded {len(uuids)} photos in feedback history[/dim]")


def check_feedback(album_name: str = "To Delete", assume_yes: bool = False):
    """
    Check which photos were rescued from the album.
    Rescued photos = user decided they're good.
    """
    console.print("\n[bold blue]📸 PhotoScanner - Learn from Feedback[/bold blue]\n")
    
    # Load history of what we added
    history = load_feedback_history()
    added_photos = history.get('added_to_album', {})
    
    if not added_photos:
        console.print("[yellow]No feedback history found.[/yellow]")
        console.print("[dim]Run ./photoscanner.sh (Move to album) first, then remove good photos from the album.[/dim]")
        return
    
    console.print(f"Photos previously added to '{album_name}': {len(added_photos)}")
    
    # Get current photos in album (normalized)
    console.print(f"Checking current '{album_name}' album...")
    current_in_album = get_album_photo_uuids(album_name)
    console.print(f"Photos currently in album: {len(current_in_album)}")
    
    # Normalize history keys so AppleScript '/L0/001' ids match scan UUIDs
    added_uuids = normalize_uuid_set(added_photos.keys())
    not_in_album = added_uuids - current_in_album
    still_in_album = added_uuids & current_in_album
    
    previously_rescued = normalize_uuid_set(history.get('rescued', []))
    previously_deleted = normalize_uuid_set(history.get('confirmed_delete', []))
    
    # Only check photos we haven't processed before
    to_check = not_in_album - previously_rescued - previously_deleted
    
    if to_check:
        console.print(f"Checking if {len(to_check)} photos still exist in library...")
        existing, deleted = check_photos_exist(list(to_check))
        new_rescued = existing  # Still exists but not in album = rescued
        new_deleted = deleted   # No longer exists = was deleted
    else:
        new_rescued = set()
        new_deleted = set()
    
    # Photos still in album are pending review - don't count as good or bad yet
    pending_review = still_in_album - previously_deleted
    
    console.print(f"\n[bold]Results:[/bold]")
    console.print(f"  • Rescued (you kept them): [green]{len(new_rescued)}[/green]")
    console.print(f"  • Still in album (pending review): [yellow]{len(pending_review)}[/yellow]")
    console.print(f"  • Already deleted (bad): [red]{len(new_deleted)}[/red]")
    console.print(f"  • Previously processed: {len(previously_rescued) + len(previously_deleted)}")
    
    # Only count deleted photos as bad - photos still in album are pending review
    all_new_bad = new_deleted
    
    if not new_rescued and not all_new_bad:
        if pending_review:
            console.print(f"\n[yellow]No new feedback to process ({len(pending_review)} photos still pending review in album).[/yellow]")
        else:
            console.print("\n[yellow]No new feedback to process.[/yellow]")
        return
    
    # Show summary
    if new_rescued:
        console.print(f"\n[green]Rescued photos ({len(new_rescued)}) - will be positive examples[/green]")
        for uuid in list(new_rescued)[:5]:
            console.print(f"  [dim]{uuid}[/dim]")
        if len(new_rescued) > 5:
            console.print(f"  [dim]... and {len(new_rescued) - 5} more[/dim]")
    
    if all_new_bad:
        console.print(f"\n[red]Deleted photos ({len(all_new_bad)}) - will be negative examples[/red]")
        for uuid in list(all_new_bad)[:5]:
            console.print(f"  [dim]{uuid}[/dim]")
        if len(all_new_bad) > 5:
            console.print(f"  [dim]... and {len(all_new_bad) - 5} more[/dim]")
    
    if pending_review:
        console.print(f"\n[yellow]Skipping {len(pending_review)} photos still in '{album_name}' (pending review)[/yellow]")
    
    # Confirm learning
    console.print(f"\n[bold]Training update:[/bold]")
    if new_rescued:
        console.print(f"  • [green]+{len(new_rescued)} positive examples[/green] (rescued)")
    if all_new_bad:
        console.print(f"  • [red]+{len(all_new_bad)} negative examples[/red] (deleted)")
    
    if not assume_yes:
        response = input("\nApply feedback? [y/N]: ").strip().lower()
        if response != 'y':
            console.print("[yellow]Cancelled[/yellow]")
            return
    
    # Update history - only mark rescued and deleted, not pending (store bare UUIDs)
    history['rescued'].extend(sorted(new_rescued))
    history['confirmed_delete'].extend(sorted(all_new_bad))
    save_feedback_history(history)
    
    # Save for training
    if new_rescued:
        add_rescued_to_training(new_rescued, added_photos)
        console.print(f"[green]✓[/green] Added {len(new_rescued)} rescued photos as positive examples")
    
    if all_new_bad:
        add_bad_to_training(all_new_bad, added_photos)
        console.print(f"[red]✓[/red] Added {len(all_new_bad)} deleted photos as negative examples")
    
    console.print("\n[bold]Next steps:[/bold]")
    console.print("  1. Run [cyan]./photoscanner.sh[/cyan] (Train) to retrain with feedback")
    console.print("  2. Run [cyan]./photoscanner.sh[/cyan] (Scan) to rescan with the improved model")


def add_rescued_to_training(rescued_uuids: set, added_photos: dict = None):
    """Add rescued photos to the positive training examples. Returns count newly added."""
    
    # Save rescued UUIDs for training to pick up
    rescued_file = CACHE_DIR / 'rescued_photos.json'
    existing_rescued = []
    if rescued_file.exists():
        with open(rescued_file) as f:
            existing_rescued = json.load(f)
    
    existing_norm = normalize_uuid_set(existing_rescued)
    added = 0
    for uuid in rescued_uuids:
        key = normalize_uuid(uuid)
        if key and key not in existing_norm:
            existing_rescued.append(key)
            existing_norm.add(key)
            added += 1
    
    with open(rescued_file, 'w') as f:
        json.dump(existing_rescued, f, indent=2)
    
    console.print(f"[dim]Saved {len(existing_rescued)} total rescued photos for training[/dim]")
    return added


def record_review_kept(uuids) -> int:
    """
    Persist review-kept UUIDs for training and feedback history.
    Returns number of newly added training positives.
    """
    keys = normalize_uuid_set(uuids)
    if not keys:
        return 0

    added = add_rescued_to_training(keys)

    history = load_feedback_history()
    existing = normalize_uuid_set(history.get("rescued", []))
    history.setdefault("rescued", [])
    for key in sorted(keys - existing):
        history["rescued"].append(key)
    save_feedback_history(history)

    return added


def add_bad_to_training(bad_uuids: set, added_photos: dict):
    """Add bad photos (from feedback) as negative training examples."""
    
    # Save bad UUIDs for training to pick up
    bad_file = CACHE_DIR / 'feedback_bad_photos.json'
    existing_bad = []
    if bad_file.exists():
        with open(bad_file) as f:
            existing_bad = json.load(f)
    
    existing_norm = normalize_uuid_set(existing_bad)
    for uuid in bad_uuids:
        key = normalize_uuid(uuid)
        if key and key not in existing_norm:
            existing_bad.append(key)
            existing_norm.add(key)
    
    with open(bad_file, 'w') as f:
        json.dump(existing_bad, f, indent=2)
    
    console.print(f"[dim]Saved {len(existing_bad)} total bad photos for training[/dim]")


def main():
    parser = argparse.ArgumentParser(
        description='Learn from feedback - rescued photos become positive training examples'
    )
    parser.add_argument('--album', type=str, default='To Delete',
                       help='Album name to check (default: "To Delete")')
    parser.add_argument('--yes', action='store_true',
                       help='Apply the feedback without asking for confirmation')

    args = parser.parse_args()

    try:
        check_feedback(album_name=args.album, assume_yes=args.yes)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
