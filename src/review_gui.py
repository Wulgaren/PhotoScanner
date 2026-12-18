#!/usr/bin/env python3
"""
Local review server for photos the model scores below the threshold.

Serves the phone review site's own UI (index.html, app.css, app.js) read-only
from the site folder, plus a small local.js shim for the desktop-only bits. The
queue is chronological and page_size photos are shown at a time, oldest first.
`o` opens the focused photo in Photos; Save adds the marked photos to the
"To Delete" album and records the rest as kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import threading
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, ImageDraw
from rich.console import Console

from export_review_site import (
    eligible_photos,
    format_window_label,
    photos_by_series,
    site_item,
)
from interactive_review import add_photos_to_album
from learn_from_feedback import (
    load_feedback_history,
    normalize_uuid,
    normalize_uuid_set,
    record_added_photos,
    record_review_kept,
)
from photo_scanner.feedback_features import (
    effective_threshold,
    embedding_backbone,
    flagged_for_backbone,
    record_photo_features,
)
from photo_scanner.paths import (
    REPO_ROOT,
    STATIC_DIR,
    THUMB_DIR,
    ensure_data_dirs,
)
from photo_scanner.photos_captions import load_captions
from photo_scanner.review_photos import (
    best_photo_index,
    load_latest_results_path,
    parse_datetime,
    photo_key,
    resolve_readable_image,
)
from photo_scanner.thumbs import EMBED_PREPROCESS, THUMB_MAX

console = Console()

ensure_data_dirs()
PREMARK_MARGIN = 0.1
DEFAULT_SITE_DIR = REPO_ROOT.parent / "interactivephotoreview"


def parse_skip_terms(text: str) -> list[str]:
    """Comma-separated caption tags, lowercased with collapsed whitespace."""
    terms = [_normalize_tag(raw) for raw in (text or "").split(",")]
    return [term for term in terms if term]


def _normalize_tag(text: str) -> str:
    return " ".join((text or "").lower().split())


def caption_matches(caption: str, terms: list[str]) -> bool:
    """True when any ';'-joined caption tag equals or extends a skip term."""
    if not caption:
        return False
    tags = [_normalize_tag(tag) for tag in caption.split(";")]
    for tag in tags:
        if not tag:
            continue
        for term in terms:
            if tag == term or tag.startswith(term + " "):
                return True
    return False


def score_below_threshold(
    photo: dict,
    threshold: float,
    captions: dict[str, str],
    caption_offsets: dict[str, float] | None = None,
) -> bool:
    """True when the photo's score is below its caption-adjusted threshold."""
    score = photo.get("score")
    if score is None:
        return False
    uid = normalize_uuid(photo.get("uuid"))
    effective = effective_threshold(
        threshold, captions.get(uid), caption_offsets or {}
    )
    return float(score) < effective


def build_skip_keys(
    photos: list[dict],
    *,
    terms: list[str],
    captions: dict[str, str],
    decided_uuids: set[str],
    reviewed_through: datetime | None,
) -> dict[str, set[str]]:
    """Photo keys to skip, grouped by reason (a photo may have several)."""
    keys: dict[str, set[str]] = {"caption": set(), "decided": set(), "phone": set()}
    for photo in photos:
        uid = normalize_uuid(photo.get("uuid"))
        if terms and uid:
            caption = captions.get(uid)
            if caption and caption_matches(caption, terms):
                keys["caption"].add(photo_key(photo))
        if decided_uuids and uid and uid in decided_uuids:
            keys["decided"].add(photo_key(photo))
        if reviewed_through is not None:
            when = parse_datetime(photo.get("date"))
            if when is not None and when < reviewed_through:
                keys["phone"].add(photo_key(photo))
    return keys


def phone_reviewed_through(site_dir: Path = DEFAULT_SITE_DIR) -> datetime | None:
    """Last review window end from the phone site's data.json (read-only).

    The end is exclusive: the exporter sets it to the next window's first photo.
    """
    data_path = site_dir / "data.json"
    if not data_path.exists():
        return None
    data = json.loads(data_path.read_text())
    window = data.get("window")
    if not isinstance(window, dict) or not window.get("end"):
        raise ValueError(f"{data_path} has no window.end")
    return parse_datetime(window["end"])


def is_soft_protected(photo: dict, photos_by_series: dict[int, list[dict]]) -> bool:
    """Best-in-series or sole shot — eligible in flat lists but not pre-marked."""
    sid = int(photo["series_id"])
    series = photos_by_series.get(sid, [])
    if len(series) <= 1:
        return True
    best = series[best_photo_index(series)]
    return photo_key(photo) == photo_key(best)


def default_threshold() -> float:
    """Start where Scan/Train calibrated, not at the old fixed 0.5.

    With the MLP head most favorites score high, so the useful starting tier
    is the calibrated flag threshold (fall back to 0.5 when unknown).
    """
    from photo_scanner.feature_extractor import recommended_threshold_from_model

    return recommended_threshold_from_model() or 0.5


def placeholder_thumb(label: str) -> Path:
    """Cached placeholder JPEG when original + derivatives are unavailable."""
    key = hashlib.sha1(f"missing:{label}".encode("utf-8")).hexdigest()
    dest = THUMB_DIR / f"missing_{key}.jpg"
    if dest.exists():
        return dest
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    # Darkroom-style missing plate
    im = Image.new("RGB", (720, 480), (40, 38, 34))
    draw = ImageDraw.Draw(im)
    draw.rectangle((16, 16, 703, 463), outline=(180, 80, 60), width=3)
    sub = (label[:36] + "…") if len(label) > 36 else label
    draw.text((40, 140), "NOT ON DISK", fill=(220, 120, 90))
    draw.text((40, 180), sub, fill=(160, 150, 130))
    draw.text((40, 220), "iCloud / deleted / no derivative", fill=(120, 110, 95))
    im.save(dest, "JPEG", quality=85)
    return dest


def review_thumb_path(path: str, uuid: str | None = None) -> Path:
    """Cached review thumbnail path for a scan photo."""
    key = hashlib.sha1(f"{path}|{uuid or ''}|{THUMB_MAX}".encode("utf-8")).hexdigest()
    return THUMB_DIR / f"{key}.jpg"


def ensure_thumb(path: str, uuid: str | None = None) -> Path | None:
    """Create or return cached thumbnail; derivative fallback; placeholder last."""
    dest = review_thumb_path(path, uuid)
    if dest.exists():
        return dest

    src = resolve_readable_image(path, uuid=uuid)
    if src is None:
        return placeholder_thumb(uuid or Path(path).name)

    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((THUMB_MAX, THUMB_MAX), Image.Resampling.LANCZOS)
            im.save(dest, "JPEG", quality=82, optimize=True)
        return dest
    except Exception:
        return placeholder_thumb(uuid or Path(path).name)


def open_in_photos(uuid: str) -> bool:
    """Reveal a photo in the Photos app by UUID when filesystem path is gone."""
    if not uuid:
        return False
    script = f'''
    tell application "Photos"
        activate
        try
            set theItem to media item id "{uuid}"
            spotlight theItem
            return "ok"
        on error
            return "missing"
        end try
    end tell
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
            text=True,
        )
        return result.returncode == 0 and "ok" in (result.stdout or "")
    except Exception:
        return False


def embed_missing(photos: list[dict], captions: dict[str, str] | None = None) -> None:
    """Store a feature vector for committed photos that lack one.

    Only missing UUIDs are embedded, so existing vectors (which may carry the
    phone site's window tags) are never rewritten.
    """
    have = flagged_for_backbone(embedding_backbone(), EMBED_PREPROCESS)
    sources: dict[str, Path] = {}
    scores: dict[str, float] = {}
    missing = 0
    no_source = 0
    for photo in photos:
        uid = normalize_uuid(photo.get("uuid"))
        if not uid or uid in have:
            continue
        missing += 1
        source = resolve_readable_image(
            photo.get("path") or "", uuid=photo.get("uuid")
        )
        if source is None:
            thumb = review_thumb_path(photo.get("path") or "", photo.get("uuid"))
            source = thumb if thumb.is_file() else None
        if source is None:
            no_source += 1
            continue
        sources[uid] = source
        score = photo.get("score")
        scores[uid] = float(score) if score is not None else 0.0

    if not missing:
        return
    embedded = 0
    if sources:
        _, embedded = record_photo_features(
            sources, scores, window=None, captions=captions
        )
    console.print(
        f"[dim]Embedded {embedded}/{missing} new photos "
        f"({no_source} with no image)[/dim]"
    )


def inject_local_script(index_html: str, fingerprint: str) -> str:
    """Insert the local shim and fingerprint before the site's app.js."""
    tag = '<script src="app.js"></script>'
    if tag not in index_html:
        raise ValueError(
            'site index.html has no <script src="app.js"></script> tag'
        )
    payload = json.dumps({"fingerprint": fingerprint})
    insert = (
        f'<script>window.PHOTOSCANNER_LOCAL = {payload};</script>\n'
        '  <script src="local.js"></script>\n'
        '  <script src="app.js"></script>'
    )
    return index_html.replace(tag, insert)


class LocalReview:
    """Photos left to review this run; the first page_size form the window the site UI shows."""

    def __init__(
        self,
        queue: list[dict],
        series: dict[int, list[dict]],
        *,
        threshold: float,
        page_size: int,
        captions: dict[str, str],
        caption_offsets: dict[str, float] | None = None,
        results_path: Path,
        scan_date: str,
    ):
        self.queue = queue
        self.series = series
        self.threshold = threshold
        self.page_size = max(1, int(page_size))
        self.captions = captions
        self.caption_offsets = caption_offsets or {}
        self.results_path = results_path
        self.scan_date = scan_date
        self._lock = threading.Lock()

    def _window_photos(self) -> list[dict]:
        return self.queue[: self.page_size]

    def window_photos(self) -> list[dict]:
        with self._lock:
            return list(self._window_photos())

    def _fingerprint(self) -> str:
        keys = [normalize_uuid(photo.get("uuid")) for photo in self._window_photos()]
        return hashlib.sha1("\n".join(keys).encode("utf-8")).hexdigest()[:12]

    def fingerprint(self) -> str:
        """Id of the current window: a fresh window drops old marks, and Save
        from a tab showing an older window is rejected."""
        with self._lock:
            return self._fingerprint()

    def data(self) -> dict:
        """Build the data.json payload the site UI reads."""
        with self._lock:
            window_photos = self._window_photos()
            if window_photos:
                start = window_photos[0].get("date")
                end = window_photos[-1].get("date")
                start_dt = parse_datetime(start)
                end_dt = parse_datetime(end)
                label = (
                    format_window_label(start_dt, end_dt + timedelta(days=1))
                    if start_dt is not None and end_dt is not None
                    else None
                )
            else:
                start = end = label = None
            photos = []
            for photo in window_photos:
                uid = normalize_uuid(photo.get("uuid"))
                premark = (
                    not is_soft_protected(photo, self.series)
                    and score_below_threshold(
                        photo,
                        self.threshold - PREMARK_MARGIN,
                        self.captions,
                        self.caption_offsets,
                    )
                )
                photos.append(
                    site_item(
                        photo,
                        self.series,
                        self.captions,
                        thumb=f"thumbs/{uid}.jpg",
                        default_delete=premark,
                    )
                )
            total = max(1, ceil(len(self.queue) / self.page_size))
            return {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "scan_date": self.scan_date,
                "results_file": self.results_path.name,
                "threshold": self.threshold,
                "window": {
                    "index": 1,
                    "total": total,
                    "size": self.page_size,
                    "start": start,
                    "end": end,
                    "label": label,
                },
                "count": len(photos),
                "photos": photos,
            }

    def photo_for(self, uuid: str) -> dict | None:
        """Window photo with this normalized UUID, else None."""
        key = normalize_uuid(uuid)
        with self._lock:
            for photo in self._window_photos():
                if normalize_uuid(photo.get("uuid")) == key:
                    return photo
        return None

    def save(self, fingerprint: str, reviewed_ids: list[str], delete_ids: list[str]) -> dict:
        """Commit the reviewed window: deletes to the album, the rest as kept."""
        with self._lock:
            if fingerprint != self._fingerprint():
                return {
                    "ok": False,
                    "error": "This group changed since the page loaded; reload and save again",
                }
            window = self._window_photos()
            by_uuid = {normalize_uuid(p.get("uuid")): p for p in window}
            reviewed_set = {normalize_uuid(i) for i in reviewed_ids if normalize_uuid(i)}
            delete_set = {normalize_uuid(i) for i in delete_ids if normalize_uuid(i)}
            if not reviewed_set:
                return {"ok": False, "error": "Nothing reviewed"}
            unknown = reviewed_set - set(by_uuid)
            if unknown:
                return {
                    "ok": False,
                    "error": f"Not in this window: {', '.join(sorted(unknown))}",
                }
            if not delete_set <= reviewed_set:
                return {
                    "ok": False,
                    "error": "Delete list is not part of the reviewed photos",
                }

            reviewed = [
                p for p in window if normalize_uuid(p.get("uuid")) in reviewed_set
            ]
            embed_missing(reviewed, self.captions)

            delete_uuids = [
                normalize_uuid(p.get("uuid"))
                for p in reviewed
                if normalize_uuid(p.get("uuid")) in delete_set
            ]
            if delete_uuids:
                ok = add_photos_to_album(delete_uuids, "To Delete")
                if not ok:
                    return {
                        "ok": False,
                        "error": "Could not add photos to To Delete",
                    }
                record_added_photos(delete_uuids, str(self.results_path))

            kept = [
                p for p in reviewed
                if normalize_uuid(p.get("uuid")) not in delete_set
            ]
            kept_uuids = [normalize_uuid(p.get("uuid")) for p in kept]
            if kept_uuids:
                record_review_kept(kept_uuids)

            self.queue = [
                p for p in self.queue
                if normalize_uuid(p.get("uuid")) not in reviewed_set
            ]
            return {
                "ok": True,
                "deleted": len(delete_uuids),
                "kept": len(kept),
                "remaining": len(self.queue),
            }


# Global state set in main()
STATE: LocalReview | None = None
SITE_DIR: Path = DEFAULT_SITE_DIR


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "PhotoScannerReview/2.0"

    def log_message(self, fmt: str, *args) -> None:
        # Quiet default access logs; errors still useful via console on failures
        if args and len(args) >= 2 and str(args[1]).startswith("4"):
            console.print(f"[dim]{self.address_string()} {fmt % args}[/dim]")

    def _send(
        self,
        code: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        self._send(200, path.read_bytes(), content_type)

    def _local_host(self) -> bool:
        """Only answer requests addressed to this loopback server (blocks DNS rebinding)."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self) -> None:
        if not self._local_host():
            self._send_json(403, {"error": "Forbidden"})
            return
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            assert STATE is not None
            html = (SITE_DIR / "index.html").read_text()
            body = inject_local_script(html, STATE.fingerprint()).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/app.css":
            self._serve_file(SITE_DIR / "app.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._serve_file(
                SITE_DIR / "app.js", "application/javascript; charset=utf-8"
            )
            return
        if path == "/local.js":
            self._serve_file(
                STATIC_DIR / "local.js", "application/javascript; charset=utf-8"
            )
            return
        if path == "/data.json":
            assert STATE is not None
            self._send_json(200, STATE.data())
            return
        if path.startswith("/thumbs/") and path.endswith(".jpg"):
            assert STATE is not None
            uuid = unquote(path[len("/thumbs/"):-len(".jpg")])
            photo = STATE.photo_for(uuid)
            if photo is None:
                self._send_json(403, {"error": "Forbidden"})
                return
            thumb = ensure_thumb(
                photo.get("path") or "", uuid=photo.get("uuid")
            )
            if thumb is None:
                self._send_json(404, {"error": "Thumb failed"})
                return
            self._send(
                200,
                thumb.read_bytes(),
                "image/jpeg",
                cache_control="public, max-age=86400",
            )
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        assert STATE is not None
        # A JSON content type forces a CORS preflight, which this server never
        # approves, so other web pages cannot post here.
        content_type = self.headers.get("Content-Type") or ""
        if not self._local_host() or not content_type.startswith("application/json"):
            self._send_json(403, {"ok": False, "error": "Forbidden"})
            return
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
        except json.JSONDecodeError:
            self._send_json(400, {"ok": False, "error": "Invalid JSON"})
            return

        if path == "/api/open":
            uuid = payload.get("uuid")
            photo = STATE.photo_for(uuid or "")
            if photo is None:
                self._send_json(403, {"ok": False, "error": "Forbidden"})
                return
            if not open_in_photos(normalize_uuid(photo.get("uuid"))):
                self._send_json(502, {"ok": False, "error": "Photos could not find this photo"})
                return
            self._send_json(200, {"ok": True})
            return
        if path == "/api/save":
            reviewed = list(payload.get("reviewed") or [])
            delete = list(payload.get("delete") or [])
            try:
                result = STATE.save(str(payload.get("fingerprint") or ""), reviewed, delete)
            except Exception as exc:
                console.print_exception()
                self._send_json(
                    500, {"ok": False, "error": f"Save failed: {exc}"}
                )
                return
            self._send_json(200 if result.get("ok") else 400, result)
            return

        self._send_json(404, {"ok": False, "error": "Not found"})


def main() -> None:
    global STATE, SITE_DIR

    parser = argparse.ArgumentParser(
        description="Local review of photos below the threshold (phone-site UI)"
    )
    parser.add_argument("--results", type=str, default=None, help="Path to scan results JSON")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Score threshold (default: Train's auto-calibrated value, else 0.5)",
    )
    parser.add_argument(
        "--include-unflagged",
        action="store_true",
        help="Also queue photos at or above the threshold, for auditing recall",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="Photos shown per window (default 1000)",
    )
    parser.add_argument(
        "--skip-captions",
        type=str,
        default="",
        help="Comma-separated caption tags; matching photos are skipped",
    )
    parser.add_argument(
        "--site-dir",
        type=str,
        default=str(DEFAULT_SITE_DIR),
        help=f"Phone review site folder (default: {DEFAULT_SITE_DIR})",
    )
    parser.add_argument("--port", type=int, default=8765, help="Local port (default 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()
    threshold = args.threshold if args.threshold is not None else default_threshold()

    console.print("\n[bold blue]PhotoScanner — Review[/bold blue]\n")

    if args.results:
        results_path = Path(args.results)
    else:
        results_path = load_latest_results_path()
        if not results_path:
            console.print("[red]No scan results found. Run ./photoscanner.sh (Scan) first.[/red]")
            return

    if not results_path.exists():
        console.print(f"[red]Results file not found: {results_path}[/red]")
        return

    site_dir = Path(args.site_dir).expanduser().resolve()
    index_path = site_dir / "index.html"
    if not index_path.is_file() or not (site_dir / "app.js").is_file():
        console.print(
            f"[red]Site app missing under {site_dir}.[/red] "
            "It needs index.html and app.js."
        )
        raise SystemExit(1)
    try:
        inject_local_script(index_path.read_text(), "check")
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1)

    console.print(f"Loading [cyan]{results_path}[/cyan] ...")
    with open(results_path) as f:
        results = json.load(f)

    console.print(f"Scan date: {results.get('scan_date', 'unknown')}")
    console.print(f"Photos: {results.get('total_photos', len(results.get('photos', [])))}")
    console.print(f"Threshold: [cyan]{threshold}[/cyan]  page-size: {args.page_size}")

    photos = eligible_photos(results)
    terms = parse_skip_terms(args.skip_captions)
    captions = load_captions()
    from photo_scanner.feature_extractor import caption_offsets_from_model

    caption_offsets = caption_offsets_from_model()

    history = load_feedback_history()
    decided_uuids = normalize_uuid_set(history.get("added_to_album") or {})
    decided_uuids |= normalize_uuid_set(history.get("rescued") or [])
    reviewed_through = phone_reviewed_through(site_dir)

    below = [
        photo
        for photo in photos
        if args.include_unflagged
        or score_below_threshold(photo, threshold, captions, caption_offsets)
    ]
    skip = build_skip_keys(
        below,
        terms=terms,
        captions=captions,
        decided_uuids=decided_uuids,
        reviewed_through=reviewed_through,
    )
    below_keys = {photo_key(photo) for photo in below}
    console.print(
        f"[dim]Skip captions: {len(skip['caption'] & below_keys)} photos below {threshold}[/dim]"
    )
    console.print(
        f"[dim]Skip decided: {len(skip['decided'] & below_keys)} photos below {threshold}[/dim]"
    )
    console.print(
        f"[dim]Skip phone-reviewed: {len(skip['phone'] & below_keys)} photos below {threshold}[/dim]"
    )
    skip_keys = set().union(*skip.values())
    queue = [photo for photo in below if photo_key(photo) not in skip_keys]

    series = photos_by_series(photos)

    STATE = LocalReview(
        queue,
        series,
        threshold=threshold,
        page_size=args.page_size,
        captions=captions,
        caption_offsets=caption_offsets,
        results_path=results_path,
        scan_date=str(results.get("scan_date") or "unknown"),
    )
    SITE_DIR = site_dir

    total_groups = max(1, ceil(len(queue) / STATE.page_size))
    window_count = min(STATE.page_size, len(queue))
    console.print(
        f"Group [bold]1[/bold] of {total_groups}: {window_count} photos "
        f"({len(queue)} left in total)"
    )

    server = ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler)
    url = f"http://127.0.0.1:{args.port}/"
    console.print(f"\n[green]Serving[/green] {url}")
    console.print(
        "[dim]Keys: same as the phone site · o open in Photos · "
        "Shift+S or Save adds marked photos to To Delete[/dim]"
    )
    console.print("[dim]Ctrl+C to stop server[/dim]\n")

    if not args.no_open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Server stopped.[/yellow]")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
