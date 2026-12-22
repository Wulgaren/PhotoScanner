#!/usr/bin/env python3
"""
Crop black, white or blurred bars off the photos selected in Apple Photos.

Finds the bars, shows every crop in the browser, and saves the ones you keep as
Photos edits ("Revert to Original" undoes them). Photos without a clear edge are
listed and left alone.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import sys
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from PIL import Image, ImageOps
from rich.console import Console
from rich.markup import escape
from rich.progress import track

from photo_scanner import photos_edit
from photo_scanner.bar_crop import Box, find_bars
from photo_scanner.paths import SRC_DIR

console = Console()
PAGE = SRC_DIR / "crop_bars.html"
PREVIEW_SIZE = (900, 900)


@dataclass
class Proposal:
    asset: Any
    name: str
    kind: str
    box: Box
    size: tuple[int, int]
    before: bytes
    after: bytes


@dataclass
class Skipped:
    name: str
    reason: str


def preview(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    ImageOps.contain(image, PREVIEW_SIZE).save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def inspect(ids: list[str]) -> tuple[list[Proposal], list[Skipped]]:
    """Look for bars on each selected photo."""
    assets = photos_edit.fetch_assets(ids)
    proposals: list[Proposal] = []
    skipped: list[Skipped] = []
    for photo_id in track(ids, description="Finding bars", console=console):
        asset = assets.get(photo_id)
        if asset is None:
            skipped.append(Skipped(photo_id, "not found in the Photos library"))
            continue
        name = photos_edit.filename(asset)
        reason = photos_edit.unsupported_reason(asset)
        if reason:
            skipped.append(Skipped(name, reason))
            continue
        try:
            image = photos_edit.load_image(asset)
        except RuntimeError as exc:
            skipped.append(Skipped(name, str(exc)))
            continue
        result = find_bars(image)
        if result.box is None:
            skipped.append(Skipped(name, result.reason or "no bars found"))
            continue
        proposals.append(
            Proposal(
                asset, name, result.kind, result.box, image.size,
                preview(image), preview(image.crop(result.box)),
            )
        )
    return proposals, skipped


def render_page(proposals: list[Proposal], skipped: list[Skipped]) -> bytes:
    cards = []
    for i, item in enumerate(proposals):
        width, height = item.size
        left, top, right, bottom = item.box
        inset = (
            f"{top / height:.4%} {1 - right / width:.4%} "
            f"{1 - bottom / height:.4%} {left / width:.4%}"
        )
        name = html.escape(item.name)
        cards.append(
            f'<label class="card"><input type="checkbox" value="{i}" checked>'
            f'<span class="pair"><span class="before"><img src="/before/{i}" alt="{name}, before">'
            f'<i style="inset:{inset}"></i></span>'
            f'<img class="after" src="/after/{i}" alt="{name}, cropped"></span>'
            f'<span class="name">{name}</span><span class="kind">{item.kind} bars</span></label>'
        )
    rows = "".join(
        f"<li><b>{html.escape(s.name)}</b> {html.escape(s.reason)}</li>" for s in skipped
    )
    left_alone = (
        f"<details><summary>{len(skipped)} left alone</summary><ul>{rows}</ul></details>"
        if skipped
        else ""
    )
    page = PAGE.read_text(encoding="utf-8")
    return page.replace("<!--CARDS-->", "".join(cards)).replace("<!--SKIPPED-->", left_alone).encode()


class Review:
    """Hands the browser's choice to the main thread, and the outcome back."""

    def __init__(self, proposals: list[Proposal], skipped: list[Skipped]) -> None:
        self.proposals = proposals
        self.page = render_page(proposals, skipped)
        self.choice: list[int] | None = None
        self.chosen = threading.Event()
        self.outcome: dict[str, Any] = {}
        self.finished = threading.Event()
        self.answered = threading.Event()

    def choose(self, indexes: Any) -> dict[str, Any]:
        """Called by the page with the kept crops; returns once Photos is done."""
        if not isinstance(indexes, list) or not all(
            type(i) is int and 0 <= i < len(self.proposals) for i in indexes
        ):
            raise ValueError("keep must list photo numbers")
        if self.chosen.is_set():
            raise ValueError("already submitted")
        self.choice = sorted(set(indexes))
        self.chosen.set()
        self.finished.wait()
        return self.outcome


def make_handler(review: Review) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", review.page)
                return
            kind, _, index = self.path.strip("/").partition("/")
            if kind in ("before", "after") and index.isdigit() and int(index) < len(review.proposals):
                self.reply(200, "image/jpeg", getattr(review.proposals[int(index)], kind))
                return
            self.reply(404, "text/plain", b"Not found")

        def do_POST(self) -> None:
            host = f"127.0.0.1:{self.server.server_address[1]}"
            # Other websites open in the browser must not be able to trigger edits.
            if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
                self.reply(403, "text/plain", b"Forbidden")
                return
            if self.path != "/crop":
                self.reply(404, "text/plain", b"Not found")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outcome = review.choose(body["keep"])
            except (KeyError, TypeError, ValueError) as exc:
                self.reply(400, "text/plain", str(exc).encode())
                return
            self.reply(200, "application/json", json.dumps(outcome).encode())
            review.answered.set()

        def reply(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def apply_crops(chosen: list[Proposal]) -> dict[str, Any]:
    """Save the chosen crops; report how many landed and what failed."""
    prepared = []
    failed: list[str] = []
    for item in track(chosen, description="Cropping", console=console):
        try:
            prepared.append(photos_edit.prepare_crop(item.asset, item.box, item.size))
        except RuntimeError as exc:
            failed.append(f"{item.name}: {exc}")
    if prepared:
        try:
            photos_edit.commit_crops(prepared)
        except RuntimeError as exc:
            failed.append(f"Photos saved none of the crops: {exc}")
            prepared = []
    return {"cropped": len(prepared), "failed": failed}


def review_in_browser(review: Review, port: int, open_browser: bool) -> dict[str, Any]:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(review))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    console.print(f"Check the crops at [cyan]{url}[/cyan]  [dim]Ctrl+C cancels[/dim]")
    if open_browser:
        webbrowser.open(url)
    try:
        while not review.chosen.wait(0.5):
            pass
        assert review.choice is not None
        try:
            review.outcome = apply_crops([review.proposals[i] for i in review.choice])
        except Exception as exc:
            review.outcome = {"cropped": 0, "failed": [f"Unexpected error: {exc}"]}
            raise
        finally:
            review.finished.set()
            review.answered.wait(5)
        return review.outcome
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766, help="Local port (default 8766)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    try:
        photos_edit.request_access()
        ids = photos_edit.selected_ids()
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return 1
    if not ids:
        console.print("[yellow]Nothing is selected.[/yellow] Select photos in the Photos app, then run this again.")
        return 1

    proposals, skipped = inspect(ids)
    if skipped:
        console.print(f"\n[bold]Left alone: {len(skipped)}[/bold]")
        for item in skipped:
            console.print(f"  {escape(item.name)}  [dim]{escape(item.reason)}[/dim]")
    if not proposals:
        console.print("\nNothing to crop.")
        return 0

    console.print(f"\n[bold]Crops to check: {len(proposals)}[/bold]")
    outcome = review_in_browser(Review(proposals, skipped), args.port, not args.no_open)
    console.print(f"[green]Cropped {outcome['cropped']}.[/green] Undo in Photos: Image → Revert to Original.")
    for line in outcome["failed"]:
        console.print(f"[red]{escape(line)}[/red]")
    return 1 if outcome["failed"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        sys.exit(130)
