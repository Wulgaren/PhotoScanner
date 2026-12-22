"""Find black, white or blurred bars around a picture."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]

WORK_SIZE = 1000  # long side used for detection
MIN_BAR = 0.01  # thinner edges are not worth a crop
MIN_BLUR_BAR = 0.03
MIN_KEPT = 0.2  # share of each axis that must survive a crop
SOLID_TOLERANCE = 14
EDGE_STEP = 10
SURE_EDGE = 0.35  # share of the bar's length that shows a clean straight edge
MAYBE_EDGE = 0.2
SURE_BLUR = 0.4  # bar detail relative to picture detail
MAYBE_BLUR = 0.6
SURE_COPY = 0.75  # how closely the bars match an enlarged copy of the picture
MAYBE_COPY = 0.5


@dataclass(frozen=True)
class BarResult:
    """status is "crop" (box is set), "none", or "unsure" (reason is set)."""

    status: str
    box: Box | None = None
    kind: str = ""
    reason: str = ""


def find_bars(image: Image.Image) -> BarResult:
    """Return the crop, in image pixels, that removes the bars around a picture."""
    rgb = image.convert("RGB")
    scale = min(1.0, WORK_SIZE / max(rgb.size))
    size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    pixels = np.asarray(rgb.resize(size, Image.Resampling.BOX), dtype=np.float32)

    result = _find_solid(pixels)
    if result.status == "none":
        result = _find_blurred(pixels)
    if result.box is None:
        return result
    return BarResult("crop", _to_image_pixels(result.box, size, rgb.size), result.kind)


def _find_solid(pixels: np.ndarray) -> BarResult:
    height, width = pixels.shape[:2]
    top, bottom, left, right = 0, height, 0, width
    kinds: set[str] = set()
    # Second pass catches side bars that only become uniform once top/bottom are gone.
    for _ in range(2):
        for side in ("top", "bottom", "left", "right"):
            view = _from_side(pixels[top:bottom, left:right], side)
            depth, kind, edge = _solid_depth(view)
            if depth < MIN_BAR * len(view):
                continue
            if depth > (1 - MIN_KEPT) * len(view):
                return BarResult("unsure", reason="almost entirely one colour")
            if edge < 0.5:
                return BarResult("unsure", reason=f"{kind} edge without a clear line")
            kinds.add(kind)
            if side == "top":
                top += depth
            elif side == "bottom":
                bottom -= depth
            elif side == "left":
                left += depth
            else:
                right -= depth
    if not kinds:
        return BarResult("none")
    if bottom - top < MIN_KEPT * height or right - left < MIN_KEPT * width:
        return BarResult("unsure", reason="almost entirely one colour")
    return BarResult("crop", (left, top, right, bottom), " + ".join(sorted(kinds)))


def _from_side(pixels: np.ndarray, side: str) -> np.ndarray:
    """Rotate so the given side becomes the first rows."""
    if side in ("left", "right"):
        pixels = pixels.swapaxes(0, 1)
    return pixels[::-1] if side in ("bottom", "right") else pixels


def _solid_depth(view: np.ndarray) -> tuple[int, str, float]:
    """Rows of solid black/white from the top, and how clean the edge below them is."""
    colour = np.median(view[:2].reshape(-1, 3), axis=0)
    if colour.max() <= 40:
        kind = "black"
    elif colour.min() >= 225:
        kind = "white"
    else:
        return 0, "", 0.0
    distance = np.abs(view - colour).max(axis=2)
    solid = np.percentile(distance, 98, axis=1) <= SOLID_TOLERANCE
    depth = len(solid) if solid.all() else int(np.argmin(solid))
    beyond = distance[min(depth + 2, len(view) - 1)]
    return depth, kind, float((beyond > 25).mean())


def _find_blurred(pixels: np.ndarray) -> BarResult:
    rows = _blurred_depth(pixels)
    columns = _blurred_depth(pixels.swapaxes(0, 1))
    height, width = pixels.shape[:2]
    if rows[0] == "crop" and columns[0] == "crop":
        return BarResult("unsure", reason="blur on every side")
    if rows[0] == "crop":
        return BarResult("crop", (0, rows[1], width, rows[2]), "blurred")
    if columns[0] == "crop":
        return BarResult("crop", (columns[1], 0, columns[2], height), "blurred")
    if "unsure" in (rows[0], columns[0]):
        return BarResult("unsure", reason="possible blurred bars, edge unclear")
    return BarResult("none")


def _blurred_depth(pixels: np.ndarray) -> tuple[str, int, int]:
    """Look for a sharp picture centred between two soft bands of similar height."""
    grey = pixels.mean(axis=2)
    length = len(grey)
    detail = np.abs(np.diff(grey, n=2, axis=1)).mean(axis=1)
    edges = _straight_edges(grey)
    slack = max(2, round(length * 0.015))
    best = ("none", 0, length)
    best_edge = 0.0
    for top in range(max(6, round(length * MIN_BLUR_BAR)), round(length * (1 - MIN_KEPT) / 2)):
        low, high = length - top - slack, length - top + slack + 1
        bottom = low + int(np.argmax(edges[low:high]))
        edge = float(min(edges[top], edges[bottom]))
        if edge < MAYBE_EDGE or edge <= best_edge:
            continue
        inside = float(np.median(detail[top + 3 : bottom - 3]))
        outside = max(
            float(np.percentile(detail[: top - 3], 75)),
            float(np.percentile(detail[bottom + 3 :], 75)) if bottom + 3 < length else np.inf,
        )
        if outside > MAYBE_BLUR * inside:
            continue
        copy = _copy_match(pixels, top, bottom)
        if copy < MAYBE_COPY:
            continue
        sure = edge >= SURE_EDGE and outside <= SURE_BLUR * inside and copy >= SURE_COPY
        best = ("crop" if sure else "unsure", top, bottom)
        best_edge = edge
    return best


def _copy_match(pixels: np.ndarray, top: int, bottom: int) -> float:
    """Correlation between the bars and the picture enlarged to fill the frame."""
    height, width = pixels.shape[:2]
    frame = Image.fromarray(pixels.astype(np.uint8))
    inner = frame.crop((0, top, width, bottom))
    zoom = height / inner.height
    side = width * (1 - 1 / zoom) / 2
    filled = inner.crop((round(side), 0, round(width - side), inner.height))
    small = (24, 48)
    bars = np.ones(small[1], dtype=bool)
    bars[int(top / height * small[1]) : int(np.ceil(bottom / height * small[1]))] = False
    if bars.sum() < 2:
        return 0.0
    actual = np.asarray(frame.resize(small, Image.Resampling.BOX), dtype=float)[bars]
    best = 0.0
    for candidate in (filled, inner):  # zoomed to fill, or stretched to fill
        copy = np.asarray(candidate.resize(small, Image.Resampling.BOX), dtype=float)[bars]
        if actual.std() < 1 or copy.std() < 1:
            continue
        best = max(best, float(np.corrcoef(actual.ravel(), copy.ravel())[0, 1]))
    return best


def _straight_edges(grey: np.ndarray) -> np.ndarray:
    """Per row, the share of columns that jump there but not just before or after."""
    step = np.zeros_like(grey)
    step[2:-1] = np.abs(grey[3:] - grey[:-3])
    # Only the bar side has to be calm: the picture side is full of its own detail.
    before = np.zeros_like(grey)
    after = np.zeros_like(grey)
    before[4:] = step[:-4]
    after[:-4] = step[4:]
    calm = np.minimum(before, after)
    return ((step > EDGE_STEP) & (step > 2 * calm)).mean(axis=1)


def _to_image_pixels(box: Box, size: tuple[int, int], full: tuple[int, int]) -> Box:
    """Scale up, moving each cropped side one working pixel inwards so no bar is left."""
    left, top, right, bottom = box
    x, y = full[0] / size[0], full[1] / size[1]
    return (
        0 if left == 0 else int(np.ceil((left + 1) * x)),
        0 if top == 0 else int(np.ceil((top + 1) * y)),
        full[0] if right == size[0] else int((right - 1) * x),
        full[1] if bottom == size[1] else int((bottom - 1) * y),
    )
