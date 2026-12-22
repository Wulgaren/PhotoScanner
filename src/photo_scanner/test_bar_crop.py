"""Bar detection on generated pictures whose true crop is known."""

import numpy as np
import pytest
from PIL import Image, ImageFilter

from photo_scanner.bar_crop import find_bars


def picture(width: int, height: int) -> Image.Image:
    """Detailed picture with no straight full-width lines."""
    rng = np.random.default_rng(7)
    coarse = Image.fromarray(rng.integers(50, 210, (9, 9, 3), dtype=np.uint8))
    base = np.asarray(coarse.resize((width, height), Image.Resampling.BICUBIC), dtype=float)
    noise = rng.normal(0, 22, (height, width, 1))
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def assert_box(actual, expected, slack=5):
    """The crop sits on the picture edge: no bar left, only a sliver lost."""
    left, top, right, bottom = expected
    assert left <= actual[0] <= left + slack
    assert top <= actual[1] <= top + slack
    assert right - slack <= actual[2] <= right
    assert bottom - slack <= actual[3] <= bottom


@pytest.mark.parametrize("colour", ["black", "white"])
def test_crops_solid_bars_above_and_below(colour):
    canvas = Image.new("RGB", (900, 1600), colour)
    canvas.paste(picture(900, 1000), (0, 300))
    result = find_bars(canvas)
    assert result.status == "crop"
    assert_box(result.box, (0, 300, 900, 1300))


def test_crops_solid_frame_on_all_sides():
    canvas = Image.new("RGB", (1000, 1000), "white")
    canvas.paste(picture(700, 800), (150, 100))
    result = find_bars(canvas)
    assert result.status == "crop"
    assert_box(result.box, (150, 100, 850, 900))


@pytest.mark.parametrize("sideways", [False, True])
def test_crops_blurred_copy_bars(sideways):
    photo = picture(900, 1000)
    canvas = photo.resize((1440, 1600)).crop((270, 0, 1170, 1600))
    canvas = canvas.filter(ImageFilter.GaussianBlur(30))
    canvas.paste(photo, (0, 300))
    expected = (0, 300, 900, 1300)
    if sideways:
        canvas = canvas.transpose(Image.Transpose.TRANSPOSE)
        expected = (300, 0, 1300, 900)
    result = find_bars(canvas)
    assert result.status == "crop"
    assert_box(result.box, expected)


def test_leaves_ordinary_picture_alone():
    assert find_bars(picture(900, 1200)).status == "none"


def test_dark_background_that_fades_in_is_not_cropped():
    photo = np.asarray(picture(900, 1200), dtype=float)
    fade = np.clip((np.arange(1200) - 200) / 500, 0, 1)[:, None, None]
    result = find_bars(Image.fromarray((photo * fade).astype(np.uint8)))
    assert result.status != "crop"


def test_blank_picture_is_not_cropped():
    assert find_bars(Image.new("RGB", (800, 800), "black")).status != "crop"


def test_soft_background_that_is_not_a_copy_is_not_cropped():
    """A sharp subject between plain soft walls looks like blur bars but is the photo."""
    wall = Image.fromarray(
        np.random.default_rng(1).integers(60, 200, (6, 6, 3), dtype=np.uint8)
    ).resize((1600, 900), Image.Resampling.BICUBIC)
    wall.paste(picture(900, 900), (350, 0))
    assert find_bars(wall).status != "crop"
