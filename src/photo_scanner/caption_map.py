"""Username extraction and persistable username→caption map.

extract_username strips the extension and an optional leading NN- prefix,
then isolates a handle via date, unix-timestamp, Instagram CDN id runs,
space, media-token-before-date, ISO `__YYYY-MM-DDTHHMMSS…`, or media-token
delimiters. An optional numeric post/status id between handle and date is
skipped. Handles may start with a digit or underscore but must contain a
letter. Returns None if isolation is unclear (IMG_1234, image0, no delimiter).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from photo_scanner.paths import USERNAME_CAPTIONS_PATH

_GENERIC = frozenset({"img", "image", "dsc", "dscn", "photo", "pxl", "screenshot"})


_HANDLE = r"[A-Za-z0-9_][A-Za-z0-9_.]*?"
# optional post/status id between handle and date: -123, _-123, -123_1, -123_456_1
_ID_BEFORE_DATE = r"(?:[_-]-?\d+(?:_\d+)*)?"


def _is_media_token(token: str) -> bool:
    """Twitter-ish media id: long, has a letter, and mixed case or a digit."""
    if len(token) < 10:
        return False
    if not re.search(r"[A-Za-z]", token):
        return False
    mixed = re.search(r"[A-Z]", token) and re.search(r"[a-z]", token)
    return bool(mixed or re.search(r"\d", token))


def extract_username(filename: str) -> str | None:
    stem = Path(filename).stem
    stem = re.sub(r"^\d+-", "", stem)

    m = re.match(rf"^({_HANDLE}){_ID_BEFORE_DATE}-((?:19|20)\d{{6}})(?:[_-]|$)", stem)
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # handle-mediaToken-YYYYMMDD(_HHMMSS…) — before underscore media-token split
    m = re.match(
        rf"^({_HANDLE})-([A-Za-z0-9]{{10,}})-((?:19|20)\d{{6}})(?:[_-]|$)",
        stem,
    )
    if m and _is_media_token(m.group(2)):
        user = _valid_username(m.group(1))
        if user:
            return user

    m = re.match(rf"^({_HANDLE})_((?:19|20)\d{{6}})_", stem)
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # "demo.pic ClipDown.App_…" / "demo.pic 123456789_…"
    m = re.match(r"^(\S+)\s+", stem)
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # Instagram CDN: handle_9dig_10+dig_…_n (short id is not part of the handle)
    m = re.match(rf"^({_HANDLE})_(?:\d+_)+\d+(?:_n)?$", stem)
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # unix-ish timestamp: handle_1234567890_…
    m = re.match(rf"^({_HANDLE})_(\d{{10,}})(?:_|$)", stem)
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # handle__2025-07-28T222453.000Z
    m = re.match(
        rf"^({_HANDLE})__+(?:19|20)\d{{2}}-\d{{2}}-\d{{2}}T\d{{6}}",
        stem,
    )
    if m:
        user = _valid_username(m.group(1))
        if user:
            return user

    # twitter media token (alnum / _ / -), optional _N frame suffix; `_+` separator
    m = re.match(r"^(.+)_+([A-Za-z0-9_-]{10,}?)(?:_\d+)?$", stem)
    if m and _is_media_token(m.group(2)):
        user = _valid_username(m.group(1).rstrip("_"))
        if user:
            return user

    return None


def _valid_username(token: str) -> str | None:
    if not token or token.lower() in _GENERIC:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.]*", token):
        return None
    if not re.search(r"[A-Za-z]", token):
        return None
    return token


def is_learnable_caption(caption: str) -> bool:
    if not caption or not caption.strip():
        return False
    if "Author:" in caption or "Source:" in caption:
        return False
    return True


def normalize_caption(caption: str) -> str:
    """Keep only the primary label; drop `;`-separated extras."""
    return caption.split(";", 1)[0].strip()


def pick_caption(captions: set[str]) -> str | None:
    """Return one caption if unique, or the sole most-specific label.

    More specific means a longer label that starts with a shorter one plus a
    space (`coast` + `coast east` → `coast east`). Sibling labels
    (`coast east` vs `coast north`) stay unresolved.
    """
    if not captions:
        return None
    if len(captions) == 1:
        return next(iter(captions))
    maxima = [
        c
        for c in captions
        if not any(
            other != c and (other == c or other.startswith(c + " "))
            for other in captions
        )
    ]
    if len(maxima) == 1:
        return maxima[0]
    return None


def majority_caption(counts: Counter[str]) -> str | None:
    """Most common caption when it strictly outnumbers all others combined."""
    if not counts:
        return None
    top, top_n = counts.most_common(1)[0]
    if top_n > sum(counts.values()) - top_n:
        return top
    return None


def choose_caption(counts: Counter[str]) -> str | None:
    """Prefer an overwhelming majority; else a unique most-specific label."""
    return majority_caption(counts) or pick_caption(set(counts))


def load_map(path: Path | None = None) -> dict[str, str]:
    path = path or USERNAME_CAPTIONS_PATH
    if not path.exists():
        return {}
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        username, caption = line.split("=", 1)
        username = username.strip()
        if username:
            mapping[username] = caption.strip()
    return mapping


def save_map(mapping: dict[str, str], path: Path | None = None) -> None:
    path = path or USERNAME_CAPTIONS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{username}={caption}" for username, caption in sorted(mapping.items())]
    text = "\n".join(lines)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


@dataclass
class LearnResult:
    mapping: dict[str, str]  # username -> caption (only unambiguous)
    conflicts: dict[str, set[str]]  # username -> set of disagreeing captions
    unmapped_usernames: set[str]  # usernames that appeared but had no learnable teacher


def learn_from_teachers(
    teachers: list[tuple[str, str]],
    existing: dict[str, str] | None = None,
) -> LearnResult:
    existing = dict(existing) if existing else {}
    seen: set[str] = set()
    captions: dict[str, Counter[str]] = defaultdict(Counter)

    for filename, caption in teachers:
        username = extract_username(filename)
        if username is None:
            continue
        seen.add(username)
        if is_learnable_caption(caption):
            primary = normalize_caption(caption)
            if primary:
                captions[username][primary] += 1

    mapping = dict(existing)
    conflicts: dict[str, set[str]] = {}
    unmapped: set[str] = set()
    for username in seen:
        if username in existing:
            continue
        found = captions.get(username, Counter())
        chosen = choose_caption(found)
        if chosen is not None:
            mapping[username] = chosen
        elif found:
            conflicts[username] = set(found)
        else:
            unmapped.add(username)
    return LearnResult(mapping, conflicts, unmapped)


def resolve_caption(username: str, mapping: dict[str, str]) -> str | None:
    return mapping.get(username)


if __name__ == "__main__":
    import tempfile

    assert extract_username("01-samplefeed-20260828_154043-1234567890.jpg") == "samplefeed"
    assert extract_username("samplefeed_20260828_154043_abcdef12.jpg") == "samplefeed"
    assert extract_username("DEMO_images_bXbXbXbXbXbXbXb.jpg") == "DEMO_images"
    assert extract_username("samplebase_20260830_140144_7861bb47.jpg") == "samplebase"
    assert extract_username("01-demo.pic-20260830_110002-123456789.jpg") == "demo.pic"
    assert extract_username("demo.pic ClipDown.App_123456789_n.jpeg") == "demo.pic"
    assert extract_username("demo.pic 123456789_1234567890123456_n.jpeg") == "demo.pic"
    assert extract_username("10px.xx-20260829_211039-1234567890.jpg") == "10px.xx"
    assert extract_username("10px.xx_1234567890_1234567890123456789_1234567890.jpg") == "10px.xx"
    assert extract_username("01-8t8pic-20260817_142403-123456789.jpg") == "8t8pic"
    assert extract_username("8t8pic_bXbXbXbXbXb_2.jpg") == "8t8pic"
    assert extract_username("_DEMOofficial_bXbXb-bXbXbXbXb.jpg") == "_DEMOofficial"
    assert extract_username("_DEMOofficial_bXbXb_bXbXbXbXb.jpg") == "_DEMOofficial"
    assert extract_username("_DEMOofficial 2025-01-25T104229 1.jpeg") == "_DEMOofficial"
    assert extract_username("coastpic_bXbXb_bXbXbXbXb.jpg") == "coastpic"
    assert extract_username("01-__sample___-20260907_151455-123456789.jpg") == "__sample___"
    assert extract_username("__sample___ 2025-01-06T132841-1.jpeg") == "__sample___"
    assert extract_username("IMG_1234.jpg") is None
    assert extract_username("image0.jpg") is None
    assert extract_username("IMG_5799.JPG") is None
    assert extract_username("1234567890123456789_1234567890123456789.jpg") is None
    assert extract_username("1234567890123456789_1234567890123456789.jpg") is None
    # Instagram CDN: user_<9dig>_<10+dig>_…_n — do not swallow the short id into the handle
    assert (
        extract_username("sampleone_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "sampleone"
    )
    assert (
        extract_username("sampletwo_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "sampletwo"
    )
    assert (
        extract_username("samplethree_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "samplethree"
    )
    assert (
        extract_username("demo.photo_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "demo.photo"
    )
    assert (
        extract_username("94_p.x_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "94_p.x"
    )
    assert (
        extract_username("galleryline__123456789_12345678901234567_1234567890123456789_n.jpg")
        == "galleryline_"
    )
    assert (
        extract_username("examplefour_123456789_12345678901234567_1234567890123456789_n.jpg")
        == "examplefour"
    )
    assert extract_username("coast_official_1234567890123456789.mp4") == "coast_official"
    assert extract_username("_demo.c-1234567890-20260911_031425.jpg") == "_demo.c"
    assert extract_username("gallery.log_-123456789-20260911_104556.jpg") == "gallery.log"
    assert extract_username("demoalbum-1234567890-20260906_145639.jpg") == "demoalbum"
    assert extract_username("01-example428-1234567890123456789_1-20260911_133459.jpg") == "example428"
    assert extract_username(
        "02-example_album_official-1234567890123456789_2-20260911_111504.jpg"
    ) == "example_album_official"
    assert extract_username("04-_example_1-1234567890123456789_4-20260910_220844.jpg") == "_example_1"
    assert (
        extract_username("samplefive-1234567890123456789_12345678901_3-20261224_150404.jpg")
        == "samplefive"
    )
    assert extract_username("examplemagazine-1234567890-20260911_090009.mp4") == "examplemagazine"
    assert extract_username("samplefusion_bXbXb_bXbXbXb_7.jpg") == "samplefusion"
    assert extract_username("demoaccount__bXbXbXbXbXbXbXbX.mp4") == "demoaccount"
    assert extract_username("demo_photos-bXbXbXbXbXb-20171030_144414.jpg") == "demo_photos"
    assert extract_username("demo_photos__2025-07-28T222453.000Z.jpg") == "demo_photos"

    assert is_learnable_caption("coast north")
    assert not is_learnable_caption("")
    assert not is_learnable_caption("   ")
    assert not is_learnable_caption("Author: someone")
    assert not is_learnable_caption("Source: twitter")
    assert not is_learnable_caption("coast north Author: x")
    assert is_learnable_caption("author: lowercase is learnable")

    learned = learn_from_teachers(
        [
            ("01-samplefeed-20260828_154043-1234567890.jpg", "coast north"),
            ("samplefeed_20260828_154043_abcdef12.jpg", "coast north"),
            ("samplebase_20260830_140144_7861bb47.jpg", "Author: skip me"),
            ("DEMO_images_bXbXbXbXbXbXbXb.jpg", "Source: skip me"),
            ("IMG_1234.jpg", "coast north"),
        ]
    )
    assert learned.mapping == {"samplefeed": "coast north"}
    assert learned.conflicts == {}
    assert learned.unmapped_usernames == {"samplebase", "DEMO_images"}

    conflicted = learn_from_teachers(
        [
            ("samplefeed_20260828_154043_abcdef12.jpg", "coast north"),
            ("samplefeed_20260829_154043_abcdef13.jpg", "coast south"),
        ]
    )
    assert "samplefeed" not in conflicted.mapping
    assert conflicted.conflicts["samplefeed"] == {"coast north", "coast south"}

    assert normalize_caption("coast east; coast north") == "coast east"
    assert pick_caption({"coast", "coast east"}) == "coast east"
    assert pick_caption({"coast east", "coast north"}) is None

    multi = learn_from_teachers(
        [
            ("examplefeed_20260828_154043_abcdef12.jpg", "coast"),
            ("examplefeed_20260828_154043_abcdef13.jpg", "coast east"),
            ("examplefeed_20260828_154043_abcdef14.jpg", "coast east; coast north"),
            ("examplefeed_20260828_154043_abcdef15.jpg", "coast east; coast west"),
            ("examplefeed_20260828_154043_abcdef16.jpg", "coast east; coast wst"),
            ("examplefeed_20260828_154043_abcdef17.jpg", "coast east; coast south"),
            ("examplefeed_20260828_154043_abcdef18.jpg", "coast west"),
        ]
    )
    assert multi.mapping["examplefeed"] == "coast east"
    assert "examplefeed" not in multi.conflicts

    assert majority_caption(Counter({"coast east": 810, "coast": 2, "coast west": 1})) == "coast east"
    assert majority_caption(Counter({"coast east": 2, "coast west": 2})) is None
    assert choose_caption(Counter({"coast": 1, "coast east": 1})) == "coast east"

    kept = learn_from_teachers(
        [("samplefeed_20260828_154043_abcdef12.jpg", "coast south")],
        existing={"samplefeed": "coast north"},
    )
    assert kept.mapping["samplefeed"] == "coast north"
    assert "samplefeed" not in kept.conflicts

    mapping = {"samplefeed": "coast north", "otheruser": "coast north"}
    assert resolve_caption("samplefeed", mapping) == "coast north"
    assert resolve_caption("Samplefeed", mapping) is None

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "username_captions.txt"
        save_map({"otheruser": "coast north", "samplefeed": "a=b"}, path)
        assert load_map(path) == {"samplefeed": "a=b", "otheruser": "coast north"}
        path.write_text("# comment\n\nsamplefeed=coast north\n", encoding="utf-8")
        assert load_map(path) == {"samplefeed": "coast north"}
        assert load_map(Path(tmp) / "missing.txt") == {}

    print("caption_map ok")
