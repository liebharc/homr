"""
The piece a training sample comes from, so that no piece is in training and validation.
"""

import hashlib
import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

_GRANDSTAFF = "datasets/grandstaff/flat/"
_PHOTO_STAVES = "datasets/photo_pages/staves/"
_NATIVE = "datasets/pdmx_native/"
# <piece>-<page>-<staff>.png from MuseScore, <piece>-vrv-<system>-<part>.png from Verovio
_STAFF_NUMBER = re.compile(r"(-vrv)?-\d+-\d+$")

git_root = Path(__file__).parent.parent.parent.absolute()


def is_grandstaff_image(image: str) -> bool:
    return image.startswith(_GRANDSTAFF)


def is_native_image(image: str) -> bool:
    """Staves which homr cut from augmented pages, they need less augmentation."""
    return image.startswith(_NATIVE)


@cache
def _song_of_photo_page(page: str) -> str:
    """Photo pages show Lieder songs, they have the name of the song in the Lieder dataset."""
    info = git_root / "datasets" / "photo_pages" / "pages" / f"{page}.page.json"
    return str(json.loads(info.read_text(encoding="utf-8"))["song"])


def piece_of(image: str) -> str:
    """The piece of an image, given its path in the index."""
    if is_grandstaff_image(image):
        # A folder per movement, it holds all excerpts and transpositions
        return str(Path(image).parent)
    stem = Path(image).stem
    if image.startswith(_PHOTO_STAVES):
        return _song_of_photo_page(stem.rsplit("-", 1)[0])
    return _STAFF_NUMBER.sub("", stem)


def split_by_piece(samples: list[str], val_split: float) -> tuple[list[str], list[str]]:
    """
    (training, validation) samples. Pieces go to validation in the order of a hash of their
    name until it has its share, so a piece stays on its side if the datasets change a little.
    """
    by_piece: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        by_piece[piece_of(sample.split(",")[0])].append(sample)
    target = int(len(samples) * val_split)
    validation: set[str] = set()
    count = 0
    for piece in sorted(by_piece, key=lambda p: hashlib.sha256(p.encode()).hexdigest()):
        if count >= target:
            break
        validation.add(piece)
        count += len(by_piece[piece])
    is_validation = [piece_of(sample.split(",")[0]) in validation for sample in samples]
    return (
        [s for s, v in zip(samples, is_validation, strict=True) if not v],
        [s for s, v in zip(samples, is_validation, strict=True) if v],
    )
