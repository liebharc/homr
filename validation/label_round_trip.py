# flake8: noqa: T201

"""
Checks that the training labels hold what the sheet music shows: draws a score with Verovio,
converts it to tokens and back to MusicXML with homr's own code, draws that as well and compares
the symbols of each bar and staff by kind, glyph and height on the staff.

A difference is an error of the MusicXML parser, the tokens or the generator. Not compared, as
the tokens leave them out on purpose: text, hairpins, the upper number of the meter and
accidentals which only repeat what is already in force.

Usage: poetry run python -m validation.label_round_trip --scores 100
"""

import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from training.omr_datasets.music_xml_parser import (
    music_xml_string_to_tokens,
    normalize_barlines_and_repeats,
)
from training.omr_datasets.verovio_staffs import has_two_clefs_at_once
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)

scores_directories = [
    Path("datasets/Lieder-main/rendered_scores"),
    Path("datasets/pdmx/rendered_scores"),
]

# (kind, glyph, height above the middle line in half staff spaces)
Symbol = tuple[str, str, int]
Bar = list[Counter[Symbol]]  # by staff

_SVG = "{http://www.w3.org/2000/svg}"
_HREF = "{http://www.w3.org/1999/xlink}href"
_WITH_HEIGHT = {"clef", "keyAccid", "notehead"}
_ON_STAFF = _WITH_HEIGHT | {"rest", "mRest", "flag", "artic"}
# Drawn next to the staves, they are compared without a staff
_ON_BAR = {"fermata", "trill", "mordent", "turn", "arpeg", "fTrem", "bTrem", "dynam"}


def _class(element: ET.Element) -> str:
    return (element.get("class") or "").split(" ")[0]


def _glyphs(group: ET.Element) -> list[tuple[str, float]]:
    result = []
    for use in group.iter(_SVG + "use"):
        place = re.search(r"translate\([\d.-]+, ?([\d.-]+)\)", use.get("transform", ""))
        if place:
            result.append((use.get(_HREF, "")[1:5], float(place.group(1))))
    return result


def _symbols_of_staff(staff: ET.Element) -> Counter[Symbol]:
    paths = [p.get("d", "") for p in staff if p.tag == _SVG + "path"][:5]
    lines = [float(path.split()[1]) for path in paths]
    middle, step = (min(lines) + max(lines)) / 2, (max(lines) - min(lines)) / 8
    result: Counter[Symbol] = Counter()
    for group in staff.iter(_SVG + "g"):
        kind = _class(group)
        if kind == "dots":
            result["dot", "", 0] += len(list(group.iter(_SVG + "ellipse")))
        if kind not in _ON_STAFF:
            continue
        for glyph, y in _glyphs(group):
            height = round((middle - y) / step) if kind in _WITH_HEIGHT else 0
            # Directions follow from the voices
            drawn = f"{int(glyph, 16) & ~1:X}" if kind in ("flag", "artic") else glyph
            result[kind.replace("mRest", "rest"), drawn, height] += 1
    return result


def drawn_bars(musicxml: str) -> list[Bar]:
    """The symbols of each bar: one entry per staff and a last one for the marks beside them."""
    import verovio  # noqa: PLC0415 - only the dataset tools need it

    toolkit = verovio.toolkit()
    toolkit.setOptions(
        {"breaks": "none", "pageWidth": 60000, "header": "none", "footer": "none", "scale": 40}
    )
    if not toolkit.loadData(musicxml):
        raise ValueError("Verovio failed to load the MusicXML")
    bars = []
    for measure in ET.fromstring(toolkit.renderToSVG(1)).iter(_SVG + "g"):  # noqa: S314
        if _class(measure) != "measure":
            continue
        marks: Counter[Symbol] = Counter()
        for group in measure.iter(_SVG + "g"):
            if _class(group) in _ON_BAR:
                # A fermata can be drawn above or below, dynamics are text in some fonts
                shape = _class(group) in ("trill", "mordent", "turn")
                glyphs = "".join(glyph for glyph, _ in _glyphs(group)) if shape else ""
                marks[_class(group), glyphs, 0] += 1
            elif _class(group) in ("slur", "tie") and group.find(_SVG + "path") is not None:
                marks["curve", "", 0] += 1
        staffs = [_symbols_of_staff(g) for g in measure if _class(g) == "staff"]
        bars.append([*staffs, marks])
    return bars


def round_trip(musicxml: str) -> str:
    """The MusicXML which homr writes for the training labels of a score."""
    parts = []
    for measures in music_xml_string_to_tokens(musicxml):
        text = token_lines_to_str(normalize_barlines_and_repeats(measures))
        parts.append(read_token_lines(text.splitlines()))
    return ET.tostring(generate_xml(XmlGeneratorArguments(), parts, ""), encoding="unicode")


def differences(musicxml: str) -> list[str]:
    """What is only in the drawing of the score (-) or of its round trip (+)."""
    before, after = drawn_bars(musicxml), drawn_bars(round_trip(musicxml))
    if len(before) != len(after):
        return [f"{len(before)} bars became {len(after)}"]
    result = []
    for number, (old, new) in enumerate(zip(before, after, strict=True), start=1):
        for staff in range(max(len(old), len(new))):
            a, b = (bar[staff] if staff < len(bar) else Counter() for bar in (old, new))
            for sign, symbols in (("-", a - b), ("+", b - a)):
                result += [f"bar {number} staff {staff + 1}: {sign}{s}" for s in symbols]
    return result


def _check(path: Path) -> tuple[Path, list[str] | None]:
    text = path.read_text(encoding="utf-8")
    if "<multiple-rest" in text or has_two_clefs_at_once(str(path)):
        return path, None  # Verovio draws these differently
    try:
        return path, differences(text)
    except Exception:  # The conversion skips such scores as well
        return path, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(p for d in scores_directories for p in d.glob("*.musicxml"))
    paths = random.Random(args.seed).sample(paths, min(args.scores, len(paths)))
    kinds: Counter[str] = Counter()
    compared = identical = 0
    with Pool(args.workers) as pool:
        for path, found in pool.imap_unordered(_check, paths):
            if found is None:
                continue
            compared += 1
            identical += not found
            kinds.update({re.sub(r"^.*?: |, -?\d+\)$", "", line) for line in found})
            for line in found[:3]:
                print(path.stem, line)
    print(f"{identical} of {compared} scores are identical, {len(paths) - compared} skipped")
    for kind, count in kinds.most_common(20):
        print(f"{count:5} scores: {kind}")


if __name__ == "__main__":
    main()
