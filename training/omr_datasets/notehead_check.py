"""
Checks that a staff image shows the notes of its tokens, whichever tool drew it. MuseScore's
MusicXML export sometimes loses a clef which is on the image, then every note after it is wrong.
Verovio sometimes draws a clef in the wrong place.
"""

import re
from functools import lru_cache
from pathlib import Path

from homr import constants
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position
from training.transformer.training_vocabulary import clef_offset, staff_offsets

_NOTE = re.compile(r'<path class="Note"([^>]*?) d="([^"]*)"')
_MATRIX = re.compile(r"matrix\(([^)]*)\)")
_STAFF_LINE = re.compile(r'<polyline class="StaffLines"[^>]*points="[\d.-]+,([\d.-]+) ')
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

# In diatonic steps, half a staff space
_TOLERANCE = 0.35


def notes_match(
    tokens: list[EncodedSymbol], staffs: list[tuple[float, float]], heights: list[float]
) -> bool:
    """
    Whether there is a notehead for every note of the tokens on a staff or grand staff, given
    the (top line, bottom line) of each staff and the heights of the noteheads. It ignores
    further noteheads, e.g. of a unison.
    """
    free = list(heights)
    for is_lower, offset in staff_offsets(tokens):
        top, bottom = staffs[-1 if is_lower else 0]
        step = (bottom - top) / (2 * (constants.number_of_lines_on_a_staff - 1))
        expected = (top + bottom) / 2 - offset * step
        nearest = min(free, key=lambda y: abs(y - expected), default=None)
        if nearest is None or abs(nearest - expected) > _TOLERANCE * step:
            return False
        free.remove(nearest)
    return True


def clefs_before_last_note(tokens: list[EncodedSymbol], is_lower: bool) -> list[int]:
    """
    The lines (clef_offset) of the clefs on a staff. A clef after the last note or rest is left
    out, the image can have one there which announces the clef of the next line.
    """
    result: list[int] = []
    count = 0
    for symbol in tokens:
        if is_lower_position(symbol.position) != is_lower:
            continue
        if symbol.rhythm.startswith("clef"):
            result.append(clef_offset(symbol.rhythm))
        elif symbol.rhythm.startswith(("note", "rest")):
            count = len(result)
    return result[:count]


@lru_cache(maxsize=1000)
def _center_y(path: str) -> float:
    ys = [float(n) for n in _NUMBER.findall(path)][1::2]
    return (min(ys) + max(ys)) / 2


class Noteheads:
    """The heights of the noteheads and staffs on an SVG page from MuseScore."""

    def __init__(self, svg_file: str) -> None:
        svg = Path(svg_file).read_text(encoding="utf-8")
        lines = sorted(float(y) for y in _STAFF_LINE.findall(svg))
        count = constants.number_of_lines_on_a_staff
        # (top line, bottom line) of each staff
        self.staffs = [
            (lines[i], lines[i + count - 1]) for i in range(0, len(lines) - count + 1, count)
        ]
        self.heights: list[float] = []
        for attributes, path in _NOTE.findall(svg):
            y = _center_y(path)
            if matrix := _MATRIX.search(attributes):
                values = [float(v) for v in matrix.group(1).split(",")]
                y = values[3] * y + values[5]
            self.heights.append(y)

    def match(self, tokens: list[EncodedSymbol], line_top: float, line_bottom: float) -> bool:
        """notes_match for the staff or grand staff between the two staff lines."""
        staffs = [s for s in self.staffs if line_top <= (s[0] + s[1]) / 2 <= line_bottom]
        return bool(staffs) and notes_match(tokens, staffs, self.heights)
