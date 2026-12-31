"""
The tokens of a part as groups of symbols which start together, each with its
start in the measure, and the division and measure lengths found from them.
"""

import math
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np

from homr.transformer.vocabulary import (
    EncodedSymbol,
    SymbolDuration,
    is_lower_position,
    sort_token_chords,
)

TimeSignature = tuple[str, str]


def is_timed(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith(("note", "rest"))


def is_grace(symbol: EncodedSymbol) -> bool:
    return "G" in symbol.rhythm


def length(symbol: EncodedSymbol) -> Fraction:
    """In whole notes, 0 for grace notes."""
    return symbol.get_duration().fraction


class TremoloNote(EncodedSymbol):
    """A note of a tremolo between two notes, which sounds half as long as it's written."""

    def __init__(self, symbol: EncodedSymbol, side: str) -> None:
        super().__init__(
            symbol.rhythm,
            symbol.pitch,
            symbol.lift,
            symbol.articulation,
            symbol.slur,
            symbol.position,
            symbol.coordinates,
        )
        self.image_coordinates = symbol.image_coordinates
        self.side = side  # start or stop
        written = symbol.get_duration()
        self._duration = SymbolDuration(written.base_duration, written.dots, 2, 1, written.kern)


class SymbolChord:
    def __init__(self, symbols: list[EncodedSymbol], start: Fraction = Fraction(0)) -> None:
        self.symbols = symbols
        self.start = start  # in whole notes from the start of the measure

    def __repr__(self) -> str:
        return str.join("&", [str(s) for s in self.symbols])

    @property
    def rhythm(self) -> str:
        return self.symbols[0].rhythm if self.symbols else ""

    def is_barline(self) -> bool:
        return "barline" in self.rhythm or "repeat" in self.rhythm

    def is_notes(self) -> bool:
        return bool(self.symbols) and is_timed(self.symbols[0]) and not self.is_multi_rest()

    def is_multi_rest(self) -> bool:
        return (
            len(self.symbols) == 1 and self.rhythm.startswith("rest") and self.rhythm.endswith("m")
        )

    def timed(self) -> list[EncodedSymbol]:
        """Notes and rests which take time, grace notes don't."""
        if not self.is_notes():
            return []
        return [s for s in self.symbols if is_timed(s) and length(s) > 0]

    def into_positions(self) -> list["SymbolChord"]:
        buckets: dict[str, list[EncodedSymbol]] = defaultdict(list)
        for symbol in self.symbols:
            buckets[symbol.position].append(symbol)
        chords = [SymbolChord(s, self.start) for s in buckets.values()]
        # Voices of only rests go first
        chords.sort(key=lambda chord: not all(s.rhythm.startswith("rest") for s in chord.symbols))
        return chords


def group_into_chords(voice: list[EncodedSymbol]) -> list[SymbolChord]:
    """Groups with their start times."""
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(voice)])
    _mark_tremolo_pairs(groups)
    _set_start_times(groups)
    _shorten_measures(groups)
    return groups


def _measures(groups: list[SymbolChord]) -> list[list[SymbolChord]]:
    measures: list[list[SymbolChord]] = [[]]
    for group in groups:
        measures[-1].append(group)
        if group.is_barline():
            measures.append([])
    return measures


def _whole_bar_rests(measure: list[SymbolChord]) -> set[int]:
    """
    The ids of the whole and double whole rests which are alone in their position. They fill
    the measure in any meter, so they don't tell its length.
    """
    by_position: dict[str, list[EncodedSymbol]] = defaultdict(list)
    for group in measure:
        for symbol in group.timed():
            by_position[symbol.position].append(symbol)
    return {
        id(symbols[0])
        for symbols in by_position.values()
        if len(symbols) == 1 and symbols[0].rhythm in ("rest_1", "rest_0")
    }


def _end(measure: list[SymbolChord]) -> Fraction:
    """The end of the last note or rest, 0 if the measure has only whole-bar rests."""
    whole_bar_rests = _whole_bar_rests(measure)
    return max(
        (g.start + length(s) for g in measure for s in g.timed() if id(s) not in whole_bar_rests),
        default=Fraction(0),
    )


def _shorten_measures(groups: list[SymbolChord]) -> None:
    """What the tokens don't tell shows in measures which are longer than expected."""
    measures = _measures(groups)
    ends = [end for end in map(_end, measures) if end > 0]
    if not ends:
        return
    expected = Fraction(np.median(ends))  # type: ignore[arg-type]
    for measure in measures:
        for group in measure:
            if group.rhythm.startswith("timeSignature"):
                numerator, denominator = group.rhythm.removeprefix("timeSignature").split("/")
                expected = Fraction(int(numerator), int(denominator)) if numerator else expected
        if _end(measure) > expected:
            _find_tremolo_pairs(measure, expected)
        if _end(measure) > expected:
            _find_overlaps(measure, expected)


def _mark_tremolo_pairs(groups: list[SymbolChord]) -> None:
    """The notes from a tremoloStart to the tremoloStop of its position."""
    started: dict[str, tuple[SymbolChord, str]] = {}
    for group in groups:
        if group.is_barline():
            started = {}
        for symbol in group.timed():
            marks = symbol.articulation.split("_")
            if "tremoloStop" in marks and symbol.position in started:
                first, rhythm = started.pop(symbol.position)
                if rhythm == symbol.rhythm:
                    _write_as_tremolo(first, "start", symbol.position, rhythm)
                    _write_as_tremolo(group, "stop", symbol.position, rhythm)
            elif "tremoloStart" in marks:
                started[symbol.position] = (group, symbol.rhythm)


def _write_as_tremolo(group: SymbolChord, side: str, position: str, rhythm: str) -> None:
    group.symbols = [
        TremoloNote(s, side) if (s.position, s.rhythm) == (position, rhythm) else s
        for s in group.symbols
    ]


def _find_tremolo_pairs(measure: list[SymbolChord], expected: Fraction) -> None:
    """
    Older models don't tell a tremolo between two notes from two single ones. Both notes are
    written with the length of the pair, so a measure with such pairs is too long.
    """
    if not any(_has_tremolo(s) for group in measure for s in group.symbols):
        return
    end = _end(measure)
    written = [group.symbols for group in measure]
    for is_lower in (False, True):
        _pair_tremolos(measure, is_lower)
    _set_start_times(measure)
    if abs(_end(measure) - expected) >= end - expected:
        for group, symbols in zip(measure, written, strict=True):
            group.symbols = symbols
        _set_start_times(measure)


def _has_tremolo(symbol: EncodedSymbol) -> bool:
    return "tremolo" in symbol.articulation.split("_")


def _pair_tremolos(measure: list[SymbolChord], is_lower: bool) -> None:
    first: tuple[SymbolChord, str] | None = None
    for group in measure:
        notes = [s for s in group.timed() if is_lower_position(s.position) == is_lower]
        tremolo = next((s for s in notes if _has_tremolo(s)), None)
        if tremolo is None:
            first = None if notes else first
        elif first is None or first[1] != tremolo.rhythm:
            first = (group, tremolo.rhythm)
        else:
            for chord, side in ((first[0], "start"), (group, "stop")):
                chord.symbols = [
                    (
                        TremoloNote(s, side)
                        if s.rhythm == tremolo.rhythm and is_lower_position(s.position) == is_lower
                        else s
                    )
                    for s in chord.symbols
                ]
            first = None


def _set_start_times(groups: list[SymbolChord], overlapping: frozenset[int] = frozenset()) -> None:
    """
    Tokens say which notes start together, not when. A group starts when the earliest
    still-sounding note ends (that is how training data is grouped), but not before the
    earlier notes of its own positions (voices) have ended. The groups with an index in
    overlapping don't wait for their positions.
    """
    time = Fraction(0)
    sounding: list[Fraction] = []
    voice_free: dict[str, Fraction] = {}
    for index, group in enumerate(groups):
        if group.is_barline():
            group.start = time
            time, sounding, voice_free = Fraction(0), [], {}
            continue
        timed = group.timed()
        if index not in overlapping:
            free = (voice_free.get(s.position, Fraction(0)) for s in timed)
            time = max(time, max(free, default=Fraction(0)))
        sounding = [end for end in sounding if end > time]
        group.start = time
        if not timed:
            continue
        # A position can hold notes of different lengths, the shortest one frees it
        for symbol in sorted(timed, key=length, reverse=True):
            voice_free[symbol.position] = time + length(symbol)
        sounding.extend(time + length(s) for s in timed)
        time = min(sounding)
        sounding = [end for end in sounding if end > time]


_MAX_OVERLAPS = 3


def _find_overlaps(measure: list[SymbolChord], expected: Fraction) -> None:
    """
    A position can hold two voices, e.g. if a staff has three. If a measure is too long,
    look for the groups which started while an earlier note of their position still
    sounded, so that the measure gets its expected length.
    """
    candidates = [i for i, group in enumerate(measure) if group.timed()]
    for count in range(1, _MAX_OVERLAPS + 1):
        if math.comb(len(candidates), count) > 500:  # noqa: PLR2004
            break
        for overlapping in combinations(candidates, count):
            _set_start_times(measure, frozenset(overlapping))
            if _end(measure) == expected:
                return
    _set_start_times(measure)


_BEFORE_NOTES_ORDER = ["clef", "keySignature", "timeSignature"]


def _split_mixed_chord(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    """
    The transformer sometimes joins a clef, key, time signature or barline to a chord
    of notes, e.g. a clef change in one staff on the beat where the other staff plays.
    Split it: clefs, keys and time signatures go before the notes (in the order they
    have at the start of a line), barlines and repeats after them.
    """
    notes = [s for s in symbols if is_timed(s)]
    if not notes or len(notes) == len(symbols):
        return [symbols]
    others = [s for s in symbols if not is_timed(s)]
    after = [s for s in others if "barline" in s.rhythm or "repeat" in s.rhythm]
    before: dict[str, list[EncodedSymbol]] = defaultdict(list)
    for s in others:
        if s not in after:
            before[s.rhythm.split("_")[0].split("/")[0]].append(s)
    rank = {kind: i for i, kind in enumerate(_BEFORE_NOTES_ORDER)}
    ordered = sorted(before, key=lambda kind: rank.get(kind, len(rank)))
    return [*(before[kind] for kind in ordered), notes, *([s] for s in after)]


def split_mixed_chords(groups: list[SymbolChord]) -> list[SymbolChord]:
    result: list[SymbolChord] = []
    split_barline = False
    for group in groups:
        parts = _split_mixed_chord(group.symbols)
        if split_barline and group.is_barline() and len(parts) == 1:
            # The barline split off the previous chord and this one are the same barline:
            # keep one, preferring a repeat or double barline over a plain barline.
            if group.rhythm == "barline" and result[-1].rhythm != "barline":
                split_barline = False
                continue
            result.pop()
        result.extend(SymbolChord(part) for part in parts)
        split_barline = len(parts) > 1 and result[-1].is_barline()
    return result


def division_and_measure_lengths(
    groups: list[SymbolChord],
) -> tuple[int, list[Fraction], Fraction]:
    """
    The division, one measure length per time signature, estimated from the measures
    up to the next time signature, and the length of the measures before the first time
    signature. Measures before the first one also count towards it.
    """
    lengths = [Fraction(1, 4)] + [length(s) for g in groups if g.is_notes() for s in g.timed()]
    division = math.lcm(*(d.denominator for d in lengths))
    segments: list[list[Fraction]] = [[]]
    leading: list[Fraction] = []
    has_time_signature = False
    whole_bar_rests = {i for measure in _measures(groups) for i in _whole_bar_rests(measure)}
    end = Fraction(0)
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            if end > 0:
                segments[-1].append(end)
                end = Fraction(0)
            if has_time_signature:
                segments.append([])
            else:
                leading = list(segments[0])
            has_time_signature = True
        elif group.is_barline():
            if end > 0:
                segments[-1].append(end)
            end = Fraction(0)
        elif group.is_notes():
            ends = [group.start + length(s) for s in group.timed() if id(s) not in whole_bar_rests]
            end = max([end, *ends])
    if end > 0:
        segments[-1].append(end)
    all_measures = [d for segment in segments for d in segment]
    if not all_measures:
        return division, [Fraction(1)] * len(segments), Fraction(1)
    # A time signature without measures after it, e.g. a courtesy one at the end of a
    # system, belongs to the measures of the next one
    result: list[Fraction] = []
    following = Fraction(np.median(all_measures))  # type: ignore[arg-type]
    for segment in reversed(segments):
        if segment:
            following = Fraction(np.median(segment))  # type: ignore[arg-type]
        result.append(following)
    result.reverse()
    leading_length = Fraction(np.median(leading)) if leading else result[0]  # type: ignore[arg-type]
    return division, result, leading_length


def time_signature_of(rhythm: str, measure_length: Fraction) -> tuple[int, int]:
    """
    Beats and beat type of a time signature token, e.g. timeSignature3/4. Without a
    numerator, e.g. timeSignature/4, the beats come from the measure length. If it's no
    whole number of beats, the beat type gets smaller, so that the measures still fit.
    """
    numerator, denominator_text = rhythm.removeprefix("timeSignature").split("/")
    denominator = int(denominator_text)
    if numerator:
        return int(numerator), denominator
    for candidate in (denominator, 2 * denominator, 4 * denominator):
        beats = measure_length * candidate
        if beats.denominator == 1 and candidate <= 16:  # noqa: PLR2004
            return max(int(beats), 1), candidate
    # An unusual length, likely a wrong estimate
    return max(round(measure_length * denominator), 1), denominator


def starts_with_time_signature(groups: list[SymbolChord]) -> bool:
    """Whether a time signature comes before the first note, rest or barline."""
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            return True
        if group.rhythm.startswith(("note", "rest", "measureRest")) or group.is_barline():
            return False
    return False


def time_signature_length(time: TimeSignature | None) -> Fraction | None:
    if time is None:
        return None
    try:
        result = Fraction(int(time[0]), int(time[1]))
    except (ValueError, ZeroDivisionError):
        return None
    return result if result > 0 else None
