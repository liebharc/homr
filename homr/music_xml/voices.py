"""Which chords make up a voice, and hidden rests where a voice has nothing printed."""

from collections import Counter, defaultdict
from fractions import Fraction

from homr.music_xml import mapping
from homr.music_xml import model as m

VOICES_PER_STAFF = 4

_Chord = list[m.Note]


def get_xml_voice(staff_num: int, rhythmic_layer: int) -> int:
    """Voice numbers are part-global: staff 1 has voices 1-4, staff 2 voices 5-8."""
    return (staff_num - 1) * VOICES_PER_STAFF + rhythmic_layer + 1


def assign_voices(part: m.Part) -> None:
    """
    The first voice of a staff takes the first position of the model (e.g. upper), the
    second voice the second one (upper2). Chords which overlap in a position go to
    another voice. The chords of a beam stay together, also across staves.
    """
    for measure in part.measures:
        if not measure.is_rest_filler:
            _VoiceAssignment(measure).assign()


class _Unit:
    """Chords which have to be in one voice: a single one, or those of a beam."""

    def __init__(self, chords: list[_Chord]) -> None:
        self.chords = chords
        self.start = chords[0][0].start
        self.end = max(chord[0].end for chord in chords)
        staves = Counter(chord[0].staff for chord in chords)
        self.is_cross_staff = len(staves) > 1
        # On a tie it's the lower staff, so that a passage of such beams keeps one voice
        self.staff = max(staves, key=lambda staff: (staves[staff], staff))
        on_staff = next(chord[0] for chord in chords if chord[0].staff == self.staff)
        self.preferred = get_xml_voice(self.staff, 1 if on_staff.is_second_voice else 0)

    def fits(self, others: list["_Unit"]) -> bool:
        return not any(
            a[0].start < b[0].end and b[0].start < a[0].end
            for other in others
            for a in self.chords
            for b in other.chords
        )


_FIRST_VOICES = {1: get_xml_voice(1, 0), 2: get_xml_voice(2, 0)}


class _VoiceAssignment:
    def __init__(self, measure: m.Measure) -> None:
        self.end = measure.end()
        self.graces: list[_Chord] = []
        self.voices: dict[int, list[_Unit]] = defaultdict(list)
        self.units: list[_Unit] = []
        beams: dict[int, list[_Chord]] = defaultdict(list)
        for chord in measure.chords():
            if chord[0].is_grace:
                self.graces.append(chord)
            elif chord[0].beam_group is not None:
                beams[chord[0].beam_group].append(chord)
            else:
                self.units.append(_Unit([chord]))
        self.units += [_Unit(sorted(c, key=lambda c: c[0].start)) for c in beams.values()]

    def assign(self) -> None:
        units = sorted(self.units, key=lambda u: (u.is_cross_staff, u.start, u.end))
        overlapping = []
        for unit in units:
            if unit.fits(self.voices[unit.preferred]) and not unit.is_cross_staff:
                self.voices[unit.preferred].append(unit)
            else:
                overlapping.append(unit)
        for unit in overlapping:
            self.voices[self.free_voice(unit)].append(unit)
        self.join_first_voices()
        self.join_across_staves()
        self.put_complete_voice_first()
        for voice, units in self.voices.items():
            for note in (n for u in units for chord in u.chords for n in chord):
                note.voice = voice
        self.assign_graces()

    def free_voice(self, unit: _Unit) -> int:
        first = _FIRST_VOICES[unit.staff]
        candidates = [unit.preferred, *range(first, first + VOICES_PER_STAFF)]
        if unit.is_cross_staff and not unit.fits(self.voices[first]):
            candidates.insert(0, _FIRST_VOICES[3 - unit.staff])
        # More voices than there are numbers: overlap in the preferred one
        return next((v for v in candidates if unit.fits(self.voices[v])), unit.preferred)

    def join_first_voices(self) -> None:
        """If the first voices of both staves alternate without a gap, they are one."""
        upper, lower = _FIRST_VOICES.values()
        if not self.voices[upper] or not self.voices[lower]:
            return
        if gaps(self.spans(upper) + self.spans(lower), self.end) or not all(
            unit.fits(self.voices[lower]) for unit in self.voices[upper]
        ):
            return
        # The staff which has another voice can spare it, otherwise most chords decide
        weights = {
            voice: (not self.voices[voice + 1], len(self.spans(voice))) for voice in (upper, lower)
        }
        target, source = (upper, lower) if weights[upper] >= weights[lower] else (lower, upper)
        self.voices[target] += self.voices.pop(source)

    def join_across_staves(self) -> None:
        """
        A first voice which pauses without a rest while chords on the other staff fill exactly
        that time moved to the other staff.
        """
        for first, other in ((1, 2), (2, 1)):
            for donor in range(_FIRST_VOICES[other] + 1, _FIRST_VOICES[other] + VOICES_PER_STAFF):
                for run in self.runs(donor):
                    voice = _FIRST_VOICES[first]
                    if self.voices[voice] and self.fills_gap(run, voice):
                        self.voices[voice] += run
                        self.voices[donor] = [u for u in self.voices[donor] if u not in run]

    def runs(self, voice: int) -> list[list[_Unit]]:
        """The units of a voice, split where it has gaps."""
        result: list[list[_Unit]] = []
        for unit in sorted(self.voices[voice], key=lambda u: u.start):
            if result and max(u.end for u in result[-1]) >= unit.start:
                result[-1].append(unit)
            else:
                result.append([unit])
        return result

    def fills_gap(self, run: list[_Unit], voice: int) -> bool:
        if not all(unit.fits(self.voices[voice]) for unit in run):
            return False
        start, end = run[0].start, max(unit.end for unit in run)
        starts, ends = zip(*self.spans(voice), strict=True)
        return start in (0, *ends) and end in (self.end, *starts)

    def put_complete_voice_first(self) -> None:
        """Readers expect that the first voice of a staff has no gaps."""
        for first in _FIRST_VOICES.values():
            second = first + 1
            if not self.voices[second]:
                continue
            if not self.voices[first] or (
                gaps(self.spans(first), self.end) and not gaps(self.spans(second), self.end)
            ):
                self.voices[first], self.voices[second] = self.voices[second], self.voices[first]

    def spans(self, voice: int) -> list[tuple[int, int]]:
        return [(c[0].start, c[0].end) for u in self.voices[voice] for c in u.chords]

    def assign_graces(self) -> None:
        """
        To the voice of the chord they belong to. The last grace note of a beam stands next
        to this chord, the first ones can be on the other staff.
        """
        beams: dict[int, int] = {}
        for chord in reversed(self.graces):
            voice = self.voice_of_grace(chord[0])
            if chord[0].beam_group is not None:
                voice = beams.setdefault(chord[0].beam_group, voice)
            for note in chord:
                note.voice = voice

    def voice_of_grace(self, grace: m.Note) -> int:
        """Of the nearest chord, if possible in the same position."""
        nearest = [
            (
                chord.start != grace.start,
                chord.position != grace.position,
                chord.staff != grace.staff,
                abs(chord.end - grace.start),
                voice,
            )
            for voice, units in self.voices.items()
            for chord in (c[0] for unit in units for c in unit.chords)
        ]
        if not nearest:
            return get_xml_voice(grace.staff, 1 if grace.is_second_voice else 0)
        return min(nearest)[-1]


def gaps(spans: list[tuple[int, int]], end: int, start: int = 0) -> list[tuple[int, int]]:
    """The times from start to end which the spans leave free."""
    result = []
    for span_start, span_end in sorted(spans):
        if span_start > start:
            result.append((start, span_start))
        start = max(start, span_end)
    if start < end:
        result.append((start, end))
    return result


def fill_gaps(part: m.Part) -> None:
    """
    Hidden rests where a voice has nothing printed, e.g. for a rest which it shares with
    another voice. A forward says neither the note values nor the tuplet, which makes the
    tuplet of the notes after it ambiguous. The writer still has forwards for gaps which no
    note values fit.
    """
    whole = 4 * part.divisions
    for measure in part.measures:
        voices: dict[int, list[m.Note]] = defaultdict(list)
        for chord in measure.chords():
            if not chord[0].is_grace:
                voices[chord[0].voice].append(chord[0])
        end = measure.end()
        for voice, notes in voices.items():
            staff = Counter(n.staff for n in notes).most_common(1)[0][0]
            for gap_start, gap_end in gaps([(n.start, n.end) for n in notes], end):
                before = next((n for n in notes if n.end == gap_start), None)
                after = next((n for n in notes if n.start == gap_end), None)
                for time, value, ratio in _rests(gap_start, gap_end, whole, before, after):
                    rest = m.Note(staff, voice, is_hidden=True, start=time, type=value)
                    rest.time_modification = ratio
                    length = whole * Fraction(1, mapping.DURATION_NUMBER[value])
                    rest.duration = int(length * Fraction(ratio[1], ratio[0]) if ratio else length)
                    measure.items.append(rest)


_Ratio = tuple[int, int]


def _rests(
    start: int, end: int, whole: int, before: m.Note | None, after: m.Note | None
) -> list[tuple[int, str, _Ratio | None]]:
    """Start, note value and tuplet of the rests which fill a gap, none if none fit."""
    first, last = start, end  # the part of the gap which is outside of tuplets
    head: list[tuple[int, str, _Ratio | None]] | None = []
    tail: list[tuple[int, str, _Ratio | None]] | None = []
    if not _on_grid(end, whole) and after is not None:
        last = max(start, end - end % _tuplet_length(after, whole))
        tail = _split(last, end, whole, after.time_modification)
    if not _on_grid(first, whole) and first < last and before is not None:
        length = _tuplet_length(before, whole)
        first = min(last, first + -first % length)
        head = _split(start, first, whole, before.time_modification)
    middle = _split(first, last, whole, None)
    if head is None or middle is None or tail is None:
        return []
    return [*head, *middle, *tail]


def _on_grid(time: int, whole: int) -> bool:
    denominator = Fraction(time, whole).denominator
    return denominator & (denominator - 1) == 0


def _tuplet_length(note: m.Note, whole: int) -> int:
    """E.g. a quarter for an eighth triplet."""
    if note.time_modification is None or note.type is None:
        return whole
    length = whole * note.time_modification[1] // mapping.DURATION_NUMBER[note.type]
    return max(1, length)


def _split(
    start: int, end: int, whole: int, ratio: _Ratio | None
) -> list[tuple[int, str, _Ratio | None]] | None:
    """The longest note values on their beats which fill the time, None if none do."""
    scale = Fraction(*ratio) if ratio else Fraction(1)
    result: list[tuple[int, str, _Ratio | None]] = []
    origin = start if ratio else 0
    while start < end:
        for number in (1, 2, 4, 8, 16, 32, 64, 128):
            length = Fraction(whole, number) / scale
            if length.denominator == 1 and start + length <= end and (start - origin) % length == 0:
                result.append((start, mapping.DURATION_NAMES[number], ratio))
                start += int(length)
                break
        else:
            return None
    return result
