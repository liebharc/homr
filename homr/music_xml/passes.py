"""Passes which complete the model after all tokens are laid out, in the order of PASSES."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from homr.music_xml import mapping
from homr.music_xml import model as m
from homr.music_xml.accidentals import add_accidentals
from homr.music_xml.tuplets import mark_tuplets
from homr.music_xml.voices import assign_voices, fill_gaps


def convert_ties(part: m.Part) -> None:
    """
    The model learns slurs and ties as one class, so a tie reaches us as a slur.
    A slur is a tie when it joins a chord to the next chord of its own voice and
    both notes have the same pitch. Ties cross barlines, so this runs per part. A voice
    can have another number in the next measure, its position tells it then.
    """
    previous: dict[tuple[int, int | str | None], list[m.Note]] = {}
    for measure in part.measures:
        for event in measure.chords():
            first = event[0]
            for voice in (first.voice, first.position):
                before = previous.get((first.staff, voice))
                previous[first.staff, voice] = event
                if before is not None:
                    _tie_event(before, event)


def _slur(note: m.Note, slur_type: str) -> m.Slur | None:
    return next((s for s in note.slurs if s.type == slur_type), None)


def _tie_event(before: list[m.Note], after: list[m.Note]) -> None:
    """
    Each slurred note looks for its own pitch in the next chord: the model marks the
    notehead which the curve touches, not the whole chord.
    """
    is_tied = False
    for start_note in before:
        begin = _slur(start_note, "start")
        if begin is None or start_note.pitch is None:
            continue
        for stop_note in after:
            if stop_note.pitch is None or stop_note.pitch.key() != start_note.pitch.key():
                continue
            end = _slur(stop_note, "stop")
            if end is None:
                continue
            start_note.slurs.remove(begin)
            stop_note.slurs.remove(end)
            start_note.ties.insert(0, "start")
            stop_note.ties.insert(0, "stop")
            is_tied = True
            break
    if is_tied and len(before) > 1 and len(after) > 1:
        # A tied chord is engraved with a tie on every held notehead
        after_by_pitch = {n.pitch.key(): n for n in after if n.pitch is not None}
        for start_note in before:
            if start_note.pitch is None:
                continue
            held = after_by_pitch.get(start_note.pitch.key())
            if held is None or "start" in start_note.ties or "stop" in held.ties:
                continue
            start_note.ties.insert(0, "start")
            held.ties.insert(0, "stop")


def add_stems(part: m.Part) -> None:
    """
    Where voices of a staff sound together, the first has stems up, the second down. A
    voice which comes from the other staff has them up if it's above the others. Readers
    find the direction of the other stems themselves.
    """
    for measure in part.measures:
        chords = [c for c in measure.chords() if not c[0].is_grace]
        staves: dict[int, set[int]] = defaultdict(set)
        for chord in chords:
            staves[chord[0].voice].add(chord[0].staff)
        for chord in chords:
            first = chord[0]
            if first.is_rest or first.position is None or first.type in ("whole", "breve"):
                continue
            others = [
                o
                for o in chords
                if o[0].staff == first.staff
                and o[0].voice != first.voice
                and o[0].start < first.end
                and first.start < o[0].end
            ]
            if not others:
                continue
            is_down = first.is_second_voice
            heights = [_height(o) for o in others if not o[0].is_rest]
            if heights and len(staves[first.voice]) > 1:
                if _height(chord) < min(heights):
                    is_down = True
                elif _height(chord) > max(heights):
                    is_down = False
            for note in chord:
                note.stem = "down" if is_down else "up"


def _height(chord: list[m.Note]) -> float:
    """The mean step of the notes on the staff."""
    steps = [7 * int(n.pitch.octave) + "CDEFGAB".index(n.pitch.step) for n in chord if n.pitch]
    return sum(steps) / len(steps)


@dataclass
class _BeamEvent:
    notes: list[m.Note]
    is_grace: bool
    state: str | None
    start: tuple[int, int]  # measure and time within it
    end: tuple[int, int]

    @property
    def position(self) -> str:
        return self.notes[0].position or ""

    @property
    def staff(self) -> int:
        return self.notes[0].staff


def convert_beams(part: m.Part) -> None:
    """
    Turns the primary beam states into complete beams. Groups are formed per
    position of the model rather than per voice; rests don't interrupt a group and it
    can cross a barline. A beam which continues on the other staff joins the open
    group there. Secondary beams and hooks follow from the durations.
    """
    open_groups: dict[tuple[str, bool], list[_BeamEvent]] = {}
    groups: list[list[_BeamEvent]] = []

    def close(key: tuple[str, bool]) -> None:
        group = open_groups.pop(key, [])
        if len(group) >= 2:
            groups.append(group)

    for event in _beam_events(part):
        key = (event.position, event.is_grace)
        if event.state is None or _beam_count(event.notes[0]) == 0:
            # An unbeamed note which starts together with a beam doesn't end it
            group = open_groups.get(key)
            if group and group[-1].start < event.start:
                close(key)
            continue
        if event.state == "begin":
            close(key)
        elif key not in open_groups:
            other = _cross_staff_group(open_groups, event)
            if other is not None:
                open_groups[other].append(event)
                if event.state == "end":
                    close(other)
                continue
        open_groups.setdefault(key, []).append(event)
        if event.state == "end":
            close(key)
    for key in list(open_groups):
        close(key)
    for number, group in enumerate(groups):
        for note in (n for event in group for n in event.notes):
            note.beam_group = number
        _write_beams([event.notes[0] for event in group])


def _beam_events(part: m.Part) -> list[_BeamEvent]:
    events: list[_BeamEvent] = []
    for measure_no, measure in enumerate(part.measures):
        for chord in measure.chords():
            first = chord[0]
            state = next((n.beam_state for n in chord if n.beam_state), None)
            if first.position is None or first.is_rest:
                continue
            events.append(
                _BeamEvent(
                    chord, first.is_grace, state, (measure_no, first.start), (measure_no, first.end)
                )
            )
    return sorted(events, key=lambda e: e.start)  # stable


def _cross_staff_group(
    open_groups: dict[tuple[str, bool], list[_BeamEvent]], event: _BeamEvent
) -> tuple[str, bool] | None:
    """The open group on the other staff which the event can continue, if there is one."""
    # The other staff is the staff of the group's first note: its last one can be on
    # this staff already, joined from here
    candidates = [
        key
        for key, group in open_groups.items()
        if key[1] == event.is_grace
        and group[0].staff != event.staff
        and group[-1].end <= event.start
    ]
    return candidates[0] if len(candidates) == 1 else None


def _beam_count(note: m.Note) -> int:
    return mapping.BEAMS_PER_TYPE.get(note.type or "", 0)


def _write_beams(notes: list[m.Note]) -> None:
    counts = [_beam_count(n) for n in notes]
    for index, note in enumerate(notes):
        for level in range(1, counts[index] + 1):
            has_previous = index > 0 and counts[index - 1] >= level
            has_next = index < len(notes) - 1 and counts[index + 1] >= level
            if has_previous and has_next:
                beam = "continue"
            elif has_previous:
                beam = "end"
            elif has_next:
                beam = "begin"
            else:
                beam = "forward hook" if index == 0 else "backward hook"
            note.beams.append((level, beam))


PASSES = [
    convert_beams,
    assign_voices,
    convert_ties,
    add_accidentals,
    add_stems,
    fill_gaps,
    mark_tuplets,
]


def shorten_measure_rests_in_pickup(parts: list[m.Part]) -> None:
    """
    A part with nothing in its first measure gets a whole-measure rest there. If
    another part has a shorter first measure, it's a pickup and the rest has to be
    as short. A first measure without any notes or rests gets such a rest too.
    """
    if any(not p.measures or p.divisions <= 0 for p in parts):
        return
    played = [
        Fraction(p.measures[0].end(), p.divisions)
        for p in parts
        if any(not n.is_rest for n in p.measures[0].notes())
    ]
    if not played:
        return
    pickup = max(played)
    for part in parts:
        measure = part.measures[0]
        duration = max(1, int(pickup * part.divisions))
        notes = measure.notes()
        if not notes:
            for staff in (1, 2) if part.has_two_staves else (1,):
                voice = 1 if staff == 1 else 5
                measure.items.append(m.Note(staff, voice, is_measure_rest=True, duration=duration))
            continue
        only_measure_rests = all(n.is_measure_rest for n in notes)
        if only_measure_rests and Fraction(measure.end(), part.divisions) > pickup:
            for note in notes:
                note.duration = duration
