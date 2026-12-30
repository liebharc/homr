# ruff: noqa: T201
"""
How faithfully homr writes chords and voices: MusicXML -> tokens -> MusicXML on random
scores, compared with the original. No image and no model are involved. Check a change on
all datasets, their engravers have different habits.

    poetry run python -m validation.voices_round_trip

Each category is an F1 score over all scores together:
- chords: staff, onset, note type, tuplet and pitches of each chord or rest
- voices: which chords share a voice, whatever the number of the voice is
- voice numbers: the same, but with the numbers of the original
- gaps: where hidden rests or forwards fill a voice with printed notes. Which of the two
  isn't visible in an image, the number of forwards is printed separately
- tuplets: first and last chord of each tuplet
- stems: directions, where a staff has several voices. A chord without a direction is fine
  if it overlaps no other voice, readers find the usual direction themselves
- beams: all beams and hooks of a chord
"""

import argparse
import glob
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field
from fractions import Fraction
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linear_sum_assignment

from homr.music_xml import model as m
from homr.music_xml.reader import read_parts
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import MULTIREST, EncodedSymbol
from training.omr_datasets.music_xml_parser import (
    PartTokenizer,
    normalize_barlines_and_repeats,
)
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)

CATEGORIES = ["chords", "voices", "voice numbers", "gaps", "tuplets", "stems", "beams"]
FORWARDS = "forwards"


@dataclass
class Event:
    """A chord, rest or gap of one voice."""

    voice: str
    staff: str
    start: Fraction  # in quarter notes
    length: Fraction
    kind: str  # note, rest or gap
    rhythm: Hashable = None
    pitches: list[tuple[str, ...]] = field(default_factory=list)
    stem: str | None = None
    beams: tuple[tuple[str, str], ...] = ()
    tuplets: list[str] = field(default_factory=list)

    def key(self) -> Hashable:
        return (self.staff, self.start, self.kind, self.rhythm, tuple(sorted(self.pitches)))


def read_measures(part: ET.Element) -> list[list[Event]]:
    divisions = 1
    result = []
    for measure in part.findall("measure"):
        events: list[Event] = []
        time = Fraction(0)
        graces: Counter[Hashable] = Counter()
        for child in measure:
            divisions = int(child.findtext("divisions", str(divisions)))
            length = Fraction(int(child.findtext("duration", "0")), divisions)
            if child.tag == "backup":
                time -= length
            elif child.tag == "forward":
                events.append(Event("", "", time, length, "gap", "forward"))
                time += length
            elif child.tag == "note":
                if child.find("chord") is not None and events:
                    add_chord_note(events[-1], child)
                    continue
                event = read_event(child, time, length)
                if child.find("grace") is not None:
                    graces[(event.staff, event.voice, time)] += 1
                    count = graces[(event.staff, event.voice, time)]
                    event.rhythm = ("grace", count, event.rhythm)
                events.append(event)
                time += length
        result.append(name_voices_of_forwards(events))
    return result


def read_event(note: ET.Element, time: Fraction, length: Fraction) -> Event:
    rest = note.find("rest")
    event = Event(note.findtext("voice", "1"), note.findtext("staff", "1"), time, length, "rest")
    if rest is not None and rest.get("measure") == "yes":
        event.rhythm = "measure"
    else:
        modification = tuple(
            note.findtext(f"time-modification/{tag}", "")
            for tag in ("actual-notes", "normal-notes")
        )
        event.rhythm = (note.findtext("type"), len(note.findall("dot")), modification)
    if is_hidden(note):
        event.kind = "gap"
    elif rest is None:
        event.kind = "note"
    event.tuplets = [t.get("type", "") for t in note.findall("notations/tuplet")]
    add_chord_note(event, note)
    return event


def is_hidden(note: ET.Element) -> bool:
    return note.get("print-object") == "no" or note.findtext("notehead") == "none"


def add_chord_note(event: Event, note: ET.Element) -> None:
    pitch = note.find("pitch")
    if pitch is not None and not is_hidden(note):
        event.kind = "note"
        event.pitches.append(
            (pitch.findtext("step", ""), pitch.findtext("alter", "0"), pitch.findtext("octave", ""))
        )
    event.stem = event.stem or note.findtext("stem")
    # MuseScore writes a forward hook wherever another note follows, whichever way it's drawn
    event.beams = event.beams or tuple(
        (b.get("number", "1"), (b.text or "").split()[-1]) for b in note.findall("beam")
    )


def name_voices_of_forwards(events: list[Event]) -> list[Event]:
    """A forward belongs to the voice which it's in: of the next note, or the one before."""
    for index, event in enumerate(events):
        if event.voice:
            continue
        end = event.start + event.length
        after = next((e for e in events[index + 1 :] if e.voice), None)
        before = next((e for e in reversed(events[:index]) if e.voice), None)
        near = after if after is not None and after.start >= end else before
        if near is not None:
            event.voice, event.staff = near.voice, near.staff
    return events


def match_voices(expected: list[Event], actual: list[Event]) -> dict[str, str]:
    """Actual voice -> expected voice, one to one, so that most chords agree."""
    keys = [defaultdict(Counter), defaultdict(Counter)]  # type: ignore[var-annotated]
    for by_voice, events in zip(keys, (expected, actual), strict=True):
        for event in events:
            if event.kind != "gap":
                by_voice[event.voice][event.key()] += 1
    rows, columns = sorted(keys[0]), sorted(keys[1])
    common = np.array(
        [[(keys[0][r] & keys[1][c]).total() for c in columns] for r in rows], dtype=float
    ).reshape(len(rows), len(columns))
    pairs = zip(*linear_sum_assignment(-common), strict=True)
    return {columns[c]: rows[r] for r, c in pairs if common[r, c] > 0}


def tuplet_spans(events: list[Event], names: dict[str, str]) -> Counter[Hashable]:
    spans: Counter[Hashable] = Counter()
    started: dict[str, list[Fraction]] = defaultdict(list)
    for event in events:
        for kind in sorted(event.tuplets):  # start before stop
            if kind == "start":
                started[event.voice].append(event.start)
            elif started[event.voice]:
                start = started[event.voice].pop()
                spans[(names.get(event.voice, "?"), start, event.start)] += 1
    return spans


def gap_spans(events: list[Event], names: dict[str, str]) -> Counter[Hashable]:
    """Adjacent gaps are one, voices without anything printed have none."""
    printed = {e.voice for e in events if e.kind != "gap"}
    spans: dict[str, list[tuple[Fraction, Fraction]]] = defaultdict(list)
    for event in events:
        if event.kind != "gap" or event.voice not in printed or event.length == 0:
            continue
        voice = spans[event.voice]
        start = voice.pop()[0] if voice and voice[-1][1] == event.start else event.start
        voice.append((start, event.start + event.length))
    return Counter((names.get(v, "?"), *span) for v, gaps in spans.items() for span in gaps)


def categorize(
    events: list[Event], names: dict[str, str], polyphonic: set[str]
) -> dict[str, Counter[Hashable]]:
    printed = [e for e in events if e.kind != "gap"]
    notes = [e for e in printed if e.kind == "note"]
    return {
        "chords": Counter(e.key() for e in printed),
        "voices": Counter((names.get(e.voice, "?"), e.key()) for e in printed),
        "voice numbers": Counter((e.voice, e.key()) for e in printed),
        "gaps": gap_spans(events, names),
        "tuplets": tuplet_spans(events, names),
        "stems": Counter((e.key(), e.stem) for e in notes if e.staff in polyphonic),
        "beams": Counter((e.key(), e.beams) for e in notes if e.beams),
    }


Counts = dict[str, tuple[int, int, int]]  # category -> matches, expected, actual


def compare_measure(
    expected: list[Event], actual: list[Event]
) -> dict[str, tuple[Counter[Hashable], Counter[Hashable]]]:
    """Per category what is in the original and in the result."""
    voices = defaultdict(set)
    for event in expected:
        if event.kind != "gap":
            voices[event.staff].add(event.voice)
    polyphonic = {staff for staff, names in voices.items() if len(names) > 1}
    same = {e.voice: e.voice for e in expected}
    alone = {
        e.key(): e.stem
        for e in expected
        if not any(
            e.staff == o.staff
            and e.voice != o.voice
            and o.kind != "gap"
            and e.start < o.start + o.length
            and o.start < e.start + e.length
            for o in expected
        )
    }
    for event in actual:
        event.stem = event.stem or alone.get(event.key())
    left = categorize(expected, same, polyphonic)
    right = categorize(actual, match_voices(expected, actual), polyphonic)
    return {c: (left[c], right[c]) for c in CATEGORIES}


def to_tokens(root: ET.Element) -> list[list[EncodedSymbol]]:
    """
    The tokens of each part, with the numerators of time signatures and lengths of
    multi-measure rests, which homr reads with a CNN instead of the transformer.
    """
    result = []
    for part in read_parts(root):
        source = iter(part.measures)
        measures = PartTokenizer().tokenize(part)
        times: list[str] = []
        rests: list[int] = []
        for _ in measures:
            items = next(source).items
            at_time = {i.time: i for i in reversed(items) if isinstance(i, m.Time)}
            times += [f"timeSignature{at_time[t].beats}/" for t in sorted(at_time)]
            for rest in (i.measures for i in items if isinstance(i, m.MultipleRest)):
                rests.append(rest)
                for _ in range(rest - 1):
                    next(source, None)
        # As in the .tokens files: a chord has its slurs, beam and articulations once
        text = token_lines_to_str(normalize_barlines_and_repeats(measures))
        tokens = read_token_lines(text.splitlines())
        for symbol in tokens:
            if symbol.rhythm.startswith("timeSignature/"):
                symbol.rhythm = symbol.rhythm.replace("timeSignature/", times.pop(0))
            elif symbol.rhythm == MULTIREST:
                symbol.rhythm = f"rest_{rests.pop(0)}m"
        result.append(tokens)
    return result


def score_file(file: str) -> tuple[str, Counts | None, list[str]]:
    """Counts is None if the score has something which tokens can't represent."""
    try:
        root = ET.parse(file).getroot()  # noqa: S314
        tokens = to_tokens(root)
    except (ValueError, KeyError) as e:  # KeyError: not in the vocabulary, e.g. note_44
        return file, None, [f"skipped: {e}"]
    actual_root = generate_xml(XmlGeneratorArguments(), tokens, "")
    return file, *compare_scores(root, actual_root)


def compare_scores(expected_root: ET.Element, actual_root: ET.Element) -> tuple[Counts, list[str]]:
    counts = {c: np.zeros(3, dtype=int) for c in CATEGORIES}
    forwards = np.zeros(2, dtype=int)
    differences = []
    parts = zip(expected_root.findall("part"), actual_root.findall("part"), strict=True)
    for part_no, (expected_part, actual_part) in enumerate(parts):
        expected, actual = read_measures(expected_part), read_measures(actual_part)
        length = max(len(expected), len(actual))
        if len(expected) != len(actual):
            differences.append(f"part {part_no}: {len(expected)} -> {len(actual)} measures")
        for number in range(length):
            left_events = expected[number] if number < len(expected) else []
            right_events = actual[number] if number < len(actual) else []
            forwards += [sum(e.rhythm == "forward" for e in x) for x in (left_events, right_events)]
            result = compare_measure(left_events, right_events)
            for category, (left, right) in result.items():
                counts[category] += ((left & right).total(), left.total(), right.total())
                if left != right:
                    differences.append(
                        f"part {part_no} measure {number} {category}: "
                        f"missing {list((left - right).elements())} "
                        f"extra {list((right - left).elements())}"
                    )
    counts[FORWARDS] = np.array([0, *forwards])
    return {c: (int(v[0]), int(v[1]), int(v[2])) for c, v in counts.items()}, differences


def f1(matches: int, expected: int, actual: int) -> float:
    return 2 * matches / (expected + actual) if expected + actual else 1.0


DATASETS = {
    "lieder": os.path.join("datasets", "Lieder-main", "rendered_scores", "lc*.musicxml"),
    "quartets": os.path.join("datasets", "Lieder-main", "rendered_scores", "sq*.musicxml"),
    "pdmx": os.path.join("datasets", "pdmx", "rendered_scores", "*.musicxml"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="lieder")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="another seed takes other scores")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--differences", help="write what differs to this file")
    args = parser.parse_args()
    files = sorted(glob.glob(DATASETS[args.dataset]))
    random.Random(args.seed).shuffle(files)  # noqa: S311

    totals = {c: np.zeros(3, dtype=int) for c in [*CATEGORIES, FORWARDS]}
    scored, skipped, lines = 0, 0, []
    with Pool(args.workers) as pool:
        # Only as many files as needed: skipped ones are replaced by the next ones
        while scored < args.count and files:
            batch, files = files[: args.count - scored], files[args.count - scored :]
            for file, counts, differences in pool.imap(score_file, batch):
                lines += [f"{os.path.basename(file)} {d}" for d in differences]
                if counts is None:
                    skipped += 1
                    continue
                scored += 1
                for category, values in counts.items():
                    totals[category] += values
    if args.differences:
        with open(args.differences, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    print(f"{scored} scores, {skipped} skipped as tokens can't represent them")
    scores = {c: 100 * f1(*totals[c]) for c in CATEGORIES}
    for category, score in scores.items():
        matches, expected, actual = totals[category]
        print(f"{category:14} {score:6.2f}  ({matches} of {expected}, {actual} written)")
    print(f"forwards: {totals[FORWARDS][1]} in the originals, {totals[FORWARDS][2]} written")
    print(f"{'mean':14} {np.mean(list(scores.values())):6.2f}")


if __name__ == "__main__":
    main()
