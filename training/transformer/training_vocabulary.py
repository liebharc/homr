import json
import re
from collections import defaultdict

import torch

from homr.transformer.configs import default_config
from homr.transformer.vocabulary import (
    BEAMS,
    EncodedSymbol,
    Vocabulary,
    has_rhythm_symbol_a_position,
    is_beamable,
    is_lower_position,
    is_upper_or_has_no_position,
    sort_token_chords,
)

vocab = Vocabulary()

NOTE_TO_DIATONIC = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}

CLEF_ANCHORS = {
    "clef_G1": "D5",
    "clef_G2": "B4",
    "clef_F3": "F3",
    "clef_F4": "D3",
    "clef_F5": "B2",
    "clef_C1": "G4",
    "clef_C2": "E4",
    "clef_C3": "C4",
    "clef_C4": "A3",
    "clef_C5": "F3",
    # Pitches are written pitches, so an octave clef has the anchor of its base clef
    "clef_G2_8vb": "B4",
    "clef_G2_8va": "B4",
    "clef_F4_8vb": "D3",
    "clef_F4_8va": "D3",
}


def check_token_line(line: EncodedSymbol) -> None:
    if (
        line.rhythm not in vocab.rhythm
        or line.lift not in vocab.lift
        or line.articulation not in vocab.articulation
        or line.pitch not in vocab.pitch
        or line.position not in vocab.position
        or line.slur not in vocab.slur
    ):
        raise ValueError("Invalid symbol " + str(line))

    if not line.is_valid():
        raise ValueError("Invalid combination " + str(line))


def check_token_lines(lines: list[EncodedSymbol]) -> None:
    for line in lines:
        check_token_line(line)


def _symbol_to_sortable(symbol: EncodedSymbol) -> int:
    position = 10000000 if is_lower_position(symbol.position) else 0
    if "note" in symbol.rhythm:
        return (
            vocab.pitch[symbol.pitch] * len(vocab.rhythm) + vocab.rhythm[symbol.rhythm] + position
        )
    if "rest" in symbol.rhythm:
        return 100000 + vocab.rhythm[symbol.rhythm] + position
    return 1000000 + position


_BEAM_PRIORITY = ["beamContinue", "beamStart", "beamStop"]


def _single_beam(slurs: set[str]) -> set[str]:
    """
    A voice has one beam state per chord. Two voices which share a position
    can disagree, then the beam which continues wins.
    """
    beams = [b for b in _BEAM_PRIORITY if b in slurs]
    return {s for s in slurs if s not in BEAMS or s == beams[0]}


def _chord_to_str(chord: list[EncodedSymbol]) -> str:
    sorted_chord = sorted(chord, key=_symbol_to_sortable)
    slurs_by_position: dict[str, set[str]] = defaultdict(set)
    upper_artics = set()
    lower_artics = set()

    annotation_resorted: list[EncodedSymbol] = []
    for symbol in sorted_chord:
        # Dynamic modifiers live in the articulation branch of a dynamic symbol,
        # but belong to that dynamic rather than to the notes at the same position.
        # Keep them attached so they cannot be moved onto a control symbol such as
        # voltaStart when annotations are consolidated below.
        if symbol.rhythm.startswith("dynamic"):
            annotation_resorted.append(symbol)
            continue

        artic_stripped, symbol_stripped = symbol.strip_articulations([], remove_all=True)
        slur_stripped, symbol_stripped = symbol_stripped.strip_slurs([], remove_all=True)
        for articulation in artic_stripped:
            if is_lower_position(symbol.position):
                lower_artics.add(articulation)
            else:
                upper_artics.add(articulation)
        for slur in slur_stripped:
            slurs_by_position[symbol.position].add(slur)

        annotation_resorted.append(symbol_stripped)

    def _remove_item_helper(s: set, input_item: str) -> set[str]:
        if len(s) > 1:
            s.discard(input_item)
        return s

    upper_artics = _remove_item_helper(upper_artics, ".")
    lower_artics = _remove_item_helper(lower_artics, ".")
    for position, slurs in slurs_by_position.items():
        voice_slurs = _single_beam(_remove_item_helper(slurs, "."))
        in_voice = [idx for idx, s in enumerate(annotation_resorted) if s.position == position]
        # Two voices can share a position, the beam belongs to a note which can have one
        beamed = next((idx for idx in in_voice if is_beamable(annotation_resorted[idx])), None)
        beams = [s for s in voice_slurs if s in BEAMS]
        if beamed is not None and beamed != in_voice[0] and beams:
            voice_slurs = voice_slurs - set(beams)
            annotation_resorted[beamed] = annotation_resorted[beamed].add_slurs(beams)
        if voice_slurs:
            annotation_resorted[in_voice[0]] = annotation_resorted[in_voice[0]].add_slurs(
                list(voice_slurs)
            )

    if len(upper_artics) > 0:
        first_upper = next(
            (
                idx
                for idx, s in enumerate(annotation_resorted)
                if s.rhythm.startswith(("note", "rest")) and is_upper_or_has_no_position(s.position)
            ),
            None,
        )
        if first_upper is not None:
            annotation_resorted[first_upper] = annotation_resorted[first_upper].add_articulations(
                list(upper_artics)
            )
    if len(lower_artics) > 0:
        first_lower = next(
            (
                idx
                for idx, s in enumerate(annotation_resorted)
                if s.rhythm.startswith(("note", "rest")) and is_lower_position(s.position)
            ),
            None,
        )
        if first_lower is not None:
            annotation_resorted[first_lower] = annotation_resorted[first_lower].add_articulations(
                list(lower_artics)
            )
    return str.join("&", [str(c) for c in annotation_resorted])


def calc_ratio_of_tuplets(symbols: list[EncodedSymbol]) -> float:
    tuplets = [s for s in symbols if s.is_tuplet()]
    return float(len(tuplets)) / len(symbols)


def token_lines_to_str(symbols: list[EncodedSymbol]) -> str:
    chords = sort_token_chords(symbols)
    chord_strings = [_chord_to_str(c) for c in chords]
    return str.join("\n", chord_strings)


def _pitch_to_diatonic(pitch: str) -> int | None:
    match = re.match(r"^([A-G])[#bN]*([0-9])$", pitch)
    if not match:
        return None
    note, octave = match.groups()
    return int(octave) * 7 + NOTE_TO_DIATONIC[note]


def _clef_anchor(clef: str) -> int | None:
    if clef not in CLEF_ANCHORS:
        return None
    return _pitch_to_diatonic(CLEF_ANCHORS[clef])


def staff_offsets(tokens: list[EncodedSymbol]) -> list[tuple[bool, int]]:
    """
    Where each note is drawn: whether it's on the lower staff, and its diatonic steps
    above the middle line of that staff, given the clefs.
    """
    anchors = {
        "upper": _clef_anchor("clef_G2"),
        "lower": _clef_anchor("clef_F4"),
    }
    result = []
    for symbol in tokens:
        position_type = symbol.position.removesuffix(
            "2"
        )  # ignore the difference between upper/upper2 or lower/lower2
        if symbol.rhythm.startswith("clef"):
            anchor = _clef_anchor(symbol.rhythm)
            if anchor is None:
                continue
            if position_type in anchors:
                anchors[position_type] = anchor
            else:
                anchors["upper"] = anchor
                anchors["lower"] = anchor
            continue

        if not symbol.rhythm.startswith("note"):
            continue

        absolute_val = _pitch_to_diatonic(symbol.pitch)
        if absolute_val is None:
            continue

        anchor = anchors.get(position_type, anchors["upper"])
        if anchor is None:
            raise ValueError("Failed to get anchor")
        result.append((position_type == "lower", absolute_val - anchor))
    return result


def clef_offset(clef: str) -> int:
    """The line a clef is drawn on, in diatonic steps above the middle line of the staff."""
    pitch_of_line = {"G": "G4", "F": "F3", "C": "C4"}[clef.removeprefix("clef_")[0]]
    line, anchor = _pitch_to_diatonic(pitch_of_line), _clef_anchor(clef)
    if line is None or anchor is None:
        raise ValueError("Failed to get the line of " + clef)
    return line - anchor


def max_ledger_lines(tokens: list[EncodedSymbol]) -> int:
    # The outer staff lines are 4 steps from the middle line, every second step after them
    # is a ledger line. A note in the space beyond a ledger line doesn't need another one.
    return max((max(0, (abs(offset) - 4) // 2) for _, offset in staff_offsets(tokens)), default=0)


def read_token_lines(lines: list[str]) -> list[EncodedSymbol]:
    """
    Parse lines from a ``.tokens`` file into a flat encoded-symbol sequence.

    Each input line represents one musical time position. Chord members are separated
    by ``&``; all members after the first are preceded in the returned sequence by an
    explicit ``EncodedSymbol("chord")`` marker. Legacy four-field entries default to
    the upper staff position, while five-field entries include their position. Entries
    containing ``tieSlur`` are ignored.

    Args:
        lines: Raw lines read from a token file.

    Returns:
        Flat sequence of encoded symbols ready for validation or tensor conversion.
    """
    result = []
    for line in lines:
        entries = line.split("&")
        for i, entry in enumerate(entries):
            if "tieSlur" in entry:
                continue
            parts = entry.strip().split()
            if len(parts) == 6:
                rhythm, pitch, lift, articulation, slur, position = parts
            elif len(parts) == 5:
                rhythm, pitch, lift, articulation, slur = parts
                position = "upper"
            else:
                # Needed for validation; those are just placeholder values
                rhythm, pitch, lift, articulation = parts
                slur = "."
                position = "upper"
            symbol = EncodedSymbol(rhythm, pitch, lift, articulation, slur, position)
            is_first = i == 0
            if not is_first:
                result.append(EncodedSymbol("chord"))

            result.append(symbol)

    return result


def read_tokens(filepath: str) -> list[EncodedSymbol]:
    with open(filepath, encoding="utf-8") as f:
        lines = f.readlines()
        return read_token_lines(lines)


class DecoderBranches:
    def __init__(
        self,
        rhythms: torch.Tensor,
        pitchs: torch.Tensor,
        lifts: torch.Tensor,
        articulations: torch.Tensor,
        positions: torch.Tensor,
        slurs: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        self.rhythms = rhythms
        self.pitchs = pitchs
        self.lifts = lifts
        self.articulations = articulations
        self.positions = positions
        self.slurs = slurs
        self.mask = mask


def to_decoder_branches(symbols: list[EncodedSymbol]) -> DecoderBranches:
    nonote_token = default_config.nonote_token
    begin_of_seq = vocab.rhythm["BOS"]
    end_of_seq = vocab.rhythm["EOS"]
    rhythms = [begin_of_seq]
    pitchs = [nonote_token]
    lifts = [nonote_token]
    articulations = [nonote_token]
    slurs = [nonote_token]
    position = [nonote_token]
    mask = [True]
    for symbol in symbols:
        rhythms.append(vocab.rhythm[symbol.rhythm])
        pitchs.append(vocab.pitch[symbol.pitch])
        lifts.append(vocab.lift[symbol.lift])
        articulations.append(vocab.articulation[symbol.articulation])
        position.append(vocab.position[symbol.position])
        slurs.append(vocab.slur[symbol.slur])
        mask.append(True)

    rhythms.append(end_of_seq)
    pitchs.append(nonote_token)
    lifts.append(nonote_token)
    articulations.append(nonote_token)
    position.append(nonote_token)
    slurs.append(nonote_token)
    mask.append(True)

    while len(rhythms) < default_config.max_seq_len:
        rhythms.append(default_config.pad_token)
        pitchs.append(nonote_token)
        lifts.append(nonote_token)
        articulations.append(nonote_token)
        position.append(nonote_token)
        slurs.append(nonote_token)
        mask.append(False)

    return DecoderBranches(
        rhythms=torch.tensor(rhythms),
        lifts=torch.tensor(lifts),
        articulations=torch.tensor(articulations),
        pitchs=torch.tensor(pitchs),
        positions=torch.tensor(position),
        slurs=torch.tensor(slurs),
        mask=torch.tensor(mask),
    )


class VocabularyStats:
    def __init__(self) -> None:
        self.rhythm: dict[str, int] = defaultdict(int)
        self.lift: dict[str, int] = defaultdict(int)
        self.articulation: dict[str, int] = defaultdict(int)
        self.pitch: dict[str, int] = defaultdict(int)
        self.slur: dict[str, int] = defaultdict(int)
        self.max_seq_len = 0

    def add_lines(self, lines: list[EncodedSymbol]) -> None:
        for line in lines:
            self.rhythm[line.rhythm] += 1
            self.lift[line.lift] += 1
            self.articulation[line.articulation] += 1
            self.slur[line.slur] += 1
            self.pitch[line.pitch] += 1
        self.max_seq_len = max(self.max_seq_len, len(lines))

    def __str__(self) -> str:
        lines = [
            json.dumps(self.rhythm, indent=2, sort_keys=True),
            json.dumps(self.lift, indent=2, sort_keys=True),
            json.dumps(self.articulation, indent=2, sort_keys=True),
            json.dumps(self.slur, indent=2, sort_keys=True),
            json.dumps(self.pitch, indent=2, sort_keys=True),
            f"max_seq_len={self.max_seq_len}",
        ]
        return str.join("\n", lines)

    def __repr__(self) -> str:
        return str(self)


def map_rhythm_symbol_with_position() -> torch.Tensor:
    rhythm_vocab = vocab.rhythm
    rhythm_map = torch.zeros(len(rhythm_vocab), dtype=torch.bool)
    for rhythm, idx in rhythm_vocab.items():
        if has_rhythm_symbol_a_position(rhythm):
            rhythm_map[idx] = True
    return rhythm_map


if __name__ == "__main__":
    import glob
    import os
    import sys

    from homr.simple_logging import eprint

    stats = VocabularyStats()
    errors: set[str] = set()
    i = 0
    if len(sys.argv) > 1:
        files = []
        for index_path in sys.argv[1:]:
            index_file = open(index_path)
            index_lines = index_file.readlines()
            index_file.close()
            files.extend([line.strip().split(",")[1] for line in index_lines])
    else:
        exclude = "validation"
        files = [
            f
            for f in glob.glob(os.path.join("datasets", "**", "*.tokens"), recursive=True)
            if exclude not in f.split(os.sep)
        ]
    for file in files:
        try:
            tokens = read_tokens(file)
            stats.add_lines(tokens)
            check_token_lines(tokens)
            i += 1
            if i % 1000 == 0:
                eprint(i, len(errors))
        except Exception as e:
            eprint("======", file, "======")
            eprint(e)
            errors.add(file)

    eprint("Stats", stats)
