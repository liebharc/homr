# ruff: noqa: S101

from pathlib import Path

import pytest

from training.omr_datasets.convert_lieder import MeasureCutter, is_grandstaff
from training.omr_datasets.music_xml_parser import Measure, music_xml_string_to_tokens
from training.omr_datasets.notehead_check import Noteheads
from training.omr_datasets.verovio_staffs import (
    has_two_clefs_at_once,
    render,
    shows_tokens,
)
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)

TREBLE = "<sign>G</sign><line>2</line>"
BASS = "<sign>F</sign><line>4</line>"


def _clef(clef: str, staff: int = 1, after_barline: bool = False) -> str:
    after = ' after-barline="yes"' if after_barline else ""
    return f'<clef number="{staff}"{after}>{clef}</clef>'


def _attributes(*clefs: str, start: str = "") -> str:
    return f"<attributes>{start}{''.join(clefs)}</attributes>"


def _note(step: str, octave: int, staff: int = 1) -> str:
    return (
        f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>4</duration>"
        f"<voice>{staff}</voice><type>whole</type><staff>{staff}</staff></note>"
    )


def _measures(*contents: str) -> list[Measure]:
    measures = "".join(f'<measure number="{i}">{c}</measure>' for i, c in enumerate(contents, 1))
    return music_xml_string_to_tokens(
        f'<score-partwise version="4.0"><part id="P1">{measures}</part></score-partwise>'
    )[0]


DIVISIONS = "<divisions>1</divisions>"


def _changes_to_bass() -> list[Measure]:
    return _measures(
        _attributes(_clef(TREBLE), start=DIVISIONS) + _note("B", 4),
        _attributes(_clef(BASS, after_barline=True)) + _note("D", 3),
        _note("E", 3),
    )


def test_clef_applies_to_its_own_measure() -> None:
    symbols = MeasureCutter(_changes_to_bass()).extract_measures(3)
    assert token_lines_to_str(symbols) == """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
note_1 B4 _ _ _ upper
barline . . . . .
clef_F4 _ _ _ _ upper
note_1 D3 _ _ _ upper
barline . . . . .
note_1 E3 _ _ _ upper
barline . . . . ."""


def test_line_starts_with_the_previous_clef() -> None:
    cutter = MeasureCutter(_changes_to_bass())
    cutter.extract_measures(1)
    assert token_lines_to_str(cutter.extract_measures(1)) == """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
clef_F4 _ _ _ _ upper
note_1 D3 _ _ _ upper
barline . . . . ."""
    assert token_lines_to_str(cutter.extract_measures(1)).startswith("clef_F4 _ _ _ _ upper\n")


def test_two_clefs_of_one_staff_in_the_first_measure() -> None:
    clefs = _attributes(_clef(TREBLE), _clef(BASS, after_barline=True), start=DIVISIONS)
    measures = _measures(clefs + _note("D", 3))
    assert not is_grandstaff(measures)
    assert token_lines_to_str(MeasureCutter(measures).extract_measures(1)).split("\n")[:3] == [
        "clef_G2 _ _ _ _ upper",
        "keySignature_0 . . . . .",
        "clef_F4 _ _ _ _ upper",
    ]


def test_two_clefs_at_once_are_found(tmp_path: Path) -> None:
    file = tmp_path / "score.musicxml"
    file.write_text(f"<score>{_attributes(_clef(TREBLE), _clef(BASS, 1, True))}</score>")
    assert has_two_clefs_at_once(str(file))
    file.write_text(f"<score>{_attributes(_clef(TREBLE), _clef(BASS, 2))}</score>")
    assert not has_two_clefs_at_once(str(file))


def test_both_staves_change_at_the_start_of_a_line() -> None:
    backup = "<backup><duration>4</duration></backup>"
    measures = _measures(
        _attributes(_clef(TREBLE), _clef(BASS, 2), start=DIVISIONS + "<staves>2</staves>")
        + _note("B", 4)
        + backup
        + _note("D", 3, 2),
        _attributes(_clef(BASS, 1, True), _clef(TREBLE, 2, True))
        + _note("D", 3)
        + backup
        + _note("B", 4, 2),
    )
    cutter = MeasureCutter(measures)
    cutter.extract_measures(1)
    assert token_lines_to_str(cutter.extract_measures(1)).split("\n")[:3] == [
        "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
        "keySignature_0 . . . . .",
        "clef_F4 _ _ _ _ upper&clef_G2 _ _ _ _ lower",
    ]


@pytest.mark.parametrize("after_barline", [True, False])
def test_verovio_draws_what_the_tokens_say(tmp_path: Path, after_barline: bool) -> None:
    # A clef change in every measure, so that lines start with one
    contents = [_attributes(_clef(TREBLE), start=DIVISIONS) + _note("B", 4)]
    for _ in range(30):
        contents.append(_attributes(_clef(BASS, 1, after_barline)) + _note("D", 3))
        contents.append(_attributes(_clef(TREBLE, 1, after_barline)) + _note("B", 4))
    measures = "".join(f'<measure number="{i}">{c}</measure>' for i, c in enumerate(contents))
    part = '<score-part id="P1"><part-name>Piano</part-name></score-part>'
    xml = f"""<score-partwise version="4.0"><part-list>{part}</part-list>
      <part id="P1">{measures}</part></score-partwise>"""
    file = tmp_path / "score.musicxml"
    file.write_text(xml)
    systems = render(str(file), "score").systems
    assert len(systems) > 1
    cutter = MeasureCutter(music_xml_string_to_tokens(xml)[0])
    lines = [cutter.extract_measures(system.bars) for system in systems]
    for system, tokens in zip(systems, lines, strict=True):
        assert shows_tokens(system.drawn, tokens)
        without_first_clef = [t for t in tokens if t is not tokens[0]]
        assert not shows_tokens(system.drawn, without_first_clef)


def test_noteheads_must_fit_to_the_tokens(tmp_path: Path) -> None:
    lines = "".join(
        f'<polyline class="StaffLines" fill="none" points="0,{y} 500,{y}" />'
        for y in range(100, 141, 10)
    )
    # On the middle line: B4 in the treble clef, D3 in the bass clef
    note = '<path class="Note" transform="matrix(1,0,0,1,50,120)" d="M0,-5 L10,5"/>'
    svg = tmp_path / "score-1.svg"
    svg.write_text(f"<svg>{lines}{note}</svg>")
    noteheads = Noteheads(str(svg))

    def match(*tokens: str) -> bool:
        return noteheads.match(read_token_lines(list(tokens)), 100, 140)

    treble, bass = "clef_G2 _ _ _ _ upper", "clef_F4 _ _ _ _ upper"
    assert match(treble, "note_4 B4 _ _ _ upper")
    assert match(bass, "note_4 D3 _ _ _ upper")
    assert not match(treble, "note_4 D3 _ _ _ upper")
    assert not match(treble, "note_4 B4 _ _ _ upper", "note_4 B4 _ _ _ upper")
