# ruff: noqa: S101
import xml.etree.ElementTree as ET

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from training.transformer.training_vocabulary import read_token_lines

GRAND_STAFF = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
"""


def _generate(tokens: str) -> ET.Element:
    return generate_xml(XmlGeneratorArguments(), [read_token_lines(tokens.splitlines())], "")


def _voices(xml: ET.Element) -> dict[str, list[str]]:
    """Per voice its chords, e.g. 1C5E5:eighth, or r for a rest and h for a hidden one."""
    result: dict[str, list[str]] = {}
    for note in xml.iter("note"):
        voice = result.setdefault(note.findtext("voice", ""), [])
        name = note.findtext("pitch/step", "") + note.findtext("pitch/octave", "")
        if note.find("chord") is not None:
            head, note_type = voice[-1].split(":")
            voice[-1] = f"{head}{name}:{note_type}"
            continue
        if note.find("rest") is not None:
            name = "h" if note.get("print-object") == "no" else "r"
        voice.append(f"{note.findtext('staff')}{name}:{note.findtext('type')}")
    return result


def test_shared_rest_at_the_start_of_a_tuplet() -> None:
    # Issue 250: the second voice needs a rest which is part of its tuplet
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature3/4 . . . . .
note_2 C5 _ _ _ upper&note_2 G4 _ _ _ upper2
rest_12 _ _ _ _ upper
note_12 C5 _ _ beamStart upper&note_12 G4 _ _ beamStart upper2
note_12 C5 _ _ beamStop upper&note_12 G4 _ _ beamStop upper2
barline . . . . .""")
    assert xml.find(".//forward") is None
    second = [n for n in xml.iter("note") if n.findtext("voice") == "2"]
    rest = second[1]
    assert rest.get("print-object") == "no"
    assert rest.findtext("type") == "eighth"
    assert rest.findtext("time-modification/actual-notes") == "3"
    tuplets = [[t.get("type") for t in n.iter("tuplet")] for n in second]
    assert tuplets == [[], ["start"], [], ["stop"]]


def test_chord_is_written_from_the_lowest_note() -> None:
    xml = _generate("""clef_G2 _ _ _ _ upper
note_1 C5 _ _ _ upper&note_1 B4 _ _ _ upper&note_1 E4 _ _ _ upper
barline . . . . .""")
    assert _voices(xml) == {"1": ["1E4B4C5:whole"]}


def test_voice_which_moves_to_the_other_staff() -> None:
    # The lower staff has neither notes nor rests while the second voice of the upper one plays
    xml = _generate(GRAND_STAFF + """timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_4 E4 _ _ _ upper2
note_4 F4 _ _ _ upper2
barline . . . . .""")
    assert _voices(xml) == {"1": ["1C5:whole"], "5": ["2C3:half", "1E4:quarter", "1F4:quarter"]}


def test_second_voice_stays_if_the_other_staff_has_rests() -> None:
    xml = _generate(GRAND_STAFF + """timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_2 E4 _ _ _ upper2&rest_2 _ _ _ _ lower
barline . . . . .""")
    assert _voices(xml) == {
        "1": ["1C5:whole"],
        "2": ["1h:half", "1E4:half"],
        "5": ["2C3:half", "2r:half"],
    }


def test_tremolo_between_two_notes() -> None:
    xml = _generate(GRAND_STAFF + """timeSignature4/4 . . . . .
note_2 C4 _ tremolo _ upper&note_1 C3 _ _ _ lower
note_2 E4 _ tremolo _ upper
note_2 D4 _ _ _ upper
barline . . . . .""")
    upper = [n for n in xml.iter("note") if n.findtext("staff") == "1"]
    assert [n.findtext("type") for n in upper] == ["half"] * 3
    assert [n.findtext("duration") for n in upper] == ["1", "1", "2"]
    assert [t.get("type") for t in xml.iter("tremolo")] == ["start", "stop"]
    assert xml.find(".//tuplet") is None


def test_single_tremolos_which_fill_the_measure() -> None:
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature4/4 . . . . .
note_2 C4 _ tremolo _ upper
note_2 E4 _ tremolo _ upper
barline . . . . .""")
    assert [t.get("type") for t in xml.iter("tremolo")] == ["single", "single"]


def test_three_voices_in_two_positions() -> None:
    # The eighths of the third voice share a position with the half note
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature2/4 . . . . .
note_4 C5 _ _ _ upper&note_2 C4 _ _ _ upper2
note_4 D5 _ _ _ upper&note_4 E4 _ _ _ upper2
barline . . . . .""")
    assert _voices(xml) == {
        "1": ["1C5:quarter", "1D5:quarter"],
        "2": ["1C4:half"],
        "3": ["1h:quarter", "1E4:quarter"],
    }


def test_rest_which_fills_a_measure() -> None:
    xml = _generate(GRAND_STAFF + """timeSignature3/4 . . . . .
note_2. C5 _ _ _ upper&rest_2. _ _ _ _ lower
barline . . . . .""")
    assert [r.get("measure") for r in xml.iter("rest")] == ["yes"]


def test_tuplet_with_a_dotted_note() -> None:
    # A dotted eighth in a triplet is as long as a 16th, but no tuplet on its own
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature1/4 . . . . .
note_12. C5 _ _ beamStart upper
note_24 D5 _ _ beamContinue upper
note_12 E5 _ _ beamStop upper
barline . . . . .""")
    tuplets = [[t.get("type") for t in n.iter("tuplet")] for n in xml.iter("note")]
    assert tuplets == [["start"], [], ["stop"]]


def test_stems_only_where_voices_overlap() -> None:
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature3/4 . . . . .
note_4 C5 _ _ _ upper
note_2 C5 _ _ _ upper&note_2 E4 _ _ _ upper2
barline . . . . .""")
    stems = [n.findtext("stem") for n in xml.iter("note") if n.find("pitch") is not None]
    assert stems == [None, "up", "down"]


def test_tie_if_the_voice_gets_another_number() -> None:
    # In the first measure only the second position is complete, so it's voice 1 there
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature2/4 . . . . .
note_4 C5 _ _ _ upper&note_2 E4 _ _ slurStart upper2
barline . . . . .
note_2 C5 _ _ _ upper&note_2 E4 _ _ slurStop upper2
barline . . . . .""")
    tied = [n for n in xml.iter("note") if n.find("tie") is not None]
    assert [(n.findtext("pitch/step"), n.findtext("voice")) for n in tied] == [
        ("E", "1"),
        ("E", "2"),
    ]
    assert xml.find(".//slur") is None


def test_dotted_tremolo_is_a_triplet_of_its_own() -> None:
    xml = _generate("""clef_G2 _ _ _ _ upper
timeSignature2/4 . . . . .
note_6. C5 _ _ _ upper&note_6. E5 _ tremolo _ upper
note_6. D5 _ _ _ upper&note_6. F5 _ tremolo _ upper
barline . . . . .""")
    tuplets = [[t.get("type") for t in n.iter("tuplet")] for n in xml.iter("note")]
    assert tuplets == [["start", "stop"]] * 4
