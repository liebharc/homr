# ruff: noqa: S101

"""The tokens of the training data hold what is drawn, and homr writes them back."""

import xml.etree.ElementTree as ET

import pytest

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import (
    EncodedSymbol,
    Vocabulary,
    remove_duplicated_symbols,
)
from training.omr_datasets.convert_lieder import contains_only_supported_clefs
from training.omr_datasets.humdrum_kern_parser import (
    convert_kern_to_parts,
    convert_kern_to_tokens,
)
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens
from training.omr_datasets.photo_paste import measures_from
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)

HEADER = "clef_G2 _ _ _ _ upper\nkeySignature_0 . . . . .\ntimeSignature/4 . . . . .\n"


def _score(*measures: str, beats: int = 4, beat_type: int = 4) -> str:
    attributes = f"""<attributes><divisions>2</divisions><time><beats>{beats}</beats>
      <beat-type>{beat_type}</beat-type></time><clef><sign>G</sign><line>2</line></clef>
      </attributes>"""
    body = "".join(
        f'<measure number="{i}">{attributes if i == 1 else ""}{m}</measure>'
        for i, m in enumerate(measures, 1)
    )
    return f'<score-partwise version="4.0"><part id="P1">{body}</part></score-partwise>'


def _note(step: str, duration: int, kind: str, notations: str = "") -> str:
    return f"""<note><pitch><step>{step}</step><octave>5</octave></pitch>
      <duration>{duration}</duration><voice>1</voice><type>{kind}</type>
      <notations>{notations}</notations></note>"""


def _tokens(xml: str, sounding_pitch: bool = False) -> list[EncodedSymbol]:
    return [s for m in music_xml_string_to_tokens(xml, sounding_pitch)[0] for s in m]


def _generate(tokens: str) -> ET.Element:
    return generate_xml(XmlGeneratorArguments(), [read_token_lines(tokens.splitlines())], "")


@pytest.mark.parametrize("mark", ["mordent", "inverted-mordent", "turn", "trill-mark"])
def test_ornaments_come_back(mark: str) -> None:
    notations = f"<ornaments><{mark}/></ornaments>"
    symbols = _tokens(_score(_note("C", 8, "whole", notations)))
    assert all(s.articulation in Vocabulary().articulation for s in symbols)
    xml = _generate(token_lines_to_str(symbols))
    assert [e.tag for e in xml.iterfind(".//ornaments/*")] == [mark]


def test_marks_stay_in_their_voice() -> None:
    line = "note_4 C5 _ staccato _ upper&note_4 E4 _ staccato_tenuto _ upper2"
    assert token_lines_to_str(read_token_lines([line])) == line


def test_tremolo_between_notes_comes_back_in_a_measure_of_the_right_length() -> None:
    def half(step: str, side: str) -> str:
        tremolo = f'<ornaments><tremolo type="{side}">3</tremolo></ornaments>'
        return _note(step, 2, "half", tremolo).replace(
            "<notations>",
            "<time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes>"
            "</time-modification><notations>",
        )

    # Only this measure, so its length doesn't tell the two kinds of tremolo apart
    source = _score(half("C", "start") + half("E", "stop"), beats=2)
    symbols = _tokens(source)
    marks = [s.articulation for s in symbols if s.rhythm.startswith("note")]
    assert marks == ["tremoloStart", "tremoloStop"]
    xml = _generate(token_lines_to_str(symbols))
    assert [t.get("type") for t in xml.iter("tremolo")] == ["start", "stop"]
    assert xml.findtext(".//beats") == "2"
    # The benchmarks don't tell them apart
    benchmark = [s.articulation for s in _tokens(source, True) if s.rhythm.startswith("note")]
    assert benchmark == ["tremolo", "tremolo"]


@pytest.mark.parametrize(
    ("beats", "duration", "drawn", "length"),
    [(3, 6, "rest_1", "rest_2."), (2, 4, "rest_1", "rest_2"), (8, 16, "rest_0", "rest_1")],
)
def test_whole_bar_rest(beats: int, duration: int, drawn: str, length: str) -> None:
    rest = f'<note><rest measure="yes"/><duration>{duration}</duration></note>'
    score = _score(rest, beats=beats)
    for sounding_pitch, expected in ((False, drawn), (True, length)):
        symbols = _tokens(score, sounding_pitch)
        assert [s.rhythm for s in symbols if s.rhythm.startswith("rest")] == [expected]


def test_whole_bar_rests_do_not_change_the_meter() -> None:
    """In 3/4 the rests of the second voice and of the lower staff are written as whole rests."""
    xml = _generate("""clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature/4 . . . . .
note_2. C5 _ _ _ upper&rest_1 _ _ _ _ upper2&rest_1 _ _ _ _ lower
barline . . . . .
rest_1 _ _ _ _ upper&rest_1 _ _ _ _ lower
barline . . . . .
rest_1 _ _ _ _ upper&rest_1 _ _ _ _ lower
barline . . . . .""")
    assert xml.findtext(".//beats") == "3"
    durations = {n.findtext("duration") for n in xml.iter("note")}
    assert len(durations) == 1
    assert all(r.get("measure") == "yes" for r in xml.iter("rest"))


def test_drum_part_with_a_normal_clef_is_not_supported() -> None:
    drum = """<note><unpitched><display-step>E</display-step><display-octave>4</display-octave>
      </unpitched><duration>8</duration><type>whole</type></note>"""
    assert not contains_only_supported_clefs(_tokens(_score(drum)))
    assert contains_only_supported_clefs(_tokens(_score(_note("C", 8, "whole"))))


KERN = """**kern\t**kern
*clefF4\t*clefG2
*k[]\t*k[]
*M3/4\t*M3/4
2.r\t4c
.\t2d
=\t=
*clefF4\t*
2.C\t2.c
==\t==
*-\t*-"""


def test_kern_tokens_have_the_drawn_clefs_and_rests() -> None:
    symbols = convert_kern_to_tokens(KERN.splitlines())
    lower = [s.rhythm for s in symbols if s.position == "lower"]
    assert lower == ["clef_F4", "rest_1", "clef_F4", "note_2."]


def test_kern_references_of_the_benchmarks_keep_the_lengths() -> None:
    lower = convert_kern_to_parts(KERN.splitlines())[0]
    timed = [s.rhythm for s in lower if s.rhythm.startswith(("clef", "note", "rest"))]
    assert timed == ["clef_F4", "rest_2.", "note_2."]


def test_kern_pickup_keeps_its_rest() -> None:
    kern = KERN.replace("2.r\t4c\n.\t2d", "4r\t4c")
    symbols = convert_kern_to_tokens(kern.splitlines())
    assert [s.rhythm for s in symbols if s.rhythm.startswith("rest")] == ["rest_4"]


def test_excerpt_has_no_ends_of_earlier_slurs_and_ties() -> None:
    start = '<tied type="start"/><slur number="1" type="start"/>'
    end = '<tied type="stop"/><slur number="1" type="stop"/>'
    whole = [_note("C", 8, "whole", curves) for curves in (start, end + start, end)]
    excerpt = measures_from(_score(*whole), 1, 2)
    slurs = [s.slur for s in _tokens(excerpt) if s.rhythm.startswith("note")]
    assert slurs == ["slurStart_slurStart", "slurStop_slurStop"]


def test_beam_goes_on_next_to_an_unbeamed_note_of_its_position() -> None:
    xml = _generate(HEADER + """note_8 C5 _ _ beamStart upper&note_4 E5 _ _ _ upper
note_8 D5 _ _ beamStop upper
rest_2. _ _ _ _ upper
barline . . . . .""")
    assert [b.text for b in xml.iter("beam")] == ["begin", "end"]


@pytest.mark.parametrize("symbol", ["note_{} C5", "rest_{} _"])
def test_first_one_of_two_equal_symbols_is_kept(symbol: str) -> None:
    """A longer one would break up the run which the first belongs to."""
    chord = "&".join(f"{symbol.format(length)} _ _ _ upper" for length in (32, 4))
    kept = remove_duplicated_symbols(read_token_lines([chord]))
    assert [s.rhythm for s in kept] == [symbol.format(32).split()[0]]
