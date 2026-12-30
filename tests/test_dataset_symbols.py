# ruff: noqa: S101

"""The tokens of the training data say what the images show."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol
from training.omr_datasets.convert_grandstaff import has_graces_without_duration
from training.omr_datasets.convert_lieder import MeasureCutter, remove_voltas
from training.omr_datasets.humdrum_kern_parser import convert_kern_to_tokens
from training.omr_datasets.music_xml_parser import Measure, music_xml_string_to_tokens
from training.omr_datasets.verovio_fonts import FONTS
from training.omr_datasets.verovio_staffs import _rasterize, render

ATTRIBUTES = """<attributes><divisions>1</divisions><key><fifths>{key}</fifths></key>
  <time><beats>4</beats><beat-type>{beat_type}</beat-type></time>
  <clef><sign>G</sign><line>2</line></clef></attributes>"""
NOTE = """<note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration>
  <type>whole</type></note>"""
VOLTA = """<barline location="left"><ending number="1" type="start"/></barline>"""
VOLTA_STOP = """<barline location="right"><ending number="1" type="stop"/>
  <repeat direction="backward"/></barline>"""


def _part(*measures: str, number: int = 1) -> str:
    body = "".join(f'<measure number="{i}">{m}</measure>' for i, m in enumerate(measures, 1))
    return f'<part id="P{number}">{body}</part>'


def _score(*parts: str) -> str:
    names = "".join(
        f'<score-part id="P{i}"><part-name/></score-part>' for i in range(1, len(parts) + 1)
    )
    return (
        f'<score-partwise version="4.0"><part-list>{names}</part-list>'
        f"{''.join(parts)}</score-partwise>"
    )


def _measures(*measures: str) -> list[Measure]:
    return music_xml_string_to_tokens(_score(_part(*measures)))[0]


def _rhythms(symbols: list[EncodedSymbol]) -> list[str]:
    return [s.rhythm for s in symbols]


def test_measure_rest_keeps_its_fermata() -> None:
    rest = """<note><rest measure="yes"/><duration>4</duration>
      <notations><fermata/></notations></note>"""
    symbols = MeasureCutter(_measures(ATTRIBUTES.format(key=0, beat_type=4) + rest))
    rests = [s for s in symbols.extract_measures(1) if s.rhythm.startswith("rest")]
    assert [(s.rhythm, s.articulation) for s in rests] == [("rest_1", "fermata")]


def test_hidden_time_signature_has_no_token() -> None:
    attributes = ATTRIBUTES.format(key=0, beat_type=4)
    hidden = attributes.replace("<time>", '<time print-object="no">')
    assert "timeSignature/4" in _rhythms(
        MeasureCutter(_measures(attributes + NOTE)).extract_measures(1)
    )
    assert "timeSignature/4" not in _rhythms(
        MeasureCutter(_measures(hidden + NOTE)).extract_measures(1)
    )


def test_line_starts_with_a_volta_and_a_new_key() -> None:
    cutter = MeasureCutter(
        _measures(
            ATTRIBUTES.format(key=0, beat_type=4) + NOTE,
            VOLTA + ATTRIBUTES.format(key=-4, beat_type=2) + NOTE,
        )
    )
    cutter.extract_measures(1)
    assert _rhythms(cutter.extract_measures(1))[:5] == [
        "clef_G2",
        "keySignature_-4",
        "timeSignature/2",
        "voltaStart",
        "note_1",
    ]


def test_verovio_draws_the_volta_above_the_first_part(tmp_path: Path) -> None:
    measures = [ATTRIBUTES.format(key=0, beat_type=4) + NOTE, VOLTA + NOTE + VOLTA_STOP]
    file = tmp_path / "piece.musicxml"
    file.write_text(_score(_part(*measures), _part(*measures, number=2)))
    assert [s.voltas for s in render(str(file), "piece").systems] == [{0}]


def test_remove_voltas() -> None:
    dynamic = EncodedSymbol("dynamic_f", "_", "_", "_", "_", "upper")
    symbols = [EncodedSymbol("voltaStart"), EncodedSymbol("chord"), dynamic]
    assert remove_voltas([*symbols, EncodedSymbol("voltaStop")]) == [dynamic]


@pytest.mark.parametrize("font", FONTS)
def test_dynamics_with_text_are_drawn(tmp_path: Path, font: str) -> None:
    """The box with the character code is a black square, the letter is not."""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">
      <text x="50" y="120" font-family="{font}" font-size="80">\ue520</text></svg>"""
    image = cv2.imread(_rasterize(svg, str(tmp_path / "p.png")), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    ys, xs = np.where(image < 128)  # noqa: PLR2004
    ink = len(ys) / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1))
    assert 0.1 < ink < 0.55  # noqa: PLR2004


KERN = "**kern\t**kern\n*clefF4\t*clefG2\n*M4/4\t*M4/4\n=-\t=-\n{}\n==\t==\n*-\t*-\n"


@pytest.mark.parametrize(("dots", "expected"), [(".", "."), ("..", ".."), ("...", "..")])
def test_kern_dots(dots: str, expected: str) -> None:
    symbols = convert_kern_to_tokens(KERN.format(f"4{dots}C\t4{dots}c 4{dots}e").splitlines())
    notes = [s.rhythm for s in symbols if s.rhythm.startswith("note")]
    assert notes == [f"note_4{expected}"] * 3


@pytest.mark.parametrize(
    ("line", "expected"), [(".\tbqLL", True), (".\t8bq", False), (".\t8bq dq", False)]
)
def test_graces_without_duration(line: str, expected: bool) -> None:
    assert has_graces_without_duration(KERN.format(line).splitlines()) == expected


@pytest.mark.parametrize(("rhythm", "pitch"), [("note_0", "G4"), ("rest_0", "_")])
def test_breve_is_twice_as_long_as_a_whole(rhythm: str, pitch: str) -> None:
    symbols = [
        EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
        EncodedSymbol("keySignature_0"),
        EncodedSymbol("timeSignature/2"),
        EncodedSymbol(rhythm, pitch, "_", "_", "_", "upper"),
        EncodedSymbol("barline"),
        EncodedSymbol("note_1", "G4", "_", "_", "_", "upper"),
        EncodedSymbol("note_1", "G4", "_", "_", "_", "upper"),
        EncodedSymbol("barline"),
    ]
    xml = ET.tostring(
        generate_xml(XmlGeneratorArguments(None, None, None), [symbols], ""), encoding="unicode"
    )
    durations = [int(d) for d in re.findall(r"<duration>(\d+)</duration>", xml)]
    assert durations == [2 * durations[1], durations[1], durations[1]]
    assert "<type>breve</type>" in xml or 'measure="yes"' in xml
