import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from homr.relieur import get_children_of_type, process_concat


def _page(divisions: str, fifths: str, duration: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>{divisions}</divisions>
        <key><fifths>{fifths}</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch>
        <duration>{duration}</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _merge(pages: list[str]) -> list[ET.Element]:
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, page in enumerate(pages):
            path = os.path.join(tmp, f"page{i}.musicxml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(page)
            files.append(path)
        root, _, _ = process_concat(files)
    part = get_children_of_type(root, "part")[0]
    return get_children_of_type(part, "measure")


def _divisions(measure: ET.Element) -> str | None:
    for attrib in get_children_of_type(measure, "attributes"):
        for div in get_children_of_type(attrib, "divisions"):
            return div.text
    return None


def _fifths(measure: ET.Element) -> str | None:
    for attrib in get_children_of_type(measure, "attributes"):
        for key in get_children_of_type(attrib, "key"):
            return get_children_of_type(key, "fifths")[0].text
    return None


def _score(parts: list[str]) -> str:
    part_list = "".join(f'<score-part id="P{i}" />' for i in range(1, len(parts) + 1))
    body = "".join(f'<part id="P{i}">{part}</part>' for i, part in enumerate(parts, 1))
    return f"<score-partwise><part-list>{part_list}</part-list>{body}</score-partwise>"


def _part(divisions: str, beats: str, clef: str = "G", staves: int = 1) -> str:
    duration = int(divisions) * int(beats)
    clefs = "".join(f"<clef number='{n}'><sign>{clef}</sign></clef>" for n in range(1, staves + 1))
    staves_xml = "<staves>2</staves>" if staves == 2 else ""
    return f"""<measure number="1"><attributes><divisions>{divisions}</divisions>
        <time><beats>{beats}</beats><beat-type>4</beat-type></time>{staves_xml}{clefs}</attributes>
        <note><pitch><step>C</step><octave>4</octave></pitch>
        <duration>{duration}</duration></note></measure>"""


def _merge_parts(pages: list[str]) -> ET.Element:
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, page in enumerate(pages):
            path = os.path.join(tmp, f"page{i}.musicxml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(page)
            files.append(path)
        root, _, _ = process_concat(files)
    return root


def _rests(measure: ET.Element) -> list[tuple[str | None, str | None]]:
    return [
        (note.findtext("staff"), note.findtext("duration"))
        for note in measure.findall("note")
        if note.find("rest[@measure='yes']") is not None
    ]


class TestRelieurParts(unittest.TestCase):

    def test_part_which_starts_on_a_later_page_is_kept(self) -> None:
        root = _merge_parts(
            [_score([_part("2", "3")]), _score([_part("4", "3"), _part("4", "3", "F")])]
        )
        first, second = root.findall("part")
        self.assertEqual([s.get("id") for s in root.findall("part-list/score-part")], ["P1", "P2"])
        self.assertEqual([m.get("number") for m in second.findall("measure")], ["1", "2"])
        padding, music = second.findall("measure")
        self.assertEqual(_rests(padding), [("1", "6")])
        self.assertEqual(padding.findtext("attributes/divisions"), "2")
        self.assertEqual(padding.findtext("attributes/clef/sign"), "F")
        # The clef is already in force, the divisions of the page aren't
        self.assertIsNone(music.find("attributes/clef"))
        self.assertEqual(music.findtext("attributes/divisions"), "4")
        self.assertEqual(len(first.findall("measure")), 2)

    def test_part_without_a_staff_on_a_later_page_rests(self) -> None:
        root = _merge_parts(
            [
                _score([_part("2", "4"), _part("2", "4", staves=2)]),
                _score([_part("8", "4")]),
                _score([_part("2", "4"), _part("2", "4", staves=2)]),
            ]
        )
        first, second = root.findall("part")
        self.assertEqual(len(first.findall("measure")), 3)
        self.assertEqual(len(second.findall("measure")), 3)
        padding, music = second.findall("measure")[1:]
        self.assertEqual(_rests(padding), [("1", "32"), ("2", "32")])
        self.assertEqual(padding.findtext("attributes/divisions"), "8")
        self.assertEqual(music.findtext("attributes/divisions"), "2")

    def test_rests_when_the_pages_share_their_divisions(self) -> None:
        # Unchanged divisions are removed from a page's first measure while joining
        root = _merge_parts([_score([_part("2", "4"), _part("2", "4")]), _score([_part("2", "4")])])
        second = root.findall("part")[1]
        self.assertEqual(_rests(second.findall("measure")[1]), [("1", "8")])


class TestRelieur(unittest.TestCase):

    def test_divisions_kept_when_they_change_back_to_the_first_pages_value(self) -> None:
        # Divisions 4, then 2, then 4 again: the third page's divisions must be kept,
        # otherwise its durations are read with the second page's divisions (doubled).
        measures = _merge([_page("4", "0", "16"), _page("2", "0", "8"), _page("4", "0", "16")])
        self.assertEqual([_divisions(m) for m in measures], ["4", "2", "4"])

    def test_divisions_removed_when_unchanged_from_previous_page(self) -> None:
        measures = _merge([_page("4", "0", "16"), _page("2", "0", "8"), _page("2", "0", "8")])
        self.assertEqual([_divisions(m) for m in measures], ["4", "2", None])

    def test_key_kept_when_it_changes_back(self) -> None:
        measures = _merge([_page("4", "0", "16"), _page("4", "-1", "16"), _page("4", "0", "16")])
        self.assertEqual([_fifths(m) for m in measures], ["0", "-1", "0"])
