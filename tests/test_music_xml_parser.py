# ruff: noqa: E501

import unittest
import xml.etree.ElementTree as ET

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)


class TestMusicXmlParser(unittest.TestCase):
    """
    MusicXML testing is mostly covered by training/validate_music_xml_conversion.py
    This script requires that the data sets are downloaded and converted and uses
    the data sets to check that back and forth conversion works.
    """

    def test_parse_xml_with_backup(self) -> None:
        self.maxDiff = None
        # lc4987672.musicxml, measure 22
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
      <measure number="22">
    <attributes>
      <divisions>4</divisions>
      <key>
        <fifths>1</fifths>
        </key>
      <time symbol="common">
        <beats>4</beats>
        <beat-type>4</beat-type>
        </time>
      <staves>2</staves>
      <clef number="1">
        <sign>G</sign>
        <line>2</line>
        </clef>
      <clef number="2">
        <sign>F</sign>
        <line>4</line>
        </clef>
      </attributes>
    <note>
      <pitch>
        <step>A</step>
        <alter>1</alter>
        <octave>3</octave>
        </pitch>
      <duration>16</duration>
      <tie type="stop"/>
      <voice>1</voice>
      <type>whole</type>
      <staff>1</staff>
      <notations>
        <tied type="stop"/>
        </notations>
      </note>
    <note>
      <chord/>
      <pitch>
        <step>G</step>
        <octave>4</octave>
        </pitch>
      <duration>16</duration>
      <tie type="stop"/>
      <tie type="start"/>
      <voice>1</voice>
      <type>whole</type>
      <staff>1</staff>
      <notations>
        <tied type="stop"/>
        <tied type="start"/>
        </notations>
      </note>
    <backup>
      <duration>16</duration>
      </backup>
    <note>
      <rest/>
      <duration>8</duration>
      <voice>2</voice>
      <type>half</type>
      <staff>1</staff>
      </note>
    <direction placement="below">
      <direction-type>
        <dynamics default-x="2.78" default-y="-40.00" relative-x="3.29" relative-y="-50.00">
          <pp/>
          </dynamics>
        </direction-type>
      <staff>1</staff>
      <sound dynamics="36.67"/>
      </direction>
    <note>
      <pitch>
        <step>E</step>
        <octave>4</octave>
        </pitch>
      <duration>8</duration>
      <tie type="start"/>
      <voice>2</voice>
      <type>half</type>
      <stem>down</stem>
      <staff>1</staff>
      <notations>
        <tied type="start"/>
        </notations>
      </note>
    <backup>
      <duration>16</duration>
      </backup>
    <note>
      <pitch>
        <step>G</step>
        <octave>3</octave>
        </pitch>
      <duration>4</duration>
      <voice>5</voice>
      <type>quarter</type>
      <stem>down</stem>
      <staff>2</staff>
      <notations>
        <slur type="stop" number="1"/>
        </notations>
      </note>
    <note default-x="55.02" default-y="-298.07">
      <rest/>
      <duration>4</duration>
      <voice>5</voice>
      <type>quarter</type>
      <staff>2</staff>
      </note>
    <note default-x="139.48" default-y="-338.07">
      <pitch>
        <step>C</step>
        <octave>2</octave>
        </pitch>
      <duration>8</duration>
      <voice>5</voice>
      <type>half</type>
      <stem>up</stem>
      <staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
      """
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_1 G4 _ _ slurStart_slurStop upper&note_1 A3 # _ _ upper&rest_2 _ _ _ _ upper2&note_4 G3 _ _ slurStop lower
rest_4 _ _ _ _ lower
dynamic_pp _ _ _ _ upper
note_2 E4 _ _ slurStart upper2&note_2 C2 _ _ _ lower
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_tuplet_end_in_chord(self) -> None:
        self.maxDiff = None
        # lc6258930.musicxml, measure 24
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
  <measure number="24" width="271.27">
  <attributes>
      <divisions>4</divisions>
      <key>
        <fifths>1</fifths>
        </key>
      <time symbol="common">
        <beats>4</beats>
        <beat-type>4</beat-type>
        </time>
      <staves>2</staves>
      <clef number="1">
        <sign>G</sign>
        <line>2</line>
        </clef>
      <clef number="2">
        <sign>F</sign>
        <line>4</line>
        </clef>
      </attributes>
      <note default-x="79.52" default-y="-122.93">
        <pitch>
          <step>G</step>
          <octave>5</octave>
          </pitch>
        <duration>4</duration>
        <tie type="stop"/>
        <voice>1</voice>
        <type>eighth</type>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        <beam number="1">begin</beam>
        <notations>
          <tied type="stop"/>
          <tuplet type="start" bracket="yes" placement="above"/>
          <slur type="start" number="1"/>
          </notations>
        </note>
      <note default-x="79.52" default-y="-112.93">
        <chord/>
        <pitch>
          <step>B</step>
          <octave>5</octave>
          </pitch>
        <duration>4</duration>
        <tie type="stop"/>
        <voice>1</voice>
        <type>eighth</type>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        <notations>
          <tied type="stop"/>
          </notations>
        </note>
      <note default-x="117.51" default-y="-137.93">
        <pitch>
          <step>D</step>
          <alter>1</alter>
          <octave>5</octave>
          </pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>eighth</type>
        <accidental>sharp</accidental>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        <beam number="1">continue</beam>
        <notations>
          <articulations>
            <staccato placement="above"/>
            </articulations>
          </notations>
        </note>
      <note default-x="117.51" default-y="-122.93">
        <chord/>
        <pitch>
          <step>G</step>
          <octave>5</octave>
          </pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>eighth</type>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        </note>
      <note default-x="155.50" default-y="-147.93">
        <pitch>
          <step>B</step>
          <octave>4</octave>
          </pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>eighth</type>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        <beam number="1">end</beam>
        <notations>
          <tuplet type="stop"/>
          <articulations>
            <staccato placement="above"/>
            </articulations>
          </notations>
        </note>
      <note default-x="155.50" default-y="-137.93">
        <chord/>
        <pitch>
          <step>D</step>
          <alter>1</alter>
          <octave>5</octave>
          </pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>eighth</type>
        <time-modification>
          <actual-notes>3</actual-notes>
          <normal-notes>2</normal-notes>
          </time-modification>
        <stem>down</stem>
        <staff>1</staff>
        </note>
      <note default-x="193.49" default-y="-147.93">
        <pitch>
          <step>B</step>
          <octave>4</octave>
          </pitch>
        <duration>24</duration>
        <voice>1</voice>
        <type>half</type>
        <stem>up</stem>
        <staff>1</staff>
        <notations>
          <slur type="stop" number="1"/>
          <slur type="start" number="1"/>
          </notations>
        </note>
      <direction placement="below">
        <direction-type>
          <wedge type="stop" number="1"/>
          </direction-type>
        <staff>1</staff>
        </direction>
      <backup>
        <duration>36</duration>
        </backup>
      <forward>
        <duration>12</duration>
        </forward>
      <note default-x="193.49" default-y="-157.93">
        <pitch>
          <step>G</step>
          <octave>4</octave>
          </pitch>
        <duration>12</duration>
        <voice>2</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>1</staff>
        </note>
      <note default-x="231.48" default-y="-162.93">
        <pitch>
          <step>F</step>
          <alter>1</alter>
          <octave>4</octave>
          </pitch>
        <duration>12</duration>
        <voice>2</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>1</staff>
        <notations>
          <slur type="stop" number="1"/>
          </notations>
        </note>
      <note default-x="231.48" default-y="-152.93">
        <chord/>
        <pitch>
          <step>A</step>
          <octave>4</octave>
          </pitch>
        <duration>12</duration>
        <voice>2</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>1</staff>
        </note>
      <backup>
        <duration>36</duration>
        </backup>
      <note default-x="79.52" default-y="-305.83">
        <pitch>
          <step>B</step>
          <octave>1</octave>
          </pitch>
        <duration>12</duration>
        <voice>5</voice>
        <type>quarter</type>
        <stem>up</stem>
        <staff>2</staff>
        </note>
      <note default-x="193.49" default-y="-260.83">
        <pitch>
          <step>D</step>
          <alter>1</alter>
          <octave>3</octave>
          </pitch>
        <duration>12</duration>
        <voice>5</voice>
        <type>quarter</type>
        <accidental>sharp</accidental>
        <stem>down</stem>
        <staff>2</staff>
        </note>
      <note default-x="193.49" default-y="-235.83">
        <chord/>
        <pitch>
          <step>B</step>
          <octave>3</octave>
          </pitch>
        <duration>12</duration>
        <voice>5</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>2</staff>
        </note>
      <note default-x="231.48" default-y="-260.83">
        <pitch>
          <step>D</step>
          <alter>1</alter>
          <octave>3</octave>
          </pitch>
        <duration>12</duration>
        <voice>5</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>2</staff>
        </note>
      <note default-x="231.48" default-y="-235.83">
        <chord/>
        <pitch>
          <step>B</step>
          <octave>3</octave>
          </pitch>
        <duration>12</duration>
        <voice>5</voice>
        <type>quarter</type>
        <stem>down</stem>
        <staff>2</staff>
        </note>
      </measure>
  </part>
</score-partwise>
      """
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_12 B5 _ _ beamStart_slurStart_slurStop upper&note_12 G5 _ _ _ upper&note_4 B1 _ _ _ lower
note_12 G5 _ staccato beamContinue upper&note_12 D5 # _ _ upper
note_12 D5 # staccato beamStop upper&note_12 B4 _ _ _ upper
note_2 B4 _ _ slurStart_slurStop upper&note_4 G4 _ _ _ upper2&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
note_4 A4 _ _ slurStop upper2&note_4 F4 # _ _ upper2&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_arpeggiate(self) -> None:
        """Arpeggio on one staff shouldn't be propagated to the other
        one that starts on the same beat. It still should be filled in across
        the chord notes on its own staff."""
        self.maxDiff = None
        # Upper-staff chord (no arpeggio) and lower-staff chord (arpeggio on
        # one note only) sharing beat 0. like lc6810938.musicxml.
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff>
      </note>
      <note>
        <chord/>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff>
      </note>
      <backup><duration>16</duration></backup>
      <note>
        <pitch><step>G</step><octave>2</octave></pitch>
        <duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff>
        <notations><arpeggiate number="1"/></notations>
      </note>
      <note>
        <chord/>
        <pitch><step>D</step><octave>3</octave></pitch>
        <duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
      <note>
        <chord/>
        <pitch><step>B</step><octave>3</octave></pitch>
        <duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 D5 _ _ _ upper&note_1 D4 _ _ _ upper&note_1 B3 _ arpeggiate _ lower&note_1 D3 _ _ _ lower&note_1 G2 _ _ _ lower
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_two_voices_on_one_staff(self) -> None:
        """The first visible voice of a staff is the main voice, the others get a "2"
        suffix. Here voice 2 is written before voice 1 and voice 3 is folded into
        the second voice."""
        self.maxDiff = None
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>8</duration><voice>2</voice><type>half</type><staff>1</staff>
      </note>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>8</duration><voice>2</voice><type>half</type><staff>1</staff>
      </note>
      <backup><duration>16</duration></backup>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff>
      </note>
      <backup><duration>16</duration></backup>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>16</duration><voice>3</voice><type>whole</type><staff>1</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 G4 _ _ _ upper2&note_2 E4 _ _ _ upper&note_1 C4 _ _ _ upper2
note_2 D4 _ _ _ upper
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_stem_up_voice_is_main_voice(self) -> None:
        """If the first voice has stems down and exactly one other voice has stems up,
        then the stem up voice is the main voice. Otherwise the first voice stays the
        main voice."""
        example = """<score-partwise version="4.0"><part id="P1">
<measure number="1">
  <attributes>
    <divisions>1</divisions>
    <clef number="1"><sign>G</sign><line>2</line></clef>
  </attributes>
  <note>
    <pitch><step>C</step><octave>4</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><stem>down</stem>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <pitch><step>G</step><octave>4</octave></pitch>
    <duration>1</duration><voice>2</voice><type>quarter</type><stem>up</stem>
  </note>
</measure>
<measure number="2">
  <note>
    <pitch><step>D</step><octave>4</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><stem>down</stem>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <pitch><step>A</step><octave>4</octave></pitch>
    <duration>1</duration><voice>2</voice><type>quarter</type><stem>down</stem>
  </note>
</measure>
</part></score-partwise>"""
        tokens = music_xml_string_to_tokens(example)
        symbols = [s for page in tokens for measure in page for s in measure]
        notes = {s.pitch: s.position for s in symbols if s.rhythm.startswith("note")}
        self.assertEqual(notes, {"C4": "upper2", "G4": "upper", "D4": "upper", "A4": "upper2"})

    def test_voice_assignment_is_per_staff_and_measure(self) -> None:
        """Hidden rests do not claim a voice; each staff and measure starts fresh."""
        example = """<score-partwise version="4.0"><part id="P1">
<measure number="1">
  <attributes>
    <divisions>1</divisions>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef>
  </attributes>
  <note print-object="no">
    <rest/><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <rest/><duration>1</duration><voice>2</voice><type>quarter</type><staff>1</staff>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <pitch><step>C</step><octave>4</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff>
  </note>
  <note>
    <chord/><pitch><step>E</step><octave>4</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <pitch><step>C</step><octave>3</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><staff>2</staff>
  </note>
  <backup><duration>1</duration></backup>
  <note>
    <rest/><duration>1</duration><voice>2</voice><type>quarter</type><staff>2</staff>
  </note>
</measure>
<measure number="2">
  <note>
    <pitch><step>D</step><octave>4</octave></pitch>
    <duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff>
  </note>
</measure>
</part></score-partwise>"""
        tokens = music_xml_string_to_tokens(example)
        symbols = [s for page in tokens for measure in page for s in measure]
        notes = {s.pitch: s.position for s in symbols if s.rhythm.startswith("note")}
        self.assertEqual(notes, {"C4": "upper2", "E4": "upper2", "C3": "lower", "D4": "upper"})
        rests = [s.position for s in symbols if s.rhythm.startswith("rest")]
        self.assertEqual(rests, ["upper", "lower2"])

    def test_round_trip_of_two_voices_on_one_staff(self) -> None:
        """tokens -> MusicXML -> tokens keeps the two upper voices apart.

        Which one ends up as `upper` and which as `upper2` may swap: the generator
        numbers the MusicXML voices by rhythmic layer (rebalance_measure_voices),
        while we take the first visible voice of a staff as the main voice.
        """
        self.maxDiff = None
        # Same input as test_music_xml_generator.test_two_voices_on_the_same_staff
        original = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 G4 _ _ _ upper&note_4 E4 _ _ _ upper2&note_1 C3 _ _ _ lower
note_4 D4 _ _ _ upper2
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(original.splitlines())], "")
        tokens = music_xml_string_to_tokens(ET.tostring(xml, encoding="unicode"))
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        positions = {s.pitch: s.position for s in flat_list if s.rhythm.startswith("note")}
        self.assertEqual(positions["C3"], "lower")
        self.assertEqual(positions["E4"], positions["D4"])
        self.assertEqual({positions["G4"], positions["E4"]}, {"upper", "upper2"})

    def _grand_staff_bar(self, right_hand: str, left_hand: str) -> str:
        """One 2/4 bar, eighths are 2 divisions long."""
        tokens = music_xml_string_to_tokens(f"""<score-partwise version="4.0"><part id="P1">
<measure number="1">
  <attributes>
    <divisions>4</divisions>
    <key><fifths>0</fifths></key>
    <time><beats>2</beats><beat-type>4</beat-type></time>
    <staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef>
  </attributes>
  {right_hand}
  <backup><duration>8</duration></backup>
  {left_hand}
</measure>
</part></score-partwise>""")
        return token_lines_to_str([x for xxs in tokens for xs in xxs for x in xs])

    @staticmethod
    def _eighth(
        step: str, octave: int, staff: int, grace: bool = False, chord: bool = False
    ) -> str:
        return (
            f"<note>{'<grace/>' if grace else ''}{'<chord/>' if chord else ''}"
            f"<pitch><step>{step}</step><octave>{octave}</octave></pitch>"
            f"{'' if grace else '<duration>2</duration>'}"
            f"<voice>{staff}</voice><type>eighth</type><staff>{staff}</staff></note>"
        )

    def test_grace_note_takes_no_time(self) -> None:
        """Grace notes have no duration, so the hands still line up after one."""
        self.maxDiff = None
        right = [self._eighth(step, 5, 1) for step in "CDEF"]
        right.insert(2, self._eighth("F", 5, 1, grace=True))
        left = "".join(self._eighth(step, 3, 2) for step in "CDEF")
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8G F5 _ _ _ upper
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
barline . . . . ."""
        self.assertEqual(self._grand_staff_bar("".join(right), left), expected)

    def test_grace_notes_in_a_row_stay_in_order(self) -> None:
        self.maxDiff = None
        right = [self._eighth(step, 5, 1) for step in "CDEF"]
        right[2:2] = [self._eighth("F", 5, 1, grace=True), self._eighth("G", 5, 1, grace=True)]
        left = "".join(self._eighth(step, 3, 2) for step in "CDEF")
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8G F5 _ _ _ upper
note_8G G5 _ _ _ upper
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
barline . . . . ."""
        self.assertEqual(self._grand_staff_bar("".join(right), left), expected)

    def test_grace_chord_stays_a_chord(self) -> None:
        self.maxDiff = None
        right = [self._eighth(step, 5, 1) for step in "CDEF"]
        right[2:2] = [
            self._eighth("F", 5, 1, grace=True),
            self._eighth("A", 5, 1, grace=True, chord=True),
        ]
        left = "".join(self._eighth(step, 3, 2) for step in "CDEF")
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8G A5 _ _ _ upper&note_8G F5 _ _ _ upper
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
barline . . . . ."""
        self.assertEqual(self._grand_staff_bar("".join(right), left), expected)

    def test_arpeggio_is_not_given_to_a_grace_note_before_the_chord(self) -> None:
        right = "".join(self._eighth(step, 5, 1) for step in "CDEF")
        left = (
            self._eighth("G", 2, 2, grace=True)
            + self._eighth("C", 3, 2).replace(
                "</staff>", "</staff><notations><arpeggiate/></notations>"
            )
            + self._eighth("E", 3, 2, chord=True)
            + "".join(self._eighth(step, 3, 2) for step in "DEF")
        )
        tokens = self._grand_staff_bar(right, left)
        grace = [t for t in tokens.replace("&", "\n").splitlines() if t.startswith("note_8G")]
        self.assertEqual(grace, ["note_8G G2 _ _ _ lower"])
        self.assertIn("arpeggiate", tokens)

    def _rhythms_per_measure(self, measures_xml: str) -> list[list[str]]:
        attributes = (
            "<attributes><divisions>6</divisions><key><fifths>0</fifths></key>"
            "<time><beats>2</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
        )
        xml = (
            '<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1">'
            f'<part-name/></score-part></part-list><part id="P1">{measures_xml.replace("ATTRIBUTES", attributes, 1)}'
            "</part></score-partwise>"
        )
        return [
            [str(s).split(" ")[0] for s in measure if str(s).startswith("note")]
            for measure in music_xml_string_to_tokens(xml)[0]
        ]

    @staticmethod
    def _note(step: str, duration: int, kind: str, extra: str = "") -> str:
        return (
            f"<note><pitch><step>{step}</step><octave>5</octave></pitch>"
            f"<duration>{duration}</duration><type>{kind}</type>{extra}</note>"
        )

    def _triplet_measure(self, number: int, start: str, notations: str = "<notations>") -> str:
        triplet = "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
        quarter = self._note("G", 6, "quarter")
        return (
            f'<measure number="{number}">{"ATTRIBUTES" if number == 1 else ""}'
            + self._note("C", 2, "eighth", f"{triplet}{notations}{start}</notations>")
            + self._note("D", 2, "eighth", triplet)
            + self._note("E", 2, "eighth", f'{triplet}{notations}<tuplet type="stop"/></notations>')
            + f"{quarter}</measure>"
        )

    def test_triplets_count_whether_or_not_the_number_is_printed(self) -> None:
        """Many editions print the "3" only on the first groups; the rhythm is a triplet either way."""
        measures = (
            self._triplet_measure(1, '<tuplet type="start"/>')
            + self._triplet_measure(2, '<tuplet type="start" show-number="none" bracket="no"/>')
            + self._triplet_measure(3, '<tuplet type="start"/>', '<notations print-object="no">')
            + '<measure number="4">'
            + self._note("C", 3, "eighth")
            + self._note("D", 3, "eighth")
            + self._note("G", 6, "quarter")
            + "</measure>"
        )
        self.assertEqual(
            self._rhythms_per_measure(measures),
            [
                ["note_12", "note_12", "note_12", "note_4"],  # "3" shown
                ["note_12", "note_12", "note_12", "note_4"],  # show-number="none"
                ["note_12", "note_12", "note_12", "note_4"],  # notations print-object="no"
                ["note_8", "note_8", "note_4"],  # plain eighths
            ],
        )

    def test_tuplet_in_a_second_notations_element(self) -> None:
        """MuseScore writes a tie and an unprinted tuplet on one note as two <notations>."""
        start = '<tied type="stop"/></notations><notations print-object="no"><tuplet type="start"/>'
        self.assertEqual(
            self._rhythms_per_measure(self._triplet_measure(1, start)),
            [["note_12", "note_12", "note_12", "note_4"]],
        )

    def test_tremolo_keeps_its_written_length(self) -> None:
        """A two-note tremolo has a <time-modification> but is not a tuplet (Lieder, Élégie)."""
        half = "<time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification>"
        measure = (
            '<measure number="1">ATTRIBUTES'
            + self._note(
                "G",
                6,
                "half",
                f'{half}<notations><ornaments><tremolo type="start">4</tremolo></ornaments></notations>',
            )
            + self._note(
                "E",
                6,
                "half",
                f'{half}<notations><ornaments><tremolo type="stop">4</tremolo></ornaments></notations>',
            )
            + "</measure>"
        )
        self.assertEqual(self._rhythms_per_measure(measure), [["note_2", "note_2"]])

    def test_dynamics_with_other_dynamics_text(self) -> None:
        """Single staff with a p and piu at the same time"""
        self.maxDiff = None
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <direction placement="below">
        <direction-type>
          <dynamics default-x="-7.46" default-y="-40" relative-x="-7.01" relative-y="-30.21">
            <other-dynamics>dolce </other-dynamics>
            <p/>
            </dynamics>
          </direction-type>
        <offset>-3</offset>
        <staff>1</staff>
        <sound dynamics="54.44"/>
        </direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper
dynamic_p _ _ dynamic_dolce _ upper
note_2 D5 _ _ _ upper
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_grandstaff_and_only_piu(self) -> None:
        """
        On a grand staff, the upper staff has two dynamics (pp and f) with an invalid
        other-dynamics text. The lower staff has a <dynamics> element with only
        <other-dynamics>più</other-dynamics> and no regular dynamic tag like <p/>.
        """
        self.maxDiff = None
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <direction placement="below">
        <direction-type>
          <dynamics default-x="-55.37" default-y="28.85" relative-x="50" relative-y="10">
            <other-dynamics>1st time </other-dynamics>
            <f/>
            <other-dynamics>, 2nd </other-dynamics>
            <pp/>
            </dynamics>
        </direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="below">
        <direction-type>
          <dynamics><other-dynamics>più </other-dynamics></dynamics>
        </direction-type>
        <staff>2</staff>
      </direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <backup><duration>16</duration></backup>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>8</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
      <note>
        <pitch><step>D</step><octave>3</octave></pitch>
        <duration>8</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        token_str = token_lines_to_str(flat_list)
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower
dynamic_pp _ _ _ _ upper&dynamic_f _ _ _ _ upper&dynamic_empty _ _ dynamic_piu _ lower
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower
barline . . . . ."""
        self.assertEqual(token_str, expected)

    def test_pre_note_symbols_are_not_chorded_across_kinds(self) -> None:
        """
        Volta starts, dynamics, octave shifts, and grace notes at the same beat
        must never be chorded together and must always appear in a fixed canonical
        order regardless of XML order (voltaStart -> dynamic -> octaveShift -> grace).
        """
        self.maxDiff = None
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>1</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left">
        <ending number="1" type="start"/>
      </barline>
      <direction placement="above">
        <direction-type><octave-shift type="down" size="8"/></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><mf/></dynamics></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <grace/>
        <pitch><step>C</step><octave>6</octave></pitch>
        <voice>1</voice><type>eighth</type><staff>1</staff>
      </note>
      <note>
        <pitch><step>D</step><octave>6</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
      </note>
    </measure>
    <measure number="2">
      <direction placement="below">
        <direction-type><dynamics><f/></dynamics></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="stop" size="8"/></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <grace/>
        <pitch><step>E</step><octave>5</octave></pitch>
        <voice>1</voice><type>eighth</type><staff>1</staff>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        expected = """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
voltaStart . . . . .
dynamic_mf _ _ _ _ upper
octaveShift_8va _ _ _ _ upper
note_8G C5 _ _ _ upper
note_4 D5 _ _ _ upper
barline . . . . .
dynamic_f _ _ _ _ upper
octaveShiftStop _ _ _ _ upper
note_8G E5 _ _ _ upper
note_4 F5 _ _ _ upper
barline . . . . ."""
        self.assertEqual(token_lines_to_str(flat_list), expected)

    def test_octave_shift_ends_before_the_final_repeat(self) -> None:
        example = """<score-partwise version="4.0"><part id="P1"><measure number="1">
      <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction><direction-type><octave-shift type="down" size="8"/></direction-type></direction>
      <note><pitch><step>D</step><octave>6</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type></note>
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type></direction>
      <barline location="right"><repeat direction="backward"/></barline>
    </measure></part></score-partwise>"""
        measure = music_xml_string_to_tokens(example)[0][0]
        self.assertEqual(
            [symbol.rhythm for symbol in measure],
            ["clef_G2", "octaveShift_8va", "note_4", "octaveShiftStop", "repeatEnd"],
        )

    def test_grand_staff_dynamics_placement(self) -> None:
        """
        On a grand staff, a dynamic on staff 2 with placement="above" is engraved
        between the two staves — visually identical to staff 1 with placement="below"
        (e.g. QmWhYLo8JPz5PYpH3fsTGqwMyurmx3PyASN8p7UqaViVqo, bar 1 vs bar 5) — so
        it should be canonicalized to `upper`. A dynamic on staff 2 with
        placement="below" sits under the lower staff and keeps `lower`.
        """
        self.maxDiff = None
        right = (
            '<direction placement="below">'
            "<direction-type><dynamics><ff/></dynamics></direction-type>"
            "<staff>1</staff>"
            "</direction>"
            + self._eighth("C", 5, 1)
            + self._eighth("D", 5, 1)
            + self._eighth("E", 5, 1)
            + self._eighth("F", 5, 1)
        )
        left = (
            self._eighth("C", 3, 2) + '<direction placement="above">'
            "<direction-type><dynamics><f/></dynamics></direction-type>"
            "<staff>2</staff>"
            "</direction>" + self._eighth("D", 3, 2) + '<direction placement="below">'
            "<direction-type><dynamics><p/></dynamics></direction-type>"
            "<staff>2</staff>"
            "</direction>" + self._eighth("E", 3, 2) + self._eighth("F", 3, 2)
        )
        tokens = self._grand_staff_bar(right, left)
        dynamics = [line for line in tokens.splitlines() if line.startswith("dynamic_")]
        self.assertEqual(
            dynamics,
            [
                "dynamic_ff _ _ _ _ upper",
                "dynamic_f _ _ _ _ upper",
                "dynamic_p _ _ _ _ lower",
            ],
        )

    def test_benchmarks_ignore_octave_shifts(self) -> None:
        example = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>1</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction><direction-type><octave-shift type="down" size="8"/></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>6</octave></pitch>
        <duration>1</duration><type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        tokens = music_xml_string_to_tokens(example, sounding_pitch=True)
        flat_list = [x for xxs in tokens for xs in xxs for x in xs]
        expected = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
note_4 C6 _ _ _ upper
barline . . . . ."""
        self.assertEqual(token_lines_to_str(flat_list), expected)
