import unittest

from homr.note_head_snapping import _pitch_height, snap_to_note_heads
from homr.transformer.vocabulary import EncodedSymbol

UNIT = 10.0


def note(pitch: str = "C4") -> EncodedSymbol:
    return EncodedSymbol("note_4", pitch)


def rest() -> EncodedSymbol:
    return EncodedSymbol("rest_4")


def chord() -> EncodedSymbol:
    return EncodedSymbol("chord")


class TestSnapToNoteHeads(unittest.TestCase):
    def test_a_note_left_of_its_head_moves_onto_it(self) -> None:
        snapped = snap_to_note_heads(
            [note(), note()], [(96.0, 52.0), (196.0, 48.0)], [(100.0, 50.0), (200.0, 50.0)], UNIT
        )
        self.assertEqual(snapped, [(100.0, 50.0), (200.0, 50.0)])

    def test_a_rest_keeps_its_position(self) -> None:
        snapped = snap_to_note_heads(
            [note(), rest()], [(96.0, 50.0), (150.0, 40.0)], [(100.0, 50.0)], UNIT
        )
        self.assertEqual(snapped, [(100.0, 50.0), (150.0, 40.0)])

    def test_the_notes_of_a_chord_take_their_heads_by_pitch(self) -> None:
        # The attention can't tell the two notes apart vertically, the pitch can.
        snapped = snap_to_note_heads(
            [note("C4"), chord(), note("E4")],
            [(98.0, 55.0), None, (98.0, 56.0)],
            [(100.0, 60.0), (100.0, 50.0)],
            UNIT,
        )
        self.assertEqual(snapped, [(100.0, 60.0), None, (100.0, 50.0)])

    def test_a_note_far_off_between_two_matched_notes_takes_the_head_between(self) -> None:
        # The second attention point strayed 4 unit sizes, but it is the only note
        # between two matched ones and there is exactly one head between theirs.
        snapped = snap_to_note_heads(
            [note(), note(), note()],
            [(100.0, 50.0), (110.0, 50.0), (200.0, 50.0)],
            [(100.0, 50.0), (150.0, 50.0), (200.0, 50.0)],
            UNIT,
        )
        self.assertEqual(snapped[1], (150.0, 50.0))

    def test_a_far_off_note_keeps_its_position_without_that_certainty(self) -> None:
        snapped = snap_to_note_heads(
            [note(), note()], [(100.0, 50.0), (110.0, 50.0)], [(100.0, 50.0), (150.0, 50.0)], UNIT
        )
        self.assertEqual(snapped[1], (110.0, 50.0))

    def test_a_note_without_a_head_keeps_its_position(self) -> None:
        snapped = snap_to_note_heads(
            [note(), note()], [(96.0, 50.0), (300.0, 50.0)], [(100.0, 50.0)], UNIT
        )
        self.assertEqual(snapped, [(100.0, 50.0), (300.0, 50.0)])

    def test_without_note_heads_nothing_moves(self) -> None:
        points = [(96.0, 50.0), None]
        self.assertEqual(snap_to_note_heads([note(), chord()], points, [], UNIT), points)

    def test_pitch_height_orders_across_octaves(self) -> None:
        self.assertGreater(_pitch_height("C5"), _pitch_height("B4"))
        self.assertEqual(_pitch_height("."), 0)


if __name__ == "__main__":
    unittest.main()
