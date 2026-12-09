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


def barline() -> EncodedSymbol:
    return EncodedSymbol("barline")


class TestSnapToNoteHeads(unittest.TestCase):
    def test_a_measure_whose_attention_trails_takes_its_heads_by_order(self) -> None:
        # Ingen ensam: from the second note on, the attention sits nearer the head
        # before than its own, and matched by distance each note took that one.
        attention = [1058.0, 1083.0, 1190.0, 1226.0, 1349.0]
        heads = [1066.0, 1128.0, 1208.0, 1282.0, 1368.0]
        symbols = [barline(), rest(), *[note() for _ in attention], barline()]
        points = [(997.0, 50.0), (1029.0, 50.0)] + [(x, 50.0) for x in attention]
        points.append((1404.0, 50.0))
        snapped = snap_to_note_heads(symbols, list(points), [(x, 50.0) for x in heads], 15.5)
        self.assertEqual([point[0] for point in snapped[2:7]], heads)  # type: ignore[index]

    def test_a_measure_with_a_head_too_many_is_left_to_distance(self) -> None:
        # A head the notes don't account for: order can't say which one is extra.
        symbols = [barline(), note(), note(), barline()]
        points = [(0.0, 50.0), (96.0, 50.0), (196.0, 50.0), (300.0, 50.0)]
        heads = [(100.0, 50.0), (150.0, 50.0), (200.0, 50.0)]
        snapped = snap_to_note_heads(symbols, list(points), heads, UNIT)
        self.assertEqual(snapped[1:3], [(100.0, 50.0), (200.0, 50.0)])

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

    def test_two_notes_the_attention_puts_on_one_spot_take_the_heads_in_order(self) -> None:
        # The attention points both middle notes at the first one's head; the second
        # one's head lies 5 unit sizes on. Their order says which head is whose.
        snapped = snap_to_note_heads(
            [note(), note("D5"), note("C5"), note()],
            [(100.0, 50.0), (150.0, 40.0), (151.0, 45.0), (250.0, 50.0)],
            [(104.0, 50.0), (154.0, 40.0), (205.0, 45.0), (254.0, 50.0)],
            UNIT,
        )
        self.assertEqual(snapped, [(104.0, 50.0), (154.0, 40.0), (205.0, 45.0), (254.0, 50.0)])

    def test_crowded_notes_take_back_the_head_the_next_note_was_pushed_onto(self) -> None:
        # One of the crowded notes is left without a head, so the next note is matched to
        # the head of the second crowded one. One note further out, the order is clear.
        snapped = snap_to_note_heads(
            [note(), note(), note(), note(), note()],
            [(100.0, 50.0), (150.0, 50.0), (151.0, 50.0), (210.0, 50.0), (400.0, 50.0)],
            [(104.0, 50.0), (154.0, 50.0), (204.0, 50.0), (265.0, 50.0), (404.0, 50.0)],
            UNIT,
        )
        self.assertEqual(
            [point[0] for point in snapped if point], [104.0, 154.0, 204.0, 265.0, 404.0]
        )

    def test_crowded_notes_keep_clear_of_the_heads_around_them(self) -> None:
        # A note the transformer doubled: one head for the two crowded notes. The next
        # head stays with the next note.
        snapped = snap_to_note_heads(
            [note(), note(), note(), note()],
            [(100.0, 50.0), (150.0, 50.0), (151.0, 50.0), (200.0, 50.0)],
            [(104.0, 50.0), (154.0, 50.0), (204.0, 50.0)],
            UNIT,
        )
        self.assertEqual(snapped[3], (204.0, 50.0))
        self.assertIn((154.0, 50.0), snapped[1:3])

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
