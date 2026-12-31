import unittest
from unittest import mock

from training.transformer import pieces
from training.transformer.pieces import piece_of, split_by_piece

LIEDER = "datasets/Lieder-main/flat/"


class TestPieces(unittest.TestCase):
    def test_piece_of(self) -> None:
        self.assertEqual(piece_of(LIEDER + "lc5654485-1-12.png"), "lc5654485")
        self.assertEqual(piece_of(LIEDER + "lc5654485-vrv-3-0.png"), "lc5654485")
        folder = "datasets/grandstaff/flat/beethoven/piano-sonatas/sonata01-3"
        self.assertEqual(piece_of(folder + "/min3_down_m-3-6-pre.jpg"), folder)
        self.assertEqual(piece_of(folder + "/original_m-7-9-pre.jpg"), folder)

    def test_photo_page_belongs_to_its_song(self) -> None:
        with mock.patch.object(pieces, "_song_of_photo_page", return_value="lc1") as song:
            image = "datasets/photo_pages/staves/T23__IMG_1__004-7.png"
            self.assertEqual(piece_of(image), "lc1")
        song.assert_called_once_with("T23__IMG_1__004")

    def test_no_piece_is_on_both_sides(self) -> None:
        samples = [f"{LIEDER}lc{p}-1-{s}.png,x.tokens" for s in range(5) for p in range(100)]
        training, validation = split_by_piece(samples, 0.1)
        self.assertEqual(sorted(training + validation), sorted(samples))
        self.assertEqual(len(validation), 50)
        sides = [{piece_of(s.split(",")[0]) for s in side} for side in (training, validation)]
        self.assertEqual(sides[0] & sides[1], set())
        self.assertEqual(split_by_piece(samples, 0.0), (samples, []))
