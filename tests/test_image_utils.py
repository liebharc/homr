import os
import tempfile
import unittest

import numpy as np

from homr.image_utils import read_image, write_image


class TestImageFiles(unittest.TestCase):

    def test_round_trip_with_non_ascii_path(self) -> None:
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        image[1, 2] = (10, 20, 30)
        with tempfile.TemporaryDirectory(suffix="-blåbær-楽譜") as tmp:
            path = os.path.join(tmp, "página.png")
            write_image(path, image)
            self.assertEqual(os.listdir(tmp), ["página.png"])
            result = read_image(path)
        if result is None:
            self.fail("The image wasn't read")
        np.testing.assert_array_equal(result, image)

    def test_unreadable_files_are_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = os.path.join(tmp, "empty.png")
            open(empty, "wb").close()
            self.assertIsNone(read_image(empty))
            self.assertIsNone(read_image(os.path.join(tmp, "missing.png")))
