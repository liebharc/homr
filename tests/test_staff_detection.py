import itertools
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from homr.bounding_boxes import RotatedBoundingBox
from homr.model import Staff, StaffPoint
from homr.staff_detection import (
    RawStaff,
    StaffAnchor,
    StaffLineSegment,
    connect_staff_lines,
    estimate_unit_size_from_clefs,
    filter_neighbor_page,
    find_horizontal_lines,
    find_raw_staffs_by_connecting_line_fragments,
    merge_staffs_in_same_row,
    remove_duplicate_staffs,
)


def makeBoundingBox(x: float, y: float) -> RotatedBoundingBox:
    w, h = 40.0, 2.0
    angle = 0.0
    return RotatedBoundingBox(((x, y), (w, h), angle), np.array([]))


def make_staff(min_x: float, max_x: float, top: float) -> Staff:
    y = [top + 10 * i for i in range(5)]
    return Staff([StaffPoint(min_x, y, 0), StaffPoint(max_x, y, 0)])


def make_raw_staff(min_x: float, max_x: float, top: float) -> RawStaff:
    """A staff with a unit size of 10 and one fragment per line."""
    lines = []
    for i in range(5):
        box = ((float(min_x + max_x) / 2, top + 10 * i), (float(max_x - min_x), 2.0), 0.0)
        contour = cv2.boxPoints(box).astype(np.int32).reshape(-1, 1, 2)
        lines.append(StaffLineSegment(i, [RotatedBoundingBox(box, contour)]))
    clef = RotatedBoundingBox(((min_x + 10, top + 20), (20, 40), 0), np.array([]))
    return RawStaff(0, lines, [StaffAnchor(lines, clef)])


class TestStaffDetection(unittest.TestCase):
    def test_merge_staffs_in_same_row(self) -> None:
        left = make_raw_staff(100, 500, 100)
        after_clef_change = make_raw_staff(600, 1500, 100)
        next_row = make_raw_staff(100, 500, 300)
        shifted_by_a_line = make_raw_staff(600, 1500, 310)
        neighbor_page = make_raw_staff(1800, 2500, 100)

        # The clef covers the gap of the first row, the second row has an empty gap
        ink = np.zeros((400, 2600), dtype=np.uint8)
        ink[100:141, 490:610] = 1

        result = merge_staffs_in_same_row(
            [left, after_clef_change, next_row, shifted_by_a_line, neighbor_page], ink
        )

        self.assertEqual(4, len(result))
        merged = next(staff for staff in result if staff.min_y < 200 and staff.max_x < 1600)
        self.assertAlmostEqual(100, merged.min_x, delta=2)
        self.assertAlmostEqual(1500, merged.max_x, delta=2)

    def test_merge_staffs_in_same_row_not_across_gutter(self) -> None:
        left_page = make_raw_staff(100, 500, 100)
        right_page = make_raw_staff(600, 1500, 100)
        ink = np.zeros((200, 1600), dtype=np.uint8)
        ink[100:141, 100:501] = 1
        ink[100:141, 600:1501] = 1

        result = merge_staffs_in_same_row([left_page, right_page], ink)

        self.assertEqual(2, len(result))

    def test_filter_neighbor_page(self) -> None:
        page = [make_staff(500, 1500, top) for top in (100, 300, 500)]
        indented = make_staff(700, 1500, 700)
        neighbor_page = make_staff(100, 350, 300)

        result = filter_neighbor_page([*page, indented, neighbor_page])

        self.assertEqual([*page, indented], result)

    def test_filter_neighbor_page_keeps_left_of_two_pages(self) -> None:
        left_page = [make_staff(100, 900, top) for top in (100, 300, 500)]
        right_page = [make_staff(1000, 1800, top) for top in (150, 350, 550)]

        result = filter_neighbor_page(left_page + right_page)

        self.assertEqual(left_page, result)

    def test_connect_staff_lines(self) -> None:
        lines = [makeBoundingBox(100, 100), makeBoundingBox(50, 100), makeBoundingBox(150, 100)]
        result = connect_staff_lines(lines, 5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].staff_fragments, [lines[1], lines[0], lines[2]])

    def test_find_horizontal_lines_without_lines(self) -> None:
        empty = np.zeros((200, 20), dtype=np.uint8)
        self.assertEqual([], find_horizontal_lines(empty, 10))

    def test_estimate_unit_size_from_clefs(self) -> None:
        lines = [
            RotatedBoundingBox(((300, 100 + 10 * i), (400, 2), 0), np.array([])) for i in range(5)
        ]
        clef = RotatedBoundingBox(((150, 120), (20, 40), 0), np.array([]))

        self.assertAlmostEqual(10, estimate_unit_size_from_clefs(lines, [clef]) or 0, delta=0.5)
        self.assertIsNone(estimate_unit_size_from_clefs(lines, []))

    def _make_box(self, min_x: float, max_x: float, y: float) -> RotatedBoundingBox:
        box = (((min_x + max_x) / 2.0, y), (float(max_x - min_x), 2.0), 0.0)
        return RotatedBoundingBox(box, cv2.boxPoints(box).astype(np.int32).reshape(-1, 1, 2))

    def _make_anchor(self, x: float, top: float) -> tuple[StaffAnchor, list[RotatedBoundingBox]]:
        fragments = [self._make_box(x - 20, x + 20, top + 10 * i) for i in range(5)]
        lines = [StaffLineSegment(i, [fragment]) for i, fragment in enumerate(fragments)]
        clef = RotatedBoundingBox(((x, top + 20), (20.0, 40.0), 0.0), np.array([]))
        return StaffAnchor(lines, clef), fragments

    def test_find_raw_staffs_absorbs_earlier_drafts_covered_by_wider_draft(self) -> None:
        # Mirrors #251: right and middle anchors are processed before a left anchor whose
        # traced lines span all three. Both earlier drafts must merge into one RawStaff
        # across every input permutation.
        left_anchor, left_frags = self._make_anchor(100, 100)
        mid_anchor, mid_frags = self._make_anchor(400, 100)
        right_anchor, right_frags = self._make_anchor(700, 100)
        all_frags = left_frags + mid_frags + right_frags
        left_anchor.zone = range(200)
        mid_anchor.zone = range(1)
        right_anchor.zone = range(1)

        def fake_connect(
            fragments: list[RotatedBoundingBox], _unit_size: float
        ) -> list[StaffLineSegment]:
            if len(fragments) == 15:
                return [
                    StaffLineSegment(i, [left_frags[i], mid_frags[i], right_frags[i]])
                    for i in range(5)
                ]
            return []

        with patch("homr.staff_detection.connect_staff_lines", side_effect=fake_connect):
            for perm in itertools.permutations([right_anchor, mid_anchor, left_anchor]):
                result = find_raw_staffs_by_connecting_line_fragments(list(perm), all_frags)
                self.assertEqual(1, len(result))
                self.assertEqual(3, len(result[0].anchors))
                self.assertAlmostEqual(80, result[0].min_x, delta=2)
                self.assertAlmostEqual(720, result[0].max_x, delta=2)

    def test_find_raw_staffs_skips_separate_shifted_and_misindexed_drafts(self) -> None:
        # Earlier anchors on the left: one clean staff below, one shifted by one line, and
        # one misindexed (line 0 matches, while lines 2-4 sit on the real staff's lines 1-3).
        # The later right anchor traces back across the left fragments and must absorb none.
        left_frags = [self._make_box(80, 120, 100 + 10 * i) for i in range(5)]
        right_anchor, right_frags = self._make_anchor(700, 100)
        lower_anchor, lower_frags = self._make_anchor(100, 300)
        shifted_anchor, shifted_frags = self._make_anchor(400, 110)
        misindexed = StaffAnchor(
            [
                StaffLineSegment(0, [left_frags[0]]),
                StaffLineSegment(1, [self._make_box(80, 120, 105)]),
                StaffLineSegment(2, [left_frags[1]]),
                StaffLineSegment(3, [left_frags[2]]),
                StaffLineSegment(4, [left_frags[3]]),
            ],
            RotatedBoundingBox(((100, 120), (20.0, 40.0), 0.0), np.array([])),
        )
        for anchor in (lower_anchor, shifted_anchor, misindexed):
            anchor.zone = range(1)
        right_anchor.zone = range(200)
        all_frags = left_frags + right_frags + lower_frags + shifted_frags

        def fake_connect(
            fragments: list[RotatedBoundingBox], _unit_size: float
        ) -> list[StaffLineSegment]:
            if right_frags[0] in fragments:
                return [
                    StaffLineSegment(
                        i,
                        [left_frags[i], right_frags[i]]
                        + ([shifted_frags[i - 1]] if i >= 1 else []),
                    )
                    for i in range(5)
                ]
            return []

        with patch("homr.staff_detection.connect_staff_lines", side_effect=fake_connect):
            result = find_raw_staffs_by_connecting_line_fragments(
                [lower_anchor, shifted_anchor, misindexed, right_anchor], all_frags
            )
        self.assertEqual(4, len(result))

    def test_find_raw_staffs_keeps_overlapping_draft_with_clef(self) -> None:
        # The clef draft drifted off the lines, so the wider draft overlaps it without
        # covering it. Merging the bar line drafts would outvote and drop the clef draft.
        clef_frags = [self._make_box(80, 420, 105 + 10 * i) for i in range(5)]
        clef_anchor = StaffAnchor(
            [StaffLineSegment(i, [fragment]) for i, fragment in enumerate(clef_frags)],
            RotatedBoundingBox(((100, 125), (20.0, 40.0), 0.0), np.array([])),
        )
        mid_anchor, mid_frags = self._make_anchor(400, 100)
        right_anchor, right_frags = self._make_anchor(700, 100)
        clef_anchor.zone = range(1)
        right_anchor.zone = range(1)
        mid_anchor.zone = range(200)

        def fake_connect(
            fragments: list[RotatedBoundingBox], _unit_size: float
        ) -> list[StaffLineSegment]:
            if not fragments:
                return []
            return [StaffLineSegment(i, [mid_frags[i], right_frags[i]]) for i in range(5)]

        with patch("homr.staff_detection.connect_staff_lines", side_effect=fake_connect):
            raw_staffs = find_raw_staffs_by_connecting_line_fragments(
                [clef_anchor, right_anchor, mid_anchor], clef_frags + mid_frags + right_frags
            )
        self.assertEqual(3, len(raw_staffs))
        anchors = [a for staff in remove_duplicate_staffs(raw_staffs) for a in staff.anchors]
        self.assertIn(clef_anchor, anchors)
