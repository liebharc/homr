import os
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import training.omr_datasets.convert_pdmx_native as convert_pdmx_native_mod
from homr.model import Staff, StaffPoint
from homr.segmentation.inference_segnet import ExtractResult
from training.omr_datasets.convert_lieder import (
    _MUSESCORE_RUN_ENV,
    _kill_tagged_descendants,
)
from training.omr_datasets.convert_pdmx_native import (
    RENDER_WIDTHS,
    _match_curved_staff,
    _render_width_for_page,
    _staff_sample_points,
)
from training.omr_datasets.page_augment import augment_page
from training.omr_datasets.pdmx_prefilter import _parse_candidate


class TestConvertPdmxNative(unittest.TestCase):
    def test_render_width_for_page_is_deterministic_and_varied(self) -> None:
        widths = {_render_width_for_page(f"page-{i}") for i in range(50)}
        self.assertTrue(widths.issubset(set(RENDER_WIDTHS)))
        self.assertEqual(len(widths), len(RENDER_WIDTHS))
        self.assertEqual(_render_width_for_page("page-0"), _render_width_for_page("page-0"))

    def test_staff_sample_points_follows_arched_curve(self) -> None:
        # Single staff ~32px tall (8px spacing) arching upward by 60px in the middle
        xs = [100.0, 500.0, 900.0]
        top_ys = [200.0, 140.0, 200.0]
        grid = [
            StaffPoint(x, [y + i * 8.0 for i in range(5)], 0.0)
            for x, y in zip(xs, top_ys, strict=True)
        ]
        staff = Staff(grid)

        left, mid, right = _staff_sample_points(staff)
        self.assertEqual(left, (100.0, 216.0))
        self.assertEqual(mid, (500.0, 156.0))
        self.assertEqual(right, (900.0, 216.0))

        # Bounding-box mid_y is (140 + 232) / 2 = 186, outside [140, 172] at the peak
        bbox_mid_y = (staff.min_y + staff.max_y) / 2.0
        self.assertFalse(140.0 <= bbox_mid_y <= 172.0)

    def test_match_curved_staff_checks_all_three_y_coords(self) -> None:
        drawn = [((0, 0), [100.0, 200.0, 900.0, 232.0])]

        self.assertEqual(
            _match_curved_staff(((105.0, 216.0), (500.0, 216.0), (895.0, 216.0)), drawn),
            (0, 0),
        )
        self.assertIsNone(
            _match_curved_staff(((105.0, 180.0), (500.0, 216.0), (895.0, 216.0)), drawn)
        )
        self.assertIsNone(
            _match_curved_staff(((105.0, 216.0), (500.0, 216.0), (895.0, 260.0)), drawn)
        )

    def test_augment_page_is_deterministic_and_preserves_inverse_warp(self) -> None:
        flat = np.full((300, 220, 3), 255, dtype=np.uint8)
        flat[100:102, 20:200] = 0
        flat[150:152, 20:200] = 0

        photo1, warp1 = augment_page(flat, rng=np.random.default_rng(123))
        photo2, warp2 = augment_page(flat, rng=np.random.default_rng(123))

        self.assertTrue(np.array_equal(photo1, photo2))
        self.assertEqual((warp1.out_w, warp1.out_h), (warp2.out_w, warp2.out_h))

        for seed in range(10):
            photo, warp = augment_page(flat, rng=np.random.default_rng(seed))
            self.assertEqual(photo.shape, (warp.out_h, warp.out_w, 3))
            pt = warp.map_point(warp.out_w / 2.0, warp.out_h / 2.0)
            self.assertIsNotNone(pt)
            assert pt is not None  # noqa: S101
            fx, fy = pt
            self.assertTrue(0.0 <= fx < flat.shape[1])
            self.assertTrue(0.0 <= fy < flat.shape[0])

    def test_process_musicxml_files_does_not_drop_pages_when_finish_queue_fills(self) -> None:
        n_pages = 20
        fake_tasks: list[tuple[str, str, int, list[dict[str, Any]]]] = [
            (f"p{i}.svg", f"p{i}", 1400, []) for i in range(n_pages)
        ]
        zeros = np.zeros((10, 10), dtype=np.uint8)
        fake_result = ExtractResult(Path("p"), zeros, zeros, zeros, zeros, zeros, zeros)

        def fake_prepare(job: tuple[Any, Any]) -> tuple[Any, ...]:
            (_, stem, _, staffs), _ = job
            return (stem, zeros, (0, 0), (10, 10, 3), None, staffs)

        def fake_finish(job: tuple[Any, ...]) -> tuple[list[str], Counter[str]]:
            if job[0] == "p0":
                time.sleep(0.2)
            return [f"{job[0]}.png,{job[0]}.tokens"], Counter()

        with (
            mock.patch(
                "training.omr_datasets.convert_pdmx_native.multiprocessing.Pool",
                side_effect=lambda processes, maxtasksperchild=None: ThreadPool(processes),
            ),
            mock.patch.object(
                convert_pdmx_native_mod,
                "_extract_file_pages",
                return_value=(fake_tasks, Counter()),
            ),
            mock.patch.object(convert_pdmx_native_mod, "_prepare_page", side_effect=fake_prepare),
            mock.patch.object(convert_pdmx_native_mod, "extract_segnet", return_value=fake_result),
            mock.patch.object(convert_pdmx_native_mod, "_finish_page", side_effect=fake_finish),
        ):
            lines, _, total = convert_pdmx_native_mod.process_musicxml_files(
                [Path("a.musicxml")], Path("out"), use_gpu=False, workers=2
            )

        self.assertEqual(total, n_pages)
        self.assertEqual(len(lines), n_pages)

    def test_process_musicxml_files_only_tokens_rewrites_existing_without_segnet(self) -> None:
        staffs = [
            {
                "id": 0,
                "is_grandstaff": False,
                "box": [0.0, 0.0, 100.0, 20.0],
                "tokens": "clef_G2 _ _ _ _ upper\nnote_4 D4 _ _ _ upper\n",
            },
            {
                "id": 2,
                "is_grandstaff": False,
                "box": [0.0, 80.0, 100.0, 100.0],
                "tokens": "clef_G2 _ _ _ _ upper\nnote_4 G4 _ _ _ upper\n",
            },
        ]
        fake_tasks: list[tuple[str, str, int, list[dict[str, Any]]]] = [
            ("song-1.svg", "song-1", 1400, staffs)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flat = root / "flat"
            flat.mkdir()

            # Existing PNG for id=0 (even when pitches changed in new tokens)
            (flat / "song-1-1.png").write_bytes(b"png")
            (flat / "song-1-1.tokens").write_text(
                "clef_G2 _ _ _ _ upper\nnote_4 C4 _ _ _ upper\n",
                encoding="utf-8",
            )
            # PNG for id=1 which was filtered out of staffs -> not in index
            (flat / "song-1-2.png").write_bytes(b"png")
            # No PNG for id=2 -> skipped

            with (
                mock.patch.object(convert_pdmx_native_mod, "git_root", root),
                mock.patch(
                    "training.omr_datasets.convert_pdmx_native.multiprocessing.Pool",
                    side_effect=lambda processes, maxtasksperchild=None: ThreadPool(processes),
                ),
                mock.patch.object(
                    convert_pdmx_native_mod,
                    "_extract_file_pages",
                    return_value=(fake_tasks, Counter()),
                ),
                mock.patch.object(
                    convert_pdmx_native_mod,
                    "_prepare_page",
                    side_effect=AssertionError("_prepare_page should not be called"),
                ),
                mock.patch.object(
                    convert_pdmx_native_mod,
                    "extract_segnet",
                    side_effect=AssertionError("extract_segnet should not be called"),
                ),
                mock.patch.object(
                    convert_pdmx_native_mod,
                    "_finish_page",
                    side_effect=AssertionError("_finish_page should not be called"),
                ),
            ):
                lines, _, total = convert_pdmx_native_mod.process_musicxml_files(
                    [Path("song.musicxml")], flat, use_gpu=False, workers=2, only_tokens=True
                )

            self.assertEqual(total, 1)
            self.assertEqual(lines, ["flat/song-1-1.png,flat/song-1-1.tokens"])
            self.assertEqual(
                (flat / "song-1-1.tokens").read_text(encoding="utf-8"), staffs[0]["tokens"]
            )
            self.assertFalse((flat / "song-1-3.tokens").exists())

    def test_parse_candidate_enforces_max_bars(self) -> None:
        base_row = {
            "subset:no_license_conflict": "True",
            "subset:all_valid": "True",
            "subset:deduplicated": "True",
            "n_tracks": "1",
            "complexity": "2",
            "notes_per_bar": "16.0",
            "pitch_class_entropy": "3.0",
            "mxl": "./mxl/QmTest.mxl",
        }
        within = _parse_candidate(
            {**base_row, "song_length.bars": "300"},
            Path("pdmx"),
            set(),
            max_tracks=4,
            max_complexity=3,
            min_bars=4,
            max_bars=300,
            max_density=45.0,
        )
        self.assertIsNotNone(within)

        too_long = _parse_candidate(
            {**base_row, "song_length.bars": "301"},
            Path("pdmx"),
            set(),
            max_tracks=4,
            max_complexity=3,
            min_bars=4,
            max_bars=300,
            max_density=45.0,
        )
        self.assertIsNone(too_long)

    def test_kill_tagged_descendants_kills_only_matching_detached_process(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("/proc not available")

        tag = f"test-{os.getpid()}"
        tagged_env = {**os.environ, _MUSESCORE_RUN_ENV: tag}
        other_env = {**os.environ, _MUSESCORE_RUN_ENV: f"{tag}-other"}

        tagged = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=tagged_env,
            start_new_session=True,
        )
        other = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=other_env,
            start_new_session=True,
        )
        try:
            _kill_tagged_descendants(tag)
            tagged.wait(timeout=5)
            self.assertNotEqual(tagged.returncode, 0)
            self.assertIsNone(other.poll())
        finally:
            other.kill()
            other.wait(timeout=5)
