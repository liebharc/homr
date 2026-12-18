"""
Native-segmentation PDMX dataset pipeline:
1. Render unused PDMX scores (disjoint from convert_pdmx.py) to flat PNG pages and extract
   each staff's flat-page bounding box and ground-truth tokens.
2. Augment each full page via page_augment.augment_page, keeping the inverse coordinate
   maps (map_x, map_y) in memory.
3. Run homr's first stage (SegNet + staff detection + dewarping, without the transformer)
   on each augmented page to extract straightened staff crops.
4. Trace each detected staff back through to_input and (map_x, map_y) to match it to its
   ground-truth tokens, writing datasets/pdmx_native/flat/ and datasets/pdmx_native/index.txt.
"""

import argparse
import multiprocessing
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from homr import staff_parsing
from homr.circle_of_fifths import strip_naturals
from homr.debug import Debug
from homr.image_utils import crop_image_and_return_new_top
from homr.model import Staff
from homr.onnx_providers import coreml_available, cuda_available, rocm_available
from homr.simple_logging import eprint
from homr.staff_dewarping import dewarp_staff_image
from homr.staff_regions import StaffRegions
from homr.system_repair import repair_systems
from homr.type_definitions import NDArray
from training.omr_datasets.convert_lieder import (
    MeasureCutter,
    contains_only_supported_clefs,
    create_musicxml_and_svg_files_from_mxl,
    get_svg_voice_count,
    git_root,
    is_grandstaff,
    split_into_pages,
)
from training.omr_datasets.convert_pdmx import (
    _TARGET_FILES,
    dataset_root,
    ensure_pdmx_downloaded,
    load_filtered_paths,
)
from training.omr_datasets.musescore_svg import (
    SvgMusicFile,
    SvgStaff,
    get_position_from_multiple_svg_files,
)
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.omr_datasets.page_augment import augment_page
from training.omr_datasets.photo_staves import Point, Target, match_staff
from training.transformer.training_vocabulary import token_lines_to_str

pdmx_native_root = Path(dataset_root) / "pdmx_native"
rendered_scores_dir = pdmx_native_root / "rendered_scores"
pages_dir = pdmx_native_root / "pages"
flat_dir = pdmx_native_root / "flat"
index_path = pdmx_native_root / "index.txt"

RENDER_WIDTH = 1400
DEFAULT_TARGET_FILES = 10000
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)


def _render_svg_to_bgr(svg_path: str, tmp_png: Path) -> NDArray:
    subprocess.run(  # noqa: S603
        ["rsvg-convert", "-w", str(RENDER_WIDTH), "-o", str(tmp_png), svg_path],  # noqa: S607
        check=True,
    )
    image: NDArray | None = cv2.imread(str(tmp_png), cv2.IMREAD_COLOR)
    tmp_png.unlink(missing_ok=True)
    if image is None:
        raise ValueError(f"Failed to read rendered PNG from {svg_path}")
    return image


def _extract_page_staffs(
    svg_file: SvgMusicFile,
    number_of_voices: int,
    splitter: list[MeasureCutter],
    voice_is_grandstaff: list[bool],
) -> list[dict[str, Any]]:
    scale = RENDER_WIDTH / svg_file.width
    staffs: list[SvgStaff] = sorted(svg_file.staffs, key=lambda s: s.y)
    current_voice = 0
    page_staffs: list[dict[str, Any]] = []

    for staff_idx, svg_staff in enumerate(staffs):
        symbols = splitter[current_voice].extract_measures(svg_staff.number_of_measures)
        grand = voice_is_grandstaff[current_voice]
        current_voice = (current_voice + 1) % number_of_voices
        if not contains_only_supported_clefs(symbols):
            continue

        page_staffs.append(
            {
                "id": staff_idx,
                "is_grandstaff": grand,
                "box": [
                    svg_staff.x * scale,
                    svg_staff.line_top * scale,
                    (svg_staff.x + svg_staff.width) * scale,
                    svg_staff.line_bottom * scale,
                ],
                "tokens": token_lines_to_str(strip_naturals(symbols)),
            }
        )

    return page_staffs


def _straighten_staff(
    debug: Debug, index: int, staff: Staff, page_image: NDArray, regions: StaffRegions
) -> NDArray:
    """
    Produces the exact straightened staff crop that staff_parsing.prepare_staff_image feeds to
    center_image_on_canvas, while skipping the slow staff.transform_coordinates step that we
    don't use here.
    """
    region = staff_parsing._calculate_region(staff, regions)  # noqa: SLF001
    image_dimensions = staff_parsing.get_tr_omr_canvas_size(
        (int(region[3] - region[1]), int(region[2] - region[0]))
    )
    scaling_factor = image_dimensions[1] / (region[3] - region[1])
    scaled = cv2.resize(
        page_image,
        (int(page_image.shape[1] * scaling_factor), int(page_image.shape[0] * scaling_factor)),
    )
    region_scaled = np.round(region * scaling_factor)
    region_step1 = region_scaled + np.array([-10, -50, 10, 50])
    crop, top_left = crop_image_and_return_new_top(scaled, *region_step1)
    region_step2 = region_scaled - np.array([*top_left, *top_left])
    scaled_staff = staff_parsing._dewarp_staff(  # noqa: SLF001
        staff, None, top_left / scaling_factor, scaling_factor
    )
    dewarp = dewarp_staff_image(crop, scaled_staff, index, debug)
    crop = dewarp.dewarp(crop)
    crop, _ = crop_image_and_return_new_top(crop, *region_step2)
    return staff_parsing.remove_black_contours_at_edges_of_image(
        crop, scaled_staff.average_unit_size
    )


def _cut_augmented_page(  # noqa: PLR0913
    page_stem: str,
    page_image_path: Path,
    map_x: NDArray,
    map_y: NDArray,
    page_staffs: list[dict[str, Any]],
    use_gpu: bool,
) -> tuple[list[str], Counter[str]]:
    """
    Runs homr stage 1 (SegNet + staff detection + dewarping, no transformer) on one augmented
    page, traces each staff back through to_input and (map_x, map_y), and writes matched
    staff crops + tokens to flat_dir. Returns (index_lines, dropped_reasons).
    """
    from homr.main import ProcessingConfig, detect_staffs_in_image  # noqa: PLC0415

    dropped: Counter[str] = Counter()
    drawn: list[Target] = [((0, int(s["id"])), s["box"]) for s in page_staffs]
    staff_by_key: dict[tuple[int, int], dict[str, Any]] = {
        (0, int(s["id"])): s for s in page_staffs
    }

    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=use_gpu,
        coreml_encoder=False,
        title_detection=False,
    )

    try:
        multi_staffs, image, debug, _, _, to_input = detect_staffs_in_image(
            str(page_image_path), config
        )
        multi_staffs = repair_systems(debug, multi_staffs)
    except Exception:
        dropped["homr found no staves"] += 1
        return [], dropped

    regions = StaffRegions(multi_staffs)

    def to_flat(pt: Point) -> Point | None:
        px, py = to_input(pt)
        xi, yi = round(px), round(py)
        if 0 <= yi < map_x.shape[0] and 0 <= xi < map_x.shape[1] and map_x[yi, xi] >= 0:
            return float(map_x[yi, xi]), float(map_y[yi, xi])
        return None

    lines: list[str] = []
    n = 0
    for row in multi_staffs:
        for staff in row.staffs:
            n += 1
            try:
                staff_crop = _straighten_staff(
                    Debug(image, str(page_image_path), False), n, staff, image, regions
                )
            except Exception:
                dropped["homr could not straighten it"] += 1
                continue

            mid_x = (staff.min_x + staff.max_x) / 2.0
            mid_y = (staff.min_y + staff.max_y) / 2.0
            left = to_flat((staff.min_x, mid_y))
            mid = to_flat((mid_x, mid_y))
            right = to_flat((staff.max_x, mid_y))
            if None in (left, mid, right):
                dropped["an end off the page"] += 1
                continue

            match = match_staff((left, mid, right), drawn)  # type: ignore[arg-type]
            if match is None:
                dropped["ends not on a drawn staff"] += 1
                continue

            gt = staff_by_key[match]
            if bool(staff.is_grandstaff) != bool(gt["is_grandstaff"]):
                dropped["grandstaff mismatch"] += 1
                continue

            name = f"{page_stem}-{n}"
            out_png = flat_dir / f"{name}.png"
            out_tokens = flat_dir / f"{name}.tokens"
            cv2.imwrite(str(out_png), staff_crop)
            out_tokens.write_text(gt["tokens"], encoding="utf-8")
            lines.append(f"{out_png.relative_to(git_root)},{out_tokens.relative_to(git_root)}")

    return lines, dropped


def process_musicxml_file(job: tuple[Path, bool, bool]) -> tuple[list[str], Counter[str]]:
    """
    Renders, augments (keeping inverse maps in memory), segments, and matches all pages of one
    MusicXML file. Returns (index_lines, dropped_reasons).
    """
    musicxml_path, use_gpu, save_pages = job
    all_lines: list[str] = []
    total_dropped: Counter[str] = Counter()

    try:
        voices = music_xml_file_to_tokens(str(musicxml_path))
        splitter = [MeasureCutter(v) for v in voices]
        pages = split_into_pages(voices)
        svg_files = get_position_from_multiple_svg_files(str(musicxml_path))
        number_of_voices = sum(get_svg_voice_count(v) for v in voices)

        voice_is_grandstaff = [is_grandstaff(v) for v in voices]
        for voice_idx, grand in enumerate(voice_is_grandstaff):
            if grand:
                for svg_file in svg_files:
                    svg_file.merge_voice_with_next_one(voice_idx, number_of_voices)
                number_of_voices -= 1

        if len(pages) != len(svg_files):
            total_dropped["page/svg count mismatch"] += 1
            return all_lines, total_dropped

        for page, svg_file in zip(pages, svg_files, strict=True):
            if page.number_of_measures != svg_file.number_of_measures / number_of_voices:
                for cutter in splitter:
                    cutter.extract_measures(page.number_of_measures)
                total_dropped["measure count mismatch"] += 1
                continue

            page_staffs = _extract_page_staffs(
                svg_file, number_of_voices, splitter, voice_is_grandstaff
            )
            if not page_staffs:
                continue

            page_stem = Path(svg_file.filename).stem
            flat_bgr = _render_svg_to_bgr(svg_file.filename, pages_dir / f"{page_stem}.flat.png")
            augmented, map_x, map_y = augment_page(flat_bgr)

            page_jpg = pages_dir / f"{page_stem}.jpg"
            cv2.imwrite(str(page_jpg), augmented, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            try:
                lines, dropped = _cut_augmented_page(
                    page_stem, page_jpg, map_x, map_y, page_staffs, use_gpu
                )
                all_lines.extend(lines)
                total_dropped.update(dropped)
            finally:
                if not save_pages:
                    page_jpg.unlink(missing_ok=True)

        return all_lines, total_dropped
    except Exception as e:
        eprint(f"Error while processing {musicxml_path}: {e}")
        total_dropped["processing error"] += 1
        return all_lines, total_dropped


def convert_pdmx_native(
    target_files: int = DEFAULT_TARGET_FILES,
    use_gpu: bool = True,
    workers: int = DEFAULT_WORKERS,
    save_pages: bool = False,
) -> None:
    ensure_pdmx_downloaded()
    rendered_scores_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    flat_dir.mkdir(parents=True, exist_ok=True)

    eprint(
        f"Selecting {target_files} PDMX files not used by convert_pdmx.py (offset={_TARGET_FILES})"
    )
    mxl_paths = load_filtered_paths(offset=_TARGET_FILES, limit=target_files)
    eprint(f"Selected {len(mxl_paths)} unused files")

    create_musicxml_and_svg_files_from_mxl(mxl_paths, str(rendered_scores_dir))
    music_xml_files = sorted(rendered_scores_dir.rglob("*.musicxml"))

    segnet_gpu = use_gpu and (cuda_available() or rocm_available() or coreml_available())
    jobs = [(path, segnet_gpu, save_pages) for path in music_xml_files]
    eprint(
        f"Processing {len(jobs)} files with {workers} workers "
        f"(segnet_use_gpu={segnet_gpu}, save_pages={save_pages})"
    )

    all_lines: list[str] = []
    total_dropped: Counter[str] = Counter()
    with multiprocessing.Pool(processes=workers, maxtasksperchild=200) as pool:
        for i, (lines, dropped) in enumerate(pool.imap_unordered(process_musicxml_file, jobs), 1):
            all_lines.extend(lines)
            total_dropped.update(dropped)
            if i % 25 == 0 or i == len(jobs):
                eprint(f"Processed {i}/{len(jobs)} files ({len(all_lines)} matched staves)")

    index_path.write_text("".join(f"{line}\n" for line in sorted(all_lines)), encoding="utf-8")
    eprint(f"Wrote {len(all_lines)} staves to {index_path}")
    if total_dropped:
        eprint("Dropped summary:", dict(total_dropped))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render, augment, segment, and match unused PDMX pages."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_TARGET_FILES,
        help="Number of unused PDMX .mxl files to process.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference for SegNet.",
    )
    parser.add_argument(
        "--save-pages",
        action="store_true",
        help="Keep augmented page JPEGs in datasets/pdmx_native/pages/ for inspection.",
    )
    args = parser.parse_args()
    convert_pdmx_native(
        target_files=args.limit,
        use_gpu=not args.cpu,
        workers=args.workers,
        save_pages=args.save_pages,
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
