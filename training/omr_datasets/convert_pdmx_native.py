"""
Steps 1 and 2 of the native-segmentation PDMX dataset pipeline:
1. Render unused PDMX scores (disjoint from convert_pdmx.py) to flat PNG pages and extract
   each staff's flat-page bounding box and ground-truth tokens.
2. Augment each full page via page_augment.augment_page, saving the augmented page,
   inverse coordinate maps, and staff ground truth for homr stage-1 segmentation and matching.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from homr.circle_of_fifths import strip_naturals
from homr.simple_logging import eprint
from homr.type_definitions import NDArray
from training.omr_datasets.convert_lieder import (
    MeasureCutter,
    contains_only_supported_clefs,
    create_musicxml_and_svg_files_from_mxl,
    get_svg_voice_count,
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
from training.transformer.training_vocabulary import token_lines_to_str

pdmx_native_root = Path(dataset_root) / "pdmx_native"
rendered_scores_dir = pdmx_native_root / "rendered_scores"
pages_dir = pdmx_native_root / "pages"

RENDER_WIDTH = 1400
DEFAULT_TARGET_FILES = 10000
WORKERS = min(8, os.cpu_count() or 1)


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
) -> list[dict[str, Any]]:
    scale = RENDER_WIDTH / svg_file.width
    staffs: list[SvgStaff] = sorted(svg_file.staffs, key=lambda s: s.y)
    current_voice = 0
    page_staffs: list[dict[str, Any]] = []

    for staff_idx, svg_staff in enumerate(staffs):
        symbols = splitter[current_voice].extract_measures(svg_staff.number_of_measures)
        current_voice = (current_voice + 1) % number_of_voices
        if not contains_only_supported_clefs(symbols):
            continue

        page_staffs.append(
            {
                "id": staff_idx,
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


def process_musicxml_file(job: tuple[Path, bool]) -> int:
    """Renders and augments all pages of one MusicXML file. Returns number of pages written."""
    musicxml_path, overwrite = job
    try:
        voices = music_xml_file_to_tokens(str(musicxml_path))
        splitter = [MeasureCutter(v) for v in voices]
        pages = split_into_pages(voices)
        svg_files = get_position_from_multiple_svg_files(str(musicxml_path))
        number_of_voices = sum(get_svg_voice_count(v) for v in voices)

        for voice_idx, voice in enumerate(voices):
            if is_grandstaff(voice):
                for svg_file in svg_files:
                    svg_file.merge_voice_with_next_one(voice_idx, number_of_voices)
                number_of_voices -= 1

        if len(pages) != len(svg_files):
            return 0

        written = 0
        for page, svg_file in zip(pages, svg_files, strict=True):
            if page.number_of_measures != svg_file.number_of_measures / number_of_voices:
                for cutter in splitter:
                    cutter.extract_measures(page.number_of_measures)
                continue

            page_staffs = _extract_page_staffs(svg_file, number_of_voices, splitter)
            if not page_staffs:
                continue

            page_stem = Path(svg_file.filename).stem
            out_png = pages_dir / f"{page_stem}.png"
            out_maps = pages_dir / f"{page_stem}.maps.npz"
            out_meta = pages_dir / f"{page_stem}.json"
            if not overwrite and out_png.exists() and out_maps.exists() and out_meta.exists():
                written += 1
                continue

            flat_bgr = _render_svg_to_bgr(svg_file.filename, pages_dir / f"{page_stem}.flat.png")
            augmented, map_x, map_y = augment_page(flat_bgr)

            cv2.imwrite(str(out_png), augmented)
            np.savez_compressed(out_maps, map_x=map_x, map_y=map_y)
            meta = {"flat_shape": list(flat_bgr.shape[:2]), "staffs": page_staffs}
            out_meta.write_text(json.dumps(meta), encoding="utf-8")
            written += 1

        return written
    except Exception as e:
        eprint(f"Error while processing {musicxml_path}: {e}")
        return 0


def convert_pdmx_native(target_files: int = DEFAULT_TARGET_FILES, overwrite: bool = False) -> None:
    ensure_pdmx_downloaded()
    rendered_scores_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    eprint(
        f"Selecting {target_files} PDMX files not used by convert_pdmx.py (offset={_TARGET_FILES})"
    )
    mxl_paths = load_filtered_paths(offset=_TARGET_FILES, limit=target_files)
    eprint(f"Selected {len(mxl_paths)} unused files")

    create_musicxml_and_svg_files_from_mxl(mxl_paths, str(rendered_scores_dir))
    music_xml_files = sorted(rendered_scores_dir.rglob("*.musicxml"))
    jobs = [(path, overwrite) for path in music_xml_files]
    eprint(f"Rendering and augmenting {len(jobs)} files with {WORKERS} workers")

    total_pages = 0
    with multiprocessing.Pool(processes=WORKERS, maxtasksperchild=500) as pool:
        for i, count in enumerate(pool.imap_unordered(process_musicxml_file, jobs), 1):
            total_pages += count
            if i % 50 == 0 or i == len(jobs):
                eprint(f"Processed {i}/{len(jobs)} files ({total_pages} pages)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render and augment unused PDMX pages.")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_TARGET_FILES,
        help="Number of unused PDMX .mxl files to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-render and re-augment pages that already exist in datasets/pdmx_native/pages/.",
    )
    args = parser.parse_args()
    convert_pdmx_native(target_files=args.limit, overwrite=args.overwrite)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
