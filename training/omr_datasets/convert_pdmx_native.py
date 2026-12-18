"""
Native-segmentation PDMX dataset pipeline:
1. Render unused PDMX scores (disjoint from convert_pdmx.py) to flat PNG pages and extract
   each staff's flat-page bounding box and ground-truth tokens.
2. Augment each full page via page_augment.augment_page, saving the augmented page,
   inverse coordinate maps, and staff ground truth.
3. Run homr's first stage (SegNet + staff detection + dewarping, without the transformer)
   on each augmented page to extract straightened staff crops.
4. Trace each detected staff back through to_input and (map_x, map_y) to match it to its
   ground-truth tokens, writing datasets/pdmx_native/flat/ and datasets/pdmx_native/index.txt.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

from homr import staff_parsing
from homr.circle_of_fifths import strip_naturals
from homr.debug import Debug
from homr.onnx_providers import coreml_available, cuda_available, rocm_available
from homr.simple_logging import eprint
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
WORKERS = min(8, os.cpu_count() or 1)
CUT_WORKERS = 2  # each worker runs SegNet on the GPU
SPAN_SLACK = 0.40  # max relative height difference to reject split/merged grand staves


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


def process_musicxml_file(job: tuple[Path, bool]) -> list[Path]:
    """Renders and augments all pages of one MusicXML file. Returns generated page PNG paths."""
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
            return []

        written: list[Path] = []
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
                written.append(out_png)
                continue

            flat_bgr = _render_svg_to_bgr(svg_file.filename, pages_dir / f"{page_stem}.flat.png")
            augmented, map_x, map_y = augment_page(flat_bgr)

            cv2.imwrite(str(out_png), augmented)
            np.savez_compressed(out_maps, map_x=map_x, map_y=map_y)
            meta = {"flat_shape": list(flat_bgr.shape[:2]), "staffs": page_staffs}
            out_meta.write_text(json.dumps(meta), encoding="utf-8")
            written.append(out_png)

        return written
    except Exception as e:
        eprint(f"Error while processing {musicxml_path}: {e}")
        return []


def cut_augmented_page(job: tuple[Path, bool]) -> tuple[list[str], Counter[str]]:
    """
    Runs homr stage 1 (SegNet + staff detection + dewarping, no transformer) on one augmented
    page, traces each staff back through to_input and (map_x, map_y), and writes matched
    staff crops + tokens to flat_dir. Returns (index_lines, dropped_reasons).
    """
    from homr.main import ProcessingConfig, detect_staffs_in_image  # noqa: PLC0415

    page_png, use_gpu = job
    dropped: Counter[str] = Counter()

    maps_path = page_png.with_suffix(".maps.npz")
    meta_path = page_png.with_suffix(".json")
    if not maps_path.exists() or not meta_path.exists():
        dropped["missing maps or metadata"] += 1
        return [], dropped

    maps = np.load(maps_path)
    map_x, map_y = maps["map_x"], maps["map_y"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    drawn: list[Target] = [((0, int(s["id"])), s["box"]) for s in meta["staffs"]]
    staff_by_key: dict[tuple[int, int], dict[str, Any]] = {
        (0, int(s["id"])): s for s in meta["staffs"]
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
        multi_staffs, image, debug, _, _, to_input = detect_staffs_in_image(str(page_png), config)
        multi_staffs = repair_systems(debug, multi_staffs)
    except Exception:
        dropped["homr found no staves"] += 1
        return [], dropped

    regions = StaffRegions(multi_staffs)
    original_center = staff_parsing.center_image_on_canvas
    captured: dict[str, NDArray] = {}

    def capture(staff_image: NDArray, *args: Any, **kwargs: Any) -> NDArray:
        # Capture the straightened staff before homr pads it onto the transformer canvas
        captured["image"] = staff_image
        return original_center(staff_image, *args, **kwargs)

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
                with mock.patch.object(
                    staff_parsing, "center_image_on_canvas", side_effect=capture
                ):
                    staff_parsing.prepare_staff_image(
                        Debug(image, str(page_png), False), n, staff, image, regions
                    )
            except Exception:
                dropped["homr could not straighten it"] += 1
                continue

            mid_x = (staff.min_x + staff.max_x) / 2.0
            mid_y = (staff.min_y + staff.max_y) / 2.0
            left = to_flat((staff.min_x, mid_y))
            mid = to_flat((mid_x, mid_y))
            right = to_flat((staff.max_x, mid_y))
            top = to_flat((mid_x, staff.min_y))
            bottom = to_flat((mid_x, staff.max_y))
            if None in (left, mid, right, top, bottom):
                dropped["an end off the page"] += 1
                continue

            match = match_staff((left, mid, right), drawn)  # type: ignore[arg-type]
            if match is None:
                dropped["ends not on a drawn staff"] += 1
                continue

            gt = staff_by_key[match]
            box_height = gt["box"][3] - gt["box"][1]
            found_height = abs(bottom[1] - top[1])  # type: ignore[index]
            if box_height > 0 and abs(found_height - box_height) > SPAN_SLACK * box_height:
                dropped["vertical span mismatch"] += 1
                continue

            name = f"{page_png.stem}-{n}"
            out_png = flat_dir / f"{name}.png"
            out_tokens = flat_dir / f"{name}.tokens"
            cv2.imwrite(str(out_png), captured["image"])
            out_tokens.write_text(gt["tokens"], encoding="utf-8")
            lines.append(f"{out_png.relative_to(git_root)},{out_tokens.relative_to(git_root)}")

    return lines, dropped


def convert_pdmx_native(
    target_files: int = DEFAULT_TARGET_FILES,
    overwrite: bool = False,
    use_gpu: bool = True,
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

    # Steps 1 & 2: Render and augment pages on CPU
    create_musicxml_and_svg_files_from_mxl(mxl_paths, str(rendered_scores_dir))
    music_xml_files = sorted(rendered_scores_dir.rglob("*.musicxml"))
    render_jobs = [(path, overwrite) for path in music_xml_files]
    eprint(f"Rendering and augmenting {len(render_jobs)} files with {WORKERS} workers")

    page_pngs: list[Path] = []
    with multiprocessing.Pool(processes=WORKERS, maxtasksperchild=500) as pool:
        for i, paths in enumerate(pool.imap_unordered(process_musicxml_file, render_jobs), 1):
            page_pngs.extend(paths)
            if i % 50 == 0 or i == len(render_jobs):
                eprint(f"Rendered {i}/{len(render_jobs)} files ({len(page_pngs)} pages)")

    page_pngs.sort()

    # Steps 3 & 4: Run homr stage 1 and match staves to tokens
    segnet_gpu = use_gpu and (cuda_available() or rocm_available() or coreml_available())
    cut_jobs = [(page_png, segnet_gpu) for page_png in page_pngs]
    eprint(
        f"Segmenting and matching {len(cut_jobs)} pages with {CUT_WORKERS} workers "
        f"(segnet_use_gpu={segnet_gpu})"
    )

    all_lines: list[str] = []
    total_dropped: Counter[str] = Counter()
    with multiprocessing.Pool(processes=CUT_WORKERS, maxtasksperchild=200) as pool:
        for i, (lines, dropped) in enumerate(pool.imap_unordered(cut_augmented_page, cut_jobs), 1):
            all_lines.extend(lines)
            total_dropped.update(dropped)
            if i % 25 == 0 or i == len(cut_jobs):
                eprint(f"Segmented {i}/{len(cut_jobs)} pages ({len(all_lines)} matched staves)")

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
        "--overwrite",
        action="store_true",
        help="Re-render and re-augment pages that already exist in datasets/pdmx_native/pages/.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference for SegNet.",
    )
    args = parser.parse_args()
    convert_pdmx_native(target_files=args.limit, overwrite=args.overwrite, use_gpu=not args.cpu)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
