"""
Native-segmentation PDMX dataset pipeline:
1. Render unused PDMX scores (disjoint from convert_pdmx.py) to flat PNG pages and extract
   each staff's flat-page bounding box and ground-truth tokens.
2. Augment each full page via page_augment.augment_page, keeping inverse maps in memory.
3. Run one shared ONNX Runtime SegNet session in the main process while N CPU workers run
   rendering, augmentation, staff detection, dewarping, and matching (no transformer).
"""

import argparse
import contextlib
import hashlib
import io
import multiprocessing
import os
import subprocess
from collections import Counter, deque
from multiprocessing.pool import ApplyResult
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from homr import staff_parsing
from homr.circle_of_fifths import strip_naturals
from homr.debug import Debug
from homr.model import InputPredictions, Staff
from homr.onnx_providers import coreml_available, cuda_available, rocm_available
from homr.segmentation.inference_segnet import ExtractResult
from homr.segmentation.inference_segnet import extract as extract_segnet
from homr.simple_logging import eprint
from homr.staff_regions import StaffRegions
from homr.system_repair import repair_systems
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
    ensure_pdmx_downloaded,
    load_filtered_paths,
)
from training.omr_datasets.musescore_svg import (
    SvgMusicFile,
    SvgStaff,
    get_position_from_multiple_svg_files,
)
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.omr_datasets.notehead_check import Noteheads
from training.omr_datasets.page_augment import InverseWarp, augment_page
from training.omr_datasets.pdmx_prefilter import load_complex_pdmx_paths
from training.omr_datasets.photo_staves import END_SLACK, Point, Target
from training.transformer.training_vocabulary import (
    max_ledger_lines,
    token_lines_to_str,
)

script_location = os.path.dirname(os.path.realpath(__file__))
git_root = Path(script_location).parent.parent.absolute()
dataset_root = os.path.join(git_root, "datasets")
pdmx_native_root = os.path.join(dataset_root, "pdmx_native")
pdmx_native_train_index = os.path.join(pdmx_native_root, "index.txt")
flat_pdmx_native = os.path.join(pdmx_native_root, "flat")
rendered_scores = os.path.join(pdmx_native_root, "rendered_scores")
augment_debug = os.path.join(pdmx_native_root, "augment_debug")

# Weighted toward >=1920px so homr's resize_image (1920px) downscales like real photos/scans,
# while keeping a share of 1400px pages for softer low-resolution photos.
RENDER_WIDTHS = (1400, 1920, 2000, 2200, 2400)
DEFAULT_TARGET_FILES = 10000
DEFAULT_WORKERS = 6
_MAX_ALLOWED_LEDGER_LINES = 4
# PDMX piece IDs (file stems like "Qm...") to skip during rendering and processing.
SKIP_PIECES: list[str] = [
    "QmasTgsjmydH77WCvozPPQVyTj3jXTCMRNEba1LoYpNEFV",
    "QmZWid89Eio6kTXKfLVbteZNSfdP81eaUEYFJ1cU6CDUMV",
    "QmVGTXetcgWQZmVwgo8zRM3sRG8CHNxd5jggAcJuCQ15bV",
    "QmTaVmJWhkBx3pNokBXNNAAEn5Xw3X2vHDvhAnSiygyknE",
    "QmT2FPqnpQQLofCCrrbrUH583cEPF3jm7PTsFdZ1woi2ZJ",
    "QmXbGato7DuvJMR8R34erW51fNhfEZxZNcNp68SE1YqLnp",
    "QmeKHXvdJyogDs7yD7EjKtVwke5nMk68U4q49mLHZkMfBj",
    "QmNhcXK7kNHaHZ5dHP6UDKnNRcYvM2qkktEQxdAXJ2eAwC",
    "QmeQ2X2pcEWkVgyECnWaa75f5As3dooJjdF3jmffs4DNGY",
    "QmdQjDfeQcAjR5qA1h4ntneNo1ZCReQwbWP98RKyqNW6Hv",
]

PageTask = tuple[str, str, int, list[dict[str, Any]]]
PreparedPage = tuple[
    str,
    NDArray,
    tuple[int, int],
    tuple[int, ...],
    InverseWarp,
    list[dict[str, Any]],
]


def _pack_class_map(result: ExtractResult) -> NDArray:
    """Packs mutually exclusive 0/1 SegNet masks into a single uint8 class map for IPC."""
    class_map: NDArray = result.stems_rests.astype(np.uint8)
    class_map[result.notehead > 0] = 2
    class_map[result.clefs_keys > 0] = 3
    class_map[result.staff > 0] = 4
    class_map[result.symbols > 0] = 5
    return class_map


def _unpack_predictions(preprocessed: NDArray, class_map: NDArray) -> InputPredictions:
    """Rebuilds InputPredictions in the worker from the compact uint8 class map."""
    if preprocessed.shape[:2] != class_map.shape[:2]:
        preprocessed = cv2.resize(preprocessed, (class_map.shape[1], class_map.shape[0]))
    return InputPredictions(
        original=preprocessed,
        preprocessed=preprocessed,
        stems_rest=(class_map == 1).astype(np.uint8),
        notehead=(class_map == 2).astype(np.uint8),
        clefs_keys=(class_map == 3).astype(np.uint8),
        staff=(class_map == 4).astype(np.uint8),
        symbols=(class_map == 5).astype(np.uint8),
    )


def _render_width_for_page(page_stem: str) -> int:
    """Deterministically picks a render width for a page from RENDER_WIDTHS."""
    idx = int(hashlib.sha256(page_stem.encode("utf-8")).hexdigest()[:8], 16) % len(RENDER_WIDTHS)
    return RENDER_WIDTHS[idx]


def _render_svg_to_bgr(svg_path: str, render_width: int) -> NDArray:
    png_bytes = subprocess.check_output(  # noqa: S603
        ["rsvg-convert", "-w", str(render_width), svg_path],  # noqa: S607
    )
    image: NDArray | None = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode rendered PNG from {svg_path}")
    return image


def _extract_page_staffs(
    svg_file: SvgMusicFile,
    render_width: int,
    number_of_voices: int,
    splitter: list[MeasureCutter],
    voice_is_grandstaff: list[bool],
    dropped: Counter[str] | None = None,
) -> list[dict[str, Any]]:
    scale = render_width / svg_file.width
    staffs: list[SvgStaff] = sorted(svg_file.staffs, key=lambda s: s.y)
    current_voice = 0
    page_staffs: list[dict[str, Any]] = []
    noteheads = Noteheads(svg_file.filename)

    for staff_idx, svg_staff in enumerate(staffs):
        symbols = splitter[current_voice].extract_measures(svg_staff.number_of_measures)
        grand = voice_is_grandstaff[current_voice]
        current_voice = (current_voice + 1) % number_of_voices
        if not contains_only_supported_clefs(symbols):
            continue
        if max_ledger_lines(symbols) > _MAX_ALLOWED_LEDGER_LINES:
            if dropped is not None:
                dropped["too many ledger lines"] += 1
            continue
        symbols = strip_naturals(symbols)
        if not noteheads.match(symbols, svg_staff.line_top, svg_staff.line_bottom):
            if dropped is not None:
                dropped["the image shows other notes"] += 1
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
                "tokens": token_lines_to_str(symbols),
            }
        )
    return page_staffs


def _extract_file_pages(musicxml_path: Path) -> tuple[list[PageTask], Counter[str]]:
    """Parses one MusicXML + its SVGs into per-page ground-truth tasks."""
    tasks: list[PageTask] = []
    dropped: Counter[str] = Counter()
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
            dropped["page/svg count mismatch"] += 1
            return tasks, dropped

        for page, svg_file in zip(pages, svg_files, strict=True):
            if page.number_of_measures != svg_file.number_of_measures / number_of_voices:
                for cutter in splitter:
                    cutter.extract_measures(page.number_of_measures)
                dropped["measure count mismatch"] += 1
                continue
            page_stem = Path(svg_file.filename).stem
            render_width = _render_width_for_page(page_stem)
            page_staffs = _extract_page_staffs(
                svg_file, render_width, number_of_voices, splitter, voice_is_grandstaff, dropped
            )
            if page_staffs:
                tasks.append((svg_file.filename, page_stem, render_width, page_staffs))
    except Exception as e:
        eprint(f"Error while parsing {musicxml_path}: {e}")
        dropped["parse error"] += 1

    return tasks, dropped


def _prepare_page(job: tuple[PageTask, Path | None]) -> PreparedPage | None:
    """CPU worker stage 1: render SVG, phone-augment, and preprocess for SegNet."""
    from homr.main import preprocess_image  # noqa: PLC0415

    (svg_path, page_stem, render_width, page_staffs), debug_dir = job
    try:
        flat_bgr = _render_svg_to_bgr(svg_path, render_width)
        augmented, inv_warp = augment_page(flat_bgr)
        if debug_dir is not None:
            cv2.imwrite(
                str(debug_dir / f"{page_stem}.jpg"),
                augmented,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
        _, preprocessed, crop_top_left, cropped_shape = preprocess_image(augmented)
        return (
            page_stem,
            preprocessed,
            crop_top_left,
            cropped_shape,
            inv_warp,
            page_staffs,
        )
    except Exception as e:
        eprint(f"Error while preparing {page_stem}: {e}")
        return None


def _staff_sample_points(staff: Staff) -> tuple[Point, Point, Point]:
    """Left, middle, and right center points along the detected staff curve."""
    if staff.grid:
        left_pt = staff.grid[0]
        mid_pt = staff.grid[len(staff.grid) // 2]
        right_pt = staff.grid[-1]
        return (
            (float(left_pt.x), float((left_pt.y[0] + left_pt.y[-1]) / 2.0)),
            (float(mid_pt.x), float((mid_pt.y[0] + mid_pt.y[-1]) / 2.0)),
            (float(right_pt.x), float((right_pt.y[0] + right_pt.y[-1]) / 2.0)),
        )
    mid_x = (staff.min_x + staff.max_x) / 2.0
    mid_y = (staff.min_y + staff.max_y) / 2.0
    return (
        (float(staff.min_x), float(mid_y)),
        (float(mid_x), float(mid_y)),
        (float(staff.max_x), float(mid_y)),
    )


def _match_curved_staff(
    ends: tuple[Point, Point, Point], drawn: list[Target], slack: float = END_SLACK
) -> tuple[int, int] | None:
    """Matches a detected staff whose left, mid, and right centers all land inside a drawn staff."""
    (left_x, left_y), (_, mid_y), (right_x, right_y) = ends
    match = None
    for key, (box_left, top, box_right, bottom) in drawn:
        allowed = slack * (box_right - box_left)
        if (
            top <= left_y <= bottom
            and top <= mid_y <= bottom
            and top <= right_y <= bottom
            and abs(left_x - box_left) <= allowed
            and abs(right_x - box_right) <= allowed
        ):
            match = key
    return match


def _finish_page(
    job: tuple[
        str,
        NDArray,
        NDArray,
        tuple[int, int],
        tuple[int, ...],
        InverseWarp,
        list[dict[str, Any]],
        Path,
    ],
) -> tuple[list[str], Counter[str]]:
    """CPU worker stage 2: staff detection, grouping, straightening, matching, and saving."""
    from homr.main import (  # noqa: PLC0415
        detect_single_staffs_from_predictions,
        group_staffs,
        postprocess_predictions,
    )

    page_stem, pre, class_map, crop_tl, cropped_shape, inv_warp, page_staffs, out_flat_dir = job
    dropped: Counter[str] = Counter()

    try:
        preds = _unpack_predictions(pre, class_map)
        with contextlib.redirect_stderr(io.StringIO()):
            preds, debug, to_input = postprocess_predictions(
                preds, page_stem, False, crop_tl, cropped_shape
            )
            single = detect_single_staffs_from_predictions(
                preds, debug, to_input, detect_notes=False
            )
            multi_staffs = repair_systems(debug, group_staffs(single.predictions, single.staffs))
    except Exception:
        dropped["homr found no staves"] += 1
        return [], dropped

    drawn: list[Target] = [((0, int(s["id"])), s["box"]) for s in page_staffs]
    staff_by_key = {(0, int(s["id"])): s for s in page_staffs}
    regions = StaffRegions(multi_staffs)
    image = single.predictions.preprocessed

    def to_flat(pt: Point) -> Point | None:
        px, py = to_input(pt)
        return inv_warp.map_point(round(px), round(py))

    lines: list[str] = []
    matched_keys: set[tuple[int, int]] = set()
    n = 0
    for row in multi_staffs:
        for staff in row.staffs:
            n += 1
            left_pt, mid_pt, right_pt = _staff_sample_points(staff)
            ends = (to_flat(left_pt), to_flat(mid_pt), to_flat(right_pt))
            if None in ends:
                dropped["an end off the page"] += 1
                continue

            match = _match_curved_staff(ends, drawn)  # type: ignore[arg-type]
            if match is None:
                dropped["ends not on a drawn staff"] += 1
                continue

            gt = staff_by_key[match]
            if bool(staff.is_grandstaff) != bool(gt["is_grandstaff"]):
                dropped["grandstaff mismatch"] += 1
                continue

            if match in matched_keys:
                dropped["duplicate staff match"] += 1
                continue

            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    crop = staff_parsing.straighten_staff_image(
                        Debug(image, page_stem, False), n, staff, image, regions
                    )
            except Exception:
                dropped["homr could not straighten it"] += 1
                continue

            matched_keys.add(match)

            name = f"{page_stem}-{int(gt['id']) + 1}"
            out_png, out_tokens = out_flat_dir / f"{name}.png", out_flat_dir / f"{name}.tokens"
            cv2.imwrite(str(out_png), crop)
            out_tokens.write_text(gt["tokens"], encoding="utf-8")
            lines.append(f"{out_png.relative_to(git_root)},{out_tokens.relative_to(git_root)}")

    return lines, dropped


def _rewrite_tokens_only(
    page_tasks: list[PageTask],
    out_flat_dir: Path,
) -> list[str]:
    """Rewrites `.tokens` files for already-generated staff PNGs without running SegNet."""
    all_lines: list[str] = []
    for _svg_path, page_stem, _render_width, page_staffs in page_tasks:
        for gt in page_staffs:
            name = f"{page_stem}-{int(gt['id']) + 1}"
            out_png = out_flat_dir / f"{name}.png"
            if not out_png.exists():
                continue
            out_tokens = out_flat_dir / f"{name}.tokens"
            out_tokens.write_text(gt["tokens"], encoding="utf-8")
            all_lines.append(f"{out_png.relative_to(git_root)},{out_tokens.relative_to(git_root)}")
    return all_lines


def process_musicxml_files(
    music_xml_files: list[Path],
    out_flat_dir: Path,
    use_gpu: bool,
    workers: int,
    debug_dir: Path | None = None,
    only_tokens: bool = False,
) -> tuple[list[str], Counter[str], int]:
    """Runs 1 shared SegNet session in the main process with `workers` CPU worker processes."""
    segnet_gpu = use_gpu and (cuda_available() or rocm_available() or coreml_available())
    if only_tokens:
        eprint(f"Rewriting tokens for {len(music_xml_files)} files with {workers} CPU workers")
    else:
        eprint(
            f"Processing {len(music_xml_files)} files with 1 SegNet session "
            f"(gpu={segnet_gpu}) + {workers} CPU workers"
        )

    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    all_lines: list[str] = []
    total_dropped: Counter[str] = Counter()
    max_in_flight = workers * 2

    with multiprocessing.Pool(processes=workers, maxtasksperchild=500) as pool:
        page_tasks: list[PageTask] = []
        for tasks, dropped in pool.imap_unordered(_extract_file_pages, music_xml_files):
            page_tasks.extend(tasks)
            total_dropped.update(dropped)
        eprint(f"Extracted {len(page_tasks)} pages from {len(music_xml_files)} files")

        if only_tokens:
            all_lines = _rewrite_tokens_only(page_tasks, out_flat_dir)
            return all_lines, total_dropped, len(page_tasks)

        task_iter = iter(page_tasks)
        tasks_exhausted = False
        prep_queue: deque[ApplyResult[PreparedPage | None]] = deque()
        finish_queue: deque[ApplyResult[tuple[list[str], Counter[str]]]] = deque()
        pages_done = 0

        def log_progress() -> None:
            if pages_done % 10 == 0 or pages_done == len(page_tasks):
                eprint(f"Processed {pages_done}/{len(page_tasks)} pages ({len(all_lines)} staffs)")

        def submit_prep() -> None:
            nonlocal tasks_exhausted
            while (
                not tasks_exhausted
                and len(prep_queue) < max_in_flight
                and len(prep_queue) + len(finish_queue) < max_in_flight * 2
            ):
                task = next(task_iter, None)
                if task is None:
                    tasks_exhausted = True
                    break
                prep_queue.append(pool.apply_async(_prepare_page, ((task, debug_dir),)))

        def record_finished(result_handle: ApplyResult[tuple[list[str], Counter[str]]]) -> None:
            nonlocal pages_done
            lines, dropped = result_handle.get()
            all_lines.extend(lines)
            total_dropped.update(dropped)
            pages_done += 1
            log_progress()

        def drain_ready() -> None:
            remaining: deque[ApplyResult[tuple[list[str], Counter[str]]]] = deque()
            while finish_queue:
                item = finish_queue.popleft()
                if item.ready():
                    record_finished(item)
                else:
                    remaining.append(item)
            finish_queue.extend(remaining)

        submit_prep()
        while prep_queue or not tasks_exhausted:
            drain_ready()
            submit_prep()
            if not prep_queue:
                if finish_queue:
                    record_finished(finish_queue.popleft())
                    continue
                break
            prepared = prep_queue.popleft().get()
            if prepared is None:
                total_dropped["prepare error"] += 1
                pages_done += 1
                log_progress()
                submit_prep()
                continue
            stem, pre, crop_tl, cropped_shape, inv_warp, staffs = prepared
            with contextlib.redirect_stderr(io.StringIO()):
                result = extract_segnet(
                    pre,
                    stem,
                    step_size=320,
                    use_cache=False,
                    use_gpu_inference=segnet_gpu,
                )
            class_map = _pack_class_map(result)
            finish_job = (
                stem,
                pre,
                class_map,
                crop_tl,
                cropped_shape,
                inv_warp,
                staffs,
                out_flat_dir,
            )
            finish_queue.append(pool.apply_async(_finish_page, (finish_job,)))
            submit_prep()
        while finish_queue:
            record_finished(finish_queue.popleft())

    return all_lines, total_dropped, len(page_tasks)


def convert_pdmx_native(
    target_files: int = DEFAULT_TARGET_FILES,
    use_gpu: bool = True,
    workers: int = DEFAULT_WORKERS,
    debug: bool = False,
    only_tokens: bool = False,
) -> None:
    ensure_pdmx_downloaded()
    os.makedirs(rendered_scores, exist_ok=True)
    os.makedirs(flat_pdmx_native, exist_ok=True)
    debug_dir: Path | None = None
    if debug and not only_tokens:
        os.makedirs(augment_debug, exist_ok=True)
        debug_dir = Path(augment_debug)

    eprint(
        f"Selecting {target_files} complex PDMX files excluding the first {_TARGET_FILES} "
        "used by convert_pdmx.py"
    )
    used_by_pdmx = load_filtered_paths(limit=_TARGET_FILES)
    excluded_paths = [*used_by_pdmx, *(Path(piece) for piece in SKIP_PIECES)]
    mxl_paths = load_complex_pdmx_paths(limit=target_files, exclude=excluded_paths)
    selected_stems = {path.stem for path in mxl_paths}
    if not only_tokens:
        create_musicxml_and_svg_files_from_mxl(mxl_paths, rendered_scores)
    music_xml_files = [
        path
        for path in sorted(Path(rendered_scores).rglob("*.musicxml"))
        if path.stem in selected_stems
    ]

    all_lines, total_dropped, _ = process_musicxml_files(
        music_xml_files,
        Path(flat_pdmx_native),
        use_gpu=use_gpu,
        workers=workers,
        debug_dir=debug_dir,
        only_tokens=only_tokens,
    )
    Path(pdmx_native_train_index).write_text(
        "".join(f"{line}\n" for line in sorted(all_lines)), encoding="utf-8"
    )
    eprint(f"Wrote {len(all_lines)} staves to {pdmx_native_train_index}")
    if total_dropped:
        eprint("Dropped summary:", dict(total_dropped))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render, augment, segment, and match PDMX pages.")
    parser.add_argument("--limit", type=int, default=DEFAULT_TARGET_FILES)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--only-tokens", action="store_true")
    args = parser.parse_args()
    convert_pdmx_native(
        target_files=args.limit,
        use_gpu=not args.cpu,
        workers=args.workers,
        debug=args.debug,
        only_tokens=args.only_tokens,
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
