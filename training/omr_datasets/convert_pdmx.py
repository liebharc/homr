import csv
import multiprocessing
import os
import random
import sys
from itertools import zip_longest
from pathlib import Path

from homr.download_utils import download_file, untar_file
from homr.simple_logging import eprint
from training.omr_datasets.convert_lieder import (
    convert_xml_and_svg_file,
    create_musicxml_and_svg_files_from_mxl,
    write_index,
)

script_location = os.path.dirname(os.path.realpath(__file__))
git_root = Path(script_location).parent.parent.absolute()
dataset_root = os.path.join(git_root, "datasets")
pdmx_root = os.path.join(dataset_root, "pdmx")
pdmx_csv = os.path.join(pdmx_root, "PDMX.csv")
pdmx_mxl_root = os.path.join(pdmx_root, "mxl")
pdmx_train_index = os.path.join(pdmx_root, "index.txt")
flat_pdmx = os.path.join(pdmx_root, "flat")
rendered_scores = os.path.join(pdmx_root, "rendered_scores")

from training.omr_datasets.pdmx_prefilter import load_complex_pdmx_paths

# Complexity 3 often has octave shifts (unsupported) and long sequences (see max_seq_len),
# so we skip attempting those files rather than waste time converting ones we'd filter out later.
_MAX_COMPLEXITY = 2
_MAX_TRACKS = 2
_TARGET_FILES = 10000  # ~50K images
_SKIP_PIECES = [
    "QmasTgsjmydH77WCvozPPQVyTj3jXTCMRNEba1LoYpNEFV",
    "QmZWid89Eio6kTXKfLVbteZNSfdP81eaUEYFJ1cU6CDUMV",
    "QmVGTXetcgWQZmVwgo8zRM3sRG8CHNxd5jggAcJuCQ15bV",
    "QmTaVmJWhkBx3pNokBXNNAAEn5Xw3X2vHDvhAnSiygyknE",
    "QmT2FPqnpQQLofCCrrbrUH583cEPF3jm7PTsFdZ1woi2ZJ",
    "QmXbGato7DuvJMR8R34erW51fNhfEZxZNcNp68SE1YqLnp",
    "QmeKHXvdJyogDs7yD7EjKtVwke5nMk68U4q49mLHZkMfBj",
]


def _load_filtered_paths() -> list[Path]:
    buckets: dict[tuple[int, int], list[Path]] = {}
    with open(pdmx_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["subset:no_license_conflict"] != "True":
                continue
            if row["subset:all_valid"] != "True":
                continue
            try:
                n_tracks = int(row["n_tracks"])
                if n_tracks > _MAX_TRACKS:
                    continue
            except (ValueError, KeyError):
                continue
            try:
                complexity = int(row["complexity"])
                if complexity > _MAX_COMPLEXITY:
                    continue
            except (ValueError, KeyError):
                continue
            rel_mxl = row["mxl"].lstrip("./")
            buckets.setdefault((n_tracks, complexity), []).append(Path(pdmx_root) / rel_mxl)

    rng = random.Random(42)
    for paths in buckets.values():
        rng.shuffle(paths)

    for key in sorted(buckets):
        n_tracks, complexity = key
        eprint(f"  tracks={n_tracks} complexity={complexity}: {len(buckets[key]):,} files")

    sentinel = object()
    result: list[Path] = []
    for group in zip_longest(*[buckets[k] for k in sorted(buckets)], fillvalue=sentinel):
        for item in group:
            if item is not sentinel:
                result.append(item)  # type: ignore[arg-type]
            if len(result) >= _TARGET_FILES:
                return result
    return result


def convert_file_only_token_pdmx(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, True, flat_pdmx)


def convert_token_and_image_pdmx(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, False, flat_pdmx)


def _filter_skipped_pieces(paths: list[Path], skip_pieces: list[str]) -> list[Path]:
    if not skip_pieces:
        return paths
    return [path for path in paths if path.stem not in skip_pieces]


def convert_pdmx(only_recreate_token_files: bool = False) -> None:
    os.makedirs(pdmx_root, exist_ok=True)
    os.makedirs(flat_pdmx, exist_ok=True)
    os.makedirs(rendered_scores, exist_ok=True)
    if not os.path.exists(pdmx_csv):
        eprint("Downloading PDMX.csv (~214 MB)")
        download_file(
            "https://zenodo.org/api/records/15571083/files/PDMX.csv/content",
            pdmx_csv,
        )

    if not os.path.exists(pdmx_mxl_root):
        eprint("Downloading PDMX mxl.tar.gz (~1.8 GB)")
        mxl_archive = os.path.join(pdmx_root, "mxl.tar.gz")
        download_file(
            "https://zenodo.org/api/records/15571083/files/mxl.tar.gz/content",
            mxl_archive,
        )
        eprint("Extracting mxl.tar.gz")
        untar_file(mxl_archive, pdmx_root)

    eprint("Reading CSV and applying filters")
    mxl_paths = _load_filtered_paths()
    eprint(f"{len(mxl_paths)} files pass pre-filters (c<={_MAX_COMPLEXITY}, tracks<={_MAX_TRACKS})")

    # complex paths
    mxl_paths.extend(
        _filter_skipped_pieces(
            load_complex_pdmx_paths(
                exclude=mxl_paths, limit=5000, csv_path=pdmx_csv, mxl_root=pdmx_root
            ),
            _SKIP_PIECES,
        )
    )

    create_musicxml_and_svg_files_from_mxl(mxl_paths, rendered_scores)
    music_xml_files = list(Path(rendered_scores).rglob("*.musicxml"))
    write_index(
        pdmx_train_index,
        music_xml_files[: len(mxl_paths)],
        convert_file_only_token_pdmx if only_recreate_token_files else convert_token_and_image_pdmx,
    )
    eprint("Done indexing")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    only_recreate_token_files = False
    if "--only-tokens" in sys.argv:
        only_recreate_token_files = True
    convert_pdmx(only_recreate_token_files)
