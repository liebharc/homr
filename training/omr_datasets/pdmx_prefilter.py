import csv
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from homr.simple_logging import eprint
from training.omr_datasets.convert_pdmx import (
    _TARGET_FILES,
    load_filtered_paths,
    pdmx_csv,
    pdmx_root,
)

MAX_TRACKS = 4
MAX_COMPLEXITY = 3
MIN_BARS = 4
MAX_BARS = 300
MAX_DENSITY = 45.0


@dataclass(frozen=True)
class _Candidate:
    path: Path
    density: float
    pitch_class_entropy: float
    n_tracks: int
    complexity: int


def _parse_candidate(
    row: dict[str, str],
    root: Path,
    excluded_stems: set[str],
    max_tracks: int,
    max_complexity: int,
    min_bars: int,
    max_bars: int,
    max_density: float,
) -> _Candidate | None:
    if (
        row["subset:no_license_conflict"] != "True"
        or row["subset:all_valid"] != "True"
        or row["subset:deduplicated"] != "True"
    ):
        return None

    try:
        n_tracks = int(row["n_tracks"])
        complexity = int(row["complexity"])
        notes_per_bar = float(row["notes_per_bar"])
        bars = int(row["song_length.bars"])
        entropy = float(row["pitch_class_entropy"]) if row["pitch_class_entropy"] else 0.0
    except (ValueError, KeyError):
        return None

    if (
        not (1 <= n_tracks <= max_tracks)
        or complexity > max_complexity
        or not (min_bars <= bars <= max_bars)
    ):
        return None

    density = notes_per_bar / n_tracks
    if density > max_density:
        return None

    mxl_path = root / row["mxl"].lstrip("./")
    if mxl_path.stem in excluded_stems:
        return None

    return _Candidate(
        path=mxl_path,
        density=density,
        pitch_class_entropy=entropy,
        n_tracks=n_tracks,
        complexity=complexity,
    )


def _log_selection(selected: list[_Candidate], total_candidates: int) -> None:
    if not selected:
        eprint("Selected 0 complex PDMX files")
        return

    densities = [c.density for c in selected]
    buckets = Counter((c.n_tracks, c.complexity) for c in selected)
    eprint(
        f"Selected {len(selected):,}/{total_candidates:,} complex PDMX files "
        f"(density min={min(densities):.1f}, med={statistics.median(densities):.1f}, "
        f"max={max(densities):.1f})"
    )
    for (n_tracks, complexity), count in sorted(buckets.items()):
        eprint(f"  tracks={n_tracks} complexity={complexity}: {count:,} files")


def load_complex_pdmx_paths(
    limit: int = _TARGET_FILES,
    exclude: Iterable[Path] | None = None,
    csv_path: str | Path = pdmx_csv,
    mxl_root: str | Path = pdmx_root,
    max_tracks: int = MAX_TRACKS,
    max_complexity: int = MAX_COMPLEXITY,
    min_bars: int = MIN_BARS,
    max_bars: int = MAX_BARS,
    max_density: float = MAX_DENSITY,
) -> list[Path]:
    """
    Selects deduplicated, valid PDMX scores sorted descending by note density
    (notes_per_bar / n_tracks) with pitch_class_entropy as tie-breaker,
    excluding any pieces in `exclude` (defaults to the first `_TARGET_FILES`
    used by `convert_pdmx.py`).
    """
    if exclude is None:
        exclude = load_filtered_paths(limit=_TARGET_FILES)
    excluded_stems = {Path(p).stem for p in exclude}
    root = Path(mxl_root)

    candidates: list[_Candidate] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            candidate = _parse_candidate(
                row,
                root,
                excluded_stems,
                max_tracks=max_tracks,
                max_complexity=max_complexity,
                min_bars=min_bars,
                max_bars=max_bars,
                max_density=max_density,
            )
            if candidate is not None:
                candidates.append(candidate)

    candidates.sort(key=lambda c: (c.density, c.pitch_class_entropy), reverse=True)
    selected = candidates[:limit]
    _log_selection(selected, len(candidates))
    return [c.path for c in selected]
