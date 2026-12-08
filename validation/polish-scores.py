# flake8: noqa: S101

"""
btrkeks/polish-scores benchmark: measures OMR quality on the Polish Scores dataset.

Data source: btrkeks/polish-scores (HuggingFace dataset).
Tool:        selectable via --tool (default: music21).
Check:       ned_benchmark.run_benchmark
"""

import argparse
import tempfile
from pathlib import Path

from validation.ned_benchmark import Sample, run_benchmark, update_ned_scores
from validation.ned_score import ScoreConfig
from validation.tools import TOOLS


def _add_kern_header(kern: str) -> str:
    """Prepend **kern header lines when the dataset strips them."""
    for line in kern.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("!"):
            continue
        if not stripped.startswith("**"):
            n_spines = len(line.split("\t"))
            return "\t".join(["**kern"] * n_spines) + "\n" + kern
        break
    return kern


def get_polish_scores_samples(
    image_dir: Path,
) -> list[Sample]:
    from datasets import Image, load_dataset  # type: ignore  # noqa: PLC0415

    ds = load_dataset("btrkeks/polish-scores")["train"]
    ds = ds.cast_column("image", Image(decode=False))  # Don't decode on image colume.
    result = []
    for i, sample in enumerate(ds):
        assert sample["transcription_kern"] and sample["image"]["bytes"]
        kern = _add_kern_header(sample["transcription_kern"])
        image_path = image_dir / f"{i}.png"
        image_path.write_bytes(sample["image"]["bytes"])
        result.append(Sample(str(i), kern, image_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="OMR-NED benchmark for btrkeks/polish-scores.")
    parser.add_argument("--limit", type=int, default=None, help="Only process N samples.")
    parser.add_argument("--workers", type=int, default=1, help="Number of threads to use.")
    parser.add_argument("--verbose", action="store_true", help="Print traceback on failure.")
    parser.add_argument("--output", type=str, default=None, help="Path to SQLite output file.")
    parser.add_argument(
        "--update",
        action="store_true",
        help="Recompute NED from stored kern/output data without re-running the tool.",
    )
    parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="Skip samples already present in --output and append new results.",
    )
    parser.add_argument(
        "--tool",
        choices=list(TOOLS),
        default="music21",
        help="OMR tool to benchmark (default: music21).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Samples per batch for tools that support batch_run (default: 10).",
    )
    parser.add_argument(
        "--kern-parser",
        choices=["native", "music21"],
        default="native",
        dest="kern_parser",
        help=(
            "Parser for the kern ground-truth side of NED comparison. "
            "'native' (default) = built-in humdrum parser; 'music21' = music21-based parser."
        ),
    )
    parser.add_argument(
        "--xml-parser",
        choices=["native", "music21", "musicdiff", "musicdiff_detailed"],
        default="native",
        dest="xml_parser",
        help=(
            "Parser/method for the NED comparison. "
            "'native' (default) = built-in token pipeline; "
            "'music21' = music21-based token pipeline; "
            "'musicdiff' = musicdiff holistic OMR-NED (component NEDs not available)."
            "'musicdiff_detailed' = musicdiff holistic OMR-NED."
        ),
    )
    args = parser.parse_args()
    output_db = args.output or f"polish-scores_{args.tool}.db"
    score_config = ScoreConfig(
        kern_parser=args.kern_parser,
        xml_parser=args.xml_parser,
        ignore_unreliable_articulation=True,
        ignore_dynamic=True,
    )

    if args.update:
        update_ned_scores(
            output_db,
            verbose=args.verbose,
            limit=args.limit,
            score_config=score_config,
        )
        return

    tool = TOOLS[args.tool]
    with tempfile.TemporaryDirectory() as image_dir:
        run_benchmark(
            get_polish_scores_samples(Path(image_dir)),
            tool,
            args.workers,
            limit=args.limit,
            verbose=args.verbose,
            output_db=output_db,
            continue_run=args.continue_run,
            batch_size=args.batch_size,
            score_config=score_config,
        )


if __name__ == "__main__":
    main()
