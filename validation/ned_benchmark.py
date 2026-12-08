# flake8: noqa: T201

"""
OMR-NED benchmark framework.

Three parts are kept distinct and swappable:
  - Data source  (smb.py, polish-scores.py, ...) - yields (sample_id, kern_text, image)
  - Tool         (tools.py)                      - (kern_text, image) -> output_text
  - Check        (ned_score.py)                  - compute_ned + NedResult

Tools may return MusicXML or **kern; the format is auto-detected and parsed directly
- no intermediate conversion.  The raw tool output is stored as-is in the database.

Detailed report
---------------
Pass ``output_db`` to ``run_benchmark`` to write a SQLite database with:
  - ``samples``     - one row per sample: raw kern + raw tool output + NED metrics
  - ``token_events``- one row per edit-distance alignment op (match/delete/insert/substitute)
                      with all component fields (rhythm, pitch, lift, articulation, slur)

Example queries:
  -- How often was a clef missing?
  SELECT COUNT(*) FROM token_events WHERE event_type='delete' AND exp_rhythm LIKE '%clef%';

  -- How often was pitch A6 mistaken with B8?
  SELECT COUNT(*) FROM token_events
  WHERE event_type='substitute' AND exp_pitch='A6' AND act_pitch='B8';

  -- Most error-prone expected tokens overall (by rhythm):
  SELECT exp_rhythm, COUNT(*) AS errors
  FROM token_events WHERE event_type!='match' AND exp_rhythm IS NOT NULL
  GROUP BY exp_rhythm ORDER BY errors DESC LIMIT 20;

  -- How often does '#' get hallucinated?
  SELECT COUNT(*) FROM token_events
  WHERE (event_type='insert' AND act_lift='#')
     OR (event_type='substitute' AND act_lift='#' AND (exp_lift IS NULL OR exp_lift!='#'));
"""

import contextlib
import os
import queue
import signal
import statistics
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

from validation.benchmark_db import BenchmarkDB
from validation.ned_score import NedResult, ScoreConfig, score_sample

_SAMPLE_TIMEOUT_S = 120  # per-sample wall-clock limit; guards against infinite loops


@contextlib.contextmanager
def _sample_timeout() -> Iterator[None]:
    """Raise TimeoutError if the block exceeds _SAMPLE_TIMEOUT_S seconds."""

    def _handler(signum: int, frame: object) -> None:
        raise TimeoutError(f"sample timed out after {_SAMPLE_TIMEOUT_S}s")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(_SAMPLE_TIMEOUT_S)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def _print_stats(label: str, values: list[float]) -> None:
    print(f"  {label}:")  # noqa: T201
    print(f"    Mean:     {statistics.mean(values) * 100:6.2f}%")  # noqa: T201
    print(f"    Median:   {statistics.median(values) * 100:6.2f}%")  # noqa: T201
    print(f"    Min:      {min(values) * 100:6.2f}%")  # noqa: T201
    print(f"    Max:      {max(values) * 100:6.2f}%")  # noqa: T201
    if len(values) > 1:
        pct_vals = [v * 100 for v in values]
        print(f"    Variance: {statistics.variance(pct_vals):8.4f}%²")  # noqa: T201


def _record_success(
    sample_id: str,
    kern_text: str,
    raw_output: str,
    results: list[NedResult],
    db: BenchmarkDB,
    score_config: ScoreConfig,
) -> None:
    result, events = score_sample(kern_text, raw_output, score_config)
    results.append(result)
    print(  # noqa: T201
        f"[{sample_id}] NED={result.ned * 100:5.1f}%  "
        f"rhythm={result.rhythm_ned * 100:5.1f}%  "
        f"pitch={result.pitch_ned * 100:5.1f}%  "
        f"lift={result.lift_ned * 100:5.1f}%  "
        f"art={result.articulation_ned * 100:5.1f}%  "
        f"slur={result.slur_ned * 100:5.1f}%  "
        f"dist={result.distance:4d}  ref={result.kern_len:4d}  pred={result.xml_len:4d}"
    )
    db.write_success(sample_id, kern_text, raw_output, result, events)


def _record_failure(
    sample_id: str,
    kern_text: str,
    error: str,
    failures: list[tuple[str, str]],
    db: BenchmarkDB,
    verbose: bool,
    exc: BaseException | None = None,
    actual_text: str | None = None,
) -> None:
    failures.append((sample_id, error))
    print(f"[{sample_id}] ERROR: {error}", file=sys.stderr)  # noqa: T201
    if verbose and exc is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    db.write_failure(sample_id, kern_text, error, actual_text)


def update_ned_scores(
    output_db: str,
    verbose: bool = False,
    limit: int | None = None,
    score_config: ScoreConfig | None = None,
) -> None:
    """Recompute NED for all samples with stored actual_text using the current parsers.

    Samples whose actual_text is NULL (tool failures or hard parse errors) are skipped,
    since there is no output to re-parse.
    limit: if set, process at most this many samples.
    """
    cfg = score_config or ScoreConfig()
    db = BenchmarkDB(output_db)
    query = (
        "SELECT sample_id, kern_text, actual_text FROM samples"
        " WHERE actual_text IS NOT NULL ORDER BY rowid"
    )
    if limit is not None:
        query += f" LIMIT {limit}"
    rows = db._conn.execute(query).fetchall()

    print(f"Recomputing NED for {len(rows)} samples …")  # noqa: T201

    results: list[NedResult] = []
    failures: list[tuple[str, str]] = []

    for sample_id, kern_text, actual_text in rows:
        try:
            result, events = score_sample(kern_text, actual_text, cfg)
            db.write_success(sample_id, kern_text, actual_text, result, events)

            results.append(result)
            print(  # noqa: T201
                f"[{sample_id}] NED={result.ned * 100:5.1f}%  "
                f"rhythm={result.rhythm_ned * 100:5.1f}%  "
                f"pitch={result.pitch_ned * 100:5.1f}%"
            )
        except Exception as e:  # noqa: BLE001
            failures.append((sample_id, str(e)))
            print(f"[{sample_id}] ERROR: {e}", file=sys.stderr)  # noqa: T201
            if verbose:
                traceback.print_exception(type(e), e, e.__traceback__)

    db.close()

    print()  # noqa: T201
    summary = f"Updated {len(results)} samples"
    if failures:
        summary += f", {len(failures)} newly failed"
    print(summary)  # noqa: T201
    if results:
        _print_stats("Overall NED ", [r.ned for r in results])
        _print_stats("Rhythm NED  ", [r.rhythm_ned for r in results])
        _print_stats("Pitch NED   ", [r.pitch_ned for r in results])


class Sample:
    def __init__(self, sample_id: str, kern_text: str, image_path: Path) -> None:
        self.sample_id = sample_id
        self.kern_text = kern_text
        self.image_path = image_path
        self.raw_output = ""
        self.error = ""

    def set_success(self, raw_output: str) -> None:
        self.raw_output = raw_output
        self.error = ""

    def set_failure(self, error: str) -> None:
        self.raw_output = ""
        self.error = error


class SampleBatch:
    def __init__(self, index: int, samples: list[Sample]) -> None:
        self.index = index
        self.samples = samples

    def begin(self) -> None:
        self.time = time.perf_counter()

    def end(self) -> None:
        self.time = time.perf_counter() - self.time
        print(
            f"\n--- Batch {self.index} ({len(self.samples)} samples) done in {self.time:.1f}s ---"
        )


def run_benchmark(
    samples: list[Sample],
    tool: Callable[[str, Path | None], str],
    num_workers: int,
    output_db: str,
    limit: int | None = None,
    verbose: bool = False,
    continue_run: bool = False,
    batch_size: int = 10,
    score_config: ScoreConfig | None = None,
) -> None:
    """
    Wire data source, tool, and check together.

    samples:      list of (sample_id, kern_text, image_path) from any data source
    tool:         (kern_text, image_path) -> output_text (MusicXML or **kern)
                  If the tool has a batch_run() method, samples are processed in chunks of
                  batch_size (useful for homr which loads model weights once per chunk).
    output_db:    path to a SQLite file; written fresh by default, or appended with continue_run
    continue_run: if True, skip sample_ids already present in output_db
    batch_size:   number of samples per batch_run() call (default 10)
    score_config: parser and filtering options for NED scoring
    """
    cfg = score_config or ScoreConfig()
    skip_ids: set[str] = set()

    if not continue_run and os.path.exists(output_db):
        os.remove(output_db)
    db = BenchmarkDB(output_db)
    if continue_run:
        skip_ids = db.already_processed_ids()
        if skip_ids:
            print(  # noqa: T201
                f"Continuing run — skipping {len(skip_ids)} already-processed samples."
            )

    results: list[NedResult] = []
    failures: list[tuple[str, str]] = []

    samples = samples[:limit]
    active = [s for s in samples if s.sample_id not in skip_ids]
    skipped = len(samples) - len(active)

    if hasattr(tool, "batch_run") and active:
        # Batch mode: split into chunks so progress is visible after each batch.
        pending: queue.Queue[SampleBatch] = queue.Queue()
        completed: queue.Queue[SampleBatch] = queue.Queue()
        for i in range(0, len(active), batch_size):
            index_batch = i // batch_size + 1
            samples_batch = active[i : i + batch_size]
            pending.put(SampleBatch(index_batch, samples_batch))

        num_batches = pending.qsize()
        num_workers = min(num_workers, num_batches)

        print(f"start {num_batches} batches with {num_workers} workers")

        def _worker() -> None:
            while True:
                try:
                    batch = pending.get_nowait()
                except queue.Empty:
                    return
                batch.begin()
                try:
                    tool.batch_run(batch.samples)
                except Exception as e:  # noqa: BLE001
                    # The main thread waits for every batch, it must not get lost
                    for sample in batch.samples:
                        sample.set_failure(str(e))
                batch.end()
                completed.put(batch)

        workers = [
            threading.Thread(target=_worker, name=f"benchmark-worker-{i}")
            for i in range(num_workers)
        ]
        start_time = time.perf_counter()
        for w in workers:
            w.start()

        for _ in range(num_batches):
            batch = completed.get()

            for sample in batch.samples:
                if sample.error:
                    _record_failure(
                        sample.sample_id, sample.kern_text, sample.error, failures, db, verbose
                    )
                else:
                    try:
                        with _sample_timeout():
                            _record_success(
                                sample.sample_id,
                                sample.kern_text,
                                sample.raw_output,
                                results,
                                db,
                                cfg,
                            )
                    except Exception as e:  # noqa: BLE001
                        _record_failure(
                            sample.sample_id,
                            sample.kern_text,
                            str(e),
                            failures,
                            db,
                            verbose,
                            e,
                            actual_text=sample.raw_output,
                        )

        for w in workers:
            w.join()

        print(f"All batch done in {(time.perf_counter() - start_time):.1f}s, ")
    else:
        # Single-sample mode.
        for sample in active:
            try:
                with _sample_timeout():
                    sample.set_success(tool(sample.kern_text, sample.image_path))
                    _record_success(
                        sample.sample_id,
                        sample.kern_text,
                        sample.raw_output,
                        results,
                        db,
                        cfg,
                    )
            except Exception as e:  # noqa: BLE001
                _record_failure(
                    sample.sample_id,
                    sample.kern_text,
                    str(e),
                    failures,
                    db,
                    verbose,
                    e,
                    actual_text=sample.raw_output,
                )

    db.close()

    print()  # noqa: T201
    summary = (
        f"Processed {len(results) + len(failures)} samples: "
        f"{len(results)} succeeded, {len(failures)} failed."
    )
    if skipped:
        summary += f" ({skipped} skipped, already in DB)"
    print(summary)  # noqa: T201

    if results:
        print("\nAggregate Statistics:")  # noqa: T201
        _print_stats("Overall NED ", [r.ned for r in results])
        _print_stats("Rhythm NED  ", [r.rhythm_ned for r in results])
        _print_stats("Pitch NED   ", [r.pitch_ned for r in results])
        _print_stats("Lift NED    ", [r.lift_ned for r in results])
        _print_stats("Artic NED   ", [r.articulation_ned for r in results])
        _print_stats("Slur NED    ", [r.slur_ned for r in results])

    if failures:
        print(f"\nFailures ({len(failures)}):")  # noqa: T201
        for fid, err in failures:
            print(f"  [{fid}] {err}")  # noqa: T201
