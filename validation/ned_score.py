"""
NED scoring: given a kern ground truth and tool output, compute a NedResult.

Supports two scoring backends:
  - Native token-based comparison (fast, kern-specific component breakdown)
  - musicdiff structural comparison (slower, more robust cross-format alignment)

Public API: score_sample, ScoreConfig, NedResult, TokenEvent
"""

import contextlib
import copy
import difflib
import functools
import io
import itertools
import os
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import editdistance

from homr.circle_of_fifths import strip_naturals
from homr.transformer.vocabulary import (
    EncodedSymbol,
    empty,
    nonote,
    sort_token_chords,
    split_slur_and_beam,
)
from training.omr_datasets.humdrum_kern_parser import convert_kern_to_parts
from training.omr_datasets.music_xml_parser import (
    music_xml_file_to_tokens,
    normalize_barlines_and_repeats,
)

if TYPE_CHECKING:
    import music21 as m21


@dataclass(frozen=True)
class ScoreConfig:
    kern_parser: str = "native"
    xml_parser: str = "native"
    ignore_unreliable_articulation: bool = False
    ignore_dynamic: bool = False
    notes_and_rests_only: bool = False

    def __post_init__(self) -> None:
        if self.notes_and_rests_only and self.xml_parser in ("musicdiff", "musicdiff_detailed"):
            raise ValueError("notes_and_rests_only needs the native or music21 xml_parser")


@dataclass
class NedResult:
    ned: float
    distance: int
    kern_len: int
    xml_len: int
    rhythm_ned: float
    pitch_ned: float
    lift_ned: float
    articulation_ned: float
    slur_ned: float


class TokenEvent(TypedDict):
    staff: str
    event_type: str  # 'match' | 'delete' | 'insert' | 'substitute'
    exp_rhythm: str | None
    exp_pitch: str | None
    exp_lift: str | None
    exp_articulation: str | None
    exp_slur: str | None
    act_rhythm: str | None
    act_pitch: str | None
    act_lift: str | None
    act_articulation: str | None
    act_slur: str | None


# ---------------------------------------------------------------------------
# Known ground-truth reliability exceptions (dataset-specific, opt-in only)
# ---------------------------------------------------------------------------

# btrkeks/polish-scores' kern transcriptions do not reliably encode SOME articulation
# marks, even on pages where the source engraving has them on nearly every note.
# Confirmed by an audit of all 112 samples (grep each kern for every articulation
# character humdrum_kern_parser.py recognizes):
#   staccato ('), staccatissimo (`), turn (S or $): ZERO occurrences in ALL 112 samples
#   dynamics (**dynam): ZERO occurrences in ALL 112 samples (and humdrum_kern_parser.py
#     does not parse **dynam), so tools that emit <dynamics> are otherwise penalised.
#   accent (^), arpeggiate (:), fermata (;), trill/mordent (t/T/m/M): present normally
#     (e.g. accent: 377 occurrences across 96/112 samples) - these are NOT excluded
# Concrete, independently-checkable proof for staccato specifically: sample 79
# ("Gavotte", Jules Zarembski Op. 29) shows a staccato dot under/over nearly every
# single note in both staves throughout the whole page - see
# datasets/polish-scores/79.png - yet its kern transcription
# (datasets/polish-scores/79.krn) contains zero staccato markers ('):
#   python -c "print(open('datasets/polish-scores/79.krn').read().count(chr(39)))"   # -> 0
# Scoring these specific marks against ground truth like this measures the dataset's own
# transcription completeness, not tool accuracy - staccato hallucination was the single
# largest confusion pair in the whole polish-scores benchmark (1521 occurrences) before
# this exclusion existed. Accent, despite also being a large confusion pair, is NOT
# included here: the audit shows it genuinely is encoded in 86% of samples, so its
# hallucination rate is real signal about tool accuracy, not a ground-truth artifact.
#
# This is a btrkeks/polish-scores transcription artifact, not a property of the underlying
# scores/edition: the alternative HuggingFace dataset PRAIG/polish-scores covers the same
# scores and does reliably encode these marks. We still use btrkeks/polish-scores because
# it ships plain **kern directly, while PRAIG/polish-scores uses **ekern and requires the
# kernpy package to convert to **kern first - kernpy pins a antlr4-python3-runtime version
# that hard-conflicts with omegaconf (a transitive dependency of rapidocr, used in homr's
# live title-detection pipeline). So the transcription gap is accepted as the cost of
# avoiding that dependency conflict, not because a cleaner-ground-truth dataset is
# unavailable.
#
# This must stay opt-in: every scoring entry point below defaults
# ignore_unreliable_articulation to False, and only validation/polish-scores.py ever
# passes True. Other datasets (e.g. smb) have not been audited for the same problem and
# must not silently inherit this exception just because they share this scoring code.

# Only these specific components are unreliable in this dataset's ground truth (see
# audit above) - NOT the whole articulation field, which also carries accent, arpeggiate,
# fermata, trill, mordent etc. that ARE reliably encoded and must keep contributing to
# the score.
_UNRELIABLE_ARTICULATION_COMPONENTS = frozenset({"staccato", "staccatissimo", "turn"})


def _without_unreliable_articulation(articulation: str) -> str:
    """Removes only the unreliable components from a (possibly compound,
    underscore-joined) articulation value, e.g. "accent_staccato" -> "accent" - accent
    must survive since it is reliably encoded (see audit above), only the co-occurring
    staccato mark is dropped. nonote (".") and empty ("_") pass through unchanged."""
    if articulation in (nonote, empty):
        return articulation
    kept = [c for c in articulation.split("_") if c not in _UNRELIABLE_ARTICULATION_COMPONENTS]
    return "_".join(kept) if kept else empty


def _strip_articulation_from_parts(
    parts: list[list[EncodedSymbol]],
) -> list[list[EncodedSymbol]]:
    """Native-path counterpart to _strip_articulation_from_score below: rewrites
    articulation on a copy of every symbol so the unreliable components can never
    contribute to the diff, without touching rhythm/pitch/lift/slur/position or any
    other (reliable) articulation component."""
    result = []
    for part in parts:
        new_part = []
        for s in part:
            cleared = copy.copy(s)
            cleared.articulation = _without_unreliable_articulation(s.articulation)
            new_part.append(cleared)
        result.append(new_part)
    return result


def _strip_dynamic_from_parts(
    parts: list[list[EncodedSymbol]],
) -> list[list[EncodedSymbol]]:
    """Native-path counterpart to _strip_dynamic_from_score below: drops dynamic tokens."""
    result = []
    for part in parts:
        new_part = []
        for s in part:
            if s.rhythm.startswith("dynamic") or s.articulation.startswith("dynamic"):
                continue
            new_part.append(s)
        result.append(new_part)
    return result


def _notes_and_rests_only(parts: list[list[EncodedSymbol]]) -> list[list[EncodedSymbol]]:
    """Keeps only notes, rests and chord links, without articulation and slur."""
    result = []
    for part in parts:
        new_part = []
        for s in part:
            if s.rhythm != "chord" and not s.rhythm.startswith(("note_", "rest_")):
                continue
            kept = copy.copy(s)
            kept.articulation = nonote
            kept.slur = nonote
            new_part.append(kept)
        result.append(new_part)
    return result


def _strip_articulation_from_score(score: "m21.stream.Score") -> None:
    """musicdiff-path counterpart to _strip_articulation_from_parts above: mutates the
    music21 Score in place, removing only Staccato/Staccatissimo articulations and
    Turn/InvertedTurn expressions - the same narrow set as the native path, leaving
    accent, fermata, trill, mordent, etc. untouched."""
    import music21.articulations as m21_articulations  # noqa: PLC0415
    import music21.expressions as m21_expressions  # noqa: PLC0415

    unreliable_articulations = (m21_articulations.Staccato, m21_articulations.Staccatissimo)
    unreliable_expressions = (m21_expressions.Turn, m21_expressions.InvertedTurn)
    for n in score.recurse().notes:
        n.articulations = [
            a for a in n.articulations if not isinstance(a, unreliable_articulations)
        ]
        n.expressions = [e for e in n.expressions if not isinstance(e, unreliable_expressions)]


def _strip_dynamic_from_score(score: "m21.stream.Score") -> None:
    """Remove dynamic marks and hairpins before musicdiff scoring."""
    import music21.dynamics as m21_dynamics  # noqa: PLC0415

    dynamic_classes = (m21_dynamics.Dynamic, m21_dynamics.DynamicWedge)
    for d in list(score.recurse().getElementsByClass(dynamic_classes)):
        if d.activeSite is not None:
            d.activeSite.remove(d)


# ---------------------------------------------------------------------------
# Native token-based scoring
# ---------------------------------------------------------------------------


def _strip_position(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Also drops beams, so that scores stay comparable with models without beams."""
    return [
        EncodedSymbol(s.rhythm, s.pitch, s.lift, s.articulation, split_slur_and_beam(s.slur)[0])
        for s in symbols
    ]


def _flatten_part(measures: Sequence[Sequence[EncodedSymbol]]) -> list[EncodedSymbol]:
    flat = normalize_barlines_and_repeats(measures)
    return [t for chord in sort_token_chords(flat) for t in chord]


def _component_dist(a: list[EncodedSymbol], b: list[EncodedSymbol], field: str) -> int:
    return editdistance.eval([getattr(s, field) for s in a], [getattr(s, field) for s in b])


def _move_split_to(
    split: list[list[ET.Element]], cursors: list[int], idx: int, target: int
) -> None:
    """Adds a backup or forward to the last measure of split part idx to reach target."""
    delta = target - cursors[idx]
    if delta:
        move = ET.SubElement(split[idx][-1], "forward" if delta > 0 else "backup")
        ET.SubElement(move, "duration").text = str(abs(delta))
        cursors[idx] = target


def _split_grand_staff_part(part: ET.Element) -> list[ET.Element]:
    """
    Split a single <part> with <staves>2</staves> into two single-staff <part>
    elements. <staves> may change within the part, e.g. single staff systems
    followed by grand staves; the second part then has empty measures where
    the page shows one staff. Returns [part] unchanged if it never has 2
    staves (this also covers the (currently unseen) 3+-staff case: splitting
    would silently drop any staff beyond the second, so we leave those parts
    alone rather than guess).
    """
    staves = [int(el.text or "1") for el in part.iter("staves")]
    if not staves or max(staves) != 2:
        return [part]

    def _staff_num(el: ET.Element) -> int:
        s = el.find("staff")
        return int(s.text) if s is not None and s.text else 0

    # Build two lists of measure elements, one per staff.
    split: list[list[ET.Element]] = [[], []]
    for measure in part.findall("measure"):
        for idx in range(2):
            split[idx].append(ET.Element("measure", measure.attrib))
        # The time in the measure, and in each split part. A part gets a backup or
        # forward where its time differs, e.g. a second voice of the same staff.
        time = 0
        cursors = [0, 0]
        _move_to = functools.partial(_move_split_to, split, cursors)

        for child in measure:
            tag = child.tag

            if tag in ("backup", "forward"):
                duration = int(child.findtext("duration") or 0)
                time = max(0, time + (duration if tag == "forward" else -duration))
                continue

            if tag == "note":
                s = _staff_num(child) - 1
                is_chord = child.find("chord") is not None
                duration = (
                    0 if child.find("grace") is not None else int(child.findtext("duration") or 0)
                )
                if 0 <= s < 2:
                    if not is_chord:
                        _move_to(s, time)
                    split[s][-1].append(child)
                    if not is_chord:
                        cursors[s] = time + duration
                if not is_chord:
                    time += duration
                continue

            if tag == "direction":
                s = _staff_num(child) - 1
                if 0 <= s < 2:
                    _move_to(s, time)
                    split[s][-1].append(child)
                else:
                    for idx in range(2):
                        _move_to(idx, time)
                    split[0][-1].append(child)
                    split[1][-1].append(copy.deepcopy(child))
                continue

            if tag == "attributes":
                attrs: list[ET.Element] = [ET.Element("attributes"), ET.Element("attributes")]
                for ac in child:
                    if ac.tag in ("staves", "part-symbol"):
                        continue
                    if ac.tag in ("clef", "staff-details"):
                        num = int(ac.get("number", "1")) - 1
                        if 0 <= num < 2:
                            el = copy.deepcopy(ac)
                            el.attrib.pop("number", None)
                            attrs[num].append(el)
                        continue
                    attrs[0].append(ac)
                    attrs[1].append(copy.deepcopy(ac))
                for idx, attr_el in enumerate(attrs):
                    if len(attr_el):
                        _move_to(idx, time)
                        split[idx][-1].append(attr_el)
                continue

            # barline, print, sound, ... -> both parts
            for idx in range(2):
                _move_to(idx, time)
            split[0][-1].append(child)
            split[1][-1].append(copy.deepcopy(child))

    result = []
    for measures in split:
        p = ET.Element("part")
        for m in measures:
            p.append(m)
        result.append(p)
    return result


def _split_grand_staff(xml_text: str) -> str:
    """
    Split every <part> that has <staves>2</staves> into two single-staff
    <part> elements, in place, keeping the relative order of the other parts.

    Tools like homr output a piano grand staff as one <Part> with
    <staves>2</staves> and each note tagged <staff>1</staff> or
    <staff>2</staff>. music_xml_file_to_tokens treats a part as a single
    voice, so an unsplit grand staff dumps both staves into one token stream
    -- inflating NED massively against a kern ground truth that has the
    staves as separate spines. This isn't limited to piano-only scores (a
    single <part> document): the same problem occurs whenever a grand staff
    is combined with other parts, e.g. a solo voice plus piano accompaniment,
    so we split every matching part rather than only a lone one.
    """
    try:
        root = ET.fromstring(xml_text)  # noqa: S314
    except ET.ParseError:
        return xml_text

    parts = root.findall("part")
    final_parts = [split for part in parts for split in _split_grand_staff_part(part)]
    if len(final_parts) == len(parts):
        return xml_text  # nothing was split

    new_root = ET.Element(root.tag, root.attrib)
    for child in root:
        if child.tag not in ("part-list", "part"):
            new_root.append(copy.deepcopy(child))

    part_list = ET.SubElement(new_root, "part-list")
    for index, final_part in enumerate(final_parts):
        part_id = f"P{index + 1}"
        final_part.set("id", part_id)
        score_part = ET.SubElement(part_list, "score-part", id=part_id)
        ET.SubElement(score_part, "part-name").text = part_id
        new_root.append(final_part)

    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(new_root, encoding="unicode")


def _kern_parts(kern_text: str, kern_parser: str) -> list[list[EncodedSymbol]]:
    """Return per-part token lists using the selected kern parser."""
    if kern_parser == "music21":
        from training.omr_datasets.music21_kern_parser import (  # noqa: PLC0415
            convert_kern_to_parts_music21,
        )

        return convert_kern_to_parts_music21(kern_text.splitlines())
    return convert_kern_to_parts(kern_text.splitlines())  # "native"


def _xml_parts_from_text(xml_text: str, xml_parser: str) -> list[list[EncodedSymbol]]:
    """Return flat per-part token lists using the selected XML parser."""
    if xml_parser == "music21":
        from training.omr_datasets.music21_xml_parser import (  # noqa: PLC0415
            convert_xml_to_parts_music21,
        )

        return convert_xml_to_parts_music21(xml_text)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".musicxml", delete=False, encoding="utf-8"
    ) as f:
        f.write(xml_text)
        xml_path = f.name
    try:
        xml_voices = music_xml_file_to_tokens(xml_path, sounding_pitch=True)
    finally:
        os.remove(xml_path)
    return [_flatten_part(p) for p in xml_voices]


def _is_xml(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith("<?xml") or "<score-partwise" in stripped[:500]


def _score_parts(text: str, kern_parser: str, xml_parser: str) -> list[list[EncodedSymbol]]:
    """Parse a score (MusicXML or **kern) into per-part token lists.

    MusicXML is parsed with xml_parser; **kern is parsed directly with kern_parser
    - no intermediate kern->XML conversion.
    """
    if _is_xml(text):
        xml_text = _split_grand_staff(text)
        raw = _xml_parts_from_text(xml_text, xml_parser)
        return [_strip_position(strip_naturals(p)) for p in raw]
    raw = _kern_parts(text, kern_parser)
    return [_strip_position([t for chord in sort_token_chords(p) for t in chord]) for p in raw]


def _parse_output(
    kern_text: str,
    raw_output: str,
    config: ScoreConfig,
) -> tuple[list[list[EncodedSymbol]], list[list[EncodedSymbol]]]:
    """Parse ground truth (kern or MusicXML) and tool raw output into per-part token lists."""
    gt_parts = _score_parts(kern_text, config.kern_parser, config.xml_parser)
    pred_parts = _score_parts(raw_output, config.kern_parser, config.xml_parser)
    if config.ignore_unreliable_articulation:
        gt_parts = _strip_articulation_from_parts(gt_parts)
        pred_parts = _strip_articulation_from_parts(pred_parts)
    if config.ignore_dynamic:
        gt_parts = _strip_dynamic_from_parts(gt_parts)
        pred_parts = _strip_dynamic_from_parts(pred_parts)
    if config.notes_and_rests_only:
        gt_parts = _notes_and_rests_only(gt_parts)
        pred_parts = _notes_and_rests_only(pred_parts)
    return gt_parts, pred_parts


# Brute-force exact assignment is only used up to this many parts (8! = 40320
# permutations, each a handful of editdistance.eval calls - a few tens of ms
# at most). Real scores in these datasets top out around quartets (4 parts);
# this is a generous margin above that, not a tuned/observed limit.
_MAX_PARTS_FOR_EXACT_MATCHING = 8


def _greedy_part_permutation(cost: list[list[int]]) -> list[int]:
    """Fallback for _best_part_permutation when there are too many parts to brute-force:
    repeatedly take the cheapest remaining (kern-index, xml-index) pair. Not guaranteed
    optimal, but reasonable, and only reached for part counts not observed in practice.
    """
    n = len(cost)
    remaining_rows = set(range(n))
    remaining_cols = set(range(n))
    perm = [-1] * n
    pairs = sorted((cost[i][j], i, j) for i in range(n) for j in range(n))
    for _, i, j in pairs:
        if i in remaining_rows and j in remaining_cols:
            perm[i] = j
            remaining_rows.discard(i)
            remaining_cols.discard(j)
    return perm


def _best_part_permutation(cost: list[list[int]]) -> list[int]:
    """Returns perm such that pairing row i with column perm[i] minimizes total cost."""
    n = len(cost)
    if n <= 1:
        return list(range(n))
    if n > _MAX_PARTS_FOR_EXACT_MATCHING:
        return _greedy_part_permutation(cost)
    best_perm = list(range(n))
    best_total = sum(cost[i][best_perm[i]] for i in range(n))
    for perm in itertools.permutations(range(n)):
        total = sum(cost[i][j] for i, j in enumerate(perm))
        if total < best_total:
            best_total = total
            best_perm = list(perm)
    return best_perm


def _align_parts(
    kern_parts: list[list[EncodedSymbol]],
    xml_parts: list[list[EncodedSymbol]],
) -> tuple[list[list[EncodedSymbol]], list[list[EncodedSymbol]]]:
    """
    Reorders xml_parts (after padding both lists to equal length with empty parts as
    needed) so that xml_parts[i] is the best content match for kern_parts[i], rather than
    assuming the two already agree on part order.

    Kern's spine order and a tool's part order do not always follow the same convention -
    e.g. a kern file can encode a vocal-plus-piano piece as [bass, treble, treble], while
    homr's split-grand-staff output (see _split_grand_staff) lists [vocal, piano-treble,
    piano-bass] for the same piece - a near-exact reversal despite every part having a
    real, correct match. Aligning purely by position would compare kern's bass against
    homr's vocal part, wildly inflating both the aggregate NED and any per-part
    diagnostics, even though the transcription itself may be perfectly fine. Matching by
    minimum total edit distance (an assignment problem, solved exactly for the realistic
    part counts in these datasets - see _best_part_permutation) finds the correct
    correspondence regardless of what order either side happens to list parts in.
    """
    n = max(len(kern_parts), len(xml_parts), 1)
    kern_padded = [kern_parts[i] if i < len(kern_parts) else [] for i in range(n)]
    xml_padded = [xml_parts[i] if i < len(xml_parts) else [] for i in range(n)]
    cost = [[editdistance.eval(k, x) for x in xml_padded] for k in kern_padded]
    perm = _best_part_permutation(cost)
    return kern_padded, [xml_padded[j] for j in perm]


def _ned_from_parts(
    kern_parts: list[list[EncodedSymbol]],
    xml_parts: list[list[EncodedSymbol]],
) -> NedResult:
    kern_parts, xml_parts = _align_parts(kern_parts, xml_parts)
    n = len(kern_parts)

    total_dist = sum(editdistance.eval(kern_parts[i], xml_parts[i]) for i in range(n))
    kern_len = sum(len(k) for k in kern_parts)
    xml_len = sum(len(x) for x in xml_parts)
    denominator = max(kern_len + xml_len, 1)

    def _cned(field: str) -> float:
        return (
            sum(_component_dist(kern_parts[i], xml_parts[i], field) for i in range(n)) / denominator
        )

    return NedResult(
        ned=total_dist / denominator,
        distance=total_dist,
        kern_len=kern_len,
        xml_len=xml_len,
        rhythm_ned=_cned("rhythm"),
        pitch_ned=_cned("pitch"),
        lift_ned=_cned("lift"),
        articulation_ned=_cned("articulation"),
        slur_ned=_cned("slur"),
    )


def _part_staff_name(i: int, n: int) -> str:
    if n == 2:
        return "upper" if i == 0 else "lower"
    return f"part_{i}"


def _events_for_parts(
    kern_parts: list[list[EncodedSymbol]],
    xml_parts: list[list[EncodedSymbol]],
) -> list[TokenEvent]:
    kern_parts, xml_parts = _align_parts(kern_parts, xml_parts)
    n = len(kern_parts)
    events: list[TokenEvent] = []
    for i in range(n):
        events.extend(_alignment_events(kern_parts[i], xml_parts[i], _part_staff_name(i, n)))
    return events


def _make_event(
    staff: str,
    event_type: str,
    exp: EncodedSymbol | None,
    act: EncodedSymbol | None,
) -> TokenEvent:
    return TokenEvent(
        staff=staff,
        event_type=event_type,
        exp_rhythm=exp.rhythm if exp is not None else None,
        exp_pitch=exp.pitch if exp is not None else None,
        exp_lift=exp.lift if exp is not None else None,
        exp_articulation=exp.articulation if exp is not None else None,
        exp_slur=exp.slur if exp is not None else None,
        act_rhythm=act.rhythm if act is not None else None,
        act_pitch=act.pitch if act is not None else None,
        act_lift=act.lift if act is not None else None,
        act_articulation=act.articulation if act is not None else None,
        act_slur=act.slur if act is not None else None,
    )


def _alignment_events(
    expected: list[EncodedSymbol],
    actual: list[EncodedSymbol],
    staff: str,
) -> list[TokenEvent]:
    matcher = difflib.SequenceMatcher(None, expected, actual, autojunk=False)
    events: list[TokenEvent] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                events.append(_make_event(staff, "match", expected[i1 + k], actual[j1 + k]))
        elif tag == "delete":
            for k in range(i2 - i1):
                events.append(_make_event(staff, "delete", expected[i1 + k], None))
        elif tag == "insert":
            for k in range(j2 - j1):
                events.append(_make_event(staff, "insert", None, actual[j1 + k]))
        elif tag == "replace":
            n_exp = i2 - i1
            n_act = j2 - j1
            n_sub = min(n_exp, n_act)
            for k in range(n_sub):
                events.append(_make_event(staff, "substitute", expected[i1 + k], actual[j1 + k]))
            for k in range(n_sub, n_exp):
                events.append(_make_event(staff, "delete", expected[i1 + k], None))
            for k in range(n_sub, n_act):
                events.append(_make_event(staff, "insert", None, actual[j1 + k]))
    return events


# ---------------------------------------------------------------------------
# musicdiff-based scoring
# ---------------------------------------------------------------------------


_musicdiff_registered = False


def _musicdiff_register_once() -> None:
    """Register converter21 and apply musicdiff memoizer performance patch (idempotent)."""
    global _musicdiff_registered  # noqa: PLW0603
    if _musicdiff_registered:
        return
    from types import SimpleNamespace  # noqa: PLC0415

    import converter21  # noqa: PLC0415
    import musicdiff.comparison as _md_cmp  # noqa: PLC0415

    converter21.register()

    # Every memoizer cache hit calls copy.deepcopy on the (ops_list, edit_distance) result,
    # recursively cloning potentially large op lists on each hit. Replace with a shallow copy
    # since ops are never mutated after creation. Technique from transcoda/evaluation/omr_ned.py.
    current_deepcopy = _md_cmp.copy.deepcopy  # type: ignore[attr-defined]
    if not getattr(current_deepcopy, "_homr_fast_memo_copy", False):
        _orig = current_deepcopy

        def _fast_deepcopy(value: object, memo: object = None) -> object:
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], list):
                return (list(value[0]), value[1])
            return _orig(value, memo)

        _fast_deepcopy._homr_fast_memo_copy = True  # type: ignore[attr-defined]
        _md_cmp.copy = SimpleNamespace(  # type: ignore[attr-defined,assignment]
            copy=_md_cmp.copy.copy,  # type: ignore[attr-defined]
            deepcopy=_fast_deepcopy,
        )
    _musicdiff_registered = True


def _split_kern_documents(kern_text: str) -> list[str]:
    """Split kern text at each exordium (`**kern ...`) line into separate documents.

    SMB references concatenate one document per system.
    """
    docs: list[list[str]] = [[]]
    for line in kern_text.splitlines():
        is_exordium = bool(line.strip()) and all(t.startswith("**") for t in line.split("\t"))
        if is_exordium and any(prev.strip() for prev in docs[-1]):
            docs.append([])
        docs[-1].append(line)
    return ["\n".join(doc) for doc in docs]


def _parse_kern_documents(kern_text: str) -> "m21.stream.Score":
    """Parse kern into one music21 Score, appending each further document's measures.

    converter21 reads concatenated documents as an Opus and musicdiff would only see the
    first one. Parts are matched by index; repeated clef, key and time signatures at the
    start of a document are dropped, like the native parser does.
    """
    import music21 as m21  # noqa: PLC0415

    scores: list[m21.stream.Score] = []
    for doc in _split_kern_documents(kern_text):
        with contextlib.redirect_stderr(io.StringIO()):
            parsed = m21.converter.parse(doc, format="humdrum")
        if isinstance(parsed, m21.stream.Opus):
            scores.extend(parsed.scores)
        elif isinstance(parsed, m21.stream.Score):
            scores.append(parsed)
    if not scores:
        return m21.stream.Score()
    merged = scores[0]
    for score in scores[1:]:
        _append_score(merged, score)
    return merged


def _append_score(target: "m21.stream.Score", source: "m21.stream.Score") -> None:
    import music21 as m21  # noqa: PLC0415

    attribute_classes = (m21.clef.Clef, m21.key.KeySignature, m21.meter.TimeSignature)
    for t_part, s_part in zip(target.parts, source.parts, strict=False):
        t_measures = t_part.getElementsByClass(m21.stream.Measure)
        last = t_measures.last()
        number = (last.number if last is not None else 0) or len(t_measures)
        for i, measure in enumerate(list(s_part.getElementsByClass(m21.stream.Measure))):
            if i == 0:
                for el in list(measure.recurse().getElementsByClass(attribute_classes)):
                    if el.offset != 0:
                        continue
                    active = t_part.recurse().getElementsByClass(type(el)).last()
                    if active is not None and _same_attribute(active, el):
                        el.activeSite.remove(el)
            number += 1
            measure.number = number
            t_part.append(measure)
        for spanner in s_part.getElementsByClass(m21.spanner.Spanner):
            t_part.insert(0, spanner)
    for spanner in source.getElementsByClass(m21.spanner.Spanner):
        target.insert(0, spanner)


def _same_attribute(a: object, b: object) -> bool:
    import music21 as m21  # noqa: PLC0415

    if isinstance(a, m21.clef.Clef) and isinstance(b, m21.clef.Clef):
        return (a.sign, a.line, a.octaveChange) == (b.sign, b.line, b.octaveChange)
    if isinstance(a, m21.key.KeySignature) and isinstance(b, m21.key.KeySignature):
        return a.sharps == b.sharps
    if isinstance(a, m21.meter.TimeSignature) and isinstance(b, m21.meter.TimeSignature):
        return (a.ratioString, a.symbol) == (b.ratioString, b.symbol)
    return False


def _musicdiff_parse_scores(
    kern_text: str,
    raw_output: str,
    ignore_unreliable_articulation: bool = False,
    ignore_dynamic: bool = False,
) -> tuple:
    """Parse kern ground truth and tool output into music21 Score objects.

    For kern predictions, acceptSyntaxErrors=True lets converter21 repair malformed
    measure durations (e.g. notes that don't fill a bar) rather than failing outright.
    Each repaired error is counted as an additional edit-distance unit via
    AnnScore.num_syntax_errors_fixed, so they are penalised without completely
    breaking the alignment.

    ignore_unreliable_articulation: see "Known ground-truth reliability exceptions" above.
    """
    import music21 as m21  # noqa: PLC0415

    if _is_xml(kern_text):
        with contextlib.redirect_stderr(io.StringIO()):
            gt_raw = m21.converter.parse(kern_text, format="musicxml")
        if isinstance(gt_raw, m21.stream.Opus):
            gt_raw = gt_raw.scores[0] if gt_raw.scores else m21.stream.Score()
        gt_score: m21.stream.Score = (
            gt_raw if isinstance(gt_raw, m21.stream.Score) else m21.stream.Score()
        )
    else:
        gt_score = _parse_kern_documents(kern_text)

    if _is_xml(raw_output):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".musicxml", delete=False, encoding="utf-8"
        ) as f:
            f.write(raw_output)
            pred_path = f.name
        try:
            pred_raw = m21.converter.parse(pred_path, forceSource=True)
        finally:
            os.remove(pred_path)
    else:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".krn", delete=False, encoding="utf-8"
        ) as f:
            f.write(raw_output)
            pred_path = f.name
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                pred_raw = m21.converter.parse(pred_path, forceSource=True, acceptSyntaxErrors=True)
        finally:
            os.remove(pred_path)

    if isinstance(pred_raw, m21.stream.Opus):
        pred_raw = pred_raw.scores[0] if pred_raw.scores else m21.stream.Score()
    pred_score: m21.stream.Score = (
        pred_raw if isinstance(pred_raw, m21.stream.Score) else m21.stream.Score()
    )
    if ignore_unreliable_articulation:
        _strip_articulation_from_score(gt_score)
        _strip_articulation_from_score(pred_score)
    if ignore_dynamic:
        _strip_dynamic_from_score(gt_score)
        _strip_dynamic_from_score(pred_score)
    return gt_score, pred_score


def _musicdiff_ned_for_sample(
    kern_text: str,
    raw_output: str,
    ignore_unreliable_articulation: bool = False,
    ignore_dynamic: bool = False,
) -> NedResult:
    """Compute OMR-NED using musicdiff's full structural comparison (DetailLevel.Default).

    Component NEDs (rhythm, pitch, lift, articulation, slur) are not available in this
    mode and are returned as NaN. The overall NED uses musicdiff's own formula:
    (OMR-ED + syntax_fixes) / (numsyms_gt + numsyms_pred).

    Call _musicdiff_register_once() before entering a batch loop.
    ignore_unreliable_articulation: see "Known ground-truth reliability exceptions" above.
    """
    from musicdiff.annotation import AnnScore  # noqa: PLC0415
    from musicdiff.comparison import Comparison  # noqa: PLC0415

    gt_score, pred_score = _musicdiff_parse_scores(
        kern_text, raw_output, ignore_unreliable_articulation, ignore_dynamic
    )

    ann_gt: AnnScore = AnnScore(gt_score)
    ann_pred: AnnScore = AnnScore(pred_score)

    gt_numsyms = ann_gt.notation_size()
    pred_numsyms = ann_pred.notation_size()
    syntax_fixes: int = ann_pred.num_syntax_errors_fixed

    _, omr_ed = Comparison.annotated_scores_diff(ann_pred, ann_gt)
    total_ed = omr_ed + syntax_fixes
    total_syms = gt_numsyms + pred_numsyms
    omr_ned = total_ed / total_syms if total_syms > 0 else 0.0

    nan = float("nan")
    return NedResult(
        ned=omr_ned,
        distance=total_ed,
        kern_len=gt_numsyms,
        xml_len=pred_numsyms,
        rhythm_ned=nan,
        pitch_ned=nan,
        lift_ned=nan,
        articulation_ned=nan,
        slur_ned=nan,
    )


def _musicdiff_detailed_ned_for_sample(
    kern_text: str,
    raw_output: str,
    ignore_unreliable_articulation: bool = False,
    ignore_dynamic: bool = False,
) -> NedResult:
    """Compute OMR-NED with per-component breakdown using multiple musicdiff DetailLevel runs.

    Runs 5 separate comparisons to isolate component costs:
      rhythm_ned       - notes/rests only (DetailLevel.NotesAndRests); covers pitch, duration,
                         and accidental errors without any decorations
      pitch_ned        - NaN (pitch cannot be cleanly separated from rhythm within a note)
      lift_ned         - beams/flags NED, isolated from note errors
                         = (cost(NotesAndRests|Beams) - cost(NotesAndRests)) / beam_symbols
      articulation_ned - articulations NED, isolated from note errors
                         = (cost(NotesAndRests|Articulations) - cost(NotesAndRests)) / artic_symbols
      slur_ned         - slurs NED (DetailLevel.Slurs; independent of NotesAndRests)

    Slower than the plain 'musicdiff' mode due to the additional comparisons.
    Call _musicdiff_register_once() before entering a batch loop.
    ignore_unreliable_articulation: see "Known ground-truth reliability exceptions" above -
    when set, articulation_ned above is computed from scores with no articulations left on
    either side, so it will read as 0 (or NaN if artic_syms ends up 0), not a real measurement.
    """
    from musicdiff.annotation import AnnScore  # noqa: PLC0415
    from musicdiff.comparison import Comparison  # noqa: PLC0415
    from musicdiff.detaillevel import DetailLevel  # noqa: PLC0415

    gt_score, pred_score = _musicdiff_parse_scores(
        kern_text, raw_output, ignore_unreliable_articulation, ignore_dynamic
    )

    def _compare(dl: int) -> tuple[int, int, int, int]:
        """Return (ed, syntax_fixes, gt_size, pred_size) for one DetailLevel."""
        ann_gt = AnnScore(gt_score, detail=dl)
        ann_pred = AnnScore(pred_score, detail=dl)
        _, ed = Comparison.annotated_scores_diff(ann_pred, ann_gt)
        return (
            ed,
            ann_pred.num_syntax_errors_fixed,
            ann_gt.notation_size(),
            ann_pred.notation_size(),
        )  # noqa: E501

    ed_full, syntax_fixes, gt_full, pred_full = _compare(DetailLevel.Default)
    total_syms = gt_full + pred_full
    ned = (ed_full + syntax_fixes) / total_syms if total_syms > 0 else 0.0

    ed_notes, _, gt_notes, pred_notes = _compare(DetailLevel.NotesAndRests)
    notes_syms = gt_notes + pred_notes
    rhythm_ned = ed_notes / notes_syms if notes_syms > 0 else 0.0

    ed_beams, _, gt_beams, pred_beams = _compare(DetailLevel.NotesAndRests | DetailLevel.Beams)
    beam_cost = ed_beams - ed_notes
    beam_syms = (gt_beams + pred_beams) - (gt_notes + pred_notes)
    lift_ned = beam_cost / beam_syms if beam_syms > 0 else 0.0

    ed_artic, _, gt_artic, pred_artic = _compare(
        DetailLevel.NotesAndRests | DetailLevel.Articulations
    )
    artic_cost = ed_artic - ed_notes
    artic_syms = (gt_artic + pred_artic) - (gt_notes + pred_notes)
    articulation_ned = artic_cost / artic_syms if artic_syms > 0 else 0.0

    ed_slurs, _, gt_slurs, pred_slurs = _compare(DetailLevel.Slurs)
    slur_syms = gt_slurs + pred_slurs
    slur_ned = ed_slurs / slur_syms if slur_syms > 0 else 0.0

    return NedResult(
        ned=ned,
        distance=ed_full + syntax_fixes,
        kern_len=gt_full,
        xml_len=pred_full,
        rhythm_ned=rhythm_ned,
        pitch_ned=float("nan"),
        lift_ned=lift_ned,
        articulation_ned=articulation_ned,
        slur_ned=slur_ned,
    )


def score_sample(
    kern_text: str,
    raw_output: str,
    config: ScoreConfig,
) -> tuple[NedResult, list[TokenEvent]]:
    """Score a single sample according to config, returning (NedResult, token_events)."""
    if config.xml_parser == "musicdiff":
        _musicdiff_register_once()
        return (
            _musicdiff_ned_for_sample(
                kern_text, raw_output, config.ignore_unreliable_articulation, config.ignore_dynamic
            ),
            [],
        )
    elif config.xml_parser == "musicdiff_detailed":
        _musicdiff_register_once()
        return (
            _musicdiff_detailed_ned_for_sample(
                kern_text, raw_output, config.ignore_unreliable_articulation, config.ignore_dynamic
            ),
            [],
        )
    else:
        kern_parts, xml_parts = _parse_output(kern_text, raw_output, config)
        return _ned_from_parts(kern_parts, xml_parts), _events_for_parts(kern_parts, xml_parts)
