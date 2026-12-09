"""
Moves the position of a note onto its note head.

The position of a note comes from the transformer's center of attention, which points
roughly at the note: on scans it sits a little left of the note head, and now and then a
few staff spaces off. The segmentation found the note heads themselves. So where a note
can be matched to a note head, the center of that head is used instead: the attention
decides which head belongs to which note, the head decides where the note is.
"""

from homr.transformer.vocabulary import EncodedSymbol

Point = tuple[float, float]

# Note heads closer together than this, in unit sizes, belong to one column: the heads of
# a chord, which are shifted sideways for a second.
COLUMN_WIDTH = 0.7
# A note is moved onto a note head at most this far away, in unit sizes, unless the order
# of the notes leaves no other choice (see snap_to_note_heads).
MAX_DISTANCE = 2.0
# Cost of leaving a note or a note head unmatched, in unit sizes.
SKIP_COST = 1.0

_STEPS = "CDEFGAB"


def _pitch_height(pitch: str) -> int:
    """
    Diatonic height of a pitch such as "C4". Only the order matters: a higher pitch sits
    higher on the staff, whatever the clef.
    """
    if len(pitch) < 2 or pitch[0] not in _STEPS or not pitch[1:].isdigit():  # noqa: PLR2004
        return 0
    return int(pitch[1:]) * len(_STEPS) + _STEPS.index(pitch[0])


def _note_columns(symbols: list[EncodedSymbol], points: list[Point | None]) -> list[list[int]]:
    """
    Indices of the notes which sound together, left to right. A "chord" symbol joins the
    next symbol to the current column. Rests and notes without a position are left out.
    """
    columns: list[list[int]] = []
    in_chord = False
    for index, symbol in enumerate(symbols):
        if symbol.rhythm == "chord":
            in_chord = True
            continue
        if in_chord and columns:
            columns[-1].append(index)
        else:
            columns.append([index])
        in_chord = False
    notes = [
        [i for i in column if symbols[i].rhythm.startswith("note") and points[i] is not None]
        for column in columns
    ]
    return [column for column in notes if column]


def _head_columns(heads: list[Point], unit_size: float) -> list[list[Point]]:
    columns: list[list[Point]] = []
    for head in sorted(heads):
        if columns and head[0] - columns[-1][-1][0] <= COLUMN_WIDTH * unit_size:
            columns[-1].append(head)
        else:
            columns.append([head])
    return columns


def _align(xs: list[float], targets: list[float], unit_size: float) -> list[tuple[int, int]]:
    """
    Order preserving matching of xs onto targets by position, minimizing the distance in
    unit sizes plus SKIP_COST for every unmatched entry on either side.
    """
    rows, cols = len(xs), len(targets)
    cost = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    move = [[0] * (cols + 1) for _ in range(rows + 1)]  # 0 match, 1 skip x, 2 skip target
    for i in range(1, rows + 1):
        cost[i][0], move[i][0] = i * SKIP_COST, 1
    for j in range(1, cols + 1):
        cost[0][j], move[0][j] = j * SKIP_COST, 2
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            options = (
                cost[i - 1][j - 1] + abs(xs[i - 1] - targets[j - 1]) / unit_size,
                cost[i - 1][j] + SKIP_COST,
                cost[i][j - 1] + SKIP_COST,
            )
            best = min(range(3), key=lambda k: options[k])
            cost[i][j], move[i][j] = options[best], best
    pairs = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if move[i][j] == 0 and i > 0 and j > 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif move[i][j] == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _crowds(xs: list[float], unit_size: float) -> list[list[int]]:
    """
    Runs of note columns, one after the other, which the attention puts closer together
    than COLUMN_WIDTH. Two columns can't share a position, so there the attention lost
    track of at least one of them, and it can't say which.
    """
    runs: list[list[int]] = []
    for i in range(len(xs)):
        if runs and abs(xs[i] - xs[i - 1]) < COLUMN_WIDTH * unit_size:
            runs[-1].append(i)
        else:
            runs.append([i])
    return [run for run in runs if len(run) > 1]


def _order_crowds(matched: dict[int, int], crowds: list[list[int]]) -> None:
    """
    Matches each crowd of note columns (see _crowds) by order: when as many head columns lie
    between the heads of two matched neighbors as note columns between them, they pair up
    left to right. Where a crowd stole a head, the neighbor after it may have been pushed
    onto the next head too, so the neighbors may be up to one column further out.
    """
    crowded = {i for crowd in crowds for i in crowd}
    for crowd in crowds:
        for further_left, further_right in ((0, 0), (0, 1), (1, 0), (1, 1)):
            before, after = crowd[0] - 1 - further_left, crowd[-1] + 1 + further_right
            if {before, after} & crowded or before not in matched or after not in matched:
                continue
            between = range(matched[before] + 1, matched[after])
            if len(between) == after - before - 1:
                matched.update(zip(range(before + 1, after), between, strict=True))
                break


def _is_bar(symbol: EncodedSymbol) -> bool:
    return "barline" in symbol.rhythm or symbol.rhythm.startswith("repeat")


def _order_measures(
    matched: dict[int, int],
    columns: list[list[int]],
    symbols: list[EncodedSymbol],
    points: list[Point | None],
    head_xs: list[float],
) -> None:
    """
    Matches the note columns of each measure by order where as many head columns lie
    between its barlines. The attention can trail the notes by a whole note head over a
    few notes in a row: matched by distance, each takes the head of the note before it.
    """
    bars = [i for i, symbol in enumerate(symbols) if _is_bar(symbol) and points[i] is not None]
    if not bars:
        return  # without a barline, nothing tells the measures apart
    edges = [(-1, float("-inf"))] + [(i, points[i][0]) for i in bars]  # type: ignore[index]
    edges.append((len(symbols), float("inf")))
    for (start, left), (end, right) in zip(edges, edges[1:], strict=False):
        inside = [c for c, column in enumerate(columns) if start < column[0] < end]
        heads = [h for h, x in enumerate(head_xs) if left < x < right]
        if not inside or len(inside) != len(heads):
            continue
        for c in [c for c, h in matched.items() if h in heads and c not in inside]:
            del matched[c]
        matched.update(zip(inside, heads, strict=True))


def _assign(
    members: list[int],
    heads: list[Point],
    symbols: list[EncodedSymbol],
    points: list[Point | None],
) -> dict[int, Point]:
    """
    The note head for each note of one column. With as many heads as notes the order of
    the pitches decides, top to bottom. Otherwise each note takes the free head closest to
    its attention in y, and a note left without one keeps its y but moves to the column.
    """

    def attention_y(i: int) -> float:
        point = points[i]
        return point[1] if point is not None else 0.0

    if len(members) == len(heads):
        by_pitch = sorted(members, key=lambda i: (-_pitch_height(symbols[i].pitch), attention_y(i)))
        return dict(zip(by_pitch, sorted(heads, key=lambda head: head[1]), strict=True))
    pairs = sorted(
        ((abs(head[1] - attention_y(i)), i, head) for i in members for head in heads),
        key=lambda pair: pair[0],
    )
    result: dict[int, Point] = {}
    used: set[Point] = set()
    for _, i, head in pairs:
        if i not in result and head not in used:
            result[i] = head
            used.add(head)
    column_x = sum(head[0] for head in heads) / len(heads)
    for i in members:
        if i not in result:
            result[i] = (column_x, attention_y(i))
    return result


def snap_to_note_heads(
    symbols: list[EncodedSymbol],
    points: list[Point | None],
    heads: list[Point],
    unit_size: float,
) -> list[Point | None]:
    """
    The positions of the symbols of one staff, with every note that can be matched to a
    note head moved onto that head. points and heads are in the same coordinates.

    A note is matched when its column is at most MAX_DISTANCE from its head column, or when
    the order of the notes leaves no other choice, however far the attention strayed: when
    as many head columns lie between the heads of two matched neighbors as note columns
    between them. That is checked for a single note column, and for a crowd of them, whose
    own matches can't be trusted (see _order_crowds). Everything else keeps its position,
    rests always do.
    """
    columns = _note_columns(symbols, points)
    head_columns = _head_columns(heads, unit_size)
    if not columns or not head_columns:
        return list(points)

    def column_x(column: list[int]) -> float:
        xs = sorted(point[0] for i in column if (point := points[i]) is not None)
        return xs[len(xs) // 2]

    xs = [column_x(column) for column in columns]
    head_xs = [sum(head[0] for head in column) / len(column) for column in head_columns]
    pairs = _align(xs, head_xs, unit_size)
    matched = {i: j for i, j in pairs if abs(xs[i] - head_xs[j]) <= MAX_DISTANCE * unit_size}

    _order_crowds(matched, _crowds(xs, unit_size))
    _order_measures(matched, columns, symbols, points, head_xs)

    anchors = sorted(matched.items())
    for (before, head_before), (after, head_after) in zip(anchors, anchors[1:], strict=False):
        if after - before == 2 and head_after - head_before == 2:  # noqa: PLR2004
            matched[before + 1] = head_before + 1

    snapped = list(points)
    for i, j in matched.items():
        for index, head in _assign(columns[i], head_columns[j], symbols, points).items():
            snapped[index] = head
    return snapped
