# ruff: noqa: S101

"""The drawing of a score and of its round trip through the training labels are the same."""

from validation.label_round_trip import differences, drawn_bars


def _note(pitch: str, duration: int, kind: str, notations: str = "", voice: int = 1) -> str:
    step = '<rest measure="yes"/>' if kind == "bar" else "<rest/>"
    if pitch:
        step = f"<pitch><step>{pitch[0]}</step><octave>{pitch[1]}</octave></pitch>"
    stem = f"<stem>{'up' if voice == 1 else 'down'}</stem>" if pitch else ""
    return f"""<note>{step}<duration>{duration}</duration>
      <voice>{voice}</voice>{f"<type>{kind}</type>" if kind != "bar" else ""}{stem}
      <notations>{notations}</notations></note>"""


def _back(duration: int) -> str:
    return f"<backup><duration>{duration}</duration></backup>"


def _score(*bars: str) -> str:
    """Bars in 3/4, a quarter has the duration 2."""
    attributes = """<attributes><divisions>2</divisions><key><fifths>1</fifths></key>
      <time><beats>3</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef></attributes>"""
    body = "".join(
        f'<measure number="{i}">{attributes if i == 1 else ""}{bar}</measure>'
        for i, bar in enumerate(bars, 1)
    )
    return f"""<score-partwise version="4.0"><part-list><score-part id="P1"><part-name/>
      </score-part></part-list><part id="P1">{body}</part></score-partwise>"""


def _ornaments(*tags: str) -> str:
    notes = [_note("C5", 2, "quarter", f"<ornaments><{tag}/></ornaments>") for tag in tags]
    return "".join(notes)


STACCATO = "<articulations><staccato/></articulations>"
TENUTO = "<articulations><tenuto/></articulations>"
UPPER = _note("E5", 4, "half") + _note("F5", 2, "quarter", STACCATO)


def test_drawing_stays_the_same() -> None:
    """Keeps the check itself working, the single errors have their own tests."""
    second = _note("G4", 2, "quarter", TENUTO, 2) + _note("A4", 4, "half", STACCATO, 2)
    score = _score(
        _ornaments("mordent", "inverted-mordent", "turn"),
        UPPER + _back(6) + second,
        UPPER + _back(6) + _note("", 6, "bar", "", 2),
        _note("", 6, "bar", "<fermata/>"),
    )
    assert any(sum(symbols.values()) for bar in drawn_bars(score) for symbols in bar)
    assert differences(score) == []


def test_a_difference_is_found() -> None:
    """Text such as a fingering isn't compared, a mark without a token is."""
    falloff = _score(_note("C5", 6, "half", "<articulations><spiccato/></articulations>"))
    assert differences(falloff)
