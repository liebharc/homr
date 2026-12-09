"""
A part gets two staves as soon as one system has a lower staff. Where a system
has a single staff (a lead sheet whose last systems add a piano part), the lower
staff is hidden on that system instead of printed empty.
"""

import copy
import xml.etree.ElementTree as ET


def hide_unused_lower_staff(part: ET.Element) -> None:
    """For a written part with two staves."""
    _clef_for_every_staff(part)
    _hide_unused_lower_staff(part)


def _systems(part: ET.Element) -> list[list[ET.Element]]:
    """The measures of a part, grouped by the system they are printed on."""
    systems: list[list[ET.Element]] = []
    for measure in part.findall("measure"):
        if not systems or measure.find("print[@new-system='yes']") is not None:
            systems.append([])
        systems[-1].append(measure)
    return systems


def _uses_lower_staff(system: list[ET.Element]) -> bool:
    """Whether the system has anything but measure rests on the lower staff."""
    return any(
        note.findtext("staff") == "2" and note.find("rest[@measure='yes']") is None
        for measure in system
        for note in measure.findall("note")
    )


def _hide_unused_lower_staff(part: ET.Element) -> None:
    """
    A part with a lower staff has it on every system. Where the image has a
    single staff (a lead sheet whose last systems add a piano part), the lower
    staff is hidden on that system instead of printed empty.
    """
    shown = True
    for system in _systems(part):
        show = _uses_lower_staff(system)
        if show == shown:
            continue
        shown = show
        details = ET.Element(
            "staff-details", {"number": "2", "print-object": "yes" if show else "no"}
        )
        attributes = ET.Element("attributes")
        attributes.append(details)
        measure = system[0]
        first_note = next(
            (i for i, child in enumerate(measure) if child.tag in ("note", "backup", "forward")),
            len(measure),
        )
        measure.insert(first_note, attributes)


def _clef_for_every_staff(part: ET.Element) -> None:
    """The lower staff's first clef is also set at the start, where the upper's is."""
    first = part.find("measure")
    if first is None or first.find("attributes/clef[@number='2']") is not None:
        return
    lower = part.find("measure/attributes/clef[@number='2']")
    upper_attributes = next(
        (a for a in first.findall("attributes") if a.find("clef[@number='1']") is not None), None
    )
    if lower is None or upper_attributes is None:
        return
    upper = upper_attributes.find("clef[@number='1']")
    if upper is None:
        return
    upper_attributes.insert(list(upper_attributes).index(upper) + 1, copy.deepcopy(lower))
