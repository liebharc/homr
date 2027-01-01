"""
This code is based on relieur: https://github.com/papoteur-mga/relieur/tree/master
which is licensed under Apache-2.0.
We thank Papoteur (https://github.com/papoteur-mga) and contributors for their work!
"""

import copy
import os
import xml.etree.ElementTree as ET
from glob import glob
from pathlib import Path

from homr.simple_logging import eprint


def get_children_of_type(element, tag_):
    return element.findall(tag_)


def clef_attributes(clef) -> dict[str]:  # type ignore
    # take an ElementTree <clef> element
    attributes = {}
    for a in get_children_of_type(clef, "sign"):
        attributes["Sign"] = a.text
    for a in get_children_of_type(clef, "sign"):
        attributes["Line"] = a.text
    for a in get_children_of_type(clef, "clef-octave-change"):
        attributes["ClefOctaveChange"] = a.text
    return attributes


def time_attributes(time) -> dict[str]:  # type ignore
    # take an ElementTree <time> element
    attributes = {}
    for a in get_children_of_type(time, "beats"):
        attributes["Beats"] = a.text
    for a in get_children_of_type(time, "beat-type"):
        attributes["BeatType"] = a.text
    for a in get_children_of_type(time, "interchangeable"):
        attributes["Interchangeable"] = a.text
    for a in get_children_of_type(time, "senza-misura"):
        attributes["SenzaMisura"] = a.text
    return attributes


def key_attributes(key) -> dict[str]:  # type ignore
    # take an ElementTree <key> element
    attributes = {}
    for a in get_children_of_type(key, "fifths"):
        attributes["Fifths"] = a.text
    for a in get_children_of_type(key, "key-alter"):
        attributes["KeyAlter"] = a.text
    for a in get_children_of_type(key, "mode"):
        attributes["Mode"] = a.text
    return attributes


def update_attributes_in_force(part_attributes: dict, measure) -> None:  # type: ignore
    for attrib in get_children_of_type(measure, "attributes"):
        for div in get_children_of_type(attrib, "divisions"):
            part_attributes["Divisions"] = div.text
        for key in get_children_of_type(attrib, "key"):
            part_attributes["Key"] = key_attributes(key)
        for xtime in get_children_of_type(attrib, "time"):
            part_attributes["Time"] = time_attributes(xtime)
        for clef in get_children_of_type(attrib, "clef"):
            part_attributes["Clef"] = clef_attributes(clef)


def measure_duration(measure, divisions: int, time: dict) -> int:  # type: ignore
    position = longest = 0
    for element in measure:
        duration = int(element.findtext("duration") or 0)
        if element.tag == "backup":
            position -= duration
        elif element.tag == "forward" or (element.tag == "note" and element.find("chord") is None):
            position += duration
        longest = max(longest, position)
    # An empty measure lasts as long as the time signature says
    return longest or divisions * 4 * int(time.get("Beats", 4)) // int(time.get("BeatType", 4))


def append_measure_rests(part, reference, part_attributes: dict, header=None) -> None:  # type: ignore
    """
    Appends a measure rest to part for every measure in reference, which is used where
    a page has no staff for the part. header is the first measure of a part which starts
    on a later page, its staves and clefs are needed before that page.
    """
    reference_attributes: dict = {}
    for position, measure in enumerate(reference):
        update_attributes_in_force(reference_attributes, measure)
        divisions = reference_attributes["Divisions"]
        padding = ET.Element("measure", number=str(len(part.findall("measure")) + 1))
        attributes = ET.Element("attributes")
        # Divisions differ between parts and pages, the rest is counted like the reference
        if part_attributes.get("Divisions") != divisions:
            ET.SubElement(attributes, "divisions").text = divisions
        for tag, name, values in (
            ("key", "Key", key_attributes),
            ("time", "Time", time_attributes),
        ):
            element = measure.find(f"attributes/{tag}")
            if element is not None and part_attributes.get(name) != values(element):
                attributes.append(element)
        if header is not None and position == 0:
            for tag in ("staves", "part-symbol", "clef"):
                attributes.extend(header.findall(f"attributes/{tag}"))
        if len(attributes):
            padding.append(attributes)
        update_attributes_in_force(part_attributes, padding)

        duration = str(
            measure_duration(measure, int(divisions), reference_attributes.get("Time", {}))
        )
        two_staves = any(e.text == "2" for e in part.iterfind("measure/attributes/staves")) or (
            header is not None and header.findtext("attributes/staves") == "2"
        )
        for staff in ("1", "2") if two_staves else ("1",):
            if staff == "2":
                ET.SubElement(ET.SubElement(padding, "backup"), "duration").text = duration
            note = ET.SubElement(padding, "note")
            ET.SubElement(note, "rest", measure="yes")
            ET.SubElement(note, "duration").text = duration
            ET.SubElement(note, "voice").text = "1" if staff == "1" else "5"
            ET.SubElement(note, "staff").text = staff
        part.append(padding)


def process_concat(
    concat: list[str],
    debug=False,
) -> tuple:
    sorted_list = get_file_list(concat, debug=debug)
    eprint(sorted_list)
    if not sorted_list:
        return None, 0, 0
    # Main file is the first of the list
    main_file = sorted_list[0]
    eprint(f"Starting with {main_file}")
    m = ET.parse(main_file).getroot()  # noqa: S314
    # look for the last key and last divisions
    last_parts_attributes = []
    part1 = None  # Initialize part1 to avoid UnboundLocalError
    for part1 in get_children_of_type(m, "part"):
        part_attributes: dict = {}
        for measure in get_children_of_type(part1, "measure"):
            update_attributes_in_force(part_attributes, measure)
        last_parts_attributes.append(part_attributes)
    for f in sorted_list[1:]:
        # new file to add
        if debug:
            eprint(f"Processing {f}")
        b = ET.parse(f).getroot()  # noqa: S314
        new_parts = get_children_of_type(b, "part")
        # Joining removes attributes from the page's measures, rests need them all
        reference = copy.deepcopy(new_parts[0])
        # Parts which start on this page rest on the earlier ones
        for index in range(len(get_children_of_type(m, "part")), len(new_parts)):
            part_id = new_parts[index].get("id")
            m.find("part-list").append(b.find(f"part-list/score-part[@id='{part_id}']"))
            part = ET.SubElement(m, "part", id=part_id)
            last_parts_attributes.append({})
            append_measure_rests(
                part,
                get_children_of_type(m, "part")[0],
                last_parts_attributes[index],
                header=new_parts[index].find("measure"),
            )
        ip = 0
        for part1 in get_children_of_type(m, "part"):
            # each part from the main score
            current_len = len(get_children_of_type(part1, "measure"))
            if debug:
                eprint(f"Main part has {current_len} measures")
            ib = 0
            for part in get_children_of_type(b, "part"):
                if ib == ip:
                    # we add the part of the new file having the same order
                    # as the part from the main score, else we pass
                    for measure in get_children_of_type(part, "measure"):
                        new_number = str(int(measure.get("number")) + current_len)
                        if int(measure.get("number")) == 1:
                            in_force = last_parts_attributes[ib]
                            for attrib in get_children_of_type(measure, "attributes"):
                                for div in get_children_of_type(attrib, "divisions"):
                                    if in_force.get("Divisions") == div.text:
                                        attrib.remove(div)
                                        if debug:
                                            eprint(
                                                f"Remove division at measure {new_number}, part {ib + 1}"  # noqa: E501
                                            )
                                for key in get_children_of_type(attrib, "key"):
                                    if in_force.get("Key") == key_attributes(key):
                                        if debug:
                                            eprint(
                                                f"Remove key at measure {new_number} part {ib + 1}"
                                            )
                                        attrib.remove(key)
                                for xtime in get_children_of_type(attrib, "time"):
                                    if in_force.get("Time") == time_attributes(xtime):
                                        attrib.remove(xtime)
                                        if debug:
                                            eprint(
                                                f"Remove time at measure {new_number} part {ib + 1}"
                                            )
                                for clef in get_children_of_type(attrib, "clef"):
                                    if in_force.get("Clef") == clef_attributes(clef):
                                        attrib.remove(clef)
                                        if debug:
                                            eprint(
                                                f"Remove clef at measure {new_number} part {ib + 1}"
                                            )
                        measure.set("number", new_number)
                        part1.append(measure)
                        # Track what is in force after this measure, so the next file is
                        # compared with the previous page and not with the first one.
                        update_attributes_in_force(last_parts_attributes[ib], measure)
                        if debug:
                            eprint(f"Added measure {new_number}, part {ib + 1}")
                    current_len = len(get_children_of_type(part1, "measure"))
                ib += 1
            if ip >= len(new_parts):
                append_measure_rests(part1, reference, last_parts_attributes[ip])
            ip += 1
    return (
        m,
        len(sorted_list),
        len(get_children_of_type(part1, "measure")) if part1 is not None else 0,
    )


def get_file_list(
    concat: tuple[str],
    debug=False,
) -> list[str]:
    # get the list of files
    sorted_list = []

    for pattern in concat:
        if not Path(pattern).suffix:
            pattern += "*.musicxml"  # noqa: PLW2901

        matched_files = list(glob(pattern))

        if len(matched_files) == 0 and debug:
            eprint(f"No file found for {pattern}")

        for fichier in matched_files:
            if not os.path.exists(fichier):
                if debug:
                    eprint(f"The file {fichier} does not exist.")
                return None
            if os.path.isdir(fichier):
                if debug:
                    eprint(f"{fichier} is a directory.")
                return None

            sorted_list.append(fichier)
    if len(sorted_list) == 0:
        eprint(f"No files found for {concat}")
        return None
    return sorted_list
