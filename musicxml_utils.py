"""MusicXML utilities for the Streamlit fingering annotator.

Important design point: parsing creates *analysis events*, not new MusicXML
notes.  If a note is still sounding/held at a later attack onset, it appears in
that analysis event with ``is_attack=False`` and the same ``atom_id`` as the
original note.  The output writer still annotates only the original MusicXML
note element.
"""

from __future__ import annotations

import copy
import io
import os
import re
import zipfile
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from fingering_model import EventNote


PITCH_TO_INDEX_14: Dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 6,
    "F": 6,
    "F#": 7,
    "Gb": 7,
    "G": 8,
    "G#": 9,
    "Ab": 9,
    "A": 10,
    "A#": 11,
    "Bb": 11,
    "B": 12,
    "Cb": 12,
    "B#": 14,
}
STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SEMITONE_TO_STEP_ALTER = {
    0: ("C", 0),
    1: ("C", 1),
    2: ("D", 0),
    3: ("D", 1),
    4: ("E", 0),
    5: ("F", 0),
    6: ("F", 1),
    7: ("G", 0),
    8: ("G", 1),
    9: ("A", 0),
    10: ("A", 1),
    11: ("B", 0),
}

DURATION_TO_TYPE = {
    "1": "whole",
    "w": "whole",
    "whole": "whole",
    "2": "half",
    "h": "half",
    "half": "half",
    "4": "quarter",
    "q": "quarter",
    "quarter": "quarter",
    "8": "eighth",
    "e": "eighth",
    "eighth": "eighth",
    "16": "16th",
    "s": "16th",
    "sixteenth": "16th",
    "32": "32nd",
    "32nd": "32nd",
}
TYPE_TO_QUARTER_LENGTH = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
}
DEFAULT_DIVISIONS = 8


@dataclass(frozen=True)
class PitchInfo:
    step: str
    alter: int
    octave: int

    @property
    def display(self) -> str:
        acc = ""
        if self.alter == 1:
            acc = "#"
        elif self.alter == 2:
            acc = "##"
        elif self.alter == -1:
            acc = "b"
        elif self.alter == -2:
            acc = "bb"
        elif self.alter != 0:
            acc = f"({self.alter:+d})"
        return f"{self.step}{acc}{self.octave}"

    @property
    def semitone_number(self) -> int:
        return 12 * (self.octave + 1) + STEP_TO_SEMITONE[self.step] + self.alter

    @property
    def index14(self) -> int:
        semitone = self.semitone_number
        octave = semitone // 12 - 1
        pc = semitone % 12
        step, alter = SEMITONE_TO_STEP_ALTER[pc]
        name = step + ("#" if alter == 1 else "")
        return octave * 14 + PITCH_TO_INDEX_14[name]


@dataclass
class NoteAtom:
    """Original pitched MusicXML note.

    NoteAtom is created once for each original XML <note>. Sustained copies
    used during analysis are represented by EventAtom, not by editing the XML.
    """

    atom_id: int
    part_index: int
    part_id: str
    part_name: str
    measure_seq: int
    measure_number: str
    onset: int
    absolute_onset: int
    duration: int
    staff: str
    voice: str
    pitch: PitchInfo
    xml_note: ET.Element
    existing_fingers: List[int]

    @property
    def offset(self) -> int:
        return self.absolute_onset + max(1, self.duration)

    @property
    def absolute_offset(self) -> int:
        return self.offset

    @property
    def label(self) -> str:
        return f"m.{self.measure_number}@{self.onset} staff {self.staff} {self.pitch.display}"


@dataclass
class EventAtom:
    """Analysis-time active note.

    If is_attack is False, this is a held/sustained copy of an original note.
    It informs hand-position analysis only and does not create a new XML note.
    """

    atom: NoteAtom
    event_onset: int
    is_attack: bool

    @property
    def atom_id(self) -> int:
        return self.atom.atom_id

    @property
    def part_index(self) -> int:
        return self.atom.part_index

    @property
    def part_id(self) -> str:
        return self.atom.part_id

    @property
    def part_name(self) -> str:
        return self.atom.part_name

    @property
    def measure_seq(self) -> int:
        return self.atom.measure_seq

    @property
    def measure_number(self) -> str:
        return self.atom.measure_number

    @property
    def onset(self) -> int:
        return self.atom.onset

    @property
    def absolute_onset(self) -> int:
        return self.atom.absolute_onset

    @property
    def duration(self) -> int:
        return self.atom.duration

    @property
    def offset(self) -> int:
        return self.atom.offset

    @property
    def staff(self) -> str:
        return self.atom.staff

    @property
    def voice(self) -> str:
        return self.atom.voice

    @property
    def pitch(self) -> PitchInfo:
        return self.atom.pitch

    @property
    def xml_note(self) -> ET.Element:
        return self.atom.xml_note

    @property
    def existing_fingers(self) -> List[int]:
        return self.atom.existing_fingers

    @property
    def label(self) -> str:
        status = "attack" if self.is_attack else "held"
        return f"{self.atom.label} ({status} at {self.event_onset})"

    def to_event_note(self) -> EventNote:
        return EventNote(
            note_id=self.atom_id,
            pitch14=self.pitch.index14,
            semitone=self.pitch.semitone_number,
            staff=self.staff,
            voice=self.voice,
            label=self.label,
            is_attack=self.is_attack,
            absolute_onset=self.event_onset,
            attack_absolute_onset=self.atom.absolute_onset,
            offset_absolute=self.atom.absolute_offset,
        )


@dataclass
class VerticalEvent:
    event_id: int
    absolute_onset: int
    measure_seq: int
    measure_number: str
    atoms: List[EventAtom]

    @property
    def display(self) -> str:
        labels = " ".join(
            f"{a.pitch.display}{'*' if a.is_attack else '~'}"
            for a in sorted(self.atoms, key=lambda x: (x.pitch.semitone_number, x.staff, x.voice, x.atom_id))
        )
        return f"event {self.event_id + 1}: m.{self.measure_number}@{self.absolute_onset} [{labels}]"

    @property
    def attack_atoms(self) -> List[EventAtom]:
        return [a for a in self.atoms if a.is_attack]

    @property
    def held_atoms(self) -> List[EventAtom]:
        return [a for a in self.atoms if not a.is_attack]

    @property
    def attack_count(self) -> int:
        return len(self.attack_atoms)

    @property
    def held_count(self) -> int:
        return len(self.held_atoms)

    def to_event_notes(self) -> List[EventNote]:
        return [a.to_event_note() for a in self.atoms]


@dataclass
class PartInfo:
    index: int
    part_id: str
    name: str


def local_name(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def get_namespace(root: ET.Element) -> str:
    if root.tag.startswith("{"):
        return root.tag[1:].split("}", 1)[0]
    return ""


def qname(root: ET.Element, name: str) -> str:
    ns = get_namespace(root)
    return f"{{{ns}}}{name}" if ns else name


def child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    for c in list(elem):
        if local_name(c.tag) == name:
            return c
    return None


def children(elem: ET.Element, name: str) -> List[ET.Element]:
    return [c for c in list(elem) if local_name(c.tag) == name]


def child_text(elem: ET.Element, name: str, default: Optional[str] = None) -> Optional[str]:
    c = child(elem, name)
    if c is None or c.text is None:
        return default
    return c.text.strip()


def ensure_child(parent: ET.Element, name: str, root: ET.Element) -> ET.Element:
    c = child(parent, name)
    if c is not None:
        return c
    return ET.SubElement(parent, qname(root, name))


def remove_children_by_local_name(parent: ET.Element, name: str) -> None:
    for c in list(parent):
        if local_name(c.tag) == name:
            parent.remove(c)


def read_musicxml_bytes(uploaded_name: str, uploaded_bytes: bytes) -> Tuple[str, bytes]:
    lower = uploaded_name.lower()
    if lower.endswith(".mxl"):
        with zipfile.ZipFile(io.BytesIO(uploaded_bytes), "r") as zf:
            target_name = None
            try:
                container_xml = zf.read("META-INF/container.xml")
                container_root = ET.fromstring(container_xml)
                for elem in container_root.iter():
                    if local_name(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                        target_name = elem.attrib["full-path"]
                        break
            except Exception:
                target_name = None
            if target_name is None:
                for name in zf.namelist():
                    if name.lower().endswith((".xml", ".musicxml")) and not name.startswith("META-INF/"):
                        target_name = name
                        break
            if target_name is None:
                raise ValueError("No MusicXML file found inside the MXL archive.")
            return os.path.basename(target_name), zf.read(target_name)
    return uploaded_name, uploaded_bytes


def parse_xml_tree(xml_bytes: bytes) -> ET.ElementTree:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.ElementTree(ET.fromstring(xml_bytes, parser=parser))


def tostring_xml(tree: ET.ElementTree, pretty: bool = True) -> bytes:
    out_root = copy.deepcopy(tree.getroot())
    if pretty:
        try:
            ET.indent(out_root, space="  ")  # type: ignore[attr-defined]
        except Exception:
            pass
    return ET.tostring(out_root, encoding="utf-8", xml_declaration=True)


def get_part_infos(root: ET.Element) -> List[PartInfo]:
    part_names: Dict[str, str] = {}
    for score_part in root.iter():
        if local_name(score_part.tag) == "score-part" and score_part.attrib.get("id"):
            pid = score_part.attrib["id"]
            pname = child_text(score_part, "part-name", pid) or pid
            part_names[pid] = pname
    parts: List[PartInfo] = []
    for elem in list(root):
        if local_name(elem.tag) == "part":
            pid = elem.attrib.get("id", f"P{len(parts) + 1}")
            parts.append(PartInfo(len(parts), pid, part_names.get(pid, pid)))
    return parts


def get_part_element(root: ET.Element, part_index: int) -> ET.Element:
    parts = [elem for elem in list(root) if local_name(elem.tag) == "part"]
    if part_index < 0 or part_index >= len(parts):
        raise IndexError("Invalid part index")
    return parts[part_index]


def parse_pitch_from_note(note_elem: ET.Element) -> Optional[PitchInfo]:
    pitch_elem = child(note_elem, "pitch")
    if pitch_elem is None:
        return None
    step = child_text(pitch_elem, "step")
    octave_text = child_text(pitch_elem, "octave")
    if step is None or octave_text is None:
        return None
    alter_text = child_text(pitch_elem, "alter", "0") or "0"
    try:
        alter = int(float(alter_text))
        octave = int(octave_text)
    except ValueError:
        return None
    return PitchInfo(step=step, alter=alter, octave=octave)


def extract_existing_fingerings(note_elem: ET.Element) -> List[int]:
    fingers: List[int] = []
    for elem in note_elem.iter():
        if local_name(elem.tag) == "fingering" and elem.text:
            text = elem.text.strip()
            if re.fullmatch(r"[1-5]", text):
                fingers.append(int(text))
    return fingers


def parse_int_child(elem: ET.Element, name: str, default: int) -> int:
    text = child_text(elem, name)
    if text is None:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default



def note_has_tie(note_elem: ET.Element, tie_type: str) -> bool:
    """Return True when a MusicXML note has a tie/tied marker of the given type.

    MusicXML usually represents playback ties with direct <tie type="start|stop"/>
    children and engraving ties with <notations><tied type="start|stop"/>.  For
    fingering analysis either marker means that consecutive noteheads should be
    treated as one sustained note rather than separate attacks.
    """
    for elem in list(note_elem):
        if local_name(elem.tag) == "tie" and elem.attrib.get("type") == tie_type:
            return True
    notations = child(note_elem, "notations")
    if notations is not None:
        for elem in notations.iter():
            if local_name(elem.tag) == "tied" and elem.attrib.get("type") == tie_type:
                return True
    return False


def tie_chain_key(staff: str, voice: str, pitch: PitchInfo) -> Tuple[str, str, int]:
    """Key used to match tie starts/stops during parsing."""
    return (staff, voice, pitch.semitone_number)

def parse_vertical_events(
    root: ET.Element,
    part_index: int = 0,
    include_held_notes: bool = True,
) -> Tuple[List[VerticalEvent], Dict[int, NoteAtom], PartInfo]:
    """Parse a MusicXML part into vertical events.

    If include_held_notes is true, every event contains not only notes attacked
    at that onset but also notes whose duration is still active at that onset.
    Held notes are EventAtom copies referencing the original NoteAtom.  They are
    used for hand-position analysis but never written as new MusicXML notes.

    Tied noteheads are merged before events are built.  A <tie type="stop"/>
    continuation extends the duration of the original tied NoteAtom instead of
    creating a second attack.  Therefore a tie chain receives one fingering and
    behaves like one sustained note in the DP.
    """

    parts = get_part_infos(root)
    if not parts:
        raise ValueError("No <part> elements found in MusicXML.")
    part_info = parts[part_index]
    part = get_part_element(root, part_index)

    atoms: List[NoteAtom] = []
    atom_by_id: Dict[int, NoteAtom] = {}
    divisions = DEFAULT_DIVISIONS
    beats = 4
    beat_type = 4
    absolute_measure_start = 0
    measure_seq = 0
    atom_id = 0
    # Active tie chains.  A tied continuation extends the first NoteAtom rather
    # than becoming a new attack atom.
    open_ties: Dict[Tuple[str, str, int], NoteAtom] = {}

    for measure in children(part, "measure"):
        measure_number = measure.attrib.get("number", str(measure_seq + 1))
        cursor = 0
        max_seen = 0
        last_non_chord_onset = 0
        last_non_chord_duration = 0

        attrs = child(measure, "attributes")
        if attrs is not None:
            div_text = child_text(attrs, "divisions")
            if div_text:
                try:
                    divisions = int(float(div_text))
                except ValueError:
                    pass
            time_elem = child(attrs, "time")
            if time_elem is not None:
                b = child_text(time_elem, "beats")
                bt = child_text(time_elem, "beat-type")
                try:
                    if b and bt:
                        beats = int(b)
                        beat_type = int(bt)
                except ValueError:
                    pass

        for elem in list(measure):
            lname = local_name(elem.tag)
            if lname == "attributes":
                attrs = elem
                div_text = child_text(attrs, "divisions")
                if div_text:
                    try:
                        divisions = int(float(div_text))
                    except ValueError:
                        pass
                time_elem = child(attrs, "time")
                if time_elem is not None:
                    b = child_text(time_elem, "beats")
                    bt = child_text(time_elem, "beat-type")
                    try:
                        if b and bt:
                            beats = int(b)
                            beat_type = int(bt)
                    except ValueError:
                        pass
            elif lname == "backup":
                dur = parse_int_child(elem, "duration", 0)
                cursor = max(0, cursor - dur)
            elif lname == "forward":
                dur = parse_int_child(elem, "duration", 0)
                cursor += dur
                max_seen = max(max_seen, cursor)
            elif lname == "note":
                dur = parse_int_child(elem, "duration", 0)
                effective_dur = max(1, dur)
                is_chord = child(elem, "chord") is not None
                onset = last_non_chord_onset if is_chord else cursor
                if not is_chord:
                    last_non_chord_onset = onset
                    last_non_chord_duration = effective_dur

                pitch = parse_pitch_from_note(elem)
                is_rest = child(elem, "rest") is not None
                if pitch is not None and not is_rest:
                    staff = child_text(elem, "staff", "1") or "1"
                    voice = child_text(elem, "voice", "1") or "1"
                    abs_onset = absolute_measure_start + onset
                    abs_offset = abs_onset + effective_dur
                    tie_start = note_has_tie(elem, "start")
                    tie_stop = note_has_tie(elem, "stop")
                    chain_key = tie_chain_key(staff, voice, pitch)

                    # If this note is tied from a previous notehead, extend the
                    # original NoteAtom instead of creating a new attack atom.
                    # The output fingering is written only to the first XML note
                    # of the tie chain, which is the normal engraving behavior.
                    continued_atom = open_ties.get(chain_key) if tie_stop else None
                    if continued_atom is not None:
                        continued_atom.duration = max(
                            continued_atom.duration,
                            abs_offset - continued_atom.absolute_onset,
                        )
                        for f in extract_existing_fingerings(elem):
                            if f not in continued_atom.existing_fingers:
                                continued_atom.existing_fingers.append(f)
                        if tie_start:
                            open_ties[chain_key] = continued_atom
                        else:
                            open_ties.pop(chain_key, None)
                    else:
                        atom = NoteAtom(
                            atom_id=atom_id,
                            part_index=part_info.index,
                            part_id=part_info.part_id,
                            part_name=part_info.name,
                            measure_seq=measure_seq,
                            measure_number=measure_number,
                            onset=onset,
                            absolute_onset=abs_onset,
                            duration=effective_dur,
                            staff=staff,
                            voice=voice,
                            pitch=pitch,
                            xml_note=elem,
                            existing_fingers=extract_existing_fingerings(elem),
                        )
                        atoms.append(atom)
                        atom_by_id[atom_id] = atom
                        if tie_start:
                            open_ties[chain_key] = atom
                        atom_id += 1

                if not is_chord:
                    cursor += effective_dur
                    max_seen = max(max_seen, cursor)
                else:
                    max_seen = max(max_seen, onset + last_non_chord_duration)

        nominal_measure_len = int(round(beats * divisions * 4 / max(1, beat_type)))
        measure_len = max(max_seen, nominal_measure_len, 1)
        absolute_measure_start += measure_len
        measure_seq += 1

    attack_onsets = sorted({atom.absolute_onset for atom in atoms})
    if not attack_onsets:
        return [], atom_by_id, part_info

    events: List[VerticalEvent] = []
    for onset in attack_onsets:
        if include_held_notes:
            active_atoms = [atom for atom in atoms if atom.absolute_onset <= onset < atom.offset]
        else:
            active_atoms = [atom for atom in atoms if atom.absolute_onset == onset]
        if not active_atoms:
            continue
        event_atoms = [
            EventAtom(atom=atom, event_onset=onset, is_attack=(atom.absolute_onset == onset))
            for atom in active_atoms
        ]
        event_atoms.sort(
            key=lambda a: (
                a.pitch.semitone_number,
                a.staff,
                a.voice,
                0 if a.is_attack else 1,
                a.atom_id,
            )
        )
        display_atom = next((a for a in event_atoms if a.is_attack), event_atoms[0])
        events.append(
            VerticalEvent(
                event_id=len(events),
                absolute_onset=onset,
                measure_seq=display_atom.measure_seq,
                measure_number=display_atom.measure_number,
                atoms=event_atoms,
            )
        )
    return events, atom_by_id, part_info


# -----------------------------------------------------------------------------
# Fingering insertion.
# -----------------------------------------------------------------------------

def clear_existing_fingerings(root: ET.Element) -> None:
    for note in root.iter():
        if local_name(note.tag) != "note":
            continue
        notations = child(note, "notations")
        if notations is None:
            continue
        technical = child(notations, "technical")
        if technical is None:
            continue
        remove_children_by_local_name(technical, "fingering")


def insert_fingering_into_note(
    root: ET.Element,
    note_elem: ET.Element,
    finger: int,
    hand: Optional[str] = None,
    replace_existing: bool = True,
) -> None:
    notations = ensure_child(note_elem, "notations", root)
    technical = ensure_child(notations, "technical", root)
    if replace_existing:
        remove_children_by_local_name(technical, "fingering")
    fingering = ET.SubElement(technical, qname(root, "fingering"))
    fingering.text = str(finger)
    if hand == "right":
        fingering.set("placement", "above")
    elif hand == "left":
        fingering.set("placement", "below")


def annotate_tree_with_fingerings(
    tree: ET.ElementTree,
    atom_by_id: Dict[int, NoteAtom],
    note_fingers: Dict[int, int],
    note_hands: Optional[Dict[int, str]] = None,
    replace_existing: bool = True,
) -> ET.ElementTree:
    out_tree = copy.deepcopy(tree)
    old_root = tree.getroot()
    new_root = out_tree.getroot()
    old_notes = [elem for elem in old_root.iter() if local_name(elem.tag) == "note"]
    new_notes = [elem for elem in new_root.iter() if local_name(elem.tag) == "note"]
    mapping = {id(old): new for old, new in zip(old_notes, new_notes)}

    if replace_existing:
        clear_existing_fingerings(new_root)

    for atom_id, finger in note_fingers.items():
        atom = atom_by_id.get(atom_id)
        if atom is None:
            continue
        new_note = mapping.get(id(atom.xml_note))
        if new_note is None:
            continue
        hand = note_hands.get(atom_id) if note_hands else None
        insert_fingering_into_note(new_root, new_note, finger, hand=hand, replace_existing=replace_existing)
    return out_tree


# -----------------------------------------------------------------------------
# Compact notation parser and MusicXML builder.
# -----------------------------------------------------------------------------

@dataclass
class SimpleToken:
    pitches: List[PitchInfo]
    duration_type: str
    dots: int
    staff: str
    is_rest: bool = False


def parse_pitch_token(text: str) -> PitchInfo:
    m = re.fullmatch(r"([A-Ga-g])([#b]{0,2})(-?\d+)", text.strip())
    if not m:
        raise ValueError(f"Invalid pitch token: {text}")
    step = m.group(1).upper()
    acc = m.group(2)
    octave = int(m.group(3))
    alter = acc.count("#") - acc.count("b")
    return PitchInfo(step, alter, octave)


def parse_duration_spec(spec: str) -> Tuple[str, int]:
    spec = spec.strip()
    dots = spec.count(".")
    core = spec.replace(".", "")
    duration_type = DURATION_TO_TYPE.get(core)
    if duration_type is None:
        raise ValueError(f"Invalid duration: {spec}")
    return duration_type, dots


def parse_simple_notation(text: str) -> Tuple[str, List[List[SimpleToken]]]:
    title = "Untitled"
    note_lines: List[str] = []
    in_notes = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("title:"):
            title = line.split(":", 1)[1].strip() or title
        elif line.lower().startswith("notes:"):
            in_notes = True
            rest = line.split(":", 1)[1].strip()
            if rest:
                note_lines.append(rest)
        elif in_notes:
            note_lines.append(line)
    body = " ".join(note_lines)
    if not body:
        raise ValueError("No notes found. Use a 'notes:' section.")

    measures: List[List[SimpleToken]] = []
    current: List[SimpleToken] = []
    for raw_tok in body.replace("|", " | ").split():
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok == "|":
            if current:
                measures.append(current)
                current = []
            continue
        current.append(parse_simple_token(tok))
    if current:
        measures.append(current)
    return title, measures


def parse_simple_token(tok: str) -> SimpleToken:
    staff = "1"
    if tok.startswith("RH:"):
        staff = "1"
        tok = tok[3:]
    elif tok.startswith("LH:"):
        staff = "2"
        tok = tok[3:]
    elif tok.startswith("S1:"):
        staff = "1"
        tok = tok[3:]
    elif tok.startswith("S2:"):
        staff = "2"
        tok = tok[3:]

    if "/" not in tok:
        raise ValueError(f"Missing duration in token: {tok}")
    pitch_part, dur_part = tok.rsplit("/", 1)
    duration_type, dots = parse_duration_spec(dur_part)
    if pitch_part.upper() == "R":
        return SimpleToken([], duration_type, dots, staff, is_rest=True)
    if pitch_part.startswith("[") and pitch_part.endswith("]"):
        inner = pitch_part[1:-1]
        pitches = [parse_pitch_token(p.strip()) for p in inner.split(",") if p.strip()]
        if not pitches:
            raise ValueError(f"Empty chord token: {tok}")
        return SimpleToken(pitches, duration_type, dots, staff, is_rest=False)
    return SimpleToken([parse_pitch_token(pitch_part)], duration_type, dots, staff, is_rest=False)


def duration_units(duration_type: str, dots: int) -> int:
    ql = TYPE_TO_QUARTER_LENGTH[duration_type]
    add = ql
    total = ql
    for _ in range(dots):
        add /= 2
        total += add
    return int(round(total * DEFAULT_DIVISIONS))


def build_musicxml_from_simple_notation(text: str) -> bytes:
    title, measures = parse_simple_notation(text)
    score = ET.Element("score-partwise", {"version": "4.0"})
    ET.SubElement(score, "movement-title").text = title
    part_list = ET.SubElement(score, "part-list")
    score_part = ET.SubElement(part_list, "score-part", {"id": "P1"})
    ET.SubElement(score_part, "part-name").text = "Piano"
    part = ET.SubElement(score, "part", {"id": "P1"})

    for mi, tokens in enumerate(measures, start=1):
        measure = ET.SubElement(part, "measure", {"number": str(mi)})
        if mi == 1:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = str(DEFAULT_DIVISIONS)
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time = ET.SubElement(attrs, "time")
            ET.SubElement(time, "beats").text = "4"
            ET.SubElement(time, "beat-type").text = "4"
            ET.SubElement(attrs, "staves").text = "2"
            clef1 = ET.SubElement(attrs, "clef", {"number": "1"})
            ET.SubElement(clef1, "sign").text = "G"
            ET.SubElement(clef1, "line").text = "2"
            clef2 = ET.SubElement(attrs, "clef", {"number": "2"})
            ET.SubElement(clef2, "sign").text = "F"
            ET.SubElement(clef2, "line").text = "4"

        for staff in ("1", "2"):
            staff_tokens = [t for t in tokens if t.staff == staff]
            if staff == "2" and staff_tokens:
                backup = ET.SubElement(measure, "backup")
                ET.SubElement(backup, "duration").text = str(
                    sum(duration_units(t.duration_type, t.dots) for t in tokens if t.staff == "1")
                )
            for token in staff_tokens:
                write_simple_token(measure, token)

    return ET.tostring(score, encoding="utf-8", xml_declaration=True)


def write_simple_token(measure: ET.Element, token: SimpleToken) -> None:
    dur = duration_units(token.duration_type, token.dots)
    if token.is_rest:
        note = ET.SubElement(measure, "note")
        ET.SubElement(note, "rest")
        ET.SubElement(note, "duration").text = str(dur)
        ET.SubElement(note, "voice").text = "1" if token.staff == "1" else "2"
        ET.SubElement(note, "type").text = token.duration_type
        for _ in range(token.dots):
            ET.SubElement(note, "dot")
        ET.SubElement(note, "staff").text = token.staff
        return

    for i, pitch in enumerate(token.pitches):
        note = ET.SubElement(measure, "note")
        if i > 0:
            ET.SubElement(note, "chord")
        pitch_elem = ET.SubElement(note, "pitch")
        ET.SubElement(pitch_elem, "step").text = pitch.step
        if pitch.alter != 0:
            ET.SubElement(pitch_elem, "alter").text = str(pitch.alter)
        ET.SubElement(pitch_elem, "octave").text = str(pitch.octave)
        ET.SubElement(note, "duration").text = str(dur)
        ET.SubElement(note, "voice").text = "1" if token.staff == "1" else "2"
        ET.SubElement(note, "type").text = token.duration_type
        for _ in range(token.dots):
            ET.SubElement(note, "dot")
        ET.SubElement(note, "staff").text = token.staff
