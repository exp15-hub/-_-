from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st
from xml.etree import ElementTree as ET

from fingering_model import FingeringConfig, FingeringModel
from musicxml_utils import (
    NoteAtom,
    VerticalEvent,
    annotate_tree_with_fingerings,
    build_musicxml_from_simple_notation,
    get_part_infos,
    parse_vertical_events,
    parse_xml_tree,
    read_musicxml_bytes,
    tostring_xml,
)


st.set_page_config(
    page_title="Piano Fingering Studio",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --pf-bg: #f7f3ee;
            --pf-card: rgba(255, 255, 255, 0.78);
            --pf-card-solid: #ffffff;
            --pf-ink: #27221f;
            --pf-muted: #74685f;
            --pf-line: rgba(81, 61, 42, 0.14);
            --pf-gold: #c9913d;
            --pf-rose: #c96576;
            --pf-blue: #4d77a7;
            --pf-green: #6b8d62;
            --pf-violet: #7a63a7;
            --pf-shadow: 0 18px 45px rgba(70, 45, 26, 0.10);
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(201,145,61,0.18) 0, transparent 28%),
                radial-gradient(circle at 84% 3%, rgba(122,99,167,0.15) 0, transparent 28%),
                linear-gradient(180deg, #fbf8f4 0%, #f3eee8 100%);
            color: var(--pf-ink);
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(52,42,38,0.96) 0%, rgba(34,30,32,0.96) 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: rgba(255, 250, 244, 0.92) !important;
        }
        [data-testid="stSidebar"] .stSlider p,
        [data-testid="stSidebar"] .stCheckbox p {
            color: rgba(255, 250, 244, 0.84) !important;
        }

        /* Streamlit's built-in top toolbar, including Deploy, floats above the app.
           Keep our hero safely below it instead of hiding platform controls. */
        header[data-testid="stHeader"] {
            background: rgba(251, 248, 244, 0.88);
            backdrop-filter: blur(14px);
            border-bottom: 1px solid rgba(81, 61, 42, 0.08);
            height: 3.65rem;
        }
        [data-testid="stToolbar"] {
            top: 0.55rem;
            right: 0.85rem;
        }

        .block-container {
            padding-top: 4.85rem;
            padding-bottom: 3rem;
            max-width: 1260px;
        }

        h1, h2, h3 {
            letter-spacing: -0.025em;
        }
        h1 { font-size: 2.35rem !important; }
        h2 { font-size: 1.55rem !important; margin-top: 1.3rem !important; }
        h3 { font-size: 1.12rem !important; }

        .pf-hero {
            padding: 1.55rem 1.6rem 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
            border-radius: 28px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.90), rgba(255,255,255,0.62)),
                linear-gradient(135deg, rgba(201,145,61,0.22), rgba(122,99,167,0.12));
            border: 1px solid rgba(255,255,255,0.72);
            box-shadow: var(--pf-shadow);
            position: relative;
            overflow: hidden;
        }
        .pf-hero:after {
            content: "";
            position: absolute;
            right: -70px;
            bottom: -80px;
            width: 240px;
            height: 240px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(201,145,61,0.22), transparent 68%);
        }
        .pf-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: .45rem;
            padding: .32rem .68rem;
            border-radius: 999px;
            font-size: .82rem;
            font-weight: 700;
            color: #744e1d;
            background: rgba(201,145,61,0.16);
            border: 1px solid rgba(201,145,61,0.28);
            margin-bottom: .72rem;
        }
        .pf-hero-title {
            font-size: 2.35rem;
            line-height: 1.05;
            letter-spacing: -0.055em;
            font-weight: 850;
            color: var(--pf-ink);
            margin: 0 0 .55rem 0;
        }
        .pf-hero-copy {
            max-width: 780px;
            color: var(--pf-muted);
            font-size: 1.02rem;
            line-height: 1.65;
            margin: 0;
        }

        .pf-card {
            padding: 1.05rem 1.05rem;
            border-radius: 22px;
            background: var(--pf-card);
            border: 1px solid rgba(255,255,255,0.72);
            box-shadow: 0 12px 34px rgba(70,45,26,0.075);
            backdrop-filter: blur(10px);
            margin-bottom: 1rem;
        }
        .pf-card.compact { padding: .85rem .95rem; }
        .pf-step {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 10px;
            margin-right: .48rem;
            color: white;
            font-weight: 800;
            background: linear-gradient(135deg, var(--pf-gold), var(--pf-rose));
            box-shadow: 0 8px 18px rgba(201,145,61,0.22);
        }
        .pf-section-title {
            display: flex;
            align-items: center;
            font-size: 1.25rem;
            font-weight: 850;
            letter-spacing: -0.03em;
            margin-bottom: .35rem;
            color: var(--pf-ink);
        }
        .pf-section-copy {
            color: var(--pf-muted);
            margin: 0 0 .8rem 0;
            line-height: 1.58;
        }
        .pf-pill-row {
            display: flex;
            gap: .5rem;
            flex-wrap: wrap;
            margin-top: .85rem;
        }
        .pf-pill {
            padding: .38rem .66rem;
            border-radius: 999px;
            background: rgba(77,119,167,0.10);
            color: #345b84;
            border: 1px solid rgba(77,119,167,0.16);
            font-size: .82rem;
            font-weight: 700;
        }
        .pf-pill.gold { background: rgba(201,145,61,0.13); color: #76511f; border-color: rgba(201,145,61,0.20); }
        .pf-pill.green { background: rgba(107,141,98,0.13); color: #47633f; border-color: rgba(107,141,98,0.20); }
        .pf-pill.rose { background: rgba(201,101,118,0.12); color: #884858; border-color: rgba(201,101,118,0.20); }

        .pf-metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .72rem;
            margin: .75rem 0 1.05rem 0;
        }
        .pf-metric {
            padding: .92rem .95rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.70);
            border: 1px solid rgba(255,255,255,0.72);
            box-shadow: 0 10px 26px rgba(70,45,26,0.055);
        }
        .pf-metric-label {
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .06em;
            color: var(--pf-muted);
            font-weight: 800;
        }
        .pf-metric-value {
            margin-top: .28rem;
            font-size: 1.32rem;
            font-weight: 850;
            color: var(--pf-ink);
        }

        div.stButton > button:first-child,
        div.stDownloadButton > button:first-child {
            border-radius: 14px;
            border: 1px solid rgba(201,145,61,0.28);
            background: linear-gradient(135deg, #fffaf2 0%, #f6ead8 100%);
            color: #51371d;
            font-weight: 800;
            box-shadow: 0 8px 20px rgba(80,45,18,0.08);
        }
        div.stButton > button[kind="primary"] {
            color: white !important;
            border: 0 !important;
            background: linear-gradient(135deg, #c9913d 0%, #c96576 100%) !important;
            box-shadow: 0 12px 28px rgba(201,101,118,0.22) !important;
        }
        div.stButton > button:first-child:hover,
        div.stDownloadButton > button:first-child:hover {
            transform: translateY(-1px);
            border-color: rgba(201,145,61,0.52);
        }

        [data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid var(--pf-line);
            box-shadow: 0 12px 34px rgba(70,45,26,0.06);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: .45rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: .45rem .85rem;
            background: rgba(255,255,255,0.55);
            border: 1px solid rgba(255,255,255,0.68);
            font-weight: 750;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(201,145,61,0.16) !important;
            color: #6d481a !important;
        }

        .pf-footer-note {
            color: var(--pf-muted);
            font-size: .86rem;
            line-height: 1.55;
            margin-top: .35rem;
        }

        @media (max-width: 900px) {
            .block-container { padding-top: 4.45rem; }
            .pf-metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .pf-hero-title { font-size: 1.9rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


DEFAULT_SIMPLE = """title: Twinkle Two-Hand Test
notes:
RH:C4/4 RH:C4/4 RH:G4/4 RH:G4/4 LH:[C3,G3]/1 |
RH:A4/4 RH:A4/4 RH:G4/2 LH:[F3,C4]/1 |
RH:F4/4 RH:F4/4 RH:E4/4 RH:E4/4 LH:[C3,G3]/1 |
RH:D4/4 RH:D4/4 RH:C4/2 LH:[G2,D3]/1
"""


def card_header(step: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="pf-card compact">
          <div class="pf-section-title"><span class="pf-step">{step}</span>{title}</div>
          <p class="pf-section-copy">{copy}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    st.session_state.setdefault("input_name", None)
    st.session_state.setdefault("input_xml_bytes", None)
    st.session_state.setdefault("output_xml_bytes", None)
    st.session_state.setdefault("output_stem", None)
    st.session_state.setdefault("last_result", None)


def set_xml_input(name: str, data: bytes, output_stem: Optional[str] = None) -> None:
    st.session_state["input_name"] = name
    st.session_state["input_xml_bytes"] = data
    st.session_state["output_xml_bytes"] = None
    st.session_state["last_result"] = None
    st.session_state["output_stem"] = output_stem or Path(name).stem or "score"


def safe_output_stem(name: Optional[str]) -> str:
    """Return a filesystem-friendly stem while preserving Korean/Unicode names."""
    stem = Path(name or "score").stem.strip() or "score"
    for ch in '<>:"/\\|?*':
        stem = stem.replace(ch, "_")
    return stem


def fingered_output_name(extension: str = ".musicxml") -> str:
    stem = st.session_state.get("output_stem") or safe_output_stem(st.session_state.get("input_name"))
    if not extension.startswith("."):
        extension = "." + extension
    return f"{stem}_fingered{extension}"


def local_xml_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def remove_page_and_system_breaks(tree: ET.ElementTree) -> ET.ElementTree:
    """
    Remove explicit MusicXML page/system breaks from the output.

    This keeps notes, measures, layout defaults, and other print settings, but strips
    new-page/new-system attributes that force hard page or line breaks in notation apps.
    Empty <print/> elements left behind by that removal are deleted.
    """
    root = tree.getroot()
    parents = {child: parent for parent in root.iter() for child in list(parent)}
    for elem in list(root.iter()):
        if local_xml_name(elem.tag) != "print":
            continue
        elem.attrib.pop("new-page", None)
        elem.attrib.pop("new-system", None)
        if not elem.attrib and len(list(elem)) == 0 and (elem.text is None or not elem.text.strip()):
            parent = parents.get(elem)
            if parent is not None:
                parent.remove(elem)
    return tree


def load_input_panel() -> None:
    card_header(
        "1",
        "Input score",
        "MusicXML/MXL 업로드 또는 간단 기보 입력으로 악보를 불러온다.",
    )

    tab_upload, tab_simple = st.tabs([
        "🎼 MusicXML / MXL",
        "✍️ Compact notation",
    ])

    with tab_upload:
        st.markdown(
            """
            <div class="pf-card">
              <b>Recommended</b><br>
              MuseScore, Finale, Dorico 등에서 내보낸 MusicXML/MXL 파일을 바로 넣으면 가장 안정적으로 동작한다.
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload .musicxml, .xml, or .mxl",
            type=["musicxml", "xml", "mxl"],
        )
        if uploaded is not None:
            try:
                name, data = read_musicxml_bytes(uploaded.name, uploaded.getvalue())
                set_xml_input(name, data, output_stem=safe_output_stem(uploaded.name))
                st.success(f"Loaded: {uploaded.name}")
            except Exception as exc:
                st.error(str(exc))

    with tab_simple:
        text = st.text_area(
            "Compact score notation",
            value=DEFAULT_SIMPLE,
            height=240,
            help="Use RH:/LH:, chords like [C4,E4,G4]/4, rests like R/4, and | for barlines.",
        )
        if st.button("Build MusicXML from compact notation"):
            try:
                data = build_musicxml_from_simple_notation(text)
                set_xml_input("compact_notation.musicxml", data, output_stem="compact_notation")
                st.success("MusicXML generated from compact notation.")
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.get("input_xml_bytes"):
        st.download_button(
            "Download loaded MusicXML before fingering",
            data=st.session_state["input_xml_bytes"],
            file_name=st.session_state.get("input_name") or "input.musicxml",
            mime="application/vnd.recordare.musicxml+xml",
        )

def choose_part(root: ET.Element) -> Optional[int]:
    parts = get_part_infos(root)
    if not parts:
        st.error("No MusicXML part found.")
        return None
    labels = [f"{p.index}: {p.name} ({p.part_id})" for p in parts]
    selected_label = st.selectbox("Target part", labels, index=0)
    return labels.index(selected_label)


def render_vertical_events(events: List[VerticalEvent], limit: int = 40) -> None:
    rows = []
    for ev in events[:limit]:
        labels = []
        for atom in sorted(ev.atoms, key=lambda a: (a.pitch.semitone_number, a.staff, a.atom_id, 0 if a.is_attack else 1)):
            held = "" if atom.is_attack else "~"
            labels.append(f"{atom.pitch.display}{held}(S{atom.staff})")
        rows.append(
            {
                "event": ev.event_id + 1,
                "measure": ev.measure_number,
                "absolute_onset": ev.absolute_onset,
                "attacks": len(ev.attack_atoms),
                "held": len(ev.held_atoms),
                "active notes": " ".join(labels),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)
    if len(events) > limit:
        st.caption(f"Showing first {limit} of {len(events)} events.")
    st.caption("A tilde (~) marks a held continuation included for analysis only; it is not a new MusicXML note.")


def sidebar_parse_options() -> bool:
    with st.sidebar:
        st.markdown("### 🎼 Parsing")
        include_held = st.checkbox(
            "Include sustained notes",
            value=True,
            help=(
                "If enabled, notes whose durations continue through later attack onsets are included as held notes. "
                "This affects fingering analysis but does not create new notes in the output MusicXML."
            ),
        )
        st.caption("Held-note tracking keeps long left-hand notes stable while fast right-hand notes continue.")
    return include_held

def make_model_from_sidebar() -> FingeringModel:
    with st.sidebar:
        st.markdown("### 🧠 Fingering model")
        max_event_candidates = st.slider("Event candidates", 8, 120, 40, 4)
        max_hand_candidates = st.slider("Hand candidates", 4, 40, 8, 1)
        max_dp_states = st.slider("DP states", 200, 5000, 1200, 100)
        lock_staff = st.checkbox(
            "Keep staff 1 as RH / staff 2 as LH",
            value=True,
            help="Recommended for stable annotation. Disable only when testing automatic cross-staff hand redistribution.",
        )
        with st.expander("Advanced weights", expanded=False):
            staff_mismatch = st.slider("Staff mismatch penalty", 0.0, 20.0, 8.0, 0.5)
            chord_weight = st.slider("Chord arpeggiation proxy weight", 0.0, 1.0, 0.22, 0.02)
            arpeggio_transition = st.slider("Arpeggiated transition weight", 0.0, 3.0, 1.0, 0.05)
            wrist_mean_weight = st.slider("Wrist-center auxiliary weight", 0.0, 1.0, 0.15, 0.01)
            span_limit = st.slider("Chord span soft limit", 10, 30, 18, 1)
            one_hand_penalty = st.slider("Large one-hand chord penalty", 0.0, 20.0, 10.0, 0.5)
        enforce_held = st.checkbox(
            "Keep held notes on the same hand/finger",
            value=True,
            help="If a note continues into later events, its hand and finger are forced to remain unchanged.",
        )

    cfg = FingeringConfig(
        staff_mismatch_penalty=staff_mismatch,
        chord_internal_weight=chord_weight,
        chord_span_soft_limit=span_limit,
        one_hand_full_chord_penalty=one_hand_penalty,
        max_event_candidates=max_event_candidates,
        max_hand_candidates=max_hand_candidates,
        max_dp_states=max_dp_states,
        lock_staff_hand_assignment=lock_staff,
        arpeggio_transition_weight=arpeggio_transition,
        wrist_mean_transition_weight=wrist_mean_weight,
        enforce_held_note_consistency=enforce_held,
    )
    return FingeringModel(cfg)


def run_fingering_panel(tree: ET.ElementTree, events: List[VerticalEvent], atom_by_id: Dict[int, NoteAtom]) -> None:
    card_header(
        "3",
        "Annotate fingering",
        "Held note를 유지하면서 vertical event를 만들고, 양손 후보를 동적계획법으로 선택한 뒤 MusicXML의 fingering notation으로 기록한다.",
    )

    model = make_model_from_sidebar()
    replace_existing = st.checkbox("Replace existing fingering markings", value=True)
    max_event_candidates = model.config.max_event_candidates

    if not events:
        st.error("No pitched events were parsed.")
        return

    c1, c2 = st.columns([1.2, 2])
    with c1:
        calculate = st.button("Calculate fingering", type="primary", use_container_width=True)
    with c2:
        st.markdown(
            "<p class='pf-footer-note'>Output is a new MusicXML file. Original rhythms and notes are preserved; only fingering annotations are added or replaced.</p>",
            unsafe_allow_html=True,
        )

    if calculate:
        try:
            with st.spinner("Calculating hand plans and writing MusicXML annotations..."):
                event_notes = [ev.to_event_notes() for ev in events]
                result = model.calculate_bimanual(event_notes, max_event_candidates=max_event_candidates)
                out_tree = annotate_tree_with_fingerings(
                    tree,
                    atom_by_id=atom_by_id,
                    note_fingers=result.note_fingers,
                    note_hands=result.note_hands,
                    replace_existing=replace_existing,
                )
                remove_page_and_system_breaks(out_tree)
                output_bytes = tostring_xml(out_tree)
            st.session_state["output_xml_bytes"] = output_bytes
            st.session_state["last_result"] = result
            st.success("Fingering was written into a new MusicXML document. Explicit page/system breaks were removed.")
        except Exception as exc:
            st.error(str(exc))

    output = st.session_state.get("output_xml_bytes")
    result = st.session_state.get("last_result")
    if output:
        xml_name = fingered_output_name(".musicxml")
        st.download_button(
            "Download fingered MusicXML",
            data=output,
            file_name=xml_name,
            mime="application/vnd.recordare.musicxml+xml",
            use_container_width=True,
        )
        st.caption(
            f"Output file: `{xml_name}`. "
            "The MusicXML output strips explicit new-page/new-system breaks."
        )

    if result:
        st.markdown("### Fingering preview")
        rows = []
        for ev in events[:80]:
            labels = []
            for atom in sorted(ev.atoms, key=lambda a: (a.pitch.semitone_number, a.staff, a.atom_id, 0 if a.is_attack else 1)):
                f = result.note_fingers.get(atom.atom_id)
                h = result.note_hands.get(atom.atom_id)
                marker = "" if atom.is_attack else "~"
                if f is None:
                    labels.append(f"{atom.pitch.display}{marker}(S{atom.staff})")
                else:
                    hand_label = "LH" if h == "left" else "RH"
                    labels.append(f"{atom.pitch.display}{marker}:{hand_label}{f}")
            rows.append(
                {
                    "event": ev.event_id + 1,
                    "measure": ev.measure_number,
                    "onset": ev.absolute_onset,
                    "notes and fingers": " ".join(labels),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        with st.expander("Developer diagnostics"):
            st.write(f"Internal total cost: {result.total_cost:.3f}")
            st.write("Chosen candidate summaries, first 50 events. A tilde (~) marks a held continuation.")
            for cand in result.candidates[:50]:
                st.code(f"event {cand.event_index + 1}: {cand.describe()}")


def render_hero() -> None:
    st.markdown(
        """
        <div class="pf-hero">
          <div class="pf-eyebrow">🎹 MusicXML Fingering Studio</div>
          <div class="pf-hero-title">Piano Fingering Annotator</div>
          <p class="pf-hero-copy">
            악보를 불러오면 양손 후보, held-note continuity, wrist transition cost를 바탕으로
            손가락 번호를 계산하고 MusicXML에 직접 기록한다.
          </p>
          <div class="pf-pill-row">
            <span class="pf-pill gold">MusicXML output</span>
            <span class="pf-pill green">Held-note aware</span>
            <span class="pf-pill rose">Two-hand DP</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(input_name: str, note_count: int, event_count: int, held_count: int, part_name: str) -> None:
    safe_name = input_name or "Untitled"
    st.markdown(
        f"""
        <div class="pf-metric-grid">
          <div class="pf-metric"><div class="pf-metric-label">Score</div><div class="pf-metric-value">{safe_name}</div></div>
          <div class="pf-metric"><div class="pf-metric-label">Part</div><div class="pf-metric-value">{part_name}</div></div>
          <div class="pf-metric"><div class="pf-metric-label">Notes</div><div class="pf-metric-value">{note_count}</div></div>
          <div class="pf-metric"><div class="pf-metric-label">Events / Held</div><div class="pf-metric-value">{event_count} / {held_count}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_style()
    init_state()
    render_hero()

    include_held_notes = sidebar_parse_options()
    load_input_panel()

    xml_bytes = st.session_state.get("input_xml_bytes")
    if not xml_bytes:
        st.info("Load or generate MusicXML to continue.")
        return

    try:
        tree = parse_xml_tree(xml_bytes)
        root = tree.getroot()
    except Exception as exc:
        st.error(f"Could not parse MusicXML: {exc}")
        return

    card_header(
        "2",
        "Parsed structure",
        "MusicXML part를 선택하고, 원본 note와 analysis-only held continuation을 vertical event로 확인한다.",
    )
    part_index = choose_part(root)
    if part_index is None:
        return

    try:
        events, atom_by_id, part_info = parse_vertical_events(
            root,
            part_index=part_index,
            include_held_notes=include_held_notes,
        )
    except Exception as exc:
        st.error(str(exc))
        return

    held_count = sum(len(ev.held_atoms) for ev in events) if include_held_notes else 0
    render_metrics(
        input_name=st.session_state.get("input_name") or "score.musicxml",
        note_count=len(atom_by_id),
        event_count=len(events),
        held_count=held_count,
        part_name=part_info.name,
    )
    render_vertical_events(events)

    run_fingering_panel(tree, events, atom_by_id)


if __name__ == "__main__":
    main()
