"""Fingering models for the MusicXML piano fingering annotator.

The module has two layers.

1. ``calculate_fingering`` keeps the original single-line dynamic-programming
   idea: given a sequence of notes, evaluate transitions by estimated wrist
   movement and fingering penalties.

2. ``calculate_bimanual`` applies that single-line model to a richer event
   representation.  A score is converted into vertical events that may contain
   notes from multiple staves and may also include notes that are still held.
   Each event gets candidate LH/RH hand plans.  A hand plan is evaluated as a
   very fast arpeggiation from the highest note to the lowest note, so the
   original single-line transition cost is reused instead of replacing it with a
   weaker isolated wrist-position heuristic.

Held notes are analysis-only continuations.  The same note_id may appear in
several consecutive events.  The bimanual DP enforces that such a note keeps the
same hand and finger while it is held, and held continuations are collapsed when
computing arpeggiated transition costs so they are not treated as repeated
attacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations, product
from typing import Dict, List, Optional, Sequence, Tuple


INF = 1e18


@dataclass
class FingeringConfig:
    possible_gap: List[List[int]] = field(
        default_factory=lambda: [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 9, 11, 13, 16],
            [0, 9, 0, 6, 8, 10],
            [0, 11, 6, 0, 4, 8],
            [0, 13, 8, 4, 0, 4],
            [0, 16, 10, 8, 4, 0],
        ]
    )
    pinky_finger_offset: Dict[int, int] = field(
        default_factory=lambda: {1: 8, 2: 6, 3: 4, 4: 2, 5: 0}
    )
    thumb_finger_offset: Dict[int, int] = field(
        default_factory=lambda: {1: 0, 2: -2, 3: -4, 4: -6, 5: -8}
    )

    # Legacy direct black-key penalties. Defaults are 0 because black-key
    # difficulty is handled mainly as 2D key-depth posture/movement below.
    black_thumb_penalty: float = 0.0
    black_pinky_penalty: float = 0.0
    same_finger_penalty_floor: float = 5.0
    reverse_motion_penalty_floor: float = 4.0
    repeated_note_bonus: float = 2.0


    # Neutralized thumb crossing model used inside transition_cost().
    # Older versions treated 1->3 as an almost free special case up to a wider
    # interval than 1->2.  These tables keep thumb-under / finger-over possible,
    # but make them smooth costs rather than hard exceptions.
    thumb_cross_limit: Dict[int, int] = field(
        default_factory=lambda: {2: 4, 3: 5, 4: 4, 5: 0}
    )
    thumb_under_cost: Dict[int, float] = field(
        default_factory=lambda: {2: 0.18, 3: 0.34, 4: 0.78, 5: 1.40}
    )
    finger_over_thumb_cost: Dict[int, float] = field(
        default_factory=lambda: {2: 0.22, 3: 0.48, 4: 0.96, 5: 1.80}
    )
    thumb_cross_excess_weight: float = 0.62
    thumb_cross_wrist_relief: float = 0.35
    thumb_reentry_penalty: float = 1.15

    # Smooth finger-pair articulation cost.  This is a compact replacement for
    # many local hard blockers: instead of forbidding individual patterns, the
    # model gives a mild learned-style cost to awkward fast finger pairs.
    # LH is slightly stricter about inner 5 usage, which helps broken-chord
    # accompaniment prefer 5-1-3-4-1-3 over 5-1-4-5-1-4.
    finger_pair_articulation_right: List[List[float]] = field(
        default_factory=lambda: [
            [0, 0, 0, 0, 0, 0],
            [0, 0.00, 0.06, 0.10, 0.28, 0.65],
            [0, 0.06, 0.00, 0.04, 0.10, 0.28],
            [0, 0.14, 0.04, 0.00, 0.08, 0.32],
            [0, 0.42, 0.12, 0.08, 0.00, 0.80],
            [0, 0.70, 0.30, 0.22, 0.55, 0.00],
        ]
    )
    finger_pair_articulation_left: List[List[float]] = field(
        default_factory=lambda: [
            [0, 0, 0, 0, 0, 0],
            [0, 0.00, 0.08, 0.12, 1.15, 2.20],
            [0, 0.08, 0.00, 0.05, 0.14, 1.80],
            [0, 0.18, 0.05, 0.00, 0.10, 1.60],
            [0, 0.40, 0.16, 0.10, 0.00, 2.35],
            [0, 1.00, 1.20, 0.60, 0.80, 0.00],
        ]
    )
    finger_pair_articulation_weight: float = 0.85

    # Bimanual candidate generation.
    max_hand_candidates: int = 10
    max_event_candidates: int = 32
    max_dp_states: int = 1200
    staff_mismatch_penalty: float = 8.0
    lock_staff_hand_assignment: bool = True
    one_hand_full_chord_penalty: float = 10.0
    chord_span_soft_limit: int = 18

    # Arpeggiated hand-plan scoring.
    chord_internal_weight: float = 0.22
    # Soft geometry cost for inner chord tones.  Once the outer notes/fingers of
    # a chord are reasonable, this term discourages crossed/tangled inner voices
    # by comparing inner fingers with their expected positions inside the chord span.
    chord_inner_geometry_weight: float = 0.7
    arpeggio_transition_weight: float = 1.0
    wrist_mean_transition_weight: float = 0.15
    empty_hand_entry_penalty: float = 0.0

    # Held-note behavior.
    enforce_held_note_consistency: bool = True
    held_only_internal_weight: float = 0.0
    mixed_held_internal_weight: float = 0.45

    # ------------------------------------------------------------------
    # Cost upgrade: 2D key geometry.
    # ------------------------------------------------------------------
    key_depth_white: float = 0.0
    key_depth_black: float = 1.0
    key_depth_transition_weight: float = 0.18
    # Neutral 2D position transition weights.  These are used by the
    # hand-position movement cost, which intentionally avoids old crossing
    # heuristics such as "1->3 is special".
    wrist_lateral_transition_weight: float = 1.0
    wrist_depth_transition_weight: float = 0.10
    span_change_weight: float = 0.05
    finger_lateral_transition_weight: float = 0.08
    finger_depth_transition_weight: float = 0.22
    finger_preferred_depth: Dict[int, float] = field(
        default_factory=lambda: {1: 0.05, 2: 0.35, 3: 0.55, 4: 0.48, 5: 0.12}
    )
    finger_depth_posture_weight: float = 0.42

    # Cost upgrade: black-key posture is finger- and hand-specific.
    # The goal is not to forbid black keys, but to strongly avoid structurally
    # poor postures such as RH white-key 4 -> black-key 5, while still allowing
    # LH thumb on Bb-like accompaniment notes.
    # Simplified black-key posture model.  The old model had many hard
    # transition-blocking heuristics.  This version keeps only a smooth
    # finger-specific posture array plus key-depth movement.  RH thumb on
    # black keys remains more costly than RH 5, but 5 is no longer overblocked.
    black_posture_right: Dict[int, float] = field(
        default_factory=lambda: {1: 1.45, 2: 0.0, 3: 0.0, 4: 0.15, 5: 0.95}
    )
    black_posture_left: Dict[int, float] = field(
        default_factory=lambda: {1: 0.30, 2: 0.0, 3: 0.0, 4: 0.18, 5: 0.70}
    )
    # Direct local transition penalties for entering a black key with the outer
    # side of the hand.  These catch cases that pure 2D depth movement misses.
    white4_to_black5_penalty: float = 1.10
    white3_to_black5_penalty: float = 0.45
    white_to_black5_penalty: float = 0.15
    black5_after_white_window: int = 4

    # Context-dependent refinements.  Generic black-key penalties were too
    # coarse: RH thumb on a black key inside fast melodic writing should be
    # discouraged, while a useful 2->5 leap to a local peak should remain
    # possible.
    right_thumb_black_melodic_penalty: float = 1.35
    right_thumb_black_near_window: int = 4
    # These hard blockers are retained only as compatibility knobs; defaults
    # are zero so the model is governed by posture/depth/compression instead.
    near_1_to_5_penalty: float = 0.0
    near_4_to_5_penalty: float = 0.0
    outer5_local_peak_discount: float = 0.0
    outer5_upward_leap_discount: float = 0.0

    # Cost upgrade: over-compressed hand-shape cost.
    comfortable_min_gap: List[List[int]] = field(
        default_factory=lambda: [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 1, 3, 5, 7],
            [0, 1, 0, 1, 3, 5],
            [0, 3, 1, 0, 1, 3],
            [0, 5, 3, 1, 0, 1],
            [0, 7, 5, 3, 1, 0],
        ]
    )
    compression_weight: float = 0.08
    stretch_overflow_weight: float = 3.0
    # Consecutive-note version of compression.  This prevents tiny melodic steps
    # from being assigned to far-apart fingers such as 1->5 or 4->5 simply
    # because the estimated wrist center happens to be stable.
    sequential_compression_weight: float = 0.12

    # Cost upgrade: local finger-trajectory and velocity.
    finger_motion_weight: float = 0.035
    finger_velocity_weight: float = 0.038
    finger_skip_weight: float = 0.22
    finger_skip_window_units: int = 6
    finger_motion_finger_weight: Dict[int, float] = field(
        default_factory=lambda: {1: 0.70, 2: 0.75, 3: 0.85, 4: 1.00, 5: 1.15}
    )
    finger_velocity_limit: Dict[int, float] = field(
        default_factory=lambda: {1: 8.5, 2: 8.0, 3: 7.2, 4: 5.7, 5: 4.4}
    )

    # Staff-wise single-line prior.  This keeps good scale fingering from the
    # original DP while allowing the bimanual DP to override it when held notes,
    # chords or fast-finger motion strongly argue for a different solution.
    use_staff_baseline_prior: bool = True
    staff_baseline_deviation_penalty: float = 1.45
    baseline_legacy_black_thumb_penalty: float = 0.0
    baseline_legacy_black_pinky_penalty: float = 0.0

    # Safety caps.  The Streamlit UI may request many candidates, but the
    # upgraded transition cost is richer and therefore more expensive.
    hard_max_event_candidates: int = 28


@dataclass(frozen=True)
class EventNote:
    note_id: int
    pitch14: int
    semitone: int
    staff: str = "1"
    voice: str = "1"
    label: str = ""
    is_attack: bool = True
    absolute_onset: int = 0
    attack_absolute_onset: int = 0
    offset_absolute: int = 0


@dataclass(frozen=True)
class FlatNote:
    note_id: int
    norm_pitch14: int
    real_pitch14: int
    finger: int
    is_attack: bool


@dataclass(frozen=True)
class HandPosition:
    hand: str
    wrist: float
    span: int
    low_pitch14: int
    high_pitch14: int
    wrist_depth: float = 0.0
    # Estimated 2D positions of currently active fingers in this hand plan.
    # x is the normalized left/right key position, y is key depth.
    # The default keeps older callers compatible.
    finger_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class HandPlan:
    hand: str
    note_ids: Tuple[int, ...]
    pitch14s: Tuple[int, ...]
    fingers: Tuple[int, ...]
    attack_flags: Tuple[bool, ...]
    onsets: Tuple[int, ...]
    offsets: Tuple[int, ...]
    position: Optional[HandPosition]
    internal_cost: float

    @property
    def is_empty(self) -> bool:
        return not self.note_ids

    @property
    def has_attack(self) -> bool:
        return any(self.attack_flags)

    @property
    def is_held_only(self) -> bool:
        return bool(self.note_ids) and not self.has_attack

    @property
    def assignment(self) -> Dict[int, int]:
        return dict(zip(self.note_ids, self.fingers))


@dataclass(frozen=True)
class EventCandidate:
    event_index: int
    left: HandPlan
    right: HandPlan
    assignment: Dict[int, Tuple[str, int]]
    internal_cost: float
    split_index: int

    def describe(self) -> str:
        def fmt(plan: HandPlan) -> str:
            if plan.is_empty:
                return "-"
            pairs = []
            for p, f, atk in zip(plan.pitch14s, plan.fingers, plan.attack_flags):
                marker = "" if atk else "~"
                pairs.append(f"{p}:{f}{marker}")
            return " ".join(pairs)

        return f"LH[{fmt(self.left)}] RH[{fmt(self.right)}]"


@dataclass
class BimanualResult:
    candidates: List[EventCandidate]
    total_cost: float
    note_fingers: Dict[int, int]
    note_hands: Dict[int, str]


class FingeringModel:
    FINGERS = [1, 2, 3, 4, 5]

    def __init__(self, config: Optional[FingeringConfig] = None) -> None:
        self.config = config or FingeringConfig()
        self._flat_cache: Dict[int, List[FlatNote]] = {}
        self._seq_cost_cache: Dict[Tuple[int, ...], float] = {}
        self._pair_cost_cache: Dict[Tuple[int, int], float] = {}
        self._triple_cost_cache: Dict[Tuple[int, int, int], float] = {}
        self._baseline_fingers: Dict[int, int] = {}
        self._cost_hand: str = "right"

    # ------------------------------------------------------------------
    # 2D keyboard helpers.
    # ------------------------------------------------------------------
    def is_black_key(self, note14: int) -> bool:
        return note14 % 14 in {1, 3, 7, 9, 11}

    def key_depth(self, note14: int) -> float:
        return self.config.key_depth_black if self.is_black_key(note14) else self.config.key_depth_white

    def is_white_key(self, note14: int) -> bool:
        return not self.is_black_key(note14)

    def normalized_x(self, pitch14: int, hand: str) -> float:
        return float(-pitch14 if self._is_left(hand) else pitch14)

    def estimate_single_finger_position(
        self,
        note14: int,
        finger: int,
        hand: str = "right",
    ) -> Tuple[float, float]:
        """Return the neutral 2D key position occupied by one finger.

        This is deliberately geometric: no thumb-under or finger-over
        preference is baked into the position itself.
        """
        return self.normalized_x(note14, hand), self.key_depth(note14)

    def estimate_wrist_from_single_note(
        self,
        note14: int,
        finger: int,
        hand: str = "right",
    ) -> Tuple[float, float]:
        """Estimate wrist position for a single note without crossing heuristics."""
        x = self.normalized_x(note14, hand)
        thumb_x = x + self.config.thumb_finger_offset[finger]
        pinky_x = x + self.config.pinky_finger_offset[finger]
        wrist_x = (thumb_x + pinky_x) / 2.0

        key_y = self.key_depth(note14)
        preferred_y = self.config.finger_preferred_depth.get(finger, 0.25)
        wrist_y = 0.45 * key_y + 0.55 * preferred_y
        return wrist_x, wrist_y

    def pair_depth_position(self, note0: int, note1: int, finger0: int, finger1: int) -> float:
        if note0 == note1 and finger0 == finger1:
            return self.key_depth(note1)
        return 0.5 * (self.key_depth(note0) + self.key_depth(note1))

    def black_key_posture_cost(self, note14: int, finger: int, hand: str = "right") -> float:
        if not self.is_black_key(note14):
            return 0.0
        table = self.config.black_posture_left if self._is_left(hand) else self.config.black_posture_right
        return table.get(finger, 0.0)

    def finger_depth_posture_cost(self, note14: int, finger: int, hand: str = "right") -> float:
        # 2D posture cost: each finger has a preferred depth; black/white keys
        # are different y-values.  A separate finger/hand-specific posture term
        # handles the fact that black-key 5 is much worse than black-key 2/3,
        # while LH black-key thumb should often be allowed.
        return (
            self.config.finger_depth_posture_weight
            * abs(self.key_depth(note14) - self.config.finger_preferred_depth.get(finger, 0.35))
            + self.black_key_posture_cost(note14, finger, hand)
        )

    def black_key_transition_cost(
        self,
        prev_note14: int,
        curr_note14: int,
        prev_finger: int,
        curr_finger: int,
        hand: str = "right",
    ) -> float:
        # Smooth residual cost for entering a black key from a white key with
        # the outer side of the hand.  Earlier versions used large ad-hoc
        # blockers such as near_4_to_5; those are now disabled by default.
        # This small term only nudges the model away from awkward 5-on-black
        # entries without forbidding them.
        if not (self.is_white_key(prev_note14) and self.is_black_key(curr_note14)):
            return 0.0
        if curr_finger != 5:
            return 0.0
        if abs(curr_note14 - prev_note14) > self.config.black5_after_white_window:
            return self.config.white_to_black5_penalty
        return (
            self.config.white_to_black5_penalty
            + (self.config.white4_to_black5_penalty if prev_finger == 4 else 0.0)
            + (self.config.white3_to_black5_penalty if prev_finger == 3 else 0.0)
        )

    def chord_inner_geometry_cost(
        self,
        pitches: Sequence[int],
        fingers: Sequence[int],
        hand: str,
    ) -> float:
        """Softly penalize tangled inner voices inside a chord/hand plan.

        The outer notes/fingers define the chord hand-shape.  Inner voices are
        compared with *virtual positions for the whole hand*, not with the set
        of fingers that happen to be used in the candidate.

        This is important for shapes such as 1--5: even if finger 3 is the only
        inner finger actually used, the model still imagines finger 2 near the
        middle and places fingers 3/4 between that middle anchor and finger 5.
        Thus an inner voice assigned to 3 is judged against the virtual 3
        position, not against a uniformly spaced list of used fingers.
        """
        if len(pitches) <= 2 or len(pitches) != len(fingers):
            return 0.0

        triples = sorted(
            [(self.normalized_x(p, hand), p, f) for p, f in zip(pitches, fingers)],
            key=lambda item: item[0],
        )
        xs = [float(x) for x, _p, _f in triples]
        fs = [f for _x, _p, f in triples]

        low_x = xs[0]
        high_x = xs[-1]
        span = max(1.0, high_x - low_x)
        low_f = fs[0]
        high_f = fs[-1]

        expected = self.virtual_chord_finger_positions(low_x, high_x, low_f, high_f)

        raw = 0.0
        for x, f in zip(xs[1:-1], fs[1:-1]):
            target = expected.get(f)
            if target is None:
                continue
            normalized_error = abs(x - target) / span
            raw += normalized_error * normalized_error

        return self.config.chord_inner_geometry_weight * raw * max(1, len(xs) - 2)

    def virtual_chord_finger_positions(
        self,
        low_x: float,
        high_x: float,
        low_finger: int,
        high_finger: int,
    ) -> Dict[int, float]:
        """Estimate virtual x-positions for chord fingers from the two anchors.

        The edge notes/fingers are fixed.  The inner *virtual* finger positions
        are then inferred from the full hand shape, not from the subset of
        fingers actually present in the candidate.

        Rules implemented here match the intended chord logic:
        - 1--3: virtual 2 is placed at the middle.
        - 1--4: virtual 2 is placed at the middle; 3 is between 2 and 4.
        - 1--5: virtual 2 is placed at the middle; 3 and 4 are between 2 and 5.
        - 2--5: virtual 3 and 4 are evenly placed between 2 and 5.
        - 2--4: virtual 3 is between 2 and 4.
        - 3--5: virtual 4 is between 3 and 5.

        This is deliberately independent of whether those inner fingers are
        actually used by the current chord candidate.  chord_inner_geometry_cost
        can then compare any used inner finger against its virtual anatomical
        position.
        """
        if high_x < low_x:
            low_x, high_x = high_x, low_x
            low_finger, high_finger = high_finger, low_finger

        span = max(1.0, high_x - low_x)
        pos: Dict[int, float] = {
            low_finger: float(low_x),
            high_finger: float(high_x),
        }

        # Thumb on the lower side.  The virtual index finger sits at the
        # middle of the chord span; fingers 3..anchor are evenly distributed
        # between that middle anchor and the non-thumb edge.
        if low_finger == 1 and high_finger != 1:
            mid_x = low_x + 0.50 * span
            pos[1] = low_x
            pos[2] = mid_x
            if high_finger >= 3:
                inner_long_fingers = list(range(3, high_finger))
                denom = len(inner_long_fingers) + 1
                for i, f in enumerate(inner_long_fingers, start=1):
                    pos[f] = mid_x + (i / denom) * (high_x - mid_x)
            pos[high_finger] = high_x
            return pos

        # Thumb on the upper side.  Mirror of the previous case: the virtual
        # index finger is still at the middle, and fingers between the low
        # long-finger anchor and 2 are distributed between low_x and mid_x.
        if high_finger == 1 and low_finger != 1:
            mid_x = low_x + 0.50 * span
            pos[1] = high_x
            pos[2] = mid_x
            if low_finger >= 3:
                inner_long_fingers = list(range(low_finger - 1, 2, -1))
                denom = len(inner_long_fingers) + 1
                for i, f in enumerate(inner_long_fingers, start=1):
                    pos[f] = low_x + (i / denom) * (mid_x - low_x)
            pos[low_finger] = low_x
            return pos

        # Non-thumb edge shape.  Use every finger number between the two
        # anchors, independent of which fingers are actually used.
        lo_f = min(low_finger, high_finger)
        hi_f = max(low_finger, high_finger)
        if hi_f == lo_f:
            for f in range(1, 6):
                pos.setdefault(f, low_x + (f - 1) / 4.0 * span)
            return pos

        for f in range(lo_f, hi_f + 1):
            t = (f - lo_f) / (hi_f - lo_f)
            if low_finger > high_finger:
                t = 1.0 - t
            pos[f] = low_x + t * span

        return pos

    # ------------------------------------------------------------------
    # Original right-hand-oriented single-line model.
    # ------------------------------------------------------------------
    def finger_center_x(self, note: int, finger: int) -> float:
        """Neutral wrist center implied by one note/finger pair."""
        return note + 0.5 * (
            self.config.thumb_finger_offset[finger]
            + self.config.pinky_finger_offset[finger]
        )

    def wrist_position(self, note0: int, note1: int, finger0: int, finger1: int) -> float:
        """Estimate wrist x-position for a two-note transition.

        This replaces the older rule-based version that made 1->3 crossing
        especially cheap.  The new estimate is deliberately geometric: each
        note/finger pair suggests a thumb-side and pinky-side boundary, and the
        wrist is placed near the center of the resulting hand envelope.

        Thumb-under / finger-over are no longer embedded here as special wrist
        positions; transition_cost() handles them with small smooth costs.
        """
        if note0 == note1 and finger0 == finger1:
            return self.finger_center_x(note1, finger1)

        thumb0 = note0 + self.config.thumb_finger_offset[finger0]
        pinky0 = note0 + self.config.pinky_finger_offset[finger0]
        thumb1 = note1 + self.config.thumb_finger_offset[finger1]
        pinky1 = note1 + self.config.pinky_finger_offset[finger1]

        left_edge = min(thumb0, pinky0, thumb1, pinky1)
        right_edge = max(thumb0, pinky0, thumb1, pinky1)
        envelope_center = 0.5 * (left_edge + right_edge)

        # Keep the estimate slightly biased toward the current note/finger, so
        # an old note does not dominate the next transition.
        current_center = self.finger_center_x(note1, finger1)
        return 0.65 * envelope_center + 0.35 * current_center

    def thumb_crossing_transition_cost(
        self,
        n1: int,
        n2: int,
        f1: int,
        f2: int,
        wrist_cost: float,
    ) -> Optional[float]:
        """Return a smooth cost for natural thumb crossings, or None.

        Inputs are already right-hand-normalized.  Therefore ascending
        thumb-under is f1>1 -> f2==1 with n2>n1, and descending finger-over is
        f1==1 -> f2>1 with n2<n1.  Unlike the old code, 1->3 is not a free wide
        exception; it only has a modestly higher limit and a higher base cost.
        """
        interval = abs(n2 - n1)
        if interval == 0:
            return 0.0

        # Thumb under on ascent: 2/3/4 over the thumb into 1.
        if f1 > 1 and f2 == 1 and n2 > n1:
            limit = self.config.thumb_cross_limit.get(f1, 0)
            base = self.config.thumb_under_cost.get(f1, 1.5)
            excess = max(0, interval - limit)
            return base + self.config.thumb_cross_excess_weight * (excess ** 2)

        # Finger over thumb on descent: 1 followed by 2/3/4.
        if f1 == 1 and f2 > 1 and n2 < n1:
            limit = self.config.thumb_cross_limit.get(f2, 0)
            base = self.config.finger_over_thumb_cost.get(f2, 1.8)
            excess = max(0, interval - limit)
            return base + self.config.thumb_cross_excess_weight * (excess ** 2)

        return None

    def transition_cost(self, n0: int, n1: int, n2: int, f0: int, f1: int, f2: int) -> float:
        hand = self._cost_hand
        w0 = self.wrist_position(n0, n1, f0, f1)
        w1 = self.wrist_position(n1, n2, f1, f2)
        wrist_cost = abs(w1 - w0)
        d0 = self.pair_depth_position(n0, n1, f0, f1)
        d1 = self.pair_depth_position(n1, n2, f1, f2)
        depth_cost = (
            self.config.wrist_depth_transition_weight * abs(d1 - d0)
            + self.config.key_depth_transition_weight * abs(self.key_depth(n2) - self.key_depth(n1))
            + self.finger_depth_posture_cost(n2, f2, hand)
            + self.black_key_transition_cost(n1, n2, f1, f2, hand)
        )

        note_jump = abs(n2 - n1)
        max_gap = self.config.possible_gap[f1][f2]
        jump_penalty = 0.0

        if note_jump > max_gap:
            jump_penalty += wrist_cost

        min_gap = self.config.comfortable_min_gap[f1][f2]
        if n1 != n2 and note_jump < min_gap:
            jump_penalty += self.config.sequential_compression_weight * (min_gap - note_jump) ** 2

        if n1 != n2 and note_jump <= 4:
            if {f1, f2} == {1, 5}:
                jump_penalty += self.config.near_1_to_5_penalty
            elif {f1, f2} == {4, 5}:
                jump_penalty += self.config.near_4_to_5_penalty

        if (not self._is_left(hand)) and f2 == 1 and self.is_black_key(n2) and note_jump <= self.config.right_thumb_black_near_window:
            jump_penalty += self.config.right_thumb_black_melodic_penalty

        if (not self._is_left(hand)) and f1 == 1 and self.is_black_key(n1) and min(abs(n1 - n0), abs(n2 - n1)) <= self.config.right_thumb_black_near_window:
            jump_penalty += 0.45 * self.config.right_thumb_black_melodic_penalty

        if f1 == 5 and n1 > n0 and n1 > n2:
            jump_penalty -= self.config.outer5_local_peak_discount

        if (not self._is_left(hand)) and f2 == 5 and (n2 - n1) >= 6 and f1 in {2, 3}:
            # Useful repositioning leap such as 2->5 should not be killed by
            # generic compression/5th-finger costs.  This does not apply to the
            # bad 4-white -> 5-black case, which is handled separately.
            jump_penalty -= self.config.outer5_upward_leap_discount * (1.0 if f1 == 2 else 0.55)

        if (f2 - f1) * (n2 - n1) < 0:
            crossing_cost = self.thumb_crossing_transition_cost(n1, n2, f1, f2, wrist_cost)
            if crossing_cost is None:
                jump_penalty += max(self.config.reverse_motion_penalty_floor, wrist_cost)
            else:
                # Natural thumb crossings are allowed, but no longer free.
                # A small part of the wrist displacement still matters so that
                # large repositioning is not hidden by the crossing exception.
                jump_penalty += crossing_cost + self.config.thumb_cross_wrist_relief * wrist_cost

        if f1 > 1 and f2 == 1 and f0 == 1 and ((n0 < n1 < n2) or (n2 < n1 < n0)):
            # Older versions used max(3, wrist_cost), which over-penalized
            # ordinary scale-like thumb reuse.  Keep only a mild fatigue term.
            jump_penalty += self.config.thumb_reentry_penalty

        if f1 == f2 and n1 != n2:
            jump_penalty += max(self.config.same_finger_penalty_floor, wrist_cost)

        reuse_bonus = self.config.repeated_note_bonus if f1 == f2 and n1 == n2 else 0.0

        black_penalty = 0.0
        if n2 % 2 == 1:
            if f2 == 1:
                black_penalty += self.config.black_thumb_penalty
            if f2 == 5:
                black_penalty += self.config.black_pinky_penalty

        articulation_cost = 0.0
        if n1 != n2:
            table = (
                self.config.finger_pair_articulation_left
                if self._is_left(hand)
                else self.config.finger_pair_articulation_right
            )
            articulation_cost = self.config.finger_pair_articulation_weight * table[f1][f2]

        return wrist_cost + depth_cost + jump_penalty + black_penalty + articulation_cost - reuse_bonus

    def calculate_fingering(
        self,
        notes: Sequence[int],
        fixed_fingers: Optional[Sequence[Optional[int]]] = None,
    ) -> Tuple[List[int], float]:
        n_notes = len(notes)
        if n_notes == 0:
            return [], 0.0
        fixed = list(fixed_fingers or [None] * n_notes)
        if len(fixed) != n_notes:
            raise ValueError("fixed_fingers length must match notes length")

        def allowed(i: int) -> List[int]:
            finger = fixed[i]
            return [finger] if finger in self.FINGERS else self.FINGERS

        if n_notes == 1:
            return [fixed[0] if fixed[0] in self.FINGERS else 1], 0.0

        if n_notes == 2:
            best: Optional[List[int]] = None
            best_cost = float("inf")
            for f0 in allowed(0):
                for f1 in allowed(1):
                    cost = self.transition_cost(notes[0], notes[0], notes[1], f0, f0, f1)
                    if cost < best_cost:
                        best_cost = cost
                        best = [f0, f1]
            if best is None:
                raise ValueError("No candidate satisfies fixed fingering constraints.")
            return best, best_cost

        inf = INF
        dp = [[[inf] * 6 for _ in range(6)] for _ in range(n_notes)]
        parent: Dict[Tuple[int, int, int], int] = {}

        for f0 in allowed(0):
            for f1 in allowed(1):
                dp[1][f0][f1] = self.transition_cost(notes[0], notes[0], notes[1], f0, f0, f1)
                parent[(1, f0, f1)] = f0

        for i in range(2, n_notes):
            for f0 in self.FINGERS:
                for f1 in self.FINGERS:
                    if dp[i - 1][f0][f1] >= inf:
                        continue
                    for f2 in allowed(i):
                        cost = self.transition_cost(notes[i - 2], notes[i - 1], notes[i], f0, f1, f2)
                        new_cost = dp[i - 1][f0][f1] + cost
                        if new_cost < dp[i][f1][f2]:
                            dp[i][f1][f2] = new_cost
                            parent[(i, f1, f2)] = f0

        best_pair: Optional[Tuple[int, int]] = None
        best_cost = inf
        for f0 in self.FINGERS:
            for f1 in self.FINGERS:
                if dp[n_notes - 1][f0][f1] < best_cost:
                    best_cost = dp[n_notes - 1][f0][f1]
                    best_pair = (f0, f1)

        if best_pair is None or best_cost >= inf:
            raise ValueError("No candidate satisfies fixed fingering constraints.")

        fingers = [0] * n_notes
        f0, f1 = best_pair
        fingers[n_notes - 2] = f0
        fingers[n_notes - 1] = f1
        for i in reversed(range(2, n_notes)):
            prev = parent[(i, f0, f1)]
            fingers[i - 2] = prev
            f0, f1 = prev, f0
        return fingers, best_cost

    def calculate_for_hand(
        self,
        notes: Sequence[int],
        hand: str,
        fixed_fingers: Optional[Sequence[Optional[int]]] = None,
    ) -> Tuple[List[int], float]:
        old_hand = self._cost_hand
        self._cost_hand = "left" if self._is_left(hand) else "right"
        try:
            if self._is_left(hand):
                return self.calculate_fingering([-n for n in notes], fixed_fingers=fixed_fingers)
            return self.calculate_fingering(notes, fixed_fingers=fixed_fingers)
        finally:
            self._cost_hand = old_hand

    # ------------------------------------------------------------------
    # Bimanual vertical-event model.
    # ------------------------------------------------------------------
    def calculate_bimanual(
        self,
        events: Sequence[Sequence[EventNote]],
        max_event_candidates: Optional[int] = None,
    ) -> BimanualResult:
        requested_cands = max_event_candidates or self.config.max_event_candidates
        max_cands = min(requested_cands, self.config.hard_max_event_candidates)
        self._baseline_fingers = self.build_staff_baseline(events) if self.config.use_staff_baseline_prior else {}
        candidate_layers: List[List[EventCandidate]] = []
        for i, event_notes in enumerate(events):
            layer = self.generate_event_candidates(i, list(event_notes), max_candidates=max_cands)
            if not layer:
                raise ValueError(f"No fingering candidates for event {i + 1}.")
            candidate_layers.append(layer)

        if not candidate_layers:
            return BimanualResult([], 0.0, {}, {})

        if len(candidate_layers) == 1:
            best = min(candidate_layers[0], key=lambda c: c.internal_cost)
            return self._result_from_candidates([best], best.internal_cost)

        inf = INF
        n_layers = len(candidate_layers)

        # dp state at layer i is a pair (candidate at i-1, candidate at i).
        # This lets the transition to layer i+1 see three consecutive events,
        # as the original single-line DP sees three consecutive notes.
        dp_states: Dict[Tuple[int, int], float] = {}
        parents: List[Dict[Tuple[int, int], int]] = [dict() for _ in range(n_layers)]

        for a, cand0 in enumerate(candidate_layers[0]):
            for b, cand1 in enumerate(candidate_layers[1]):
                pair_cost = self.event_pair_transition_cost(cand0, cand1)
                if pair_cost >= inf:
                    continue
                cost = cand0.internal_cost + cand1.internal_cost + pair_cost
                dp_states[(a, b)] = cost
                parents[1][(a, b)] = -1

        if not dp_states:
            raise ValueError("No valid bimanual transition between the first two events.")

        for i in range(2, n_layers):
            new_states: Dict[Tuple[int, int], float] = {}
            new_parent: Dict[Tuple[int, int], int] = {}
            curr_layer = candidate_layers[i]
            prev_layer = candidate_layers[i - 1]
            prevprev_layer = candidate_layers[i - 2]
            for (a, b), prev_cost in dp_states.items():
                cand_a = prevprev_layer[a]
                cand_b = prev_layer[b]
                for c, cand_c in enumerate(curr_layer):
                    trans = self.event_triple_transition_cost(cand_a, cand_b, cand_c)
                    if trans >= inf:
                        continue
                    cost = prev_cost + cand_c.internal_cost + trans
                    key = (b, c)
                    if cost < new_states.get(key, inf):
                        new_states[key] = cost
                        new_parent[key] = a
            if not new_states:
                raise ValueError(f"No valid bimanual transition into event {i + 1}.")
            if len(new_states) > self.config.max_dp_states:
                keep = dict(sorted(new_states.items(), key=lambda item: item[1])[: self.config.max_dp_states])
                new_parent = {key: new_parent[key] for key in keep}
                new_states = keep
            dp_states = new_states
            parents[i] = new_parent

        (last_prev, last_curr), total_cost = min(dp_states.items(), key=lambda item: item[1])

        # Reconstruct candidate indices.
        idxs = [0] * n_layers
        idxs[-2] = last_prev
        idxs[-1] = last_curr
        key = (last_prev, last_curr)
        for i in range(n_layers - 1, 1, -1):
            a = parents[i][key]
            idxs[i - 2] = a
            key = (a, key[0])

        chosen = [candidate_layers[i][idxs[i]] for i in range(n_layers)]
        return self._result_from_candidates(chosen, total_cost)

    def _result_from_candidates(self, chosen: List[EventCandidate], total_cost: float) -> BimanualResult:
        note_fingers: Dict[int, int] = {}
        note_hands: Dict[int, str] = {}
        for cand in chosen:
            for note_id, (hand, finger) in cand.assignment.items():
                note_fingers[note_id] = finger
                note_hands[note_id] = hand
        return BimanualResult(chosen, total_cost, note_fingers, note_hands)

    def build_staff_baseline(self, events: Sequence[Sequence[EventNote]]) -> Dict[int, int]:
        # Compute a staff-wise monophonic prior from attack notes only.  Held
        # continuations are excluded because they are not re-attacks.
        by_staff: Dict[str, Dict[int, EventNote]] = {}
        for event in events:
            for note in event:
                if note.is_attack:
                    by_staff.setdefault(note.staff, {})[note.note_id] = note

        out: Dict[int, int] = {}
        if not by_staff:
            return out

        # Build the stabilizing prior with the same upgraded cost philosophy as
        # the main model.  Earlier versions used legacy black-key penalties here,
        # which could drag the bimanual DP toward outdated 1->5 or black-key-5
        # choices.
        baseline_cfg = replace(
            self.config,
            use_staff_baseline_prior=False,
        )
        baseline_model = FingeringModel(baseline_cfg)

        for staff, notes_by_id in by_staff.items():
            notes = sorted(notes_by_id.values(), key=lambda n: (n.attack_absolute_onset, n.pitch14, n.note_id))
            if not notes:
                continue
            hand = "left" if staff == "2" else "right"
            pitch_seq = [n.pitch14 for n in notes]
            try:
                fingers, _ = baseline_model.calculate_for_hand(pitch_seq, hand)
            except Exception:
                continue
            for note, finger in zip(notes, fingers):
                out[note.note_id] = finger
        return out

    def generate_event_candidates(
        self,
        event_index: int,
        notes: List[EventNote],
        max_candidates: Optional[int] = None,
    ) -> List[EventCandidate]:
        max_cands = max_candidates or self.config.max_event_candidates
        if not notes:
            return [
                EventCandidate(
                    event_index=event_index,
                    left=self.empty_plan("left"),
                    right=self.empty_plan("right"),
                    assignment={},
                    internal_cost=0.0,
                    split_index=0,
                )
            ]

        ordered = sorted(notes, key=lambda n: (n.pitch14, n.note_id, 0 if n.is_attack else 1))
        candidates: List[EventCandidate] = []

        if self.config.lock_staff_hand_assignment:
            split_specs = [
                (
                    [n for n in ordered if n.staff == "2"],
                    [n for n in ordered if n.staff != "2"],
                    -1,
                )
            ]
        else:
            split_specs = []
            for split in range(len(ordered) + 1):
                split_specs.append((ordered[:split], ordered[split:], split))

        for left_notes, right_notes, split in split_specs:
            if len(left_notes) > 5 or len(right_notes) > 5:
                continue
            left_plans = self.generate_hand_plans(left_notes, "left")
            right_plans = self.generate_hand_plans(right_notes, "right")
            if not left_plans or not right_plans:
                continue

            split_cost = self.split_penalty(left_notes, right_notes)
            for lp, rp in product(left_plans, right_plans):
                assignment: Dict[int, Tuple[str, int]] = {}
                for note_id, finger in zip(lp.note_ids, lp.fingers):
                    assignment[note_id] = ("left", finger)
                for note_id, finger in zip(rp.note_ids, rp.fingers):
                    assignment[note_id] = ("right", finger)

                internal = split_cost + lp.internal_cost + rp.internal_cost
                if lp.is_empty and len(right_notes) >= 4:
                    internal += self.config.one_hand_full_chord_penalty
                if rp.is_empty and len(left_notes) >= 4:
                    internal += self.config.one_hand_full_chord_penalty

                candidates.append(
                    EventCandidate(
                        event_index=event_index,
                        left=lp,
                        right=rp,
                        assignment=assignment,
                        internal_cost=internal,
                        split_index=split,
                    )
                )

        # If strict staff assignment produced no candidates, fall back to split
        # search so the app can still return an answer on unusual MusicXML.
        if not candidates and self.config.lock_staff_hand_assignment:
            old = self.config.lock_staff_hand_assignment
            self.config.lock_staff_hand_assignment = False
            try:
                return self.generate_event_candidates(event_index, notes, max_candidates=max_candidates)
            finally:
                self.config.lock_staff_hand_assignment = old

        candidates.sort(key=lambda c: c.internal_cost)
        return candidates[:max_cands]

    def generate_hand_plans(self, notes: List[EventNote], hand: str) -> List[HandPlan]:
        if not notes:
            return [self.empty_plan(hand)]
        if len(notes) > 5:
            return []

        ordered = sorted(notes, key=lambda n: (n.pitch14, n.note_id, 0 if n.is_attack else 1))
        plans: List[HandPlan] = []
        for combo in combinations(self.FINGERS, len(ordered)):
            fingers = tuple(reversed(combo)) if self._is_left(hand) else tuple(combo)
            pitch14s = tuple(n.pitch14 for n in ordered)
            note_ids = tuple(n.note_id for n in ordered)
            attack_flags = tuple(n.is_attack for n in ordered)
            onsets = tuple(n.absolute_onset for n in ordered)
            offsets = tuple(n.offset_absolute for n in ordered)
            cost = self.hand_internal_cost(pitch14s, fingers, attack_flags, hand)
            for note, finger in zip(ordered, fingers):
                if note.is_attack:
                    baseline = self._baseline_fingers.get(note.note_id)
                    if baseline is not None and baseline != finger:
                        cost += self.config.staff_baseline_deviation_penalty
            if cost >= INF / 10:
                continue
            position = self.estimate_hand_position(pitch14s, fingers, hand)
            plans.append(
                HandPlan(
                    hand=hand,
                    note_ids=note_ids,
                    pitch14s=pitch14s,
                    fingers=fingers,
                    attack_flags=attack_flags,
                    onsets=onsets,
                    offsets=offsets,
                    position=position,
                    internal_cost=cost,
                )
            )

        plans.sort(key=lambda p: p.internal_cost)
        return plans[: self.config.max_hand_candidates]

    def empty_plan(self, hand: str) -> HandPlan:
        return HandPlan(
            hand=hand,
            note_ids=(),
            pitch14s=(),
            fingers=(),
            attack_flags=(),
            onsets=(),
            offsets=(),
            position=None,
            internal_cost=0.0,
        )

    def estimate_hand_position(
        self,
        pitch14s: Sequence[int],
        fingers: Sequence[int],
        hand: str,
    ) -> Optional[HandPosition]:
        """Estimate a hand position from the notes/fingers in one HandPlan.

        This replaces the older hand-position estimate that called
        ``wrist_position(low, high, low_finger, high_finger)``.  The older
        function contains thumb-under/finger-over exceptions, especially the
        strong 1->3 crossing preference, which is useful as a melodic
        transition heuristic but should not be embedded into a neutral hand
        position.

        The new estimate is geometric:
        - x is normalized by hand, so LH is mirrored while finger numbers stay
          physical.
        - y is key depth, so black keys affect posture through 2D position.
        - no special crossing case is treated as inherently good.
        """
        if not pitch14s:
            return None

        norm_triples = [
            (self.normalized_x(pitch, hand), pitch, finger)
            for pitch, finger in zip(pitch14s, fingers)
        ]
        norm_triples.sort(key=lambda x: x[0])

        finger_positions: Dict[int, Tuple[float, float]] = {}
        for pitch, finger in zip(pitch14s, fingers):
            finger_positions[finger] = self.estimate_single_finger_position(pitch, finger, hand)

        if len(norm_triples) == 1:
            _, real_pitch, finger = norm_triples[0]
            wrist_x, wrist_y = self.estimate_wrist_from_single_note(real_pitch, finger, hand)
            return HandPosition(
                hand=hand,
                wrist=wrist_x,
                span=0,
                low_pitch14=real_pitch,
                high_pitch14=real_pitch,
                wrist_depth=wrist_y,
                finger_positions=finger_positions,
            )

        # Instead of calling wrist_position(low, high, ...), estimate the hand
        # envelope implied by the extreme notes/fingers.  This avoids old
        # melodic crossing rules such as "1->3 up to 6 units is free".
        edge_xs: List[float] = []
        for norm_x, _real_pitch, finger in (norm_triples[0], norm_triples[-1]):
            edge_xs.append(norm_x + self.config.thumb_finger_offset[finger])
            edge_xs.append(norm_x + self.config.pinky_finger_offset[finger])
        wrist_x = (min(edge_xs) + max(edge_xs)) / 2.0

        ys: List[float] = []
        for pitch, finger in zip(pitch14s, fingers):
            key_y = self.key_depth(pitch)
            preferred_y = self.config.finger_preferred_depth.get(finger, 0.25)
            ys.append(0.55 * key_y + 0.45 * preferred_y)
        wrist_y = sum(ys) / len(ys)

        real_pitches = [p for _, p, _ in norm_triples]
        norm_values = [x for x, _, _ in norm_triples]
        return HandPosition(
            hand=hand,
            wrist=wrist_x,
            span=int(max(norm_values) - min(norm_values)),
            low_pitch14=min(real_pitches),
            high_pitch14=max(real_pitches),
            wrist_depth=wrist_y,
            finger_positions=finger_positions,
        )

    def hand_internal_cost(
        self,
        pitch14s: Sequence[int],
        fingers: Sequence[int],
        attack_flags: Sequence[bool],
        hand: str,
    ) -> float:
        if not pitch14s:
            return 0.0
        if len(pitch14s) != len(fingers) or len(pitch14s) != len(attack_flags):
            return INF
        if len(set(fingers)) != len(fingers):
            return INF

        ordered = sorted(zip(pitch14s, fingers), key=lambda x: x[0])
        sorted_pitches = [p for p, _ in ordered]
        sorted_fingers = [f for _, f in ordered]
        if self._is_left(hand):
            if any(sorted_fingers[i] <= sorted_fingers[i + 1] for i in range(len(sorted_fingers) - 1)):
                return INF
        else:
            if any(sorted_fingers[i] >= sorted_fingers[i + 1] for i in range(len(sorted_fingers) - 1)):
                return INF

        cost = 0.0
        span = sorted_pitches[-1] - sorted_pitches[0]
        if span > self.config.chord_span_soft_limit:
            cost += (span - self.config.chord_span_soft_limit) * 2.0

        for i in range(len(sorted_pitches) - 1):
            f0 = sorted_fingers[i]
            f1 = sorted_fingers[i + 1]
            gap = sorted_pitches[i + 1] - sorted_pitches[i]
            max_gap = self.config.possible_gap[f0][f1]
            min_gap = self.config.comfortable_min_gap[f0][f1]
            if gap > max_gap:
                cost += self.config.stretch_overflow_weight * (gap - max_gap) ** 2
            if gap < min_gap:
                cost += self.config.compression_weight * (min_gap - gap) ** 2
            cost += 0.15 * self.config.finger_depth_transition_weight * abs(self.key_depth(sorted_pitches[i + 1]) - self.key_depth(sorted_pitches[i]))

        for pitch, finger in zip(pitch14s, fingers):
            cost += self.finger_depth_posture_cost(pitch, finger, hand)
            # Keep the old direct penalties as optional compatibility knobs, but
            # defaults are zero; the meaningful black-key behavior is now in the
            # posture and transition terms above.
            if self.is_black_key(pitch):
                if finger == 1:
                    cost += self.config.black_thumb_penalty
                if finger == 5:
                    cost += self.config.black_pinky_penalty

        # Add local shape penalty for entering black keys with an outer 5 inside
        # chord/hand-plan shapes as well, not only across time.
        for i in range(len(sorted_pitches) - 1):
            cost += self.black_key_transition_cost(
                sorted_pitches[i], sorted_pitches[i + 1], sorted_fingers[i], sorted_fingers[i + 1], hand
            )

        # Softly clean up inner chord voices.  This uses only a small geometric
        # cost, so it discourages tangled inner fingers without hard-coding
        # specific chord fingerings or overriding good outer-note choices.
        cost += self.chord_inner_geometry_cost(pitch14s, fingers, hand)

        plan = HandPlan(
            hand=hand,
            note_ids=tuple(range(len(pitch14s))),
            pitch14s=tuple(pitch14s),
            fingers=tuple(fingers),
            attack_flags=tuple(attack_flags),
            onsets=tuple(0 for _ in pitch14s),
            offsets=tuple(0 for _ in pitch14s),
            position=None,
            internal_cost=0.0,
        )
        arpeggio = self.known_fingering_sequence_cost_for_hand(self.flatten_hand_plan(plan), hand)
        if not any(attack_flags):
            weight = self.config.held_only_internal_weight
        elif all(attack_flags):
            weight = self.config.chord_internal_weight
        else:
            weight = self.config.mixed_held_internal_weight * self.config.chord_internal_weight
        cost += weight * arpeggio
        return cost

    def split_penalty(self, left_notes: Sequence[EventNote], right_notes: Sequence[EventNote]) -> float:
        cost = 0.0
        if not self.config.lock_staff_hand_assignment:
            for note in left_notes:
                if note.is_attack and note.staff == "1":
                    cost += self.config.staff_mismatch_penalty
            for note in right_notes:
                if note.is_attack and note.staff == "2":
                    cost += self.config.staff_mismatch_penalty

        if left_notes and right_notes:
            left_high = max(n.pitch14 for n in left_notes)
            right_low = min(n.pitch14 for n in right_notes)
            if right_low - left_high <= 1:
                cost += 0.5
        return cost

    # ------------------------------------------------------------------
    # Arpeggio-based transition costs.
    # ------------------------------------------------------------------
    def flatten_hand_plan(self, plan: HandPlan) -> List[FlatNote]:
        cache_key = id(plan)
        cached = self._flat_cache.get(cache_key)
        if cached is not None:
            return cached
        if plan.is_empty:
            self._flat_cache[cache_key] = []
            return []
        items = list(zip(plan.note_ids, plan.pitch14s, plan.fingers, plan.attack_flags))
        # User-chosen proxy: a chord is internally read as a very fast
        # arpeggiation from the highest real pitch to the lowest real pitch.
        items.sort(key=lambda x: (x[1], x[0]), reverse=True)
        flats: List[FlatNote] = []
        for note_id, pitch, finger, is_attack in items:
            norm = -pitch if self._is_left(plan.hand) else pitch
            flats.append(
                FlatNote(
                    note_id=note_id,
                    norm_pitch14=norm,
                    real_pitch14=pitch,
                    finger=finger,
                    is_attack=is_attack,
                )
            )
        self._flat_cache[cache_key] = flats
        return flats

    def collapse_held_continuations(self, seq: Sequence[FlatNote]) -> List[FlatNote]:
        out: List[FlatNote] = []
        seen: set[int] = set()
        for item in seq:
            if item.note_id in seen and not item.is_attack:
                # This is the same original note continuing into another event.
                # It constrains hand position through the HandPlan, but it is not
                # a repeated attack and should not incur arpeggio transition cost.
                continue
            out.append(item)
            seen.add(item.note_id)
        return out

    def known_fingering_sequence_cost_for_hand(self, flats: Sequence[FlatNote], hand: str) -> float:
        old_hand = self._cost_hand
        self._cost_hand = "left" if self._is_left(hand) else "right"
        try:
            return self.known_fingering_sequence_cost(flats)
        finally:
            self._cost_hand = old_hand

    def known_fingering_sequence_cost(self, flats: Sequence[FlatNote]) -> float:
        seq = self.collapse_held_continuations(flats)
        if len(seq) <= 1:
            return 0.0
        notes = [x.norm_pitch14 for x in seq]
        fingers = [x.finger for x in seq]
        if len(seq) == 2:
            return self.transition_cost(notes[0], notes[0], notes[1], fingers[0], fingers[0], fingers[1])
        total = self.transition_cost(notes[0], notes[0], notes[1], fingers[0], fingers[0], fingers[1])
        for i in range(2, len(seq)):
            total += self.transition_cost(notes[i - 2], notes[i - 1], notes[i], fingers[i - 2], fingers[i - 1], fingers[i])
        return total

    def hand_sequence_cost(self, plans: Sequence[HandPlan]) -> float:
        hand = next((p.hand for p in plans if not p.is_empty), "right")
        key = tuple([hash(hand)] + [id(p) for p in plans])
        cached = self._seq_cost_cache.get(key)
        if cached is not None:
            return cached
        flats: List[FlatNote] = []
        for plan in plans:
            flats.extend(self.flatten_hand_plan(plan))
        cost = self.known_fingering_sequence_cost_for_hand(flats, hand)
        self._seq_cost_cache[key] = cost
        return cost

    def hand_pair_bridge_cost(self, prev: HandPlan, curr: HandPlan) -> float:
        if prev.is_empty and curr.is_empty:
            return 0.0
        if prev.is_empty or curr.is_empty:
            return self.config.empty_hand_entry_penalty
        total = self.hand_sequence_cost([prev, curr])
        inside = self.hand_sequence_cost([prev]) + self.hand_sequence_cost([curr])
        bridge = max(0.0, total - inside)
        return (self.config.arpeggio_transition_weight * bridge + self.wrist_mean_cost(prev, curr) + self.finger_pair_motion_cost(prev, curr))

    def hand_triple_increment_cost(self, prevprev: HandPlan, prev: HandPlan, curr: HandPlan) -> float:
        if prev.is_empty and curr.is_empty:
            return 0.0
        if curr.is_empty:
            return self.config.empty_hand_entry_penalty if not prev.is_empty else 0.0
        total_abc = self.hand_sequence_cost([prevprev, prev, curr])
        total_ab = self.hand_sequence_cost([prevprev, prev])
        inside_c = self.hand_sequence_cost([curr])
        increment = max(0.0, total_abc - total_ab - inside_c)
        return (self.config.arpeggio_transition_weight * increment + self.wrist_mean_cost(prev, curr) + self.finger_window_motion_cost(prevprev, prev, curr))

    def position_transition_cost(
        self,
        prev: Optional[HandPosition],
        curr: Optional[HandPosition],
    ) -> float:
        """Neutral movement cost between two estimated hand positions.

        This cost uses wrist x/y, span change and common-finger movement.
        It deliberately does not know about special thumb/finger crossing
        cases; those belong in melodic transition cost, not in position.
        """
        if prev is None and curr is None:
            return 0.0
        if prev is None or curr is None:
            return self.config.empty_hand_entry_penalty

        wrist_x_cost = self.config.wrist_lateral_transition_weight * abs(curr.wrist - prev.wrist)
        wrist_y_cost = self.config.wrist_depth_transition_weight * abs(curr.wrist_depth - prev.wrist_depth)
        span_cost = self.config.span_change_weight * abs(curr.span - prev.span)

        finger_cost = 0.0
        for finger in set(prev.finger_positions).intersection(curr.finger_positions):
            px, py = prev.finger_positions[finger]
            cx, cy = curr.finger_positions[finger]
            weight = self.config.finger_motion_finger_weight.get(finger, 1.0)
            finger_cost += weight * (
                self.config.finger_lateral_transition_weight * abs(cx - px)
                + self.config.finger_depth_transition_weight * abs(cy - py)
            )

        return wrist_x_cost + wrist_y_cost + span_cost + finger_cost

    def wrist_mean_cost(self, prev: HandPlan, curr: HandPlan) -> float:
        # Kept under the old name because the rest of the bimanual DP calls it
        # as a small auxiliary movement term.  Internally it now uses the
        # neutral 2D position cost rather than just |wrist_x|.
        return self.config.wrist_mean_transition_weight * self.position_transition_cost(
            prev.position, curr.position
        )

    def plan_finger_positions(self, plan: HandPlan) -> Dict[int, Tuple[float, float, int, bool, int]]:
        records: Dict[int, Tuple[float, float, int, bool, int]] = {}
        for note_id, pitch, finger, is_attack, onset in zip(plan.note_ids, plan.pitch14s, plan.fingers, plan.attack_flags, plan.onsets):
            records[finger] = (self.normalized_x(pitch, plan.hand), self.key_depth(pitch), int(note_id), bool(is_attack), int(onset))
        return records

    def finger_distance(self, a: Tuple[float, float, int, bool, int], b: Tuple[float, float, int, bool, int]) -> float:
        x0, y0, id0, _, _ = a
        x1, y1, id1, attack1, _ = b
        if id0 == id1 and not attack1:
            return 0.0
        return abs(x1 - x0) + self.config.finger_depth_transition_weight * abs(y1 - y0)

    def finger_pair_motion_cost(self, prev: HandPlan, curr: HandPlan) -> float:
        if prev.is_empty or curr.is_empty:
            return 0.0
        p0 = self.plan_finger_positions(prev)
        p1 = self.plan_finger_positions(curr)
        cost = 0.0
        for finger in set(p0).intersection(p1):
            a = p0[finger]
            b = p1[finger]
            dist = self.finger_distance(a, b)
            if dist <= 0:
                continue
            elapsed = max(1, abs(b[4] - a[4]))
            weight = self.config.finger_motion_finger_weight.get(finger, 1.0)
            velocity = dist / elapsed
            cost += self.config.finger_motion_weight * weight * dist
            limit = self.config.finger_velocity_limit.get(finger, 6.0)
            if velocity > limit:
                cost += self.config.finger_velocity_weight * weight * (velocity - limit) ** 2
        return cost

    def finger_window_motion_cost(self, a: HandPlan, b: HandPlan, c: HandPlan) -> float:
        cost = self.finger_pair_motion_cost(a, b) + self.finger_pair_motion_cost(b, c)
        pos_maps = [self.plan_finger_positions(p) for p in (a, b, c)]
        for finger in self.FINGERS:
            if finger in pos_maps[0] and finger not in pos_maps[1] and finger in pos_maps[2]:
                start = pos_maps[0][finger]
                end = pos_maps[2][finger]
                elapsed = max(1, abs(end[4] - start[4]))
                if elapsed <= self.config.finger_skip_window_units:
                    dist = self.finger_distance(start, end)
                    if dist <= 0:
                        continue
                    weight = self.config.finger_motion_finger_weight.get(finger, 1.0)
                    velocity = dist / elapsed
                    cost += self.config.finger_skip_weight * self.config.finger_motion_weight * weight * dist
                    limit = self.config.finger_velocity_limit.get(finger, 6.0)
                    if velocity > limit:
                        cost += self.config.finger_skip_weight * self.config.finger_velocity_weight * weight * (velocity - limit) ** 2
        return cost

    def held_assignment_consistency_cost(self, prev: EventCandidate, curr: EventCandidate) -> float:
        if not self.config.enforce_held_note_consistency:
            return 0.0
        common = set(prev.assignment).intersection(curr.assignment)
        for note_id in common:
            if prev.assignment[note_id] != curr.assignment[note_id]:
                return INF
        return 0.0

    def event_pair_transition_cost(self, prev: EventCandidate, curr: EventCandidate) -> float:
        key = (id(prev), id(curr))
        cached = self._pair_cost_cache.get(key)
        if cached is not None:
            return cached
        consistency = self.held_assignment_consistency_cost(prev, curr)
        if consistency >= INF:
            self._pair_cost_cache[key] = INF
            return INF
        cost = (
            consistency
            + self.hand_pair_bridge_cost(prev.left, curr.left)
            + self.hand_pair_bridge_cost(prev.right, curr.right)
        )
        self._pair_cost_cache[key] = cost
        return cost

    def event_triple_transition_cost(
        self,
        prevprev: EventCandidate,
        prev: EventCandidate,
        curr: EventCandidate,
    ) -> float:
        key = (id(prevprev), id(prev), id(curr))
        cached = self._triple_cost_cache.get(key)
        if cached is not None:
            return cached
        consistency = self.held_assignment_consistency_cost(prev, curr)
        if consistency >= INF:
            self._triple_cost_cache[key] = INF
            return INF
        cost = (
            consistency
            + self.hand_triple_increment_cost(prevprev.left, prev.left, curr.left)
            + self.hand_triple_increment_cost(prevprev.right, prev.right, curr.right)
        )
        self._triple_cost_cache[key] = cost
        return cost

    # Compatibility wrapper for older callers.
    def event_transition_cost(self, prev: EventCandidate, curr: EventCandidate) -> float:
        return self.event_pair_transition_cost(prev, curr)

    def hand_transition_cost(self, prev: HandPlan, curr: HandPlan) -> float:
        return self.hand_pair_bridge_cost(prev, curr)

    def _is_left(self, hand: str) -> bool:
        return hand.lower().strip() in {"left", "lh", "l", "왼손"}
