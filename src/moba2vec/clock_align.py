"""Two-clock pause alignment using CHAT_MESSAGE_PAUSED, death anchors, and PAVA (D2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PauseInterval:
    """One pause window in demo-tick coordinates alongside frozen game time."""

    pause_tick: float
    unpause_tick: float
    game_time: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.unpause_tick - self.pause_tick)


@dataclass(frozen=True)
class ClockAlignment:
    """Step-function mapping from demo-tick time to synchronized game time."""

    tick_at_horn: float
    game_start: float
    pause_intervals: tuple[PauseInterval, ...]
    segment_starts_tick: tuple[float, ...]
    segment_offsets: tuple[float, ...]
    max_death_error_s: float
    p99_death_error_s: float
    num_death_anchors: int
    passed_audit: bool

    def offset_at_tick(self, tick_t: float) -> float:
        """Return cumulative pause offset Omega(tick_t) at demo-tick time."""
        offset = self.segment_offsets[0]
        for start_tick, seg_offset in zip(
            self.segment_starts_tick[1:], self.segment_offsets[1:], strict=True
        ):
            if tick_t >= start_tick:
                offset = seg_offset
            else:
                break
        return offset

    def tick_to_game(self, tick_t: float) -> float:
        """Convert demo-tick timestamp to game time (negative before horn)."""
        return (tick_t - self.tick_at_horn) - self.offset_at_tick(tick_t)

    def cl_to_game(self, cl_t: float) -> float:
        """Convert combat-log timestamp to game time (negative before horn)."""
        return cl_t - self.game_start

    def is_in_pause(self, tick_t: float) -> bool:
        """Return True if demo-tick time falls strictly inside a pause window."""
        return any(p.pause_tick <= tick_t < p.unpause_tick for p in self.pause_intervals)


def pava_non_decreasing(
    values: list[float],
    weights: list[float] | None = None,
) -> list[float]:
    """Pool Adjacent Violators Algorithm (PAVA) enforcing non-decreasing order."""
    if not values:
        return []
    w = [1.0] * len(values) if weights is None else list(weights)
    if len(w) != len(values):
        raise ValueError("values and weights must have the same length")

    # Each block stores [weighted_sum, total_weight, count].
    blocks: list[list[float]] = []
    for val, wt in zip(values, w, strict=True):
        wt_pos = max(wt, 1e-6)
        blocks.append([val * wt_pos, wt_pos, 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean:
                break
            merged_sum = blocks[-2][0] + blocks[-1][0]
            merged_wt = blocks[-2][1] + blocks[-1][1]
            merged_cnt = blocks[-2][2] + blocks[-1][2]
            blocks.pop()
            blocks[-1] = [merged_sum, merged_wt, merged_cnt]

    out: list[float] = []
    for b_sum, b_wt, b_cnt in blocks:
        mean = b_sum / b_wt
        out.extend([mean] * int(round(b_cnt)))
    return out


def _pair_pause_events(
    pause_events: list[tuple[float, str, float]],
) -> list[PauseInterval]:
    """Pair CHAT_MESSAGE_PAUSED and CHAT_MESSAGE_UNPAUSED into PauseInterval objects."""
    ordered = sorted(pause_events, key=lambda x: x[0])
    intervals: list[PauseInterval] = []
    open_pause: tuple[float, float] | None = None
    for tick_t, ev_type, game_t in ordered:
        if ev_type == "CHAT_MESSAGE_PAUSED":
            if open_pause is None:
                open_pause = (tick_t, game_t)
        elif ev_type == "CHAT_MESSAGE_UNPAUSED":
            if open_pause is not None:
                p_tick, p_game = open_pause
                if tick_t > p_tick:
                    intervals.append(
                        PauseInterval(pause_tick=p_tick, unpause_tick=tick_t, game_time=p_game)
                    )
                open_pause = None
    return intervals


def _segment_index(tick_t: float, segment_starts: list[float]) -> int:
    idx = 0
    for i in range(1, len(segment_starts)):
        if tick_t >= segment_starts[i]:
            idx = i
        else:
            break
    return idx


def fit_clock_alignment(
    tick_at_horn: float,
    game_start: float,
    pause_events: list[tuple[float, str, float]],
    chatevent_anchors: list[tuple[float, float]],
    st_deaths: list[tuple[int, float]],
    cl_deaths: list[tuple[int, float]],
    *,
    max_allowed_error_s: float = 1.0,
) -> ClockAlignment:
    """Fit monotone step offset Omega(tick_t) and audit residual death errors.

    Parameters
    ----------
    pause_events:
        List of ``(tick_t, event_type, game_t)`` for PAUSED / UNPAUSED chat events.
    chatevent_anchors:
        List of ``(tick_t, game_t)`` pairs from chat events (carrying both clocks).
    st_deaths:
        List of ``(pid, tick_t)`` when hero ``pid`` incremented ``Deaths`` in ``st``.
    cl_deaths:
        List of ``(pid, cl_t)`` for ``DOTA_COMBATLOG_DEATH`` of non-illusion heroes.
    """
    intervals = _pair_pause_events(pause_events)
    seg_starts: list[float] = [-1e12] + [p.unpause_tick for p in intervals]
    num_segs = len(seg_starts)

    # Prior offset estimate from exact pause durations.
    prior_offsets: list[float] = [0.0]
    cum = 0.0
    for p in intervals:
        cum += p.duration_s
        prior_offsets.append(cum)

    # Refine per-segment offsets using chatevent anchors (millisecond accurate on both clocks).
    seg_obs: list[list[float]] = [[] for _ in range(num_segs)]
    for tick_t, game_t in chatevent_anchors:
        if any(p.pause_tick <= tick_t < p.unpause_tick for p in intervals):
            continue
        s_idx = _segment_index(tick_t, seg_starts)
        obs_offset = (tick_t - tick_at_horn) - game_t
        if obs_offset >= -2.0:
            seg_obs[s_idx].append(obs_offset)

    raw_offsets: list[float] = [0.0]
    weights: list[float] = [1e6]  # Anchor segment 0 strictly at 0.0
    for s_idx in range(1, num_segs):
        if seg_obs[s_idx]:
            raw_offsets.append(float(np.median(seg_obs[s_idx])))
            weights.append(float(len(seg_obs[s_idx])))
        else:
            raw_offsets.append(prior_offsets[s_idx])
            weights.append(1.0)

    # Enforce monotonicity 0 = Omega_0 <= Omega_1 <= ... <= Omega_P via PAVA.
    fitted = pava_non_decreasing(raw_offsets, weights)
    fitted[0] = 0.0
    fitted = [max(0.0, v) for v in fitted]

    prelim = ClockAlignment(
        tick_at_horn=tick_at_horn,
        game_start=game_start,
        pause_intervals=tuple(intervals),
        segment_starts_tick=tuple(seg_starts),
        segment_offsets=tuple(fitted),
        max_death_error_s=0.0,
        p99_death_error_s=0.0,
        num_death_anchors=0,
        passed_audit=True,
    )

    # Independent audit: pair st.Deaths increments with nearest cl hero death per pid.
    # Nearest-match naturally skips extra Aegis resurrections in cl that do not increment st.Deaths.
    cl_by_pid: dict[int, list[float]] = {}
    for pid, cl_t in cl_deaths:
        cl_by_pid.setdefault(pid, []).append(prelim.cl_to_game(cl_t))

    errors: list[float] = []
    for pid, tick_t in st_deaths:
        candidates = cl_by_pid.get(pid)
        if not candidates:
            continue
        st_game_t = prelim.tick_to_game(tick_t)
        err = min(abs(st_game_t - cg_t) for cg_t in candidates)
        errors.append(err)

    if errors:
        max_err = float(max(errors))
        p99_err = float(np.percentile(errors, 99))
    else:
        max_err = 0.0
        p99_err = 0.0

    # Account for 1 Hz quantization jitter in `st` (up to ~1.05 s) via explicit threshold.
    passed = max_err <= max_allowed_error_s

    return ClockAlignment(
        tick_at_horn=tick_at_horn,
        game_start=game_start,
        pause_intervals=tuple(intervals),
        segment_starts_tick=tuple(seg_starts),
        segment_offsets=tuple(fitted),
        max_death_error_s=round(max_err, 4),
        p99_death_error_s=round(p99_err, 4),
        num_death_anchors=len(errors),
        passed_audit=passed,
    )
