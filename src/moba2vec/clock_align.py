"""Two-clock pause alignment using CHAT_MESSAGE_PAUSED, death anchors, and PAVA (D2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CAUSAL_V2_MIN_DIFF_S: float = -0.15
CAUSAL_V2_MAX_DIFF_S: float = 1.10
CAUSAL_V2_CENTER_S: float = 0.475
CAUSAL_V2_HALF_WIDTH_S: float = 0.625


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
    audit_mode: str = "symmetric"
    n_wraith_delay_excluded: int = 0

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


def _subsample_cl_offset_anchors(
    anchors: Sequence[tuple[float, float]],
    *,
    bin_s: float = 1.0,
    jump_threshold_s: float = 0.25,
) -> list[tuple[float, float]]:
    """Deduplicate/subsample (cl_t, raw_minus_ts) anchors by 1s bins while preserving jumps."""
    if not anchors:
        return []
    ordered = sorted(anchors, key=lambda x: x[0])
    kept: list[tuple[float, float]] = [ordered[0]]
    prev_raw = ordered[0]
    for cur in ordered[1:]:
        last_kept = kept[-1]
        if abs(cur[1] - last_kept[1]) >= jump_threshold_s:
            # Preserve exact pre-jump timestamp so pause changepoint is tightly bracketed.
            if prev_raw != last_kept:
                kept.append(prev_raw)
            kept.append(cur)
        elif (cur[0] - last_kept[0]) >= bin_s:
            kept.append(cur)
        prev_raw = cur
    if kept[-1] != ordered[-1]:
        kept.append(ordered[-1])
    return kept


def _merge_pause_intervals(
    intervals: list[PauseInterval],
    *,
    gap_tol_s: float = 0.5,
) -> list[PauseInterval]:
    """Sort and merge overlapping or near-adjacent pause intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda p: (p.pause_tick, p.unpause_tick))
    merged: list[PauseInterval] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if cur.pause_tick <= prev.unpause_tick + gap_tol_s:
            merged[-1] = PauseInterval(
                pause_tick=prev.pause_tick,
                unpause_tick=max(prev.unpause_tick, cur.unpause_tick),
                game_time=prev.game_time,
            )
        else:
            merged.append(cur)
    return merged


def fit_clock_alignment(
    tick_at_horn: float,
    game_start: float,
    pause_events: list[tuple[float, str, float]],
    chatevent_anchors: list[tuple[float, float]],
    st_deaths: list[tuple[int, float]],
    cl_deaths: list[tuple[int, float]],
    *,
    max_allowed_error_s: float = 1.0,
    cl_offset_anchors: Sequence[tuple[float, float]] | None = None,
    audit_mode: str = "symmetric",
    excluded_cl_death_times: Sequence[tuple[int, float]] | None = None,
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
    cl_offset_anchors:
        Optional sequence of ``(cl_t, timestampRaw - timestamp)`` pairs from combat log
        events giving millisecond-accurate cumulative pause offsets even for unlogged pauses.
    audit_mode:
        ``"symmetric"`` (v1 default: ``|st - cl| <= max_allowed_error_s``) or
        ``"causal_v2"`` (asymmetric causal window ``st - cl in [-0.15, +1.10]`` s).
    excluded_cl_death_times:
        Optional sequence of ``(pid, cl_t)`` timestamps for Wraith King Aghanim's Wraith
        Delay deaths excluded from the max-error quarantine trigger.
    """
    if audit_mode not in ("symmetric", "causal_v2"):
        raise ValueError(
            f"Unsupported audit_mode: {audit_mode!r} (expected 'symmetric'/'causal_v2')"
        )

    logged_intervals = _pair_pause_events(pause_events)
    # Ignore pre-horn pauses when building post-horn offset segments so Omega(tick_at_horn) == 0.
    pre_horn_logged = sorted(
        [p for p in logged_intervals if p.unpause_tick <= tick_at_horn],
        key=lambda p: p.pause_tick,
    )
    post_horn_logged = sorted(
        [p for p in logged_intervals if p.unpause_tick > tick_at_horn],
        key=lambda p: p.pause_tick,
    )

    subsampled_cl: list[tuple[float, float]] = (
        _subsample_cl_offset_anchors(cl_offset_anchors) if cl_offset_anchors else []
    )
    d_horn = 0.0
    if subsampled_cl:
        pre_or_at_horn = [(cl_t, off) for cl_t, off in subsampled_cl if cl_t <= game_start + 0.5]
        post_horn_cl = [(cl_t, off) for cl_t, off in subsampled_cl if cl_t > game_start + 0.5]
        if pre_or_at_horn:
            last_pre_cl_t, _ = pre_or_at_horn[-1]
            last_pre_g_t = last_pre_cl_t - game_start
            d_horn = float(max(off for _, off in pre_or_at_horn))
            # Add logged pre-horn pauses occurring strictly after the last pre-horn cl event.
            for i_p, p in enumerate(pre_horn_logged):
                later_pre_dur = sum(q.duration_s for q in pre_horn_logged[i_p + 1 :])
                p_tick_g_t = (p.unpause_tick - tick_at_horn) + later_pre_dur
                if p_tick_g_t > last_pre_g_t + 0.05:
                    d_horn += p.duration_s
        elif post_horn_cl:
            first_cl_t, first_off = post_horn_cl[0]
            first_g_t = first_cl_t - game_start
            prior_post_logged_dur = 0.0
            for p in post_horn_logged:
                p_g_t = (
                    p.game_time
                    if p.game_time > 0.0
                    else (p.pause_tick - tick_at_horn - prior_post_logged_dur)
                )
                if p_g_t <= first_g_t + 0.05:
                    prior_post_logged_dur += p.duration_s
            first_post_pause_tick = (
                post_horn_logged[0].pause_tick if post_horn_logged else float("inf")
            )
            seg0_chat_offsets = [
                (t_c - tick_at_horn) - g_c
                for t_c, g_c in chatevent_anchors
                if g_c > 0.0
                and t_c < first_post_pause_tick
                and not any(p.pause_tick <= t_c < p.unpause_tick for p in logged_intervals)
                and ((t_c - tick_at_horn) - g_c) >= -2.0
            ]
            seg0_unlogged_off = (
                max(0.0, float(np.median(seg0_chat_offsets))) if seg0_chat_offsets else 0.0
            )
            d_horn = max(0.0, first_off - prior_post_logged_dur - seg0_unlogged_off)

    unlogged_intervals: list[PauseInterval] = []
    if subsampled_cl:
        prev_g_t = 0.0
        last_anchored_omega = 0.0
        for cl_t, off in subsampled_cl:
            g_t = cl_t - game_start
            if g_t <= 0.0:
                continue
            omega = max(0.0, off - d_horn)
            if omega - last_anchored_omega >= 1.0:
                jump = omega - last_anchored_omega
                g_pause = 0.5 * (prev_g_t + g_t)
                est_pause_tick = tick_at_horn + g_pause + last_anchored_omega
                est_unpause_tick = tick_at_horn + g_pause + omega
                matched = False
                for p in post_horn_logged:
                    tick_close = abs(p.unpause_tick - est_unpause_tick) <= max(5.0, jump + 2.0)
                    tick_overlap = (
                        est_pause_tick <= p.unpause_tick + 2.0
                        and p.pause_tick - 2.0 <= est_unpause_tick
                    )
                    game_close = p.game_time > 0.0 and (prev_g_t - 2.0) <= p.game_time <= (
                        g_t + 2.0
                    )
                    if tick_close or tick_overlap or game_close:
                        matched = True
                        break
                if not matched:
                    unlogged_intervals.append(
                        PauseInterval(
                            pause_tick=est_pause_tick,
                            unpause_tick=est_unpause_tick,
                            game_time=g_pause,
                        )
                    )
                last_anchored_omega = omega
            prev_g_t = g_t

    post_horn_intervals = _merge_pause_intervals(post_horn_logged + unlogged_intervals)
    all_intervals = _merge_pause_intervals(pre_horn_logged + post_horn_intervals)

    seg_starts: list[float] = [-1e12] + [p.unpause_tick for p in post_horn_intervals]
    num_segs = len(seg_starts)

    # Prior offset estimate from exact post-horn pause durations.
    prior_offsets: list[float] = [0.0]
    cum = 0.0
    for p in post_horn_intervals:
        cum += p.duration_s
        prior_offsets.append(cum)

    # Refine per-segment offsets using chatevent & combat-log offset anchors.
    seg_obs: list[list[float]] = [[] for _ in range(num_segs)]
    for tick_t, game_t in chatevent_anchors:
        if any(p.pause_tick <= tick_t < p.unpause_tick for p in all_intervals):
            continue
        # Filter bogus pb.time == 0.0 chat anchors emitted well after horn.
        if game_t <= 0.0 and tick_t > tick_at_horn + 5.0:
            continue
        s_idx = _segment_index(tick_t, seg_starts)
        obs_offset = (tick_t - tick_at_horn) - game_t
        if obs_offset >= -2.0:
            seg_obs[s_idx].append(obs_offset)

    if subsampled_cl:
        for cl_t, off in subsampled_cl:
            g_t = cl_t - game_start
            if g_t <= 0.0:
                continue
            omega = max(0.0, off - d_horn)
            est_tick_t = tick_at_horn + g_t + omega
            s_idx = _segment_index(est_tick_t, seg_starts)
            if s_idx >= 1:
                seg_obs[s_idx].append(omega)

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
        pause_intervals=tuple(all_intervals),
        segment_starts_tick=tuple(seg_starts),
        segment_offsets=tuple(fitted),
        max_death_error_s=0.0,
        p99_death_error_s=0.0,
        num_death_anchors=0,
        passed_audit=True,
        audit_mode=audit_mode,
        n_wraith_delay_excluded=0,
    )

    # Independent audit: pair st.Deaths increments with nearest cl hero death per pid.
    # Nearest-match naturally skips extra Aegis resurrections in cl that do not increment st.Deaths.
    cl_by_pid: dict[int, list[float]] = {}
    for pid, cl_t in cl_deaths:
        cl_by_pid.setdefault(pid, []).append(prelim.cl_to_game(cl_t))

    excl_by_pid: dict[int, list[float]] = {}
    if excluded_cl_death_times:
        for pid, excl_cl_t in excluded_cl_death_times:
            excl_by_pid.setdefault(pid, []).append(prelim.cl_to_game(excl_cl_t))

    abs_errors: list[float] = []
    signed_diffs: list[float] = []
    n_wraith_excluded = 0

    for pid, tick_t in st_deaths:
        candidates = cl_by_pid.get(pid)
        if not candidates:
            continue
        st_game_t = prelim.tick_to_game(tick_t)
        if audit_mode == "causal_v2":
            best_cg_t = min(
                candidates, key=lambda cg_t: abs((st_game_t - cg_t) - CAUSAL_V2_CENTER_S)
            )
        else:
            best_cg_t = min(candidates, key=lambda cg_t: abs(st_game_t - cg_t))

        excl_times = excl_by_pid.get(pid)
        if excl_times and any(
            abs(st_game_t - et) <= 10.0 or abs(best_cg_t - et) <= 1.0 for et in excl_times
        ):
            n_wraith_excluded += 1
            continue

        s_diff = st_game_t - best_cg_t
        signed_diffs.append(s_diff)
        abs_errors.append(abs(s_diff))

    if abs_errors:
        max_err = float(max(abs_errors))
        p99_err = float(np.percentile(abs_errors, 99))
    else:
        max_err = 0.0
        p99_err = 0.0

    if audit_mode == "causal_v2":
        passed = all(CAUSAL_V2_MIN_DIFF_S <= d <= CAUSAL_V2_MAX_DIFF_S for d in signed_diffs)
    else:
        # Account for 1 Hz quantization jitter in `st` via explicit symmetric threshold.
        passed = max_err <= max_allowed_error_s

    return ClockAlignment(
        tick_at_horn=tick_at_horn,
        game_start=game_start,
        pause_intervals=tuple(all_intervals),
        segment_starts_tick=tuple(seg_starts),
        segment_offsets=tuple(fitted),
        max_death_error_s=round(max_err, 4),
        p99_death_error_s=round(p99_err, 4),
        num_death_anchors=len(abs_errors),
        passed_audit=passed,
        audit_mode=audit_mode,
        n_wraith_delay_excluded=n_wraith_excluded,
    )
