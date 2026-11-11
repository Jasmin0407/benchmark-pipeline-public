"""Opt-in, clock-explicit diagnostic summaries for benchmark sampling.

The diagnostics deliberately do not repair, resample, interpolate or reinterpret
production CPU/RSS metrics. Every returned duration is derived from absolute
perf_counter_ns coordinates within one Python process.

A sample's maximum supported interval is capped at 3 nominal sample periods:
otherwise a single sample arriving after a multi-second stall could falsely
claim complete coverage. This is a conservative engineering *diagnostic*, not
an estimate of the true underlying utilization over unsampled time.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Optional, Sequence


def _finite_number(value: Any) -> bool:
    try:
        return not isinstance(value, bool) and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def analyze_sampler(
    *,
    sample_times_ns: Sequence[int],
    sample_values: Sequence[float],
    window_start_ns: Optional[int],
    window_end_ns: Optional[int],
    target_hz: float,
    interval_s: Optional[Sequence[float]] = None,
    shared_clock: bool = True,
) -> Dict[str, Any]:
    """Evaluate clock alignment and gap-aware coverage of raw samples.

    CPU samples represent *preceding* intervals (`interval_s`); RSS points
    represent instantaneous observations with nominal backward support. Each
    supported interval is limited to 3 expected sample periods. Coverage is
    the union of supported intervals intersected with [window_start, window_end).
    No interpolation is performed. Invalid inputs return explicit flags.
    """
    result: Dict[str, Any] = {
        "coverage_valid": False,
        "coverage_fraction": None,
        "coverage_status": "unavailable",
        "reason": None,
        "n_raw": len(sample_times_ns),
        "n_valid_in_window": 0,
        "n_invalid": 0,
        "n_outside_window": 0,
        "expected_n_approx": None,
        "first_to_last_span_s": None,
        "max_gap_s": None,
        "median_interval_s": None,
        "n_large_gaps": None,
        "nominal_interval_s": None,
        "max_supported_interval_s": None,
        "covered_s": None,
        "window_duration_s": None,
        "clock": "perf_counter_ns",
        "method": "bounded_interval_union_no_interpolation",
    }
    if not shared_clock:
        result["reason"] = "different_or_unverified_clock_origins"
        return result
    if not (isinstance(window_start_ns, int) and not isinstance(window_start_ns, bool)
            and isinstance(window_end_ns, int) and not isinstance(window_end_ns, bool)
            and window_end_ns > window_start_ns):
        result["reason"] = "invalid_inference_window"
        return result
    if not _finite_number(target_hz) or float(target_hz) <= 0:
        result["reason"] = "invalid_target_hz"
        return result
    if len(sample_times_ns) != len(sample_values) or (
        interval_s is not None and len(interval_s) != len(sample_times_ns)
    ):
        result["reason"] = "sample_lengths_mismatch"
        return result

    nominal_ns = 1e9 / float(target_hz)
    max_support_ns = 3.0 * nominal_ns
    result["nominal_interval_s"] = nominal_ns / 1e9
    result["max_supported_interval_s"] = max_support_ns / 1e9
    result["window_duration_s"] = (window_end_ns - window_start_ns) / 1e9
    result["expected_n_approx"] = round((window_end_ns - window_start_ns) / nominal_ns)

    # Do not sort: a nonmonotonic time series indicates a broken event trace.
    if any(not isinstance(t, int) or isinstance(t, bool) for t in sample_times_ns):
        result["reason"] = "invalid_sample_timestamp_type"
        return result
    if any(b <= a for a, b in zip(sample_times_ns, sample_times_ns[1:])):
        result["reason"] = "nonmonotonic_or_duplicate_sample_timestamps"
        return result

    overlap_intervals = []
    accepted_times = []
    invalid = 0
    outside = 0
    prev_t = None
    for index, (t, value) in enumerate(zip(sample_times_ns, sample_values)):
        if not _finite_number(value):
            invalid += 1
            prev_t = t
            continue
        if interval_s is not None:
            if not _finite_number(interval_s[index]) or interval_s[index] < 0:
                invalid += 1
                prev_t = t
                continue
            preceding_ns = float(interval_s[index]) * 1e9
        else:
            preceding_ns = nominal_ns if prev_t is None else float(t - prev_t)
        prev_t = t
        a = max(float(window_start_ns), float(t) - min(max_support_ns, preceding_ns))
        b = min(float(window_end_ns), float(t))
        if b <= a:
            outside += 1
            continue
        accepted_times.append(t)
        overlap_intervals.append((a, b))

    result["n_valid_in_window"] = len(accepted_times)
    result["n_invalid"] = invalid
    result["n_outside_window"] = outside
    if len(accepted_times) > 1:
        dt_ns = [b - a for a, b in zip(accepted_times, accepted_times[1:])]
        result["first_to_last_span_s"] = (accepted_times[-1] - accepted_times[0]) / 1e9
        result["median_interval_s"] = statistics.median(dt_ns) / 1e9
        result["n_large_gaps"] = sum(d > max_support_ns for d in dt_ns)
    elif accepted_times:
        result["first_to_last_span_s"] = 0.0
        result["n_large_gaps"] = 0
    else:
        result["n_large_gaps"] = 0

    # Include boundary gaps; they are the reason sample-span alone is misleading.
    anchors = [window_start_ns, *[min(max(t, window_start_ns), window_end_ns) for t in accepted_times], window_end_ns]
    result["max_gap_s"] = max((b - a for a, b in zip(anchors, anchors[1:])), default=0) / 1e9
    total_ns = 0.0
    union_end: Optional[float] = None
    for a, b in overlap_intervals:
        if union_end is None or a > union_end:
            total_ns += b - a
            union_end = b
        elif b > union_end:
            total_ns += b - union_end
            union_end = b
    covered_s = total_ns / 1e9
    coverage = min(1.0, covered_s / result["window_duration_s"])
    result["covered_s"] = covered_s
    result["coverage_fraction"] = coverage
    result["coverage_valid"] = True
    result["coverage_status"] = (
        "adequate" if coverage >= 0.95 and result["max_gap_s"] <= max_support_ns / 1e9
        else "incomplete"
    )
    if invalid:
        result["coverage_status"] = "incomplete"
    if not accepted_times:
        result["coverage_valid"] = False
        result["coverage_status"] = "unavailable"
        result["reason"] = "no_usable_samples_in_window"
    return result


def build_measurement_diagnostics(
    *,
    events_ns: Dict[str, int],
    cpu_snapshot: Dict[str, Any],
    memory_snapshot: Dict[str, Any],
    sample_hz: float,
    device: str,
    energy_available: Optional[bool],
) -> Dict[str, Any]:
    """Assemble a standalone diagnostics namespace; never change normal metrics."""
    start = events_ns.get("inference_start")
    end = events_ns.get("inference_end")
    clock_verified = isinstance(start, int) and isinstance(end, int) and end > start
    cpu_raw = cpu_snapshot.get("sample_times_ns") or []
    cpu_values = cpu_snapshot.get("cpu_pct") or []
    cpu_intervals = cpu_snapshot.get("intervals_s") or []
    mem_raw = memory_snapshot.get("sample_times_ns") or []
    mem_values = memory_snapshot.get("rss_bytes") or []
    cpu_quality = analyze_sampler(
        sample_times_ns=cpu_raw, sample_values=cpu_values,
        window_start_ns=start, window_end_ns=end, target_hz=sample_hz,
        interval_s=cpu_intervals, shared_clock=clock_verified and cpu_snapshot.get("clock") == "perf_counter_ns",
    )
    rss_quality = analyze_sampler(
        sample_times_ns=mem_raw, sample_values=mem_values,
        window_start_ns=start, window_end_ns=end, target_hz=sample_hz,
        shared_clock=clock_verified and memory_snapshot.get("clock") == "perf_counter_ns",
    )
    return {
        "version": 1,
        "enabled": True,
        "device": str(device),
        "clock": "perf_counter_ns",
        "events_ns": dict(events_ns),
        "cpu": {"quality": cpu_quality, "raw": cpu_snapshot},
        "rss": {"quality": rss_quality, "raw": memory_snapshot},
        "energy": {
            "available": energy_available,
            "loop_window_captured": "energy_start" in events_ns and "energy_end" in events_ns,
            "scope": "energy_inference_loop_excludes_counter_reads",
        },
        "notes": [
            "Diagnostic coverage is gap-aware and does not interpolate missing utilization.",
            "CPU percent covers preceding intervals; CPU audit in normal metrics covers the whole resource pass.",
            "Timing, resource and energy inference passes are distinct and not directly time-identical.",
        ],
    }
