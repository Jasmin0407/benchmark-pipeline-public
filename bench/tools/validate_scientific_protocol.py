"""Scientific gate for Phase 3-8 benchmark outputs (read-only)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median, stdev
from typing import Any, Iterable

from bench.tools.validate_phase3_diagnostics import validate_device as validate_phase3


def check_device(data: dict[str, Any]) -> dict[str, Any]:
    """Validate invariants; distinguish broken instrumentation from warnings."""
    problems: list[str] = []
    warnings: list[str] = []
    phase3 = validate_phase3(data)
    problems.extend(phase3["errors"])
    warnings.extend(phase3["warnings"])
    events = (data.get("diagnostics") or {}).get("events_ns") or {}
    timing = data.get("timing_ms") or {}
    config = data.get("config") or {}
    repeats = ((config.get("run") or {}).get("repeats"))
    if repeats is not None and len(timing.get("samples") or []) != repeats:
        problems.append("timing_samples_not_equal_run_repeats")
    if timing.get("mean") is None or float(timing.get("mean") or 0) <= 0:
        problems.append("invalid_latency_mean")
    if events.get("timing_start") is None or events.get("timing_end") is None:
        problems.append("missing_timing_pass_events")
    elif not (events["timing_start"] < events["timing_end"] <= events.get("resource_start", 0)):
        problems.append("timing_pass_scope_invalid")
    diag = data.get("diagnostics") or {}
    scope = diag.get("cpu_audit_scope") or {}
    # Two valid audit designs exist:
    # 1. Legacy: the full resource-window CPU-time audit must be explicitly
    #    marked as NOT directly comparable to inference-only CPU samples.
    # 2. Inference-matched: a second process-CPU-time audit is captured at the
    #    actual inference boundaries. Direct comparison is then valid, but
    #    ONLY if the source data and both scope labels verify that claim.
    direct_comparison = scope.get("direct_comparison_valid")
    if direct_comparison is True:
        cpu_result = data.get("cpu_utilization_pct") or {}
        inference_audit = cpu_result.get("cpu_time_inference") or {}
        def _finite_number(value: Any, positive: bool = False) -> bool:
            return (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and (value > 0 if positive else value >= 0))
        audit_present = (
            isinstance(inference_audit, dict)
            and inference_audit.get("scope") == "inference_window"
            and _finite_number(inference_audit.get("wall_s"), positive=True)
            and _finite_number(inference_audit.get("cpu_s"))
            and _finite_number(inference_audit.get("cpu_core_util"))
        )
        scopes_match = (
            scope.get("sample_window") == "inference_only"
            and scope.get("process_cpu_time_window") == "inference_window"
            and cpu_result.get("scope") == "inference_window"
            and cpu_result.get("cpu_audit_comparison_scope") == "inference_window"
        )
        # Reported wall time must match the same monotonic inference bounds.
        start_ns, end_ns = events.get("inference_start"), events.get("inference_end")
        event_duration_valid = (isinstance(start_ns, int)
                                and isinstance(end_ns, int) and end_ns > start_ns)
        if event_duration_valid and audit_present:
            elapsed_s = (end_ns - start_ns) / 1e9
            audit_wall_s = inference_audit["wall_s"]
            duration_matches = abs(elapsed_s - audit_wall_s) <= max(0.05, 0.01 * elapsed_s)
        else:
            duration_matches = False
        if not (audit_present and scopes_match and duration_matches):
            problems.append("cpu_audit_mixed_scope_not_marked")
    elif direct_comparison is not False:
        # Missing/untyped marker or an attempt to compare unverified scopes.
        problems.append("cpu_audit_mixed_scope_not_marked")
    energy = (data.get("metrics") or {}).get("energy") or {}
    trace = (diag.get("energy") or {}).get("call_trace")
    if energy.get("available") is True:
        if not trace:
            problems.append("missing_energy_call_trace")
        else:
            n = energy.get("inference_count")
            d = trace.get("call_durations_ns") or []
            gaps = trace.get("call_gaps_ns") or []
            if n != len(d) or n != len(gaps):
                problems.append("energy_call_count_mismatch")
            if any(not isinstance(t, int) or t < 0 for t in d + gaps):
                problems.append("invalid_energy_call_durations")
            loop_s = trace.get("loop_s")
            call_sum_s = trace.get("call_sum_s")
            non_call_s = trace.get("non_call_s")
            if (not isinstance(loop_s, (int, float)) or not isinstance(call_sum_s,(int,float))
                    or not isinstance(non_call_s,(int,float))):
                problems.append("missing_loop_decomposition")
            elif (loop_s < 0 or call_sum_s < 0 or non_call_s < -1e-6 or
                  not math.isclose(loop_s, call_sum_s + non_call_s, rel_tol=1e-6, abs_tol=1e-6)):
                problems.append("energy_loop_decomposition_inconsistent")
            total = energy.get("total_energy_j")
            per = energy.get("energy_per_inference_j")
            if (not isinstance(total,(int,float)) or not isinstance(per,(int,float)) or not n
                    or not math.isclose(total / n, per, rel_tol=1e-8, abs_tol=1e-9)):
                problems.append("energy_normalization_invalid")
            min_duration = ((config.get("metrics") or {}).get("energy") or {}).get("min_duration_s")
            if min_duration is not None and float(energy.get("duration_s") or 0) < float(min_duration):
                warnings.append("energy_pass_shorter_than_configured_min_duration")
    elif (config.get("metrics") or {}).get("energy",{}).get("enabled"):
        warnings.append("energy_measurement_unavailable")
    # CPU meter has a common wallclock for inference selection, but the 
    # resource-window CPU audit should never be interpreted as same-scope.
    cpu_quality = phase3.get("cpu_coverage") or {}
    rss_quality = phase3.get("rss_coverage") or {}
    return {
        "status": "fail" if problems else "warning" if warnings else "pass",
        "errors": problems,
        "warnings": warnings,
        "mean_latency_ms": timing.get("mean"),
        "energy_call_mean_ms": trace.get("call_mean_ms") if trace else None,
        "energy_loop_overhead_s": trace.get("non_call_s") if trace else None,
        "energy_duration_s": energy.get("duration_s"),
        "energy_count": energy.get("inference_count"),
        "cpu_coverage_fraction": cpu_quality.get("coverage_fraction"),
        "rss_coverage_fraction": rss_quality.get("coverage_fraction"),
        "rss_max_gap_s": rss_quality.get("max_gap_s"),
        "cpu_max_gap_s": cpu_quality.get("max_gap_s"),
    }


def collect_run(run_dir: Path, expected_devices: Iterable[str] | None = None) -> dict[str, Any]:
    paths = {p.parent.name.lower():p for p in (run_dir / "devices").glob("*/bench.json")}
    expected = {v.lower() for v in expected_devices} if expected_devices is not None else set(paths)
    missing = sorted(expected - set(paths))
    output = {k:check_device(json.loads(paths[k].read_text(encoding="utf-8"))) for k in sorted(expected & set(paths))}
    failures = [f"missing_device:{k}" for k in missing]
    for k,v in output.items():
        failures.extend(f"{k}:{e}" for e in v["errors"])
    return {"run_dir":str(run_dir), "devices":output,"missing_devices":missing,
            "status":"fail" if failures else "warning" if any(v["warnings"] for v in output.values()) else "pass",
            "failures":failures}


def describe_repeats(rows: list[dict[str,Any]]) -> dict[str, Any]:
    """Independent-run statistics; inference calls within one run are NOT replicates."""
    by_condition:dict[str,list[float]]={}
    for row in rows:
        for dev,value in row.get("analysis",{}).get("devices",{}).items():
            t=value.get("mean_latency_ms")
            if isinstance(t,(int,float)) and math.isfinite(t):
                by_condition.setdefault(f"{row['condition']}:{dev}",[]).append(float(t))
    return {k:{"n_independent_runs":len(v),"median_mean_latency_ms":median(v),
               "sd_across_runs_ms":stdev(v) if len(v)>1 else None} for k,v in by_condition.items()}


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--devices",nargs="+",default=["cpu","gpu","npu"])
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    report=collect_run(a.run_dir,a.devices)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    return 1 if report["status"]=="fail" else 0

if __name__=="__main__":raise SystemExit(main())
