"""P1 hardware smoke/negative test for the native IGCL JSONL helper.

Run on the actual Intel GPU Windows host, from the repo root or anywhere:
  python bench/native/igcl_energy_helper/tests/smoke_windows.py --exe ... --device-id 0x7D55

No modifications to GPU clocks/voltages or benchmark pipeline are made.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device-id", default="0x7D55")
    parser.add_argument("--reads", type=int, default=10)
    parser.add_argument("--timeout-s", type=float, default=10.0)
    args = parser.parse_args()
    if sys.platform != "win32":
        print("Hardware test requires Windows", file=sys.stderr)
        return 2
    if not args.exe.is_file():
        parser.error(f"EXE does not exist: {args.exe}")
    if args.reads < 2 or args.timeout_s <= 0:
        parser.error("--reads >= 2 and --timeout-s > 0 required")

    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as errfile:
        proc = subprocess.Popen(
            [str(args.exe.resolve()), "--idle-timeout-ms", "60000"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errfile,
            text=True, encoding="utf-8", bufsize=1,
        )
        replies: queue.Queue[str | None] = queue.Queue()
        def reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                replies.put(line)
            replies.put(None)
        threading.Thread(target=reader, name="igcl-stdout-reader", daemon=True).start()
        next_id = 0
        def exchange(command: str, *, want_status: str = "ok", **kwargs: str) -> dict:
            nonlocal next_id
            next_id += 1
            request_id = f"t{next_id}"
            payload = {"schema_version": 1, "request_id": request_id,
                       "command": command, **kwargs}
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            proc.stdin.flush()
            try:
                line = replies.get(timeout=args.timeout_s)
            except queue.Empty:
                proc.kill()
                raise AssertionError(f"Timed out waiting for {command}")
            if line is None:
                proc.kill()
                raise AssertionError(f"Helper exited prematurely during {command}")
            response = json.loads(line)
            assert response["schema_version"] == 1, response
            assert response["request_id"] == request_id, response
            assert response["status"] == want_status, response
            return response
        try:
            print("T10 HELLO / LIST / SELECT")
            hello = exchange("HELLO")["data"]
            assert hello["telemetry_version"] == 1, hello
            assert hello["api"] == "ctlPowerTelemetryGet", hello
            adapters = exchange("LIST")["data"]["adapters"]
            candidates = [a for a in adapters if a["vendor_id"].lower() == "0x8086"
                          and a["device_id"].lower() == args.device_id.lower()]
            assert len(candidates) == 1, f"Expected exactly one Intel GPU: {adapters}"
            device = candidates[0]
            assert device["identity_strength"] in ("windows_luid", "unique_pci_only")
            print("  Found:", device)
            if device["identity_strength"] == "unique_pci_only":
                print("  WARNING: no LUID; PCI uniqueness is proven only within IGCL LIST, not yet against OpenVINO")
            exchange("SELECT", adapter_id="invalid:adapter", want_status="error")
            exchange("SELECT", adapter_id=device["adapter_id"], device_id=device["device_id"])
            print("T11 consecutive V1 snapshots (>=100 ms)")
            samples = []
            for _ in range(args.reads):
                data = exchange("READ")["data"]
                assert data["supported"] is True
                assert data["unit"] == "J" and data["timestamp_unit"] == "s"
                assert data["adapter_id"] == device["adapter_id"]
                samples.append(data)
                time.sleep(0.15)
            assert all(samples[i+1]["sensor_timestamp_s"] > samples[i]["sensor_timestamp_s"]
                       for i in range(len(samples)-1))
            assert all(samples[i+1]["energy_j"] >= samples[i]["energy_j"]
                       for i in range(len(samples)-1))
            print(f"  Energy: {samples[0]['energy_j']:.8f} -> {samples[-1]['energy_j']:.8f} J")
            print("T12 invalid and truncated JSON")
            exchange("WRONG_COMMAND", want_status="error")
            proc.stdin.write('{"schema_version":1,"request_id":"bad","command":"READ"\n')
            proc.stdin.flush()
            line = replies.get(timeout=args.timeout_s)
            assert line is not None and json.loads(line)["status"] == "error"
            exchange("HELLO") # valid request after malformed input
            print("T13 clean shutdown")
            exchange("CLOSE")
            assert proc.wait(timeout=args.timeout_s) == 0
            print("T13 restart after CLOSE")
            again = subprocess.run([str(args.exe.resolve())],
                                   input=(json.dumps({"schema_version": 1, "request_id": "restart",
                                                      "command": "HELLO"}) + "\n" +
                                          json.dumps({"schema_version": 1, "request_id": "close",
                                                      "command": "CLOSE"}) + "\n"),
                                   capture_output=True, text=True, timeout=args.timeout_s)
            assert again.returncode == 0, again.stderr
            rows = [json.loads(line) for line in again.stdout.splitlines()]
            assert len(rows) == 2 and all(row["status"] == "ok" for row in rows), rows
            print("T13 truncated line before EOF")
            truncated = subprocess.run([str(args.exe.resolve())],
                                       input='{"schema_version":1,"request_id":"partial"',
                                       capture_output=True, text=True, timeout=args.timeout_s)
            assert truncated.returncode != 0, truncated
            print("SUCCESS: T10-T13 passed; T14 negative telemetry simulated by native counter tests")
            return 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            errfile.seek(0)
            diagnostics = errfile.read()
            if diagnostics:
                print("Native stderr:\n" + diagnostics, file=sys.stderr)

if __name__ == "__main__":
    raise SystemExit(main())
