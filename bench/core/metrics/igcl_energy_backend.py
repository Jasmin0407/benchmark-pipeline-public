"""Read-only Intel IGCL Telemetry V1 backend for the *separate* energy pass.

Phase P2 only: this module does not register itself in the backend factory,
change the YAML schema or change the inference/energy measurement controller.
The native P1 JSONL helper is held open across start/end snapshots; no native
library is loaded in the Python process.

This is *device* (GPU chip) energy, not process-attributed energy. Matching the
IGCL adapter to OpenVINO's actual execution device is a later P3 requirement.
"""
from __future__ import annotations

import json
import math
import platform
import queue
import re
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .energy_backend import EnergyBackend, EnergyBackendError


_PROTOCOL_VERSION = 1
_MAX_RESPONSE_BYTES = 65536
_REQUIRED_COMMANDS = frozenset({"HELLO", "LIST", "SELECT", "READ", "CLOSE"})
_DEVICE_ID_RE = re.compile(r"0x[0-9a-fA-F]{4,8}\Z")


def _strict_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate response keys instead of silently replacing values."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate response key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _finite_number(value: Any, label: str) -> float:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnergyBackendError(f"IGCL {label} must be a numeric value")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise EnergyBackendError(f"IGCL {label} is out of range") from exc
    if not math.isfinite(number) or number < 0:
        raise EnergyBackendError(f"IGCL {label} must be finite and nonnegative")
    return number


class IgclEnergyBackend(EnergyBackend):
    """Hold one native helper open and expose coherent cumulative J/s snapshots.

    ``available()`` performs HELLO/LIST/SELECT once and caches success.
    ``read_energy()`` performs exactly one READ and atomically caches its
    sensor timestamp for ``last_sample_time_s()``. Use ``close()`` in a
    ``finally`` or with the context manager. Do not share across threads.

    The device-ID filter MUST NOT be treated as proof that OpenVINO is using
    the same physical adapter; that execution-device proof belongs in P3.
    """

    name = "igcl"

    def __init__(
        self,
        *,
        helper_path: str | Path,
        device_id: str = "0x7D55",
        adapter_id: str | None = None,
        timeout_s: float = 5.0,
        popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    ) -> None:
        if not isinstance(helper_path, (str, Path)) or not str(helper_path).strip():
            raise ValueError("helper_path must be a non-empty path")
        if not isinstance(device_id, str) or not _DEVICE_ID_RE.fullmatch(device_id):
            raise ValueError("device_id must be a PCI device ID such as '0x7D55'")
        if adapter_id is not None and (not isinstance(adapter_id, str) or not adapter_id.strip()):
            raise ValueError("adapter_id must be a non-empty exact identifier")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and > 0")

        self._helper_path = Path(helper_path).expanduser()
        self._device_id = device_id.lower()
        self._adapter_id = adapter_id
        self._timeout_s = float(timeout_s)
        self._popen_factory = popen_factory
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stderr_file: Any = None
        self._reader_thread: Optional[threading.Thread] = None
        self._response_queue: queue.Queue[str | None] = queue.Queue(maxsize=4)
        self._request_number = 0
        self._ready = False
        self._closed = False
        self._failure_reason = ""
        self._last_energy_j: Optional[float] = None
        self._last_timestamp_s: Optional[float] = None
        self._hello: dict[str, Any] = {}
        self._adapter: dict[str, Any] = {}

    def available(self) -> bool:
        if self._closed or self._failure_reason:
            return False
        if self._ready:
            return True
        try:
            if platform.system() != "Windows":
                raise EnergyBackendError("IGCL helper is supported only on Windows")
            if struct.calcsize("P") != 8:
                raise EnergyBackendError("IGCL helper requires 64-bit Python")
            if not self._helper_path.is_file() or self._helper_path.suffix.lower() != ".exe":
                raise EnergyBackendError(f"IGCL helper EXE missing: {self._helper_path}")
            self._start()
            hello = self._exchange("HELLO")
            if (hello.get("api") != "ctlPowerTelemetryGet"
                    or type(hello.get("telemetry_version")) is not int
                    or hello["telemetry_version"] != 1
                    or hello.get("measurement_scope") != "intel_gpu_chip"
                    or not isinstance(hello.get("commands"), list)
                    or not _REQUIRED_COMMANDS.issubset(hello["commands"])):
                raise EnergyBackendError("IGCL helper HELLO protocol/API mismatch")
            listed = self._exchange("LIST").get("adapters")
            if not isinstance(listed, list):
                raise EnergyBackendError("IGCL LIST did not return an adapters list")
            matches = [a for a in listed if isinstance(a, dict)
                       and str(a.get("vendor_id", "")).lower() == "0x8086"
                       and str(a.get("device_id", "")).lower() == self._device_id
                       and (self._adapter_id is None or a.get("adapter_id") == self._adapter_id)]
            if len(matches) != 1:
                raise EnergyBackendError(
                    f"Expected exactly one Intel GPU with device_id={self._device_id}"
                    f" and adapter_id={self._adapter_id!r}; found {len(matches)}"
                )
            adapter = matches[0]
            exact_id = adapter.get("adapter_id")
            if not isinstance(exact_id, str) or not exact_id:
                raise EnergyBackendError("IGCL adapter does not provide an exact adapter_id")
            if adapter.get("identity_strength") not in {"windows_luid", "unique_pci_only"}:
                raise EnergyBackendError("IGCL adapter identity strength is unverified")
            chosen = self._exchange("SELECT", adapter_id=exact_id, device_id=adapter["device_id"])
            if (chosen.get("selected_adapter_id") != exact_id
                    or str(chosen.get("vendor_id", "")).lower() != "0x8086"
                    or str(chosen.get("device_id", "")).lower() != self._device_id
                    or chosen.get("measurement_scope") != "intel_gpu_chip"):
                raise EnergyBackendError("IGCL SELECT response does not match adapter")
            self._hello = dict(hello)
            self._adapter = dict(adapter)
            self._ready = True
            return True
        except (EnergyBackendError, OSError, ValueError, TypeError, KeyError) as exc:
            self._fail(str(exc))
            return False

    def read_energy(self) -> float:
        if not self._ready or self._closed:
            raise EnergyBackendError(self.unavailable_reason())
        try:
            sample = self._exchange("READ")
            if sample.get("supported") is not True:
                raise EnergyBackendError("IGCL gpuEnergyCounter is not supported")
            if sample.get("unit") != "J" or sample.get("timestamp_unit") != "s":
                raise EnergyBackendError("IGCL READ must provide Joule and second units")
            if (sample.get("adapter_id") != self._adapter["adapter_id"]
                    or str(sample.get("vendor_id", "")).lower() != "0x8086"
                    or str(sample.get("device_id", "")).lower() != self._device_id
                    or sample.get("primary_domain") != "intel_gpu_chip"):
                raise EnergyBackendError("IGCL READ returned a different device/domain")
            energy = _finite_number(sample.get("energy_j"), "energy_j")
            timestamp = _finite_number(sample.get("sensor_timestamp_s"), "sensor_timestamp_s")
            if self._last_timestamp_s is not None and timestamp <= self._last_timestamp_s:
                raise EnergyBackendError("IGCL sensor timestamp did not advance")
            if self._last_energy_j is not None and energy < self._last_energy_j:
                raise EnergyBackendError("IGCL cumulative energy decreased (counter reset)")
            # Do not update either cache field until both numbers are validated.
            self._last_energy_j, self._last_timestamp_s = energy, timestamp
            return energy
        except (EnergyBackendError, OSError, ValueError, TypeError, KeyError) as exc:
            self._fail(str(exc))
            raise EnergyBackendError(self._failure_reason) from exc

    def last_sample_time_s(self) -> Optional[float]:
        return self._last_timestamp_s

    def metadata(self) -> Dict[str, Any]:
        if not self._adapter:
            return {}
        return {
            "api": "ctlPowerTelemetryGet",
            "sensor": "gpuEnergyCounter",
            "measurement_status": ("counter_read_success" if self._last_energy_j is not None
                                   else "initialized_no_read"),
            "telemetry_version": 1,
            "bridge_version": self._hello.get("bridge_version"),
            "igcl_header_version": self._hello.get("igcl_header_version"),
            "vendor_id": self._adapter.get("vendor_id"),
            "device_id": self._adapter.get("device_id"),
            "adapter_id": self._adapter.get("adapter_id"),
            "identity_strength": self._adapter.get("identity_strength"),
            "adapter_name": self._adapter.get("name"),
            "driver_version_raw": self._adapter.get("driver_version_raw"),
            "primary_domain": "intel_gpu_chip",
            "unit": "J",
            "timestamp_unit": "s",
            "timestamp_source": "igcl_telemetry_v1_sensor",
            "process_attribution": False,
            "execution_device_match_validated": False,  # Must be addressed in P3.
        }

    def domains(self) -> Dict[str, Any]:
        if not self._adapter:
            return {}
        return {"intel_gpu_chip": {"unit": "J", "process_attribution": False}}

    def unavailable_reason(self) -> str:
        if self._failure_reason:
            return self._failure_reason
        if self._closed:
            return "IGCL backend is closed"
        return "IGCL backend has not been initialized"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None and self._proc.poll() is None and not self._failure_reason:
            try:
                self._exchange("CLOSE")
                try:
                    self._proc.wait(timeout=min(self._timeout_s, 1.0))
                except subprocess.TimeoutExpired:
                    pass
            except (EnergyBackendError, OSError, ValueError):
                pass  # Cleanup must still proceed even if the pipe is broken.
        self._stop()
        self._ready = False
        self._last_energy_j = None
        self._last_timestamp_s = None

    def __enter__(self) -> "IgclEnergyBackend":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _start(self) -> None:
        self._stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        try:
            self._proc = self._popen_factory(
                [str(self._helper_path.resolve()), "--idle-timeout-ms", "120000"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                text=True,
                encoding="utf-8",
                errors="strict",
                bufsize=1,
            )
        except Exception:
            self._stderr_file.close()
            self._stderr_file = None
            raise
        assert self._proc.stdout is not None
        self._reader_thread = threading.Thread(
            target=self._stdout_reader,
            args=(self._proc,),
            name="igcl-helper-stdout",
            daemon=True,
        )
        self._reader_thread.start()

    def _stdout_reader(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline(_MAX_RESPONSE_BYTES + 1)
                if not line:
                    break
                try:
                    self._response_queue.put_nowait(line)
                except queue.Full:
                    break
                if len(line.encode("utf-8")) > _MAX_RESPONSE_BYTES:
                    break
        except (UnicodeError, OSError, ValueError):
            pass
        finally:
            try:
                self._response_queue.put_nowait(None)
            except queue.Full:
                pass

    def _exchange(self, command: str, **kwargs: str) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise EnergyBackendError(f"IGCL helper process terminated before {command}")
        self._request_number += 1
        request_id = f"p{self._request_number}"
        request = {"schema_version": _PROTOCOL_VERSION, "request_id": request_id,
                   "command": command, **kwargs}
        proc.stdin.write(json.dumps(request, separators=(",", ":"), ensure_ascii=True) + "\n")
        proc.stdin.flush()
        try:
            raw = self._response_queue.get(timeout=self._timeout_s)
        except queue.Empty as exc:
            raise EnergyBackendError(f"IGCL helper timeout during {command}") from exc
        if raw is None:
            raise EnergyBackendError(f"IGCL helper closed stdout during {command}")
        if len(raw.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise EnergyBackendError("IGCL response exceeds size limit")
        try:
            response = json.loads(raw, object_pairs_hook=_strict_json_pairs,
                                  parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise EnergyBackendError("IGCL helper returned invalid JSON") from exc
        if (not isinstance(response, dict)
                or type(response.get("schema_version")) is not int
                or response["schema_version"] != _PROTOCOL_VERSION
                or response.get("request_id") != request_id):
            raise EnergyBackendError(f"IGCL response protocol/request_id mismatch ({command})")
        if response.get("status") == "error":
            error = response.get("error")
            if not isinstance(error, dict):
                raise EnergyBackendError(f"IGCL helper returned unstructured error for {command}")
            raise EnergyBackendError(
                f"IGCL {command} failed [{str(error.get('code', 'UNKNOWN'))}]: "
                f"{str(error.get('message', 'no details'))}"
            )
        if response.get("status") != "ok" or not isinstance(response.get("data"), dict):
            raise EnergyBackendError(f"IGCL helper returned invalid status/data for {command}")
        return response["data"]

    def _fail(self, reason: str) -> None:
        self._failure_reason = reason or "IGCL helper unavailable"
        self._ready = False
        self._last_energy_j = None
        self._last_timestamp_s = None
        self._stop()

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=min(self._timeout_s, 2.0))
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=0.5)
            self._reader_thread = None
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None
