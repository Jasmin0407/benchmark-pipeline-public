# Intel GPU energy measurement (IGCL Telemetry V1)

This guide covers the optional Intel Graphics Control Library (IGCL) energy backend for the benchmark pipeline. It describes setup, a reproducible build, a benchmark run, checks, and interpretation of the measurements. The backend is **opt-in**; the existing `auto` backend selection is unchanged.

## Scope and requirements

- **Platform:** 64-bit Windows with a supported Intel GPU and driver exposing IGCL Telemetry V1 `gpuEnergyCounter`.
- **Inference:** OpenVINO with `device.target: GPU` or `GPU.0`, `model.backend: openvino`, and `device.allow_fallback: false`.
- **Native build:** CMake, a compatible Visual Studio C++ toolchain, and the official Intel Graphics Control Library source containing `include/igcl_api.h` and `Source/cApiWrapper.cpp`.
- **Python:** The benchmark pipeline environment and its OpenVINO dependencies.
- **Model:** A locally available compatible model file; do not commit model files or machine-specific configurations.

Support depends on the actual GPU, driver, SDK and runtime combination. IGCL does not guarantee that all Intel GPUs expose the required energy counter.

## 1. Build the native helper

Run these commands from the repository root in **PowerShell**. Supply the location where you unpacked the official IGCL source; do not add that SDK directory to this repository.

```powershell
$igclRoot = 'PATH_TO_IGCL_SOURCE'
& 'bench/native/igcl_energy_helper/build_windows.ps1' -IgclRoot $igclRoot
```

By default, the build script selects the `Visual Studio 18 2026` CMake generator and builds a 64-bit Release executable. Pass `-Generator 'YOUR_INSTALLED_VISUAL_STUDIO_GENERATOR'` if your system requires another generator. The script runs the native protocol and counter unit tests via CTest.

Expected executable after a successful Release build:

```text
bench/native/igcl_energy_helper/build/Release/igcl_energy_helper.exe
```

The generated `build/` directory, binaries, caches, local SDK paths and build logs must remain untracked.

## 2. Verify the local sensor

Run from the repository root in **Anaconda Prompt / cmd.exe**:

```cmd
python bench/native/igcl_energy_helper/tests/smoke_windows.py --exe "bench/native/igcl_energy_helper/build/Release/igcl_energy_helper.exe" --device-id 0x7D55 --reads 10
```

The PCI device ID `0x7D55` is an **example for a particular Intel GPU**; replace it with the target GPU's actual IGCL PCI device ID. The test checks the read-only protocol, adapter enumeration, sensor availability, and monotonic energy/time counters. Passing it does not by itself establish that OpenVINO selected the same physical GPU: verify the execution-device identity separately, preferably with Windows LUID. A device index or PCI ID alone is insufficient proof in multi-adapter systems.

Optional Python backend tests:

```cmd
python -m pytest -q bench/tests/unit/test_igcl_energy_backend.py
```

## 3. Configure and run a benchmark

Start with the supplied template:

```text
bench/configs/examples/openvino_intel_gpu_igcl.yaml
```

Copy it to a **local, Git-ignored** configuration under `bench/configs/local/`. Adjust the local model path, actual input shape and batch size, GPU PCI device ID and helper location. The essential settings are:

```yaml
model:
  backend: openvino
  path: "PATH_TO_LOCAL_MODEL.onnx"

device:
  target: GPU
  allow_fallback: false

metrics:
  energy:
    enabled: true
    backend: igcl
    igcl_helper_path: "bench/native/igcl_energy_helper/build/Release/igcl_energy_helper.exe"
    igcl_device_id: "0x7D55"  # Replace with your actual device ID
```

Retain all other required configuration fields from the example template; this is only an excerpt. Keep the example's adaptive energy-window and optional idle-baseline-correction settings if appropriate for the experiment.

Run from the repository root:

```cmd
python -m bench.cli.bench bench/configs/local/YOUR_CONFIG.yaml
```

The pipeline collects its normal latency and resource metrics first, then uses a **separate inference pass** for energy measurement. The IGCL helper stays alive over the sensor reads and is closed after the pass. No IGCL fallback to another energy backend is permitted when `backend: igcl` is explicitly selected. Sensor or identity failures must be reported as unavailable, not silently replaced by zero energy.

## 4. Understand the results

When the IGCL sensor is available, inspect the run's JSON/CSV outputs for:

- `backend: igcl`, `primary_domain: intel_gpu_chip`, and adapter/sensor provenance;
- gross energy in joules, average power in watts, and energy per inference/sample;
- energy-window duration and the sensor timestamp source;
- baseline-correction metadata, when enabled; and
- `available` and a reason if the measurement is unavailable.

The cumulative `gpuEnergyCounter` is used to calculate an **energy difference** over a measured interval. The value represents **GPU-chip energy**, not the entire computer's energy consumption and not energy attributable exclusively to the benchmark process. Background GPU activity may contribute to the measured difference. The implementation does not claim independent absolute calibration.

Do **not** add IGCL GPU-chip energy to Windows EMI CPU-package energy or compare those numbers as identical measurement domains. When presenting experimental results, report the GPU/driver, execution-device identity check, configuration, repeats, energy window, correction method, and relevant thermal/background-load conditions.

## 5. Disable energy collection or use another backend

To run the benchmark without energy collection:

```yaml
metrics:
  energy:
    enabled: false
```

To use a previously validated Windows EMI configuration, explicitly select `backend: windows_emi` and the applicable CPU-package channel **in that backend's supported CPU/ONNX setup**. Windows EMI CPU-package readings are not a substitute for Intel GPU-chip measurements.

## 6. Troubleshooting

| Symptom | Check |
| --- | --- |
| Helper executable is missing | Build on 64-bit Windows; verify the Release output and configured relative path. |
| CMake cannot find IGCL headers/wrapper | Check that the specified SDK root contains both `include/igcl_api.h` and `Source/cApiWrapper.cpp`. |
| No matching Intel adapter | Check driver support, exact PCI device ID, device enumeration and any ambiguity between multiple adapters. |
| Energy is unavailable | Check the JSON reason, IGCL Telemetry V1 support, units, counter monotonicity and helper process lifecycle. Do not treat unavailable as 0 J. |
| OpenVINO executes on a different GPU | Set explicit GPU device and disable fallback; verify OpenVINO-to-IGCL identity through Windows LUID before attributing results. |
| Invalid config | Use OpenVINO, `GPU`/`GPU.0`, `allow_fallback: false`, a readable helper `.exe` and a valid hexadecimal PCI device ID. |

## Publication and reproducibility

Publish only the Python integration, native helper **source**, build instructions, a sanitized example config, and stable reusable automated tests. Do **not** publish local models, local configuration files, compiled helpers, generated CMake projects, raw benchmark logs, user-specific paths, credentials, or internal validation dossiers. Preserve the full validation records separately if needed for research auditing.
