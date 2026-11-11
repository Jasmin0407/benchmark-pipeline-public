# bench/core/metrics/macs_meter.py
"""Library-based model complexity profiling.

These are tool-specific MAC *estimates*, not measured hardware operations.
ONNX uses onnx-tool's convention, which includes some non-multiplication ops.
The original model is never modified or overwritten.
"""

from __future__ import annotations

import importlib.metadata
from io import StringIO
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


class MacsMeter:
    def __init__(self, framework: str = "torch"):
        self.framework = str(framework).lower()

    def analyze(self, model_path: str, input_shape: List[int]) -> Dict[str, Any]:
        """Profile one model for the *full* input shape (including batch)."""
        tool = "ptflops" if self.framework == "torch" else "onnx-tool"
        result: Dict[str, Any] = {
            "macs_total": None,
            "macs_per_sample": None,
            "status": "failed",
            "profiler": tool,
            "profiler_version": _version(tool),
            "counting_convention": "ptflops-aten" if self.framework == "torch" else "onnx-tool-native",
            "profile_batch_size": None,
            "profile_input_shape": list(input_shape),
            "unsupported_ops": [],
            "warnings": [],
        }
        try:
            if not input_shape or any(int(d) <= 0 for d in input_shape):
                raise ValueError("A fully resolved, positive input_shape including batch is required")
            result["profile_batch_size"] = int(input_shape[0])

            if self.framework == "torch":
                self._analyze_torch(model_path, input_shape, result)
            elif self.framework == "onnx":
                self._analyze_onnx(model_path, input_shape, result)
            else:
                raise ValueError(f"Unsupported MACs framework: {self.framework}")
        except Exception as exc:
            # Never present a failed or incomplete estimate as a valid numerical result.
            result["macs_total"] = None
            result["macs_per_sample"] = None
            result["status"] = "failed"
            # Do not expose absolute workstation paths in benchmark warnings.
            message = str(exc).replace(str(model_path), Path(model_path).name)
            result["warnings"].append(f"{type(exc).__name__}: {message}")
            print(f"[WARN] MACs analysis failed: {type(exc).__name__}: {message}")
        return result

    def _analyze_torch(self, model_path: str, input_shape: List[int], result: Dict[str, Any]) -> None:
        import torch
        import torch.nn as nn
        from ptflops import get_model_complexity_info

        # The existing pipeline accepts whole nn.Module files, not state-dict-only files.
        # As with the original implementation, only load files from trusted sources.
        try:
            model = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:  # older PyTorch versions
            model = torch.load(model_path, map_location="cpu")
        if not isinstance(model, nn.Module):
            raise TypeError("PyTorch MAC profiling requires a saved nn.Module, not a state_dict")
        model.eval()

        # ptflops adds a batch dimension of 1 automatically.
        diagnostics = StringIO()
        with torch.inference_mode(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            macs_one, params = get_model_complexity_info(
                model,
                tuple(int(d) for d in input_shape[1:]),
                backend="aten",
                as_strings=False,
                print_per_layer_stat=False,
                verbose=True,
                ost=diagnostics,
            )
        if macs_one is None:
            raise ValueError("ptflops did not return a MAC count")

        # ptflops' batch=1 estimate: scaling requires independent samples.
        # Keep this assumption visible rather than silently dividing by the batch size.
        batch = int(input_shape[0])
        result["macs_per_sample"] = float(macs_one)
        result["macs_total"] = float(macs_one) * batch
        result["parameters_total"] = float(params) if params is not None else None
        result["batch_scaling"] = "linear_assumed_independent_samples"
        result["warnings"].extend(str(w.message) for w in caught)
        skipped_lines = sorted({
            line.strip() for line in diagnostics.getvalue().splitlines()
            if "Warning:" in line
        })
        result["warnings"].extend(skipped_lines)
        result["unsupported_ops"] = sorted({
            line.split("Warning: ", 1)[1].split(" operation is ", 1)[0]
            for line in skipped_lines
            if "Warning: " in line and " operation is " in line
        })
        # ATen may omit functional/custom ops without reporting them through Python warnings.
        # It is not possible to certify full op coverage from the ptflops return value.
        result["status"] = "partial"
        result["warnings"].append(
            "ATen operator coverage cannot be proven automatically; inspect ptflops verbose diagnostics."
        )

    def _analyze_onnx(self, model_path: str, input_shape: List[int], result: Dict[str, Any]) -> None:
        import onnx
        import onnx_tool
        from onnx_tool.node import Node

        if Path(model_path).suffix.lower() != ".onnx":
            raise ValueError("ONNX complexity profiling requires the original .onnx model")

        proto = onnx.load(model_path, load_external_data=False)
        initializers = {t.name for t in proto.graph.initializer}
        inputs = [t for t in proto.graph.input if t.name not in initializers]
        if not inputs:
            raise ValueError("No dynamic ONNX data inputs were found")

        # The configured shape describes the first data input. Other inputs can
        # be resolved from fixed ONNX dimensions or shared symbolic dimensions
        # (e.g. 'batch', 'sequence'). Never guess unresolved input shapes.
        first = inputs[0]
        if len(first.type.tensor_type.shape.dim) != len(input_shape):
            raise ValueError("Configured input rank differs from the first ONNX input rank")
        symbolic = {}
        for dim, value in zip(first.type.tensor_type.shape.dim, input_shape):
            if dim.HasField("dim_value") and dim.dim_value > 0 and dim.dim_value != int(value):
                raise ValueError("Configured input shape differs from a fixed ONNX dimension")
            if dim.HasField("dim_param") and dim.dim_param:
                existing = symbolic.setdefault(dim.dim_param, int(value))
                if existing != int(value):
                    raise ValueError("Inconsistent symbolic ONNX input dimensions")

        input_data = {}
        input_shapes = {}
        for index, vi in enumerate(inputs):
            if index == 0:
                shape = list(input_shape)
            else:
                shape = []
                for dim in vi.type.tensor_type.shape.dim:
                    if dim.HasField("dim_value") and dim.dim_value > 0:
                        shape.append(int(dim.dim_value))
                    elif dim.HasField("dim_param") and dim.dim_param in symbolic:
                        shape.append(symbolic[dim.dim_param])
                    else:
                        raise ValueError(f"ONNX input {vi.name!r} has an unresolved dimension")
            dtype = onnx.helper.tensor_dtype_to_np_dtype(vi.type.tensor_type.elem_type)
            input_shapes[vi.name] = list(shape)
            input_data[vi.name] = np.zeros(tuple(shape), dtype=dtype)
        result["profile_input_shapes"] = input_shapes

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            profiled = onnx_tool.Model(model_path)
            # Shape-only inference; the library handles Conv1D/Gemm/batched MatMul.
            profiled.graph.shape_infer(input_data)
            profiled.graph.profile()

        graph = profiled.graph
        if not graph.valid_profile:
            raise ValueError("onnx-tool reported an invalid profiling result")
        macs = float(graph.macs[0])
        if not np.isfinite(macs) or macs < 0:
            raise ValueError("onnx-tool returned an invalid MAC count")

        # onnx-tool uses its base Node class for unregistered ops and gives them 0 MACs.
        # These cannot be treated as a complete model profile.
        missing = sorted({node.op_type for node in graph.nodemap.values() if type(node) is Node})
        result["unsupported_ops"] = missing
        result["warnings"].extend(str(w.message) for w in caught)
        result["raw_profiled_macs_total"] = macs
        if missing:
            result["status"] = "partial"
            result["warnings"].append(
                "Unregistered ONNX operators were counted as zero; reported MACs are incomplete."
            )
            return

        result["macs_total"] = macs
        result["macs_per_sample"] = macs / int(input_shape[0])
        result["status"] = "complete"
