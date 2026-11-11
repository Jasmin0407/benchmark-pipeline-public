"""Regression tests for the external-library model-complexity adapters."""

import sys
import types

import pytest

from bench.core.metrics.macs_meter import MacsMeter


def test_invalid_shape_fails_without_reporting_zero():
    result = MacsMeter("onnx").analyze("unused.onnx", [0, 3, 100])
    assert result["status"] == "failed"
    assert result["macs_total"] is None
    assert result["macs_per_sample"] is None


def test_unsupported_backend_does_not_report_zero():
    result = MacsMeter("unsupported").analyze("unused.onnx", [2, 3])
    assert result["status"] == "failed"
    assert result["macs_total"] is None


def test_pytorch_ptflops_aten_batch_accounting(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    model_path = tmp_path / "conv.pt"
    torch.save(torch.nn.Sequential(torch.nn.Conv1d(1, 2, 3)), model_path)
    calls = []

    def fake_ptflops(model, input_shape, **kwargs):
        calls.append((input_shape, kwargs))
        kwargs["ost"].write("Warning: aten.unknown operation is treated as a zero-op\n")
        return 120, 8

    monkeypatch.setitem(
        sys.modules,
        "ptflops",
        types.SimpleNamespace(get_model_complexity_info=fake_ptflops),
    )
    result = MacsMeter("torch").analyze(str(model_path), [8, 1, 10])
    assert result["macs_per_sample"] == 120
    assert result["macs_total"] == 960
    assert result["parameters_total"] == 8
    assert result["batch_scaling"] == "linear_assumed_independent_samples"
    assert result["status"] == "partial"  # ATen coverage cannot be certified
    assert result["unsupported_ops"] == ["aten.unknown"]
    assert calls[0][0] == (1, 10)
    assert calls[0][1]["backend"] == "aten"


def test_torch_model_parameters_exclude_buffers_and_identify_frozen(tmp_path):
    torch = pytest.importorskip("torch")
    from bench.core.metrics.model_size_meter import ModelSizeMeter

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 1))
    model[1].weight.requires_grad_(False)
    path = tmp_path / "model.pt"
    torch.save(model, path)

    result = ModelSizeMeter("torch").analyze(str(path))
    assert result["parameters_total"] == 7  # BatchNorm affine=4; Linear=3
    assert result["parameters_trainable"] == 5  # frozen linear weight=2
    assert result["parameter_count_kind"] == "module_parameters"
    # state_dict also contains BatchNorm running_mean/var and num_batches_tracked.
    assert result["weights_bytes"] > 7 * 4


def test_onnx_adapter_uses_library_profile_for_conv1d_gemm_and_batched_matmul(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnx_tool")
    from onnx import TensorProto, helper

    # Integration-level smoke profiles use real onnx-tool, no pipeline MAC formulas.
    models = [
        ("conv1d", [1, 1, 12], [helper.make_node("Conv", ["X", "W"], ["Y"], kernel_shape=[3])],
         [helper.make_tensor("W", TensorProto.FLOAT, [2, 1, 3], [1.0] * 6)], [1, 2, 10]),
        ("gemm_transb", [1, 3], [helper.make_node("Gemm", ["X", "W"], ["Y"], transB=1)],
         [helper.make_tensor("W", TensorProto.FLOAT, [4, 3], [1.0] * 12)], [1, 4]),
        ("batched_matmul", [2, 3, 4], [helper.make_node("MatMul", ["X", "W"], ["Y"])],
         [helper.make_tensor("W", TensorProto.FLOAT, [2, 4, 5], [1.0] * 40)], [2, 3, 5]),
    ]
    for name, shape, nodes, weights, output_shape in models:
        model = helper.make_model(
            helper.make_graph(
                nodes, name,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)],
                weights,
            ),
            opset_imports=[helper.make_opsetid("", 17)],
        )
        path = tmp_path / f"{name}.onnx"
        onnx.save(model, str(path))
        result = MacsMeter("onnx").analyze(str(path), shape)
        assert result["status"] == "complete", (name, result)
        assert result["macs_total"] > 0, (name, result)
        assert result["macs_per_sample"] == result["macs_total"] / shape[0]


def test_onnx_scalars_count_as_one_initializer(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from bench.core.metrics.model_size_meter import ModelSizeMeter

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["X", "bias"], ["Y"])], "scalar",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
            [helper.make_tensor("bias", TensorProto.FLOAT, [], [1.0])],
        )
    )
    path = tmp_path / "scalar.onnx"
    onnx.save(model, str(path))
    result = ModelSizeMeter("onnx").analyze(str(path))
    assert result["initializer_elements"] == 1
    assert result["parameters_total"] == 1
    assert result["parameters_trainable"] is None
    assert result["parameter_count_kind"] == "onnx_initializer_elements"


def test_onnx_adapter_metadata_and_unknown_operator_policy(tmp_path, monkeypatch):
    """Adapter contract test independent of installed ONNX wheels."""
    import numpy as np

    class Dimension:
        dim_value = 0

        def HasField(self, key):
            return False  # dynamic axis

    vi = types.SimpleNamespace(
        name="ecg",
        type=types.SimpleNamespace(
            tensor_type=types.SimpleNamespace(
                elem_type=1,
                shape=types.SimpleNamespace(dim=[Dimension()] * 3),
            )
        ),
    )
    fake_onnx = types.ModuleType("onnx")
    fake_onnx.load = lambda *args, **kwargs: types.SimpleNamespace(
        graph=types.SimpleNamespace(initializer=[], input=[vi])
    )
    fake_onnx.helper = types.SimpleNamespace(
        tensor_dtype_to_np_dtype=lambda code: np.float32
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)

    class BaseNode:
        op_type = "UnknownCustomOp"

    class ConvNode(BaseNode):
        op_type = "Conv"

    captured = {}

    class Graph:
        valid_profile = False
        macs = [420.0, 0.0]
        nodemap = {"conv": ConvNode()}

        def shape_infer(self, inputs):
            captured["shape"] = inputs["ecg"].shape
            captured["all_shapes"] = {key: value.shape for key, value in inputs.items()}

        def profile(self):
            self.valid_profile = True

    graph = Graph()
    fake_tool = types.ModuleType("onnx_tool")
    fake_tool.__path__ = []
    fake_tool.Model = lambda path: types.SimpleNamespace(graph=graph)
    node_module = types.ModuleType("onnx_tool.node")
    node_module.Node = BaseNode
    monkeypatch.setitem(sys.modules, "onnx_tool", fake_tool)
    monkeypatch.setitem(sys.modules, "onnx_tool.node", node_module)

    fake_path = tmp_path / "tiny.onnx"
    fake_path.write_bytes(b"stub")
    result = MacsMeter("onnx").analyze(str(fake_path), [3, 2, 8])
    assert result["status"] == "complete"
    assert result["macs_total"] == 420.0
    assert result["macs_per_sample"] == 140.0
    assert captured["shape"] == (3, 2, 8)

    graph.nodemap["unknown"] = BaseNode()
    result = MacsMeter("onnx").analyze(str(fake_path), [3, 2, 8])
    assert result["status"] == "partial"
    assert result["macs_total"] is None
    assert result["macs_per_sample"] is None
    assert result["raw_profiled_macs_total"] == 420.0
    assert result["unsupported_ops"] == ["UnknownCustomOp"]

    # An attention mask with a shared symbolic batch and fixed width can also
    # be resolved without guessing another input shape.
    class SymbolDim:
        dim_param = "batch"
        dim_value = 0

        def HasField(self, name):
            return name == "dim_param"

    class FixedDim:
        dim_value = 8
        dim_param = ""

        def HasField(self, name):
            return name == "dim_value"

    vi.type.tensor_type.shape.dim[0] = SymbolDim()
    mask_vi = types.SimpleNamespace(
        name="mask",
        type=types.SimpleNamespace(
            tensor_type=types.SimpleNamespace(
                elem_type=1,
                shape=types.SimpleNamespace(dim=[SymbolDim(), FixedDim()]),
            )
        ),
    )
    fake_onnx.load = lambda *args, **kwargs: types.SimpleNamespace(
        graph=types.SimpleNamespace(initializer=[], input=[vi, mask_vi])
    )
    graph.nodemap = {"conv": ConvNode()}
    result = MacsMeter("onnx").analyze(str(fake_path), [3, 2, 8])
    assert result["status"] == "complete"
    assert captured["all_shapes"]["mask"] == (3, 8)
    assert result["profile_input_shapes"]["mask"] == [3, 8]
