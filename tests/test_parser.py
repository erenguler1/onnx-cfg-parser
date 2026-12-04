"""Tests for onnx_cfg_parser, built on small hand-made graphs (no PyTorch needed)."""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnx_cfg_parser import parse_file, parse_model

OPSET = 13


def _init(name, shape):
    return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name)


def make_model(nodes, outputs=("Y",), extra_inits=(), opset=OPSET, custom_domains=()):
    """Conv -> Relu -> Flatten -> Gemm by default; tests replace the node list."""
    graph = helper.make_graph(
        nodes,
        "test_graph",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
        outputs=[helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs],
        initializer=[_init("W", [4, 3, 3, 3]), _init("B", [4]),
                     _init("W2", [256, 10]), _init("B2", [10]), *extra_inits],
    )
    imports = [helper.make_opsetid("", opset)] + [helper.make_opsetid(d, 1) for d in custom_domains]
    return helper.make_model(graph, opset_imports=imports)


def cnn_nodes():
    return [
        helper.make_node("Conv", ["X", "W", "B"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("Flatten", ["r"], ["f"]),
        helper.make_node("Gemm", ["f", "W2", "B2"], ["Y"]),
    ]


def rules(result):
    return [v.rule for v in result.violations]


def test_valid_cnn_is_accepted():
    result = parse_model(make_model(cnn_nodes()))
    assert result.accepted, result.violations
    assert result.tree[0].startswith("Model")


def test_flatten_is_in_the_alphabet():
    # The course version rejected this valid operator; see test_course_parser_rejects_flatten.
    assert parse_model(make_model(cnn_nodes())).accepted


def test_unknown_operator_violates_alphabet():
    nodes = cnn_nodes()
    nodes[0].op_type = "BilinmeyenKatman"
    result = parse_model(make_model(nodes))
    assert not result.accepted
    assert rules(result) == ["Σ (alphabet)"]
    assert result.violations[0].node_index == 0


def test_node_without_inputs_violates_production():
    nodes = cnn_nodes()
    del nodes[0].input[:]
    result = parse_model(make_model(nodes))
    assert rules(result) == ["Node -> op_type Inputs Outputs"]
    assert "requires 2 to 3" in result.violations[0].message


def test_too_few_inputs_violates_production():
    # The course rule only caught zero inputs; one input is also invalid for Conv.
    nodes = cnn_nodes()
    del nodes[0].input[1:]
    assert rules(parse_model(make_model(nodes))) == ["Node -> op_type Inputs Outputs"]


def test_constant_without_inputs_is_accepted():
    nodes = [helper.make_node("Constant", [], ["Y"],
                              value=numpy_helper.from_array(np.ones(1, dtype=np.float32)))]
    assert parse_model(make_model(nodes)).accepted


def test_undefined_input_violates_define_before_use():
    nodes = cnn_nodes()
    nodes[1].input[0] = "nobody_made_this"
    result = parse_model(make_model(nodes))
    assert "define before use" in rules(result)


def test_nodes_out_of_order_violate_define_before_use():
    nodes = cnn_nodes()
    nodes[0], nodes[1] = nodes[1], nodes[0]
    assert "define before use" in rules(parse_model(make_model(nodes)))


def test_duplicate_output_violates_single_definition():
    nodes = cnn_nodes()
    nodes[1].output[0] = "c"
    nodes[2].input[0] = "c"
    assert "single definition" in rules(parse_model(make_model(nodes)))


def test_unproduced_graph_output_is_rejected():
    result = parse_model(make_model(cnn_nodes(), outputs=("Y", "missing")))
    assert rules(result) == ["outputs produced"]


def test_operator_not_in_imported_opset():
    # Gelu entered ai.onnx at opset 20, so an opset 13 model cannot use it.
    nodes = cnn_nodes()
    nodes[1].op_type = "Gelu"
    assert rules(parse_model(make_model(nodes))) == ["Σ (alphabet)"]


def test_custom_operator_needs_explicit_permission():
    nodes = cnn_nodes()
    nodes[1] = helper.make_node("AutomataGate", ["c"], ["r"], domain="bdo_proje")
    model = make_model(nodes, custom_domains=("bdo_proje",))
    assert rules(parse_model(model)) == ["Σ (alphabet)"]
    assert parse_model(model, {("bdo_proje", "AutomataGate")}).accepted


def test_corrupt_file_fails_at_start_symbol(tmp_path):
    path = tmp_path / "broken.onnx"
    path.write_bytes(b"this is not a protobuf")
    result = parse_file(path)
    assert rules(result) == ["S -> Model"]


def test_course_parser_rejects_flatten(tmp_path):
    """Documents the course version's false rejection that this parser fixes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "course"))
    from parser_course import formal_language_parser

    path = tmp_path / "valid.onnx"
    onnx.save(make_model(cnn_nodes()), path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        formal_language_parser(str(path))
    assert "REJECTED" in out.getvalue()
    assert parse_file(path).accepted
