"""Export the CIFAR-10 CNN with two exporters, inject the course's two faults, and compare
the course parser with onnx_cfg_parser and onnx.checker on every model.

The CNN is exported untrained: the parsers only read the graph structure, not the weights.
Requires: pip install torch onnxscript onnx
Run from the repository root: python scripts/compare_parsers.py
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "course"), str(ROOT / "src")]

from model import CIFAR10ClassifierCNN  # noqa: E402
from parser_course import formal_language_parser  # noqa: E402
from onnx_cfg_parser import parse_file  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "examples"
OUT.mkdir(exist_ok=True)


def export_models():
    model = CIFAR10ClassifierCNN(input_shape=3, hidden_units=32, output_shape=10).eval()
    x = torch.randn(1, 3, 32, 32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(model, x, OUT / "cnn_opset11.onnx", opset_version=11, dynamo=False)
        torch.onnx.export(model, x, OUT / "cnn_default.onnx")

    broken = onnx.load(OUT / "cnn_default.onnx")
    broken.graph.node[0].op_type = "BilinmeyenKatman"
    onnx.save(broken, OUT / "alphabet_violation.onnx")

    broken = onnx.load(OUT / "cnn_default.onnx")
    del broken.graph.node[0].input[:]
    onnx.save(broken, OUT / "hierarchy_violation.onnx")


def course_verdict(path):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        formal_language_parser(str(path))
    return "rejected" if "REJECTED" in out.getvalue() else "accepted"


def checker_verdict(path):
    try:
        onnx.checker.check_model(onnx.load(path))
        return "accepted"
    except Exception:
        return "rejected"


def main():
    export_models()
    cases = [
        ("cnn_opset11.onnx", "valid", "Valid CNN, opset 11 (Flatten)"),
        ("cnn_default.onnx", "valid", "Valid CNN, default exporter (Reshape)"),
        ("alphabet_violation.onnx", "invalid", "Unknown operator BilinmeyenKatman"),
        ("hierarchy_violation.onnx", "invalid", "First Conv's inputs deleted"),
    ]
    print("| Model | Expected | Course parser | onnx_cfg_parser | onnx.checker |")
    print("| --- | --- | --- | --- | --- |")
    for file, expected, label in cases:
        path = OUT / file
        ours = "accepted" if parse_file(path).accepted else "rejected"
        print(f"| {label} | {expected} | {course_verdict(path)} | {ours} | {checker_verdict(path)} |")


if __name__ == "__main__":
    main()
