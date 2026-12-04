"""Validate an ONNX model against a context-free grammar of the ONNX schema.

The grammar (see docs/grammar.md):

    S         -> Model
    Model     -> OpsetImports Graph
    Graph     -> Inputs Initializers NodeList Outputs
    NodeList  -> Node NodeList | ε
    Node      -> op_type Inputs Outputs        with op_type in Σ

Σ, the alphabet, is the set of operators that the ONNX operator registry defines
for the model's opset version, plus any custom operators the caller allows.

On top of the grammar, three context-sensitive rules are checked, the way a
compiler's semantic analysis runs after parsing:

    - every value a node reads is defined before it is used
    - no value is defined twice
    - every graph output is produced
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import onnx
from onnx import defs

DEFAULT_DOMAINS = ("", "ai.onnx")


@dataclass
class Violation:
    rule: str
    message: str
    node_index: int | None = None

    def __str__(self) -> str:
        where = f"node {self.node_index}: " if self.node_index is not None else ""
        return f"[{self.rule}] {where}{self.message}"


@dataclass
class ParseResult:
    path: str | None
    accepted: bool
    violations: list[Violation] = field(default_factory=list)
    tree: list[str] = field(default_factory=list)


def _opset_versions(model: onnx.ModelProto) -> dict[str, int]:
    versions = {}
    for imp in model.opset_import:
        domain = "" if imp.domain in DEFAULT_DOMAINS else imp.domain
        versions[domain] = imp.version
    return versions


def _schema(op_type: str, domain: str, version: int):
    """Return the operator schema valid at this opset version, or None if op_type is not in Σ."""
    try:
        return defs.get_schema(op_type, version, domain)
    except defs.SchemaError:
        return None


def parse_model(
    model: onnx.ModelProto,
    allowed_custom_ops: set[tuple[str, str]] | None = None,
    path: str | None = None,
) -> ParseResult:
    """Parse a loaded model. allowed_custom_ops holds (domain, op_type) pairs to add to Σ."""
    allowed_custom_ops = allowed_custom_ops or set()
    violations: list[Violation] = []
    tree: list[str] = []

    # Model -> OpsetImports Graph
    opsets = _opset_versions(model)
    if not opsets:
        violations.append(Violation("Model -> OpsetImports Graph", "model declares no opset import"))
    if not model.HasField("graph"):
        violations.append(Violation("Model -> OpsetImports Graph", "model has no graph"))
        return ParseResult(path, False, violations, tree)

    opset_text = ", ".join(f"{d or 'ai.onnx'}:{v}" for d, v in sorted(opsets.items()))
    tree.append(f"Model (ir_version={model.ir_version}, opset={opset_text})")

    # Graph -> Inputs Initializers NodeList Outputs
    graph = model.graph
    initializer_names = {init.name for init in graph.initializer}
    graph_input_names = [i.name for i in graph.input if i.name not in initializer_names]
    tree.append(f"└── Graph '{graph.name}'")
    tree.append(f"    ├── Inputs: {', '.join(graph_input_names) or '(none)'}")
    tree.append(f"    ├── Initializers: {len(initializer_names)}")
    tree.append(f"    ├── NodeList ({len(graph.node)} nodes)")

    defined = set(i.name for i in graph.input) | initializer_names

    # NodeList -> Node NodeList | ε
    for index, node in enumerate(graph.node):
        domain = "" if node.domain in DEFAULT_DOMAINS else node.domain
        node_problems: list[Violation] = []

        # Node -> op_type Inputs Outputs, with op_type in Σ
        schema = None
        if (node.domain, node.op_type) in allowed_custom_ops:
            pass
        elif domain not in opsets:
            node_problems.append(Violation(
                "Node -> op_type Inputs Outputs",
                f"'{node.op_type}' uses domain '{node.domain}', which the model does not import",
                index))
        else:
            schema = _schema(node.op_type, domain, opsets[domain])
            if schema is None:
                node_problems.append(Violation(
                    "Σ (alphabet)",
                    f"'{node.op_type}' is not an operator of {domain or 'ai.onnx'} opset {opsets[domain]}",
                    index))

        # Arity: the number of inputs and outputs the operator's production allows
        if schema is not None:
            n_in, n_out = len(node.input), len(node.output)
            max_in = schema.max_input if schema.max_input < 2**31 - 1 else None
            if n_in < schema.min_input or (max_in is not None and n_in > max_in):
                if max_in is None:
                    expected = f"at least {schema.min_input}"
                elif max_in == schema.min_input:
                    expected = f"{max_in}"
                else:
                    expected = f"{schema.min_input} to {max_in}"
                node_problems.append(Violation(
                    "Node -> op_type Inputs Outputs",
                    f"{node.op_type} has {n_in} inputs, its production requires {expected}",
                    index))
            if n_out < schema.min_output:
                node_problems.append(Violation(
                    "Node -> op_type Inputs Outputs",
                    f"{node.op_type} has {n_out} outputs, its production requires at least {schema.min_output}",
                    index))

        # Context-sensitive: every input is defined before it is used
        for name in node.input:
            if name and name not in defined:
                node_problems.append(Violation(
                    "define before use",
                    f"{node.op_type} reads '{name}', which is not a graph input, an initializer or an earlier output",
                    index))

        # Context-sensitive: no value is defined twice
        for name in node.output:
            if name and name in defined:
                node_problems.append(Violation(
                    "single definition",
                    f"{node.op_type} redefines '{name}'",
                    index))
            if name:
                defined.add(name)

        mark = " ✗" if node_problems else ""
        inputs = ", ".join(n or "∅" for n in node.input) or "∅"
        outputs = ", ".join(node.output)
        prefix = "    │   ├──" if index < len(graph.node) - 1 else "    │   └──"
        tree.append(f"{prefix} [{index}] {node.op_type}({inputs}) -> {outputs}{mark}")
        violations.extend(node_problems)

    # Context-sensitive: every graph output is produced
    output_names = [o.name for o in graph.output]
    if not output_names:
        violations.append(Violation("Graph -> Inputs Initializers NodeList Outputs", "graph has no outputs"))
    for name in output_names:
        if name not in defined:
            violations.append(Violation("outputs produced", f"graph output '{name}' is never produced"))
    tree.append(f"    └── Outputs: {', '.join(output_names) or '(none)'}")

    return ParseResult(path, not violations, violations, tree)


def parse_file(path: str | Path, allowed_custom_ops: set[tuple[str, str]] | None = None) -> ParseResult:
    """Load and parse an .onnx file. A file that is not a valid ONNX protobuf fails at S -> Model."""
    path = str(path)
    try:
        model = onnx.load(path)
    except Exception as exc:  # protobuf decode errors have several types
        return ParseResult(path, False, [Violation("S -> Model", f"file is not a valid ONNX model ({exc})")])
    return parse_model(model, allowed_custom_ops, path)
