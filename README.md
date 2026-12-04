# onnx-cfg-parser

Validates ONNX models the way a compiler front end validates source code: it parses the model against a context-free grammar of the ONNX schema, builds a parse tree, and then checks the context rules a grammar cannot express.

> Started as a course project for *Formal Languages and Automata* (Biçimsel Diller ve Otomata), Computer Engineering, Eskişehir Osmangazi University, spring 2026. The course version is kept in [`course/`](course); [`src/onnx_cfg_parser`](src/onnx_cfg_parser) is a rewrite that fixes its false rejections.

## Why

ONNX is the common format for moving trained models between frameworks (PyTorch, TensorFlow) and runtimes (ONNX Runtime, TensorRT). An `.onnx` file is a Protocol Buffers message whose structure is fixed by `onnx.proto`, so it can be read as a sentence in a formal language: a model contains a graph, a graph contains a list of nodes, each node is an operator with inputs and outputs. A parser for that language can reject a broken model before it reaches a runtime.

## Example

```text
$ python -m onnx_cfg_parser examples/cnn_default.onnx examples/alphabet_violation.onnx
== examples/cnn_default.onnx
Model (ir_version=10, opset=ai.onnx:20)
└── Graph 'main_graph'
    ├── Inputs: x
    ├── Initializers: 11
    ├── NodeList (12 nodes)
    │   ├── [0] Conv(x, block_1.0.weight, block_1.0.bias) -> conv2d
    │   ├── [1] Relu(conv2d) -> relu
    │   ...
    │   ├── [10] Reshape(max_pool2d_1, val_5) -> view
    │   └── [11] Gemm(view, classifier.1.weight, classifier.1.bias) -> linear
    └── Outputs: linear
ACCEPTED

== examples/alphabet_violation.onnx
...
    │   ├── [0] BilinmeyenKatman(x, block_1.0.weight, block_1.0.bias) -> conv2d ✗
...
REJECTED (1 violation)
  [Σ (alphabet)] node 0: 'BilinmeyenKatman' is not an operator of ai.onnx opset 20
```

## The grammar

```
S             → Model
Model         → OpsetImports Graph
Graph         → Inputs Initializers NodeList Outputs
NodeList      → Node NodeList | ε
Node          → op_type NodeInputs NodeOutputs     op_type ∈ Σ
```

- **Σ (alphabet)** is every operator the ONNX operator registry defines for the model's opset version, plus custom operators allowed with `--allow-op`.
- **Input and output counts** of each node come from its operator's schema (`Conv` takes 2 to 3 inputs, `Constant` none).
- **Context-sensitive rules** run after parsing, like a compiler's semantic analysis: every value is defined before it is used, no value is defined twice, every graph output is produced.

Details and the rule-to-check mapping: [`docs/grammar.md`](docs/grammar.md).

## Results

The course project's CIFAR-10 CNN (4 convolution layers, 2 max-pool, 1 linear layer) exported with two exporters, plus the two fault-injection cases from the course project ([`scripts/compare_parsers.py`](scripts/compare_parsers.py)). The parsers read only the graph structure, so the script exports the network untrained:

| Model | Expected | Course parser | onnx_cfg_parser | onnx.checker |
| --- | --- | --- | --- | --- |
| Valid CNN, opset 11 (`Flatten`) | valid | **rejected** | accepted | accepted |
| Valid CNN, default exporter (`Reshape`) | valid | accepted | accepted | accepted |
| Unknown operator `BilinmeyenKatman` | invalid | rejected | rejected | rejected |
| First `Conv`'s inputs deleted | invalid | rejected | rejected | rejected |

The course parser used a fixed six-operator alphabet, so it rejected a valid model whenever the exporter wrote `Flatten` instead of `Reshape`. This version matches `onnx.checker` on all four cases while also producing a parse tree and naming the grammar rule each violation breaks.

## What changed from the course version

| | Course version | onnx_cfg_parser |
| --- | --- | --- |
| Alphabet | Fixed list of 6 operators | ONNX operator registry for the model's opset |
| Node inputs | Rejects only zero inputs | Checks the schema's bounds (rejects `Conv` with 1 input, accepts `Constant` with 0) |
| Context rules | None | Define before use, single definition, outputs produced |
| Errors | Stops at the first one | Reports all, each tagged with its rule |
| Interface | Notebook prints | Library, command line, exit code |
| Tests | Manual runs | 14 pytest cases |

## Quick start

```bash
pip install -e .
python -m onnx_cfg_parser model.onnx            # parse tree and verdict
python -m onnx_cfg_parser --no-tree *.onnx      # verdicts only; exit code 1 if any is rejected
python -m onnx_cfg_parser --allow-op bdo_proje::AutomataGate model.onnx

pip install pytest torch onnxscript
pytest                                          # 14 tests
python scripts/compare_parsers.py               # reproduces the results table
```

As a library:

```python
from onnx_cfg_parser import parse_file

result = parse_file("model.onnx")
print(result.accepted)
for v in result.violations:
    print(v.rule, v.node_index, v.message)
```

## Repository structure

```
.
├── src/onnx_cfg_parser/      # parser, command line
├── tests/                    # pytest cases on hand-made graphs
├── scripts/compare_parsers.py
├── docs/grammar.md           # grammar, context rules, rule-to-check mapping
├── course/                   # course version, unchanged (notebook, model, export, fault injection, parser)
└── prototypes/dfa-custom-op/ # first project direction: automaton as a custom ONNX Runtime operator (C++)
```

The project first tried to embed an automaton in a model as a custom ONNX Runtime operator ([`prototypes/dfa-custom-op`](prototypes/dfa-custom-op)); after instructor feedback it moved to validating the ONNX schema with a context-free grammar.

## Limitations

- Subgraphs (bodies of `If`, `Loop`, `Scan`) are not descended into.
- Attributes, tensor types and shapes are not checked; use `onnx.checker` and shape inference for those.

## Team

Course project, Group 11:

| Member | Role |
| --- | --- |
| Muhammed Yıldırım (coordinator) | Fault injection and parser robustness tests |
| Cem Bakan | CNN model, ONNX export, course parser |
| Hakan Dal | Mapping the ONNX schema to a context-free grammar |
| Hacı Ali Erden | Goals, literature, background on ONNX and CFG |
| Eren Güler | Project management (JIRA, effort tracking, meeting reports) |

`onnx_cfg_parser`, the tests and the comparison script (December 2026) are by Eren Güler.

Instructors: Prof. Dr. Ahmet Yazıcı, Dr. Elif Değirmenci

## References

1. ONNX Intermediate Representation specification: https://github.com/onnx/onnx/blob/main/docs/IR.md
2. ONNX operator schemas: https://github.com/onnx/onnx/blob/main/docs/Operators.md
3. J. E. Hopcroft, R. Motwani, J. D. Ullman, *Introduction to Automata Theory, Languages, and Computation*, 3rd ed., Addison-Wesley, 2006.
4. CIFAR-10 dataset: https://www.cs.toronto.edu/~kriz/cifar.html
