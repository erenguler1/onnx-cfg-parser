# The ONNX grammar

An ONNX file is a Protocol Buffers message whose structure is fixed by `onnx.proto`. This project reads that structure as a formal language and checks a model the way a compiler front end checks source code: first syntax (the grammar), then semantics (context rules the grammar cannot express).

## Context-free grammar G = (V, Σ, R, S)

- **Start symbol (S):** `Model`
- **Variables (V):** `Model`, `OpsetImports`, `Graph`, `Inputs`, `Initializers`, `NodeList`, `Node`, `Outputs`
- **Alphabet (Σ):** the operator types the model may use. In this implementation Σ is not a fixed list: it is every operator the ONNX operator registry defines for the opset versions the model imports (`Conv`, `Relu`, `Flatten`, `Gemm`, … for `ai.onnx`), plus custom operators the user allows explicitly.
- **Production rules (R):**

```
S             → Model
Model         → OpsetImports Graph
Graph         → Inputs Initializers NodeList Outputs
NodeList      → Node NodeList | ε
Node          → op_type NodeInputs NodeOutputs     op_type ∈ Σ
NodeInputs    → name NodeInputs | ε                count bounded by op_type's schema
NodeOutputs   → name NodeOutputs | ε               count bounded by op_type's schema
```

The bound on `NodeInputs` comes from each operator's schema: `Conv` takes 2 to 3 inputs, `Relu` exactly 1, `Constant` none. Writing one production per operator would make the grammar huge, so the parser reads the bounds from the registry instead.

## Context-sensitive rules

Some rules depend on what appeared earlier in the model, which a context-free grammar cannot express (the same reason a C grammar cannot say "declare a variable before using it"). They are checked after parsing, like a compiler's semantic analysis:

| Rule | Meaning |
| --- | --- |
| Define before use | Every value a node reads is a graph input, an initializer, or an output of an earlier node |
| Single definition | No value name is produced twice |
| Outputs produced | Every graph output is produced by some node or is an input |

ONNX requires nodes to be listed in topological order, so "define before use" is part of the standard, not an extra restriction.

## How the checks map to the rules

| Check | Rule | Example violation |
| --- | --- | --- |
| File decodes as `ModelProto` with a graph | `S → Model`, `Model → OpsetImports Graph` | Corrupt file |
| Operator exists in the registry for the model's opset | `op_type ∈ Σ` | `BilinmeyenKatman` |
| Input and output counts within the schema's bounds | `Node → op_type NodeInputs NodeOutputs` | `Conv` with its inputs deleted |
| Inputs defined earlier | Define before use | A node reading a name no one produced |
| No duplicate outputs | Single definition | Two nodes writing `x` |
| Graph outputs produced | Outputs produced | An output name with no producer |

## Course version vs this version

The course version used a fixed six-operator alphabet and rejected any node with zero inputs. Both rules are approximations of the ones above: the fixed alphabet rejects valid operators such as `Flatten`, and "zero inputs" is wrong for operators such as `Constant` while missing nodes that have some but too few inputs.

## Limitations

- Subgraphs (the bodies of `If`, `Loop`, `Scan`) are not descended into.
- Attributes, tensor types and shapes are not checked; `onnx.checker` and shape inference cover those.
