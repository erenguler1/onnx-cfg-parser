# DFA custom-operator prototype (abandoned direction)

The project's first direction, from spring 2026: embed an automaton inside an ONNX model as a custom operator and run it with ONNX Runtime from C++. After instructor feedback the project moved to validating the ONNX schema with a context-free grammar (see the repository root); this folder keeps the first attempt for reference.

## What it does

1. `build_model.py` trains a small PyTorch classifier on the "even number of 1s" language (8-bit strings), exports it to ONNX (opset 18), and replaces its `Elu` node with a custom operator `bdo_proje::AutomataGate`, saved as `dfa_model_final.onnx`.
2. `main.cpp` registers `AutomataGate` as a custom operator in ONNX Runtime's C++ API and loads the model in a session.

## Limitations

- The `AutomataGate` kernel is a three-level threshold function (> 0.5 → 1, < -0.5 → -1, otherwise 0), not a state machine.
- `main.cpp` loads the model but never runs inference, so the custom operator is registered but not executed.
- The model is trained with `Elu` and the operator is swapped after training, so the trained weights do not match the new operator.
- `main.cpp` passes the model path as a wide string (`L"..."`), which builds only on Windows.

## Build

Requires the ONNX Runtime C++ package, with headers in `include/` and libraries in `lib/`.

```bash
python build_model.py
cmake -S . -B build && cmake --build build
```
