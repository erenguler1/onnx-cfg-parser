# ONNX-Based Deterministic Finite Automaton (DFA) Engine

This repository demonstrates the integration of Formal Languages and Automata Theory with modern machine learning frameworks. It provides a complete pipeline to encode Deterministic Finite Automata (DFA) rules into the Open Neural Network Exchange (ONNX) format and execute them using a high-performance C++ inference engine.

## 🚀 Project Architecture

The project is divided into two main components:
1.  **Model Generation (Python):** Defines the states, transitions, and logic of the DFA, compiling them into a standardized `.onnx` computational graph.
2.  **Inference Engine (C++):** A low-level execution environment utilizing `ONNX Runtime` to load the model, feed input strings, and compute whether the sequence is accepted or rejected by the automaton.

## 🛠️ Tech Stack
* **Language:** C++17, Python 3.x
* **Frameworks/Libraries:** ONNX Runtime, CMake
* **Concepts:** State Machines, Graph Execution, Tensor Operations

## 📂 Repository Structure
* `main.cpp`: Core C++ source code for the inference engine.
* `CMakeLists.txt`: Build configuration for compiling the C++ executable.
* `PythonApplication2.py`: Script to generate the ONNX graphs.
* `dfa_model_final.onnx`: Pre-compiled computational graph of the target automaton.

## ⚙️ Build and Execution

### Prerequisites
* CMake (3.14+)
* C++ Compiler (MSVC, GCC, or Clang)
* ONNX Runtime C++ API

### Building from Source
```bash
mkdir build
cd build
cmake ..
cmake --build . --config Release
