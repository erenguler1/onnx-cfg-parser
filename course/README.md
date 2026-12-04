# Course version

The code as submitted for *Formal Languages and Automata* (Biçimsel Diller ve Otomata), spring 2026, Group 11. It is kept unchanged for reference; the improved parser lives in [`src/onnx_cfg_parser`](../src/onnx_cfg_parser).

| File | Content | Author |
| --- | --- | --- |
| `CIFAR10_onnx_parser.ipynb` | Original Colab notebook (outputs cleared) | Cem Bakan, Muhammed Yıldırım |
| `model.py` | CNN used as the parser's test subject (4 conv layers, 2 max-pool, 1 linear) | Cem Bakan |
| `train_export_cifar10.py` | Train on CIFAR-10 for one epoch, export to ONNX (opset 11) | Cem Bakan |
| `inject_faults.py` | Build the alphabet-violation and hierarchy-violation models | Muhammed Yıldırım |
| `parser_course.py` | Parser: checks every operator against a fixed alphabet and rejects nodes without inputs | Cem Bakan |

The `.py` files are extracted from the notebook; display-only cells were removed and the logic is unchanged.

## Run

```bash
cd course
python inject_faults.py      # writes CIFAR10_classifier.onnx and the two broken models
python parser_course.py      # parses all three
```

Result: the valid model is accepted and both broken models are rejected, as in the report.

## Known limitation

The alphabet is a fixed list of six operators (`Gemm, Relu, Conv, Sigmoid, Reshape, MaxPool`). `train_export_cifar10.py` exports with opset 11, which writes the flatten step as a `Flatten` operator, so the parser rejects that valid model. The notebook still showed a successful parse because its last cell re-exported the model with the default exporter, which writes `Reshape` instead, and overwrote the file. The same rule would also reject valid operators such as `Add`, `BatchNormalization` or `Softmax`, and the "no inputs" rule would reject `Constant`, which legitimately has no inputs. Both issues are addressed in `src/onnx_cfg_parser`.
