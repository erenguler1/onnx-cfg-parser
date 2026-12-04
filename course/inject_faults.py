"""Create the two broken models for the robustness tests (course version, unchanged).

Note: this re-exports an untrained model with the default exporter and overwrites
CIFAR10_classifier.onnx, as the notebook did.
"""
import warnings

import onnx
import torch

from model import CIFAR10ClassifierCNN

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

model = CIFAR10ClassifierCNN(input_shape=3, hidden_units=32, output_shape=10)
model.eval()
dummy_input = torch.randn(1, 3, 32, 32)
torch.onnx.export(model, dummy_input, "CIFAR10_classifier.onnx")

# Alfabe hatası için düğüm isminin değiştirilmesi
model_alfabe_bozuk = onnx.load("CIFAR10_classifier.onnx")
model_alfabe_bozuk.graph.node[0].op_type = "BilinmeyenKatman"
onnx.save(model_alfabe_bozuk, "alfabe_bozuk.onnx")

# Hiyerarşi hatası için girdi bağlantılarının silinmesi
model_hiyerarsi_bozuk = onnx.load("CIFAR10_classifier.onnx")
del model_hiyerarsi_bozuk.graph.node[0].input[:]
onnx.save(model_hiyerarsi_bozuk, "hiyerarsi_bozuk.onnx")
