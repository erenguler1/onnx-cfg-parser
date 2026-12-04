# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim
import onnx
import onnx.helper as helper

# ==========================================
# 1. VERI SETI: "Cift Sayida 1" Kurali (DFA)
# ==========================================
def generate_data(num_samples=1000, seq_len=8):
    X = torch.randint(0, 2, (num_samples, seq_len)).float()
    y = (X.sum(dim=1) % 2 == 0).float().view(-1, 1)
    return X, y

X_train, y_train = generate_data(1000)

# ==========================================
# 2. MODEL MIMARISI (Yer Tutucu Yaklasimi)
# ==========================================
class FormalLanguageClassifier(nn.Module):
    def __init__(self):
        super(FormalLanguageClassifier, self).__init__()
        self.fc1 = nn.Linear(8, 4)
        
        self.placeholder = nn.ELU() 
        
        self.fc2 = nn.Linear(4, 4)
        self.fc3 = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.placeholder(x) 
        x = self.fc2(x)
        x = self.fc3(x)
        return self.sigmoid(x)

# ==========================================
# 3. EGITIM DONGUSU (Training Loop)
# ==========================================
model = FormalLanguageClassifier()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("--- 1. ASAMA: Egitim Basliyor ---")
for epoch in range(200):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/100, Kayip (Loss): {loss.item():.4f}")

# ==========================================
# 4. SORUNSUZ DISA AKTARIM (PyTorch'u Kandiriyoruz)
# ==========================================
print("\n--- 2. ASAMA: ONNX Donusumu ---")
model.eval() # Modeli cikarim moduna aliyoruz
dummy_input = torch.randn(1, 8)

torch.onnx.export(model, dummy_input, "temp_model.onnx", opset_version=18)
print("-> Gecici model 'temp_model.onnx' olusturuldu.")

# ==========================================
# 5. ONNX GRAMERINI MANIPULE ETME (Hacker Asamasi)
# ==========================================
print("\n--- 3. ASAMA: ONNX Grafigi Modifiye Ediliyor ---")
onnx_model = onnx.load("temp_model.onnx")

for node in onnx_model.graph.node:
    if node.op_type == "Elu":
        node.op_type = "AutomataGate"
        node.domain = "bdo_proje"
        print("-> BASARILI: 'Elu' dugumu 'bdo_proje::AutomataGate' sembolune donusturuldu!")
        break 

onnx_model.opset_import.append(helper.make_opsetid("bdo_proje", 1))
onnx.save(onnx_model, "dfa_model_final.onnx")

print("\nISLEM TAMAM: Egitilmis nihai model 'dfa_model_final.onnx' olarak kaydedildi!")