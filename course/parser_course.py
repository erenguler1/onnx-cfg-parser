"""Formal-language parser for ONNX models (course version, unchanged)."""
import onnx

DIL_ALFABESI = ["Gemm", "Relu", "Conv", "Sigmoid","Reshape" , "MaxPool"]

def formal_language_parser(file_path):
    print(f"\n==================================================")
    print(f"🔍 ANALİZ BAŞLADI: '{file_path}'")
    print(f"==================================================")

    try:
        loaded_model = onnx.load(file_path)
    except Exception as e:
        print("❌ KRİTİK SÖZDİZİMİ HATASI (FATAL SYNTAX ERROR)!")
        print(f"-> Dosya yapısı Protobuf şemasına uygun değil. S -> Model başarısız.")
        print("--- PARSE İŞLEMİ BAŞARISIZ. ---")
        return

    print("--- PARSE AĞACI BAŞLANGICI ---")
    print(f"KÖK DÜĞÜM (S): Model (ONNX Sürümü: {loaded_model.ir_version})")

    graph = loaded_model.graph
    print(f"  |--> GEÇİŞ: Graph (İsim: {graph.name})")
    print("       |--> GEÇİŞ: NodeList (Üretim Kuralları İşleniyor...)")

    for i, node in enumerate(graph.node):

        if node.op_type not in DIL_ALFABESI:
            print(f"            |")
            print(f"            +--> [X] Node {i}: OPERATÖR = '{node.op_type}' ❌ <-- [SÖZDİZİMİ HATASI!]")
            print(f"            |    |")
            print(f"            |    +-- Girdiler: {list(node.input)}")
            print(f"            |    +-- Çıktılar: {list(node.output)}")
            print(f"\n❌ PARSE İHLALİ: '{node.op_type}' sembolü dilin alfabesinde (" + r"$\Sigma$" + ") tanımlı değildir!")
            print("--- AYRIŞTIRMA AĞACI YARIDA KESİLDİ (REJECTED) ---")
            return

        if len(node.input) == 0:
            print(f"            |")
            print(f"            +--> [X] Node {i}: OPERATÖR = {node.op_type} ❌ <-- [GRAMER KURALI İHLALİ!]")
            print(f"            |    |")
            print(f"            |    +-- Girdiler: [] (BOŞ!)")
            print(f"\n❌ PARSE İHLALİ: Düğümün girdi alfabesi boş bırakılamaz, üretim kuralı reddedildi!")
            print("--- AYRIŞTIRMA AĞACI YARIDA KESİLDİ (REJECTED) ---")
            return

        print(f"            |")
        print(f"            +--> Node {i}: Operatör = {node.op_type}")
        print(f"                 |-- Girdiler: {list(node.input)}")
        print(f"                 +-- Çıktılar: {list(node.output)}")

    print("\n✅ PARSE İŞLEMİ BAŞARILI. SÖZDİZİMİ DOĞRU. DİL KABUL EDİLDİ. ---")

if __name__ == "__main__":
    formal_language_parser("CIFAR10_classifier.onnx")
    formal_language_parser("alfabe_bozuk.onnx")
    formal_language_parser("hiyerarsi_bozuk.onnx")