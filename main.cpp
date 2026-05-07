#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>

// ==========================================
// 1. OTOMATIN DURUM GEÇİŞ KURALLARI (Kernel)
// ==========================================
struct AutomataGateKernel {
    void Compute(OrtKernelContext* context) {
        // En stabil ve modern C++ sarmalayicisi (Wrapper) kullaniyoruz
        Ort::KernelContext ctx(context);

        // Girdi tensorunu al (0. indeks)
        auto input = ctx.GetInput(0);
        const float* input_data = input.GetTensorData<float>();

        // Girdinin boyutlarini (shape) ve toplam eleman sayisini ogren
        auto tensor_info = input.GetTensorTypeAndShapeInfo();
        auto shape = tensor_info.GetShape();
        size_t total_elements = tensor_info.GetElementCount();

        // Cikti tensorunu girdi ile ayni boyutlarda olustur
        auto output = ctx.GetOutput(0, shape.data(), shape.size());
        float* output_data = output.GetTensorMutableData<float>();

        // DFA Mantigi: x > 0.5 ise 1, x < -0.5 ise -1, arasi 0
        for (size_t i = 0; i < total_elements; ++i) {
            if (input_data[i] > 0.5f) {
                output_data[i] = 1.0f;
            }
            else if (input_data[i] < -0.5f) {
                output_data[i] = -1.0f;
            }
            else {
                output_data[i] = 0.0f;
            }
        }
    }
};

// ==========================================
// 2. YENİ SEMBOLÜN ALFABEYE TANITILMASI
// ==========================================
struct AutomataGateCustomOp : Ort::CustomOpBase<AutomataGateCustomOp, AutomataGateKernel> {
    void* CreateKernel(const OrtApi& /*api*/, const OrtKernelInfo* /*info*/) const {
        return new AutomataGateKernel();
    }
    const char* GetName() const { return "AutomataGate"; }
    size_t GetInputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t /*index*/) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetOutputType(size_t /*index*/) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    const char* GetExecutionProviderType() const { return "CPUExecutionProvider"; }
};

// ==========================================
// 3. ANA UYGULAMA
// ==========================================
int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << "BDO Projesi: ONNX Ozel Otomat Baslatiliyor..." << std::endl;
    std::cout << "=========================================\n" << std::endl;

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BDO_Project");
    Ort::SessionOptions session_options;

    // ONNX Runtime alfabesini (Domain) genisletiyoruz
    Ort::CustomOpDomain custom_domain("bdo_proje");
    AutomataGateCustomOp custom_op;
    custom_domain.Add(&custom_op);
    session_options.Add(custom_domain);

    try {
        Ort::Session session(env, L"dfa_model_final.onnx", session_options);

        std::cout << "[+] BASARILI: Model yuklendi!" << std::endl;
        std::cout << "[+] 'bdo_proje::AutomataGate' sembolu otomat tarafindan tanindi!" << std::endl;
        std::cout << "[+] Donanim seviyesinde DFA gecisleri aktif.\n" << std::endl;

    }
    catch (const Ort::Exception& e) {
        std::cerr << "[-] ONNX Runtime Hatasi: " << e.what() << std::endl;
        std::cerr << "[-] HATA NEDENI: dfa_model_final.onnx dosyasi ayni klasorde olmayabilir!" << std::endl;
    }

    std::cout << "Islem tamamlandi. Cikmak icin Enter'a basin..." << std::endl;
    std::cin.get();

    return 0;
}