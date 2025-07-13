// binds the kernels with torch

#include <torch/extension.h>

void softmax_naive_cu(const torch::Tensor &logits, torch::Tensor &y);
void softmax_reduction_cu(const torch::Tensor &logits, torch::Tensor &y);
void softmax_warp_reduction_cu(const torch::Tensor &logits, torch::Tensor &y);
void softmax_unrolled_cu(const torch::Tensor &logits, torch::Tensor &y);

torch::Tensor softmax_naive(torch::Tensor &logits) {
    auto y = torch::empty_like(logits);
    softmax_naive_cu(logits, y);

    return y;
}

torch::Tensor softmax_reduction(torch::Tensor &logits) {
    auto y = torch::empty_like(logits);
    softmax_reduction_cu(logits, y);

    return y;
}

torch::Tensor softmax_warp_reduction(torch::Tensor &logits) {
    auto y = torch::empty_like(logits);
    softmax_warp_reduction_cu(logits, y);

    return y;
}

torch::Tensor softmax_unrolled(torch::Tensor &logits) {
    auto y = torch::empty_like(logits);
    softmax_unrolled_cu(logits, y);

    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_naive", &softmax_naive, "Naive softmax kernel");
    m.def("softmax_reduction", &softmax_reduction, "Reduction optimized softmax kernel");
    m.def("softmax_warp_reduction", &softmax_warp_reduction, "Warp reduction optimised softmax kernel");
    m.def("softmax_unrolled", &softmax_unrolled, "Loop optimised softmax kernel");
}
