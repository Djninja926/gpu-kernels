#include <torch/extension.h>

torch::Tensor residual_add(const torch::Tensor& x, const torch::Tensor& residual);
torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& weight, double eps);
torch::Tensor fp8_quant(const torch::Tensor& x, const torch::Tensor& scale, at::ScalarType out_dtype);
void kv_cache_write(const torch::Tensor& key, const torch::Tensor& value,
                    torch::Tensor& key_cache, torch::Tensor& value_cache,
                    const torch::Tensor& slot_mapping);
torch::Tensor fused_add_rmsnorm_quant(const torch::Tensor& x, torch::Tensor& residual,
                                      const torch::Tensor& weight, const torch::Tensor& scale,
                                      double eps, at::ScalarType out_dtype);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("residual_add", &residual_add, "out = x + residual");
  m.def("rmsnorm", &rmsnorm, "RMSNorm with weight");
  m.def("fp8_quant", &fp8_quant, "BF16 to FP8 E4M3 with a per-tensor scale");
  m.def("kv_cache_write", &kv_cache_write, "Write K and V into a paged cache");
  m.def("fused_add_rmsnorm_quant", &fused_add_rmsnorm_quant,
        "residual += x; out = fp8(rmsnorm(residual) * weight / scale)");
}
