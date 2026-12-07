// V3 (off-heap) counterpart of Java_com_tencent_angel_pytorch_Torch_backward.
//
// The graph-specific gcnBackwardV3 cannot serve recommendation models: its
// parameter parser knows only GCN keys, and model.h::backward() expects
// forward_ to return an output tensor (it then calls module.loss()). CTR
// forward_ already returns a scalar loss, so the correct counterpart is
// TorchModel::recommend_backward(), exactly like the V2 heap entry point.
//
// Layout of every 1-D off-heap slot exported by GNNUnsafeParams:
//   struct[0] = data pointer, struct[1] = element count.
// This mirrors angel::parse_unsafe_param's 1-D overload.

#include <angel/pytorch/angel_torch.h>
#include <angel/pytorch/model.h>
#include <angel/pytorch/utils.h>
#include <angel/pytorch/parse_unsafe_param.h>
#include <angel/commons.h>

#include <jni.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace angel;

typedef std::map<std::string, long> ParamMap;

long *slot(ParamMap &m, const std::string &key) {
  return reinterpret_cast<long *>(require_param_address(m, key));
}

void ctrJniException(JNIEnv *env, const char *type, const char *message) {
  if (env->ExceptionCheck()) return;
  jclass exception = env->FindClass(type);
  if (exception != nullptr) {
    env->ThrowNew(exception, message);
    env->DeleteLocalRef(exception);
  }
}

void ctrJniException(JNIEnv *env, const std::exception &failure) {
  ctrJniException(env, dynamic_cast<const std::invalid_argument *>(&failure)
      ? "java/lang/IllegalArgumentException" : "java/lang/RuntimeException", failure.what());
}

int ctrIndexLength(ParamMap &m) {
  const int length = get_unsafe_array_length(m, "index");
  if (get_unsafe_array_length(m, "feats") != length ||
      get_unsafe_array_length(m, "values") != length) {
    throw std::invalid_argument("Recommendation index, feats and values lengths differ");
  }
  return length;
}

void add1d(std::vector<torch::jit::IValue> *inputs,
           std::vector<CtrUnsafeBuffer> *buffers,
           ParamMap &m, const std::string &key,
           const torch::TensorOptions &option) {
  if (!contains(m, key)) return;
  const int len = get_unsafe_array_length(m, key);
  void *data = reinterpret_cast<void *>(slot(m, key)[0]);
  inputs->emplace_back(len == 0 ? torch::empty({0}, option)
      : torch::from_blob(data, {len}, option));
  buffers->push_back({key, data, len, {}});
}

void addEmbedding(std::vector<torch::jit::IValue> *inputs,
                  std::vector<CtrUnsafeBuffer> *buffers,
                  ParamMap &m, int indexLen) {
  if (!contains(m, "embedding")) return;
  const int length = get_unsafe_array_length(m, "embedding");
  require_param_address(m, "embedding_dim");
  const int dim = get_single_int_value(m, "embedding_dim");
  if (dim <= 0 || length % dim != 0 ||
      checked_unsafe_numel({indexLen, dim}, "embedding") != length) {
    throw std::invalid_argument("Recommendation embedding length or dimension mismatch");
  }
  void *data = reinterpret_cast<void *>(slot(m, "embedding")[0]);
  inputs->emplace_back(length == 0 ? torch::empty({indexLen, dim}, TORCH_OPTION_FLOAT_GRAD)
      : torch::from_blob(data, {indexLen, dim}, TORCH_OPTION_FLOAT_GRAD));
  buffers->push_back({"embedding", data, length, {}});
}

void addMats(std::vector<torch::jit::IValue> *inputs,
             std::vector<CtrUnsafeBuffer> *buffers, ParamMap &m) {
  if (!contains(m, "mats") && !contains(m, "mats_sizes")) return;
  const int length = get_unsafe_array_length(m, "mats");
  const int n = get_unsafe_array_length(m, "mats_sizes");
  if (n % 2 != 0) throw std::invalid_argument("Recommendation mats_sizes must contain shape pairs");
  float *data = reinterpret_cast<float *>(slot(m, "mats")[0]);
  const int *sizes = reinterpret_cast<const int *>(slot(m, "mats_sizes")[0]);
  CtrUnsafeBuffer buffer{"mats", data, length, {}};
  int64_t offset = 0;
  for (int i = 0; i < n; i += 2) {
    const int64_t count = checked_unsafe_numel({sizes[i], sizes[i + 1]}, "mats");
    if (count > std::numeric_limits<int64_t>::max() - offset || count > length - offset) {
      throw std::invalid_argument("Recommendation mats shapes exceed buffer capacity");
    }
    buffer.slices.emplace_back(offset, count);
    offset += count;
  }
  if (offset != length) throw std::invalid_argument("Recommendation mats length does not match shapes");
  std::vector<at::Tensor> tensors;
  tensors.reserve(buffer.slices.size());
  for (size_t i = 0; i < buffer.slices.size(); ++i) {
    const std::vector<int64_t> shape{sizes[2 * i], sizes[2 * i + 1]};
    tensors.push_back(buffer.slices[i].second == 0 ? torch::empty(shape, TORCH_OPTION_FLOAT_GRAD)
        : torch::from_blob(data + buffer.slices[i].first, shape, TORCH_OPTION_FLOAT_GRAD));
  }
  inputs->emplace_back(tensors);
  buffers->push_back(std::move(buffer));
}

void copyCtrGradient(const at::Tensor &tensor, const CtrUnsafeBuffer &buffer,
                     int64_t offset, int64_t capacity) {
  if (!tensor.grad().defined()) return;
  const auto gradient = tensor.grad();
  const int64_t count = gradient.numel();
  if (gradient.scalar_type() != torch::kFloat || !gradient.device().is_cpu() ||
      offset < 0 || capacity < 0 || buffer.capacity < 0 || offset > buffer.capacity ||
      capacity > buffer.capacity - offset || count > capacity ||
      static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / sizeof(float) ||
      (count > 0 && buffer.data == nullptr)) {
    throw std::invalid_argument("Recommendation gradient shape, dtype or capacity mismatch: " + buffer.key);
  }
  if (count > 0) {
    const auto contiguous = gradient.contiguous();
    std::memcpy(reinterpret_cast<float *>(buffer.data) + offset,
                contiguous.data_ptr<float>(), static_cast<size_t>(count) * sizeof(float));
  }
}

}  // namespace

namespace angel {

void ctr_add_parameters_v3(std::vector<torch::jit::IValue> *inputs,
    std::vector<CtrUnsafeBuffer> *buffers, std::map<std::string, long> &m) {
  require_param_address(m, "batch_size");
  const int batchSize = get_single_int_value(m, "batch_size");
  if (batchSize < 0) throw std::invalid_argument("Negative recommendation batch size");
  const int indexLen = ctrIndexLength(m);
  get_unsafe_array_length(m, "targets");
  inputs->emplace_back(batchSize);
  inputs->emplace_back(static_cast<int>(1));
  buffers->push_back({"batch_size", nullptr, 0, {}});
  buffers->push_back({"training", nullptr, 0, {}});
  add1d(inputs, buffers, m, "index", TORCH_OPTION_INT64);
  add1d(inputs, buffers, m, "feats", TORCH_OPTION_INT64);
  add1d(inputs, buffers, m, "values", TORCH_OPTION_FLOAT);
  add1d(inputs, buffers, m, "targets", TORCH_OPTION_FLOAT);
  add1d(inputs, buffers, m, "bias", TORCH_OPTION_FLOAT_GRAD);
  add1d(inputs, buffers, m, "weights", TORCH_OPTION_FLOAT_GRAD);
  addEmbedding(inputs, buffers, m, indexLen);
  addMats(inputs, buffers, m);
  add1d(inputs, buffers, m, "fields", TORCH_OPTION_INT64);
  add1d(inputs, buffers, m, "dense_inputs", TORCH_OPTION_FLOAT);
}

void ctr_set_grads_v3(std::vector<torch::jit::IValue> &inputs,
                     const std::vector<CtrUnsafeBuffer> &buffers) {
  if (inputs.size() != buffers.size()) {
    throw std::invalid_argument("Recommendation gradient inputs and buffers are misaligned");
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &buffer = buffers[i];
    if (inputs[i].isTensor()) {
      copyCtrGradient(inputs[i].toTensor(), buffer, 0, buffer.capacity);
    } else if (inputs[i].isTensorList()) {
      const auto list = inputs[i].toTensorList();
      if (list.size() != buffer.slices.size()) {
        throw std::invalid_argument("Recommendation gradient tensor-list layout mismatch");
      }
      for (size_t j = 0; j < list.size(); ++j) {
        copyCtrGradient(list.get(j), buffer, buffer.slices[j].first, buffer.slices[j].second);
      }
    }
  }
}

}  // namespace angel

// JNI requires C linkage. The existing entries get it from the declarations
// inside angel_torch.h's `extern "C" {}` block; this new entry has no header
// declaration, so wrap the definition explicitly (otherwise the symbol is
// C++-mangled and the JVM raises UnsatisfiedLinkError).
extern "C" {

JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_forwardV3
  (JNIEnv *env, jclass jcls, jlong jptr, jlong param_address, jboolean serving) {
  using namespace angel;
  try {
    if (jptr == 0 || param_address == 0) {
      throw std::invalid_argument("Recommendation forwardV3 requires a model and parameters");
    }
    DEFINE_MODEL_PTR(angel::TorchModel, jptr);
    torch::NoGradGuard no_grad;
    ParamMap m;
    get_key_to_param(static_cast<long>(param_address), m);
    std::vector<torch::jit::IValue> inputs;
    std::vector<CtrUnsafeBuffer> ptrs;
    require_param_address(m, "batch_size");
    const int batch_size = get_single_int_value(m, "batch_size");
    const int multi_output = contains(m, "multi_forward_out")
        ? get_single_int_value(m, "multi_forward_out") : 1;
    const int training = contains(m, "multi_forward_out") && contains(m, "training")
        ? get_single_int_value(m, "training") : 0;
    TORCH_CHECK(batch_size >= 0 && multi_output > 0, "Invalid recommendation output shape");
    const int index_len = ctrIndexLength(m);
    inputs.emplace_back(batch_size);
    inputs.emplace_back(training);
    ptrs.push_back({"batch_size", nullptr, 0, {}});
    ptrs.push_back({"training", nullptr, 0, {}});
    add1d(&inputs, &ptrs, m, "index", TORCH_OPTION_INT64);
    add1d(&inputs, &ptrs, m, "feats", TORCH_OPTION_INT64);
    add1d(&inputs, &ptrs, m, "values", TORCH_OPTION_FLOAT);
    add1d(&inputs, &ptrs, m, "values", TORCH_OPTION_FLOAT);
    const auto type = ptr->get_type();
    if (serving) {
      if (type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD) {
        add1d(&inputs, &ptrs, m, "fields", TORCH_OPTION_INT64);
      }
    } else {
      TORCH_CHECK(type == angel::TorchModelType::BIAS_WEIGHT ||
                  type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING ||
                  type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS ||
                  type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD,
                  "Unsupported recommendation forwardV3 model type");
      add1d(&inputs, &ptrs, m, "bias", TORCH_OPTION_FLOAT_GRAD);
      add1d(&inputs, &ptrs, m, "weights", TORCH_OPTION_FLOAT_GRAD);
      if (type != angel::TorchModelType::BIAS_WEIGHT) {
        addEmbedding(&inputs, &ptrs, m, index_len);
      }
      if (type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS ||
          type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD) {
        addMats(&inputs, &ptrs, m);
      }
      if (type == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD) {
        add1d(&inputs, &ptrs, m, "fields", TORCH_OPTION_INT64);
      }
      add1d(&inputs, &ptrs, m, "dense_inputs", TORCH_OPTION_FLOAT);
    }
    auto output = (serving ? ptr->serving_forward(inputs) : ptr->forward(inputs).toTensor())
        .contiguous();
    const int64_t count = static_cast<int64_t>(batch_size) * (serving ? 1 : multi_output);
    TORCH_CHECK(output.scalar_type() == torch::kFloat && output.device().is_cpu() &&
                output.numel() == count,
                "Recommendation output shape or dtype does not match forward contract");
    TORCH_CHECK(count <= std::numeric_limits<jsize>::max(), "Recommendation output is too large");
    jfloatArray result = env->NewFloatArray(static_cast<jsize>(count));
    if (result == nullptr) return nullptr;
    if (count > 0) {
      env->SetFloatArrayRegion(result, 0, static_cast<jsize>(count), output.data_ptr<float>());
      if (env->ExceptionCheck()) return nullptr;
    }
    return result;
  } catch (const std::exception &failure) {
    ctrJniException(env, failure);
    return nullptr;
  } catch (...) {
    ctrJniException(env, "java/lang/RuntimeException", "Unknown native recommendation forwardV3 failure");
    return nullptr;
  }
}

JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_backwardV3
  (JNIEnv *env, jclass jcls, jlong jptr, jlong param_address) {
  using namespace angel;
  try {
    if (jptr == 0 || param_address == 0) {
      throw std::invalid_argument("Recommendation backwardV3 requires a model and parameters");
    }
    DEFINE_MODEL_PTR(angel::TorchModel, jptr);
    ParamMap m;
    get_key_to_param(static_cast<long>(param_address), m);
    std::vector<torch::jit::IValue> inputs;
    std::vector<CtrUnsafeBuffer> buffers;
    ctr_add_parameters_v3(&inputs, &buffers, m);
    const auto loss = ptr->recommend_backward(inputs);
    ctr_set_grads_v3(inputs, buffers);
    return loss;
  } catch (const std::exception &failure) {
    ctrJniException(env, failure);
    return 0;
  } catch (...) {
    ctrJniException(env, "java/lang/RuntimeException", "Unknown native recommendation backwardV3 failure");
    return 0;
  }
}

}  // extern "C"
