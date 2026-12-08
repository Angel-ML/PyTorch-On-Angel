//
// Created by leleyu on 2019-05-17.
//

#include <angel/map.h>
#include <angel/pytorch/utils.h>
#include <map>
#include <stdexcept>
#include <string>
#include <angel/commons.h>

namespace angel {
std::vector<at::Tensor> make_mat_tensors(void* data_ptr, void* size_ptr, int n_data, int n_size) {
  auto* data_fptr = reinterpret_cast<float*>(data_ptr);
  auto* size_iptr = reinterpret_cast<int*>(size_ptr);
  int n_sum = 0;
  for (int i = 0; i < n_size; i += 2)
    n_sum += size_iptr[i] * size_iptr[i + 1];

  assert(n_sum == n_data);

  std::vector<at::Tensor> tensors;
  for (int i = 0; i < n_size; i += 2) {
    auto t = torch::from_blob(data_fptr, {size_iptr[i], size_iptr[i + 1]}, TORCH_OPTION_FLOAT_GRAD);
    tensors.push_back(t);
    data_fptr += size_iptr[i] * size_iptr[i + 1];
  }

  return tensors;
}

void set_mat_grads(JNIEnv* env, const std::vector<at::Tensor>& tensors, jfloatArray jmats,
                   void* size_ptr, int n_size) {
  auto* size_iptr = reinterpret_cast<int*>(size_ptr);
  int start = 0;
  for (int i = 0; i < n_size; i += 2) {
    int len = size_iptr[i] * size_iptr[i + 1];
    env->SetFloatArrayRegion(jmats, start, len, tensors[i / 2].data<float>());
    start += len;
  }
}

void add_input(JNIEnv* env,
  std::vector<torch::jit::IValue>* inputs,
  std::vector<std::pair<std::string, void*>> *ptrs,
  jobject params,
  const std::vector<int64_t>& sizes,
  const torch::TensorOptions& option,
  const std::string& key) {
  auto array = (jarray) angel::jni_map_get(env, params, env->NewStringUTF(key.data()));
  add_input(env, inputs, ptrs, array, sizes, option, key);
}

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions& option,
               const std::string& key) {
  auto array = (jarray) angel::jni_map_get(env, params, env->NewStringUTF(key.data()));
  add_input(env, inputs, ptrs, array, {env->GetArrayLength(array)}, option, key);
}

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jarray array,
               const std::vector<int64_t>& sizes,
               const torch::TensorOptions& option,
               const std::string& key) {
  jboolean is_copy;
  void* c_ptr = env->GetPrimitiveArrayCritical(array, &is_copy);
  auto tensor = torch::from_blob(c_ptr, sizes, option);
  inputs->emplace_back(tensor);
  ptrs->push_back(std::make_pair(key, c_ptr));
}

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions& option,
               const std::string& data_key,
               const std::string& size_key) {
  auto data_array = (jarray) angel::jni_map_get(env, params, data_key);
  auto size_array = (jarray) angel::jni_map_get(env, params, size_key);
  jboolean is_copy;
  void* p_data = env->GetPrimitiveArrayCritical(data_array, &is_copy);
  auto* p_fdata = reinterpret_cast<float*>(p_data);
  void* p_size = env->GetPrimitiveArrayCritical(size_array, &is_copy);
  auto* p_isize = reinterpret_cast<int*>(p_size);
  int n_size = env->GetArrayLength(size_array);
  int n_sum = 0;
  for (int i = 0; i < n_size; i += 2)
    n_sum += p_isize[i] * p_isize[i + 1];
  assert(n_sum == env->GetArrayLength(data_array));

  std::vector<at::Tensor> tensors;
  for (int i = 0; i < n_size; i += 2) {
    auto t = torch::from_blob(p_fdata, {p_isize[i], p_isize[i + 1]}, option);
    tensors.push_back(t);
    p_fdata += p_isize[i] * p_isize[i + 1];
  }

  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(data_key, p_data));
  env->ReleasePrimitiveArrayCritical(size_array, p_size, 0);
}

void add_input(JNIEnv* env,
        std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        jobject params,
        const torch::TensorOptions& option,
        const std::string& data_key,
        const std::string& size_key,
        int input_size) {
  auto data_array = (jobjectArray) angel::jni_map_get(env, params, data_key);
  auto size_array = (jarray) angel::jni_map_get(env, params, size_key);
  jboolean is_copy;
  void* p_data_array = env->GetPrimitiveArrayCritical(data_array, &is_copy);
  void* p_size = env->GetPrimitiveArrayCritical(size_array, &is_copy);
  auto* p_isize = reinterpret_cast<int*>(p_size);
  int n_size = env->GetArrayLength(size_array);

  std::vector<at::Tensor> tensors;
  for (int i = 0; i < n_size; i++) {
    auto embedding_array = (jfloatArray)env->GetObjectArrayElement(data_array, i);
    void* p_data = env->GetPrimitiveArrayCritical(embedding_array, &is_copy);
    auto* p_fdata = reinterpret_cast<float*>(p_data);
    auto t = torch::from_blob(p_fdata, {input_size, p_isize[i]}, option);
    tensors.push_back(t);
    env->ReleasePrimitiveArrayCritical(embedding_array, p_data, 0);
  }

  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(data_key, p_data_array));
  env->ReleasePrimitiveArrayCritical(size_array, p_size, 0);
}

void add_input(JNIEnv* env,
        std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        jobject params,
        const torch::TensorOptions& option,
        const std::string& data_key,
        const std::string& embeddings_size_key,
        const std::string& inputs_size_key) {
  auto data_array = (jobjectArray) angel::jni_map_get(env, params, data_key);
  auto embeddings_size_array = (jarray) angel::jni_map_get(env, params, embeddings_size_key);
  auto inputs_size_array = (jarray) angel::jni_map_get(env, params, inputs_size_key);
  jboolean is_copy;
  void* p_data_array = env->GetPrimitiveArrayCritical(data_array, &is_copy);
  void* p_emsize = env->GetPrimitiveArrayCritical(embeddings_size_array, &is_copy);
  auto* p_emlsize = reinterpret_cast<int*>(p_emsize);
  void* p_insize = env->GetPrimitiveArrayCritical(inputs_size_array, &is_copy);
  auto* p_inlize = reinterpret_cast<int*>(p_insize);
  int n_size = env->GetArrayLength(embeddings_size_array);

  std::vector<at::Tensor> tensors;
  for (int i = 0; i < n_size; i++) {
    auto embedding_array = (jfloatArray)env->GetObjectArrayElement(data_array, i);
    void* p_data = env->GetPrimitiveArrayCritical(embedding_array, &is_copy);
    auto* p_fdata = reinterpret_cast<float*>(p_data);
    auto t = torch::from_blob(p_fdata, {p_inlize[i], p_emlsize[i]}, option);
    tensors.push_back(t);
    env->ReleasePrimitiveArrayCritical(embedding_array, p_data, 0);
  }

  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(data_key, p_data_array));
  env->ReleasePrimitiveArrayCritical(embeddings_size_array, p_emsize, 0);
  env->ReleasePrimitiveArrayCritical(inputs_size_array, p_insize, 0);
}

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               jboolean sparse,
               const std::string& feat_key,
               const std::string& feat_dim_key,
               const std::string& embed_dim_key) {
  auto feature_array = (jobjectArray) angel::jni_map_get(env, params, feat_key);
  auto f_dims = (jarray) jni_map_get(env, params, feat_dim_key);
  auto e_dims = (jarray) jni_map_get(env, params, embed_dim_key);

  jboolean is_copy;
  void* p_feat_array = env->GetPrimitiveArrayCritical(feature_array, &is_copy);
  void* p_fdims = env->GetPrimitiveArrayCritical(f_dims, &is_copy);
  auto* p_fidims = reinterpret_cast<int*>(p_fdims);
  void* p_edims = env->GetPrimitiveArrayCritical(e_dims, &is_copy);
  auto* p_eidims = reinterpret_cast<int*>(p_edims);
  int feature_size = env->GetArrayLength(f_dims);
  
  std::vector<at::Tensor> tensors;
  for(int i = 0; i < feature_size; i++) {
    jarray feat = (jfloatArray)env->GetObjectArrayElement(feature_array, i);
    int feature_dim = p_fidims[i];
    int feat_num = 0;
    int feat_array_len = env->GetArrayLength(feat);
    if (feature_dim > 0) {
      feat_num = feat_array_len / feature_dim;
    }

    void* f_data = env->GetPrimitiveArrayCritical(feat, &is_copy);
    auto* f_fdata = reinterpret_cast<float*>(f_data);

    if (sparse) {
      int embedding_dim = p_eidims[i];
      int feat_num = feat_array_len / embedding_dim;
      //std::cout << "feat array len " << feat_array_len << ", feature dim "
      //  << feature_dim << ", embedding_dim" << embedding_dim << ", feat_num" << feat_num << std::endl;
      auto tensor = torch::from_blob(f_fdata, {feat_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD);
      tensors.push_back(tensor);
    } else {
      auto tensor = torch::from_blob(f_fdata, {feat_num, feature_dim}, TORCH_OPTION_FLOAT);
      tensors.push_back(tensor);
    }
    env->ReleasePrimitiveArrayCritical(feat, f_data, 0);
  }
  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(feat_key, p_feat_array));
  env->ReleasePrimitiveArrayCritical(f_dims, p_fdims, 0);
  env->ReleasePrimitiveArrayCritical(e_dims, p_edims, 0);
}

void add_input_v2(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               jboolean sparse,
               const std::string& feat_key,
               const std::string& feat_len_key,
               const std::string& feat_dim_key,
               const std::string& embed_dim_key) {
  auto feature_array = (jobjectArray) angel::jni_map_get(env, params, feat_key);
  auto f_dims = (jarray) jni_map_get(env, params, feat_dim_key);
  auto e_dims = (jarray) jni_map_get(env, params, embed_dim_key);
  auto f_lens = (jarray) jni_map_get(env, params, feat_len_key);

  jboolean is_copy;
  void* p_feat_array = env->GetPrimitiveArrayCritical(feature_array, &is_copy);
  void* p_fdims = env->GetPrimitiveArrayCritical(f_dims, &is_copy);
  auto* p_fidims = reinterpret_cast<int*>(p_fdims);
  void* p_edims = env->GetPrimitiveArrayCritical(e_dims, &is_copy);
  auto* p_eidims = reinterpret_cast<int*>(p_edims);
  int feature_size = env->GetArrayLength(f_dims);
  void *p_void_feat_len = env->GetPrimitiveArrayCritical(f_lens, &is_copy);
  auto* p_feat_lens = reinterpret_cast<int*>(p_void_feat_len);

  std::vector<at::Tensor> tensors;
  for(int i = 0; i < feature_size; i++) {
    jarray feat = (jfloatArray)env->GetObjectArrayElement(feature_array, i);
    int arrayLen = p_feat_lens[i];

    void* f_data = env->GetPrimitiveArrayCritical(feat, &is_copy);
    auto* f_fdata = reinterpret_cast<float*>(f_data);
    // Get size from last element

    int feature_dim = p_fidims[i];
    int feat_num = 0;
    if (feature_dim > 0) {
      feat_num = arrayLen / feature_dim;
    }

    if (sparse) {
      int embedding_dim = p_eidims[i];
      int bufferLen = env->GetArrayLength(feat);
      int feat_num = arrayLen / embedding_dim;
      //std::cout << "buffer len = " << bufferLen << ", array len = " << arrayLen << " feat_num = " << feat_num
      //  << ", feature dim " << feature_dim << ", embedding_dim" << embedding_dim << std::endl;
      auto tensor = torch::from_blob(f_fdata, {feat_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD);
      tensors.push_back(tensor);
    } else {
      auto tensor = torch::from_blob(f_fdata, {feat_num, feature_dim}, TORCH_OPTION_FLOAT);
      tensors.push_back(tensor);
    }
    env->ReleasePrimitiveArrayCritical(feat, f_data, 0);
  }
  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(feat_key, p_feat_array));
  env->ReleasePrimitiveArrayCritical(f_dims, p_fdims, 0);
  env->ReleasePrimitiveArrayCritical(e_dims, p_edims, 0);
  env->ReleasePrimitiveArrayCritical(f_lens, p_void_feat_len, 0);
}

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject jparams,
               const torch::TensorOptions& option,
               const std::string& key,
               int input_size,
               int batch_size) {
  auto data_array = (jobjectArray) angel::jni_map_get(env, jparams, key);
  jboolean is_copy;
  void* p_ids = env->GetPrimitiveArrayCritical(data_array, &is_copy);

  std::vector<at::Tensor> tensors;
  for(int i = 0; i < batch_size; i++) {
    auto ids = (jintArray)env->GetObjectArrayElement(data_array, i);
    int ids_num = env->GetArrayLength(ids) / input_size;

    void* c_ptr = env->GetPrimitiveArrayCritical(ids, &is_copy);
    auto* id_ptr = reinterpret_cast<int*>(c_ptr);

    auto tensor = torch::from_blob(id_ptr, {input_size, ids_num}, option);
    tensors.push_back(tensor);
    env->ReleasePrimitiveArrayCritical(ids, c_ptr, 0);
  }
  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(key, p_ids));
}

void add_input_v2(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject jparams,
               const torch::TensorOptions& option,
               const std::string& key,
               const std::string& data_len_key,
               int input_size,
               int batch_size) {
  auto data_array = (jobjectArray) angel::jni_map_get(env, jparams, key);
  jboolean is_copy;
  void* p_ids = env->GetPrimitiveArrayCritical(data_array, &is_copy);

  auto data_lens = (jarray) jni_map_get(env, jparams, data_len_key);
  void *p_void_data_len = env->GetPrimitiveArrayCritical(data_lens, &is_copy);
  auto* p_data_lens = reinterpret_cast<int*>(p_void_data_len);

  std::vector<at::Tensor> tensors;
  for(int i = 0; i < batch_size; i++) {
    int data_len = p_data_lens[i];
    //if (data_len == 0) {
    //  continue;
    //}
    auto ids = (jintArray)env->GetObjectArrayElement(data_array, i);
    int data_array_len = env->GetArrayLength(ids);
    int ids_num = data_len / input_size;

    //std::cout << "data key " << key << ", data len key " << data_len_key << ", index " << i
    //  << ", data len " << data_len << ", data array len " << data_array_len
    //  << ", input size " << input_size << ", ids num" << ids_num << std::endl;

    void* c_ptr = env->GetPrimitiveArrayCritical(ids, &is_copy);
    auto* id_ptr = reinterpret_cast<int*>(c_ptr);
    //int* copy_data = new int[data_len];
    //memcpy(copy_data, id_ptr, data_len * sizeof(int));
    //std::cout << "Copy data over" << std::endl;

    auto tensor = torch::from_blob(id_ptr, {input_size, ids_num}, option);
    tensors.push_back(tensor);
    env->ReleasePrimitiveArrayCritical(ids, c_ptr, 0);
  }
  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(key, p_ids));
  env->ReleasePrimitiveArrayCritical(data_lens, p_void_data_len, 0);
}

// self defined add inputs for dssm
void add_input_dssm(JNIEnv* env,
                    std::vector<torch::jit::IValue>* inputs,
                    std::vector<std::pair<std::string, void*>> *ptrs,
                    jobject params,
                    const torch::TensorOptions& option,
                    const std::string& data_key,
                    const std::string& size_key) {
  auto data_array = (jarray) angel::jni_map_get(env, params, data_key);
  auto size_array = (jarray) angel::jni_map_get(env, params, size_key);
  jboolean is_copy;
  void* p_data = env->GetPrimitiveArrayCritical(data_array, &is_copy);
  auto* p_fdata = reinterpret_cast<float*>(p_data);
  void* p_size = env->GetPrimitiveArrayCritical(size_array, &is_copy);
  auto* p_isize = reinterpret_cast<int*>(p_size);
  int n_size = env->GetArrayLength(size_array);

  std::vector<at::Tensor> tensors;
  for (int i = 0; i < n_size; i += 1) {
    auto t = torch::from_blob(p_fdata, {p_isize[i]}, option);
    tensors.push_back(t);
    p_fdata += p_isize[i];
  }

  inputs->emplace_back(tensors);
  ptrs->push_back(std::make_pair(data_key, p_data));
  env->ReleasePrimitiveArrayCritical(size_array, p_size, 0);
}

void release_array(JNIEnv *env,
  const std::vector<std::pair<std::string, void*>>& ptrs,
  jobject params) {
  for (const auto& it: ptrs) {
    std::string key = it.first;
    void* ptr = it.second;
    if (ptr != nullptr) {
      auto array = (jarray) angel::jni_map_get(env, params, key);
      env->ReleasePrimitiveArrayCritical(array, ptr, 0);
    }
  }
}

// Raising a Java exception is the only way out of a JNI entry that is not wrapped in a
// function-try-block: throwing a C++ exception through the boundary calls std::terminate and kills
// the executor, turning a recoverable "your gradient buffer does not match the model" into a crash.
void throw_java_argument(JNIEnv *env, const std::string &message) {
  if (env->ExceptionCheck()) return;
  jclass type = env->FindClass("java/lang/IllegalArgumentException");
  if (type == nullptr) {
    env->ExceptionClear();
    type = env->FindClass("java/lang/RuntimeException");
  }
  if (type != nullptr) env->ThrowNew(type, message.c_str());
}

bool set_grads(JNIEnv *env,
  std::vector<torch::jit::IValue> &inputs,
  std::vector<std::pair<std::string, void*>> &ptrs,
  jobject params) {
  size_t size = inputs.size();
  if (ptrs.size() < size) {
    throw_java_argument(env, "unsafe gradient inputs and pointers are misaligned");
    return false;
  }
  jclass floatArrayType = env->FindClass("[F");
  for (size_t i = 0; i < size; i++) {
    if (inputs[i].isTensor() && inputs[i].toTensor().grad().defined()) {
      auto grad = inputs[i].toTensor().grad();
      jobject raw = jni_map_get(env, params, ptrs[i].first);
      if (raw == nullptr) {
        throw_java_argument(env, "missing gradient buffer " + ptrs[i].first);
        return false;
      }
      const jsize array_len = env->GetArrayLength((jarray) raw);
      const int64_t grad_len = grad.numel();
      // Copy exactly the gradient: a longer Java buffer would read past the gradient storage
      // (its shape is len / dim rounded down), a shorter one would be overrun.
      if (grad_len != array_len) {
        throw_java_argument(env, "gradient buffer " + ptrs[i].first + " has " +
          std::to_string(array_len) + " elements but the model produced " + std::to_string(grad_len));
        return false;
      }
      env->SetFloatArrayRegion((jfloatArray) raw, 0, array_len, grad.data<float>());
    } else if (inputs[i].isTensorList()) {
      auto list = inputs[i].toTensorList();
      jobject array = jni_map_get(env, params, ptrs[i].first);
      if (array == nullptr) {
        throw_java_argument(env, "missing gradient buffer " + ptrs[i].first);
        return false;
      }
      if(env->IsInstanceOf(array, floatArrayType)) {
        int start = 0;
        for (size_t pos = 0; pos < list.size(); pos++) {
          if (list.get(pos).grad().defined()) {
            int len = static_cast<int>(list.get(pos).view({-1}).size(0));
            env->SetFloatArrayRegion((jfloatArray)array, start, len, list.get(pos).grad().data<float>());
            start += len;
          }
        }
      } else {
        jsize slots = env->GetArrayLength((jarray) array);
        for (size_t pos = 0; pos < list.size() && (jsize) pos < slots; pos++) {
          if (list.get(pos).grad().defined()) {
            auto embedding_array = (jfloatArray)env->GetObjectArrayElement((jobjectArray)array, (jsize)pos);
            if (embedding_array == nullptr) continue;
            int len = static_cast<int>(list.get(pos).view({-1}).size(0));
            env->SetFloatArrayRegion(embedding_array, 0, len, list.get(pos).grad().data<float>());
            env->DeleteLocalRef(embedding_array);
          }
        }
        // break;
      }
    }
  }
  return true;
}

} // namespace angel
