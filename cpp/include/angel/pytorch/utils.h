//
// Created by leleyu on 2019-05-17.
//

#ifndef TORCH_ON_ANGEL_UTILS_H
#define TORCH_ON_ANGEL_UTILS_H

#include <angel/commons.h>
#include <vector>
#include <unordered_map>

#include <torch/torch.h>

#include <jni.h>

namespace angel {

std::vector<at::Tensor> make_mat_tensors(void *data_ptr, void *size_ptr, int n_data, int n_size);

void set_mat_grads(JNIEnv *env, const std::vector<at::Tensor> &tensors, jfloatArray jmats,
                   void *size_ptr, int n_size);

void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const std::vector<int64_t> &sizes,
               const torch::TensorOptions &option,
               const std::string &key);

void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jarray array,
               const std::vector<int64_t> &sizes,
               const torch::TensorOptions &option,
               const std::string &key);

void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions &option,
               const std::string &data_key,
               const std::string &size_key);

void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions &option,
               const std::string &data_key,
               const std::string &size_key,
               int input_size);

void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions &option,
               const std::string &data_key,
               const std::string &embedding_size_key,
               const std::string &input_size_key);


void add_input(JNIEnv *env,
               std::vector<torch::jit::IValue> *inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject params,
               const torch::TensorOptions &option,
               const std::string &key);

void add_input(JNIEnv *env,
               std::vector<std::pair<std::string, at::Tensor>> *params,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jarray value,
               const torch::TensorOptions &option,
               const std::string &key);

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject jparams,
               jboolean sparse,
               const std::string& feat_key,
               const std::string& feat_dim_key,
               const std::string& embed_dim_key);

void add_input(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject jparams,
               const torch::TensorOptions& option,
               const std::string& feat_key,
               int input_size,
               int batch_size);

void add_input_v2(JNIEnv* env,
               std::vector<torch::jit::IValue>* inputs,
               std::vector<std::pair<std::string, void*>> *ptrs,
               jobject jparams,
               const torch::TensorOptions& option,
               const std::string& feat_key,
               const std::string& data_len_key,
               int input_size,
               int batch_size);

void add_input_v2(JNIEnv* env,
                  std::vector<torch::jit::IValue>* inputs,
                  std::vector<std::pair<std::string, void*>> *ptrs,
                  jobject params,
                  jboolean sparse,
                  const std::string& feat_key,
                  const std::string& feat_len_key,
                  const std::string& feat_dim_key,
                  const std::string& embed_dim_key);

// dssm add input
void add_input_dssm(JNIEnv* env,
                    std::vector<torch::jit::IValue>* inputs,
                    std::vector<std::pair<std::string, void*>> *ptrs,
                    jobject params,
                    const torch::TensorOptions& option,
                    const std::string& data_key,
                    const std::string& size_key);

void release_array(JNIEnv *env,
                   const std::vector<std::pair<std::string, void*>> &ptrs,
                   jobject params);

// Raise a Java IllegalArgumentException (or RuntimeException if that class is unavailable) without
// throwing a C++ exception through the JNI boundary. Used by every JNI entry that is not wrapped in
// a function-try-block.
void throw_java_argument(JNIEnv *env, const std::string &message);

// Returns false after raising a Java exception when a gradient buffer does not match the tensor.
// Callers must return immediately: the JNI entry points that use it are not wrapped in
// function-try-blocks, so a C++ exception here would abort the executor instead of failing the task.
bool set_grads(JNIEnv *env,
               std::vector<torch::jit::IValue> &inputs,
               std::vector<std::pair<std::string, void*>> &ptrs,
               jobject params);
}
#endif //TORCH_ON_ANGEL_UTILS_H
