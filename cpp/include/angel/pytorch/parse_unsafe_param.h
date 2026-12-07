#ifndef TORCH_ON_ANGEL_PARSE_UNSAFE_PARAM_H
#define TORCH_ON_ANGEL_PARSE_UNSAFE_PARAM_H

#include <angel/commons.h>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>

#include <torch/torch.h>

namespace angel {

    void get_key_to_param(long param_address, std::map<std::string, long>& param_name_to_address);

    long find_param_address(std::map<std::string, long>& param_name_to_address, const std::string& name);

    long require_param_address(std::map<std::string, long>& params, const std::string& name);

    int get_unsafe_array_length(std::map<std::string, long>& params, const std::string& name);

    int64_t checked_unsafe_numel(const std::vector<int64_t>& sizes, const std::string& key);

    struct CtrUnsafeBuffer {
        std::string key;
        void* data;
        int64_t capacity;
        std::vector<std::pair<int64_t, int64_t>> slices;
    };

    void ctr_add_parameters_v3(std::vector<torch::jit::IValue>* inputs,
        std::vector<CtrUnsafeBuffer>* buffers, std::map<std::string, long>& params);

    void ctr_set_grads_v3(std::vector<torch::jit::IValue>& inputs,
        const std::vector<CtrUnsafeBuffer>& buffers);

    long get_single_long_value(std::map<std::string, long>& param_name_to_address, const std::string& name);

    int get_single_int_value(std::map<std::string, long>& param_name_to_address, const std::string& name);

    bool contains(std::map<std::string, long>& param_name_to_address, const std::string& name);

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        bool sparse,
        const std::string& feat_key,
        const std::string& feat_dim_key,
        const std::string& embed_dim_key);

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const torch::TensorOptions& option,
        const std::string& key,
        int input_size,
        int batch_size);

    // Mirrors add_input (utils.cc:108-137): the per-tensor second dim comes
    // from the explicit int `size_key` array (e.g. "neighbor_num") and the
    // tensor count equals the `size_key` length. Used for "neighbors" so V3
    // is strictly equivalent to gcnBackward.
    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const torch::TensorOptions& option,
        const std::string& key,
        const std::string& size_key,
        int input_size);

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const std::vector<int64_t>& sizes,
        const torch::TensorOptions& option,
        const std::string& key);

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const torch::TensorOptions& option,
        const std::string& key);
}

#endif