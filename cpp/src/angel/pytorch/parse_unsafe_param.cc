#include <angel/pytorch/parse_unsafe_param.h>
#include <cstring>
#include <map>
#include <angel/commons.h>
#include <limits>
#include <stdexcept>

namespace angel {
    namespace {
        void require_data(const void* data, int64_t length, const std::string& key) {
            if (length < 0 || (length > 0 && data == nullptr)) {
                throw std::invalid_argument("invalid unsafe payload for " + key);
            }
        }

    }

    int64_t checked_unsafe_numel(const std::vector<int64_t>& sizes, const std::string& key) {
        int64_t result = 1;
        for (int64_t dim : sizes) {
            if (dim < 0 || (dim > 0 && result > std::numeric_limits<int64_t>::max() / dim)) {
                throw std::invalid_argument("invalid unsafe shape for " + key);
            }
            result *= dim;
        }
        return result;
    }

    long require_param_address(std::map<std::string, long>& params, const std::string& name) {
        long address = find_param_address(params, name);
        if (address <= 0) {
            throw std::invalid_argument("missing or null unsafe parameter: " + name);
        }
        return address;
    }

    int get_unsafe_array_length(std::map<std::string, long>& params, const std::string& name) {
        const long* header = reinterpret_cast<const long*>(require_param_address(params, name));
        if (header[1] < 0 || header[1] > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("invalid unsafe array length: " + name);
        }
        require_data(reinterpret_cast<const void*>(header[0]), header[1], name);
        return static_cast<int>(header[1]);
    }
    void get_key_to_param(long param_address, std::map<std::string, long>& param_name_to_address) {
        // Parse
        if (param_address <= 0) {
            throw std::invalid_argument("null unsafe parameter table");
        }
        long* p_params = (long*) param_address;
        // 0: param array
        // 1: name array
        // 2: param num
        long* p_param_array = (long*) p_params[0];
        long* p_name_array = (long*) p_params[1];
        if (p_params[2] < 0 || p_params[2] > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("invalid unsafe parameter count");
        }
        int param_num = static_cast<int>(p_params[2]);
        require_data(p_param_array, param_num, "parameter addresses");
        require_data(p_name_array, param_num, "parameter names");
        for (int i = 0; i < param_num; i++) {
            if (p_param_array[i] <= 0 || p_name_array[i] <= 0) {
                throw std::invalid_argument("null unsafe parameter entry");
            }
            // Names are NUL-terminated by the Java writer; bound the read so a corrupted block
            // cannot walk into unmapped memory.
            const char* raw_name = reinterpret_cast<const char*>(p_name_array[i]);
            if (strnlen(raw_name, 256) == 256) {
                throw std::invalid_argument("unterminated unsafe parameter name");
            }
            std::string param_name(raw_name);
            if (param_name.empty() || !param_name_to_address.emplace(param_name, p_param_array[i]).second) {
                throw std::invalid_argument("empty or duplicate unsafe parameter: " + param_name);
            }
        }
    }

    long get_single_long_value(std::map<std::string, long>& param_name_to_address, const std::string& name) {
      long p_value_address = find_param_address(param_name_to_address, name);
      if (p_value_address != -1) {
        p_value_address = require_param_address(param_name_to_address, name);
        long* p_value = (long*) p_value_address;
        return p_value[0];
      } else {
        return -1;
      }
    }

    int get_single_int_value(std::map<std::string, long>& param_name_to_address, const std::string& name) {
      long p_value_address = find_param_address(param_name_to_address, name);
      if (p_value_address != -1) {
        p_value_address = require_param_address(param_name_to_address, name);
        int* p_value = (int*) p_value_address;
        return p_value[0];
      } else {
        return -1;
      }
    }

    long find_param_address(std::map<std::string, long>& param_name_to_address, const std::string& name) {
        std::map<std::string, long>::iterator iter;
        iter = param_name_to_address.find(name);
        if (iter == param_name_to_address.end()) {
            return -1;
        } else {
            return iter->second;
        }
    }

    bool contains(std::map<std::string, long>& param_name_to_address, const std::string& name) {
        std::map<std::string, long>::iterator iter;
        iter = param_name_to_address.find(name);
        if (iter == param_name_to_address.end()) {
            return false;
        } else {
            return true;
        }
    }

    // Raw data resides in the host process's CPU memory (pointers passed via
    // unsafe long addresses); from_blob zero-copy wraps them directly on CPU.
    // This mirrors add_input in utils.cc exactly (CPU-only).

    void parse_unsafe_param(
                std::vector<torch::jit::IValue>* inputs,
                std::vector<std::pair<std::string, void*>> *ptrs,
                std::map<std::string, long>& param_name_to_address,
                bool sparse,
                const std::string& feat_key,
                const std::string& feat_dim_key,
                const std::string& embed_dim_key) {

        long feat_struct_address = require_param_address(param_name_to_address, feat_key);
        long feat_dim_struct_address = require_param_address(param_name_to_address, feat_dim_key);
        long embed_dim_struct_address = require_param_address(param_name_to_address, embed_dim_key);

        long* p_embed_dim_struct = (long*) embed_dim_struct_address;
        long* p_feat_struct = (long*) feat_struct_address;
        long* p_feat_dim_struct = (long*) feat_dim_struct_address;

        // 0: feat arrays
        // 1: feat array lens
        // 2: array num
        long* p_feat_arrays = (long*) p_feat_struct[0];
        int* p_feat_array_lens = (int*) p_feat_struct[1];

        // 0: feat dim array
        // 1: feat dim array len
        int* p_feat_dim_array = (int*) p_feat_dim_struct[0];
        int array_num = get_unsafe_array_length(param_name_to_address, feat_dim_key);

        // 0: embedding dim array
        // 1: array num
        int* p_embed_dim_array = (int*) p_embed_dim_struct[0];
        int embedding_num = get_unsafe_array_length(param_name_to_address, embed_dim_key);
        if (embedding_num != array_num) {
            throw std::invalid_argument("feature and embedding dimension counts differ: " + feat_key);
        }
        require_data(p_feat_arrays, array_num, feat_key);
        require_data(p_feat_array_lens, array_num, feat_key + " lengths");

        std::vector<at::Tensor> tensors;
        tensors.reserve(array_num);

        // std::cout << "feat array num " << array_num << std::endl;

        for(int i = 0; i < array_num; i++) {
            auto* f_fdata = reinterpret_cast<float*>(p_feat_arrays[i]);
            int feat_dim = p_feat_dim_array[i];
            int width = sparse ? p_embed_dim_array[i] : feat_dim;
            int length = p_feat_array_lens[i];
            require_data(f_fdata, length, feat_key);
            if (width < 0 || (width > 0 && length % width != 0)) {
                throw std::invalid_argument("feature length is not divisible by dimension: " + feat_key);
            }
            if (sparse) {
                int embedding_dim = p_embed_dim_array[i];
                int feat_num = 0;
                if (embedding_dim > 0) {
                    feat_num = p_feat_array_lens[i] / embedding_dim;
                }

                // std::cout << "feat index " << i << ", feat len " << p_feat_array_lens[i]
                //     << ", feat embed dim " << embedding_dim << ", feat num " << feat_num << std::endl;

                // Empty data fallback: construct an empty grad tensor on CPU
                if (feat_num == 0 || f_fdata == nullptr) {
                    auto tensor = torch::empty({0, embedding_dim}, TORCH_OPTION_FLOAT_GRAD);
                    tensors.push_back(tensor);
                } else {
                    // Same as the sparse(grad) branch in add_input
                    auto tensor = torch::from_blob(f_fdata, {feat_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD);
                    tensors.push_back(tensor);
                }
            } else {
                int feat_num = 0;
                if (feat_dim > 0) {
                    feat_num = p_feat_array_lens[i] / feat_dim;
                }
                if (feat_num == 0 || f_fdata == nullptr) {
                    auto tensor = torch::empty({0, feat_dim}, TORCH_OPTION_FLOAT);
                    tensors.push_back(tensor);
                } else {
                    // Same as the dense(no-grad) branch in add_input
                    auto tensor = torch::from_blob(f_fdata, {feat_num, feat_dim}, TORCH_OPTION_FLOAT);
                    tensors.push_back(tensor);
                }
            }
        }
        inputs->emplace_back(tensors);
        // std::cout << "After put " << feat_key << ", tensor size is " << inputs->size() << std::endl;

        ptrs->push_back(std::make_pair(feat_key, (void*)feat_struct_address));
    }

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
            std::vector<std::pair<std::string, void*>> *ptrs,
            std::map<std::string, long>& param_name_to_address,
            const torch::TensorOptions& option,
            const std::string& key,
            int input_size,
            int batch_size) {
        long param_struct_address = require_param_address(param_name_to_address, key);
        // std::cout << "param " << key << " address is " << param_struct_address << std::endl;

        long* p_param_struct = (long*) param_struct_address;

        // 0: 2-d arrays
        // 1: 2-d array lens
        // 2: 2-d array num
        long* p_param_arrays = (long*) p_param_struct[0];
        int* p_param_array_lens = (int*) p_param_struct[1];
        if (p_param_struct[2] < 0 || p_param_struct[2] > std::numeric_limits<int>::max() || input_size <= 0) {
            throw std::invalid_argument("invalid unsafe list shape: " + key);
        }
        int array_num = static_cast<int>(p_param_struct[2]);
        require_data(p_param_arrays, array_num, key);
        require_data(p_param_array_lens, array_num, key + " lengths");

        int use_array_num = array_num;
        if (batch_size > 0 && batch_size < array_num) {
          use_array_num = batch_size;
        }

        std::vector<at::Tensor> tensors;
        tensors.reserve(use_array_num);
        for(int i = 0; i < use_array_num; i++) {
            // std::cout << "param " << key << " array index " << i << " address " << p_param_arrays[i] << std::endl;

            int array_len = p_param_array_lens[i];
            if (array_len < 0 || array_len % input_size != 0) {
                throw std::invalid_argument("index length is not divisible by dimension: " + key);
            }
            if (p_param_arrays[i] < 0 || (array_len > 0 && p_param_arrays[i] == 0)) {
                throw std::invalid_argument("invalid unsafe row address: " + key);
            }
            int ids_num = array_len / input_size;
            if (array_len == 0) {
                tensors.push_back(torch::empty({input_size, 0}, option));
            } else {
                auto tensor = torch::from_blob(reinterpret_cast<void*>(p_param_arrays[i]),
                                              {input_size, ids_num}, option);
                tensors.push_back(tensor);
            }
        }

        inputs->emplace_back(tensors);
        // std::cout << "After put " << key << ", tensor size is " << inputs->size() << std::endl;

        ptrs->push_back(std::make_pair(key, (void*)param_struct_address));
    }

    // Mirrors add_input (utils.cc:108-137): the 2-d payload `key` whose i-th
    // sub-array becomes a tensor of shape {input_size, size_key[i]}. The
    // per-tensor second dim comes from the explicit int `size_key` array
    // (e.g. "neighbor_num") and the tensor count == size_key length. This
    // keeps gcnBackwardV3's "neighbors" parsing strictly equivalent to
    // gcnBackward (angel_torch.cc:1103).
    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const torch::TensorOptions& option,
        const std::string& key,
        const std::string& size_key,
        int input_size) {
        long param_struct_address = require_param_address(param_name_to_address, key);
        long* p_param_struct = (long*) param_struct_address;

        // 0: 2-d arrays
        // 1: 2-d array lens
        // 2: 2-d array num
        long* p_param_arrays = (long*) p_param_struct[0];

        long size_struct_address = require_param_address(param_name_to_address, size_key);
        long* p_size_struct = (long*) size_struct_address;

        // 0: 1-d int array
        // 1: 1-d array length
        int* p_isize = (int*) p_size_struct[0];
        int n_size = get_unsafe_array_length(param_name_to_address, size_key);
        if (input_size < 0 || p_param_struct[2] != n_size) {
            throw std::invalid_argument("unsafe neighbor row count or batch size mismatch: " + key);
        }
        auto* row_lens = reinterpret_cast<int*>(p_param_struct[1]);
        require_data(p_param_arrays, n_size, key);
        require_data(row_lens, n_size, key + " lengths");

        std::vector<at::Tensor> tensors;
        tensors.reserve(n_size);
        for (int i = 0; i < n_size; i++) {
            void* p_data = (void*) p_param_arrays[i];
            int dim = p_isize[i];
            int64_t numel = checked_unsafe_numel({input_size, dim}, key);
            require_data(p_data, numel, key);
            if (row_lens[i] != numel) {
                throw std::invalid_argument("unsafe neighbor payload length mismatch: " + key);
            }
            // Same shape as add_input: {input_size, size_key[i]}
            if (numel == 0) {
                tensors.push_back(torch::empty({input_size, dim}, option));
                continue;
            }
            auto tensor = torch::from_blob(p_data, {input_size, dim}, option);
            tensors.push_back(tensor);
        }

        inputs->emplace_back(tensors);
        ptrs->push_back(std::make_pair(key, (void*)param_struct_address));
    }

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const std::vector<int64_t>& sizes,
        const torch::TensorOptions& option,
        const std::string& key) {

        // 0: 1-d array
        // 1: 1-d array length
        long param_struct_address = require_param_address(param_name_to_address, key);
        long* p_param_struct = (long*) param_struct_address;

        void* p_array = (void*) p_param_struct[0];
        int array_len = get_unsafe_array_length(param_name_to_address, key);
        if (checked_unsafe_numel(sizes, key) != array_len) {
            throw std::invalid_argument("unsafe payload length does not match shape: " + key);
        }

        // Same as add_input: from_blob(CPU, option)
        auto tensor = array_len == 0 ? torch::empty(sizes, option) : torch::from_blob(p_array, sizes, option);
        inputs->emplace_back(tensor);
        ptrs->push_back(std::make_pair(key, p_array));
    }

    void parse_unsafe_param(std::vector<torch::jit::IValue>* inputs,
        std::vector<std::pair<std::string, void*>> *ptrs,
        std::map<std::string, long>& param_name_to_address,
        const torch::TensorOptions& option,
        const std::string& key) {
        // 0: 1-d array
        // 1: 1-d array length
        long param_struct_address = require_param_address(param_name_to_address, key);
        long* p_param_struct = (long*) param_struct_address;

        void* p_array = (void*) p_param_struct[0];
        int array_len = get_unsafe_array_length(param_name_to_address, key);

        // Same as add_input: from_blob(CPU, option)
        auto tensor = array_len == 0 ? torch::empty({0}, option) : torch::from_blob(p_array, {array_len}, option);
        inputs->emplace_back(tensor);
        ptrs->push_back(std::make_pair(key, p_array));
    }
}
