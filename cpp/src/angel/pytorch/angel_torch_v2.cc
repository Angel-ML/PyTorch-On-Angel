#include <angel/pytorch/angel_torch.h>
#include <angel/pytorch/model.h>
#include <angel/pytorch/utils.h>
#include <angel/pytorch/parse_unsafe_param.h>

#include <angel/commons.h>
#include <angel/timer.h>
#include <angel/map.h>

#include <iostream>

#include <string>
#include <jni.h>
#include <map>
#include <limits>
#include <stdexcept>

namespace {
void graph_jni_exception(JNIEnv* env, const std::exception& error) {
  if (env->ExceptionCheck()) return;
  const char* type = dynamic_cast<const std::invalid_argument*>(&error)
      ? "java/lang/IllegalArgumentException" : "java/lang/RuntimeException";
  jclass cls = env->FindClass(type);
  if (cls != nullptr) {
    env->ThrowNew(cls, error.what());
    env->DeleteLocalRef(cls);
  }
}

int gatne_native_id_rows(std::map<std::string, long>& params) {
  int count = -1;
  std::vector<int> previous;
  for (const std::string& key : {std::string("batchIds"), std::string("fieldIds")}) {
    if (!angel::contains(params, key)) continue;
    const long* header = reinterpret_cast<const long*>(angel::require_param_address(params, key));
    if (header[2] < 0 || header[2] > std::numeric_limits<int>::max() ||
        (header[2] > 0 && (header[0] <= 0 || header[1] <= 0)))
      throw std::invalid_argument("invalid GATNE native ids metadata: " + key);
    int rows = static_cast<int>(header[2]);
    const long* addresses = reinterpret_cast<const long*>(header[0]);
    const int* lengths = reinterpret_cast<const int*>(header[1]);
    std::vector<int> shape;
    for (int i = 0; i < rows; ++i) {
      if (lengths[i] < 0 || addresses[i] < 0 || (lengths[i] > 0 && addresses[i] == 0))
        throw std::invalid_argument("invalid GATNE native ids row: " + key);
      shape.push_back(lengths[i]);
    }
    if (count >= 0 && previous != shape)
      throw std::invalid_argument("GATNE batchIds and fieldIds row shapes differ");
    count = rows;
    previous = std::move(shape);
    if (angel::contains(params, "batchIds_size") &&
        angel::get_single_int_value(params, "batchIds_size") != rows)
      throw std::invalid_argument("GATNE batchIds_size differs from actual native row count");
    for (const std::string& dim : {std::string("feature_dims"), std::string("embedding_dims")}) {
      if (angel::contains(params, dim) && angel::get_unsafe_array_length(params, dim) != rows)
        throw std::invalid_argument("GATNE ids and feature type counts differ: " + dim);
    }
  }
  return count;
}

class GraphMethodName {
 public:
  GraphMethodName(JNIEnv* env, jstring name) : env_(env), name_(name), value_(nullptr) {
    if (name == nullptr) throw std::invalid_argument("null graph method name");
    value_ = env->GetStringUTFChars(name, nullptr);
    if (value_ == nullptr) throw std::runtime_error("cannot read graph method name");
  }
  ~GraphMethodName() { if (value_ != nullptr) env_->ReleaseStringUTFChars(name_, value_); }
  const char* get() const { return value_; }
 private:
  JNIEnv* env_;
  jstring name_;
  const char* value_;
};
}

#ifdef LIBTORCH_VERSION_LATEST
void gcn_align_parameters_v3(const c10::FunctionSchema& schema,
    std::vector<torch::jit::IValue>* inputs,
    std::vector<std::pair<std::string, void*>>* ptrs,
    std::map<std::string, long>& params) {
  const auto& args = schema.arguments();
  size_t first = !args.empty() && args[0].name() == "self" ? 1 : 0;
  size_t count = args.size() - first;
  if (count >= 3 && args[first].name() == "x" && args[first + 1].name() == "srcs" &&
      args[first + 2].name() == "src_type" && !angel::contains(params, "batchIds") &&
      !angel::contains(params, "fieldIds") && angel::contains(params, "feats_dense")) {
    for (const std::string& name : {std::string("batch_ids"), std::string("field_ids")}) {
      bool optional = false;
      for (const auto& arg : args) {
        if (arg.name() == name && arg.default_value() && arg.default_value()->isNone()) optional = true;
      }
      if (!optional) throw std::invalid_argument("GATNE schema has no None default: " + name);
    }
    if (inputs->size() != ptrs->size()) throw std::invalid_argument("GATNE inputs are misaligned");
    for (size_t i = 0; i < ptrs->size(); ++i) {
      if ((*ptrs)[i].first == "feats_dense") {
        inputs->insert(inputs->begin() + i, 2, torch::jit::IValue());
        ptrs->insert(ptrs->begin() + i, {{"batchIds", nullptr}, {"fieldIds", nullptr}});
        break;
      }
    }
  }
  if ((count != 2 && count != 3) || args[first].name() != "x" ||
      args[first + 1].name() != "edge_index" ||
      (count == 3 && (args[first + 2].name() != "batch_size" ||
                     args[first + 2].type()->kind() != c10::TypeKind::IntType))) return;
  if (inputs->size() != ptrs->size()) {
    throw std::invalid_argument("graph input pointers are misaligned");
  }
  std::vector<torch::jit::IValue> aligned;
  std::vector<std::pair<std::string, void*>> aligned_ptrs;
  const std::string edge = angel::contains(params, "edge_index") ? "edge_index" : "first_edge_index";
  for (const std::string& key : {std::string("x"), edge}) {
    bool found = false;
    for (size_t i = 0; i < ptrs->size(); ++i) {
      if ((*ptrs)[i].first == key) {
        aligned.push_back((*inputs)[i]);
        aligned_ptrs.push_back((*ptrs)[i]);
        found = true;
        break;
      }
    }
    if (!found) throw std::invalid_argument("missing graph argument: " + key);
  }
  if (count == 3) {
    aligned.emplace_back(angel::get_single_int_value(params, "batch_size"));
    aligned_ptrs.emplace_back("batch_size", nullptr);
  }
  inputs->swap(aligned);
  ptrs->swap(aligned_ptrs);
}
#endif

void gcn_add_parameters_v3(std::vector<torch::jit::IValue> *inputs,
  std::vector<std::pair<std::string, void *>> *ptrs,
  std::map<std::string, long>& param_name_to_address,
  bool sparse) {
  using namespace angel;

  int gatne_id_count = gatne_native_id_rows(param_name_to_address);
  // Feature
  const std::vector<std::string> f_keys = {"feats"};
  if (contains(param_name_to_address, "feature_dims") && contains(param_name_to_address, "embedding_dims")) {
    for (auto f_key: f_keys) {
      if (contains(param_name_to_address, f_key)) {
        parse_unsafe_param(inputs, ptrs, param_name_to_address, (bool)sparse, f_key, "feature_dims", "embedding_dims");
      }
    }
  }


  // Edge
  int edge_len = 2;
  const std::vector<std::string> e_keys = {"edge_pairs", "edge_indexs"};
  for (auto edge_key: e_keys){
    if (contains(param_name_to_address, edge_key)) {
      if (edge_key == "edge_indexs") {
        edge_len = get_single_int_value(param_name_to_address, "edge_len");
      }

      int input_size = 2;
      if (edge_len != 2) {
        input_size = 1;
      }


      parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT32, edge_key, input_size, edge_len);
    }
  }

  const std::vector<std::string> t_keys = {"edge_types"};
  for (auto t_key: t_keys){
    if (contains(param_name_to_address, t_key)) {
      parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT32, t_key, 3, edge_len);
    }
  }

  int batch_size = get_single_int_value(param_name_to_address, "batch_size");


  // calculate x dimension and add x — mirrors gcn_add_parameters (angel_torch.cc:1030-1043)
  if (contains(param_name_to_address, "feature_dim")) {
    int feature_dim = get_single_int_value(param_name_to_address, "feature_dim");
    const std::vector<std::string> x_keys = {"x", "pos_x", "neg_x"};
    for (auto x_key: x_keys) {
      if (contains(param_name_to_address, x_key)) {
        long x_struct_address = require_param_address(param_name_to_address, x_key);
        long* p_x_struct = (long*) x_struct_address;
        int x_total_len = (int) p_x_struct[1];
        if (sparse) {
          int embedding_dim = get_single_int_value(param_name_to_address, "embedding_dim");
          int x_num = (embedding_dim > 0) ? (x_total_len / embedding_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {x_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD, x_key);
        } else {
          int x_num = (feature_dim > 0) ? (x_total_len / feature_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {x_num, feature_dim}, TORCH_OPTION_FLOAT, x_key);
        }
      }
    }
  }

  // add edge_index — mirrors gcn_add_parameters (angel_torch.cc:1045-1052)
  const std::vector<std::string> edge_keys = {"labeled_edge_index", "edge_index", "diff_edge_index",
                                              "first_edge_index", "second_edge_index"};
  for (auto edge_key: edge_keys) {
    if (contains(param_name_to_address, edge_key)) {
      long edge_struct_address = require_param_address(param_name_to_address, edge_key);
      long* p_edge_struct = (long*) edge_struct_address;
      int edge_total_len = (int) p_edge_struct[1];
      int edge_num = (edge_total_len > 0) ? (edge_total_len / 2) : 0;
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {2, edge_num}, TORCH_OPTION_INT64, edge_key);
    }
  }

  // add edge_weight — mirrors gcn_add_parameters (angel_torch.cc:1054-1061)
  const std::vector<std::string> weight_keys = {"edge_weight", "first_edge_weight", "second_edge_weight"};
  for (auto weight_key: weight_keys) {
    if (contains(param_name_to_address, weight_key)) {
      long w_struct_address = require_param_address(param_name_to_address, weight_key);
      long* p_w_struct = (long*) w_struct_address;
      int edge_num = (int) p_w_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {1, edge_num}, TORCH_OPTION_FLOAT, weight_key);
    }
  }

  // add edge_feature — mirrors gcn_add_parameters (angel_torch.cc:1063-1073)
  if (contains(param_name_to_address, "edge_dim")) {
    int edge_dim = get_single_int_value(param_name_to_address, "edge_dim");
    const std::vector<std::string> edge_feature_keys = {"edge_feature", "first_edge_feature", "second_edge_feature"};
    for (auto edge_feature_key: edge_feature_keys) {
      if (contains(param_name_to_address, edge_feature_key)) {
        long ef_struct_address = require_param_address(param_name_to_address, edge_feature_key);
        long* p_ef_struct = (long*) ef_struct_address;
        int total_len = (int) p_ef_struct[1];
        int edge_num = (edge_dim > 0) ? (total_len / edge_dim) : 0;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {edge_num, edge_dim}, TORCH_OPTION_FLOAT, edge_feature_key);
      }
    }
  }

  // add srcs — mirrors gcn_add_parameters (angel_torch.cc:1075-1081)
  const std::vector<std::string> src_nodes = {"srcs"};
  for (auto src_node: src_nodes) {
    if (contains(param_name_to_address, src_node)) {
      long s_struct_address = require_param_address(param_name_to_address, src_node);
      long* p_s_struct = (long*) s_struct_address;
      int src_nodes_num = (int) p_s_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {src_nodes_num}, TORCH_OPTION_INT64, src_node);
    }
  }

  // add src_type — mirrors gcn_add_parameters (angel_torch.cc:1083-1088)
  if (contains(param_name_to_address, "src_type")) {
    int src_type = get_single_int_value(param_name_to_address, "src_type");
    inputs->emplace_back(src_type);
    ptrs->push_back(std::make_pair("src_type", nullptr));
  }

  // add context_x — mirrors gcn_add_parameters (angel_torch.cc:1090-1099)
  if (contains(param_name_to_address, "context_dim")) {
    int context_dim = get_single_int_value(param_name_to_address, "context_dim");
    const std::vector<std::string> context_keys = {"context_x"};
    for (auto cx_key: context_keys) {
      if (contains(param_name_to_address, cx_key)) {
        long cx_struct_address = require_param_address(param_name_to_address, cx_key);
        long* p_cx_struct = (long*) cx_struct_address;
        int x_total_len = (int) p_cx_struct[1];
        int x_num = (context_dim > 0) ? (x_total_len / context_dim) : 0;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {x_num, context_dim}, TORCH_OPTION_FLOAT_GRAD, cx_key);
      }
    }
  }

  // add negatives — mirrors gcn_add_parameters (angel_torch.cc:1101-1110).
  // IMPORTANT: negatives MUST be appended here (right after context_x and
  // BEFORE first_edge_type), exactly matching the V2 order. The model's
  // forward/backward consumes `inputs` positionally, so a mismatched order
  // silently feeds tensors into the wrong argument slots and degrades loss.
  if (contains(param_name_to_address, "negative_num")) {
    int negative_num = get_single_int_value(param_name_to_address, "negative_num");
    const std::vector<std::string> negative_keys = {"negatives"};
    for (auto x_key: negative_keys) {
      if (contains(param_name_to_address, x_key)) {
        long n_struct_address = require_param_address(param_name_to_address, x_key);
        long* p_n_struct = (long*) n_struct_address;
        int total_len = (int) p_n_struct[1];
        int num = (negative_num > 0) ? (total_len / negative_num) : 0;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {num, negative_num}, TORCH_OPTION_INT64, x_key);
      }
    }
  }

  if (contains(param_name_to_address, "edge_type_num")) {
    int edge_type_num = get_single_int_value(param_name_to_address, "edge_type_num");
    if (contains(param_name_to_address, "neighbors")) {
      // Strictly mirror gcn_add_parameters (angel_torch.cc:1103):
      // add_input(..., TORCH_OPTION_INT64, "neighbors", "neighbor_num", batch_size)
      // i.e. each tensor is {batch_size, neighbor_num[i]} and the tensor
      // count equals the "neighbor_num" length.
      parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT64, "neighbors", "neighbor_num", batch_size);
    }
    if (contains(param_name_to_address, "neighbors_type")) {
      long nt_struct_address = require_param_address(param_name_to_address, "neighbors_type");
      long* p_nt_struct = (long*) nt_struct_address;
      int total_len = (int) p_nt_struct[1];
      int num = (edge_type_num > 0) ? (total_len / edge_type_num) : 0;
      parse_unsafe_param(inputs, ptrs, param_name_to_address, {edge_type_num, num}, TORCH_OPTION_INT64, "neighbors_type");
    }
    if (contains(param_name_to_address, "neighbors_flag")) {
      parse_unsafe_param(inputs, ptrs, param_name_to_address, {edge_type_num}, TORCH_OPTION_INT64, "neighbors_flag");
    }
  }

  // add first_edge_type / second_edge_type — mirrors gcn_add_parameters (angel_torch.cc:1128-1135)
  const std::vector<std::string> types_keys = {"first_edge_type", "second_edge_type"};

  for (auto type_key: types_keys) {
    if (contains(param_name_to_address, type_key)) {
      long t_struct_address = require_param_address(param_name_to_address, type_key);
      long* p_t_struct = (long*) t_struct_address;
      int type_num = (int) p_t_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {type_num}, TORCH_OPTION_INT64, type_key);
    }
  }

  // add embedding — mirrors gcn_add_parameters (angel_torch.cc:1138-1149)
  if (contains(param_name_to_address, "hidden_dim")) {
    int hidden_dim = get_single_int_value(param_name_to_address, "hidden_dim");
    const std::vector<std::string> emb_keys = {"embedding"};
    for (auto emb_key: emb_keys) {
      if (contains(param_name_to_address, emb_key)) {
        long emb_struct_address = require_param_address(param_name_to_address, emb_key);
        long* p_emb_struct = (long*) emb_struct_address;
        int total_len = (int) p_emb_struct[1];
        int embed_num = (hidden_dim > 0) ? (total_len / hidden_dim) : 0;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {embed_num, hidden_dim}, TORCH_OPTION_FLOAT, emb_key);
      }
    }
  }

  // add bipartite u and i — mirrors gcn_add_parameters (angel_torch.cc:1152-1185)
  if (contains(param_name_to_address, "user_feature_dim")) {
    int user_feature_dim = get_single_int_value(param_name_to_address, "user_feature_dim");
    const std::vector<std::string> u_keys = {"u", "pos_u", "neg_u"};
    for (auto u_key: u_keys) {
      if (contains(param_name_to_address, u_key)) {
        long u_struct_address = require_param_address(param_name_to_address, u_key);
        long* p_u_struct = (long*) u_struct_address;
        int u_total_len = (int) p_u_struct[1];
        if (sparse) {
          int u_embed_dim = get_single_int_value(param_name_to_address, "u_embedding_dim");
          int u_num = (u_embed_dim > 0) ? (u_total_len / u_embed_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {u_num, u_embed_dim}, TORCH_OPTION_FLOAT_GRAD, u_key);
        } else {
          int u_num = (user_feature_dim > 0) ? (u_total_len / user_feature_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {u_num, user_feature_dim}, TORCH_OPTION_FLOAT, u_key);
        }
      }
    }
  }
  if (contains(param_name_to_address, "item_feature_dim")) {
    int item_feature_dim = get_single_int_value(param_name_to_address, "item_feature_dim");
    const std::vector<std::string> i_keys = {"i", "pos_i", "neg_i"};
    for (auto i_key: i_keys) {
      if (contains(param_name_to_address, i_key)) {
        long i_struct_address = require_param_address(param_name_to_address, i_key);
        long* p_i_struct = (long*) i_struct_address;
        int i_total_len = (int) p_i_struct[1];
        if (sparse) {
          int i_embed_dim = get_single_int_value(param_name_to_address, "i_embedding_dim");
          int i_num = (i_embed_dim > 0) ? (i_total_len / i_embed_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {i_num, i_embed_dim}, TORCH_OPTION_FLOAT_GRAD, i_key);
        } else {
          int i_num = (item_feature_dim > 0) ? (i_total_len / item_feature_dim) : 0;
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {i_num, item_feature_dim}, TORCH_OPTION_FLOAT, i_key);
        }
      }
    }
  }

  // add edge_feats — mirrors gcn_add_parameters (angel_torch.cc:1187-1195)
  if (contains(param_name_to_address, "edge_feature_dims")) {
    int edge_feature_sparse = get_single_int_value(param_name_to_address, "edge_feature_sparse");
    const std::vector<std::string> ef_keys = {"edge_feats"};
    for (auto ef_key: ef_keys) {
      if (contains(param_name_to_address, ef_key)) {
        parse_unsafe_param(inputs, ptrs, param_name_to_address, edge_feature_sparse > 0, ef_key,
                           "edge_feature_dims", "edge_embedding_dims");
      }
    }
  }


  // add bipartite edge_index — mirrors gcn_add_parameters (angel_torch.cc:1198-1205)
  const std::vector<std::string> bi_edge_keys = {"u_edge_index", "first_u_edge_index",
      "second_u_edge_index", "i_edge_index", "first_i_edge_index", "second_i_edge_index"};
  for (auto bi_key: bi_edge_keys) {
    if (contains(param_name_to_address, bi_key)) {
      long bi_struct_address = require_param_address(param_name_to_address, bi_key);
      long* p_bi_struct = (long*) bi_struct_address;
      int total_len = (int) p_bi_struct[1];
      int edge_num = (total_len > 0) ? (total_len / 2) : 0;
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {2, edge_num}, TORCH_OPTION_INT64, bi_key);
    }
  }

  // add bipartite item type — mirrors gcn_add_parameters (angel_torch.cc:1207-1214)
  const std::vector<std::string> bi_type_keys = {"edge_type", "first_u_edge_type", "first_i_edge_type",
      "second_u_edge_type", "first_u_edge_i_type", "second_u_edge_i_type"};
  for (auto bi_key: bi_type_keys) {
    if (contains(param_name_to_address, bi_key)) {
      long bi_struct_address = require_param_address(param_name_to_address, bi_key);
      long* p_bi_struct = (long*) bi_struct_address;
      int len = (int) p_bi_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {1, len}, TORCH_OPTION_INT32, bi_key);
    }
  }

  // add edge_batchIds/edge_fieldIds — mirrors gcn_add_parameters (angel_torch.cc:1216-1234)
  if (contains(param_name_to_address, "edge_feature_dims")) {
    // gcn_add_parameters reads a missing edge_batchIds_size as 0; -1 here would mean "all rows".
    int edge_batchIds_size = get_single_int_value(param_name_to_address, "edge_batchIds_size");
    if (edge_batchIds_size < 0) edge_batchIds_size = 0;
    const std::vector<std::string> edge_id_keys = {"edge_batchIds", "edge_fieldIds"};
    for (auto id_key: edge_id_keys) {
      if (contains(param_name_to_address, id_key)) {
        parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT32, id_key, 1, edge_batchIds_size);
      }
    }
    if (contains(param_name_to_address, "edge_feature_dense_dims")) {
      const std::vector<std::string> edge_f_keys = {"edge_feats_dense"};
      for (auto f_key: edge_f_keys) {
        if (contains(param_name_to_address, f_key)) {
          parse_unsafe_param(inputs, ptrs, param_name_to_address, false, f_key,
                             "edge_feature_dense_dims", "edge_embedding_dims");
        }
      }
    }
  }

  if (contains(param_name_to_address, "u_sample_num") && contains(param_name_to_address, "i_sample_num")) {
    int u_sample_num = get_single_int_value(param_name_to_address, "u_sample_num");
    int i_sample_num = get_single_int_value(param_name_to_address, "i_sample_num");
    const std::vector<std::string> batch_keys = {"u_first_src_index", "u_first_dst_index", "u_second_dst_index", "u_first_src_time", "u_first_dst_time",
                                                 "u_second_dst_time", "i_first_src_index", "i_first_dst_index", "i_second_dst_index", "i_first_src_time",
                                                 "i_first_dst_time", "i_second_dst_time", "i_first_src_index_neg", "i_first_dst_index_neg", "i_second_dst_index_neg",
                                                 "i_first_src_time_neg", "i_first_dst_time_neg", "i_second_dst_time_neg"};
    for (const std::string& batch_key: batch_keys) {
      if (contains(param_name_to_address, batch_key)) {
        long batch_struct_address = require_param_address(param_name_to_address, batch_key);
        long* p_batch_struct = (long*) batch_struct_address;
        int total_len = (int) p_batch_struct[1];

        int num_sample = 1;
        if (batch_key.find("u_first_src") != std::string::npos) {
          num_sample = 1;
        } else if (batch_key.find("i_first_src") != std::string::npos) {
          num_sample = 1;
        } else if (batch_key.find("u_first_dst") != std::string::npos) {
          num_sample = u_sample_num;
        } else if (batch_key.find("i_first_dst") != std::string::npos) {
          num_sample = i_sample_num;
        } else if (batch_key.find("u_second_dst") != std::string::npos) {
          num_sample = i_sample_num;
        } else {
          num_sample = u_sample_num;
        }

        int batch_index_num = (num_sample > 0) ? (total_len / num_sample) : 0;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                          {batch_index_num, num_sample}, TORCH_OPTION_INT32, batch_key);
      }
    }
  }

  // add batch_ids — mirrors gcn_add_parameters (angel_torch.cc:1269-1276)
  const std::vector<std::string> batch_keys = {"batch_ids", "u_batch_ids", "i_batch_ids",
      "neg_batch_ids", "neg_u_batch_ids", "neg_i_batch_ids"};

  for (auto batch_key: batch_keys) {
    if (contains(param_name_to_address, batch_key)) {
      long b_struct_address = require_param_address(param_name_to_address, batch_key);
      long* p_b_struct = (long*) b_struct_address;
      int batch_index_num = (int) p_b_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {1, batch_index_num}, TORCH_OPTION_INT32, batch_key);
    }
  }

  // add field_ids — mirrors gcn_add_parameters (angel_torch.cc:1278-1285)
  const std::vector<std::string> field_keys = {"field_ids", "u_field_ids", "i_field_ids",
      "neg_field_ids", "neg_u_field_ids", "neg_i_field_ids"};
  for (auto field_key: field_keys) {
    if (contains(param_name_to_address, field_key)) {
      long f_struct_address = require_param_address(param_name_to_address, field_key);
      long* p_f_struct = (long*) f_struct_address;
      int field_index_num = (int) p_f_struct[1];
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {1, field_index_num}, TORCH_OPTION_INT32, field_key);
    }
  }

  // add x_dense — mirrors gcn_add_parameters (angel_torch.cc:1287-1301)
  if (contains(param_name_to_address, "feature_dense_dim")) {
    int fdd = get_single_int_value(param_name_to_address, "feature_dense_dim");
    const std::vector<std::string> xd_keys = {"x_dense", "pos_x_dense", "neg_x_dense"};
    for (auto xd_key: xd_keys) {
      if (contains(param_name_to_address, xd_key)) {
        long xd_struct_address = require_param_address(param_name_to_address, xd_key);
        long* p_xd_struct = (long*) xd_struct_address;
        int total_len = (int) p_xd_struct[1];
        int x_num = (fdd > 0) ? (total_len / fdd) : total_len;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {x_num, fdd}, TORCH_OPTION_FLOAT, xd_key);
      }
    }
  }

  // add u_dense — mirrors gcn_add_parameters (angel_torch.cc:1303-1317)
  if (contains(param_name_to_address, "user_feature_dense_dim")) {
    int ufd = get_single_int_value(param_name_to_address, "user_feature_dense_dim");
    const std::vector<std::string> ud_keys = {"u_dense", "pos_u_dense", "neg_u_dense"};
    for (auto ud_key: ud_keys) {
      if (contains(param_name_to_address, ud_key)) {
        long ud_struct_address = require_param_address(param_name_to_address, ud_key);
        long* p_ud_struct = (long*) ud_struct_address;
        int total_len = (int) p_ud_struct[1];
        int u_num = (ufd > 0) ? (total_len / ufd) : total_len;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {u_num, ufd}, TORCH_OPTION_FLOAT, ud_key);
      }
    }
  }

  // add i_dense — mirrors gcn_add_parameters (angel_torch.cc:1319-1332)
  if (contains(param_name_to_address, "item_feature_dense_dim")) {
    int ifd = get_single_int_value(param_name_to_address, "item_feature_dense_dim");
    const std::vector<std::string> id_keys = {"i_dense", "pos_i_dense", "neg_i_dense"};
    for (auto id_key: id_keys) {
      if (contains(param_name_to_address, id_key)) {
        long id_struct_address = require_param_address(param_name_to_address, id_key);
        long* p_id_struct = (long*) id_struct_address;
        int total_len = (int) p_id_struct[1];
        int i_num = (ifd > 0) ? (total_len / ifd) : total_len;
        parse_unsafe_param(inputs, ptrs, param_name_to_address,
                           {i_num, ifd}, TORCH_OPTION_FLOAT, id_key);
      }
    }
  }

  // add batchIds / fieldIds — mirrors gcn_add_parameters (angel_torch.cc:1334-1340)
  const std::vector<std::string> id_keys = {"batchIds", "fieldIds"};
  for (auto id_key: id_keys) {
    if (contains(param_name_to_address, id_key)) {
      parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT32, id_key, 1, gatne_id_count);
    }
  }

  // add agg_node — mirrors gcn_add_parameters (angel_torch.cc:1342-1346)
  if (contains(param_name_to_address, "agg_node")) {
    int agg_node = get_single_int_value(param_name_to_address, "agg_node");
    inputs->emplace_back(agg_node);
    ptrs->emplace_back("agg_node", nullptr);
  }

  // add bucket_fields — mirrors gcn_add_parameters (angel_torch.cc:1348-1356)
  if (contains(param_name_to_address, "bucket_fields") && contains(param_name_to_address, "bucket_batch_size")) {
    int bucket_batch_size = get_single_int_value(param_name_to_address, "bucket_batch_size");
    parse_unsafe_param(inputs, ptrs, param_name_to_address, TORCH_OPTION_INT32, "bucket_fields", 1, bucket_batch_size);
  }

  // add feats_dense — mirrors gcn_add_parameters (angel_torch.cc:1358-1362)
  bool has_feats_dense = false;
  if (contains(param_name_to_address, "feature_dense_dims") && contains(param_name_to_address, "feats_dense")) {
    parse_unsafe_param(inputs, ptrs, param_name_to_address, false, "feats_dense",
                       "feature_dense_dims", "embedding_dims");
    has_feats_dense = true;
  }

  // add edge_site_types — mirrors gcn_add_parameters (angel_torch.cc:1364-1377).
  // Positional args in the Python forward_ signature are:
  //   (..., bucket_fields, x_dense, edge_site_types)
  // so when feats_dense (x_dense) is absent but edge_site_types is present,
  // a None placeholder MUST be inserted to keep positions aligned.
  if (contains(param_name_to_address, "edge_site_types")) {
    if (!has_feats_dense) {
      inputs->emplace_back();  // None for x_dense
      ptrs->emplace_back("feats_dense", nullptr);
    }
    long est_struct_address = require_param_address(param_name_to_address, "edge_site_types");
    long* p_est_struct = (long*) est_struct_address;
    int est_len = (int) p_est_struct[1];
    parse_unsafe_param(inputs, ptrs, param_name_to_address,
                       {est_len}, TORCH_OPTION_INT32, "edge_site_types");
  }

  int max_node_num = 0;
  if (contains(param_name_to_address, "max_node_num")) {
    max_node_num = get_single_int_value(param_name_to_address, "max_node_num");
  }
  if (contains(param_name_to_address, "feature_dim")) {
    int feature_dim = get_single_int_value(param_name_to_address, "feature_dim");
    const std::vector<std::string> adj_keys = {"feat_trans", "adj_trans"};
    for (auto adj_key: adj_keys) {
      if (contains(param_name_to_address, adj_key)) {
        if (adj_key == "adj_trans") {
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {batch_size, max_node_num, max_node_num}, TORCH_OPTION_INT64, adj_key);
        } else {
          parse_unsafe_param(inputs, ptrs, param_name_to_address,
                             {batch_size, max_node_num, feature_dim}, TORCH_OPTION_FLOAT, adj_key);
        }
      }
    }
  }

  const std::vector<std::string> trans_keys = {"mask_trans", "type_trans", "in_i_trans", "in_u_trans", "target_trans"};
  for (auto trans_key: trans_keys) {
    if (contains(param_name_to_address, trans_key)) {
      parse_unsafe_param(inputs, ptrs, param_name_to_address,
                         {batch_size, max_node_num}, TORCH_OPTION_INT64, trans_key);
    }
  }
}


void gcn_set_grads_v3(angel::TorchModel *model_ptr,
  const std::vector<std::pair<std::string, void*>> &ptrs,
  std::map<std::string, long>& param_name_to_address) {
  using namespace angel;

  if (!contains(param_name_to_address, "weights")) return;
  int weights_len = get_unsafe_array_length(param_name_to_address, "weights");
  if (weights_len != model_ptr->get_parameters_total_size()) {
    throw std::invalid_argument("unsafe weight gradient buffer length does not match model parameters");
  }

  for (auto item : ptrs)
    if (item.first == "weights")
      model_ptr->set_gcn_gradients(item.second, weights_len);
}

void gcn_set_weights_v3(angel::TorchModel *model_ptr,
    std::vector<std::pair<std::string, void *>> *ptrs,
    std::map<std::string, long>& param_name_to_address) {
    using namespace angel;
    if (!contains(param_name_to_address, "weights")) return;
    long weights_address = require_param_address(param_name_to_address, "weights");

    // 0: float array
    // 1: array len
    long* p_weights_struct = (long*) weights_address;
    void* weights_cptr = (void *) p_weights_struct[0];
    int weights_len = get_unsafe_array_length(param_name_to_address, "weights");
    if (weights_len != model_ptr->get_parameters_total_size()) {
        throw std::invalid_argument("unsafe weight buffer length does not match model parameters");
    }

    // [WEIGHTS-DEBUG] echo the unsafe-struct view of weights once per call.
    // Together with set_gcn_parameters' own log, this lets us tell whether
    // the bad number originates in Java (struct[1] wrong) or in libtorch
    // (model has a different .pt loaded than the driver).
    // std::cout << "[WEIGHTS-DEBUG][C++] gcn_set_weights_v3: weights_address="
    //           << weights_address << " weights_cptr=" << weights_cptr
    //           << " weights_len=" << weights_len << std::endl;


    ptrs->push_back(std::make_pair("weights", weights_cptr));
    model_ptr->set_gcn_parameters(weights_cptr, weights_len);
}

int get_one_dim_array_len(std::map<std::string, long>& param_name_to_address, const std::string& key) {
    return angel::get_unsafe_array_length(param_name_to_address, key);
}


void set_grads_v3(std::vector<torch::jit::IValue> &inputs,
    std::vector<std::pair<std::string, void*>> &ptrs,
    std::map<std::string, long>& param_name_to_address) {
    using namespace angel;
    if (inputs.size() > ptrs.size()) {
        throw std::invalid_argument("unsafe gradient inputs and pointers are misaligned");
    }

    size_t size = inputs.size();
    for (size_t i = 0; i < size; i++) {
        if (inputs[i].isTensor() && inputs[i].toTensor().grad().defined()) {
            // std::cout << "In set_grads_v3, input is tensor, key = " << ptrs[i].first << std::endl;

            int array_len = get_one_dim_array_len(param_name_to_address, ptrs[i].first);
            auto grad_contig = inputs[i].toTensor().grad().contiguous();
            int64_t tensor_len = grad_contig.numel();
            if (array_len != tensor_len || grad_contig.scalar_type() != torch::kFloat ||
                (tensor_len > 0 && ptrs[i].second == nullptr)) {
                throw std::invalid_argument("unsafe gradient shape or dtype mismatch: " + ptrs[i].first);
            }
            if (tensor_len > 0) {
                memcpy(ptrs[i].second, grad_contig.data_ptr<float>(), tensor_len * sizeof(float));
            }


        } else if (inputs[i].isTensorList()) {
            // 2-d array
            // std::cout << "In set_grads_v3, input is tensor list, key = " << ptrs[i].first << std::endl;

            auto list = inputs[i].toTensorList();
            if (ptrs[i].second == nullptr) {
                throw std::invalid_argument("null unsafe gradient list: " + ptrs[i].first);
            }
            long* p_two_dim_array_struct = (long*)(ptrs[i].second);
            long row_count = p_two_dim_array_struct[2];
            if (row_count < 0 || row_count > std::numeric_limits<int>::max() ||
                list.size() > static_cast<size_t>(row_count)) {
                throw std::invalid_argument("unsafe gradient list row count mismatch: " + ptrs[i].first);
            }
            if (row_count > 0 && (p_two_dim_array_struct[0] <= 0 || p_two_dim_array_struct[1] <= 0)) {
                throw std::invalid_argument("null unsafe gradient list metadata: " + ptrs[i].first);
            }
            long* p_two_dim_array = (long*) p_two_dim_array_struct[0];
            int* p_one_dim_arrays_len = (int*) p_two_dim_array_struct[1];
            for (size_t pos = 0; pos < list.size(); pos++) {
                int array_len = p_one_dim_arrays_len[pos];
                if (array_len < 0 || p_two_dim_array[pos] < 0 ||
                    (array_len > 0 && p_two_dim_array[pos] == 0)) {
                    throw std::invalid_argument("invalid unsafe gradient row metadata: " + ptrs[i].first);
                }
                if (list.get(pos).grad().defined()) {
                    auto grad = list.get(pos).grad();
                    int64_t tensor_len = grad.numel();
                    if (array_len != tensor_len || grad.scalar_type() != torch::kFloat || !grad.is_cpu()) {
                        throw std::invalid_argument("unsafe gradient row shape or dtype mismatch: " + ptrs[i].first);
                    }
                    if (tensor_len > 0) {
                        auto grad_contig = grad.contiguous();
                        memcpy(reinterpret_cast<void*>(p_two_dim_array[pos]),
                               grad_contig.data_ptr<float>(), tensor_len * sizeof(float));
                    }
                }
            }
        }
    }
}


JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_gcnBackwardV3
  (JNIEnv *env, jclass jcls, jlong jptr, jlong param_address, jboolean sparse) try {
  using namespace angel;
  if (env->ExceptionCheck()) return 0.0f;
  if (jptr == 0) throw std::invalid_argument("null graph model pointer");
  DEFINE_MODEL_PTR(angel::TorchModel, jptr)




  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;

  // Parse param
  std::map<std::string, long> param_name_to_address;
  // std::cout << "before get_key_to_param" << std::endl;

  get_key_to_param((long) param_address, param_name_to_address);
  // std::cout << "[UNSAFE-TRACE][C++] key-exists: feats_dense=" << contains(param_name_to_address, "feats_dense")
  //           << ", feature_dense_dims=" << contains(param_name_to_address, "feature_dense_dims")
  //           << ", edge_indexs=" << contains(param_name_to_address, "edge_indexs")
  //           << ", edge_types=" << contains(param_name_to_address, "edge_types") << std::endl;


  // std::cout << "before gcn_add_parameters_v3" << std::endl;

  gcn_add_parameters_v3(&inputs, &ptrs, param_name_to_address, sparse);
#ifdef LIBTORCH_VERSION_LATEST
  gcn_align_parameters_v3(ptr->method_schema("forward_"), &inputs, &ptrs, param_name_to_address);
#endif
  // std::cout << "[UNSAFE-TRACE][C++] after gcn_add_parameters_v3: inputs=" << inputs.size()
  //           << ", ptrs=" << ptrs.size() << std::endl;


  // std::cout << "before gcn_set_weights_v3" << std::endl;

  gcn_set_weights_v3(ptr, &ptrs, param_name_to_address);


  // get targets if defined
  at::Tensor targets; // undefined targets

  const bool gatne = contains(param_name_to_address, "dsts");
  if (!gatne && contains(param_name_to_address, "targets")) {
    long target_address = require_param_address(param_name_to_address, "targets");
    // 0: float array
    // 1: array len
    long* p_target_struct = (long*) target_address;
    void* target_cptr = (void *) p_target_struct[0];
    int target_len = get_unsafe_array_length(param_name_to_address, "targets");

    targets = target_len == 0 ? torch::empty({0}, TORCH_OPTION_FLOAT)
                             : torch::from_blob(target_cptr, {target_len}, TORCH_OPTION_FLOAT);
    ptrs.push_back(std::make_pair("targets", target_cptr));
  } else if (gatne) {
    // GATNE uses int64 destination indices where GCN uses float targets.
    // Mirrors Java_..._Torch_gatneBackward (angel_torch.cc) so the V3 off-heap
    // entry can now serve GATNE models too.
    long dst_address = require_param_address(param_name_to_address, "dsts");
    long* p_dst_struct = (long*) dst_address;
    void* dst_cptr = (void *) p_dst_struct[0];
    int dst_len = get_unsafe_array_length(param_name_to_address, "dsts");

    targets = dst_len == 0 ? torch::empty({0}, TORCH_OPTION_INT64)
                          : torch::from_blob(dst_cptr, {dst_len}, TORCH_OPTION_INT64);
    ptrs.push_back(std::make_pair("dsts", dst_cptr));
  }

  ptr->zero_grad();
  // std::cout << "in gcnBackwardV3 before backward, tensor num " << inputs.size() << std::endl;





  auto loss = ptr->backward(inputs, targets);
  // std::cout << "After backward, loss " << loss << std::endl;

  gcn_set_grads_v3(ptr, ptrs, param_name_to_address);
  // std::cout << "After gcn_set_grads_v3" << std::endl;

  // The heap GATNE entry also writes context gradients for dense node features.
  // The ordinary graph entry only writes input gradients when sparse.
  if (sparse || gatne) {
    set_grads_v3(inputs, ptrs, param_name_to_address);
    // std::cout << "After set_grads_v3" << std::endl;
  }

  return loss;

} catch (const std::exception& error) {
  graph_jni_exception(env, error);
  return 0;
} catch (...) {
  if (!env->ExceptionCheck())
    graph_jni_exception(env, std::runtime_error("unknown graph backward native failure"));
  return 0;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gcnExecMethodV3
 * Signature: (JLjava/lang/String;JZ)Ljava/lang/Object;
 */
JNIEXPORT jobject JNICALL Java_com_tencent_angel_pytorch_Torch_gcnExecMethodV3
  (JNIEnv *env, jclass jcls, jlong jptr, jstring jmethod, jlong param_address, jboolean sparse) try {
  using namespace angel;
  if (jptr == 0) throw std::invalid_argument("null graph model pointer");
  DEFINE_MODEL_PTR(angel::TorchModel, jptr)

  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  std::map<std::string, long> param_name_to_address;

  get_key_to_param((long) param_address, param_name_to_address);
  gcn_add_parameters_v3(&inputs, &ptrs, param_name_to_address, sparse);

  GraphMethodName method(env, jmethod);
#ifdef LIBTORCH_VERSION_LATEST
  gcn_align_parameters_v3(ptr->method_schema(method.get()), &inputs, &ptrs, param_name_to_address);
#endif
  gcn_set_weights_v3(ptr, &ptrs, param_name_to_address);
  torch::NoGradGuard no_grad;
  auto output = ptr->exec_method(method.get(), inputs).toTensor().contiguous();

  if (output.numel() > std::numeric_limits<jsize>::max()) {
    throw std::invalid_argument("graph output exceeds Java array capacity");
  }
  jsize output_size = static_cast<jsize>(output.numel());
  jarray joutput;
  if (output.dtype().id() == caffe2::TypeIdentifier::Get<float>()) {
    joutput = env->NewFloatArray(output_size);
    if (joutput == nullptr) return nullptr;
    if (output_size > 0) env->SetFloatArrayRegion((jfloatArray)joutput, 0, output_size, output.data_ptr<float>());
  } else if (output.dtype().id() == caffe2::TypeIdentifier::Get<int64_t>()) {
    joutput = env->NewLongArray(output_size);
    if (joutput == nullptr) return nullptr;
    if (output_size > 0) env->SetLongArrayRegion((jlongArray)joutput, 0, output_size, output.data_ptr<int64_t>());
  } else {
    throw std::logic_error("the dtype for predict should be float or int64");
  }

  return joutput;
} catch (const std::exception& error) {
  graph_jni_exception(env, error);
  return nullptr;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gcnExecMethodV3ToUnsafe
 * Signature: (JLjava/lang/String;JJZ)J
 */
JNIEXPORT jlong JNICALL Java_com_tencent_angel_pytorch_Torch_gcnExecMethodV3ToUnsafe
  (JNIEnv *env, jclass jcls, jlong jptr, jstring jmethod, jlong param_address, jlong output_address, jboolean sparse) try {
  using namespace angel;
  if (jptr == 0 || output_address <= 0) throw std::invalid_argument("null graph model or output pointer");
  DEFINE_MODEL_PTR(angel::TorchModel, jptr)

  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  std::map<std::string, long> param_name_to_address;

  get_key_to_param((long) param_address, param_name_to_address);
  gcn_add_parameters_v3(&inputs, &ptrs, param_name_to_address, sparse);

  GraphMethodName method(env, jmethod);
#ifdef LIBTORCH_VERSION_LATEST
  gcn_align_parameters_v3(ptr->method_schema(method.get()), &inputs, &ptrs, param_name_to_address);
#endif
  gcn_set_weights_v3(ptr, &ptrs, param_name_to_address);
  torch::NoGradGuard no_grad;
  auto output = ptr->exec_method(method.get(), inputs).toTensor().contiguous();

  if (output.dtype().id() != caffe2::TypeIdentifier::Get<float>()) {
    throw std::logic_error("gcnExecMethodV3ToUnsafe only supports float output");
  }

  long* p_output_struct = (long*) output_address;
  float* output_cptr = (float*) p_output_struct[0];
  long output_len = p_output_struct[1];

  int64_t output_numel = output.numel();
  if (output_len < 0 || output_len > std::numeric_limits<int>::max() || output_numel > output_len ||
      (output_numel > 0 && output_cptr == nullptr)) {
    throw std::invalid_argument("unsafe output buffer is null or too small");
  }

  if (output_numel > 0) {
    memcpy(output_cptr, output.data_ptr<float>(), static_cast<size_t>(output_numel) * sizeof(float));
  }
  p_output_struct[1] = static_cast<long>(output_numel);

  return output_address;
} catch (const std::exception& error) {
  graph_jni_exception(env, error);
  return 0;
}
