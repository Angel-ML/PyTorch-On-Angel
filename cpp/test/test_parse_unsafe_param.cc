// ============================================================================
// test_parse_unsafe_param.cc
//
// V3 UNSAFE-PARSE CORRECTNESS TEST  (NOT a "V2 == V3" equivalence proof)
//
// What this test IS:
//   A self-contained unit test that drives the REAL V3 unsafe-parameter parsing
//   code (`angel::parse_unsafe_param` overloads + `gcn_add_parameters_v3` +
//   `get_key_to_param` / `get_single_int_value`) against hand-built off-heap
//   memory whose byte layout is constructed to exactly match what the Java side
//   (TwoDimFloatArray / TwoDimIntArray / OneDim* / IntValue + GNNUnsafeParams)
//   exports. It verifies that, GIVEN a known raw-memory layout, the C++ parser
//   produces tensors of the correct shape / dtype / requires_grad and wrapping
//   the correct values.
//
//   It therefore catches layout / indexing / reshape / branch-routing bugs in
//   the V3 parse path.
//
// What this test is NOT:
//   It does NOT prove that the real V2 path (`gcn_add_parameters` reading a JVM
//   jobject map) yields bit-identical results to the real V3 path. The "expected"
//   tensors here are reference tensors built by the test, derived from the add_input
//   semantics documented in the implementation — they are NOT produced by running
//   the actual V2 code. A true V2==V3 equivalence proof would require spinning up a
//   JVM and invoking the real `gcn_add_parameters` (see docs/v2v3_diff_copy_plan.md).
//
// Build (requires libtorch; NOT buildable without TORCH_HOME):
//   cd cpp && cmake -DBUILD_TESTS=ON -DTORCH_HOME=/path/to/libtorch -B build
//   cmake --build build --target test_parse_unsafe_param
//   ./build/test_parse_unsafe_param     # exit code 0 => all checks passed
// ============================================================================

#include <angel/pytorch/parse_unsafe_param.h>
#include <angel/pytorch/utils.h>   // provides angel::get_device()
#include <angel/commons.h>

#include <torch/torch.h>
#include <torch/script.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace angel;

// `gcn_add_parameters_v3` is a global free function defined in
// angel_torch_v2.cc but not declared in any header. Forward-declare it so the
// linker resolves it from the torch_angel library.
void gcn_add_parameters_v3(std::vector<torch::jit::IValue>* inputs,
                           std::vector<std::pair<std::string, void*>>* ptrs,
                           std::map<std::string, long>& param_name_to_address,
                           bool sparse);
void set_grads_v3(std::vector<torch::jit::IValue>& inputs,
                  std::vector<std::pair<std::string, void*>>& ptrs,
                  std::map<std::string, long>& params);
#ifdef LIBTORCH_VERSION_LATEST
void gcn_align_parameters_v3(const c10::FunctionSchema& schema,
                            std::vector<torch::jit::IValue>* inputs,
                            std::vector<std::pair<std::string, void*>>* ptrs,
                            std::map<std::string, long>& params);
#endif

// ---------------------------------------------------------------------------
// Tiny assertion framework (no gtest dependency).
// ---------------------------------------------------------------------------
static int g_checks = 0;
static int g_failures = 0;

#ifdef CHECK
#undef CHECK
#endif
#define CHECK(cond, msg)                                                        \
  do {                                                                          \
    g_checks++;                                                                 \
    if (!(cond)) {                                                              \
      g_failures++;                                                             \
      std::cerr << "[FAIL] " << msg << "  (" #cond ")  at " << __FILE__ << ":"  \
                << __LINE__ << std::endl;                                       \
    }                                                                           \
  } while (0)

// ---------------------------------------------------------------------------
// Off-heap layout builders. These mirror exactly the structs the Java unsafe
// containers export (see java/.../unsafe/*.java). Memory is intentionally
// leaked — the process is short-lived and the data must outlive the tensors
// (which zero-copy wrap it via from_blob).
// ---------------------------------------------------------------------------

// TwoDimFloatArray struct: [0]=long* rowAddrs (float* per row), [1]=int* rowLens.
static long build_float2d_struct(const std::vector<std::vector<float>>& rows) {
  int n = static_cast<int>(rows.size());
  long* rowAddrs = new long[n];
  int* rowLens = new int[n];
  for (int i = 0; i < n; i++) {
    if (rows[i].empty()) {
      // Java's TwoDimFloatArray allocates actualLen=1 for a 0-length slot, so
      // the exported row address is NON-null with len 0. Match that exactly.
      float* buf = new float[1];
      buf[0] = 0.0f;
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = 0;
    } else {
      float* buf = new float[rows[i].size()];
      std::memcpy(buf, rows[i].data(), rows[i].size() * sizeof(float));
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = static_cast<int>(rows[i].size());
    }
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(rowAddrs);
  st[1] = reinterpret_cast<long>(rowLens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// TwoDimIntArray struct: [0]=long* rowAddrs (int* per row), [1]=int* rowLens,
// [2]=array_num.
static long build_int2d_struct(const std::vector<std::vector<int>>& rows) {
  int n = static_cast<int>(rows.size());
  long* rowAddrs = new long[n];
  int* rowLens = new int[n];
  for (int i = 0; i < n; i++) {
    if (rows[i].empty()) {
      // Java's TwoDimIntArray allocates actualLen=1 for a 0-length slot => the
      // exported row address is NON-null with len 0. This drives the parser's
      // {input_size, 0} empty-tensor branch (rather than the null-row skip).
      int* buf = new int[1];
      buf[0] = 0;
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = 0;
    } else {
      int* buf = new int[rows[i].size()];
      std::memcpy(buf, rows[i].data(), rows[i].size() * sizeof(int));
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = static_cast<int>(rows[i].size());
    }
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(rowAddrs);
  st[1] = reinterpret_cast<long>(rowLens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// TwoDimLongArray struct: [0]=long* rowAddrs (int64* per row), [1]=int* rowLens,
// [2]=array_num. Used for "neighbors" (int64 2-d payload).
static long build_long2d_struct(const std::vector<std::vector<int64_t>>& rows) {
  int n = static_cast<int>(rows.size());
  long* rowAddrs = new long[n];
  int* rowLens = new int[n];
  for (int i = 0; i < n; i++) {
    if (rows[i].empty()) {
      int64_t* buf = new int64_t[1];
      buf[0] = 0;
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = 0;
    } else {
      int64_t* buf = new int64_t[rows[i].size()];
      std::memcpy(buf, rows[i].data(), rows[i].size() * sizeof(int64_t));
      rowAddrs[i] = reinterpret_cast<long>(buf);
      rowLens[i] = static_cast<int>(rows[i].size());
    }
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(rowAddrs);
  st[1] = reinterpret_cast<long>(rowLens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// feat_dim / embedding_dim struct: [0]=int* dims, [1]=array_num.
// (parse_unsafe_param reads [0] for both; [1] (array_num) only from the
//  feat_dim struct.)
static long build_dim_struct(const std::vector<int>& dims) {
  int n = static_cast<int>(dims.size());
  int* d = new int[n];
  for (int i = 0; i < n; i++) d[i] = dims[i];
  long* st = new long[2];
  st[0] = reinterpret_cast<long>(d);
  st[1] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// OneDim* struct: [0]=data ptr, [1]=array_len.
static long build_float1d_struct(const std::vector<float>& data) {
  int n = static_cast<int>(data.size());
  float* buf = new float[n > 0 ? n : 1];
  for (int i = 0; i < n; i++) buf[i] = data[i];
  long* st = new long[2];
  st[0] = reinterpret_cast<long>(buf);
  st[1] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

static long build_long1d_struct(const std::vector<int64_t>& data) {
  int n = static_cast<int>(data.size());
  int64_t* buf = new int64_t[n > 0 ? n : 1];
  for (int i = 0; i < n; i++) buf[i] = data[i];
  long* st = new long[2];
  st[0] = reinterpret_cast<long>(buf);
  st[1] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

static long build_int1d_struct(const std::vector<int>& data) {
  int n = static_cast<int>(data.size());
  int* buf = new int[n > 0 ? n : 1];
  for (int i = 0; i < n; i++) buf[i] = data[i];
  long* st = new long[2];
  st[0] = reinterpret_cast<long>(buf);
  st[1] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// IntValue: struct address points directly to a single int
// (get_single_int_value reads ((int*)addr)[0]).
static long build_int_scalar(int v) {
  int* p = new int[1];
  p[0] = v;
  return reinterpret_cast<long>(p);
}

// Top-level GNNUnsafeParams struct consumed by get_key_to_param:
//   [0]=long* paramAddrs, [1]=long* nameAddrs (char* C-strings), [2]=param_num.
static long build_param_table(
    const std::vector<std::pair<std::string, long>>& entries) {
  int n = static_cast<int>(entries.size());
  long* paramArr = new long[n];
  long* nameArr = new long[n];
  for (int i = 0; i < n; i++) {
    paramArr[i] = entries[i].second;
    char* nm = new char[entries[i].first.size() + 1];
    std::strcpy(nm, entries[i].first.c_str());
    nameArr[i] = reinterpret_cast<long>(nm);
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(paramArr);
  st[1] = reinterpret_cast<long>(nameArr);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// ---------------------------------------------------------------------------
// Tensor assertions.
// ---------------------------------------------------------------------------
static bool values_equal(const at::Tensor& a, const at::Tensor& ref) {
  auto ac = a.detach().to(torch::kCPU).contiguous();
  auto rc = ref.detach().to(torch::kCPU).contiguous();
  if (ac.sizes() != rc.sizes()) return false;
  if (ac.scalar_type() != rc.scalar_type()) return false;
  return torch::equal(ac, rc);
}

static void check_tensor(const at::Tensor& t,
                         const std::vector<int64_t>& shape,
                         at::ScalarType dtype,
                         bool grad,
                         const at::Tensor& ref,
                         const std::string& tag) {
  CHECK(t.dim() == static_cast<int64_t>(shape.size()), tag + " ndim");
  if (t.dim() == static_cast<int64_t>(shape.size())) {
    bool shape_ok = true;
    for (size_t i = 0; i < shape.size(); i++)
      if (t.size(static_cast<int64_t>(i)) != shape[i]) shape_ok = false;
    CHECK(shape_ok, tag + " shape");
  }
  CHECK(t.scalar_type() == dtype, tag + " dtype");
  CHECK(t.requires_grad() == grad, tag + " requires_grad");
  if (ref.defined()) CHECK(values_equal(t, ref), tag + " values");
}

static at::Tensor ref_float(const std::vector<float>& data,
                            std::vector<int64_t> shape) {
  return torch::tensor(data, TORCH_OPTION_FLOAT).reshape(shape);
}

static at::Tensor ref_int32(const std::vector<int>& data,
                            std::vector<int64_t> shape) {
  std::vector<int32_t> d(data.begin(), data.end());
  return torch::tensor(d, TORCH_OPTION_INT32).reshape(shape);
}

static at::Tensor ref_int64(const std::vector<int64_t>& data,
                            std::vector<int64_t> shape) {
  return torch::tensor(data, TORCH_OPTION_INT64).reshape(shape);
}

// ===========================================================================
// Test 1: feats — SPARSE branch (requires_grad float, reshaped by embed dims).
// ===========================================================================
static void test_feats_sparse() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  // 3 rows: [4 floats], [empty], [6 floats]; embedding dims all 2.
  m["feats"] = build_float2d_struct({{1, 2, 3, 4}, {}, {5, 6, 7, 8, 9, 10}});
  m["feature_dims"] = build_dim_struct({2, 2, 2});    // array_num=3; unused values in sparse
  m["embedding_dims"] = build_dim_struct({2, 2, 2});

  parse_unsafe_param(&inputs, &ptrs, m, /*sparse=*/true, "feats", "feature_dims", "embedding_dims");

  CHECK(inputs.size() == 1, "sparse feats: one IValue pushed");
  CHECK(ptrs.size() == 1 && ptrs[0].first == "feats", "sparse feats: ptr key");
  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 3, "sparse feats: 3 tensors");
  if (lst.size() == 3) {
    check_tensor(lst.get(0), {2, 2}, torch::kFloat, true,
                 ref_float({1, 2, 3, 4}, {2, 2}), "sparse feats[0]");
    check_tensor(lst.get(1), {0, 2}, torch::kFloat, true, at::Tensor(), "sparse feats[1] empty");
    check_tensor(lst.get(2), {3, 2}, torch::kFloat, true,
                 ref_float({5, 6, 7, 8, 9, 10}, {3, 2}), "sparse feats[2]");
  }
}

// ===========================================================================
// Test 2: feats — DENSE branch (no grad float, reshaped by feature dims).
// ===========================================================================
static void test_feats_dense() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  // 2 rows: [6 floats -> {2,3}], [empty -> {0,3}]; feat dims all 3.
  m["feats"] = build_float2d_struct({{1, 2, 3, 4, 5, 6}, {}});
  m["feature_dims"] = build_dim_struct({3, 3});
  m["embedding_dims"] = build_dim_struct({3, 3});  // unused in dense

  parse_unsafe_param(&inputs, &ptrs, m, /*sparse=*/false, "feats", "feature_dims", "embedding_dims");

  CHECK(inputs.size() == 1, "dense feats: one IValue");
  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 2, "dense feats: 2 tensors");
  if (lst.size() == 2) {
    check_tensor(lst.get(0), {2, 3}, torch::kFloat, false,
                 ref_float({1, 2, 3, 4, 5, 6}, {2, 3}), "dense feats[0]");
    check_tensor(lst.get(1), {0, 3}, torch::kFloat, false, at::Tensor(), "dense feats[1] empty");
  }
}

// ===========================================================================
// Test 3: int-2d edge with input_size=2, no batch truncation.
// ===========================================================================
static void test_int2d_edge() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  // 2 rows: [4 ints -> {2,2}], [empty -> {2,0}].
  m["edge_pairs"] = build_int2d_struct({{10, 11, 12, 13}, {}});

  parse_unsafe_param(&inputs, &ptrs, m, TORCH_OPTION_INT32, "edge_pairs",
                     /*input_size=*/2, /*batch_size=*/-1);

  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 2, "int2d edge: 2 tensors");
  if (lst.size() == 2) {
    check_tensor(lst.get(0), {2, 2}, torch::kInt32, false,
                 ref_int32({10, 11, 12, 13}, {2, 2}), "int2d edge[0]");
    check_tensor(lst.get(1), {2, 0}, torch::kInt32, false, at::Tensor(), "int2d edge[1] empty");
  }
}

// ===========================================================================
// Test 4: int-2d batch_size truncation (array_num=4, batch_size=2 => 2 rows).
// ===========================================================================
static void test_int2d_batch_truncation() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  m["edge_indexs"] = build_int2d_struct({{1, 2}, {3, 4}, {5, 6}, {7, 8}});  // 4 rows

  parse_unsafe_param(&inputs, &ptrs, m, TORCH_OPTION_INT32, "edge_indexs",
                     /*input_size=*/1, /*batch_size=*/2);

  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 2, "batch truncation: only first 2 of 4 rows parsed");
  if (lst.size() == 2) {
    check_tensor(lst.get(0), {1, 2}, torch::kInt32, false,
                 ref_int32({1, 2}, {1, 2}), "trunc[0]");
    check_tensor(lst.get(1), {1, 2}, torch::kInt32, false,
                 ref_int32({3, 4}, {1, 2}), "trunc[1]");
  }
}

// ===========================================================================
// Test 5: int-2d edge_types with input_size=3.
// ===========================================================================
static void test_int2d_edge_types() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  // 1 row of 6 ints -> {3, 2}.
  m["edge_types"] = build_int2d_struct({{1, 2, 3, 4, 5, 6}});

  parse_unsafe_param(&inputs, &ptrs, m, TORCH_OPTION_INT32, "edge_types",
                     /*input_size=*/3, /*batch_size=*/-1);

  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 1, "edge_types: 1 tensor");
  if (lst.size() == 1) {
    check_tensor(lst.get(0), {3, 2}, torch::kInt32, false,
                 ref_int32({1, 2, 3, 4, 5, 6}, {3, 2}), "edge_types[0]");
  }
}

// ===========================================================================
// Test 6: overload 3 — 1-d array reshaped to explicit sizes.
// ===========================================================================
static void test_1d_explicit_sizes() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  // float grad, 6 floats -> {2,3}.
  m["x"] = build_float1d_struct({1, 2, 3, 4, 5, 6});
  parse_unsafe_param(&inputs, &ptrs, m, {2, 3}, TORCH_OPTION_FLOAT_GRAD, "x");

  CHECK(inputs.size() == 1, "1d explicit: one IValue");
  CHECK(inputs[0].isTensor(), "1d explicit: is a single tensor (not list)");
  if (inputs[0].isTensor())
    check_tensor(inputs[0].toTensor(), {2, 3}, torch::kFloat, true,
                 ref_float({1, 2, 3, 4, 5, 6}, {2, 3}), "1d explicit x");
}

// ===========================================================================
// Test 7: overload 4 — 1-d array keeps its default rank-one shape.
// ===========================================================================
static void test_1d_default_shape() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  m["type"] = build_int1d_struct({7, 8, 9, 10, 11});
  parse_unsafe_param(&inputs, &ptrs, m, TORCH_OPTION_INT32, "type");

  CHECK(inputs.size() == 1, "1d default: one IValue");
  CHECK(inputs[0].isTensor(), "1d default: single tensor");
  if (inputs[0].isTensor())
    check_tensor(inputs[0].toTensor(), {5}, torch::kInt32, false,
                 ref_int32({7, 8, 9, 10, 11}, {5}), "1d default type");
}

// ===========================================================================
// Test 8: interface layer — gcn_add_parameters_v3 + get_key_to_param.
//   Exercises key-based routing: feats (sparse), edge_indexs with edge_len,
//   edge_types (input_size=3), and the batch_size scalar read.
// ===========================================================================
static void test_gcn_add_parameters_v3_interface() {
  // Build a full param table with only the keys needed to trigger the feature +
  // edge + edge_types + batch_size branches (all other branches are guarded by
  // `contains(...)` and stay off since their keys are absent).
  std::vector<std::pair<std::string, long>> entries;
  entries.emplace_back("feats", build_float2d_struct({{1, 2, 3, 4}, {5, 6}}));  // {2,2},{1,2}
  entries.emplace_back("feature_dims", build_dim_struct({2, 2}));
  entries.emplace_back("embedding_dims", build_dim_struct({2, 2}));
  entries.emplace_back("edge_indexs", build_int2d_struct({{100, 101, 102, 103}, {104, 105}}));
  entries.emplace_back("edge_len", build_int_scalar(2));   // edge_len=2 => input_size=2
  entries.emplace_back("edge_types", build_int2d_struct({{9, 8, 7, 6, 5, 4}}));  // {3,2}
  entries.emplace_back("batch_size", build_int_scalar(4)); // read + (void) only

  long param_address = build_param_table(entries);

  std::map<std::string, long> m;
  get_key_to_param(param_address, m);
  CHECK(m.size() == entries.size(), "interface: get_key_to_param parsed all keys");
  CHECK(get_single_int_value(m, "edge_len") == 2, "interface: edge_len scalar read");
  CHECK(get_single_int_value(m, "batch_size") == 4, "interface: batch_size scalar read");

  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  gcn_add_parameters_v3(&inputs, &ptrs, m, /*sparse=*/true);

  // Expected order: feats, edge_indexs, edge_types (batch_size not pushed).
  CHECK(inputs.size() == 3, "interface: 3 IValues (feats, edge_indexs, edge_types)");
  CHECK(ptrs.size() == 3, "interface: 3 ptrs");
  if (ptrs.size() == 3) {
    CHECK(ptrs[0].first == "feats", "interface: ptr[0]=feats");
    CHECK(ptrs[1].first == "edge_indexs", "interface: ptr[1]=edge_indexs");
    CHECK(ptrs[2].first == "edge_types", "interface: ptr[2]=edge_types");
  }
  if (inputs.size() == 3) {
    auto feats = inputs[0].toTensorList();
    CHECK(feats.size() == 2, "interface: feats 2 tensors");
    if (feats.size() == 2) {
      check_tensor(feats.get(0), {2, 2}, torch::kFloat, true,
                   ref_float({1, 2, 3, 4}, {2, 2}), "interface feats[0]");
      check_tensor(feats.get(1), {1, 2}, torch::kFloat, true,
                   ref_float({5, 6}, {1, 2}), "interface feats[1]");
    }
    auto edges = inputs[1].toTensorList();
    CHECK(edges.size() == 2, "interface: edge_indexs 2 tensors");
    if (edges.size() == 2) {
      // input_size=2 => {2, len/2}
      check_tensor(edges.get(0), {2, 2}, torch::kInt32, false,
                   ref_int32({100, 101, 102, 103}, {2, 2}), "interface edge[0]");
      check_tensor(edges.get(1), {2, 1}, torch::kInt32, false,
                   ref_int32({104, 105}, {2, 1}), "interface edge[1]");
    }
    auto types = inputs[2].toTensorList();
    CHECK(types.size() == 1, "interface: edge_types 1 tensor");
    if (types.size() == 1) {
      check_tensor(types.get(0), {3, 2}, torch::kInt32, false,
                   ref_int32({9, 8, 7, 6, 5, 4}, {3, 2}), "interface edge_types[0]");
    }
  }
}

// ===========================================================================
// Test 9: interface layer — edge_len != 2 routes edge_indexs to input_size=1.
// ===========================================================================
static void test_gcn_v3_edge_len_routing() {
  std::vector<std::pair<std::string, long>> entries;
  // edge_len=3 (!=2, !=-1) => input_size becomes 1 for edge_indexs.
  entries.emplace_back("edge_indexs", build_int2d_struct({{100, 101, 102}, {103, 104, 105}}));
  entries.emplace_back("edge_len", build_int_scalar(3));

  long param_address = build_param_table(entries);
  std::map<std::string, long> m;
  get_key_to_param(param_address, m);

  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  gcn_add_parameters_v3(&inputs, &ptrs, m, /*sparse=*/true);

  // Only edge_indexs is present. Note batch_size passed to the int-2d overload
  // equals edge_len (3); array_num=2 so 3<2 is false => no truncation (2 rows).
  CHECK(inputs.size() == 1, "edge_len routing: only edge_indexs pushed");
  if (inputs.size() == 1) {
    auto edges = inputs[0].toTensorList();
    CHECK(edges.size() == 2, "edge_len routing: 2 rows (no truncation)");
    if (edges.size() == 2) {
      // input_size=1 => {1, len}
      check_tensor(edges.get(0), {1, 3}, torch::kInt32, false,
                   ref_int32({100, 101, 102}, {1, 3}), "edge_len routing edge[0]");
      check_tensor(edges.get(1), {1, 3}, torch::kInt32, false,
                   ref_int32({103, 104, 105}, {1, 3}), "edge_len routing edge[1]");
    }
  }
}

// ===========================================================================
// Test 10: NEW overload — "neighbors" parsed via explicit "neighbor_num".
//   Strictly mirrors add_input (utils.cc:108) used by gcnBackward
//   (angel_torch.cc:1103): each tensor is {input_size, neighbor_num[i]} and
//   the tensor COUNT equals the neighbor_num length (NOT edge_type_num, NOT
//   array_len/batch_size). This is the crux of the V3<->gcnBackward fix.
// ===========================================================================
static void test_neighbors_overload() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> m;

  const int batch_size = 2;  // == input_size (first dim of every tensor)
  // 2 neighbor slots: neighbor_num = {3, 2}; row i holds batch_size*num int64.
  m["neighbors"] = build_long2d_struct({{10, 11, 12, 13, 14, 15}, {20, 21, 22, 23}});
  m["neighbor_num"] = build_int1d_struct({3, 2});

  parse_unsafe_param(&inputs, &ptrs, m, TORCH_OPTION_INT64, "neighbors",
                     "neighbor_num", batch_size);

  CHECK(inputs.size() == 1, "neighbors overload: one IValue pushed");
  CHECK(ptrs.size() == 1 && ptrs[0].first == "neighbors", "neighbors overload: ptr key");
  auto lst = inputs[0].toTensorList();
  CHECK(lst.size() == 2, "neighbors overload: tensor count == neighbor_num length");
  if (lst.size() == 2) {
    check_tensor(lst.get(0), {2, 3}, torch::kLong, false,
                 ref_int64({10, 11, 12, 13, 14, 15}, {2, 3}), "neighbors[0]");
    check_tensor(lst.get(1), {2, 2}, torch::kLong, false,
                 ref_int64({20, 21, 22, 23}, {2, 2}), "neighbors[1]");
  }
}

// ===========================================================================
// Test 11: interface layer — gcn_add_parameters_v3 routes "neighbors" through
//   the new overload (guarded by edge_type_num) and preserves value/shape.
// ===========================================================================
static void test_gcn_v3_neighbors_routing() {
  std::vector<std::pair<std::string, long>> entries;
  entries.emplace_back("batch_size", build_int_scalar(2));
  entries.emplace_back("edge_type_num", build_int_scalar(2));  // opens neighbors block
  entries.emplace_back("neighbors", build_long2d_struct({{10, 11, 12, 13, 14, 15}, {20, 21, 22, 23}}));
  entries.emplace_back("neighbor_num", build_int1d_struct({3, 2}));

  long param_address = build_param_table(entries);
  std::map<std::string, long> m;
  get_key_to_param(param_address, m);

  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  gcn_add_parameters_v3(&inputs, &ptrs, m, /*sparse=*/true);

  // Only "neighbors" is a tensor input (batch_size/edge_type_num are scalars,
  // neighbors_type/neighbors_flag absent).
  CHECK(inputs.size() == 1, "neighbors routing: only neighbors pushed");
  CHECK(ptrs.size() == 1 && ptrs[0].first == "neighbors", "neighbors routing: ptr key");
  if (inputs.size() == 1) {
    auto lst = inputs[0].toTensorList();
    CHECK(lst.size() == 2, "neighbors routing: 2 tensors");
    if (lst.size() == 2) {
      check_tensor(lst.get(0), {2, 3}, torch::kLong, false,
                   ref_int64({10, 11, 12, 13, 14, 15}, {2, 3}), "routing neighbors[0]");
      check_tensor(lst.get(1), {2, 2}, torch::kLong, false,
                   ref_int64({20, 21, 22, 23}, {2, 2}), "routing neighbors[1]");
    }
  }
}

template <typename F>
static void check_invalid(F call, const std::string& name) {
  bool rejected = false;
  try { call(); } catch (const std::invalid_argument&) { rejected = true; }
  CHECK(rejected, name);
}

static void test_2d_null_rows() {
  std::map<std::string, long> params;
  params["edge_pairs"] = build_int2d_struct({{1, 2}, {}, {3, 4, 5, 6}});
  auto* header = reinterpret_cast<long*>(params["edge_pairs"]);
  auto* addresses = reinterpret_cast<long*>(header[0]);
  auto* lengths = reinterpret_cast<int*>(header[1]);
  addresses[1] = 0;
  auto parse = [&](const torch::TensorOptions& option, int batch_size) {
    std::vector<torch::jit::IValue> inputs;
    std::vector<std::pair<std::string, void*>> ptrs;
    parse_unsafe_param(&inputs, &ptrs, params, option, "edge_pairs", 2, batch_size);
    return inputs[0];
  };
  auto list = parse(TORCH_OPTION_INT32, -1).toTensorList();
  CHECK(list.size() == 3, "null int2d middle row preserves row count");
  if (list.size() == 3) {
    check_tensor(list.get(0), {2, 1}, torch::kInt32, false,
                 ref_int32({1, 2}, {2, 1}), "null int2d first row");
    check_tensor(list.get(1), {2, 0}, torch::kInt32, false, at::Tensor(), "null int2d middle row");
    check_tensor(list.get(2), {2, 2}, torch::kInt32, false,
                 ref_int32({3, 4, 5, 6}, {2, 2}), "null int2d trailing row");
  }
  auto clipped = parse(TORCH_OPTION_INT32, 2).toTensorList();
  CHECK(clipped.size() == 2 && clipped.get(1).numel() == 0,
        "null int2d middle row counts toward batch truncation");
  lengths[1] = 2;
  check_invalid([&] { parse(TORCH_OPTION_INT32, -1); }, "null nonempty int2d row rejected");
  lengths[1] = -2;
  check_invalid([&] { parse(TORCH_OPTION_INT32, -1); }, "negative null int2d row length rejected");
  lengths[1] = 1;
  check_invalid([&] { parse(TORCH_OPTION_INT32, -1); }, "fractional null int2d row length rejected");
  lengths[1] = 0;
  addresses[1] = -1;
  check_invalid([&] { parse(TORCH_OPTION_INT32, -1); }, "negative empty int2d address rejected");
  addresses[1] = 0;
  bool rejected_grad = false;
  try { parse(TORCH_OPTION_INT32.requires_grad(true), -1); }
  catch (const std::exception&) { rejected_grad = true; }
  CHECK(rejected_grad, "integer int2d tensors cannot require gradients");

  params["feats"] = build_float2d_struct({{1, 2}, {}, {3, 4, 5, 6}});
  params["feature_dims"] = build_dim_struct({2, 2, 2});
  params["embedding_dims"] = build_dim_struct({2, 2, 2});
  header = reinterpret_cast<long*>(params["feats"]);
  reinterpret_cast<long*>(header[0])[1] = 0;
  for (bool sparse : {false, true}) {
    std::vector<torch::jit::IValue> inputs;
    std::vector<std::pair<std::string, void*>> ptrs;
    parse_unsafe_param(&inputs, &ptrs, params, sparse, "feats", "feature_dims", "embedding_dims");
    auto floats = inputs[0].toTensorList();
    CHECK(floats.size() == 3, "null float2d middle row preserves row count");
    if (floats.size() == 3) {
      check_tensor(floats.get(1), {0, 2}, torch::kFloat, sparse, at::Tensor(), "null float2d middle row");
      check_tensor(floats.get(2), {2, 2}, torch::kFloat, sparse,
                   ref_float({3, 4, 5, 6}, {2, 2}), "null float2d trailing row");
    }
  }
  std::vector<torch::jit::IValue> float_inputs;
  std::vector<std::pair<std::string, void*>> float_ptrs;
  parse_unsafe_param(&float_inputs, &float_ptrs, params, TORCH_OPTION_FLOAT_GRAD, "feats", 2, -1);
  auto floats = float_inputs[0].toTensorList();
  CHECK(floats.size() == 3, "generic float2d null row preserves row count");
  if (floats.size() == 3) {
    check_tensor(floats.get(1), {2, 0}, torch::kFloat, true, at::Tensor(), "generic float2d null empty gradient row");
    check_tensor(floats.get(2), {2, 2}, torch::kFloat, true,
                 ref_float({3, 4, 5, 6}, {2, 2}), "generic float2d trailing row");
  }
}

static void test_gradient_list_metadata() {
  std::map<std::string, long> params;
  params["feats"] = build_float2d_struct({{1, 2}, {}, {3, 4}});
  params["feature_dims"] = build_dim_struct({2, 2, 2});
  params["embedding_dims"] = build_dim_struct({2, 2, 2});
  auto* header = reinterpret_cast<long*>(params["feats"]);
  auto* addresses = reinterpret_cast<long*>(header[0]);
  auto* lengths = reinterpret_cast<int*>(header[1]);
  addresses[1] = 0;
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  parse_unsafe_param(&inputs, &ptrs, params, true, "feats", "feature_dims", "embedding_dims");
  auto list = inputs[0].toTensorList();
  list.get(0).mutable_grad() = ref_float({5, 6}, {1, 2});
  list.get(1).mutable_grad() = torch::empty({0, 2}, TORCH_OPTION_FLOAT);
  list.get(2).mutable_grad() = ref_float({7, 8}, {1, 2});
  auto write = [&] { set_grads_v3(inputs, ptrs, params); };
  write();
  CHECK(values_equal(list.get(2), ref_float({7, 8}, {1, 2})),
        "null middle gradient row keeps trailing writeback position");
  for (long count : {0L, 2L, -1L, static_cast<long>(std::numeric_limits<int>::max()) + 1}) {
    header[2] = count;
    check_invalid(write, "gradient row count mismatch or overflow rejected");
  }
  header[2] = 3;
  list.get(1).mutable_grad() = at::Tensor();
  lengths[1] = -1;
  check_invalid(write, "negative gradient row length rejected even with undefined gradient");
  lengths[1] = 0;
  long trailing_address = addresses[2];
  addresses[2] = 0;
  check_invalid(write, "null nonempty gradient row rejected");
  addresses[2] = trailing_address;
  addresses[1] = -1;
  check_invalid(write, "negative empty gradient row address rejected");
  addresses[1] = 0;
  long address_table = header[0];
  header[0] = 0;
  check_invalid(write, "null gradient address table rejected before row access");
  header[0] = address_table;
  long length_table = header[1];
  header[1] = 0;
  check_invalid(write, "null gradient length table rejected before row access");
  header[1] = length_table;
  list.get(2).mutable_grad() = torch::ones({1, 2}, torch::TensorOptions().dtype(torch::kDouble));
  check_invalid(write, "nonfloat list gradient rejected");
  list.get(2).mutable_grad() = ref_float({7, 8}, {1, 2});
  list.get(1).mutable_grad() = torch::empty({0, 2}, torch::TensorOptions().dtype(torch::kDouble));
  check_invalid(write, "nonfloat empty list gradient rejected");
  list.get(1).mutable_grad() = torch::empty({0, 2}, TORCH_OPTION_FLOAT);
  std::vector<at::Tensor> prefix = {list.get(0), list.get(1)};
  inputs[0] = torch::jit::IValue(prefix);
  write();
  CHECK(values_equal(list.get(2), ref_float({7, 8}, {1, 2})),
        "batch-clipped gradient list is accepted without touching trailing rows");
  long empty_header[3] = {0, 0, 0};
  inputs[0] = torch::jit::IValue(std::vector<at::Tensor>{});
  ptrs[0].second = empty_header;
  write();
  CHECK(true, "zero-row null gradient pointer tables accepted");
}

static std::map<std::string, long> build_ctr_params() {
  return {{"batch_size", build_int_scalar(2)},
          {"index", build_long1d_struct({0, 1})},
          {"feats", build_long1d_struct({1, 2})},
          {"values", build_float1d_struct({1, 1})},
          {"targets", build_float1d_struct({0, 1})},
          {"bias", build_float1d_struct({1})},
          {"weights", build_float1d_struct({2, 3})},
          {"embedding", build_float1d_struct({1, 2, 3, 4})},
          {"embedding_dim", build_int_scalar(2)},
          {"mats", build_float1d_struct({11, 12, 21, 22, 23, 24})},
          {"mats_sizes", build_int1d_struct({1, 2, 2, 2})},
          {"fields", build_long1d_struct({0, 1})},
          {"dense_inputs", build_float1d_struct({1, 2})}};
}

static void test_ctr_invalid_shapes() {
  auto valid = build_ctr_params();
  auto reject = [&](std::map<std::string, long> params, const std::string& name) {
    std::vector<torch::jit::IValue> inputs;
    std::vector<CtrUnsafeBuffer> buffers;
    check_invalid([&] { ctr_add_parameters_v3(&inputs, &buffers, params); }, name);
  };
  auto params = valid;
  params["index"] = 0;
  reject(params, "CTR null slot rejected");
  params = valid;
  long null_payload[2] = {0, 2};
  params["values"] = reinterpret_cast<long>(null_payload);
  reject(params, "CTR null nonempty payload rejected");
  long negative_length[2] = {reinterpret_cast<long>(&null_payload), -1};
  params["values"] = reinterpret_cast<long>(negative_length);
  reject(params, "CTR negative length rejected");
  negative_length[1] = static_cast<long>(std::numeric_limits<int>::max()) + 1;
  reject(params, "CTR overflowing length rejected");
  params = valid;
  params["values"] = build_float1d_struct({1});
  reject(params, "CTR feature lengths mismatch rejected");
  params = valid;
  params["embedding_dim"] = build_int_scalar(0);
  reject(params, "CTR zero embedding dimension rejected");
  params["embedding_dim"] = build_int_scalar(-2);
  reject(params, "CTR negative embedding dimension rejected");
  params["embedding_dim"] = build_int_scalar(3);
  reject(params, "CTR fractional embedding row rejected");
  params = valid;
  params["embedding"] = build_float1d_struct({1, 2});
  reject(params, "CTR embedding index shape mismatch rejected");
  params = valid;
  params["mats_sizes"] = build_int1d_struct({1, 2, 3});
  reject(params, "CTR odd mats_sizes length rejected");
  params["mats_sizes"] = build_int1d_struct({-1, 2});
  reject(params, "CTR negative matrix dimension rejected");
  params["mats_sizes"] = build_int1d_struct({1, 2, 2, 3});
  reject(params, "CTR accumulated matrix size exceeds capacity rejected");
  params["mats_sizes"] = build_int1d_struct({std::numeric_limits<int>::max(), std::numeric_limits<int>::max()});
  reject(params, "CTR oversized matrix product rejected before from_blob");
  params["mats_sizes"] = build_int1d_struct({1, 2});
  reject(params, "CTR unused matrix payload rejected");
  params = valid;
  params.erase("mats_sizes");
  reject(params, "CTR missing matrix metadata rejected");
}

static void test_ctr_inputs_and_gradients() {
  auto params = build_ctr_params();
  std::vector<torch::jit::IValue> inputs;
  std::vector<CtrUnsafeBuffer> buffers;
  ctr_add_parameters_v3(&inputs, &buffers, params);
  const std::vector<std::string> keys = {"batch_size", "training", "index", "feats", "values", "targets", "bias", "weights", "embedding", "mats", "fields", "dense_inputs"};
  CHECK(inputs.size() == keys.size() && buffers.size() == keys.size(), "CTR input count and buffers align");
  if (inputs.size() != keys.size() || buffers.size() != keys.size()) return;
  for (size_t i = 0; i < keys.size(); ++i) CHECK(buffers[i].key == keys[i], "CTR positional key " + keys[i]);
  CHECK(inputs[0].toInt() == 2 && inputs[1].toInt() == 1, "CTR training scalars");
  check_tensor(inputs[2].toTensor(), {2}, torch::kLong, false, ref_int64({0, 1}, {2}), "CTR index");
  check_tensor(inputs[8].toTensor(), {2, 2}, torch::kFloat, true, ref_float({1, 2, 3, 4}, {2, 2}), "CTR embedding");
  auto matrices = inputs[9].toTensorList();
  CHECK(matrices.size() == 2 && buffers[9].slices.size() == 2, "CTR matrix slices recorded");
  if (matrices.size() != 2 || buffers[9].slices.size() != 2) return;
  CHECK(buffers[9].slices[1].first == 2 && buffers[9].slices[1].second == 4, "CTR second matrix true offset and capacity");
  check_tensor(matrices.get(0), {1, 2}, torch::kFloat, true, ref_float({11, 12}, {1, 2}), "CTR matrix[0]");
  check_tensor(matrices.get(1), {2, 2}, torch::kFloat, true, ref_float({21, 22, 23, 24}, {2, 2}), "CTR matrix[1]");
  auto loss = inputs[6].toTensor().sum() + inputs[7].toTensor().sum() +
              inputs[8].toTensor().sum() + matrices.get(1).sum();
  CHECK(loss.item<float>() == 106.0f, "CTR parsed tensors execute correct scalar loss");
  loss.backward();
  CHECK(!matrices.get(0).grad().defined(), "CTR first unused matrix has undefined gradient");
  ctr_set_grads_v3(inputs, buffers);
  auto* matrix_data = reinterpret_cast<float*>(reinterpret_cast<long*>(params["mats"])[0]);
  CHECK(matrix_data[0] == 11 && matrix_data[1] == 12, "CTR undefined gradient retains original slice");
  CHECK(matrix_data[2] == 1 && matrix_data[5] == 1, "CTR later matrix gradients use recorded offset");
  CHECK(values_equal(inputs[8].toTensor(), ref_float({1, 1, 1, 1}, {2, 2})), "CTR embedding gradients written back");
  matrices.get(1).mutable_grad() = ref_float({1, 2, 3, 4}, {2, 2}).t();
  ctr_set_grads_v3(inputs, buffers);
  CHECK(matrix_data[2] == 1 && matrix_data[3] == 3 && matrix_data[4] == 2 && matrix_data[5] == 4, "CTR noncontiguous gradient writes correct slice");
  matrices.get(1).mutable_grad() = torch::ones({5}, TORCH_OPTION_FLOAT);
  check_invalid([&] { ctr_set_grads_v3(inputs, buffers); }, "CTR oversized matrix gradient rejected");
  matrices.get(1).mutable_grad() = torch::ones({2, 2}, torch::TensorOptions().dtype(torch::kDouble));
  check_invalid([&] { ctr_set_grads_v3(inputs, buffers); }, "CTR nonfloat gradient rejected");
  matrices.get(1).mutable_grad() = torch::ones({2, 2}, TORCH_OPTION_FLOAT);
  inputs[6].toTensor().mutable_grad() = torch::ones({2}, TORCH_OPTION_FLOAT);
  check_invalid([&] { ctr_set_grads_v3(inputs, buffers); }, "CTR oversized single gradient rejected");
  buffers.pop_back();
  check_invalid([&] { ctr_set_grads_v3(inputs, buffers); }, "CTR misaligned writeback metadata rejected");
  params = build_ctr_params();
  params["batch_size"] = build_int_scalar(0);
  long empty[2] = {0, 0};
  for (const auto& key : {"index", "feats", "values", "targets", "embedding", "mats"}) {
    params[key] = reinterpret_cast<long>(empty);
  }
  params["mats_sizes"] = build_int1d_struct({0, 2});
  inputs.clear();
  buffers.clear();
  ctr_add_parameters_v3(&inputs, &buffers, params);
  CHECK(inputs[8].toTensor().numel() == 0 && inputs[9].toTensorList().get(0).numel() == 0,
        "CTR zero-length null embedding and matrix payloads accepted");
  ctr_set_grads_v3(inputs, buffers);
}

static void test_graph_model_keys() {
  std::map<std::string, long> params;
  params["feature_dim"] = build_int_scalar(2);
  params["edge_dim"] = build_int_scalar(3);
  params["user_feature_dim"] = build_int_scalar(2);
  params["item_feature_dim"] = build_int_scalar(2);
  params["hidden_dim"] = build_int_scalar(2);
  params["context_dim"] = build_int_scalar(2);
  params["negative_num"] = build_int_scalar(2);
  params["batch_size"] = build_int_scalar(2);
  params["edge_type_num"] = build_int_scalar(2);
  params["src_type"] = build_int_scalar(1);
  const std::vector<std::string> features = {"x", "pos_x", "neg_x", "u", "pos_u", "neg_u", "i", "pos_i", "neg_i", "embedding", "context_x"};
  const std::vector<std::string> edges = {"labeled_edge_index", "edge_index", "diff_edge_index", "first_edge_index", "second_edge_index", "u_edge_index", "first_u_edge_index", "second_u_edge_index", "i_edge_index", "first_i_edge_index", "second_i_edge_index"};
  const std::vector<std::string> long_types = {"first_edge_type", "second_edge_type", "srcs"};
  const std::vector<std::string> int_types = {"edge_type", "first_u_edge_type", "first_i_edge_type", "second_u_edge_type", "first_u_edge_i_type", "second_u_edge_i_type", "batch_ids", "field_ids", "u_batch_ids", "i_batch_ids"};
  const std::vector<float> f = {1, 2, 3, 4};
  const std::vector<int64_t> e = {0, 1, 1, 0};
  for (const auto& key : features) params[key] = build_float1d_struct(f);
  for (const auto& key : edges) params[key] = build_long1d_struct(e);
  for (const auto& key : long_types) params[key] = build_long1d_struct({0, 1});
  for (const auto& key : int_types) params[key] = build_int1d_struct({0, 1});
  for (const auto& key : {"edge_weight", "first_edge_weight", "second_edge_weight"}) params[key] = build_float1d_struct({1, 2});
  for (const auto& key : {"edge_feature", "first_edge_feature", "second_edge_feature"}) params[key] = build_float1d_struct({1, 2, 3, 4, 5, 6});
  params["negatives"] = build_long1d_struct({0, 1, 1, 0});
  params["neighbor_num"] = build_int1d_struct({1, 2});
  params["neighbors"] = build_long2d_struct({{0, 1}, {0, 1, 1, 0}});
  params["neighbors_type"] = build_long1d_struct({0, 1, 1, 0});
  params["neighbors_flag"] = build_long1d_struct({1, 1});
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  gcn_add_parameters_v3(&inputs, &ptrs, params, false);
  CHECK(inputs.size() == ptrs.size(), "all graph keys align with pointers");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& key = ptrs[i].first;
    if (std::find(features.begin(), features.end(), key) != features.end()) {
      check_tensor(inputs[i].toTensor(), {2, 2}, torch::kFloat, key == "context_x", ref_float(f, {2, 2}), key);
    } else if (std::find(edges.begin(), edges.end(), key) != edges.end()) {
      check_tensor(inputs[i].toTensor(), {2, 2}, torch::kLong, false, ref_int64(e, {2, 2}), key);
    } else if (std::find(long_types.begin(), long_types.end(), key) != long_types.end()) {
      check_tensor(inputs[i].toTensor(), {2}, torch::kLong, false, ref_int64({0, 1}, {2}), key);
    } else if (std::find(int_types.begin(), int_types.end(), key) != int_types.end()) {
      check_tensor(inputs[i].toTensor(), {1, 2}, torch::kInt32, false, ref_int32({0, 1}, {1, 2}), key);
    } else if (key.find("edge_feature") != std::string::npos) {
      check_tensor(inputs[i].toTensor(), {2, 3}, torch::kFloat, false, ref_float({1, 2, 3, 4, 5, 6}, {2, 3}), key);
    } else if (key.find("edge_weight") != std::string::npos) {
      check_tensor(inputs[i].toTensor(), {1, 2}, torch::kFloat, false, ref_float({1, 2}, {1, 2}), key);
    } else if (key == "neighbors") {
      CHECK(inputs[i].toTensorList().size() == 2, "GATNE neighbor tensor count");
      check_tensor(inputs[i].toTensorList().get(0), {2, 1}, torch::kLong, false, ref_int64({0, 1}, {2, 1}), key);
      check_tensor(inputs[i].toTensorList().get(1), {2, 2}, torch::kLong, false, ref_int64(e, {2, 2}), key);
    } else if (key == "neighbors_flag") {
      check_tensor(inputs[i].toTensor(), {2}, torch::kLong, false, ref_int64({1, 1}, {2}), key);
    } else if (key == "negatives" || key == "neighbors_type") {
      check_tensor(inputs[i].toTensor(), {2, 2}, torch::kLong, false, ref_int64(e, {2, 2}), key);
    } else if (key == "src_type") {
      CHECK(inputs[i].toInt() == 1, "GATNE source type scalar");
    } else {
      CHECK(false, "unverified graph key " + key);
    }
  }
  for (const auto& key : features) {
    CHECK(std::count_if(ptrs.begin(), ptrs.end(), [&](const auto& p) { return p.first == key; }) == 1, "feature parsed once: " + key);
  }
}

static void test_invalid_shapes() {
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  std::map<std::string, long> params;
  check_invalid([&] { get_key_to_param(0, params); }, "null parameter table rejected");
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, TORCH_OPTION_FLOAT, "missing"); }, "missing payload rejected");
  params["x"] = build_float1d_struct({1, 2, 3});
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, {1, 2}, TORCH_OPTION_FLOAT, "x"); }, "short reshape rejected");
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, {2, 2}, TORCH_OPTION_FLOAT, "x"); }, "oversized reshape rejected");
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, {-1, 3}, TORCH_OPTION_FLOAT, "x"); }, "negative dimension rejected");
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, {std::numeric_limits<int64_t>::max(), 2}, TORCH_OPTION_FLOAT, "x"); }, "overflowing reshape rejected");
  params["edge_index"] = build_long1d_struct({0, 1, 2});
  check_invalid([&] { gcn_add_parameters_v3(&inputs, &ptrs, params, false); }, "odd edge index length rejected");
  params.clear();
  params["feats"] = build_float2d_struct({{1, 2, 3}});
  params["feature_dims"] = build_dim_struct({2});
  params["embedding_dims"] = build_dim_struct({2});
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, false, "feats", "feature_dims", "embedding_dims"); }, "fractional feature row rejected");
  params["embedding_dims"] = build_dim_struct({2, 2});
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, true, "feats", "feature_dims", "embedding_dims"); }, "unequal feature dimension arrays rejected");
  params.clear();
  params["neighbors"] = build_long2d_struct({{0, 1, 2}});
  params["neighbor_num"] = build_int1d_struct({2});
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, TORCH_OPTION_INT64, "neighbors", "neighbor_num", 2); }, "short neighbor payload rejected");
  params["neighbor_num"] = build_int1d_struct({2, 2});
  check_invalid([&] { parse_unsafe_param(&inputs, &ptrs, params, TORCH_OPTION_INT64, "neighbors", "neighbor_num", 2); }, "neighbor row metadata mismatch rejected");
  params["empty"] = build_float1d_struct({});
  reinterpret_cast<long*>(params["empty"])[0] = 0;
  parse_unsafe_param(&inputs, &ptrs, params, {0, 2}, TORCH_OPTION_FLOAT_GRAD, "empty");
  check_tensor(inputs.back().toTensor(), {0, 2}, torch::kFloat, true, at::Tensor(), "null empty payload");
}

static void test_gradient_writeback() {
  std::map<std::string, long> params;
  params["x"] = build_float1d_struct({1, 2, 3, 4});
  params["feats"] = build_float2d_struct({{1, 2, 3, 4}, {}});
  params["feature_dims"] = build_dim_struct({2, 2});
  params["embedding_dims"] = build_dim_struct({2, 2});
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  parse_unsafe_param(&inputs, &ptrs, params, {2, 2}, TORCH_OPTION_FLOAT_GRAD, "x");
  parse_unsafe_param(&inputs, &ptrs, params, true, "feats", "feature_dims", "embedding_dims");
  inputs[0].toTensor().mutable_grad() = ref_float({10, 20, 30, 40}, {2, 2}).t();
  inputs[1].toTensorList().get(0).mutable_grad() = ref_float({5, 6, 7, 8}, {2, 2}).t();
  inputs[1].toTensorList().get(1).mutable_grad() = torch::empty({0, 2}, TORCH_OPTION_FLOAT);
  set_grads_v3(inputs, ptrs, params);
  CHECK(values_equal(inputs[0].toTensor(), ref_float({10, 30, 20, 40}, {2, 2})), "noncontiguous single gradient writeback");
  CHECK(values_equal(inputs[1].toTensorList().get(0), ref_float({5, 7, 6, 8}, {2, 2})), "noncontiguous tensor-list gradient writeback");
  reinterpret_cast<long*>(params["x"])[1] = 3;
  check_invalid([&] { set_grads_v3(inputs, ptrs, params); }, "Release gradient length mismatch rejected");
  reinterpret_cast<long*>(params["x"])[1] = 4;
  auto* lengths = reinterpret_cast<int*>(reinterpret_cast<long*>(params["feats"])[1]);
  lengths[0] = 3;
  check_invalid([&] { set_grads_v3(inputs, ptrs, params); }, "Release gradient list length mismatch rejected");
}

#ifdef LIBTORCH_VERSION_LATEST
static void test_gcn_method_schemas() {
  std::map<std::string, long> params;
  params["x"] = build_float1d_struct({1, 2, 3, 4});
  params["feature_dim"] = build_int_scalar(2);
  params["first_edge_index"] = build_long1d_struct({0, 1, 1, 0});
  params["second_edge_index"] = build_long1d_struct({1, 0, 0, 1});
  params["batch_size"] = build_int_scalar(1);
  torch::jit::Module old("OldGCN");
  old.define("def forward_(self, x: Tensor, edge_index: Tensor, batch_size: int = -1) -> Tensor:\n    return x[:batch_size]\ndef embedding_(self, x: Tensor, edge_index: Tensor) -> Tensor:\n    return x\n");
  torch::jit::Module newer("GCN2");
  newer.define("def forward_(self, x: Tensor, first_edge_index: Tensor, second_edge_index: Tensor) -> Tensor:\n    return x\n");
  for (const std::string& method : {std::string("forward_"), std::string("embedding_")}) {
    std::vector<torch::jit::IValue> inputs;
    std::vector<std::pair<std::string, void*>> ptrs;
    gcn_add_parameters_v3(&inputs, &ptrs, params, false);
    gcn_align_parameters_v3(old.get_method(method).function().getSchema(), &inputs, &ptrs, params);
    CHECK(inputs.size() == (method == "forward_" ? 3 : 2), "old GCN method-specific argument count");
    CHECK(inputs.size() == ptrs.size(), "old GCN aligned pointers");
    CHECK(ptrs[1].first == "first_edge_index", "old GCN first edge alias retained for ownership");
    if (method == "forward_") CHECK(inputs[2].isInt() && inputs[2].toInt() == 1, "old GCN batch_size remains integer");
    auto result = old.get_method(method)(inputs).toTensor();
    CHECK(result.size(0) == (method == "forward_" ? 1 : 2), "old GCN numeric batch semantics");
  }
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  gcn_add_parameters_v3(&inputs, &ptrs, params, false);
  gcn_align_parameters_v3(newer.get_method("forward_").function().getSchema(), &inputs, &ptrs, params);
  CHECK(inputs.size() == 3 && inputs[2].isTensor(), "GCN2 preserves second tensor argument");
  CHECK(ptrs[2].first == "second_edge_index", "GCN2 edge ownership preserved");
}
#endif

int main() {
  torch::manual_seed(0);

  test_feats_sparse();
  test_feats_dense();
  test_int2d_edge();
  test_int2d_batch_truncation();
  test_int2d_edge_types();
  test_2d_null_rows();
  test_gradient_list_metadata();
  test_1d_explicit_sizes();
  test_1d_default_shape();
  test_gcn_add_parameters_v3_interface();
  test_gcn_v3_edge_len_routing();
  test_neighbors_overload();
  test_gcn_v3_neighbors_routing();
  test_graph_model_keys();
  test_invalid_shapes();
  test_gradient_writeback();
  test_ctr_invalid_shapes();
  test_ctr_inputs_and_gradients();
#ifdef LIBTORCH_VERSION_LATEST
  test_gcn_method_schemas();
#endif

  std::cout << "\n[test_parse_unsafe_param] checks=" << g_checks
            << " failures=" << g_failures << std::endl;
  if (g_failures == 0) {
    std::cout << "ALL PASSED" << std::endl;
    return 0;
  }
  std::cerr << "SOME CHECKS FAILED" << std::endl;
  return 1;
}
