// ============================================================================
// test_v2v3_equivalence.cc
//
// PLAN B: TRUE V2 == V3 SAME-PROCESS EQUIVALENCE TEST.
//
// Unlike test_parse_unsafe_param.cc (which compares the V3 parser against
// hand-built reference tensors), this test drives BOTH real code paths in the
// same process from ONE source-of-truth dataset and asserts the produced input
// tensors are bit-identical:
//
//   * V2 path: starts an in-process JVM (JNI Invocation API), builds a real
//     java.util.HashMap<String,Object> holding float[][] / int[][] / Integer
//     (exactly the jobject layout `makeFeatureParamsV2` produces), and calls
//     the REAL `gcn_add_parameters(env, ..., jparams, sparse, isV2=true)`
//     (angel_torch.cc) -> add_input_v2 / add_input (utils.cc).
//
//   * V3 path: builds the equivalent off-heap raw memory (the layout
//     GNNUnsafeParams/TwoDim*Array export) and calls the REAL
//     `gcn_add_parameters_v3(...)` (angel_torch_v2.cc) -> parse_unsafe_param.
//
// Both consume the SAME logical values (feats/edge_indexs/edge_types), so any
// difference in the resulting tensors is a genuine V2<->V3 packing/consumption
// divergence. This is the only setup that legitimately proves "V2 == V3".
//
// SCOPE NOTE: the comparison uses production-consistent data where each 2-D
// int param has row_count == edge_len == batch_size. V2's int-2d add_input
// loops exactly [0, batch_size) while V3 loops min(batch_size, array_num); the
// two agree only in that regime (which is what production feeds). Feeding
// row_count != batch_size would expose that as a divergence by design.
//
// Build (requires libtorch AND a JDK/libjvm):
//   cd cpp && cmake -DBUILD_TESTS=ON -DTORCH_HOME=/path/to/libtorch -B out
//   cmake --build out --target test_v2v3_equivalence
//   # libjvm + MKL must be discoverable at runtime:
//   export LD_LIBRARY_PATH=$TORCH_HOME/lib:$JAVA_HOME/jre/lib/amd64/server:$LD_LIBRARY_PATH
//   ./out/test_v2v3_equivalence      # exit code 0 => V2 == V3
// ============================================================================

#include <angel/pytorch/parse_unsafe_param.h>  // get_key_to_param, gcn_add_parameters_v3 deps
#include <angel/pytorch/angel_torch.h>
#include <angel/pytorch/utils.h>               // get_device()
#include <angel/map.h>                         // jni_map_new / jni_map_set
#include <angel/commons.h>

#include <torch/torch.h>
#include <jni.h>

#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace angel;

// Real production functions (not declared in headers). Resolved from
// torch_angel at link time.
void gcn_add_parameters(JNIEnv* env,
                        std::vector<torch::jit::IValue>* inputs,
                        std::vector<std::pair<std::string, void*>>* ptrs,
                        jobject jparams, jboolean sparse, bool isV2);
void gcn_add_parameters_v3(std::vector<torch::jit::IValue>* inputs,
                           std::vector<std::pair<std::string, void*>>* ptrs,
                           std::map<std::string, long>& param_name_to_address,
                           bool sparse);

extern "C" {
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_forwardV3
    (JNIEnv*, jclass, jlong, jlong, jboolean);
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_backwardV3
    (JNIEnv*, jclass, jlong, jlong);
}

// ---------------------------------------------------------------------------
// Tiny assertion framework.
// ---------------------------------------------------------------------------
static int g_checks = 0;
static int g_failures = 0;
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
// Source-of-truth dataset. Both the V2 jobject and V3 off-heap builders derive
// from these, guaranteeing identical logical inputs.
// ---------------------------------------------------------------------------
template <typename F>
static void expect_java_argument_exception(JNIEnv* env, F call, const std::string& tag) {
  call();
  jthrowable error = env->ExceptionOccurred();
  CHECK(error != nullptr, tag + " raises Java exception");
  env->ExceptionClear();
  jclass argument_error = env->FindClass("java/lang/IllegalArgumentException");
  CHECK(argument_error != nullptr && error != nullptr &&
        env->IsInstanceOf(error, argument_error), tag + " exception type");
  if (argument_error != nullptr) env->DeleteLocalRef(argument_error);
  if (error != nullptr) env->DeleteLocalRef(error);
}

static void test_ctr_jni_boundaries(JNIEnv* env) {
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_forwardV3(env, nullptr, 0, 1, JNI_FALSE) == nullptr,
          "CTR forward null model returns sentinel");
  }, "CTR forward null model");
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_forwardV3(env, nullptr, 1, 0, JNI_FALSE) == nullptr,
          "CTR forward null table returns sentinel");
  }, "CTR forward null table");
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_backwardV3(env, nullptr, 0, 1) == 0,
          "CTR backward null model returns sentinel");
  }, "CTR backward null model");
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_backwardV3(env, nullptr, 1, 0) == 0,
          "CTR backward null table returns sentinel");
  }, "CTR backward null table");
  expect_java_argument_exception(env, [&] {
    Java_com_tencent_angel_pytorch_Torch_train(env, nullptr, 0);
  }, "Torch train null model");
  expect_java_argument_exception(env, [&] {
    Java_com_tencent_angel_pytorch_Torch_eval(env, nullptr, 0);
  }, "Torch eval null model");
  jclass state_error = env->FindClass("java/lang/IllegalStateException");
  CHECK(state_error != nullptr, "CTR pending exception class available");
  if (state_error == nullptr) { env->ExceptionClear(); return; }
  env->ThrowNew(state_error, "existing Java failure");
  jthrowable pending = env->ExceptionOccurred();
  CHECK(Java_com_tencent_angel_pytorch_Torch_backwardV3(env, nullptr, 0, 0) == 0,
        "CTR existing Java exception returns sentinel");
  jthrowable actual = env->ExceptionOccurred();
  env->ExceptionClear();
  CHECK(pending != nullptr && actual != nullptr && env->IsSameObject(pending, actual),
        "CTR preserves existing Java exception");
  if (pending != nullptr) env->DeleteLocalRef(pending);
  if (actual != nullptr) env->DeleteLocalRef(actual);
  env->DeleteLocalRef(state_error);
}

struct Dataset {
  // feats: one float row per feature slot; feats_len[i] is the LOGICAL length
  // (drives reshape); feature_dims / embedding_dims per slot.
  std::vector<std::vector<float>> feats;
  std::vector<int> feats_len;
  std::vector<int> feature_dims;
  std::vector<int> embedding_dims;
  // edge_indexs / edge_types: one int row per slot.
  std::vector<std::vector<int>> edge_indexs;
  std::vector<std::vector<int>> edge_types;
  int edge_len;  // == edge_indexs.size() == edge_types.size() (production-consistent)
  // neighbors block (GATNE-style): neighbors is an int64 2-d payload; each row i
  // holds batch_size*neighbor_num[i] int64 values -> tensor {batch_size,
  // neighbor_num[i]}. neighbor_num length == edge_type_num == neighbors rows.
  int batch_size;
  int edge_type_num;
  std::vector<int> neighbor_num;
  std::vector<std::vector<int64_t>> neighbors;
  std::vector<std::vector<int>> batch_ids;
  std::vector<std::vector<int>> field_ids;
};

static Dataset make_dataset() {
  Dataset d;
  d.feats = {{1, 2, 3, 4}, {}, {5, 6, 7, 8, 9, 10}};
  d.feats_len = {4, 0, 6};
  d.feature_dims = {2, 2, 0};
  d.embedding_dims = {2, 2, 2};
  d.edge_indexs = {{100, 101, 102, 103}, {104, 105}};
  d.edge_types = {{9, 8, 7, 6, 5, 4}, {1, 2, 3}};
  d.edge_len = 2;
  // neighbors: batch_size=2, neighbor_num={3,2} => rows of 6 and 4 int64.
  d.batch_size = 2;
  d.edge_type_num = 2;
  d.neighbor_num = {3, 2};
  d.neighbors = {{10, 11, 12, 13, 14, 15}, {20, 21, 22, 23}};
  d.batch_ids = {{0, 1}, {}, {0, 1, 1}};
  d.field_ids = {{0, 0}, {}, {0, 0, 1}};
  return d;
}

// ---------------------------------------------------------------------------
// V3 off-heap builders (mirror GNNUnsafeParams/TwoDim*Array exports). Memory is
// intentionally leaked; it must outlive the zero-copy tensors.
// ---------------------------------------------------------------------------
static long v3_float2d(const std::vector<std::vector<float>>& rows,
                       const std::vector<int>& lens) {
  int n = static_cast<int>(rows.size());
  long* addrs = new long[n];
  int* rlens = new int[n];
  for (int i = 0; i < n; i++) {
    int len = lens[i];
    float* buf = new float[len > 0 ? len : 1];
    for (int j = 0; j < len; j++) buf[j] = rows[i][j];
    addrs[i] = reinterpret_cast<long>(buf);
    rlens[i] = len;
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(addrs);
  st[1] = reinterpret_cast<long>(rlens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

static long v3_int2d(const std::vector<std::vector<int>>& rows) {
  int n = static_cast<int>(rows.size());
  long* addrs = new long[n];
  int* rlens = new int[n];
  for (int i = 0; i < n; i++) {
    int len = static_cast<int>(rows[i].size());
    int* buf = new int[len > 0 ? len : 1];
    for (int j = 0; j < len; j++) buf[j] = rows[i][j];
    addrs[i] = reinterpret_cast<long>(buf);
    rlens[i] = len;
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(addrs);
  st[1] = reinterpret_cast<long>(rlens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// int64 2-d payload (mirrors TwoDimLongArray). Only [0]=rowAddrs is consumed by
// the neighbors overload, but [1]/[2] are filled for layout fidelity.
static long v3_long2d(const std::vector<std::vector<int64_t>>& rows) {
  int n = static_cast<int>(rows.size());
  long* addrs = new long[n];
  int* rlens = new int[n];
  for (int i = 0; i < n; i++) {
    int len = static_cast<int>(rows[i].size());
    int64_t* buf = new int64_t[len > 0 ? len : 1];
    for (int j = 0; j < len; j++) buf[j] = rows[i][j];
    addrs[i] = reinterpret_cast<long>(buf);
    rlens[i] = len;
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(addrs);
  st[1] = reinterpret_cast<long>(rlens);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

static long v3_dim(const std::vector<int>& dims) {
  int n = static_cast<int>(dims.size());
  int* d = new int[n];
  for (int i = 0; i < n; i++) d[i] = dims[i];
  long* st = new long[2];
  st[0] = reinterpret_cast<long>(d);
  st[1] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

static long v3_scalar(int v) {
  int* p = new int[1];
  p[0] = v;
  return reinterpret_cast<long>(p);
}

static long v3_param_table(const std::vector<std::pair<std::string, long>>& es) {
  int n = static_cast<int>(es.size());
  long* pa = new long[n];
  long* na = new long[n];
  for (int i = 0; i < n; i++) {
    pa[i] = es[i].second;
    char* nm = new char[es[i].first.size() + 1];
    std::strcpy(nm, es[i].first.c_str());
    na[i] = reinterpret_cast<long>(nm);
  }
  long* st = new long[3];
  st[0] = reinterpret_cast<long>(pa);
  st[1] = reinterpret_cast<long>(na);
  st[2] = static_cast<long>(n);
  return reinterpret_cast<long>(st);
}

// ---------------------------------------------------------------------------
// V2 jobject builders (real Java arrays via JNI).
// ---------------------------------------------------------------------------
static jintArray j_int_array(JNIEnv* env, const std::vector<int>& v) {
  jintArray a = env->NewIntArray(static_cast<jsize>(v.size()));
  if (!v.empty()) env->SetIntArrayRegion(a, 0, static_cast<jsize>(v.size()), v.data());
  return a;
}

static jfloatArray j_float_array(JNIEnv* env, const std::vector<float>& v) {
  jfloatArray a = env->NewFloatArray(static_cast<jsize>(v.size()));
  if (!v.empty()) env->SetFloatArrayRegion(a, 0, static_cast<jsize>(v.size()), v.data());
  return a;
}

static jlongArray j_long_array(JNIEnv* env, const std::vector<int64_t>& v) {
  jlongArray a = env->NewLongArray(static_cast<jsize>(v.size()));
  if (!v.empty())
    env->SetLongArrayRegion(a, 0, static_cast<jsize>(v.size()),
                            reinterpret_cast<const jlong*>(v.data()));
  return a;
}

static jobjectArray j_long2d(JNIEnv* env, const std::vector<std::vector<int64_t>>& rows) {
  jclass longArrCls = env->FindClass("[J");
  jobjectArray arr = env->NewObjectArray(static_cast<jsize>(rows.size()), longArrCls, nullptr);
  for (size_t i = 0; i < rows.size(); i++)
    env->SetObjectArrayElement(arr, static_cast<jsize>(i), j_long_array(env, rows[i]));
  return arr;
}

static jobjectArray j_float2d(JNIEnv* env, const std::vector<std::vector<float>>& rows) {
  jclass floatArrCls = env->FindClass("[F");
  jobjectArray arr = env->NewObjectArray(static_cast<jsize>(rows.size()), floatArrCls, nullptr);
  for (size_t i = 0; i < rows.size(); i++)
    env->SetObjectArrayElement(arr, static_cast<jsize>(i), j_float_array(env, rows[i]));
  return arr;
}

static jobjectArray j_int2d(JNIEnv* env, const std::vector<std::vector<int>>& rows) {
  jclass intArrCls = env->FindClass("[I");
  jobjectArray arr = env->NewObjectArray(static_cast<jsize>(rows.size()), intArrCls, nullptr);
  for (size_t i = 0; i < rows.size(); i++)
    env->SetObjectArrayElement(arr, static_cast<jsize>(i), j_int_array(env, rows[i]));
  return arr;
}

static jobject build_v2_map(JNIEnv* env, const Dataset& d) {
  jobject m = jni_map_new(env);
  jni_map_set(env, m, std::string("feats"), (jobject)j_float2d(env, d.feats));
  jni_map_set(env, m, std::string("feats_len"), (jobject)j_int_array(env, d.feats_len));
  jni_map_set(env, m, std::string("feature_dims"), (jobject)j_int_array(env, d.feature_dims));
  jni_map_set(env, m, std::string("embedding_dims"), (jobject)j_int_array(env, d.embedding_dims));
  jni_map_set(env, m, std::string("edge_indexs"), (jobject)j_int2d(env, d.edge_indexs));
  jni_map_set(env, m, std::string("edge_len"), d.edge_len);  // (String,int) -> Integer
  jni_map_set(env, m, std::string("edge_types"), (jobject)j_int2d(env, d.edge_types));
  // neighbors block: gcn_add_parameters uses add_input(TORCH_OPTION_INT64,
  // "neighbors", "neighbor_num", batch_size). This block is NOT gated by isV2,
  // so it is identical between gcnBackward and gcnBackwardV2 -> proving V2==V3
  // here also proves gcnBackward==V3 for neighbors.
  jni_map_set(env, m, std::string("batch_size"), d.batch_size);
  jni_map_set(env, m, std::string("edge_type_num"), d.edge_type_num);
  jni_map_set(env, m, std::string("neighbor_num"), (jobject)j_int_array(env, d.neighbor_num));
  jni_map_set(env, m, std::string("neighbors"), (jobject)j_long2d(env, d.neighbors));
  jni_map_set(env, m, std::string("batchIds"), (jobject)j_int2d(env, d.batch_ids));
  jni_map_set(env, m, std::string("fieldIds"), (jobject)j_int2d(env, d.field_ids));
  return m;
}

static long build_v3_map(const Dataset& d, std::map<std::string, long>& out) {
  std::vector<std::pair<std::string, long>> es;
  es.emplace_back("feats", v3_float2d(d.feats, d.feats_len));
  es.emplace_back("feature_dims", v3_dim(d.feature_dims));
  es.emplace_back("embedding_dims", v3_dim(d.embedding_dims));
  es.emplace_back("edge_indexs", v3_int2d(d.edge_indexs));
  es.emplace_back("edge_len", v3_scalar(d.edge_len));
  es.emplace_back("edge_types", v3_int2d(d.edge_types));
  es.emplace_back("batch_size", v3_scalar(d.batch_size));
  es.emplace_back("edge_type_num", v3_scalar(d.edge_type_num));
  es.emplace_back("neighbor_num", v3_dim(d.neighbor_num));
  es.emplace_back("neighbors", v3_long2d(d.neighbors));
  es.emplace_back("batchIds", v3_int2d(d.batch_ids));
  es.emplace_back("fieldIds", v3_int2d(d.field_ids));
  long addr = v3_param_table(es);
  get_key_to_param(addr, out);
  return addr;
}

static void test_gatne_jni_boundaries(JNIEnv* env, const Dataset& d) {
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_gatneBackward(env, nullptr, 0, nullptr, JNI_TRUE) == 0,
          "GATNE null model returns sentinel");
  }, "GATNE null model");
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_gatneBackward(env, nullptr, 1, nullptr, JNI_TRUE) == 0,
          "GATNE null map returns sentinel");
  }, "GATNE null map");
  jobject params = build_v2_map(env, d);
  jni_map_set(env, params, std::string("srcs"), (jobject)j_long_array(env, {0, 1}));
  jni_map_set(env, params, std::string("dsts"), (jobject)j_long_array(env, {0, 1}));
  jni_map_set(env, params, std::string("first_edge_type"), (jobject)j_long_array(env, {0, 1}));
  jni_map_set(env, params, std::string("context_x"), (jobject)j_float_array(env, {1, 2, 3, 4}));
  jni_map_set(env, params, std::string("negatives"), (jobject)j_long_array(env, {1, 0}));
  jni_map_set(env, params, std::string("weights"), (jobject)j_float_array(env, {}));
  jni_map_set(env, params, std::string("src_type"), 0);
  jni_map_set(env, params, std::string("context_dim"), 2);
  jni_map_set(env, params, std::string("negative_num"), 1);
  jni_map_set(env, params, std::string("batchIds_size"), 3);
  auto bad_heap = [&](const std::string& key, jobject value) {
    jobject saved = jni_map_get(env, params, key);
    jni_map_set(env, params, key, value);
    expect_java_argument_exception(env, [&] {
      CHECK(Java_com_tencent_angel_pytorch_Torch_gatneBackward(env, nullptr, 1, params, JNI_TRUE) == 0,
            "GATNE invalid " + key + " returns sentinel");
    }, "GATNE invalid " + key);
    jni_map_set(env, params, key, saved);
    if (saved != nullptr) env->DeleteLocalRef(saved);
  };
  bad_heap("batchIds", (jobject)j_float2d(env, d.feats));
  bad_heap("fieldIds", (jobject)j_int2d(env, {{0, 0}}));
  bad_heap("dsts", (jobject)j_float_array(env, {0, 1}));
  bad_heap("embedding_dims", (jobject)j_int_array(env, {2, 0, 2}));
  bad_heap("neighbors", (jobject)j_long2d(env, {{0}, {0}}));
  bad_heap("context_dim", (jobject)env->NewStringUTF("2"));
  jni_map_set(env, params, std::string("batchIds_size"), 2);
  expect_java_argument_exception(env, [&] {
    CHECK(Java_com_tencent_angel_pytorch_Torch_gatneBackward(env, nullptr, 1, params, JNI_TRUE) == 0,
          "GATNE mismatched size returns sentinel");
  }, "GATNE mismatched size");

  std::map<std::string, long> native;
  build_v3_map(d, native);
  auto bad_native = [&](const std::string& key, long value) {
    auto invalid = native;
    invalid[key] = value;
    std::vector<std::pair<std::string, long>> entries(invalid.begin(), invalid.end());
    long table = v3_param_table(entries);
    expect_java_argument_exception(env, [&] {
      CHECK(Java_com_tencent_angel_pytorch_Torch_gcnBackwardV3(env, nullptr, 1, table, JNI_TRUE) == 0,
            "GATNE native invalid " + key + " returns sentinel");
    }, "GATNE native invalid " + key);
  };
  bad_native("batchIds_size", v3_scalar(2));
  bad_native("batchIds_size", v3_scalar(-1));
  bad_native("fieldIds", v3_int2d({{0, 0}}));
  bad_native("feature_dims", v3_dim({2, 2}));
  bad_native("batchIds", 0);
  long invalid_rows = v3_int2d(d.batch_ids);
  auto* row_header = reinterpret_cast<long*>(invalid_rows);
  auto* row_addresses = reinterpret_cast<long*>(row_header[0]);
  auto* row_lengths = reinterpret_cast<int*>(row_header[1]);
  row_addresses[1] = 0;
  row_lengths[1] = 1;
  bad_native("batchIds", invalid_rows);
  row_lengths[1] = -1;
  bad_native("batchIds", invalid_rows);
  row_lengths[1] = 0;
  row_addresses[1] = -1;
  bad_native("batchIds", invalid_rows);

  jclass state_error = env->FindClass("java/lang/IllegalStateException");
  CHECK(state_error != nullptr, "GATNE pending exception class available");
  if (state_error != nullptr) {
    env->ThrowNew(state_error, "existing GATNE Java failure");
    jthrowable pending = env->ExceptionOccurred();
    CHECK(Java_com_tencent_angel_pytorch_Torch_gatneBackward(env, nullptr, 0, nullptr, JNI_TRUE) == 0,
          "GATNE existing exception returns sentinel");
    CHECK(Java_com_tencent_angel_pytorch_Torch_gcnBackwardV3(env, nullptr, 0, 0, JNI_TRUE) == 0,
          "GATNE native existing exception returns sentinel");
    jthrowable actual = env->ExceptionOccurred();
    env->ExceptionClear();
    CHECK(pending != nullptr && actual != nullptr && env->IsSameObject(pending, actual),
          "GATNE preserves existing Java exception");
    if (pending != nullptr) env->DeleteLocalRef(pending);
    if (actual != nullptr) env->DeleteLocalRef(actual);
    env->DeleteLocalRef(state_error);
  } else {
    env->ExceptionClear();
  }
}

// ---------------------------------------------------------------------------
// Tensor / IValue comparison.
// ---------------------------------------------------------------------------
static void compare_tensor(const at::Tensor& a, const at::Tensor& b,
                           const std::string& tag) {
  CHECK(a.sizes() == b.sizes(), tag + " sizes  v2=" +
        c10::str(a.sizes()) + " v3=" + c10::str(b.sizes()));
  CHECK(a.scalar_type() == b.scalar_type(), tag + " dtype");
  CHECK(a.requires_grad() == b.requires_grad(), tag + " requires_grad");
  auto ac = a.detach().to(torch::kCPU).contiguous();
  auto bc = b.detach().to(torch::kCPU).contiguous();
  if (ac.sizes() == bc.sizes() && ac.scalar_type() == bc.scalar_type())
    CHECK(torch::equal(ac, bc), tag + " values");
}

static void compare_ivalue(const torch::jit::IValue& a,
                           const torch::jit::IValue& b,
                           const std::string& tag) {
  if (a.isTensorList() && b.isTensorList()) {
    auto la = a.toTensorList();
    auto lb = b.toTensorList();
    CHECK(la.size() == lb.size(), tag + " list size  v2=" +
          std::to_string(la.size()) + " v3=" + std::to_string(lb.size()));
    size_t n = std::min(la.size(), lb.size());
    for (size_t i = 0; i < n; i++)
      compare_tensor(la.get(i), lb.get(i), tag + "[" + std::to_string(i) + "]");
  } else if (a.isTensor() && b.isTensor()) {
    compare_tensor(a.toTensor(), b.toTensor(), tag);
  } else if (a.isInt() && b.isInt()) {
    CHECK(a.toInt() == b.toInt(), tag + " int scalar");
  } else {
    CHECK(false, tag + " IValue kind mismatch (v2=" + a.tagKind() +
          " v3=" + b.tagKind() + ")");
  }
}

int main() {
  torch::manual_seed(0);

  // ---- start an in-process JVM (only core JDK classes are needed) ----
  JavaVM* jvm = nullptr;
  JNIEnv* env = nullptr;
  JavaVMInitArgs vm_args;
  vm_args.version = JNI_VERSION_1_8;
  vm_args.nOptions = 0;
  vm_args.options = nullptr;
  vm_args.ignoreUnrecognized = JNI_FALSE;
  jint rc = JNI_CreateJavaVM(&jvm, reinterpret_cast<void**>(&env), &vm_args);
  if (rc != JNI_OK || env == nullptr) {
    std::cerr << "[FATAL] JNI_CreateJavaVM failed rc=" << rc
              << " (ensure libjvm is on LD_LIBRARY_PATH)" << std::endl;
    return 2;
  }
  env->EnsureLocalCapacity(512);
  test_ctr_jni_boundaries(env);

  const Dataset d = make_dataset();
  test_gatne_jni_boundaries(env, d);

  // ---- V2: real gcn_add_parameters over a real jobject HashMap ----
  jobject jparams = build_v2_map(env, d);
  std::vector<torch::jit::IValue> v2_inputs;
  std::vector<std::pair<std::string, void*>> v2_ptrs;
  gcn_add_parameters(env, &v2_inputs, &v2_ptrs, jparams, /*sparse=*/JNI_TRUE, /*isV2=*/true);

  // ---- V3: real gcn_add_parameters_v3 over off-heap raw memory ----
  std::map<std::string, long> v3map;
  build_v3_map(d, v3map);
  for (const std::string& key : {std::string("feats"), std::string("batchIds"), std::string("fieldIds")}) {
    auto* header = reinterpret_cast<long*>(v3map[key]);
    auto* lengths = reinterpret_cast<int*>(header[1]);
    CHECK(lengths[1] == 0, key + " middle native row has zero logical length");
    reinterpret_cast<long*>(header[0])[1] = 0;
  }
  std::vector<torch::jit::IValue> v3_inputs;
  std::vector<std::pair<std::string, void*>> v3_ptrs;
  gcn_add_parameters_v3(&v3_inputs, &v3_ptrs, v3map, /*sparse=*/true);

  // ---- compare ----
  CHECK(v2_inputs.size() == v3_inputs.size(),
        "input count  v2=" + std::to_string(v2_inputs.size()) +
        " v3=" + std::to_string(v3_inputs.size()));
  CHECK(v2_ptrs.size() == v3_ptrs.size(), "ptr count");

  size_t n = std::min(v2_inputs.size(), v3_inputs.size());
  for (size_t i = 0; i < n; i++) {
    std::string key = (i < v2_ptrs.size()) ? v2_ptrs[i].first : ("#" + std::to_string(i));
    if (i < v2_ptrs.size() && i < v3_ptrs.size())
      CHECK(v2_ptrs[i].first == v3_ptrs[i].first,
            "ptr key order [" + std::to_string(i) + "]  v2=" + v2_ptrs[i].first +
            " v3=" + v3_ptrs[i].first);
    compare_ivalue(v2_inputs[i], v3_inputs[i], key);
    if (key == "batchIds" || key == "fieldIds") {
      CHECK(v2_inputs[i].isTensorList() && v3_inputs[i].isTensorList(), key + " tensorlist type");
      if (v2_inputs[i].isTensorList() && v3_inputs[i].isTensorList()) {
        for (const auto& value : {v2_inputs[i], v3_inputs[i]}) {
          auto list = value.toTensorList();
          CHECK(list.size() == d.feats.size(), key + " preserves every feature type without size metadata");
          if (list.size() == d.feats.size()) {
            CHECK(list.get(1).numel() == 0, key + " preserves middle empty row");
            CHECK(list.get(2).numel() == 3, key + " preserves trailing type row");
          }
        }
      }
    }
  }
  CHECK(v2_inputs.size() == 6 && v3_inputs.size() == 6,
        "GATNE ids are appended even when batchIds_size is absent");

  std::cout << "\n[test_v2v3_equivalence] checks=" << g_checks
            << " failures=" << g_failures << std::endl;
  bool ok = (g_failures == 0);
  std::cout << (ok ? "V2 == V3 (ALL PASSED)" : "V2 != V3 (SOME CHECKS FAILED)")
            << std::endl;

  jvm->DestroyJavaVM();
  return ok ? 0 : 1;
}
