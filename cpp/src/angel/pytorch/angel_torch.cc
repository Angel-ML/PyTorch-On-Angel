//
// Created by leleyu on 2019-05-05.
//

#include <angel/pytorch/angel_torch.h>
#include <angel/pytorch/model.h>
#include <angel/pytorch/utils.h>

#include <angel/commons.h>
#include <angel/timer.h>
#include <angel/map.h>
#include <angel/native_mem_stats.h>
#include <iostream>
#include <string>
#include <stdexcept>

namespace {
void heap_graph_exception(JNIEnv* env, const std::exception& error) {
  if (env->ExceptionCheck()) return;
  const char* type = dynamic_cast<const std::invalid_argument*>(&error)
      ? "java/lang/IllegalArgumentException" : "java/lang/RuntimeException";
  jclass cls = env->FindClass(type);
  if (cls != nullptr) {
    env->ThrowNew(cls, error.what());
    env->DeleteLocalRef(cls);
  }
}

class HeapGraphArrays {
 public:
  HeapGraphArrays(JNIEnv* env, jobject params) : env_(env), params_(params) {}
  ~HeapGraphArrays() {
    jthrowable pending = env_->ExceptionOccurred();
    if (pending != nullptr) env_->ExceptionClear();
    angel::release_array(env_, ptrs, params_);
    if (pending != nullptr) {
      env_->Throw(pending);
      env_->DeleteLocalRef(pending);
    }
  }
  std::vector<std::pair<std::string, void*>> ptrs;
 private:
  JNIEnv* env_;
  jobject params_;
};

void gatne_heap_type(JNIEnv* env, jobject value, const std::string& key, const char* type) {
  if (env->ExceptionCheck()) throw std::runtime_error("pending Java exception");
  jclass cls = env->FindClass(type);
  bool valid = cls != nullptr && value != nullptr && env->IsInstanceOf(value, cls);
  if (cls != nullptr) env->DeleteLocalRef(cls);
  if (!valid) throw std::invalid_argument("invalid GATNE parameter type: " + key);
}

int gatne_heap_scalar(JNIEnv* env, jobject params, const std::string& key) {
  jobject value = angel::jni_map_get(env, params, key);
  gatne_heap_type(env, value, key, "java/lang/Integer");
  env->DeleteLocalRef(value);
  int result = angel::jni_map_get_int(env, params, key);
  if (env->ExceptionCheck()) throw std::runtime_error("cannot read GATNE scalar: " + key);
  return result;
}

int gatne_heap_length(JNIEnv* env, jobject params, const std::string& key, const char* type) {
  jobject value = angel::jni_map_get(env, params, key);
  gatne_heap_type(env, value, key, type);
  int length = env->GetArrayLength(static_cast<jarray>(value));
  env->DeleteLocalRef(value);
  return length;
}

std::vector<int> gatne_heap_ints(JNIEnv* env, jobject params, const std::string& key) {
  int length = gatne_heap_length(env, params, key, "[I");
  auto array = static_cast<jintArray>(angel::jni_map_get(env, params, key));
  std::vector<int> values(length);
  if (length > 0) env->GetIntArrayRegion(array, 0, length, values.data());
  env->DeleteLocalRef(array);
  if (env->ExceptionCheck()) throw std::runtime_error("cannot read GATNE dimensions: " + key);
  return values;
}

std::vector<int> gatne_heap_rows(JNIEnv* env, jobject params,
    const std::string& key, const char* outer_type, const char* row_type) {
  int count = gatne_heap_length(env, params, key, outer_type);
  auto array = static_cast<jobjectArray>(angel::jni_map_get(env, params, key));
  std::vector<int> lengths;
  for (int i = 0; i < count; ++i) {
    jobject row = env->GetObjectArrayElement(array, i);
    gatne_heap_type(env, row, key + " row", row_type);
    lengths.push_back(env->GetArrayLength(static_cast<jarray>(row)));
    env->DeleteLocalRef(row);
  }
  env->DeleteLocalRef(array);
  return lengths;
}

int gatne_heap_id_rows(JNIEnv* env, jobject params) {
  int count = -1;
  std::vector<int> previous;
  for (const std::string& key : {std::string("batchIds"), std::string("fieldIds")}) {
    if (!angel::jni_map_contain(env, params, key)) continue;
    auto lengths = gatne_heap_rows(env, params, key, "[[I", "[I");
    if (count >= 0 && previous != lengths)
      throw std::invalid_argument("GATNE batchIds and fieldIds row shapes differ");
    count = static_cast<int>(lengths.size());
    previous = std::move(lengths);
    if (angel::jni_map_contain(env, params, "batchIds_size") &&
        gatne_heap_scalar(env, params, "batchIds_size") != count)
      throw std::invalid_argument("GATNE batchIds_size differs from actual row count");
    if (angel::jni_map_contain(env, params, "feats") &&
        gatne_heap_length(env, params, "feats", "[[F") != count)
      throw std::invalid_argument("GATNE ids and feats type counts differ");
    for (const std::string& dim : {std::string("feature_dims"), std::string("embedding_dims")}) {
      if (angel::jni_map_contain(env, params, dim) &&
          gatne_heap_length(env, params, dim, "[I") != count)
        throw std::invalid_argument("GATNE ids and dimension counts differ: " + dim);
    }
  }
  return count;
}

void gatne_heap_preflight(JNIEnv* env, jobject params, bool sparse) {
  gatne_heap_type(env, params, "params", "java/util/Map");
  auto lengths = gatne_heap_rows(env, params, "feats", "[[F", "[F");
  auto feature_dims = gatne_heap_ints(env, params, "feature_dims");
  auto embedding_dims = gatne_heap_ints(env, params, "embedding_dims");
  if (lengths.empty() || lengths.size() != feature_dims.size() ||
      lengths.size() != embedding_dims.size())
    throw std::invalid_argument("GATNE feature type counts differ");
  for (size_t i = 0; i < lengths.size(); ++i) {
    int width = sparse ? embedding_dims[i] : feature_dims[i];
    if (feature_dims[i] < 0 || embedding_dims[i] < 0 || width < 0 ||
        (sparse && width == 0) || (width == 0 && lengths[i] != 0) ||
        (width > 0 && lengths[i] % width != 0))
      throw std::invalid_argument("invalid GATNE feature row shape");
  }
  int batch = gatne_heap_scalar(env, params, "batch_size");
  int edge_types = gatne_heap_scalar(env, params, "edge_type_num");
  int context_dim = gatne_heap_scalar(env, params, "context_dim");
  int negatives = gatne_heap_scalar(env, params, "negative_num");
  int src_type = gatne_heap_scalar(env, params, "src_type");
  if (batch <= 0 || edge_types <= 0 || context_dim <= 0 || negatives <= 0 ||
      src_type < 0 || static_cast<size_t>(src_type) >= lengths.size())
    throw std::invalid_argument("invalid GATNE scalar dimensions");
  for (const std::string& key : {std::string("srcs"), std::string("dsts"), std::string("first_edge_type")}) {
    if (gatne_heap_length(env, params, key, "[J") != batch)
      throw std::invalid_argument("GATNE batch length differs: " + key);
  }
  if (gatne_heap_length(env, params, "context_x", "[F") % context_dim != 0 ||
      gatne_heap_length(env, params, "negatives", "[J") != static_cast<int64_t>(batch) * negatives ||
      gatne_heap_length(env, params, "neighbors_type", "[J") != static_cast<int64_t>(edge_types) * batch ||
      gatne_heap_length(env, params, "neighbors_flag", "[J") != edge_types)
    throw std::invalid_argument("invalid GATNE context or neighbor shape");
  auto neighbors = gatne_heap_rows(env, params, "neighbors", "[[J", "[J");
  auto neighbor_num = gatne_heap_ints(env, params, "neighbor_num");
  if (neighbors.size() != static_cast<size_t>(edge_types) || neighbors.size() != neighbor_num.size())
    throw std::invalid_argument("GATNE neighbor type counts differ");
  for (size_t i = 0; i < neighbors.size(); ++i) {
    if (neighbor_num[i] < 0 || neighbors[i] != static_cast<int64_t>(batch) * neighbor_num[i])
      throw std::invalid_argument("invalid GATNE neighbor row shape");
  }
  if (angel::jni_map_contain(env, params, "batchIds") != angel::jni_map_contain(env, params, "fieldIds"))
    throw std::invalid_argument("GATNE batchIds and fieldIds must be supplied together");
  gatne_heap_id_rows(env, params);
  if (angel::jni_map_contain(env, params, "feats_dense")) {
    auto dense = gatne_heap_rows(env, params, "feats_dense", "[[F", "[F");
    auto dims = gatne_heap_ints(env, params, "feature_dense_dims");
    if (dense.size() != lengths.size() || dims.size() != lengths.size())
      throw std::invalid_argument("GATNE dense feature type counts differ");
    for (size_t i = 0; i < dense.size(); ++i) {
      if (dims[i] < 0 || (dims[i] == 0 && dense[i] != 0) || (dims[i] > 0 && dense[i] % dims[i] != 0))
        throw std::invalid_argument("invalid GATNE dense feature row shape");
    }
  }
  gatne_heap_length(env, params, "weights", "[F");
}

#ifdef LIBTORCH_VERSION_LATEST
void align_heap_graph(const c10::FunctionSchema& schema, JNIEnv* env, jobject params,
    std::vector<torch::jit::IValue>& inputs,
    std::vector<std::pair<std::string, void*>>& input_ptrs) {
  const auto& args = schema.arguments();
  size_t first = !args.empty() && args[0].name() == "self" ? 1 : 0;
  size_t count = args.size() - first;
  if ((count != 2 && count != 3) || args[first].name() != "x" ||
      args[first + 1].name() != "edge_index" ||
      (count == 3 && (args[first + 2].name() != "batch_size" ||
                     args[first + 2].type()->kind() != c10::TypeKind::IntType))) return;
  if (inputs.size() != input_ptrs.size())
    throw std::invalid_argument("graph input pointers are misaligned");
  const std::string edge = angel::jni_map_contain(env, params, "edge_index")
      ? "edge_index" : "first_edge_index";
  std::vector<torch::jit::IValue> aligned;
  std::vector<std::pair<std::string, void*>> aligned_ptrs;
  for (const std::string& key : {std::string("x"), edge}) {
    bool found = false;
    for (size_t i = 0; i < input_ptrs.size(); ++i) {
      if (input_ptrs[i].first == key) {
        aligned.push_back(inputs[i]);
        aligned_ptrs.push_back(input_ptrs[i]);
        found = true;
        break;
      }
    }
    if (!found) throw std::invalid_argument("missing graph argument: " + key);
  }
  if (count == 3) {
    aligned.emplace_back(angel::jni_map_get_int(env, params, "batch_size"));
    aligned_ptrs.emplace_back("batch_size", nullptr);
  }
  inputs.swap(aligned);
  input_ptrs.swap(aligned_ptrs);
}
#endif
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    name
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_name
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_name().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    initPtr
 * Signature: (Ljava/lang/String;)J
 */
JNIEXPORT jlong JNICALL Java_com_tencent_angel_pytorch_Torch_initPtr
  (JNIEnv *env, jclass jcls, jstring jpath) {
  DEFINE_STRING(jpath);
  auto *ptr = new angel::TorchModel(jpath_cstr);
  RELEASE_STRING(jpath);
  return reinterpret_cast<int64_t>(ptr);
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    destroyPtr
 * Signature: (J)V
 */
JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_destroyPtr
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  delete (ptr);
}

JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_train
  (JNIEnv *env, jclass jcls, jlong jptr) {
  try {
    if (jptr == 0) throw std::invalid_argument("null model pointer for train");
    DEFINE_MODEL_PTR(angel::TorchModel, jptr);
    ptr->train();
  } catch (const std::exception &error) {
    heap_graph_exception(env, error);
  } catch (...) {
    if (env->ExceptionCheck()) return;
    jclass exception = env->FindClass("java/lang/RuntimeException");
    if (exception != nullptr) {
      env->ThrowNew(exception, "Unknown native model train failure");
      env->DeleteLocalRef(exception);
    }
  }
}

JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_eval
  (JNIEnv *env, jclass jcls, jlong jptr) {
  try {
    if (jptr == 0) throw std::invalid_argument("null model pointer for eval");
    DEFINE_MODEL_PTR(angel::TorchModel, jptr);
    ptr->eval();
  } catch (const std::exception &error) {
    heap_graph_exception(env, error);
  } catch (...) {
    if (env->ExceptionCheck()) return;
    jclass exception = env->FindClass("java/lang/RuntimeException");
    if (exception != nullptr) {
      env->ThrowNew(exception, "Unknown native model eval failure");
      env->DeleteLocalRef(exception);
    }
  }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getType
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getType
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_type_string().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getMatsSize
 * Signature: (J)[I
 */
JNIEXPORT jintArray JNICALL Java_com_tencent_angel_pytorch_Torch_getMatsSize

  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  auto output = ptr->get_mats_size();
  auto output_ptr = output.data();
  DEFINE_JINTARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getInputDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getInputDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_input_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getUserInputDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getUserInputDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_user_input_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getItemInputDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getItemInputDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_item_input_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getNumFields
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getNumFields
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_num_fields());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getUserNumFields
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getUserNumFields
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_user_num_fields());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getItemNumFields
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getItemNumFields
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_item_num_fields());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getEmbeddingDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getEmbeddingDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_embedding_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getPenultimateDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getPenultimateDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_penultimate_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getUserEmbeddingDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getUserEmbeddingDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_user_embedding_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getItemEmbeddingDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getItemEmbeddingDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_item_embedding_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getEmbeddingsSize
 * Signature: (J)[I
 */
JNIEXPORT jintArray JNICALL Java_com_tencent_angel_pytorch_Torch_getEmbeddingsSize
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  auto output = ptr->get_embeddings_size();
  auto output_ptr = output.data();
  DEFINE_JINTARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getInputSizes
 * Signature: (J)[J
 */
JNIEXPORT jlongArray JNICALL Java_com_tencent_angel_pytorch_Torch_getInputSizes
        (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  auto output = ptr->get_inputs_size();
  auto output_ptr = output.data();
  DEFINE_JLONGARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getDenseColNums
 * Signature: (J)[I
 */
JNIEXPORT jintArray JNICALL Java_com_tencent_angel_pytorch_Torch_getDenseColNums
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  auto output = ptr->get_dense_col_nums();
  auto output_ptr = output.data();
  DEFINE_JINTARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getSparseColNums
 * Signature: (J)[I
 */
JNIEXPORT jintArray JNICALL Java_com_tencent_angel_pytorch_Torch_getSparseColNums
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  auto output = ptr->get_sparse_col_nums();
  auto output_ptr = output.data();
  DEFINE_JINTARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}


/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getParametersTotalSize
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getParametersTotalSize
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return ptr->get_parameters_total_size();
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getMetaPaths
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getMetaPaths
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_meta_paths().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getTotalNodes
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getTotalNodes
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_total_nodes().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getNodeTypes
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getNodeTypes
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_node_types().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getEdgeTypes
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getEdgeTypes
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_edge_types().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getSchema
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getSchema
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_schame().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getMaxLen
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getMaxLen
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_max_len());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getHiddenDim
 * Signature: (J)I
 */
JNIEXPORT jint JNICALL Java_com_tencent_angel_pytorch_Torch_getHiddenDim
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return static_cast<jint>(ptr->get_hidden_dim());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getFieldNums
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getFieldNums
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_field_nums().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getFeatEmbedDims
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getFeatEmbedDims
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_feat_embed_dims().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getFeatureDims
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getFeatureDims
  (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_feature_dims().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getFeatureSplitIdxs
 * Signature: (J)Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_getFeatureSplitIdxs
    (JNIEnv *env, jclass jcls, jlong jptr) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  return env->NewStringUTF(ptr->get_input_split_idxs().data());
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getParametersIndexByName
 * Signature: (JLjava/lang/String;)[I
 */
JNIEXPORT jintArray JNICALL Java_com_tencent_angel_pytorch_Torch_getParametersIndexByName
  (JNIEnv *env, jclass jcls, jlong jptr, jstring jname) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  DEFINE_STRING(jname);
  auto output = ptr->get_parameters_index_by_name(jname_cstr);
  auto output_ptr = output.data();
  DEFINE_JINTARRAY(output_ptr, static_cast<jsize>(output.size()));
  return output_ptr_jarray;
}

void add_inputs(JNIEnv *env,
                std::vector<torch::jit::IValue> *inputs,
                std::vector<std::pair<std::string, void *>> *ptrs,
                jobject jparams,
                angel::TorchModelType type) {
  using namespace angel;
  int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
  size_t start_pos = inputs->size();
  switch (type) {
    case angel::TorchModelType::EMBEDDINGS_MATS_FIELD:
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT64, "fields");
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
      break;
    case angel::TorchModelType::EMBEDDINGS_MATS:
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", len);
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT, "dense_inputs_embeddings");
      break;
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD:
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT64, "fields");
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS:
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING:
      add_input(env, inputs, ptrs, jparams, {len, angel::jni_map_get_int(env, jparams, "embedding_dim")},
                TORCH_OPTION_FLOAT_GRAD, "embedding");
    case angel::TorchModelType::BIAS_WEIGHT:
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "weights");
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "bias");
    default:
      break;
  }
  size_t end_pos = inputs->size();

  // reverse inputs from [start_pos, end_pos)
  // reverse ptrs at the same time between we need to set gradients later
  size_t n = end_pos - start_pos;
  for (size_t i = 0; i < n / 2; i++) {
    auto temp1 = (*inputs)[i + start_pos];
    (*inputs)[i + start_pos] = (*inputs)[n - i - 1 + start_pos];
    (*inputs)[n - i - 1 + start_pos] = temp1;
    auto temp2 = (*ptrs)[i + start_pos];
    (*ptrs)[i + start_pos] = (*ptrs)[n - i - 1 + start_pos];
    (*ptrs)[n - i - 1 + start_pos] = temp2;
  }
}

void add_word2vec_inputs(JNIEnv* env,
                std::vector<torch::jit::IValue> *inputs,
                std::vector<std::pair<std::string, void*>> *ptrs,
                jobject jparams) {
    using namespace angel;
    add_input(env, inputs, ptrs, jparams,
            {jni_map_get_int(env, jparams, "batch_size"),
             jni_map_get_int(env, jparams, "embedding_dim")},
            TORCH_OPTION_FLOAT_GRAD, "srcEmbeddings");
    add_input(env, inputs, ptrs, jparams,
            {jni_map_get_int(env, jparams, "batch_size"),
             jni_map_get_int(env, jparams, "embedding_dim")},
             TORCH_OPTION_FLOAT_GRAD, "dstEmbeddings");
    add_input(env, inputs, ptrs, jparams,
            {jni_map_get_int(env, jparams, "neg_size"),
             jni_map_get_int(env, jparams, "embedding_dim")},
             TORCH_OPTION_FLOAT_GRAD, "negativeEmbeddings");
}

std::vector<std::pair<std::string, int>> add_parameters(JNIEnv *env,
                    std::vector<torch::jit::IValue> *inputs,
                    std::vector<std::pair<std::string, void *>> *ptrs,
                    jobject jparams,
                    angel::TorchModelType type) {
  using namespace angel;

  std::vector<std::pair<std::string, int>> input_index;
  switch (type) {
    case angel::TorchModelType ::EMBEDDINGS_MATS:
      input_index.push_back(std::make_pair("mats", inputs->size()));
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
      input_index.push_back(std::make_pair("embeddings", inputs->size()));
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
      break;
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS:
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD:
      input_index.push_back(std::make_pair("mats", inputs->size()));
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
    case angel::TorchModelType::BIAS_WEIGHT_EMBEDDING:
      input_index.push_back(std::make_pair("embedding", inputs->size()));
      add_input(env, inputs, ptrs, jparams,
                {angel::jni_map_get_int(env, jparams, "dim"), angel::jni_map_get_int(env, jparams, "embedding_dim")},
                TORCH_OPTION_FLOAT_GRAD, "embedding");
    case angel::TorchModelType::BIAS_WEIGHT:
      input_index.push_back(std::make_pair("weights", inputs->size()));
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "weights");
      input_index.push_back(std::make_pair("bias", inputs->size()));
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "bias");
    default:
      break;
  }

  return input_index;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    forward
 * Signature: (JLjava/util/Map;)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_forward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams, jboolean serving) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;

  int multi_forward_out = 1;
  int training = 0;
  if (angel::jni_map_contain(env, jparams, "multi_forward_out")) {
    multi_forward_out = angel::jni_map_get_int(env, jparams, "multi_forward_out");
    if (angel::jni_map_contain(env, jparams, "training")) {
        training = angel::jni_map_get_int(env, jparams, "training");
    }
  }

  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");

  // data inputs
  inputs.emplace_back(batch_size);
  inputs.emplace_back(training); // 0 represents predicting, 2 represents returning the penultimate layer results
  ptrs.emplace_back(std::make_pair("batch_size", nullptr)); // why adding a nullptr ?
  ptrs.emplace_back(std::make_pair("training", nullptr));

  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");

  // targets, forward has no targets, add values instead to adjust the "forward_" function in pt
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");

  if (serving) {
    if (ptr->get_type() == angel::TorchModelType::BIAS_WEIGHT_EMBEDDING_MATS_FIELD) {
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "fields");
    }
    auto output = ptr->serving_forward(inputs);
    auto output_ptr = output.data_ptr();
    DEFINE_JFLOATARRAY(output_ptr, batch_size);

    // release java arrays
    release_array(env, ptrs, jparams);
    return output_ptr_jarray;
  } else {
    add_inputs(env, &inputs, &ptrs, jparams, ptr->get_type());
    if (angel::jni_map_contain(env, jparams, "dense_inputs")) {
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "dense_inputs");
    }
    auto output = ptr->forward(inputs).toTensor();
    auto output_ptr = output.data_ptr();
    DEFINE_JFLOATARRAY(output_ptr, batch_size * multi_forward_out);

    // release java arrays
    release_array(env, ptrs, jparams);
    return output_ptr_jarray;
  }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    forward
 * Signature: (JLjava/util/Map;)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_importance
        (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;

  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr)); // why adding a nullptr ?
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");

  add_inputs(env, &inputs, &ptrs, jparams, ptr->get_type());
  auto output = ptr->importance(inputs).toTensor();
  auto output_ptr = output.data_ptr();
  DEFINE_JFLOATARRAY(output_ptr, output.numel());

  // release java arrays
  release_array(env, ptrs, jparams);
  return output_ptr_jarray;
}


/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    backward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_backward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) try {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  int training = 1;
  // data inputs
  inputs.emplace_back(batch_size);
  inputs.emplace_back(training); // 1 represents training
  ptrs.emplace_back(std::make_pair("batch_size", nullptr));
  ptrs.emplace_back(std::make_pair("training", nullptr));
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");
  // targets
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "targets");
  // parameters inputs
  add_inputs(env, &inputs, &ptrs, jparams, ptr->get_type()); // add fields by type ??

  if (angel::jni_map_contain(env, jparams, "dense_inputs")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "dense_inputs");
  }
//  jarray targets = (jarray) jni_map_get(env, jparams, "targets");
//  jboolean is_copy;
//  DEFINE_PRIMITIVE_ARRAY(targets);
//  DEFINE_JARRAY_TENSOR_DIM_FLOAT(targets);

  auto loss = ptr->recommend_backward(inputs);
  if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;
  release_array(env, ptrs, jparams);
//  RELEASE_PRIMITIVE_ARRAY(targets);
  return loss;
} catch (const std::exception &error) {
  angel::throw_java_argument(env, error.what());
  return 0.0f;
} catch (...) {
  angel::throw_java_argument(env, "unknown native failure in this JNI entry");
  return 0.0f;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    directForward
 * Signature: (JLjava/util/Map;)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_directForward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams, jboolean serving) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  int multi_forward_out = 1;
  if (angel::jni_map_contain(env, jparams, "multi_forward_out")) {
    multi_forward_out = angel::jni_map_get_int(env, jparams, "multi_forward_out");
  }
  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr)); // why adding a nullptr ?

  if (angel::jni_map_contain(env, jparams, "index")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  }
  if (angel::jni_map_contain(env, jparams, "feats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  }
  if (angel::jni_map_contain(env, jparams, "values")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");
  }
  if (angel::jni_map_contain(env, jparams, "bias")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "bias");
  }
  if (angel::jni_map_contain(env, jparams, "weights")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "weights");
  }
  if (angel::jni_map_contain(env, jparams, "embedding")) {
    int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
    add_input(env, &inputs, &ptrs, jparams, {len, angel::jni_map_get_int(env, jparams, "embedding_dim")},
              TORCH_OPTION_FLOAT_GRAD, "embedding");
  }
  if (angel::jni_map_contain(env, jparams, "embeddings_array")) {
    if (angel::jni_map_contain(env, jparams, "inputs_sizes")) {
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
    }
    else {
      int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", len);
    }
  }
  if (angel::jni_map_contain(env, jparams, "mats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
  }
  if (angel::jni_map_contain(env, jparams, "fields")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "fields");
  }

  if (serving) {
    auto output = ptr->serving_predict(inputs).toTensor();
    auto output_ptr = output.data_ptr();
    DEFINE_JFLOATARRAY(output_ptr, batch_size * multi_forward_out);
    release_array(env, ptrs, jparams);
    return output_ptr_jarray;
  }
  auto output = ptr->forward(inputs).toTensor();
  auto output_ptr = output.data_ptr();
  DEFINE_JFLOATARRAY(output_ptr, batch_size * multi_forward_out);

  // release java arrays
  release_array(env, ptrs, jparams);
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    directBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_directBackward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) try {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr));

  if (angel::jni_map_contain(env, jparams, "index")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  }
  if (angel::jni_map_contain(env, jparams, "feats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  }
  if (angel::jni_map_contain(env, jparams, "values")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");
  }
  if (angel::jni_map_contain(env, jparams, "bias")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "bias");
  }
  if (angel::jni_map_contain(env, jparams, "weights")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "weights");
  }
  if (angel::jni_map_contain(env, jparams, "embedding")) {
    int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
    add_input(env, &inputs, &ptrs, jparams, {len, angel::jni_map_get_int(env, jparams, "embedding_dim")},
              TORCH_OPTION_FLOAT_GRAD, "embedding");
  }
  if (angel::jni_map_contain(env, jparams, "embeddings_array")) {
    if (angel::jni_map_contain(env, jparams, "inputs_sizes")) {
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
    }
    else {
      int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", len);
    }
  }
  if (angel::jni_map_contain(env, jparams, "mats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
  }
  if (angel::jni_map_contain(env, jparams, "fields")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "fields");
  }

  if (angel::jni_map_contain(env, jparams, "long_targets")) {
    jarray targets = (jarray) jni_map_get(env, jparams, "long_targets");
    jboolean is_copy;
    DEFINE_PRIMITIVE_ARRAY(targets);
    DEFINE_JARRAY_TENSOR_DIM_INT64(targets);

    auto loss = ptr->backward(inputs, targets_tensor);
    if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;
    release_array(env, ptrs, jparams);
    RELEASE_PRIMITIVE_ARRAY(targets);
    return loss;
  }

  jarray targets = (jarray) jni_map_get(env, jparams, "targets");
  jboolean is_copy;
  DEFINE_PRIMITIVE_ARRAY(targets);
  DEFINE_JARRAY_TENSOR_DIM_FLOAT(targets);

  auto loss = ptr->backward(inputs, targets_tensor);
  if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;
  release_array(env, ptrs, jparams);
  RELEASE_PRIMITIVE_ARRAY(targets);
  return loss;
} catch (const std::exception &error) {
  angel::throw_java_argument(env, error.what());
  return 0.0f;
} catch (...) {
  angel::throw_java_argument(env, "unknown native failure in this JNI entry");
  return 0.0f;
}


/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    directPredict
 * Signature: (JLjava/util/Map;)[J
 */
JNIEXPORT jlongArray JNICALL Java_com_tencent_angel_pytorch_Torch_directPredict
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;

  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr)); // why adding a nullptr ?

  if (angel::jni_map_contain(env, jparams, "index")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index");
  }
  if (angel::jni_map_contain(env, jparams, "feats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "feats");
  }
  if (angel::jni_map_contain(env, jparams, "values")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values");
  }
  if (angel::jni_map_contain(env, jparams, "bias")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "bias");
  }
  if (angel::jni_map_contain(env, jparams, "weights")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "weights");
  }
  if (angel::jni_map_contain(env, jparams, "embedding")) {
    int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
    add_input(env, &inputs, &ptrs, jparams, {len, angel::jni_map_get_int(env, jparams, "embedding_dim")},
              TORCH_OPTION_FLOAT_GRAD, "embedding");
  }
  if (angel::jni_map_contain(env, jparams, "embeddings_array")) {
    if (angel::jni_map_contain(env, jparams, "inputs_sizes")) {
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
    }
    else {
      int len = env->GetArrayLength((jarray) angel::jni_map_get(env, jparams, "index"));
      add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", len);
    }
  }
  if (angel::jni_map_contain(env, jparams, "mats")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
  }
  if (angel::jni_map_contain(env, jparams, "fields")) {
    add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "fields");
  }

  auto output = ptr->predict(inputs).toTensor();
  auto output_ptr = output.data_ptr();
  DEFINE_JLONGARRAY(output_ptr, batch_size);

  // release java arrays
  release_array(env, ptrs, jparams);
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    dssmForward
 * Signature: (JLjava/util/Map;)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_dssmForward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;

  int multi_forward_out = 1;
  int training = 0;
  if (angel::jni_map_contain(env, jparams, "multi_forward_out")) {
    multi_forward_out = angel::jni_map_get_int(env, jparams, "multi_forward_out");
    if (angel::jni_map_contain(env, jparams, "training")) {
        training = angel::jni_map_get_int(env, jparams, "training");
    }
  }

  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr)); // why adding a nullptr ?

  add_input_dssm(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index", "inputs_sizes");
  add_input_dssm(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values", "inputs_sizes");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");
  // parameters inputs

  if (training != 0) {
    inputs.emplace_back(training); // 0 represents returning predicted scores, 2 represents returning predicted embeddings
    ptrs.emplace_back(std::make_pair("training", nullptr));
  }
  ptr->eval();
  auto output = ptr->forward(inputs).toTensor();
  auto output_ptr = output.data_ptr();
  DEFINE_JFLOATARRAY(output_ptr, batch_size * multi_forward_out);

  // release java arrays
  release_array(env, ptrs, jparams);
  return output_ptr_jarray;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    dssmBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_dssmBackward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) try {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void *>> ptrs;
  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr));
  add_input_dssm(env, &inputs, &ptrs, jparams, TORCH_OPTION_INT64, "index", "inputs_sizes");
  add_input_dssm(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT, "values", "inputs_sizes");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "embeddings_array", "embeddings_sizes", "inputs_sizes");
  add_input(env, &inputs, &ptrs, jparams, TORCH_OPTION_FLOAT_GRAD, "mats", "mats_sizes");

  // targets
  jarray targets = (jarray) jni_map_get(env, jparams, "targets");
  jboolean is_copy;
  DEFINE_PRIMITIVE_ARRAY(targets);
  DEFINE_JARRAY_TENSOR_DIM_FLOAT(targets);

  auto loss = ptr->backward(inputs, targets_tensor);
  if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;
  release_array(env, ptrs, jparams);
  RELEASE_PRIMITIVE_ARRAY(targets);
  return loss;
} catch (const std::exception &error) {
  angel::throw_java_argument(env, error.what());
  return 0.0f;
} catch (...) {
  angel::throw_java_argument(env, "unknown native failure in this JNI entry");
  return 0.0f;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    word2vecBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_word2vecBackward
        (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) try {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build inputs
  std::vector<torch::jit::IValue> inputs;
  std::vector<std::pair<std::string, void*>> ptrs;
  int batch_size = angel::jni_map_get_int(env, jparams, "batch_size");
  // data inputs
  inputs.emplace_back(batch_size);
  ptrs.emplace_back(std::make_pair("batch_size", nullptr));
  // parameters inputs
  add_word2vec_inputs(env, &inputs, &ptrs, jparams);
  at::Tensor undefined;
  auto loss = ptr->backward(inputs, undefined);
  if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;
  release_array(env, ptrs, jparams);
  return loss;
} catch (const std::exception &error) {
  angel::throw_java_argument(env, error.what());
  return 0.0f;
} catch (...) {
  angel::throw_java_argument(env, "unknown native failure in this JNI entry");
  return 0.0f;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    save
 * Signature: (JLjava/lang/String;Ljava/util/Map;)V
 */
JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_save
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  // build parameters
  std::vector<torch::jit::IValue> parameters;
  std::vector<std::pair<std::string, void *>> ptrs;
  // parameters inputs
  auto input_index = add_parameters(env, &parameters, &ptrs, jparams, ptr->get_type());
  for (auto& pair: input_index) {
    ptr->set_parameter(pair.first, parameters[pair.second]);
  }
//  ptr->save_module(parameters, ptr->get_type());
  jstring jpath = (jstring) jni_map_get(env, jparams, "path");
  const char* path = env->GetStringUTFChars(jpath, 0);
  ptr->save(path);
  release_array(env, ptrs, jparams);
}

void gcn_add_parameters(JNIEnv *env,
  std::vector<torch::jit::IValue> *inputs,
  std::vector<std::pair<std::string, void *>> *ptrs,
  jobject jparams, jboolean sparse, bool isV2 = false) {
  using namespace angel;

  int gatne_id_count = gatne_heap_id_rows(env, jparams);
  const std::vector<std::string> f_keys = {"feats"};
  for (auto f_key: f_keys) {
    if (jni_map_contain(env, jparams, f_key)) {
      if (isV2) {
        add_input_v2(env, inputs, ptrs, jparams, sparse, f_key, "feats_len",
                     "feature_dims", "embedding_dims");
      } else {
        add_input(env, inputs, ptrs, jparams, sparse, f_key, "feature_dims",
                  "embedding_dims");
      }
    }
  }

  int edge_len = 2;
  const std::vector<std::string> e_keys = {"edge_pairs", "edge_indexs"};
  for (auto edge_key: e_keys){
    if (jni_map_contain(env, jparams, edge_key)) {
      if (edge_key == "edge_indexs") {
        edge_len = jni_map_get_int(env, jparams, "edge_len");
      }
      int input_size = 2;
      if (edge_len != 2) {
        input_size = 1;
      }
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT32, edge_key, input_size, edge_len);
    }
  }

  const std::vector<std::string> t_keys = {"edge_types"};
  for (auto t_key: t_keys){
    if (jni_map_contain(env, jparams, t_key)) {
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT32, t_key, 3, edge_len);
    }
  }

  int batch_size = jni_map_get_int(env, jparams,"batch_size");

  // calculate x dimension and add x
  int feature_dim = jni_map_get_int(env, jparams, "feature_dim");
  const std::vector<std::string> x_keys = {"x", "pos_x", "neg_x"};
  for (auto x_key: x_keys)
    if (jni_map_contain(env, jparams, x_key)) {
      jarray x = (jarray) jni_map_get(env, jparams, x_key);
      int x_num = env->GetArrayLength(x) / feature_dim;
      if (sparse) {
        int embedding_dim = jni_map_get_int(env, jparams, "embedding_dim");
        int x_num = env->GetArrayLength(x) / embedding_dim;
        add_input(env, inputs, ptrs, jparams, {x_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD, x_key);
      } else {
        add_input(env, inputs, ptrs, jparams, {x_num, feature_dim}, TORCH_OPTION_FLOAT, x_key);
      }
    }

  // add edge_index
  const std::vector<std::string> edge_keys = {"labeled_edge_index", "edge_index", "diff_edge_index", "first_edge_index", "second_edge_index"};
  for (auto edge_key: edge_keys)
    if (jni_map_contain(env, jparams, edge_key)) {
      jarray edge_index = (jarray) jni_map_get(env, jparams, edge_key);
      int edge_num = env->GetArrayLength(edge_index) / 2;
      add_input(env, inputs, ptrs, jparams, {2, edge_num}, TORCH_OPTION_INT64, edge_key);
    }

  // add edge_index
  const std::vector<std::string> weight_keys = {"edge_weight", "first_edge_weight", "second_edge_weight"};
  for (auto weight_key: weight_keys)
    if (jni_map_contain(env, jparams, weight_key)) {
      jarray edge_index = (jarray) jni_map_get(env, jparams, weight_key);
      int edge_num = env->GetArrayLength(edge_index);
      add_input(env, inputs, ptrs, jparams, {1, edge_num}, TORCH_OPTION_FLOAT, weight_key);
    }

  // add edge_index
  if (jni_map_contain(env, jparams, "edge_dim")) {
    int edge_dim = jni_map_get_int(env, jparams, "edge_dim");
    const std::vector<std::string> edge_feature_keys = {"edge_feature", "first_edge_feature", "second_edge_feature"};
    for (auto edge_feature_key: edge_feature_keys)
      if (jni_map_contain(env, jparams, edge_feature_key)) {
        jarray edge_index = (jarray) jni_map_get(env, jparams, edge_feature_key);
        int edge_num = env->GetArrayLength(edge_index) / edge_dim;
        add_input(env, inputs, ptrs, jparams, {edge_num, edge_dim}, TORCH_OPTION_FLOAT, edge_feature_key);
      }
  }

  const std::vector<std::string> src_nodes = {"srcs"};
  for (auto src_node: src_nodes)
      if (jni_map_contain(env, jparams, src_node)) {
          jarray nodes = (jarray) jni_map_get(env, jparams, src_node);
          int src_nodes_num = env->GetArrayLength(nodes);
          add_input(env, inputs, ptrs, jparams, {src_nodes_num}, TORCH_OPTION_INT64, src_node);
      }

  const std::string src_type_str = "src_type";
  if (jni_map_contain(env, jparams, src_type_str)) {
    int src_type = jni_map_get_int(env, jparams, src_type_str);
    inputs->emplace_back(src_type);
    ptrs->push_back(std::make_pair(src_type_str, nullptr));
  }

  if (jni_map_contain(env, jparams, "context_dim")) {
    int context_dim = jni_map_get_int(env, jparams, "context_dim");
    const std::vector<std::string> context_keys = {"context_x"};
    for (auto context_x: context_keys)
        if (jni_map_contain(env, jparams, context_x)) {
            jarray x = (jarray) jni_map_get(env, jparams, context_x);
            int x_num = env->GetArrayLength(x) / context_dim;
            add_input(env, inputs, ptrs, jparams, {x_num, context_dim}, TORCH_OPTION_FLOAT_GRAD, context_x);
        }
    }

  if (jni_map_contain(env, jparams, "negative_num")) {
    int negative_num = jni_map_get_int(env, jparams, "negative_num");
    const std::vector<std::string> negative_keys = {"negatives"};
    for (auto x_key: negative_keys)
      if (jni_map_contain(env, jparams, x_key)) {
        jarray x = (jarray) jni_map_get(env, jparams, x_key);
        int num = env->GetArrayLength(x) / negative_num;
        add_input(env, inputs, ptrs, jparams, {num, negative_num}, TORCH_OPTION_INT64, x_key);
      }
    }

  if (jni_map_contain(env, jparams, "edge_type_num")) {
      int edge_type_num = jni_map_get_int(env, jparams, "edge_type_num");
      if (jni_map_contain(env, jparams, "neighbors")) {
        add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT64, "neighbors", "neighbor_num", batch_size);
      }
      if (jni_map_contain(env, jparams, "neighbors_type")) {
          jarray x = (jarray) jni_map_get(env, jparams, "neighbors_type");
          int num = env->GetArrayLength(x) / edge_type_num;
          add_input(env, inputs, ptrs, jparams, {edge_type_num, num}, TORCH_OPTION_INT64, "neighbors_type");
      }
      if (jni_map_contain(env, jparams, "neighbors_flag")) {
          jarray x = (jarray) jni_map_get(env, jparams, "neighbors_flag");
          add_input(env, inputs, ptrs, jparams, {edge_type_num}, TORCH_OPTION_INT64, "neighbors_flag");
      }
  }

  // add edge_type
  const std::vector<std::string> types_keys = {"first_edge_type", "second_edge_type"};
  for (auto type_key: types_keys) {
    if (jni_map_contain(env, jparams, type_key)) {
      jarray types = (jarray) jni_map_get(env, jparams, type_key);
      int type_num = env->GetArrayLength(types);
      add_input(env, inputs, ptrs, jparams, {type_num}, TORCH_OPTION_INT64, type_key);
    }
  }

  // add embedding
  if (jni_map_contain(env, jparams, "hidden_dim")) {
  	int hidden_dim = jni_map_get_int(env, jparams, "hidden_dim");
    const std::vector<std::string> embedding_keys = {"embedding"};
    for (auto embedding_key: embedding_keys) {
	  if (jni_map_contain(env, jparams, embedding_key)) {
		jarray embed = (jarray) jni_map_get(env, jparams, embedding_key);
		int embed_num = env->GetArrayLength(embed) / hidden_dim;
		add_input(env, inputs, ptrs, jparams, {embed_num, hidden_dim}, TORCH_OPTION_FLOAT, embedding_key);
	  }
    }
  }

  // add bipartite u and i
  if (jni_map_contain(env, jparams, "user_feature_dim")) {
    int user_feature_dim = jni_map_get_int(env, jparams, "user_feature_dim");
    const std::vector<std::string> u_keys = {"u", "pos_u", "neg_u"};
    for (auto u_key: u_keys){
        if (jni_map_contain(env, jparams, u_key)) {
            jarray u = (jarray) jni_map_get(env, jparams, u_key);
            int u_num = env->GetArrayLength(u) / user_feature_dim;
            if (sparse) {
                int embedding_dim = jni_map_get_int(env, jparams, "u_embedding_dim");
                int u_num = env->GetArrayLength(u) / embedding_dim;
                add_input(env, inputs, ptrs, jparams, {u_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD, u_key);
            } else {
                add_input(env, inputs, ptrs, jparams, {u_num, user_feature_dim}, TORCH_OPTION_FLOAT, u_key);
            }
        }
    }
  }
  if (jni_map_contain(env, jparams, "item_feature_dim")) {
    int item_feature_dim = jni_map_get_int(env, jparams, "item_feature_dim");
    const std::vector<std::string> i_keys = {"i", "pos_i", "neg_i"};
    for (auto i_key: i_keys){
        if (jni_map_contain(env, jparams, i_key)) {
            jarray i = (jarray) jni_map_get(env, jparams, i_key);
            int i_num = env->GetArrayLength(i) / item_feature_dim;
            if (sparse) {
                int embedding_dim = jni_map_get_int(env, jparams, "i_embedding_dim");
                int i_num = env->GetArrayLength(i) / embedding_dim;
                add_input(env, inputs, ptrs, jparams, {i_num, embedding_dim}, TORCH_OPTION_FLOAT_GRAD, i_key);
            } else {
                add_input(env, inputs, ptrs, jparams, {i_num, item_feature_dim}, TORCH_OPTION_FLOAT, i_key);
            }
        }
    }
  }

  if (jni_map_contain(env, jparams, "edge_feature_dims")) {
    const std::vector<std::string> edge_features_keys = {"edge_feats"};
    int edge_feature_sparse = jni_map_get_int(env, jparams, "edge_feature_sparse");
    for (auto edge_feature_key : edge_features_keys)
      if (jni_map_contain(env, jparams, edge_feature_key)) {
        add_input(env, inputs, ptrs, jparams, edge_feature_sparse > 0, edge_feature_key,
                  "edge_feature_dims", "edge_embedding_dims");
      }
  }

  // add bipartite edge_index
  const std::vector<std::string> bi_edge_keys = {"u_edge_index", "first_u_edge_index", "second_u_edge_index", "i_edge_index", "first_i_edge_index", "second_i_edge_index"};
  for (auto bi_edge_key: bi_edge_keys){
    if (jni_map_contain(env, jparams, bi_edge_key)) {
        jarray bi_edge_index = (jarray) jni_map_get(env, jparams, bi_edge_key);
        int bi_edge_num = env->GetArrayLength(bi_edge_index) / 2;
        add_input(env, inputs, ptrs, jparams, {2, bi_edge_num}, TORCH_OPTION_INT64, bi_edge_key);
    }
  }

  const std::vector<std::string> bi_item_type_keys = {"edge_type", "first_u_edge_type", "first_i_edge_type", "second_u_edge_type", "first_u_edge_i_type", "second_u_edge_i_type"};
  for (auto bi_item_type_key: bi_item_type_keys){
      if (jni_map_contain(env, jparams, bi_item_type_key)) {
          jarray bi_item_type_index = (jarray) jni_map_get(env, jparams, bi_item_type_key);
          int bi_edge_num = env->GetArrayLength(bi_item_type_index);
          add_input(env, inputs, ptrs, jparams, {1, bi_edge_num}, TORCH_OPTION_INT32, bi_item_type_key);
      }
  }

  if (jni_map_contain(env, jparams, "edge_feature_dims")) {
    int edge_batchIds_size = jni_map_get_int(env, jparams, "edge_batchIds_size");

    const std::vector<std::string> edge_id_keys = {"edge_batchIds", "edge_fieldIds"};
    for (auto id_key: edge_id_keys){
      if (jni_map_contain(env, jparams, id_key)) {
        add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT32, id_key, 1, edge_batchIds_size);
      }
    }

    if (jni_map_contain(env, jparams, "edge_feature_dense_dims")) {
      const std::vector<std::string> edge_f_keys = {"edge_feats_dense"};
      for (auto f_key: edge_f_keys) {
        if (jni_map_contain(env, jparams, f_key)) {
          add_input(env, inputs, ptrs, jparams, false, f_key, "edge_feature_dense_dims", "edge_embedding_dims");
        }
      }
    }
  }

  if (jni_map_contain(env, jparams, "u_sample_num") && jni_map_contain(env, jparams, "i_sample_num")) {
    int u_sample_num = jni_map_get_int(env, jparams, "u_sample_num");
    int i_sample_num = jni_map_get_int(env, jparams, "i_sample_num");
    const std::vector<std::string> batch_keys = {"u_first_src_index", "u_first_dst_index", "u_second_dst_index", "u_first_src_time", "u_first_dst_time",
                                                 "u_second_dst_time", "i_first_src_index", "i_first_dst_index", "i_second_dst_index", "i_first_src_time",
                                                 "i_first_dst_time", "i_second_dst_time", "i_first_src_index_neg", "i_first_dst_index_neg", "i_second_dst_index_neg",
                                                 "i_first_src_time_neg", "i_first_dst_time_neg", "i_second_dst_time_neg"};
    for (const std::string batch_key: batch_keys) {
      if (jni_map_contain(env, jparams, batch_key)) {
        jarray batch_index = (jarray)jni_map_get(env, jparams, batch_key);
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

        int batch_index_num = env->GetArrayLength(batch_index) / num_sample;

        add_input(env, inputs, ptrs, jparams, {batch_index_num, num_sample},
                  TORCH_OPTION_INT32, batch_key);
      }
    }
  }

  const std::vector<std::string> batch_keys = {"batch_ids", "u_batch_ids", "i_batch_ids", "neg_batch_ids", "neg_u_batch_ids", "neg_i_batch_ids"};
  for (auto batch_key: batch_keys){
      if (jni_map_contain(env, jparams, batch_key)) {
          jarray batch_index = (jarray) jni_map_get(env, jparams, batch_key);
          int batch_index_num = env->GetArrayLength(batch_index);
          add_input(env, inputs, ptrs, jparams, {1, batch_index_num}, TORCH_OPTION_INT32, batch_key);
      }
  }

  const std::vector<std::string> field_keys = {"field_ids", "u_field_ids", "i_field_ids", "neg_field_ids", "neg_u_field_ids", "neg_i_field_ids"};
  for (auto field_key: field_keys){
    if (jni_map_contain(env, jparams, field_key)) {
      jarray field_index = (jarray) jni_map_get(env, jparams, field_key);
      int field_index_num = env->GetArrayLength(field_index);
      add_input(env, inputs, ptrs, jparams, {1, field_index_num}, TORCH_OPTION_INT32, field_key);
    }
  }

  // parse dense feature when feature contains dense and sparse
  if (jni_map_contain(env, jparams, "feature_dense_dim")) {
    int feature_dense_dim = jni_map_get_int(env, jparams, "feature_dense_dim");
    const std::vector<std::string> x_dense_keys = {"x_dense", "pos_x_dense", "neg_x_dense"};
    for (auto x_key : x_dense_keys) {
      if (jni_map_contain(env, jparams, x_key)) {
        jarray x = (jarray)jni_map_get(env, jparams, x_key);
        int x_num = env->GetArrayLength(x);
        if (feature_dense_dim != 0) {
          x_num =  x_num / feature_dense_dim;
        }
        add_input(env, inputs, ptrs, jparams, {x_num, feature_dense_dim}, TORCH_OPTION_FLOAT, x_key);
      }
    }
  }

  // parse dense feature when feature contains dense and sparse for bipartite u and i
  if (jni_map_contain(env, jparams, "user_feature_dense_dim")) {
    int user_feature_dim = jni_map_get_int(env, jparams, "user_feature_dense_dim");
    const std::vector<std::string> u_keys = {"u_dense", "pos_u_dense", "neg_u_dense"};
    for (auto u_key: u_keys){
      if (jni_map_contain(env, jparams, u_key)) {
        jarray u = (jarray) jni_map_get(env, jparams, u_key);
        int u_num = env->GetArrayLength(u);
        if (user_feature_dim != 0) {
          u_num =  u_num / user_feature_dim;
        }
        add_input(env, inputs, ptrs, jparams, {u_num, user_feature_dim}, TORCH_OPTION_FLOAT, u_key);
      }
    }
  }

  if (jni_map_contain(env, jparams, "item_feature_dense_dim")) {
    int item_feature_dim = jni_map_get_int(env, jparams, "item_feature_dense_dim");
    const std::vector<std::string> i_keys = {"i_dense", "pos_i_dense", "neg_i_dense"};
    for (auto i_key: i_keys){
      if (jni_map_contain(env, jparams, i_key)) {
        jarray i = (jarray) jni_map_get(env, jparams, i_key);
        int i_num = env->GetArrayLength(i);
        if (item_feature_dim != 0) {
          i_num =  i_num / item_feature_dim;
        }
        add_input(env, inputs, ptrs, jparams, {i_num, item_feature_dim}, TORCH_OPTION_FLOAT, i_key);
      }
    }
  }

  const std::vector<std::string> id_keys = {"batchIds", "fieldIds"};
  for (auto id_key: id_keys){
    if (jni_map_contain(env, jparams, id_key)) {
      add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT32, id_key, 1, gatne_id_count);
    }
  }

  const std::string agg_key = "agg_node";
  if (jni_map_contain(env, jparams, agg_key)) {
    int agg_node = jni_map_get_int(env, jparams, agg_key);
    inputs->emplace_back(agg_node);
    ptrs->emplace_back(agg_key, nullptr);
  }

  if (jni_map_contain(env, jparams, "bucket_fields")) {
    int bucket_batch_size = jni_map_get_int(env, jparams, "bucket_batch_size");
    const std::vector<std::string> id_keys = {"bucket_fields"};
    for (auto id_key: id_keys){
      if (jni_map_contain(env, jparams, id_key)) {
        add_input(env, inputs, ptrs, jparams, TORCH_OPTION_INT32, id_key, 1, bucket_batch_size);
      }
    }
  }

  bool has_feats_dense = false;
  if (jni_map_contain(env, jparams, "feature_dense_dims")) {
    const std::vector<std::string> f_keys = {"feats_dense"};
    for (auto f_key: f_keys) {
      if (jni_map_contain(env, jparams, f_key)) {
        add_input(env, inputs, ptrs, jparams, false, f_key, "feature_dense_dims", "embedding_dims");
        has_feats_dense = true;
      }
    }
  }

  // add edge_site_types (1D int tensor, one site_type per label edge)
  if (jni_map_contain(env, jparams, "edge_site_types")) {
    // When feats_dense (x_dense) is absent but edge_site_types is present,
    // we must insert a None placeholder to keep positional argument order
    // aligned with the Python forward_ signature:
    //   (..., bucket_fields, x_dense, edge_site_types)
    if (!has_feats_dense) {
      inputs->emplace_back();  // None for x_dense
      ptrs->emplace_back("feats_dense", nullptr);
    }
    jarray site_types = (jarray) jni_map_get(env, jparams, "edge_site_types");
    int site_types_num = env->GetArrayLength(site_types);
    add_input(env, inputs, ptrs, jparams, {site_types_num}, TORCH_OPTION_INT32, "edge_site_types");
  }

  int max_node_num;
  if (jni_map_contain(env, jparams, "max_node_num")) {
    max_node_num = jni_map_get_int(env, jparams, "max_node_num");
  }
  const std::vector<std::string> adj_keys = {"feat_trans", "adj_trans"};
  for (auto adj_key: adj_keys){
    if (jni_map_contain(env, jparams, adj_key)) {
      if (adj_key == "adj_trans") {
        add_input(env, inputs, ptrs, jparams, {batch_size, max_node_num, max_node_num}, TORCH_OPTION_INT64, adj_key);
      } else {
        add_input(env, inputs, ptrs, jparams, {batch_size, max_node_num, feature_dim}, TORCH_OPTION_FLOAT, adj_key);
      }

    }
  }

  const std::vector<std::string> trans_keys = {"mask_trans", "type_trans", "in_i_trans", "in_u_trans", "target_trans"};
  for (auto trans_key: trans_keys){
    if (jni_map_contain(env, jparams, trans_key)) {
      add_input(env, inputs, ptrs, jparams, {batch_size, max_node_num}, TORCH_OPTION_INT64, trans_key);
    }
  }
}

void nlp_add_parameters(JNIEnv *env,
  std::vector<torch::jit::IValue> *inputs,
  std::vector<std::pair<std::string, void *>> *ptrs,
  jobject jparams) {
  using namespace angel;

  int batch_size = jni_map_get_int(env, jparams, "batch_size");
  int seq_len = jni_map_get_int(env, jparams, "seq_len");

  const std::vector<std::string> x_keys = {"srcSents", "dstSents"};
  for (auto x_key: x_keys) {
    if (jni_map_contain(env, jparams, x_key)) {
      jarray x = (jarray) jni_map_get(env, jparams, x_key);
      add_input(env, inputs, ptrs, jparams, {batch_size, seq_len}, TORCH_OPTION_INT64, x_key);
    }
  }

  if (jni_map_contain(env, jparams, "context_dim")) {
    int context_dim = jni_map_get_int(env, jparams, "context_dim");
    const std::vector<std::string> context_keys = {"srcFeats", "dstFeats"};
    for (auto context_x: context_keys)
        if (jni_map_contain(env, jparams, context_x)) {
            jarray x = (jarray) jni_map_get(env, jparams, context_x);
            add_input(env, inputs, ptrs, jparams, {batch_size, seq_len, context_dim}, TORCH_OPTION_FLOAT_GRAD, context_x);
        }
  }

  const std::vector<std::string> ids = {"PAD_ID", "BOS_ID"};
  for (auto id: ids) {
      if (jni_map_contain(env, jparams, id)) {
          int value = jni_map_get_int(env, jparams, id);
          inputs->emplace_back(value);
          ptrs->push_back(std::make_pair(id, nullptr));
      }
  }

  if (jni_map_contain(env, jparams, "embedding")) {
    int context_dim = jni_map_get_int(env, jparams, "context_dim");
    int n_vocab = jni_map_get_int(env, jparams, "n_vocab");
    jarray x = (jarray) jni_map_get(env, jparams, "embedding");
    add_input(env, inputs, ptrs, jparams, {n_vocab, context_dim}, TORCH_OPTION_FLOAT, "embedding");
  }

}

void gcn_set_weights(JNIEnv *env,
  angel::TorchModel *model_ptr,
  std::vector<std::pair<std::string, void *>> *ptrs,
  jobject jparams) {
  using namespace angel;
  jboolean is_copy;
  jarray weights = (jarray) jni_map_get(env, jparams, "weights");
  // set_gcn_parameters copies exactly get_parameters_total_size() floats; reject any other
  // length instead of reading past the Java array (the model-side assert is gone in release).
  const jsize weights_len = env->GetArrayLength(weights);
  const int64_t expected_len = model_ptr->get_parameters_total_size();
  if (weights_len < 0 || static_cast<int64_t>(weights_len) != expected_len) {
    throw std::invalid_argument("weights has " + std::to_string(weights_len) +
      " elements but the model needs " + std::to_string(expected_len));
  }
  void* weights_cptr = env->GetPrimitiveArrayCritical(weights, &is_copy);
  ptrs->push_back(std::make_pair("weights", weights_cptr));
  model_ptr->set_gcn_parameters(weights_cptr, weights_len);
}

void gcn_set_grads(JNIEnv *env,
  angel::TorchModel *model_ptr,
  const std::vector<std::pair<std::string, void*>> &ptrs,
  jobject jparams) {
  using namespace angel;
  jarray weights = (jarray) jni_map_get(env, jparams, "weights");
  for (auto item : ptrs)
    if (item.first == "weights")
      model_ptr->set_gcn_gradients(item.second, env->GetArrayLength(weights));
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gcnBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_gcnBackward
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams, jboolean sparse) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr)

  try {
    HeapGraphArrays arrays(env, jparams);
    std::vector<torch::jit::IValue> inputs;
    gcn_add_parameters(env, &inputs, &arrays.ptrs, jparams, sparse);
    auto input_ptrs = arrays.ptrs;
#ifdef LIBTORCH_VERSION_LATEST
    align_heap_graph(ptr->method_schema("forward_"), env, jparams, inputs, input_ptrs);
#endif
    gcn_set_weights(env, ptr, &arrays.ptrs, jparams);
    at::Tensor targets;
    if (jni_map_contain(env, jparams, "targets")) {
      jboolean is_copy;
      jarray jtargets = (jarray) jni_map_get(env, jparams, "targets");
      void* data = env->GetPrimitiveArrayCritical(jtargets, &is_copy);
      arrays.ptrs.emplace_back("targets", data);
      targets = torch::from_blob(data, {env->GetArrayLength(jtargets)}, TORCH_OPTION_FLOAT);
    }
    ptr->zero_grad();
    auto loss = ptr->backward(inputs, targets);
    gcn_set_grads(env, ptr, arrays.ptrs, jparams);
    if (sparse && !set_grads(env, inputs, input_ptrs, jparams)) return 0.0f;
    return loss;
  } catch (const std::exception& error) {
    heap_graph_exception(env, error);
    return 0.0f;
  }
}

JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_gcnBackwardV2
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams, jboolean sparse) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr)

  try {
    HeapGraphArrays arrays(env, jparams);
    std::vector<torch::jit::IValue> inputs;
    gcn_add_parameters(env, &inputs, &arrays.ptrs, jparams, sparse, true);
    auto input_ptrs = arrays.ptrs;
#ifdef LIBTORCH_VERSION_LATEST
    align_heap_graph(ptr->method_schema("forward_"), env, jparams, inputs, input_ptrs);
#endif
    gcn_set_weights(env, ptr, &arrays.ptrs, jparams);
    at::Tensor targets;
    if (jni_map_contain(env, jparams, "targets")) {
      jboolean is_copy;
      jarray jtargets = (jarray) jni_map_get(env, jparams, "targets");
      void* data = env->GetPrimitiveArrayCritical(jtargets, &is_copy);
      arrays.ptrs.emplace_back("targets", data);
      targets = torch::from_blob(data, {env->GetArrayLength(jtargets)}, TORCH_OPTION_FLOAT);
    }
    ptr->zero_grad();
    auto loss = ptr->backward(inputs, targets);
    gcn_set_grads(env, ptr, arrays.ptrs, jparams);
    if (!set_grads(env, inputs, input_ptrs, jparams)) return 0.0f;
    return loss;
  } catch (const std::exception& error) {
    heap_graph_exception(env, error);
    return 0.0f;
  }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gatneBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_gatneBackward
        (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams, jboolean sparse) {
    using namespace angel;
    if (env->ExceptionCheck()) return 0.0f;
    try {
        if (jptr == 0) throw std::invalid_argument("null GATNE model pointer");
        gatne_heap_preflight(env, jparams, sparse);
        DEFINE_MODEL_PTR(angel::TorchModel, jptr)
        HeapGraphArrays arrays(env, jparams);
        std::vector<torch::jit::IValue> inputs;
        gcn_add_parameters(env, &inputs, &arrays.ptrs, jparams, sparse);
        if (!jni_map_contain(env, jparams, "batchIds") &&
            jni_map_contain(env, jparams, "feats_dense")) {
#ifdef LIBTORCH_VERSION_LATEST
            const auto& args = ptr->method_schema("forward_").arguments();
            for (const std::string& name : {std::string("batch_ids"), std::string("field_ids")}) {
                bool optional = false;
                for (const auto& arg : args) {
                    if (arg.name() == name && arg.default_value() && arg.default_value()->isNone())
                        optional = true;
                }
                if (!optional) throw std::invalid_argument("GATNE schema has no None default: " + name);
            }
#endif
            for (size_t i = 0; i < arrays.ptrs.size(); ++i) {
                if (arrays.ptrs[i].first == "feats_dense") {
                    inputs.insert(inputs.begin() + i, 2, torch::jit::IValue());
                    arrays.ptrs.insert(arrays.ptrs.begin() + i,
                        {{"batchIds", nullptr}, {"fieldIds", nullptr}});
                    break;
                }
            }
        }
        if (gatne_heap_length(env, jparams, "weights", "[F") != ptr->get_parameters_total_size())
            throw std::invalid_argument("GATNE weight length does not match model parameters");
        gcn_set_weights(env, ptr, &arrays.ptrs, jparams);

        jboolean is_copy;
        jarray jtargets = (jarray) jni_map_get(env, jparams, "dsts");
        void* data = env->GetPrimitiveArrayCritical(jtargets, &is_copy);
        arrays.ptrs.emplace_back("dsts", data);
        if (data == nullptr) throw std::runtime_error("cannot acquire GATNE dsts");
        auto dsts = torch::from_blob(data, {env->GetArrayLength(jtargets)}, TORCH_OPTION_INT64);
        ptr->zero_grad();
        auto loss = ptr->backward(inputs, dsts);
        gcn_set_grads(env, ptr, arrays.ptrs, jparams);
        if (!set_grads(env, inputs, arrays.ptrs, jparams)) return 0.0f;
        return loss;
    } catch (const std::exception& error) {
        heap_graph_exception(env, error);
        return 0.0f;
    } catch (...) {
        if (!env->ExceptionCheck())
            heap_graph_exception(env, std::runtime_error("unknown GATNE native failure"));
        return 0.0f;
    }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    transformerBackward
 * Signature: (JLjava/util/Map;)F
 */
JNIEXPORT jfloat JNICALL Java_com_tencent_angel_pytorch_Torch_transformerBackward
        (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
    using namespace angel;
    DEFINE_MODEL_PTR(angel::TorchModel, jptr)
    // build inputs
    std::vector<torch::jit::IValue> inputs;
    std::vector<std::pair<std::string, void*>> ptrs;

    // A native error must surface as a Java exception: an exception escaping a JNI frame
    // would terminate the executor, and the pinned arrays must be released either way.
    try {
        nlp_add_parameters(env, &inputs, &ptrs, jparams);
        gcn_set_weights(env, ptr, &ptrs, jparams);

        // get targets if defined
        at::Tensor targets; // undefined targets
        if (jni_map_contain(env, jparams, "targets")) {
            int batch_size = jni_map_get_int(env, jparams, "batch_size");
            int seq_len = jni_map_get_int(env, jparams, "seq_len");
            jboolean is_copy;
            jarray jtargets = (jarray) jni_map_get(env, jparams, "targets");
            void* jtargets_cptr = env->GetPrimitiveArrayCritical(jtargets, &is_copy);
            targets = torch::from_blob(jtargets_cptr, {batch_size, seq_len}, TORCH_OPTION_INT64);
            ptrs.push_back(std::make_pair("targets", jtargets_cptr));
        }

        ptr->zero_grad();
        auto loss = ptr->backward(inputs, targets);
        gcn_set_grads(env, ptr, ptrs, jparams);
        if (!set_grads(env, inputs, ptrs, jparams)) return 0.0f;

        release_array(env, ptrs, jparams);
        return loss;
    } catch (const std::exception& error) {
        release_array(env, ptrs, jparams);
        if (!env->ExceptionCheck()) heap_graph_exception(env, error);
        return 0.0f;
    } catch (...) {
        release_array(env, ptrs, jparams);
        if (!env->ExceptionCheck()) heap_graph_exception(env, std::runtime_error("unknown transformer native failure"));
        return 0.0f;
    }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    transformerPredict
 * Signature: (JLjava/lang/String;Ljava/util/Map;)Ljava/lang/Object;
 */
JNIEXPORT jobject JNICALL Java_com_tencent_angel_pytorch_Torch_transformerPredict
    (JNIEnv *env, jclass jcls, jlong jptr, jstring jmethod, jobject jparams) {
    using namespace angel;
    DEFINE_MODEL_PTR(angel::TorchModel, jptr)
    // build inputs
    std::vector<torch::jit::IValue> inputs;
    std::vector<std::pair<std::string, void*>> ptrs;
    const char* method = nullptr;

    try {
        nlp_add_parameters(env, &inputs, &ptrs, jparams);
        gcn_set_weights(env, ptr, &ptrs, jparams);

        method = env->GetStringUTFChars(jmethod, 0);
        if (method == nullptr) throw std::runtime_error("cannot read transformer method name");
        auto output = ptr->exec_method(method, inputs).toTensor();
        env->ReleaseStringUTFChars(jmethod, method);
        method = nullptr;

        jarray joutput;
        if (output.dtype().id() == caffe2::TypeIdentifier::Get<float>()) {
            joutput = env->NewFloatArray(output.numel());
            env->SetFloatArrayRegion((jfloatArray)joutput, 0, output.numel(), output.data<float>());
        } else if (output.dtype().id() == caffe2::TypeIdentifier::Get<int64_t>()) {
            joutput = env->NewLongArray(output.numel());
            env->SetLongArrayRegion((jlongArray)joutput, 0, output.numel(), output.data<int64_t>());
        } else
            throw std::logic_error("the dtype for predict should be float or int64");

        release_array(env, ptrs, jparams);
        return joutput;
    } catch (const std::exception& error) {
        if (method != nullptr) env->ReleaseStringUTFChars(jmethod, method);
        release_array(env, ptrs, jparams);
        if (!env->ExceptionCheck()) heap_graph_exception(env, error);
        return nullptr;
    } catch (...) {
        if (method != nullptr) env->ReleaseStringUTFChars(jmethod, method);
        release_array(env, ptrs, jparams);
        if (!env->ExceptionCheck()) heap_graph_exception(env, std::runtime_error("unknown transformer native failure"));
        return nullptr;
    }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gcnExecMethod
 * Signature: (JLjava/lang/String;Ljava/util/Map;Z)Ljava/lang/Object;
 */
JNIEXPORT jobject JNICALL Java_com_tencent_angel_pytorch_Torch_gcnExecMethod
  (JNIEnv *env, jclass jcls, jlong jptr, jstring jmethod, jobject jparams, jboolean sparse) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  const char* method = nullptr;
  try {
    HeapGraphArrays arrays(env, jparams);
    std::vector<torch::jit::IValue> inputs;
    gcn_add_parameters(env, &inputs, &arrays.ptrs, jparams, sparse);
    auto input_ptrs = arrays.ptrs;
    if (jmethod == nullptr) throw std::invalid_argument("null graph method name");
    method = env->GetStringUTFChars(jmethod, nullptr);
    if (method == nullptr) throw std::runtime_error("cannot read graph method name");
#ifdef LIBTORCH_VERSION_LATEST
    align_heap_graph(ptr->method_schema(method), env, jparams, inputs, input_ptrs);
#endif
    gcn_set_weights(env, ptr, &arrays.ptrs, jparams);
    auto output = ptr->exec_method(method, inputs).toTensor();
    env->ReleaseStringUTFChars(jmethod, method);
    method = nullptr;
    jarray joutput;
    if (output.dtype().id() == caffe2::TypeIdentifier::Get<float>()) {
      joutput = env->NewFloatArray(output.numel());
      env->SetFloatArrayRegion((jfloatArray)joutput, 0, output.numel(), output.data<float>());
    } else if (output.dtype().id() == caffe2::TypeIdentifier::Get<int64_t>()) {
      joutput = env->NewLongArray(output.numel());
      env->SetLongArrayRegion((jlongArray)joutput, 0, output.numel(), output.data<int64_t>());
    } else {
      throw std::logic_error("the dtype for predict should be float or int64");
    }
    return joutput;
  } catch (const std::exception& error) {
    if (method != nullptr) env->ReleaseStringUTFChars(jmethod, method);
    heap_graph_exception(env, error);
    return nullptr;
  }
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    setParameters
 * Signature: (J[F)V
 */
JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_setParameters
  (JNIEnv *env, jclass jcls, jlong jptr, jfloatArray jvals) {
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  jboolean is_copy;
  DEFINE_PRIMITIVE_ARRAY(jvals)
  int len = env->GetArrayLength(jvals);
  ptr->set_gcn_parameters(jvals_cptr, len);
  RELEASE_PRIMITIVE_ARRAY(jvals);
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getParameters
 * Signature: (J)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_getParameters
  (JNIEnv *env, jclass jcls, jlong jptr) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  std::vector<at::Tensor> tensors = ptr->get_parameters();
  int size = 0;
  for (auto const& t: tensors)
    size += t.size(0);

  jfloatArray array = env->NewFloatArray(size);

  int start = 0;
  for (auto const& t: tensors) {
    env->SetFloatArrayRegion(array, start, t.size(0), t.data<float>());
    start += t.size(0);
  }

  return array;
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    getMatsParameters
 * Signature: (J)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_tencent_angel_pytorch_Torch_getMatsParameters
  (JNIEnv *env, jclass jcls, jlong jptr) {
   using namespace angel;
   DEFINE_MODEL_PTR(angel::TorchModel, jptr);
   std::vector<at::Tensor> tensors = ptr->get_mats_parameters();
   int size = 0;
   for (auto const& t: tensors)
     size += t.size(0);

   jfloatArray array = env->NewFloatArray(size);

   int start = 0;
   for (auto const& t: tensors) {
     env->SetFloatArrayRegion(array, start, static_cast<jsize>(t.size(0)), t.data_ptr<float>());
     start += t.size(0);
   }
   return array;
}


/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    gcnSave
 * Signature: (JLjava/util/Map;)V
 */
JNIEXPORT void JNICALL Java_com_tencent_angel_pytorch_Torch_gcnSave
  (JNIEnv *env, jclass jcls, jlong jptr, jobject jparams) {
  using namespace angel;
  DEFINE_MODEL_PTR(angel::TorchModel, jptr);
  std::vector<std::pair<std::string, void *>> ptrs;
  gcn_set_weights(env, ptr, &ptrs, jparams);
  jstring jpath = (jstring) jni_map_get(env, jparams, "path");
  const char* path = env->GetStringUTFChars(jpath, 0);
  ptr->save(path);
  env->ReleaseStringUTFChars(jpath, path);
  release_array(env, ptrs, jparams);
}

/*
 * Class:     com_tencent_angel_pytorch_Torch
 * Method:    nativeMemStats
 * Signature: ()Ljava/lang/String;
 */
JNIEXPORT jstring JNICALL Java_com_tencent_angel_pytorch_Torch_nativeMemStats
  (JNIEnv *env, jclass jcls) {
  std::string stats = angel::nativeMemStats();
  return env->NewStringUTF(stats.c_str());
}
