#pragma once

struct StableImplicitPlan {
  using Descriptor = cudnnBackendDescriptor_t;
  Library& lib;
  cudnnHandle_t handle;
  std::vector<Descriptor> descriptors;
  Descriptor plan = nullptr;
  Descriptor pack = nullptr;
  int64_t workspace_bytes = 0;
  StableImplicitPlan(Library& library, cudnnHandle_t owner) : lib(library), handle(owner) {}
  ~StableImplicitPlan() {
    for (auto iterator = descriptors.rbegin(); iterator != descriptors.rend(); ++iterator)
      lib.cudnnBackendDestroyDescriptor_fn(*iterator);
  }
Descriptor make(cudnnBackendDescriptorType_t type) {
  Descriptor descriptor;
  ck(lib.cudnnBackendCreateDescriptor_fn(type, &descriptor));
  descriptors.push_back(descriptor);
  return descriptor;
}
void set(Descriptor descriptor, cudnnBackendAttributeName_t attribute,
         cudnnBackendAttributeType_t type, int64_t count, const void* value) {
  ck(lib.cudnnBackendSetAttribute_fn(descriptor, attribute, type, count, value));
}
void finish(Descriptor descriptor) { ck(lib.cudnnBackendFinalize_fn(descriptor)); }
Descriptor tensor(int64_t id, std::vector<int64_t> dimensions) {
  auto descriptor = make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
  int64_t strides[5], alignment = 16;
  strides[1] = 1;
  strides[4] = dimensions[1];
  strides[3] = strides[4] * dimensions[4];
  strides[2] = strides[3] * dimensions[3];
  strides[0] = strides[2] * dimensions[2];
  cudnnDataType_t type = CUDNN_DATA_BFLOAT16;
  set(descriptor, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &type);
  set(descriptor, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 5, dimensions.data());
  set(descriptor, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 5, strides);
  set(descriptor, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &id);
  set(descriptor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
  finish(descriptor);
  return descriptor;
}

  void prepare(const int* xd, const int* wd, const int* yd, const int* steps, uint64_t limit) {
  auto input_descriptor = tensor(1, std::vector<int64_t>(xd, xd + 5));
  auto weight_descriptor = tensor(2, std::vector<int64_t>(wd, wd + 5));
  auto output_descriptor = tensor(3, std::vector<int64_t>(yd, yd + 5));
  auto convolution = make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
  int64_t spatial = 3, padding[3] = {}, stride[3], dilation[3] = {1,1,1};
  for (int axis = 0; axis < 3; ++axis) stride[axis] = steps[axis];
  set(convolution, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &type);
  set(convolution, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode);
  set(convolution, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &spatial);
  set(convolution, CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, 3, dilation);
  set(convolution, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, 3, stride);
  set(convolution, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, 3, padding);
  set(convolution, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, 3, padding);
  finish(convolution);
  auto operation = make(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
  float one = 1, zero = 0;
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &input_descriptor);
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &weight_descriptor);
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &output_descriptor);
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &convolution);
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1, &one);
  set(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 1, &zero);
  finish(operation);
  auto graph = make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
  set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation);
  finish(graph);
  auto heuristic = make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);

    cudnnBackendHeurMode_t heuristic_mode = CUDNN_HEUR_MODE_FALLBACK;
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &heuristic_mode);
    finish(heuristic);
    int64_t count = 0;
    ck(lib.cudnnBackendGetAttribute_fn(heuristic, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr));
    if (count <= 0 || count > 128)
      throw Failure(APXINF_STATUS_UNSUPPORTED, "Conv3d has no stable implicit GEMM configuration");
    std::vector<Descriptor> configurations(count);
    for (auto& configuration : configurations) configuration = make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    ck(lib.cudnnBackendGetAttribute_fn(heuristic, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, configurations.data()));
    for (int64_t index = 0; index < count; ++index) {
      try {
        auto engine = make(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
        int64_t returned = 0;
        ck(lib.cudnnBackendGetAttribute_fn(configurations[index], CUDNN_ATTR_ENGINECFG_ENGINE,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &returned, &engine));
        cudnnBackendNumericalNote_t notes[32];
        ck(lib.cudnnBackendGetAttribute_fn(engine, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
            CUDNN_TYPE_NUMERICAL_NOTE, 32, &returned, notes));
        bool compatible = true;
        for (int64_t note = 0; note < returned; ++note)
          compatible &= notes[note] != CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC &&
              notes[note] != CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS &&
              notes[note] != CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION;
        if (!compatible) continue;
        auto candidate = make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
        set(candidate, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
        set(candidate, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            1, &configurations[index]);
        finish(candidate);
        int64_t bytes = 0;
        ck(lib.cudnnBackendGetAttribute_fn(candidate, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
            CUDNN_TYPE_INT64, 1, &returned, &bytes));
        if (returned == 1 && bytes >= 0 && static_cast<uint64_t>(bytes) <= limit) {
          plan = candidate;
          workspace_bytes = bytes;
          return;
        }
      } catch (const Failure& failure) {
        if (failure.status == APXINF_STATUS_CUDA_ERROR) throw;
      }
    }
    throw Failure(APXINF_STATUS_UNSUPPORTED, "no compatible stable implicit Conv3d plan");
  }
  void bind(void* input, void* weight, void* output, void* workspace) {
    pack = make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    void* pointers[] = {input, weight, output};
    int64_t ids[] = {1, 2, 3};
    set(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, ids);
    set(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, pointers);
    set(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace);
    finish(pack);
  }
  void enqueue() { ck(lib.cudnnBackendExecute_fn(handle, plan, pack)); }
};

