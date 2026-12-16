#include "bev_scatter_plugin.hpp"

#include <cstring>
#include <exception>

namespace aegis_bev {
namespace {

constexpr char const* kPluginName = "BevScatterPluginV3";
constexpr char const* kPluginVersion = "1";

float read_float_field(const nvinfer1::PluginField& f) {
    if (f.type == nvinfer1::PluginFieldType::kFLOAT64) {
        return static_cast<float>(*static_cast<double const*>(f.data));
    }
    return *static_cast<float const*>(f.data);
}

int32_t read_int_field(const nvinfer1::PluginField& f) {
    if (f.type == nvinfer1::PluginFieldType::kINT64) {
        return static_cast<int32_t>(*static_cast<int64_t const*>(f.data));
    }
    return *static_cast<int32_t const*>(f.data);
}

// Inputs:
//   0: encoded_pts       (B, N, C)        FP16 or FP32
//   1: points_xyzi       (B, N, 4)        FP32
//   2: point_valid_mask  (B, N)           BOOL (uint8)
//   3: cam_mu            (B, C, Hf, Wf)   FP16 or FP32
//   4: cam_log_var       (B, C, Hf, Wf)   FP16 or FP32
//   5: T_cam_from_lidar  (B, 4, 4)        FP32 (live online se(3) extrinsics)
//   6: K_cam             (B, 3, 3)        FP32
// Outputs:
//   0: lidar_bev_raw     (B, C, H, W)     FP16 or FP32
//   1: cam_bev_mu        (B, C, H, W)     FP16 or FP32
//   2: cam_bev_log_var   (B, C, H, W)     FP16 or FP32
//   3: pillar_hit_mask   (B, 1, H, W)     FP16 or FP32
//   4: in_frustum_mask   (B, 1, H, W)     FP16 or FP32
constexpr int32_t kNbInputs = 7;
constexpr int32_t kNbOutputs = 5;

size_t compute_workspace_bytes(int32_t batch_size, int32_t grid_h, int32_t grid_w, int32_t channels) {
    const size_t cells = static_cast<size_t>(batch_size) * static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
    // FP32 accumulators: feat_sum[cells * C], z_sum[cells], hit_cnt[cells]
    return (cells * static_cast<size_t>(channels) + 2 * cells) * sizeof(float);
}

}  // namespace

BevScatterPluginV3::BevScatterPluginV3(std::string name, BevScatterParams params)
    : mName(std::move(name)), mParams(params) {}

nvinfer1::IPluginCapability* BevScatterPluginV3::getCapabilityInterface(
    nvinfer1::PluginCapabilityType type
) noexcept {
    if (type == nvinfer1::PluginCapabilityType::kCORE) {
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
    }
    if (type == nvinfer1::PluginCapabilityType::kBUILD) {
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
    }
    if (type == nvinfer1::PluginCapabilityType::kRUNTIME) {
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    }
    return nullptr;
}

nvinfer1::IPluginV3* BevScatterPluginV3::clone() noexcept {
    try {
        auto* copy = new BevScatterPluginV3(mName, mParams);
        copy->setPluginNamespace(mNamespace.c_str());
        return copy;
    } catch (...) {
        return nullptr;
    }
}

char const* BevScatterPluginV3::getPluginName() const noexcept { return kPluginName; }
char const* BevScatterPluginV3::getPluginVersion() const noexcept { return kPluginVersion; }
char const* BevScatterPluginV3::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
void BevScatterPluginV3::setPluginNamespace(char const* pluginNamespace) noexcept {
    mNamespace = pluginNamespace ? pluginNamespace : "";
}

int32_t BevScatterPluginV3::getNbOutputs() const noexcept { return kNbOutputs; }

int32_t BevScatterPluginV3::configurePlugin(
    nvinfer1::DynamicPluginTensorDesc const* /*in*/,
    int32_t nbInputs,
    nvinfer1::DynamicPluginTensorDesc const* /*out*/,
    int32_t nbOutputs
) noexcept {
    return (nbInputs == kNbInputs && nbOutputs == kNbOutputs) ? 0 : -1;
}

bool BevScatterPluginV3::supportsFormatCombination(
    int32_t pos,
    nvinfer1::DynamicPluginTensorDesc const* inOut,
    int32_t nbInputs,
    int32_t nbOutputs
) noexcept {
    if (nbInputs != kNbInputs || nbOutputs != kNbOutputs) {
        return false;
    }
    const auto& desc = inOut[pos].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) {
        return false;
    }
    // Input 1 (points_xyzi), Input 5 (T_cam_from_lidar), Input 6 (K_cam) are always FP32
    if (pos == 1 || pos == 5 || pos == 6) {
        return desc.type == nvinfer1::DataType::kFLOAT;
    }
    // Input 2 (point_valid_mask) is BOOL
    if (pos == 2) {
        return desc.type == nvinfer1::DataType::kBOOL;
    }
    // Input 0 (encoded_pts) drives the shared feature precision (FP16 or FP32)
    if (pos == 0) {
        return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
    }
    // Inputs 3,4 and all 5 outputs must match Input 0's precision (FP16 or FP32)
    const auto feat_type = inOut[0].desc.type;
    return desc.type == feat_type;
}

int32_t BevScatterPluginV3::getOutputDataTypes(
    nvinfer1::DataType* outputTypes,
    int32_t nbOutputs,
    nvinfer1::DataType const* inputTypes,
    int32_t nbInputs
) const noexcept {
    if (nbInputs != kNbInputs || nbOutputs != kNbOutputs || !outputTypes || !inputTypes) {
        return -1;
    }
    for (int32_t i = 0; i < nbOutputs; ++i) {
        outputTypes[i] = inputTypes[0];
    }
    return 0;
}

int32_t BevScatterPluginV3::getOutputShapes(
    nvinfer1::DimsExprs const* inputs,
    int32_t nbInputs,
    nvinfer1::DimsExprs const* /*shapeInputs*/,
    int32_t /*nbShapeInputs*/,
    nvinfer1::DimsExprs* outputs,
    int32_t nbOutputs,
    nvinfer1::IExprBuilder& exprBuilder
) noexcept {
    if (nbInputs != kNbInputs || nbOutputs != kNbOutputs) {
        return -1;
    }
    // inputs[0]: (B, N, C)
    const auto* B = inputs[0].d[0];
    const auto* C = inputs[0].d[2];
    const auto* one = exprBuilder.constant(1);
    const auto* H = exprBuilder.constant(mParams.grid_h);
    const auto* W = exprBuilder.constant(mParams.grid_w);

    for (int32_t i = 0; i < 3; ++i) {
        outputs[i].nbDims = 4;
        outputs[i].d[0] = B;
        outputs[i].d[1] = C;
        outputs[i].d[2] = H;
        outputs[i].d[3] = W;
    }
    for (int32_t i = 3; i < 5; ++i) {
        outputs[i].nbDims = 4;
        outputs[i].d[0] = B;
        outputs[i].d[1] = one;
        outputs[i].d[2] = H;
        outputs[i].d[3] = W;
    }
    return 0;
}

size_t BevScatterPluginV3::getWorkspaceSize(
    nvinfer1::DynamicPluginTensorDesc const* inputs,
    int32_t nbInputs,
    nvinfer1::DynamicPluginTensorDesc const* /*outputs*/,
    int32_t /*nbOutputs*/
) const noexcept {
    if (nbInputs != kNbInputs) {
        return 0;
    }
    int32_t max_b = inputs[0].max.d[0];
    int32_t channels = inputs[0].max.d[2];
    if (max_b <= 0) max_b = 1;
    if (channels <= 0) channels = 64;
    return compute_workspace_bytes(max_b, mParams.grid_h, mParams.grid_w, channels);
}

int32_t BevScatterPluginV3::onShapeChange(
    nvinfer1::PluginTensorDesc const* /*in*/,
    int32_t nbInputs,
    nvinfer1::PluginTensorDesc const* /*out*/,
    int32_t nbOutputs
) noexcept {
    return (nbInputs == kNbInputs && nbOutputs == kNbOutputs) ? 0 : -1;
}

int32_t BevScatterPluginV3::enqueue(
    nvinfer1::PluginTensorDesc const* inputDesc,
    nvinfer1::PluginTensorDesc const* /*outputDesc*/,
    void const* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream
) noexcept {
    const int32_t B = inputDesc[0].dims.d[0];
    const int32_t N = inputDesc[0].dims.d[1];
    const int32_t C = inputDesc[0].dims.d[2];
    const int32_t Hf = inputDesc[3].dims.d[2];
    const int32_t Wf = inputDesc[3].dims.d[3];
    const bool is_fp16 = (inputDesc[0].type == nvinfer1::DataType::kHALF);

    const cudaError_t err = launch_bev_scatter_and_frustum(
        inputs[0],
        static_cast<const float*>(inputs[1]),
        static_cast<const uint8_t*>(inputs[2]),
        inputs[3],
        inputs[4],
        static_cast<const float*>(inputs[5]),
        static_cast<const float*>(inputs[6]),
        outputs[0],
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        workspace,
        B,
        N,
        C,
        Hf,
        Wf,
        mParams,
        is_fp16,
        stream
    );
    return (err == cudaSuccess) ? 0 : -1;
}

nvinfer1::IPluginV3* BevScatterPluginV3::attachToContext(
    nvinfer1::IPluginResourceContext* /*context*/
) noexcept {
    return clone();
}

nvinfer1::PluginFieldCollection const* BevScatterPluginV3::getFieldsToSerialize() noexcept {
    mPluginFields.clear();
    mPluginFields.emplace_back("x_min", &mParams.x_min, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("x_max", &mParams.x_max, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("y_min", &mParams.y_min, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("y_max", &mParams.y_max, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("z_min", &mParams.z_min, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("z_max", &mParams.z_max, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("resolution", &mParams.resolution, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("grid_h", &mParams.grid_h, nvinfer1::PluginFieldType::kINT32, 1);
    mPluginFields.emplace_back("grid_w", &mParams.grid_w, nvinfer1::PluginFieldType::kINT32, 1);
    mPluginFields.emplace_back("image_h", &mParams.image_h, nvinfer1::PluginFieldType::kINT32, 1);
    mPluginFields.emplace_back("image_w", &mParams.image_w, nvinfer1::PluginFieldType::kINT32, 1);
    mPluginFields.emplace_back("default_ground_z", &mParams.default_ground_z, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mPluginFields.emplace_back("log_var_max", &mParams.log_var_max, nvinfer1::PluginFieldType::kFLOAT32, 1);

    mFieldCollection.nbFields = static_cast<int32_t>(mPluginFields.size());
    mFieldCollection.fields = mPluginFields.data();
    return &mFieldCollection;
}

// --- Creator ---

BevScatterPluginV3Creator::BevScatterPluginV3Creator() {
    mFieldAttrs.emplace_back("x_min", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("x_max", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("y_min", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("y_max", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("z_min", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("z_max", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("resolution", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("grid_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1);
    mFieldAttrs.emplace_back("grid_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1);
    mFieldAttrs.emplace_back("image_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1);
    mFieldAttrs.emplace_back("image_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1);
    mFieldAttrs.emplace_back("default_ground_z", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);
    mFieldAttrs.emplace_back("log_var_max", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1);

    mFieldCollection.nbFields = static_cast<int32_t>(mFieldAttrs.size());
    mFieldCollection.fields = mFieldAttrs.data();
}

char const* BevScatterPluginV3Creator::getPluginName() const noexcept { return kPluginName; }
char const* BevScatterPluginV3Creator::getPluginVersion() const noexcept { return kPluginVersion; }
char const* BevScatterPluginV3Creator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
void BevScatterPluginV3Creator::setPluginNamespace(char const* pluginNamespace) noexcept {
    mNamespace = pluginNamespace ? pluginNamespace : "";
}
nvinfer1::PluginFieldCollection const* BevScatterPluginV3Creator::getFieldNames() noexcept {
    return &mFieldCollection;
}

nvinfer1::IPluginV3* BevScatterPluginV3Creator::createPlugin(
    char const* name,
    nvinfer1::PluginFieldCollection const* fc,
    nvinfer1::TensorRTPhase /*phase*/
) noexcept {
    try {
        BevScatterParams params;
        if (fc && fc->fields) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                const auto& f = fc->fields[i];
                if (!f.name || !f.data) continue;
                if (std::strcmp(f.name, "x_min") == 0) params.x_min = read_float_field(f);
                else if (std::strcmp(f.name, "x_max") == 0) params.x_max = read_float_field(f);
                else if (std::strcmp(f.name, "y_min") == 0) params.y_min = read_float_field(f);
                else if (std::strcmp(f.name, "y_max") == 0) params.y_max = read_float_field(f);
                else if (std::strcmp(f.name, "z_min") == 0) params.z_min = read_float_field(f);
                else if (std::strcmp(f.name, "z_max") == 0) params.z_max = read_float_field(f);
                else if (std::strcmp(f.name, "resolution") == 0) params.resolution = read_float_field(f);
                else if (std::strcmp(f.name, "grid_h") == 0) params.grid_h = read_int_field(f);
                else if (std::strcmp(f.name, "grid_w") == 0) params.grid_w = read_int_field(f);
                else if (std::strcmp(f.name, "image_h") == 0) params.image_h = read_int_field(f);
                else if (std::strcmp(f.name, "image_w") == 0) params.image_w = read_int_field(f);
                else if (std::strcmp(f.name, "default_ground_z") == 0) params.default_ground_z = read_float_field(f);
                else if (std::strcmp(f.name, "log_var_max") == 0) params.log_var_max = read_float_field(f);
            }
        }
        auto* plugin = new BevScatterPluginV3(name ? name : kPluginName, params);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    } catch (...) {
        return nullptr;
    }
}

REGISTER_TENSORRT_PLUGIN(BevScatterPluginV3Creator);

void register_aegis_plugins() noexcept {
    static BevScatterPluginV3Creator s_creator_default;
    static BevScatterPluginV3Creator s_creator_aegis;
    static bool s_registered = false;
    if (!s_registered) {
        s_creator_default.setPluginNamespace("");
        s_creator_aegis.setPluginNamespace("aegis");
        if (auto* reg = getPluginRegistry()) {
            if (reg->getCreator(kPluginName, kPluginVersion, "") == nullptr) {
                reg->registerCreator(s_creator_default, "");
            }
            if (reg->getCreator(kPluginName, kPluginVersion, "aegis") == nullptr) {
                reg->registerCreator(s_creator_aegis, "aegis");
            }
        }
        s_registered = true;
    }
}

}  // namespace aegis_bev
