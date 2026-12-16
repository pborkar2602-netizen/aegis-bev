#pragma once

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace aegis_bev {

struct BevScatterParams {
    float x_min = -25.6f;
    float x_max = 25.6f;
    float y_min = -25.6f;
    float y_max = 25.6f;
    float z_min = -3.0f;
    float z_max = 2.0f;
    float resolution = 0.20f;
    int32_t grid_h = 256;
    int32_t grid_w = 256;
    int32_t image_h = 480;
    int32_t image_w = 640;
    float default_ground_z = -0.8f;
    float log_var_max = 6.0f;
};

// CUDA launcher implemented in bev_scatter_kernel.cu
cudaError_t launch_bev_scatter_and_frustum(
    const void* encoded_pts,
    const float* points_xyzi,
    const uint8_t* point_valid_mask,
    const void* cam_mu,
    const void* cam_log_var,
    const float* T_cam_from_lidar,
    const float* K_cam,
    void* lidar_bev_out,
    void* cam_bev_mu_out,
    void* cam_bev_log_var_out,
    void* pillar_hit_mask_out,
    void* in_frustum_mask_out,
    void* workspace,
    int32_t batch_size,
    int32_t num_points,
    int32_t channels,
    int32_t feat_h,
    int32_t feat_w,
    const BevScatterParams& params,
    bool is_fp16,
    cudaStream_t stream
);

class BevScatterPluginV3 final : public nvinfer1::IPluginV3,
                                  public nvinfer1::IPluginV3OneCore,
                                  public nvinfer1::IPluginV3OneBuild,
                                  public nvinfer1::IPluginV3OneRuntime {
public:
    BevScatterPluginV3(std::string name, BevScatterParams params);
    ~BevScatterPluginV3() override = default;

    // IPluginV3
    nvinfer1::IPluginCapability* getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override;
    nvinfer1::IPluginV3* clone() noexcept override;

    // IPluginV3OneCore
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;

    // IPluginV3OneBuild
    int32_t getNbOutputs() const noexcept override;
    int32_t configurePlugin(
        nvinfer1::DynamicPluginTensorDesc const* in,
        int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* out,
        int32_t nbOutputs
    ) noexcept override;
    bool supportsFormatCombination(
        int32_t pos,
        nvinfer1::DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs,
        int32_t nbOutputs
    ) noexcept override;
    int32_t getOutputDataTypes(
        nvinfer1::DataType* outputTypes,
        int32_t nbOutputs,
        nvinfer1::DataType const* inputTypes,
        int32_t nbInputs
    ) const noexcept override;
    int32_t getOutputShapes(
        nvinfer1::DimsExprs const* inputs,
        int32_t nbInputs,
        nvinfer1::DimsExprs const* shapeInputs,
        int32_t nbShapeInputs,
        nvinfer1::DimsExprs* outputs,
        int32_t nbOutputs,
        nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override;
    size_t getWorkspaceSize(
        nvinfer1::DynamicPluginTensorDesc const* inputs,
        int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* outputs,
        int32_t nbOutputs
    ) const noexcept override;

    // IPluginV3OneRuntime
    int32_t onShapeChange(
        nvinfer1::PluginTensorDesc const* in,
        int32_t nbInputs,
        nvinfer1::PluginTensorDesc const* out,
        int32_t nbOutputs
    ) noexcept override;
    int32_t enqueue(
        nvinfer1::PluginTensorDesc const* inputDesc,
        nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream
    ) noexcept override;
    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext* context) noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

private:
    std::string mName;
    std::string mNamespace;
    BevScatterParams mParams;

    // Persistent backing storage for TensorRT 10 attribute-based serialization
    std::vector<nvinfer1::PluginField> mPluginFields;
    nvinfer1::PluginFieldCollection mFieldCollection{};
};

class BevScatterPluginV3Creator final : public nvinfer1::IPluginCreatorV3One {
public:
    BevScatterPluginV3Creator();
    ~BevScatterPluginV3Creator() override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override;
    nvinfer1::IPluginV3* createPlugin(
        char const* name,
        nvinfer1::PluginFieldCollection const* fc,
        nvinfer1::TensorRTPhase phase
    ) noexcept override;

private:
    std::string mNamespace;
    std::vector<nvinfer1::PluginField> mFieldAttrs;
    nvinfer1::PluginFieldCollection mFieldCollection{};
};

// Explicit symbol to prevent Linux --as-needed linkers from dropping libbev_scatter_plugin.so
void register_aegis_plugins() noexcept;

}  // namespace aegis_bev
