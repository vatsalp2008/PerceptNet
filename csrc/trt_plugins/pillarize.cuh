// perceptnet::Pillarize (plan P3.2, ADR-010): points -> pillars on the GPU, no host synchronization.
//
// Inputs:  points (N, 4) float32, padded to the capacity N; n_points (1,) int32, the real ones.
// Outputs: order (N,) int32       point indices sorted by BEV cell (stable: input order within a
//                                 cell); points outside the range or past n_points come last
//          coords (P, 2) int32    (iy, ix) of each pillar, -1 past n_pillars
//          start (P,) int32       where each pillar's points begin in `order`
//          count (P,) int32       points kept per pillar (at most max_points: the first ones)
//          n_pillars (1,) int32
// Pillars are in cell order. With more than P = max_pillars, the P with the most points are
// kept (counts capped at max_points), equal counts by lower cell index; exactly
// perceptnet/optimization/plugin_reference.py's pillarize. The work has a fixed size whatever
// the cloud, so the plugin can be captured in a CUDA graph.
#pragma once

#include <NvInferRuntime.h>

#include <vector>

namespace perceptnet
{

struct PillarizeParams
{
    float range[6]{};   // x0 y0 z0 x1 y1 z1
    float voxel[2]{};   // vx vy
    int32_t nx{0};
    int32_t ny{0};
    int32_t maxPoints{0};
    int32_t maxPillars{0};
};

class PillarizePlugin : public nvinfer1::IPluginV3, public nvinfer1::IPluginV3OneCore,
                        public nvinfer1::IPluginV3OneBuild, public nvinfer1::IPluginV3OneRuntime
{
public:
    explicit PillarizePlugin(PillarizeParams const& p);
    PillarizePlugin(PillarizePlugin const& other);

    nvinfer1::IPluginCapability* getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override;
    nvinfer1::IPluginV3* clone() noexcept override;

    nvinfer1::AsciiChar const* getPluginName() const noexcept override;
    nvinfer1::AsciiChar const* getPluginVersion() const noexcept override;
    nvinfer1::AsciiChar const* getPluginNamespace() const noexcept override;

    int32_t configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs, nvinfer1::DataType const* inputTypes,
        int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(nvinfer1::DimsExprs const* inputs, int32_t nbInputs, nvinfer1::DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs, int32_t nbOutputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, nvinfer1::DynamicPluginTensorDesc const* inOut, int32_t nbInputs,
        int32_t nbOutputs) noexcept override;
    int32_t getNbOutputs() const noexcept override;
    size_t getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in, int32_t nbInputs, nvinfer1::PluginTensorDesc const* out,
        int32_t nbOutputs) noexcept override;
    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc, nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;
    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext* context) noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

private:
    void initFields();

    PillarizeParams mP;
    std::vector<nvinfer1::PluginField> mFields;
    nvinfer1::PluginFieldCollection mFieldCollection{};
};

class PillarizePluginCreator : public nvinfer1::IPluginCreatorV3One
{
public:
    PillarizePluginCreator();
    nvinfer1::AsciiChar const* getPluginName() const noexcept override;
    nvinfer1::AsciiChar const* getPluginVersion() const noexcept override;
    nvinfer1::AsciiChar const* getPluginNamespace() const noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override;
    nvinfer1::IPluginV3* createPlugin(nvinfer1::AsciiChar const* name, nvinfer1::PluginFieldCollection const* fc,
        nvinfer1::TensorRTPhase phase) noexcept override;

private:
    std::vector<nvinfer1::PluginField> mFields;
    nvinfer1::PluginFieldCollection mFieldCollection{};
};

} // namespace perceptnet
