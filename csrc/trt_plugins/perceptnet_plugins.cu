// PerceptNet's TensorRT plugins (plan P3), built into libperceptnet_trt_plugins.so by build.sh.
//
// TensorRT loads the library at runtime (IPluginRegistry::loadLibrary, from Python
// tensorrt.get_plugin_registry().load_library) and calls its two exported functions:
// getCreators(), which lists the plugin creators, and setLoggerFinder(). Plugins implement the
// IPluginV3 interfaces (IPluginV3OneCore / Build / Runtime) of TensorRT 10 and later.
//
// Plugins: perceptnet::Scale (y = scale * x; the P3.0 toolchain spike), perceptnet::Pillarize
// (points -> pillars, pillarize.cu), perceptnet::PillarFeatureScatter (pillars -> BEV canvas,
// pfn_scatter.cu), perceptnet::AnchorTopK (head maps -> decoded candidates) and
// perceptnet::RotatedNMSGather (candidates -> kept detections and their BEV features;
// postprocess.cu).

#include "pillarize.cuh"

#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <vector>

using namespace nvinfer1;

namespace perceptnet
{
IPluginCreatorInterface* pillarFeatureScatterCreator(); // pfn_scatter.cu
IPluginCreatorInterface* anchorTopKCreator();           // postprocess.cu
IPluginCreatorInterface* rotatedNmsGatherCreator();     // postprocess.cu

namespace
{
constexpr char const* kNamespace = "perceptnet";
constexpr char const* kScaleName = "Scale";
constexpr char const* kScaleVersion = "1";

template <typename T>
__global__ void scaleKernel(T const* x, T* y, int64_t n, float scale)
{
    int64_t const i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n)
    {
        y[i] = static_cast<T>(static_cast<float>(x[i]) * scale);
    }
}

int64_t volume(Dims const& d)
{
    int64_t n = 1;
    for (int32_t i = 0; i < d.nbDims; ++i)
    {
        n *= d.d[i];
    }
    return n;
}
} // namespace

class ScalePlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit ScalePlugin(float scale)
        : mScale(scale)
    {
        initFields();
    }

    ScalePlugin(ScalePlugin const& other)
        : mScale(other.mScale)
    {
        initFields(); // the field list points into this object, never the other one
    }

    // IPluginV3
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        switch (type)
        {
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        }
        return nullptr;
    }

    IPluginV3* clone() noexcept override
    {
        try
        {
            return new ScalePlugin(*this);
        }
        catch (...)
        {
            return nullptr;
        }
    }

    // IPluginV3OneCore
    AsciiChar const* getPluginName() const noexcept override { return kScaleName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kScaleVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

    // IPluginV3OneBuild
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t, DataType const* inputTypes, int32_t) const noexcept override
    {
        outputTypes[0] = inputTypes[0];
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t, DimsExprs const*, int32_t, DimsExprs* outputs, int32_t,
        IExprBuilder&) noexcept override
    {
        outputs[0] = inputs[0];
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t, int32_t) noexcept override
    {
        PluginTensorDesc const& d = inOut[pos].desc;
        bool const ok = d.format == TensorFormat::kLINEAR && (d.type == DataType::kFLOAT || d.type == DataType::kHALF);
        return pos == 0 ? ok : ok && d.type == inOut[0].desc.type;
    }

    int32_t getNbOutputs() const noexcept override { return 1; }

    // IPluginV3OneRuntime
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        int64_t const n = volume(inputDesc[0].dims);
        if (n == 0)
        {
            return 0;
        }
        int32_t const threads = 256;
        auto const blocks = static_cast<unsigned int>((n + threads - 1) / threads);
        if (inputDesc[0].type == DataType::kFLOAT)
        {
            scaleKernel<<<blocks, threads, 0, stream>>>(
                static_cast<float const*>(inputs[0]), static_cast<float*>(outputs[0]), n, mScale);
        }
        else
        {
            scaleKernel<<<blocks, threads, 0, stream>>>(
                static_cast<__half const*>(inputs[0]), static_cast<__half*>(outputs[0]), n, mScale);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mFieldCollection; }

private:
    void initFields()
    {
        mFields.clear();
        mFields.emplace_back("scale", &mScale, PluginFieldType::kFLOAT32, 1);
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    float mScale;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldCollection{};
};

class ScalePluginCreator : public IPluginCreatorV3One
{
public:
    ScalePluginCreator()
    {
        mFields.emplace_back("scale", nullptr, PluginFieldType::kFLOAT32, 1);
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    AsciiChar const* getPluginName() const noexcept override { return kScaleName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kScaleVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFieldCollection; }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        float scale = 1.F;
        for (int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i)
        {
            PluginField const& f = fc->fields[i];
            if (std::strcmp(f.name, "scale") == 0 && f.data != nullptr && f.type == PluginFieldType::kFLOAT32)
            {
                scale = *static_cast<float const*>(f.data);
            }
        }
        try
        {
            return new ScalePlugin(scale);
        }
        catch (...)
        {
            return nullptr;
        }
    }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldCollection{};
};
} // namespace perceptnet

// The library's entry points (TensorRT's plugin-library contract, as in its own plugin/vc/vfcCommon.cpp).
// TENSORRTAPI exports only when TensorRT builds itself, and this library hides everything else.
#define PERCEPTNET_EXPORT __attribute__((visibility("default")))

extern "C" PERCEPTNET_EXPORT IPluginCreatorInterface* const* getCreators(int32_t& nbCreators)
{
    static perceptnet::ScalePluginCreator sScale;
    static perceptnet::PillarizePluginCreator sPillarize;
    static IPluginCreatorInterface* const kCreators[] = {&sScale, &sPillarize, perceptnet::pillarFeatureScatterCreator(),
        perceptnet::anchorTopKCreator(), perceptnet::rotatedNmsGatherCreator()};
    nbCreators = static_cast<int32_t>(sizeof(kCreators) / sizeof(kCreators[0]));
    return kCreators;
}

extern "C" PERCEPTNET_EXPORT void setLoggerFinder(ILoggerFinder*) {}
