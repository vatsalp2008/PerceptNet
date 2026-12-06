// perceptnet::PillarFeatureScatter (plan P3.2, ADR-010): the pillar feature net and the scatter onto
// the BEV canvas, from perceptnet::Pillarize's outputs.
//
// Inputs:  points (N, 4) f32 · order (N,) · coords (P, 2) · start (P,) · count (P,) · n_pillars (1,)
//          (int32, Pillarize's outputs) · weight (C, F) f32 · bias (C,) f32: the linear layer with
//          BatchNorm folded in (plugin_reference.fold_pfn), as constant tensors of the network.
// Output:  canvas (1, C, ny, nx) f32, zero where there is no pillar.
// Per pillar (one block, one thread per channel): the F point features of the reference
// (x, y, z, i, offsets from the pillar's point mean, offsets from the pillar centre), then
// max over the pillar's points of relu(W f + b). A pillar with fewer than max_points points
// would also have padded rows, which the reference zero-fills before the linear layer: they add
// relu(b), or 0 when the reference masks after the activation. The max is over real points only.

#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <vector>

using namespace nvinfer1;

namespace perceptnet
{
namespace
{
constexpr char const* kName = "PillarFeatureScatter";
constexpr char const* kVersion = "1";
constexpr char const* kNamespace = "perceptnet";

struct ScatterParams
{
    float range[6]{};
    float voxel[3]{};
    int32_t nx{0};
    int32_t ny{0};
    int32_t maxPoints{0};
    int32_t centerZ{1};
    int32_t maskAfterRelu{0};
};

__global__ void pfnScatterKernel(float4 const* pts, int32_t const* order, int32_t const* coords, int32_t const* start,
    int32_t const* count, int32_t const* nPillars, float const* weight, float const* bias, int32_t C, int32_t F,
    ScatterParams p, float* canvas)
{
    int32_t const s = blockIdx.x;
    if (s >= nPillars[0])
    {
        return;
    }
    extern __shared__ float feat[]; // [maxPoints][F]
    __shared__ float mean[3];
    int32_t const k = count[s];
    int32_t const st = start[s];
    int32_t const iy = coords[2 * s];
    int32_t const ix = coords[2 * s + 1];
    for (int32_t j = threadIdx.x; j < k; j += blockDim.x)
    {
        float4 const q = pts[order[st + j]];
        feat[j * F + 0] = q.x;
        feat[j * F + 1] = q.y;
        feat[j * F + 2] = q.z;
        feat[j * F + 3] = q.w;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float sx = 0.F, sy = 0.F, sz = 0.F;
        for (int32_t j = 0; j < k; ++j)
        {
            sx += feat[j * F + 0];
            sy += feat[j * F + 1];
            sz += feat[j * F + 2];
        }
        mean[0] = sx / k;
        mean[1] = sy / k;
        mean[2] = sz / k;
    }
    __syncthreads();
    float const cx = ix * p.voxel[0] + p.voxel[0] / 2 + p.range[0];
    float const cy = iy * p.voxel[1] + p.voxel[1] / 2 + p.range[1];
    float const cz = p.range[2] + p.voxel[2] / 2;
    for (int32_t j = threadIdx.x; j < k; j += blockDim.x)
    {
        float* f = feat + j * F;
        float const x = f[0], y = f[1], z = f[2];
        f[4] = x - mean[0];
        f[5] = y - mean[1];
        f[6] = z - mean[2];
        f[7] = x - cx;
        f[8] = y - cy;
        if (p.centerZ)
        {
            f[9] = z - cz;
        }
    }
    __syncthreads();
    for (int32_t c = threadIdx.x; c < C; c += blockDim.x)
    {
        float const b = bias[c];
        float best = k < p.maxPoints ? (p.maskAfterRelu ? 0.F : fmaxf(b, 0.F)) : -INFINITY;
        float const* w = weight + c * F;
        for (int32_t j = 0; j < k; ++j)
        {
            float v = b;
            float const* f = feat + j * F;
            for (int32_t q = 0; q < F; ++q)
            {
                v += w[q] * f[q];
            }
            best = fmaxf(best, fmaxf(v, 0.F));
        }
        canvas[(static_cast<int64_t>(c) * p.ny + iy) * p.nx + ix] = best;
    }
}
} // namespace

class PillarFeatureScatterPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                                   public IPluginV3OneRuntime
{
public:
    explicit PillarFeatureScatterPlugin(ScatterParams const& p)
        : mP(p)
    {
        initFields();
    }

    PillarFeatureScatterPlugin(PillarFeatureScatterPlugin const& o)
        : mP(o.mP)
    {
        initFields();
    }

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
            return new PillarFeatureScatterPlugin(*this);
        }
        catch (...)
        {
            return nullptr;
        }
    }

    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t, DataType const*, int32_t) const noexcept override
    {
        outputTypes[0] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t, DimsExprs const*, int32_t, DimsExprs* outputs, int32_t,
        IExprBuilder& exprBuilder) noexcept override
    {
        outputs[0].nbDims = 4;
        outputs[0].d[0] = exprBuilder.constant(1);
        outputs[0].d[1] = inputs[6].d[0]; // channels: rows of the weight
        outputs[0].d[2] = exprBuilder.constant(mP.ny);
        outputs[0].d[3] = exprBuilder.constant(mP.nx);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t, int32_t) noexcept override
    {
        PluginTensorDesc const& d = inOut[pos].desc;
        if (d.format != TensorFormat::kLINEAR)
        {
            return false;
        }
        bool const isFloat = pos == 0 || pos == 6 || pos == 7 || pos == 8; // points, weight, bias, canvas
        return d.type == (isFloat ? DataType::kFLOAT : DataType::kINT32);
    }

    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        int32_t const P = static_cast<int32_t>(inputDesc[2].dims.d[0]);
        int32_t const C = static_cast<int32_t>(inputDesc[6].dims.d[0]);
        int32_t const F = static_cast<int32_t>(inputDesc[6].dims.d[1]);
        if (F != (mP.centerZ ? 10 : 9))
        {
            return -1;
        }
        auto* canvas = static_cast<float*>(outputs[0]);
        cudaMemsetAsync(canvas, 0, static_cast<size_t>(C) * mP.ny * mP.nx * sizeof(float), stream);
        int32_t const threads = C <= 128 ? ((C + 31) / 32) * 32 : 128;
        size_t const shared = static_cast<size_t>(mP.maxPoints) * F * sizeof(float);
        pfnScatterKernel<<<P, threads, shared, stream>>>(static_cast<float4 const*>(inputs[0]),
            static_cast<int32_t const*>(inputs[1]), static_cast<int32_t const*>(inputs[2]),
            static_cast<int32_t const*>(inputs[3]), static_cast<int32_t const*>(inputs[4]),
            static_cast<int32_t const*>(inputs[5]), static_cast<float const*>(inputs[6]),
            static_cast<float const*>(inputs[7]), C, F, mP, canvas);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mFieldCollection; }

private:
    void initFields()
    {
        mFields.clear();
        mFields.emplace_back("pc_range", mP.range, PluginFieldType::kFLOAT32, 6);
        mFields.emplace_back("voxel_size", mP.voxel, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back("nx", &mP.nx, PluginFieldType::kINT32, 1);
        mFields.emplace_back("ny", &mP.ny, PluginFieldType::kINT32, 1);
        mFields.emplace_back("max_points", &mP.maxPoints, PluginFieldType::kINT32, 1);
        mFields.emplace_back("center_z", &mP.centerZ, PluginFieldType::kINT32, 1);
        mFields.emplace_back("mask_after_relu", &mP.maskAfterRelu, PluginFieldType::kINT32, 1);
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    ScatterParams mP;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldCollection{};
};

class PillarFeatureScatterPluginCreator : public IPluginCreatorV3One
{
public:
    PillarFeatureScatterPluginCreator()
    {
        mFields.emplace_back("pc_range", nullptr, PluginFieldType::kFLOAT32, 6);
        mFields.emplace_back("voxel_size", nullptr, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back("nx", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("ny", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("max_points", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("center_z", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("mask_after_relu", nullptr, PluginFieldType::kINT32, 1);
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFieldCollection; }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        ScatterParams p{};
        for (int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i)
        {
            PluginField const& f = fc->fields[i];
            if (f.data == nullptr)
            {
                continue;
            }
            if (!std::strcmp(f.name, "pc_range") && f.type == PluginFieldType::kFLOAT32 && f.length == 6)
            {
                std::memcpy(p.range, f.data, sizeof(p.range));
            }
            else if (!std::strcmp(f.name, "voxel_size") && f.type == PluginFieldType::kFLOAT32 && f.length == 3)
            {
                std::memcpy(p.voxel, f.data, sizeof(p.voxel));
            }
            else if (f.type == PluginFieldType::kINT32)
            {
                int32_t const v = *static_cast<int32_t const*>(f.data);
                if (!std::strcmp(f.name, "nx")) p.nx = v;
                else if (!std::strcmp(f.name, "ny")) p.ny = v;
                else if (!std::strcmp(f.name, "max_points")) p.maxPoints = v;
                else if (!std::strcmp(f.name, "center_z")) p.centerZ = v;
                else if (!std::strcmp(f.name, "mask_after_relu")) p.maskAfterRelu = v;
            }
        }
        if (p.nx <= 0 || p.ny <= 0 || p.maxPoints <= 0 || p.voxel[0] <= 0.F || p.voxel[1] <= 0.F)
        {
            return nullptr;
        }
        try
        {
            return new PillarFeatureScatterPlugin(p);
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

IPluginCreatorInterface* pillarFeatureScatterCreator()
{
    static PillarFeatureScatterPluginCreator sCreator;
    return &sCreator;
}

} // namespace perceptnet
