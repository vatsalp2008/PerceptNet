// perceptnet::Pillarize: see pillarize.cuh for the contract.
//
// Steps, all on the plugin's stream with fixed sizes (nothing depends on a value read back):
//   1. a cell key per point (iy * nx + ix; points outside the range or past n_points get the
//      sentinel nx * ny, which sorts after every cell);
//   2. a stable radix sort of (key, point index): points grouped by cell, input order kept;
//   3. run-length encoding of the sorted keys: the cells and their point counts;
//   4. the cap: runs sorted by (max_points - min(count, max_points), cell), the first
//      max_pillars flagged, flags compacted in run order, so the kept pillars stay in cell order;
//   5. the outputs, padded to max_pillars.
// Arithmetic mirrors the PyTorch reference: float32, the cell index as (x - x0) * (1 / voxel) with
// an IEEE float32 reciprocal (no fast math), floorf.

#include "pillarize.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
#include <cstring>

using namespace nvinfer1;

namespace perceptnet
{
namespace
{
constexpr char const* kName = "Pillarize";
constexpr char const* kVersion = "1";
constexpr char const* kNamespace = "perceptnet";
constexpr int32_t kThreads = 256;

inline size_t align256(size_t x)
{
    return (x + 255) & ~static_cast<size_t>(255);
}

inline int32_t blocks(int64_t n)
{
    return static_cast<int32_t>(std::max<int64_t>(1, (n + kThreads - 1) / kThreads));
}

struct Workspace
{
    int32_t* keyIn;
    int32_t* keyOut;
    int32_t* idxIn;
    int32_t* cells;
    int32_t* runLen;
    int32_t* numRuns;
    int32_t* runStart;
    int32_t* key2In;
    int32_t* key2Out;
    int32_t* runIdIn;
    int32_t* runIdOut;
    uint8_t* flags;
    int32_t* selected;
    int32_t* numSelected;
    void* temp;
    size_t tempBytes;
};

size_t cubTempBytes(int32_t n)
{
    size_t a = 0, b = 0, c = 0, d = 0;
    int32_t* null = nullptr;
    cub::DeviceRadixSort::SortPairs(nullptr, a, null, null, null, null, n);
    cub::DeviceRunLengthEncode::Encode(nullptr, b, null, null, null, null, n);
    cub::DeviceScan::ExclusiveSum(nullptr, c, null, null, n);
    cub::DeviceSelect::Flagged(nullptr, d, cub::CountingInputIterator<int32_t>(0), static_cast<uint8_t*>(nullptr),
        null, null, n);
    return std::max(std::max(a, b), std::max(c, d));
}

// Carves the workspace (base == nullptr: only measures it).
size_t layout(int32_t n, char* base, Workspace* w)
{
    size_t off = 0;
    auto take = [&](size_t bytes) {
        char* p = base ? base + off : nullptr;
        off += align256(bytes);
        return p;
    };
    size_t const ints = static_cast<size_t>(n) * sizeof(int32_t);
    Workspace ws{};
    ws.keyIn = reinterpret_cast<int32_t*>(take(ints));
    ws.keyOut = reinterpret_cast<int32_t*>(take(ints));
    ws.idxIn = reinterpret_cast<int32_t*>(take(ints));
    ws.cells = reinterpret_cast<int32_t*>(take(ints));
    ws.runLen = reinterpret_cast<int32_t*>(take(ints));
    ws.numRuns = reinterpret_cast<int32_t*>(take(sizeof(int32_t)));
    ws.runStart = reinterpret_cast<int32_t*>(take(ints));
    ws.key2In = reinterpret_cast<int32_t*>(take(ints));
    ws.key2Out = reinterpret_cast<int32_t*>(take(ints));
    ws.runIdIn = reinterpret_cast<int32_t*>(take(ints));
    ws.runIdOut = reinterpret_cast<int32_t*>(take(ints));
    ws.flags = reinterpret_cast<uint8_t*>(take(static_cast<size_t>(n)));
    ws.selected = reinterpret_cast<int32_t*>(take(ints));
    ws.numSelected = reinterpret_cast<int32_t*>(take(sizeof(int32_t)));
    ws.tempBytes = cubTempBytes(n);
    ws.temp = take(ws.tempBytes);
    if (w)
    {
        *w = ws;
    }
    return off;
}

__global__ void cellKeys(float4 const* pts, int32_t const* nPoints, PillarizeParams p, int32_t n, int32_t* key,
    int32_t* idx)
{
    int32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
    {
        return;
    }
    int32_t k = p.nx * p.ny;
    if (i < nPoints[0])
    {
        float4 const q = pts[i];
        if (q.x >= p.range[0] && q.x < p.range[3] && q.y >= p.range[1] && q.y < p.range[4] && q.z >= p.range[2]
            && q.z < p.range[5])
        {
            // times the float32 reciprocal, as the PyTorch reference computes it on every device
            int32_t const ix = min(max(static_cast<int32_t>(floorf((q.x - p.range[0]) * (1.F / p.voxel[0]))), 0), p.nx - 1);
            int32_t const iy = min(max(static_cast<int32_t>(floorf((q.y - p.range[1]) * (1.F / p.voxel[1]))), 0), p.ny - 1);
            k = iy * p.nx + ix;
        }
    }
    key[i] = k;
    idx[i] = i;
}

__global__ void runKeys(int32_t const* cells, int32_t const* runLen, int32_t const* numRuns, int32_t n,
    int32_t sentinel, int32_t maxPoints, int32_t* key2, int32_t* runId)
{
    int32_t const r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n)
    {
        return;
    }
    int32_t const nr = numRuns[0];
    int32_t const real = (nr > 0 && cells[nr - 1] == sentinel) ? nr - 1 : nr;
    key2[r] = r < real ? (maxPoints - min(runLen[r], maxPoints)) * sentinel + cells[r] : INT_MAX;
    runId[r] = r;
}

__global__ void markSelected(int32_t const* runIdSorted, int32_t const* key2Sorted, int32_t limit, uint8_t* flags)
{
    int32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < limit && key2Sorted[k] != INT_MAX)
    {
        flags[runIdSorted[k]] = 1;
    }
}

__global__ void writePillars(int32_t const* selected, int32_t const* numSelected, int32_t const* cells,
    int32_t const* runStart, int32_t const* runLen, PillarizeParams p, int32_t* coords, int32_t* start, int32_t* count,
    int32_t* nPillars)
{
    int32_t const s = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t const m = numSelected[0];
    if (s == 0)
    {
        nPillars[0] = m;
    }
    if (s >= p.maxPillars)
    {
        return;
    }
    if (s < m)
    {
        int32_t const r = selected[s];
        int32_t const c = cells[r];
        coords[2 * s] = c / p.nx;
        coords[2 * s + 1] = c % p.nx;
        start[s] = runStart[r];
        count[s] = min(runLen[r], p.maxPoints);
    }
    else
    {
        coords[2 * s] = -1;
        coords[2 * s + 1] = -1;
        start[s] = 0;
        count[s] = 0;
    }
}

int32_t sortBits(int32_t sentinel)
{
    int32_t bits = 1;
    while ((1LL << bits) <= sentinel)
    {
        ++bits;
    }
    return bits;
}
} // namespace

PillarizePlugin::PillarizePlugin(PillarizeParams const& p)
    : mP(p)
{
    initFields();
}

PillarizePlugin::PillarizePlugin(PillarizePlugin const& other)
    : mP(other.mP)
{
    initFields();
}

void PillarizePlugin::initFields()
{
    mFields.clear();
    mFields.emplace_back("pc_range", mP.range, PluginFieldType::kFLOAT32, 6);
    mFields.emplace_back("voxel_size", mP.voxel, PluginFieldType::kFLOAT32, 2);
    mFields.emplace_back("nx", &mP.nx, PluginFieldType::kINT32, 1);
    mFields.emplace_back("ny", &mP.ny, PluginFieldType::kINT32, 1);
    mFields.emplace_back("max_points", &mP.maxPoints, PluginFieldType::kINT32, 1);
    mFields.emplace_back("max_pillars", &mP.maxPillars, PluginFieldType::kINT32, 1);
    mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
    mFieldCollection.fields = mFields.data();
}

IPluginCapability* PillarizePlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    switch (type)
    {
    case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
    case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
    }
    return nullptr;
}

IPluginV3* PillarizePlugin::clone() noexcept
{
    try
    {
        return new PillarizePlugin(*this);
    }
    catch (...)
    {
        return nullptr;
    }
}

AsciiChar const* PillarizePlugin::getPluginName() const noexcept { return kName; }
AsciiChar const* PillarizePlugin::getPluginVersion() const noexcept { return kVersion; }
AsciiChar const* PillarizePlugin::getPluginNamespace() const noexcept { return kNamespace; }

int32_t PillarizePlugin::configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*,
    int32_t) noexcept
{
    return 0;
}

int32_t PillarizePlugin::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*,
    int32_t) const noexcept
{
    for (int32_t i = 0; i < nbOutputs; ++i)
    {
        outputTypes[i] = DataType::kINT32;
    }
    return 0;
}

int32_t PillarizePlugin::getOutputShapes(DimsExprs const* inputs, int32_t, DimsExprs const*, int32_t,
    DimsExprs* outputs, int32_t, IExprBuilder& exprBuilder) noexcept
{
    auto const* pillars = exprBuilder.constant(mP.maxPillars);
    outputs[0].nbDims = 1; // order (N,)
    outputs[0].d[0] = inputs[0].d[0];
    outputs[1].nbDims = 2; // coords (P, 2)
    outputs[1].d[0] = pillars;
    outputs[1].d[1] = exprBuilder.constant(2);
    outputs[2].nbDims = 1; // start (P,)
    outputs[2].d[0] = pillars;
    outputs[3].nbDims = 1; // count (P,)
    outputs[3].d[0] = pillars;
    outputs[4].nbDims = 1; // n_pillars (1,)
    outputs[4].d[0] = exprBuilder.constant(1);
    return 0;
}

bool PillarizePlugin::supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t,
    int32_t) noexcept
{
    PluginTensorDesc const& d = inOut[pos].desc;
    if (d.format != TensorFormat::kLINEAR)
    {
        return false;
    }
    return pos == 0 ? d.type == DataType::kFLOAT : d.type == DataType::kINT32;
}

int32_t PillarizePlugin::getNbOutputs() const noexcept { return 5; }

size_t PillarizePlugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t, DynamicPluginTensorDesc const*,
    int32_t) const noexcept
{
    return layout(static_cast<int32_t>(inputs[0].max.d[0]), nullptr, nullptr);
}

int32_t PillarizePlugin::onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept
{
    return 0;
}

int32_t PillarizePlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
    void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    int32_t const n = static_cast<int32_t>(inputDesc[0].dims.d[0]);
    auto const* pts = static_cast<float4 const*>(inputs[0]);
    auto const* nPoints = static_cast<int32_t const*>(inputs[1]);
    auto* order = static_cast<int32_t*>(outputs[0]);
    auto* coords = static_cast<int32_t*>(outputs[1]);
    auto* start = static_cast<int32_t*>(outputs[2]);
    auto* count = static_cast<int32_t*>(outputs[3]);
    auto* nPillars = static_cast<int32_t*>(outputs[4]);
    Workspace w{};
    layout(n, static_cast<char*>(workspace), &w);
    int32_t const sentinel = mP.nx * mP.ny;
    size_t tempBytes = w.tempBytes;

    cellKeys<<<blocks(n), kThreads, 0, stream>>>(pts, nPoints, mP, n, w.keyIn, w.idxIn);
    cub::DeviceRadixSort::SortPairs(w.temp, tempBytes, w.keyIn, w.keyOut, w.idxIn, order, n, 0, sortBits(sentinel),
        stream);
    cudaMemsetAsync(w.runLen, 0, static_cast<size_t>(n) * sizeof(int32_t), stream);
    tempBytes = w.tempBytes;
    cub::DeviceRunLengthEncode::Encode(w.temp, tempBytes, w.keyOut, w.cells, w.runLen, w.numRuns, n, stream);
    tempBytes = w.tempBytes;
    cub::DeviceScan::ExclusiveSum(w.temp, tempBytes, w.runLen, w.runStart, n, stream);
    runKeys<<<blocks(n), kThreads, 0, stream>>>(w.cells, w.runLen, w.numRuns, n, sentinel, mP.maxPoints, w.key2In,
        w.runIdIn);
    tempBytes = w.tempBytes;
    cub::DeviceRadixSort::SortPairs(w.temp, tempBytes, w.key2In, w.key2Out, w.runIdIn, w.runIdOut, n, 0, 32, stream);
    cudaMemsetAsync(w.flags, 0, static_cast<size_t>(n), stream);
    markSelected<<<blocks(mP.maxPillars), kThreads, 0, stream>>>(w.runIdOut, w.key2Out, std::min(n, mP.maxPillars),
        w.flags);
    tempBytes = w.tempBytes;
    cub::DeviceSelect::Flagged(w.temp, tempBytes, cub::CountingInputIterator<int32_t>(0), w.flags, w.selected,
        w.numSelected, n, stream);
    writePillars<<<blocks(mP.maxPillars), kThreads, 0, stream>>>(w.selected, w.numSelected, w.cells, w.runStart,
        w.runLen, mP, coords, start, count, nPillars);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

IPluginV3* PillarizePlugin::attachToContext(IPluginResourceContext*) noexcept { return clone(); }

PluginFieldCollection const* PillarizePlugin::getFieldsToSerialize() noexcept { return &mFieldCollection; }

PillarizePluginCreator::PillarizePluginCreator()
{
    mFields.emplace_back("pc_range", nullptr, PluginFieldType::kFLOAT32, 6);
    mFields.emplace_back("voxel_size", nullptr, PluginFieldType::kFLOAT32, 2);
    mFields.emplace_back("nx", nullptr, PluginFieldType::kINT32, 1);
    mFields.emplace_back("ny", nullptr, PluginFieldType::kINT32, 1);
    mFields.emplace_back("max_points", nullptr, PluginFieldType::kINT32, 1);
    mFields.emplace_back("max_pillars", nullptr, PluginFieldType::kINT32, 1);
    mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
    mFieldCollection.fields = mFields.data();
}

AsciiChar const* PillarizePluginCreator::getPluginName() const noexcept { return kName; }
AsciiChar const* PillarizePluginCreator::getPluginVersion() const noexcept { return kVersion; }
AsciiChar const* PillarizePluginCreator::getPluginNamespace() const noexcept { return kNamespace; }
PluginFieldCollection const* PillarizePluginCreator::getFieldNames() noexcept { return &mFieldCollection; }

IPluginV3* PillarizePluginCreator::createPlugin(AsciiChar const*, PluginFieldCollection const* fc,
    TensorRTPhase) noexcept
{
    PillarizeParams p{};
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
        else if (!std::strcmp(f.name, "voxel_size") && f.type == PluginFieldType::kFLOAT32 && f.length >= 2)
        {
            std::memcpy(p.voxel, f.data, sizeof(p.voxel));
        }
        else if (f.type == PluginFieldType::kINT32)
        {
            int32_t const v = *static_cast<int32_t const*>(f.data);
            if (!std::strcmp(f.name, "nx")) p.nx = v;
            else if (!std::strcmp(f.name, "ny")) p.ny = v;
            else if (!std::strcmp(f.name, "max_points")) p.maxPoints = v;
            else if (!std::strcmp(f.name, "max_pillars")) p.maxPillars = v;
        }
    }
    if (p.nx <= 0 || p.ny <= 0 || p.maxPoints <= 0 || p.maxPillars <= 0 || p.voxel[0] <= 0.F || p.voxel[1] <= 0.F)
    {
        return nullptr;
    }
    try
    {
        return new PillarizePlugin(p);
    }
    catch (...)
    {
        return nullptr;
    }
}

} // namespace perceptnet
