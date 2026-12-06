// PerceptNet's post-processing plugins (plan P3.3, ADR-010). Their specification is
// perceptnet/optimization/plugin_reference.py (anchor_topk, rotated_nms_gather).
//
// perceptnet::AnchorTopK
//   inputs:  cls (1, A*C, H, W) · box (1, A*7, H, W) · dir (1, A*B, H, W), the head's maps ·
//            anchors (H*W*A, 7), a constant in generate_anchors' order (row, column, anchor); f32
//   outputs: boxes (K, 7) f32 · scores (K,) f32 · labels (K,) i32 · anchor (K,) i32 ·
//            class_probs (K, C) f32 · n (1,) i32; rows past n are 0, labels and anchor -1
//   The anchors whose best class probability (the sigmoid's first maximum) is at least the
//   threshold, best first, equal scores by lower anchor index: a stable radix sort of inverted
//   score bits over all anchors, cut at K, decoded as decode_box_predictions + apply_direction.
//
// perceptnet::RotatedNMSGather
//   inputs:  AnchorTopK's boxes, scores, labels, class_probs and n · bev (1, F, Hb, Wb) f32 or f16
//   outputs: keep (D,) i32, the kept candidates · n_keep (1,) i32 · their boxes (D, 7),
//            scores (D,), labels (D,), class_probs (D, C) · features (D, F), the BEV feature
//            vector under each kept box's center; rows past n_keep are 0, keep and labels -1
//   Greedy rotated-BEV NMS over the candidates in their order: a suppression bitmask from
//   rotated_torch.pairwise_bev_iou's clipping on the pairs whose bounds overlap (a warp per
//   64-bit word), swept 64 candidates at a time until D are kept.
//
// Selections must match the CUDA reference bit for bit, so the arithmetic deciding them uses
// explicitly rounded operations (__fmul_rn and friends, which the compiler never contracts into
// FMAs) in the order PyTorch's kernels round.

#include <NvInferRuntime.h>
#include <cub/cub.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace nvinfer1;

namespace perceptnet
{
namespace
{
constexpr char const* kNamespace = "perceptnet";
constexpr int32_t kThreads = 256;
constexpr uint32_t kInvalidKey = 0xFFFFFFFFU;
constexpr double kPi = 3.14159265358979323846; // math.pi

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float divide(float a, float b) { return __fdiv_rn(a, b); }

inline int32_t blocks(int64_t n)
{
    return static_cast<int32_t>(std::max<int64_t>(1, (n + kThreads - 1) / kThreads));
}

inline size_t align256(size_t x)
{
    return (x + 255) & ~static_cast<size_t>(255);
}

// ----------------------------------------------------------------------------------------------
// AnchorTopK
// ----------------------------------------------------------------------------------------------
struct TopKParams
{
    int32_t numClasses{3};
    int32_t numAnchors{6}; // per location
    int32_t k{1000};
    float threshold{0.1F};
    float dirOffset{0.78539F};
    int32_t numDirBins{2};
};

__device__ __forceinline__ float sigmoidRef(float x)
{
    return divide(1.0F, add(1.0F, expf(-x))); // PyTorch's CUDA sigmoid
}

// torch.max / argmax over a row: the first maximum, or the first NaN.
__device__ __forceinline__ int32_t argmaxRef(float const* v, int64_t stride, int32_t count, float* best)
{
    float b = v[0];
    int32_t arg = 0;
    for (int32_t j = 1; j < count && !isnan(b); ++j)
    {
        float const x = v[j * stride];
        if (isnan(x) || x > b)
        {
            b = x;
            arg = j;
        }
    }
    *best = b;
    return arg;
}

__device__ __forceinline__ float bestProbability(float const* cls, int64_t hw, int64_t loc, int32_t a, int32_t C)
{
    float best = sigmoidRef(cls[(a * C) * hw + loc]);
    for (int32_t c = 1; c < C && !isnan(best); ++c)
    {
        float const s = sigmoidRef(cls[(a * C + c) * hw + loc]);
        if (isnan(s) || s > best)
        {
            best = s;
        }
    }
    return best;
}

// One thread per anchor, in anchor order: the writes are coalesced and each warp reads a few
// short runs of every class map (anchor-major threads, with coalesced reads but scattered writes,
// measured slower: 19 us against 13 on an A5000 for the KITTI grid).
__global__ void scoreKeys(float const* cls, int64_t hw, TopKParams p, int32_t total, uint32_t* keys, int32_t* values)
{
    int32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
    {
        return;
    }
    float const best = bestProbability(cls, hw, i / p.numAnchors, i % p.numAnchors, p.numClasses);
    // larger scores have larger bits (all >= 0), so inverted bits sort best first; the stable sort
    // keeps equal scores in anchor order. A score of 0 never passes a positive threshold, so no
    // valid key equals kInvalidKey.
    keys[i] = best >= p.threshold ? ~__float_as_uint(best) : kInvalidKey;
    values[i] = i;
}

__device__ __forceinline__ bool validAt(uint32_t const* keys, int32_t total, int32_t j)
{
    return j < total && keys[j] != kInvalidKey;
}

__global__ void decodeCandidates(uint32_t const* keys, int32_t const* order, int32_t total, float const* cls,
    float const* box, float const* dir, float const* anchors, int64_t hw, TopKParams p, float* outBoxes,
    float* outScores, int32_t* outLabels, int32_t* outAnchor, float* outProbs, int32_t* outN)
{
    int32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.k)
    {
        return;
    }
    int32_t const C = p.numClasses;
    bool const valid = validAt(keys, total, k);
    if (k == 0 && !valid)
    {
        outN[0] = 0;
    }
    if (valid && (k == p.k - 1 || !validAt(keys, total, k + 1)))
    {
        outN[0] = k + 1; // the candidates are a prefix of the sorted keys
    }
    if (!valid)
    {
        for (int32_t j = 0; j < 7; ++j)
        {
            outBoxes[k * 7 + j] = 0.F;
        }
        for (int32_t c = 0; c < C; ++c)
        {
            outProbs[k * C + c] = 0.F;
        }
        outScores[k] = 0.F;
        outLabels[k] = -1;
        outAnchor[k] = -1;
        return;
    }
    int32_t const i = order[k];
    int32_t const a = i % p.numAnchors;
    int64_t const loc = i / p.numAnchors;
    float best = -1.F;
    int32_t label = 0;
    for (int32_t c = 0; c < C; ++c)
    {
        float const s = sigmoidRef(cls[(a * C + c) * hw + loc]);
        outProbs[k * C + c] = s;
        if (s > best) // no NaN here: a NaN score never passes the threshold
        {
            best = s;
            label = c;
        }
    }
    // decode_box_predictions
    float const* an = anchors + static_cast<int64_t>(i) * 7;
    float t[7];
    for (int32_t j = 0; j < 7; ++j)
    {
        t[j] = box[(a * 7 + j) * hw + loc];
    }
    float const diag = sqrtf(add(mul(an[3], an[3]), mul(an[4], an[4])));
    float b[7];
    b[0] = add(mul(t[0], diag), an[0]);
    b[1] = add(mul(t[1], diag), an[1]);
    b[2] = add(mul(t[2], an[5]), an[2]);
    b[3] = mul(expf(t[3]), an[3]);
    b[4] = mul(expf(t[4]), an[4]);
    b[5] = mul(expf(t[5]), an[5]);
    float const r = add(t[6], an[6]);
    // apply_direction: fold into [dir_offset, dir_offset + period), move into the predicted bin,
    // wrap to [-pi, pi), with limit_period(v, o, P) = v - floor(v * float32(1/P) + o) * P
    float dirBest;
    int32_t const dirLabel = argmaxRef(dir + (a * p.numDirBins) * hw + loc, hw, p.numDirBins, &dirBest);
    float const period = static_cast<float>(2.0 * kPi / p.numDirBins);
    float const twoPi = static_cast<float>(2.0 * kPi);
    float const shifted = sub(r, p.dirOffset);
    float const rot = sub(shifted, mul(floorf(add(mul(shifted, divide(1.0F, period)), 0.0F)), period));
    float const heading = add(add(rot, p.dirOffset), mul(period, static_cast<float>(dirLabel)));
    b[6] = sub(heading, mul(floorf(add(mul(heading, divide(1.0F, twoPi)), 0.5F)), twoPi));
    for (int32_t j = 0; j < 7; ++j)
    {
        outBoxes[k * 7 + j] = b[j];
    }
    outScores[k] = best;
    outLabels[k] = label;
    outAnchor[k] = i;
}

size_t topkSortBytes(int32_t total)
{
    size_t temp = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp, static_cast<uint32_t const*>(nullptr), static_cast<uint32_t*>(nullptr),
        static_cast<int32_t const*>(nullptr), static_cast<int32_t*>(nullptr), total);
    return temp;
}

// ----------------------------------------------------------------------------------------------
// RotatedNMSGather
// ----------------------------------------------------------------------------------------------
struct NmsParams
{
    float iouThreshold{0.01F};
    int32_t maxDet{100};
    float origin[2]{};    // BEV x0, y0
    float invExtent[2]{}; // float32 1 / (x1 - x0), 1 / (y1 - y0), as gather_bev_features computes them
};

__device__ __forceinline__ float crossRef(float ox, float oy, float ax, float ay, float px, float py)
{
    // z of (a - o) x (p - o), as rotated_torch._cross
    return sub(mul(sub(ax, ox), sub(py, oy)), mul(sub(ay, oy), sub(px, ox)));
}

__global__ void boxGeometry(float const* boxes, int32_t const* nCand, int32_t K, float* corners, float* bounds, float* area)
{
    int32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K || k >= nCand[0])
    {
        return;
    }
    // rotated_torch.bev_corners: (x + lx c - ly s, y + lx s + ly c), counter-clockwise
    float const* b = boxes + k * 7;
    float const c = cosf(b[6]);
    float const s = sinf(b[6]);
    float const sx[4] = {0.5F, -0.5F, -0.5F, 0.5F};
    float const sy[4] = {0.5F, 0.5F, -0.5F, -0.5F};
    float lo0 = INFINITY, lo1 = INFINITY, hi0 = -INFINITY, hi1 = -INFINITY;
    bool nan = false;
    for (int32_t v = 0; v < 4; ++v)
    {
        float const lx = mul(sx[v], b[3]);
        float const ly = mul(sy[v], b[4]);
        float const x = sub(add(b[0], mul(lx, c)), mul(ly, s));
        float const y = add(add(b[1], mul(lx, s)), mul(ly, c));
        corners[k * 8 + 2 * v] = x;
        corners[k * 8 + 2 * v + 1] = y;
        lo0 = fminf(lo0, x);
        hi0 = fmaxf(hi0, x);
        lo1 = fminf(lo1, y);
        hi1 = fmaxf(hi1, y);
        nan |= isnan(x) || isnan(y);
    }
    // torch.min / max propagate NaN (fminf skips it): NaN bounds overlap nothing, as in the reference
    bounds[k * 4 + 0] = nan ? NAN : lo0;
    bounds[k * 4 + 1] = nan ? NAN : lo1;
    bounds[k * 4 + 2] = nan ? NAN : hi0;
    bounds[k * 4 + 3] = nan ? NAN : hi1;
    area[k] = mul(b[3], b[4]);
}

// Area of rectangle a clipped by the four edges of rectangle b (rotated_torch.intersection_area):
// per input vertex in order, the edge crossing when the side changes, then the vertex when it is
// inside; at most 8 vertices.
__device__ float intersectionArea(float const* a, float const* b)
{
    float px[8], py[8];
    int32_t n = 4;
    for (int32_t v = 0; v < 4; ++v)
    {
        px[v] = a[2 * v];
        py[v] = a[2 * v + 1];
    }
    for (int32_t e = 0; e < 4; ++e)
    {
        float const ax = b[2 * e], ay = b[2 * e + 1];
        float const bx = b[2 * ((e + 1) % 4)], by = b[2 * ((e + 1) % 4) + 1];
        float qx[8], qy[8];
        int32_t m = 0;
        for (int32_t v = 0; v < n; ++v)
        {
            int32_t const pv = (v + n - 1) % n;
            float const sCur = crossRef(ax, ay, bx, by, px[v], py[v]);
            float const sPrev = crossRef(ax, ay, bx, by, px[pv], py[pv]);
            bool const curIn = sCur >= 0.F;
            bool const prevIn = sPrev >= 0.F;
            if (curIn != prevIn && m < 8)
            {
                float const den = sub(sPrev, sCur);
                float const t = divide(sPrev, den == 0.F ? 1.F : den);
                qx[m] = add(px[pv], mul(t, sub(px[v], px[pv])));
                qy[m] = add(py[pv], mul(t, sub(py[v], py[pv])));
                ++m;
            }
            if (curIn && m < 8)
            {
                qx[m] = px[v];
                qy[m] = py[v];
                ++m;
            }
        }
        n = m;
        for (int32_t v = 0; v < n; ++v)
        {
            px[v] = qx[v];
            py[v] = qy[v];
        }
    }
    if (n < 3)
    {
        return 0.F;
    }
    float term[8];
    for (int32_t v = 0; v < 8; ++v)
    {
        int32_t const w = (v + 1) % n;
        term[v] = v < n ? sub(mul(px[v], py[w]), mul(py[v], px[w])) : 0.F;
    }
    // PyTorch sums the 8 slots with a warp-shuffle tree: ((0+1)+(2+3)) + ((4+5)+(6+7))
    float const sum = add(add(add(term[0], term[1]), add(term[2], term[3])), add(add(term[4], term[5]), add(term[6], term[7])));
    return fabsf(mul(0.5F, sum));
}

// Bit t of mask[i][w]: candidate j = 64 w + t (j > i) overlaps candidate i by more than the
// threshold. One warp per word: lane l tests j = 64 w + l and 64 w + 32 + l, two ballots
// assemble the word. Words left of the diagonal (all j <= i) and rows past n are zero.
__global__ void suppressionMask(float const* corners, float const* bounds, float const* area, int32_t const* nCand,
    int32_t K, int32_t words, float threshold, unsigned long long* mask)
{
    int64_t const word = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) >> 5;
    if (word >= static_cast<int64_t>(K) * words)
    {
        return; // whole warps
    }
    int32_t const lane = threadIdx.x & 31;
    auto const i = static_cast<int32_t>(word / words);
    auto const w = static_cast<int32_t>(word % words);
    int32_t const n = nCand[0];
    bool hit[2] = {false, false};
    if (i < n && 64 * w + 63 > i)
    {
        float const* bi = bounds + i * 4;
#pragma unroll
        for (int32_t h = 0; h < 2; ++h)
        {
            int32_t const j = 64 * w + 32 * h + lane;
            if (j <= i || j >= n)
            {
                continue;
            }
            float const* bj = bounds + j * 4;
            if (!(bi[0] <= bj[2] && bj[0] <= bi[2] && bi[1] <= bj[3] && bj[1] <= bi[3]))
            {
                continue; // bounds apart: IoU 0, as pairwise_bev_iou never clips the pair
            }
            float const inter = intersectionArea(corners + i * 8, corners + j * 8);
            float const uni = sub(add(area[i], area[j]), inter);
            hit[h] = (uni > 0.F ? divide(inter, uni) : 0.F) > threshold;
        }
    }
    unsigned const lo = __ballot_sync(0xFFFFFFFFU, hit[0]);
    unsigned const hi = __ballot_sync(0xFFFFFFFFU, hit[1]);
    if (lane == 0)
    {
        mask[word] = (static_cast<unsigned long long>(hi) << 32) | lo;
    }
}

// The greedy sweep over the candidates 64 at a time (row block rb), one block of 4 warps. While
// warps 1-3 load the next block's mask words (from the diagonal on) into shared memory, warp 0
// decides this block: lane 0 walks its candidates with the diagonal words alone (candidates of
// one block only suppress each other through them), then lane w folds the kept rows' word w into
// its word of the removed set (words <= 32). The sweep ends at maxDet kept: the walk itself never
// depends on it, so a block's decisions are cut after its first (maxDet - kept) candidates.
constexpr int32_t kSweepThreads = 128;

__global__ void greedySweep(unsigned long long const* mask, int32_t const* nCand, int32_t words, int32_t maxDet,
    int32_t* keep, int32_t* nKeep)
{
    extern __shared__ unsigned long long rows[]; // two buffers of 64 rows x words
    __shared__ unsigned long long keptBits[2]; // alternating: block rb writes slot rb & 1
    int32_t const tid = threadIdx.x;
    int32_t const lane = tid & 31;
    int32_t const n = nCand[0];
    int32_t const rowBlocks = (n + 63) / 64;
    auto load = [&](int32_t rb, int32_t first, int32_t stride) {
        unsigned long long* buf = rows + (rb & 1) * 64 * words;
        int32_t const count = min(64, n - rb * 64);
        int32_t const span = words - rb; // words rb .. words-1
        for (int32_t e = first; e < count * span; e += stride)
        {
            int32_t const r = e / span;
            int32_t const w = rb + e % span;
            buf[r * words + w] = mask[static_cast<int64_t>(rb * 64 + r) * words + w];
        }
    };
    if (rowBlocks > 0)
    {
        load(0, tid, kSweepThreads);
    }
    __syncthreads();
    unsigned long long removed = 0ULL; // warp 0: word `lane` of the removed set
    int32_t kept = 0;                  // the same in every thread
    for (int32_t rb = 0; rb < rowBlocks && kept < maxDet; ++rb)
    {
        int32_t const count = min(64, n - rb * 64);
        if (tid >= 32)
        {
            if (rb + 1 < rowBlocks)
            {
                load(rb + 1, tid - 32, kSweepThreads - 32);
            }
        }
        else
        {
            unsigned long long const* buf = rows + (rb & 1) * 64 * words;
            unsigned long long const before = __shfl_sync(0xFFFFFFFFU, removed, rb);
            if (lane == 0)
            {
                unsigned long long cur = before;
                unsigned long long bits = 0ULL;
#pragma unroll 8
                for (int32_t r = 0; r < count; ++r)
                {
                    unsigned long long const diag = buf[r * words + rb];
                    unsigned long long const take = ((cur >> r) & 1ULL) ^ 1ULL; // not yet removed
                    bits |= take << r;
                    cur |= diag & (0ULL - take);
                }
                int32_t const room = maxDet - kept;
                if (__popcll(bits) > room)
                {
                    unsigned long long rest = bits; // drop the lowest `room` set bits from a copy
                    for (int32_t q = 0; q < room; ++q)
                    {
                        rest &= rest - 1;
                    }
                    bits ^= rest;
                }
                keptBits[rb & 1] = bits;
            }
            __syncwarp();
            unsigned long long const bits = keptBits[rb & 1];
            if (lane > rb && lane < words)
            {
                unsigned long long fold = 0ULL;
#pragma unroll 8
                for (int32_t r = 0; r < count; ++r)
                {
                    fold |= buf[r * words + lane] & (0ULL - ((bits >> r) & 1ULL));
                }
                removed |= fold;
            }
            if (lane == 0)
            {
                int32_t k = kept;
                for (unsigned long long b = bits; b; b &= b - 1)
                {
                    keep[k++] = rb * 64 + __ffsll(static_cast<long long>(b)) - 1;
                }
            }
        }
        __syncthreads();
        // every thread; lane 0 writes the other slot next, and this one again only after the next barrier
        kept += __popcll(keptBits[rb & 1]);
    }
    for (int32_t k = kept + tid; k < maxDet; k += kSweepThreads)
    {
        keep[k] = -1;
    }
    if (tid == 0)
    {
        nKeep[0] = kept;
    }
}

__device__ __forceinline__ float toFloat(float v) { return v; }
__device__ __forceinline__ float toFloat(__half v) { return __half2float(v); }

// One block per output row: the kept candidate's fields and the BEV features at its cell,
// cell = clamp(trunc((x - x0) * float32(1 / (x1 - x0)) * W)), as gather_bev_features. FP16
// features (an FP16 network's own) are widened exactly, as the cast the FP32 path reads them through.
template <typename T>
__global__ void gatherKept(int32_t const* keep, int32_t const* nKeep, float const* boxes, float const* scores,
    int32_t const* labels, float const* probs, int32_t C, T const* bev, int32_t F, int32_t Hb, int32_t Wb,
    NmsParams p, float* outBoxes, float* outScores, int32_t* outLabels, float* outProbs, float* outFeatures)
{
    int32_t const d = blockIdx.x;
    bool const valid = d < nKeep[0];
    int64_t const i = valid ? keep[d] : 0;
    long long ix = 0, iy = 0;
    if (valid)
    {
        float const* b = boxes + i * 7;
        float const fx = mul(mul(sub(b[0], p.origin[0]), p.invExtent[0]), static_cast<float>(Wb));
        float const fy = mul(mul(sub(b[1], p.origin[1]), p.invExtent[1]), static_cast<float>(Hb));
        ix = min(max(__float2ll_rz(fx), 0LL), static_cast<long long>(Wb - 1)); // .long() truncates
        iy = min(max(__float2ll_rz(fy), 0LL), static_cast<long long>(Hb - 1));
    }
    for (int32_t c = threadIdx.x; c < F; c += blockDim.x)
    {
        outFeatures[static_cast<int64_t>(d) * F + c]
            = valid ? toFloat(bev[(static_cast<int64_t>(c) * Hb + iy) * Wb + ix]) : 0.F;
    }
    for (int32_t c = threadIdx.x; c < C; c += blockDim.x)
    {
        outProbs[d * C + c] = valid ? probs[i * C + c] : 0.F;
    }
    if (threadIdx.x < 7)
    {
        outBoxes[d * 7 + threadIdx.x] = valid ? boxes[i * 7 + threadIdx.x] : 0.F;
    }
    if (threadIdx.x == 0)
    {
        outScores[d] = valid ? scores[i] : 0.F;
        outLabels[d] = valid ? labels[i] : -1;
    }
}

// ----------------------------------------------------------------------------------------------
// Plugin boilerplate shared by both
// ----------------------------------------------------------------------------------------------
template <typename Derived>
class PluginBase : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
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
            return new Derived(static_cast<Derived const&>(*this));
        }
        catch (...)
        {
            return nullptr;
        }
    }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }
    AsciiChar const* getPluginVersion() const noexcept override { return "1"; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mFieldCollection; }

protected:
    void setFields()
    {
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldCollection{};
};

bool linearOf(PluginTensorDesc const& d, bool isInt)
{
    return d.format == TensorFormat::kLINEAR && d.type == (isInt ? DataType::kINT32 : DataType::kFLOAT);
}

// ----------------------------------------------------------------------------------------------
class AnchorTopKPlugin : public PluginBase<AnchorTopKPlugin>
{
public:
    explicit AnchorTopKPlugin(TopKParams const& p)
        : mP(p)
    {
        initFields();
    }
    AnchorTopKPlugin(AnchorTopKPlugin const& o)
        : PluginBase<AnchorTopKPlugin>()
        , mP(o.mP)
    {
        initFields();
    }
    AsciiChar const* getPluginName() const noexcept override { return "AnchorTopK"; }
    int32_t getNbOutputs() const noexcept override { return 6; }

    int32_t getOutputDataTypes(DataType* out, int32_t, DataType const*, int32_t) const noexcept override
    {
        DataType const types[] = {DataType::kFLOAT, DataType::kFLOAT, DataType::kINT32, DataType::kINT32,
            DataType::kFLOAT, DataType::kINT32};
        std::copy(types, types + 6, out);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t,
        IExprBuilder& eb) noexcept override
    {
        auto const* k = eb.constant(mP.k);
        out[0].nbDims = 2;
        out[0].d[0] = k;
        out[0].d[1] = eb.constant(7);
        for (int32_t i : {1, 2, 3})
        {
            out[i].nbDims = 1;
            out[i].d[0] = k;
        }
        out[4].nbDims = 2;
        out[4].d[0] = k;
        out[4].d[1] = eb.constant(mP.numClasses);
        out[5].nbDims = 1;
        out[5].d[0] = eb.constant(1);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override
    {
        // inputs cls, box, dir, anchors; outputs boxes, scores, labels, anchor, class_probs, n
        static bool const kInt[] = {false, false, false, false, false, false, true, true, false, true};
        return linearOf(io[pos].desc, kInt[pos]);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        auto const total = static_cast<int32_t>(in[3].max.d[0]);
        return 4 * align256(static_cast<size_t>(total) * 4) + align256(topkSortBytes(total));
    }

    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        int64_t const H = in[0].dims.d[2];
        int64_t const W = in[0].dims.d[3];
        auto const total = static_cast<int32_t>(in[3].dims.d[0]);
        if (in[0].dims.d[1] != mP.numAnchors * mP.numClasses || in[1].dims.d[1] != mP.numAnchors * 7
            || in[2].dims.d[1] != mP.numAnchors * mP.numDirBins || total != H * W * mP.numAnchors)
        {
            return -1;
        }
        size_t const slot = align256(static_cast<size_t>(total) * 4);
        char* base = static_cast<char*>(workspace);
        auto* keys = reinterpret_cast<uint32_t*>(base);
        auto* keysSorted = reinterpret_cast<uint32_t*>(base + slot);
        auto* values = reinterpret_cast<int32_t*>(base + 2 * slot);
        auto* order = reinterpret_cast<int32_t*>(base + 3 * slot);
        size_t tempBytes = topkSortBytes(total);
        auto const* cls = static_cast<float const*>(inputs[0]);
        scoreKeys<<<blocks(total), kThreads, 0, stream>>>(cls, H * W, mP, total, keys, values);
        cub::DeviceRadixSort::SortPairs(base + 4 * slot, tempBytes, keys, keysSorted, values, order, total, 0, 32, stream);
        decodeCandidates<<<blocks(mP.k), kThreads, 0, stream>>>(keysSorted, order, total, cls,
            static_cast<float const*>(inputs[1]), static_cast<float const*>(inputs[2]), static_cast<float const*>(inputs[3]),
            H * W, mP, static_cast<float*>(outputs[0]), static_cast<float*>(outputs[1]), static_cast<int32_t*>(outputs[2]),
            static_cast<int32_t*>(outputs[3]), static_cast<float*>(outputs[4]), static_cast<int32_t*>(outputs[5]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
    }

private:
    void initFields()
    {
        mFields.clear();
        mFields.emplace_back("num_classes", &mP.numClasses, PluginFieldType::kINT32, 1);
        mFields.emplace_back("num_anchors", &mP.numAnchors, PluginFieldType::kINT32, 1);
        mFields.emplace_back("k", &mP.k, PluginFieldType::kINT32, 1);
        mFields.emplace_back("score_threshold", &mP.threshold, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("dir_offset", &mP.dirOffset, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("num_dir_bins", &mP.numDirBins, PluginFieldType::kINT32, 1);
        setFields();
    }
    TopKParams mP;
};

// ----------------------------------------------------------------------------------------------
class RotatedNMSGatherPlugin : public PluginBase<RotatedNMSGatherPlugin>
{
public:
    explicit RotatedNMSGatherPlugin(NmsParams const& p)
        : mP(p)
    {
        initFields();
    }
    RotatedNMSGatherPlugin(RotatedNMSGatherPlugin const& o)
        : PluginBase<RotatedNMSGatherPlugin>()
        , mP(o.mP)
    {
        initFields();
    }
    AsciiChar const* getPluginName() const noexcept override { return "RotatedNMSGather"; }
    int32_t getNbOutputs() const noexcept override { return 7; }

    int32_t getOutputDataTypes(DataType* out, int32_t, DataType const*, int32_t) const noexcept override
    {
        DataType const types[] = {DataType::kINT32, DataType::kINT32, DataType::kFLOAT, DataType::kFLOAT,
            DataType::kINT32, DataType::kFLOAT, DataType::kFLOAT};
        std::copy(types, types + 7, out);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t,
        IExprBuilder& eb) noexcept override
    {
        auto const* d = eb.constant(mP.maxDet);
        auto rows = [&](int32_t i, IDimensionExpr const* cols) {
            out[i].nbDims = cols ? 2 : 1;
            out[i].d[0] = d;
            if (cols)
            {
                out[i].d[1] = cols;
            }
        };
        rows(0, nullptr);
        out[1].nbDims = 1;
        out[1].d[0] = eb.constant(1);
        rows(2, eb.constant(7));
        rows(3, nullptr);
        rows(4, nullptr);
        rows(5, in[3].d[1]);
        rows(6, in[5].d[1]);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override
    {
        // inputs boxes, scores, labels, class_probs, n, bev (f32 or f16);
        // outputs keep, n_keep, boxes, scores, labels, class_probs, features
        if (pos == 5)
        {
            return io[pos].desc.format == TensorFormat::kLINEAR
                && (io[pos].desc.type == DataType::kFLOAT || io[pos].desc.type == DataType::kHALF);
        }
        static bool const kInt[] = {false, false, true, false, true, false, true, true, false, false, true, false, false};
        return linearOf(io[pos].desc, kInt[pos]);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        auto const K = static_cast<size_t>(in[0].max.d[0]);
        size_t const words = (K + 63) / 64;
        return align256(K * 8 * sizeof(float)) + align256(K * 4 * sizeof(float)) + align256(K * sizeof(float))
            + align256(K * words * sizeof(unsigned long long));
    }

    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        auto const K = static_cast<int32_t>(in[0].dims.d[0]);
        int32_t const words = (K + 63) / 64;
        if (words > 32 || mP.maxDet < 1)
        {
            return -1; // the sweep's warp holds one word of the removed set per lane: K <= 2048
        }
        auto const C = static_cast<int32_t>(in[3].dims.d[1]);
        auto const F = static_cast<int32_t>(in[5].dims.d[1]);
        auto const Hb = static_cast<int32_t>(in[5].dims.d[2]);
        auto const Wb = static_cast<int32_t>(in[5].dims.d[3]);
        char* base = static_cast<char*>(workspace);
        auto* corners = reinterpret_cast<float*>(base);
        base += align256(static_cast<size_t>(K) * 8 * sizeof(float));
        auto* bounds = reinterpret_cast<float*>(base);
        base += align256(static_cast<size_t>(K) * 4 * sizeof(float));
        auto* area = reinterpret_cast<float*>(base);
        base += align256(static_cast<size_t>(K) * sizeof(float));
        auto* mask = reinterpret_cast<unsigned long long*>(base);
        auto const* boxes = static_cast<float const*>(inputs[0]);
        auto const* nCand = static_cast<int32_t const*>(inputs[4]);
        auto* keep = static_cast<int32_t*>(outputs[0]);
        auto* nKeep = static_cast<int32_t*>(outputs[1]);
        boxGeometry<<<blocks(K), kThreads, 0, stream>>>(boxes, nCand, K, corners, bounds, area);
        suppressionMask<<<blocks(static_cast<int64_t>(K) * words * 32), kThreads, 0, stream>>>(corners, bounds, area,
            nCand, K, words, mP.iouThreshold, mask);
        greedySweep<<<1, kSweepThreads, 2 * 64 * words * sizeof(unsigned long long), stream>>>(mask, nCand, words,
            mP.maxDet, keep, nKeep);
        auto const* scores = static_cast<float const*>(inputs[1]);
        auto const* labels = static_cast<int32_t const*>(inputs[2]);
        auto const* probs = static_cast<float const*>(inputs[3]);
        auto* out = reinterpret_cast<float* const*>(outputs);
        if (in[5].type == DataType::kHALF)
        {
            gatherKept<__half><<<mP.maxDet, 128, 0, stream>>>(keep, nKeep, boxes, scores, labels, probs, C,
                static_cast<__half const*>(inputs[5]), F, Hb, Wb, mP, out[2], out[3],
                static_cast<int32_t*>(outputs[4]), out[5], out[6]);
        }
        else
        {
            gatherKept<float><<<mP.maxDet, 128, 0, stream>>>(keep, nKeep, boxes, scores, labels, probs, C,
                static_cast<float const*>(inputs[5]), F, Hb, Wb, mP, out[2], out[3],
                static_cast<int32_t*>(outputs[4]), out[5], out[6]);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
    }

private:
    void initFields()
    {
        mFields.clear();
        mFields.emplace_back("iou_threshold", &mP.iouThreshold, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("max_det", &mP.maxDet, PluginFieldType::kINT32, 1);
        mFields.emplace_back("bev_origin", mP.origin, PluginFieldType::kFLOAT32, 2);
        mFields.emplace_back("bev_inv_extent", mP.invExtent, PluginFieldType::kFLOAT32, 2);
        setFields();
    }
    NmsParams mP;
};

// ----------------------------------------------------------------------------------------------
template <typename Plugin, typename Params>
class Creator : public IPluginCreatorV3One
{
public:
    Creator(char const* name, std::vector<PluginField> fields, Params (*parse)(PluginFieldCollection const*))
        : mName(name)
        , mFields(std::move(fields))
        , mParse(parse)
    {
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }
    AsciiChar const* getPluginName() const noexcept override { return mName; }
    AsciiChar const* getPluginVersion() const noexcept override { return "1"; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFieldCollection; }
    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        try
        {
            return new Plugin(mParse(fc));
        }
        catch (...)
        {
            return nullptr;
        }
    }

private:
    char const* mName;
    std::vector<PluginField> mFields;
    Params (*mParse)(PluginFieldCollection const*);
    PluginFieldCollection mFieldCollection{};
};

template <typename T>
void read(PluginFieldCollection const* fc, char const* name, T* dst, int32_t count = 1)
{
    for (int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i)
    {
        if (fc->fields[i].data != nullptr && !std::strcmp(fc->fields[i].name, name))
        {
            std::memcpy(dst, fc->fields[i].data, sizeof(T) * std::min(count, fc->fields[i].length));
        }
    }
}

TopKParams parseTopK(PluginFieldCollection const* fc)
{
    TopKParams p{};
    read(fc, "num_classes", &p.numClasses);
    read(fc, "num_anchors", &p.numAnchors);
    read(fc, "k", &p.k);
    read(fc, "score_threshold", &p.threshold);
    read(fc, "dir_offset", &p.dirOffset);
    read(fc, "num_dir_bins", &p.numDirBins);
    return p;
}

NmsParams parseNms(PluginFieldCollection const* fc)
{
    NmsParams p{};
    read(fc, "iou_threshold", &p.iouThreshold);
    read(fc, "max_det", &p.maxDet);
    read(fc, "bev_origin", p.origin, 2);
    read(fc, "bev_inv_extent", p.invExtent, 2);
    return p;
}
} // namespace

IPluginCreatorInterface* anchorTopKCreator()
{
    static Creator<AnchorTopKPlugin, TopKParams> sCreator("AnchorTopK",
        {PluginField("num_classes", nullptr, PluginFieldType::kINT32, 1),
            PluginField("num_anchors", nullptr, PluginFieldType::kINT32, 1),
            PluginField("k", nullptr, PluginFieldType::kINT32, 1),
            PluginField("score_threshold", nullptr, PluginFieldType::kFLOAT32, 1),
            PluginField("dir_offset", nullptr, PluginFieldType::kFLOAT32, 1),
            PluginField("num_dir_bins", nullptr, PluginFieldType::kINT32, 1)},
        parseTopK);
    return &sCreator;
}

IPluginCreatorInterface* rotatedNmsGatherCreator()
{
    static Creator<RotatedNMSGatherPlugin, NmsParams> sCreator("RotatedNMSGather",
        {PluginField("iou_threshold", nullptr, PluginFieldType::kFLOAT32, 1),
            PluginField("max_det", nullptr, PluginFieldType::kINT32, 1),
            PluginField("bev_origin", nullptr, PluginFieldType::kFLOAT32, 2),
            PluginField("bev_inv_extent", nullptr, PluginFieldType::kFLOAT32, 2)},
        parseNms);
    return &sCreator;
}

} // namespace perceptnet
