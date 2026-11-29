// hand_kernels.cuh -- the hand-written CUDA baselines for Part 8.
//
// Two baselines per workload, written the way an experienced CUDA programmer would:
//
//   hand_unfused  one kernel per IR operation, one thread per element. This is what eager
//                 execution does and what an author does before thinking about memory traffic.
//   hand_fused    the best structure we know how to write by hand: float4 loads, grid-stride
//                 loops, warp-shuffle block reductions with one atomicAdd per block, and
//                 recomputation instead of materialization when that moves fewer bytes.
//
// hand_fused is the ceiling Hammer is judged against. If CUDA Hammer's generated code beats it, the
// harness reports that; if not, it reports that too. These kernels are also run through
// cuda_shim.hpp on the CPU (112_shim_test.cc), so every baseline is checked for correctness
// before any timing is trusted.
//
// Include after hammer_registry.cuh (it supplies HammerPlan, hammer_sm_count() and HAMMER_LAUNCH).
//
// INDEPENDENCE FROM THE COMPILER UNDER TEST. The baselines must not share a launch heuristic with CUDA Hammer, or a
// defect in it would lower Hammer, the "ceiling" and the copy "roof" together and claim C1 could not see it. The
// hand_fused plans and the stream kernel therefore size their own grids (hand_grid) and every one of them is
// registered three times, with 1, 2 and 4 resident waves of blocks (ids *_w1, *_w2, *_w4). The collector keeps the
// best of the three, so the ceiling is the best of a small sweep while CUDA Hammer is judged at ONE fixed setting.
#pragma once
#include <map>
#ifndef HAMMER_PROBE_CAP
#define HAMMER_PROBE_CAP() 0
#endif

inline int g_hand_waves = 1;   // set by the _w1/_w2/_w4 wrappers below
template <class K> static inline unsigned hand_grid(K kernel, long long work) {
    static std::map<const void*, int> cache;
    const void* key = reinterpret_cast<const void*>(kernel);
    auto it = cache.find(key);
    if (it == cache.end()) { int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 256, 0); if (nb < 1) nb = 1; it = cache.emplace(key, nb).first; }
    long long cap = static_cast<long long>(it->second) * hammer_sm_count() * g_hand_waves;
    long long b = (work + 255) / 256;
    if (b < 1) b = 1;
    if (b > cap) b = cap;
    if (HAMMER_PROBE_CAP() > 0 && b > HAMMER_PROBE_CAP()) b = HAMMER_PROBE_CAP();
    return static_cast<unsigned>(b);
}

// ---- building blocks -------------------------------------------------------------------------
__device__ __forceinline__ void hand_block_sum_atomic(float v, float* out) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ float ws[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) ws[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < static_cast<int>(blockDim.x >> 5)) ? ws[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) atomicAdd(out, v);
    }
}

// ---- unfused kernels: one per operation, one thread per element ------------------------------
__global__ void hk_relu(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(0.0f, x[i]);
}
// y operand either has n elements or is a scalar (ybc != 0 -> read y[0]).
__global__ void hk_mul(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, long long n, int ybc) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] * y[ybc ? 0 : i];
}
__global__ void hk_add(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, long long n, int ybc) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[ybc ? 0 : i];
}
// scalar (op) vector, scalar first: out[i] = s[0] + y[i]
__global__ void hk_add_sv(const float* __restrict__ s, const float* __restrict__ y, float* __restrict__ out, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s[0] + y[i];
}
__global__ void hk_scalar_mul(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = x[0] * y[0];
}
// Grid-stride so the grid is one occupancy wave, not n/256 blocks: one atomic per block at n = 2^26 would be 262144
// atomics into a running sum of ~5e7 (fp32 ulp 4), which rounds each ~208-valued partial away and fails the
// 2e-5 check for a CORRECT kernel (Chapter 37, Section 37.3). A fixed wave keeps the atomics near one thousand.
__global__ void hk_sum_simple(const float* __restrict__ x, float* __restrict__ out, long long n) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    float v = 0.0f;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) v += x[i];
    hand_block_sum_atomic(v, out);
}

// ---- fused kernels ---------------------------------------------------------------------------
__global__ void hk_stream_copy4(const float* __restrict__ x, float* __restrict__ out, long long n4) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride)
        reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(x)[i];
}
__global__ void hk_chain8_4(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                            float* __restrict__ y, long long n4) {
    const float bb = b[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], vc = reinterpret_cast<const float4*>(c)[i], r;
        r.x = fmaxf(0.0f, fmaxf(0.0f, va.x * bb + vc.x) * bb + vc.x) * bb + vc.x;
        r.y = fmaxf(0.0f, fmaxf(0.0f, va.y * bb + vc.y) * bb + vc.y) * bb + vc.y;
        r.z = fmaxf(0.0f, fmaxf(0.0f, va.z * bb + vc.z) * bb + vc.z) * bb + vc.z;
        r.w = fmaxf(0.0f, fmaxf(0.0f, va.w * bb + vc.w) * bb + vc.w) * bb + vc.w;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_chain8_1(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                            float* __restrict__ y, long long n) {
    const float bb = b[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = fmaxf(0.0f, fmaxf(0.0f, a[i] * bb + c[i]) * bb + c[i]) * bb + c[i];
}
__global__ void hk_sumchain_4(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ out, long long n4) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], vc = reinterpret_cast<const float4*>(c)[i];
        acc += (fmaxf(0.0f, va.x * vc.x + va.x) * vc.x + fmaxf(0.0f, va.y * vc.y + va.y) * vc.y) +
               (fmaxf(0.0f, va.z * vc.z + va.z) * vc.z + fmaxf(0.0f, va.w * vc.w + va.w) * vc.w);
    }
    hand_block_sum_atomic(acc, out);
}
__global__ void hk_sumchain_1(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ out, long long n) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        acc += fmaxf(0.0f, a[i] * c[i] + a[i]) * c[i];
    hand_block_sum_atomic(acc, out);
}
// diamond: t5 = (((relu(a)*b)+b)*b)+b ; s = sum(t5) ; y = s + t5*b. Recompute t5 instead of storing it.
__device__ __forceinline__ float diamond_t5(float a, float b) { return ((fmaxf(0.0f, a) * b) + b) * b + b; }
__global__ void hk_diamond_sum_4(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ s, long long n4) {
    const float bb = b[0];
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i];
        acc += (diamond_t5(va.x, bb) + diamond_t5(va.y, bb)) + (diamond_t5(va.z, bb) + diamond_t5(va.w, bb));
    }
    hand_block_sum_atomic(acc, s);
}
__global__ void hk_diamond_sum_1(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ s, long long n) {
    const float bb = b[0];
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) acc += diamond_t5(a[i], bb);
    hand_block_sum_atomic(acc, s);
}
__global__ void hk_diamond_out_4(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                 float* __restrict__ y, long long n4) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], r;
        r.x = ss + diamond_t5(va.x, bb) * bb; r.y = ss + diamond_t5(va.y, bb) * bb;
        r.z = ss + diamond_t5(va.z, bb) * bb; r.w = ss + diamond_t5(va.w, bb) * bb;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_diamond_out_1(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                 float* __restrict__ y, long long n) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = ss + diamond_t5(a[i], bb) * bb;
}
__global__ void hk_sum_4(const float* __restrict__ x, float* __restrict__ out, long long n4) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    hand_block_sum_atomic(acc, out);
}
__global__ void hk_sum_1(const float* __restrict__ x, float* __restrict__ out, long long n) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) acc += x[i];
    hand_block_sum_atomic(acc, out);
}
// y = x + ((s*inv)*neg)
__global__ void hk_center_4(const float* __restrict__ x, const float* __restrict__ s, const float* __restrict__ inv,
                            const float* __restrict__ neg, float* __restrict__ y, long long n4) {
    const float nm = (s[0] * inv[0]) * neg[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        reinterpret_cast<float4*>(y)[i] = make_float4(v.x + nm, v.y + nm, v.z + nm, v.w + nm);
    }
}
__global__ void hk_center_1(const float* __restrict__ x, const float* __restrict__ s, const float* __restrict__ inv,
                            const float* __restrict__ neg, float* __restrict__ y, long long n) {
    const float nm = (s[0] * inv[0]) * neg[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = x[i] + nm;
}

// POST-HOC (Chapter 41.9): the same two output kernels walking the array from the END. The sum kernel above visits ascending
// indices, so the last slice of `a` it read is the one most likely to still be in L2; starting the output pass there lets the
// first loads of the pass hit in L2. Same arithmetic, same inputs per element, different visit order. This is the hand-CUDA twin of
// the generated plan diamond_fused_v2_remat_rev: the comparison between "backwards" variants is made between like and like.
__global__ void hk_diamond_out_4_rev(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                     float* __restrict__ y, long long n4) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n4; j += stride) {
        const long long i = n4 - 1 - j;
        float4 va = reinterpret_cast<const float4*>(a)[i], r;
        r.x = ss + diamond_t5(va.x, bb) * bb; r.y = ss + diamond_t5(va.y, bb) * bb;
        r.z = ss + diamond_t5(va.z, bb) * bb; r.w = ss + diamond_t5(va.w, bb) * bb;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_diamond_out_1_rev(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                     float* __restrict__ y, long long n) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n; j += stride) {
        const long long i = n - 1 - j;
        y[i] = ss + diamond_t5(a[i], bb) * bb;
    }
}

// ---- launchers: same d[] convention as the generated plans (index = position in the node list) --
#define HK_PLAIN(n) static_cast<unsigned>(((n) + 255) / 256)

// diamond, unfused. nodes: a b t1 t2 t3 t4 t5 s y2 y
inline void hand_run_diamond_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *t1 = d[2], *t2 = d[3], *t3 = d[4], *t4 = d[5], *t5 = d[6], *s = d[7], *y2 = d[8], *y = d[9];
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, a, t1, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t1, b, t2, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t2, b, t3, n, 1);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, b, t4, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t4, b, t5, n, 1);
    cudaMemsetAsync(s, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, t5, s, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t5, b, y2, n, 1);
    HAMMER_LAUNCH(hk_add_sv, HK_PLAIN(n), 256, st, s, y2, y, n);
}
// diamond, hand fused with recomputation. nodes: a b s y
inline void hand_run_diamond_fused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *s = d[2], *y = d[3];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_diamond_sum_4, hand_grid(hk_diamond_sum_4, n / 4), 256, st, a, b, s, n / 4);
        HAMMER_LAUNCH(hk_diamond_out_4, hand_grid(hk_diamond_out_4, n / 4), 256, st, a, b, s, y, n / 4);
    } else {
        HAMMER_LAUNCH(hk_diamond_sum_1, hand_grid(hk_diamond_sum_1, n), 256, st, a, b, s, n);
        HAMMER_LAUNCH(hk_diamond_out_1, hand_grid(hk_diamond_out_1, n), 256, st, a, b, s, y, n);
    }
}
// diamond, hand fused with recomputation, output pass backwards (post-hoc twin of diamond_fused_v2_remat_rev). nodes: a b s y
inline void hand_run_diamond_fused_rev(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *s = d[2], *y = d[3];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_diamond_sum_4, hand_grid(hk_diamond_sum_4, n / 4), 256, st, a, b, s, n / 4);
        HAMMER_LAUNCH(hk_diamond_out_4_rev, hand_grid(hk_diamond_out_4_rev, n / 4), 256, st, a, b, s, y, n / 4);
    } else {
        HAMMER_LAUNCH(hk_diamond_sum_1, hand_grid(hk_diamond_sum_1, n), 256, st, a, b, s, n);
        HAMMER_LAUNCH(hk_diamond_out_1_rev, hand_grid(hk_diamond_out_1_rev, n), 256, st, a, b, s, y, n);
    }
}
// chain8, unfused. nodes: a b c t1 t2 t3 t4 t5 t6 t7 y
inline void hand_run_chain8_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *c = d[2], *t1 = d[3], *t2 = d[4], *t3 = d[5], *t4 = d[6], *t5 = d[7], *t6 = d[8], *t7 = d[9], *y = d[10];
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, a, b, t1, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t1, c, t2, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t2, t3, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, b, t4, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t4, c, t5, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t5, t6, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t6, b, t7, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t7, c, y, n, 0);
}
// chain8, hand fused. nodes: a b c y
inline void hand_run_chain8_fused(float** d, long long n, cudaStream_t st) {
    if ((n & 3) == 0) { HAMMER_LAUNCH(hk_chain8_4, hand_grid(hk_chain8_4, n / 4), 256, st, d[0], d[1], d[2], d[3], n / 4); }
    else { HAMMER_LAUNCH(hk_chain8_1, hand_grid(hk_chain8_1, n), 256, st, d[0], d[1], d[2], d[3], n); }
}
// sumchain, unfused. nodes: a c t1 t2 t3 t4 y
inline void hand_run_sumchain_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *c = d[1], *t1 = d[2], *t2 = d[3], *t3 = d[4], *t4 = d[5], *y = d[6];
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, a, c, t1, n, 0);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t1, a, t2, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t2, t3, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, c, t4, n, 0);
    cudaMemsetAsync(y, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, t4, y, n);
}
// sumchain, hand fused. nodes: a c y
inline void hand_run_sumchain_fused(float** d, long long n, cudaStream_t st) {
    cudaMemsetAsync(d[2], 0, sizeof(float), st);
    if ((n & 3) == 0) { HAMMER_LAUNCH(hk_sumchain_4, hand_grid(hk_sumchain_4, n / 4), 256, st, d[0], d[1], d[2], n / 4); }
    else { HAMMER_LAUNCH(hk_sumchain_1, hand_grid(hk_sumchain_1, n), 256, st, d[0], d[1], d[2], n); }
}
// meancenter, unfused. nodes: x inv neg s m nm y
inline void hand_run_meancenter_unfused(float** d, long long n, cudaStream_t st) {
    float *x = d[0], *inv = d[1], *neg = d[2], *s = d[3], *m = d[4], *nm = d[5], *y = d[6];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, x, s, n);
    HAMMER_LAUNCH(hk_scalar_mul, 1, 32, st, s, inv, m);
    HAMMER_LAUNCH(hk_scalar_mul, 1, 32, st, m, neg, nm);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, x, nm, y, n, 1);
}
// meancenter, hand fused (two kernels: the reduction is a global barrier). nodes: x inv neg s y
inline void hand_run_meancenter_fused(float** d, long long n, cudaStream_t st) {
    cudaMemsetAsync(d[3], 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_sum_4, hand_grid(hk_sum_4, n / 4), 256, st, d[0], d[3], n / 4);
        HAMMER_LAUNCH(hk_center_4, hand_grid(hk_center_4, n / 4), 256, st, d[0], d[3], d[1], d[2], d[4], n / 4);
    } else {
        HAMMER_LAUNCH(hk_sum_1, hand_grid(hk_sum_1, n), 256, st, d[0], d[3], n);
        HAMMER_LAUNCH(hk_center_1, hand_grid(hk_center_1, n), 256, st, d[0], d[3], d[1], d[2], d[4], n);
    }
}
// stream: the machine's achievable copy bandwidth. nodes: x y
inline void hand_run_stream(float** d, long long n, cudaStream_t st) {
    HAMMER_LAUNCH(hk_stream_copy4, hand_grid(hk_stream_copy4, n / 4), 256, st, d[0], d[1], n / 4);
}

// ---- hand plan table (same HammerPlan struct as the generated plans) ---------------------------
static const char* const hh_d_un[] = {"a", "b", "t1", "t2", "t3", "t4", "t5", "s", "y2", "y"};
static const int hhk_d_un[] = {0, 0, 2, 2, 2, 2, 2, 2, 2, 3};
static const int hhs_d_un[] = {1, 0, 1, 1, 1, 1, 1, 0, 1, 1};
static const char* const hh_d_fu[] = {"a", "b", "s", "y"};
static const int hhk_d_fu[] = {0, 0, 2, 3};
static const int hhs_d_fu[] = {1, 0, 0, 1};
static const char* const hh_c_un[] = {"a", "b", "c", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "y"};
static const int hhk_c_un[] = {0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 3};
static const int hhs_c_un[] = {1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const char* const hh_c_fu[] = {"a", "b", "c", "y"};
static const int hhk_c_fu[] = {0, 0, 0, 3};
static const int hhs_c_fu[] = {1, 0, 1, 1};
static const char* const hh_s_un[] = {"a", "c", "t1", "t2", "t3", "t4", "y"};
static const int hhk_s_un[] = {0, 0, 2, 2, 2, 2, 3};
static const int hhs_s_un[] = {1, 1, 1, 1, 1, 1, 0};
static const char* const hh_s_fu[] = {"a", "c", "y"};
static const int hhk_s_fu[] = {0, 0, 3};
static const int hhs_s_fu[] = {1, 1, 0};
static const char* const hh_m_un[] = {"x", "inv", "neg", "s", "m", "nm", "y"};
static const int hhk_m_un[] = {0, 0, 0, 2, 2, 2, 3};
static const int hhs_m_un[] = {1, 0, 0, 0, 0, 0, 1};
static const char* const hh_m_fu[] = {"x", "inv", "neg", "s", "y"};
static const int hhk_m_fu[] = {0, 0, 0, 2, 3};
static const int hhs_m_fu[] = {1, 0, 0, 0, 1};
static const char* const hh_st[] = {"x", "y"};
static const int hhk_st[] = {0, 3};
static const int hhs_st[] = {1, 1};

// wave variants: the same launcher with 1, 2 or 4 resident waves of blocks (see the header comment)
#define HAND_WAVES(fn) \
    inline void fn##_w1(float** d, long long n, cudaStream_t st) { g_hand_waves = 1; fn(d, n, st); } \
    inline void fn##_w2(float** d, long long n, cudaStream_t st) { g_hand_waves = 2; fn(d, n, st); } \
    inline void fn##_w4(float** d, long long n, cudaStream_t st) { g_hand_waves = 4; fn(d, n, st); }
HAND_WAVES(hand_run_diamond_fused)
HAND_WAVES(hand_run_diamond_fused_rev)
HAND_WAVES(hand_run_chain8_fused)
HAND_WAVES(hand_run_sumchain_fused)
HAND_WAVES(hand_run_meancenter_fused)
HAND_WAVES(hand_run_stream)

static const HammerPlan hand_plans[] = {
    {"diamond_hand_unfused", "diamond", "hand_unfused", 0, 8, 15.0, 10, hh_d_un, hhk_d_un, hhs_d_un, hand_run_diamond_unfused},
    {"diamond_hand_fused_w1", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w1},
    {"diamond_hand_fused_w2", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w2},
    {"diamond_hand_fused_w4", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w4},
    {"diamond_hand_fused_rev_w1", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w1},
    {"diamond_hand_fused_rev_w2", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w2},
    {"diamond_hand_fused_rev_w4", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w4},
    {"chain8_hand_unfused", "chain8", "hand_unfused", 0, 8, 19.0, 11, hh_c_un, hhk_c_un, hhs_c_un, hand_run_chain8_unfused},
    {"chain8_hand_fused_w1", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w1},
    {"chain8_hand_fused_w2", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w2},
    {"chain8_hand_fused_w4", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w4},
    {"sumchain_hand_unfused", "sumchain", "hand_unfused", 0, 5, 12.0, 7, hh_s_un, hhk_s_un, hhs_s_un, hand_run_sumchain_unfused},
    {"sumchain_hand_fused_w1", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w1},
    {"sumchain_hand_fused_w2", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w2},
    {"sumchain_hand_fused_w4", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w4},
    {"meancenter_hand_unfused", "meancenter", "hand_unfused", 0, 4, 3.0, 7, hh_m_un, hhk_m_un, hhs_m_un, hand_run_meancenter_unfused},
    {"meancenter_hand_fused_w1", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w1},
    {"meancenter_hand_fused_w2", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w2},
    {"meancenter_hand_fused_w4", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w4},
    {"stream_hand_fused_w1", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w1},
    {"stream_hand_fused_w2", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w2},
    {"stream_hand_fused_w4", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w4},
};
static const int hand_num_plans = static_cast<int>(sizeof(hand_plans) / sizeof(hand_plans[0]));
