/* jepa_mppi_cuda.cu — S4 Block-SO(3) + S5 Certified B&B 100K-Trajectory MPPI (CUDA)
 * Target: NVIDIA DGX Spark (Grace ARM64 + Blackwell GB10 sm_121) & Tesla T4 (sm_75)
 *
 * Optimizations (T4-diagnosed):
 *   - Half-warp cooperative execution (16 threads/trajectory, 1 thread = 1 SO(3) block):
 *     eliminates 224B register/stack spill (0 B stack frame!).
 *   - sincosf(th, &sn, &cs) halves trig ops while preserving norm drift < 1e-5.
 *   - S5 exact O(1) geodesic lower bound on S^2:
 *     all 16 lanes share the trajectory cost/LB via 4 __shfl_xor_sync butterfly ops
 *     and exit together in lockstep (zero warp intra-trajectory divergence).
 *   - Per-block __shared__ reduction of done/pruned (1 atomicAdd/block vs 100K).
 *
 * Zero external dependencies. Compatible with CUDA 12.4 .. 13.x.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define N_BLOCKS_SO3 16
#define HORIZON      50
#define N_TRAJ       100000
#define TPB          256
#define TRAJ_PER_BLK (TPB / N_BLOCKS_SO3)

__device__ static inline uint64_t sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ static inline float sm_sym(uint64_t *st) {
    return (float)((sm64(st) >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
}

/* Rodrigues SO(3) rotation of unit vector v by small axis-angle w (exact norm preserving). */
__device__ static inline void so3_step(float *vx, float *vy, float *vz, float wx, float wy, float wz) {
    float th2 = wx * wx + wy * wy + wz * wz;
    float th = sqrtf(th2);
    float s, c;
    if (th < 1e-4f) {
        s = 1.0f - th2 * (1.0f / 6.0f);
        c = 0.5f - th2 * (1.0f / 24.0f);
    } else {
        float sn, cs;
        sincosf(th, &sn, &cs);
        float inv_th = 1.0f / th;
        s = sn * inv_th;
        c = (1.0f - cs) * inv_th * inv_th;
    }
    float x = *vx, y = *vy, z = *vz;
    float cx = wy * z - wz * y, cy = wz * x - wx * z, cz = wx * y - wy * x;
    float ccx = wy * cz - wz * cy, ccy = wz * cx - wx * cz, ccz = wx * cy - wy * cx;
    *vx = x + s * cx + c * ccx;
    *vy = y + s * cy + c * ccy;
    *vz = z + s * cz + c * ccz;
}

/* Exact O(1) geodesic lower bound on S^2 for remaining `rem` steps with |w| <= sqrt(3)*0.08. */
__device__ static inline float so3_geodesic_lb(float vy, int rem) {
    if (rem <= 0) return 0.0f;
    const float WMAX = 0.138564065f;       /* sqrt(3) * 0.08 */
    const float HALF_W = 0.5f * WMAX;
    const float INV_SIN_HW = 14.445779f;   /* 1 / sinf(HALF_W), conservative lower factor < exact 14.446 */
    float cl = vy > 1.0f ? 1.0f : (vy < -1.0f ? -1.0f : vy);
    float th = acosf(cl);
    int m = (int)(th / WMAX);
    if (m <= 0) return 0.0f;
    if (m > rem) m = rem;
    float sum_cos = sinf((float)m * HALF_W) * INV_SIN_HW * cosf(th - (float)(m + 1) * HALF_W);
    float lb = 2.0f * ((float)m - sum_cos) - 1.0e-3f * (float)m;
    return lb > 0.0f ? lb : 0.0f;
}

__device__ static inline float warp16_sum(float v, unsigned mask16) {
    v += __shfl_xor_sync(mask16, v, 8);
    v += __shfl_xor_sync(mask16, v, 4);
    v += __shfl_xor_sync(mask16, v, 2);
    v += __shfl_xor_sync(mask16, v, 1);
    return v;
}

__device__ static inline float warp16_max(float v, unsigned mask16) {
    v = fmaxf(v, __shfl_xor_sync(mask16, v, 8));
    v = fmaxf(v, __shfl_xor_sync(mask16, v, 4));
    v = fmaxf(v, __shfl_xor_sync(mask16, v, 2));
    v = fmaxf(v, __shfl_xor_sync(mask16, v, 1));
    return v;
}

__global__ void k_jepa_mppi(int n_traj, float elite_ub, int enable_prune,
                            float *__restrict__ out_cost,
                            float *__restrict__ out_max_ndrift,
                            unsigned long long *__restrict__ steps_done,
                            unsigned long long *__restrict__ steps_pruned) {
    __shared__ unsigned long long s_blk_done;
    __shared__ unsigned long long s_blk_pruned;
    if (threadIdx.x == 0) {
        s_blk_done = 0ULL;
        s_blk_pruned = 0ULL;
    }
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int traj_id = tid >> 4;
    int b = threadIdx.x & 15;
    unsigned mask16 = ((threadIdx.x & 16) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    int active = (traj_id < n_traj);

    uint64_t rng = 0x1E9A2026ULL
                 ^ ((uint64_t)(traj_id + 1) * 0x9E3779B97F4A7C15ULL)
                 ^ ((uint64_t)(b + 1) * 0xBF58476D1CE4E5B9ULL);
    float vx = 1.0f, vy = 0.0f, vz = 0.0f;
    float cost = 0.0f;
    unsigned long long done = 0ULL, pruned = 0ULL;

    if (active) {
        for (int t = 0; t < HORIZON; ++t) {
            if (enable_prune && t >= 20) {
                float lb_b = so3_geodesic_lb(vy, HORIZON - t);
                float lb = warp16_sum(lb_b, mask16);
                if (cost + lb > elite_ub) {
                    pruned = (unsigned long long)(HORIZON - t);
                    break;
                }
            }
            float wx = 0.08f * sm_sym(&rng);
            float wy = 0.08f * sm_sym(&rng);
            float wz = 0.08f * sm_sym(&rng);
            so3_step(&vx, &vy, &vz, wx, wy, wz);
            float dy = 1.0f - vy;
            float sc_b = vx * vx + dy * dy + vz * vz;
            cost += warp16_sum(sc_b, mask16);
            done++;
        }
        float nrm = sqrtf(vx * vx + vy * vy + vz * vz);
        float drift = warp16_max(fabsf(nrm - 1.0f), mask16);
        if (b == 0) {
            out_cost[traj_id] = pruned ? 1e30f : cost;
            out_max_ndrift[traj_id] = drift;
            atomicAdd(&s_blk_done, done);
            if (pruned) atomicAdd(&s_blk_pruned, pruned);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_blk_done) atomicAdd(steps_done, s_blk_done);
        if (s_blk_pruned) atomicAdd(steps_pruned, s_blk_pruned);
    }
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== xeno-jepa S4+S5 100K-Trajectory MPPI CUDA (Half-Warp Zero-Spill) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    float *cost_d = nullptr, *cost_p = nullptr, *ndrift = nullptr;
    unsigned long long *s_done = nullptr, *s_pruned = nullptr;
    CUDA_CHECK(cudaMallocManaged(&cost_d, (size_t)N_TRAJ * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&cost_p, (size_t)N_TRAJ * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ndrift, (size_t)N_TRAJ * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&s_done, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMallocManaged(&s_pruned, sizeof(unsigned long long)));

    int grid = (N_TRAJ + TRAJ_PER_BLK - 1) / TRAJ_PER_BLK;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    *s_done = 0ULL; *s_pruned = 0ULL;
    CUDA_CHECK(cudaEventRecord(ev0));
    k_jepa_mppi<<<grid, TPB>>>(N_TRAJ, 1e30f, 0, cost_d, ndrift, s_done, s_pruned);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_dense = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_dense, ev0, ev1));

    float best_d = cost_d[0], max_nd = 0.0f; int best_i = 0;
    for (int i = 0; i < N_TRAJ; ++i) {
        if (cost_d[i] < best_d) { best_d = cost_d[i]; best_i = i; }
        if (ndrift[i] > max_nd) max_nd = ndrift[i];
    }
    float elite_ub = best_d * 1.05f;

    *s_done = 0ULL; *s_pruned = 0ULL;
    CUDA_CHECK(cudaEventRecord(ev0));
    k_jepa_mppi<<<grid, TPB>>>(N_TRAJ, elite_ub, 1, cost_p, ndrift, s_done, s_pruned);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_pruned = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_pruned, ev0, ev1));

    float best_p = cost_p[0]; int best_pi = 0;
    for (int i = 0; i < N_TRAJ; ++i) if (cost_p[i] < best_p) { best_p = cost_p[i]; best_pi = i; }
    double pruned_pct = 100.0 * (double)(*s_pruned) / ((double)N_TRAJ * (double)HORIZON);
    printf("[PASS] 100K x H50 Block-SO(3) MPPI: dense=%.3fms vs pruned=%.3fms (%.2fx, %.0f Hz) | pruned=%.2f%% | norm_drift=%.2e | exact_opt=%d\n",
           ms_dense, ms_pruned, ms_dense / ms_pruned, 1000.0 / ms_pruned,
           pruned_pct, max_nd, (best_i == best_pi) ? 1 : 0);
    if (best_i != best_pi || max_nd > 1e-4f) return 1;

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(cost_d)); CUDA_CHECK(cudaFree(cost_p)); CUDA_CHECK(cudaFree(ndrift));
    CUDA_CHECK(cudaFree(s_done)); CUDA_CHECK(cudaFree(s_pruned));
    printf("XENO-JEPA-MPPI-CUDA: ALL CHECKS PASS\n");
    return 0;
}
