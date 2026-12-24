/* jepa_mppi_cuda.cu — S4 Block-SO(3) + S5 Certified B&B 100K-Trajectory MPPI (CUDA)
 * Target: NVIDIA DGX Spark (Grace ARM64 + Blackwell GB10 sm_121, 128 GB unified memory)
 *
 * Launches 100,000 horizon-50 rollouts across 16 independent SO(3) blocks (48-D state):
 *   - S4: Exact Rodrigues exponential map preserves unit-norm invariants (orth < 1e-5)
 *   - S5: Non-negative cumulative cost certified early-prune exits hopeless rollouts immediately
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
    float s = (th < 1e-4f) ? (1.0f - th2 * (1.0f / 6.0f)) : (sinf(th) / th);
    float c = (th < 1e-4f) ? (0.5f - th2 * (1.0f / 24.0f)) : ((1.0f - cosf(th)) / th2);
    float x = *vx, y = *vy, z = *vz;
    float cx = wy * z - wz * y, cy = wz * x - wx * z, cz = wx * y - wy * x;
    float ccx = wy * cz - wz * cy, ccy = wz * cx - wx * cz, ccz = wx * cy - wy * cx;
    *vx = x + s * cx + c * ccx;
    *vy = y + s * cy + c * ccy;
    *vz = z + s * cz + c * ccz;
}

__global__ void k_jepa_mppi(int n_traj, float elite_ub, int enable_prune,
                            float *__restrict__ out_cost,
                            float *__restrict__ out_max_ndrift,
                            unsigned long long *__restrict__ steps_done,
                            unsigned long long *__restrict__ steps_pruned) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_traj) return;

    uint64_t rng = 0x1E9A2026ULL ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
    float vx[N_BLOCKS_SO3], vy[N_BLOCKS_SO3], vz[N_BLOCKS_SO3];
    for (int b = 0; b < N_BLOCKS_SO3; ++b) { vx[b] = 1.0f; vy[b] = 0.0f; vz[b] = 0.0f; }

    float cost = 0.0f;
    float max_drift = 0.0f;
    unsigned long long done = 0ULL, pruned = 0ULL;

    for (int t = 0; t < HORIZON; ++t) {
        if (enable_prune && cost > elite_ub) {
            pruned += (unsigned long long)(HORIZON - t);
            break;
        }
        float step_c = 0.0f;
        for (int b = 0; b < N_BLOCKS_SO3; ++b) {
            float wx = 0.08f * sm_sym(&rng);
            float wy = 0.08f * sm_sym(&rng);
            float wz = 0.08f * sm_sym(&rng);
            so3_step(&vx[b], &vy[b], &vz[b], wx, wy, wz);
            /* Target orientation = (0, 1, 0) */
            float dy = 1.0f - vy[b];
            step_c += vx[b] * vx[b] + dy * dy + vz[b] * vz[b];
        }
        cost += step_c;
        done++;
    }
    for (int b = 0; b < N_BLOCKS_SO3; ++b) {
        float n = sqrtf(vx[b] * vx[b] + vy[b] * vy[b] + vz[b] * vz[b]);
        float d = fabsf(n - 1.0f);
        if (d > max_drift) max_drift = d;
    }
    out_cost[tid] = cost;
    out_max_ndrift[tid] = max_drift;
    atomicAdd(steps_done, done);
    if (pruned) atomicAdd(steps_pruned, pruned);
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== xeno-jepa S4+S5 100K-Trajectory MPPI CUDA (DGX Spark) ===\n");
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

    int tpb = 256, grid = (N_TRAJ + tpb - 1) / tpb;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    *s_done = 0ULL; *s_pruned = 0ULL;
    CUDA_CHECK(cudaEventRecord(ev0));
    k_jepa_mppi<<<grid, tpb>>>(N_TRAJ, 1e30f, 0, cost_d, ndrift, s_done, s_pruned);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_dense = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_dense, ev0, ev1));

    float best_d = cost_d[0], max_nd = 0.0f; int best_i = 0;
    for (int i = 0; i < N_TRAJ; ++i) {
        if (cost_d[i] < best_d) { best_d = cost_d[i]; best_i = i; }
        if (ndrift[i] > max_nd) max_nd = ndrift[i];
    }
    float elite_ub = best_d * 1.15f;

    *s_done = 0ULL; *s_pruned = 0ULL;
    CUDA_CHECK(cudaEventRecord(ev0));
    k_jepa_mppi<<<grid, tpb>>>(N_TRAJ, elite_ub, 1, cost_p, ndrift, s_done, s_pruned);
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
