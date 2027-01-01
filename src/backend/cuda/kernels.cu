// W2.2: Tiled GEMM in CUDA C++ — compiled with nvcc to a cubin at build time
// (QUANT_CUDA_TILED), loaded through the same driver-API path as the embedded
// PTX kernels. Falls back to the PTX gemm_kernel on any host without nvcc.
//
// Layout contract matches GPUComputeCuda::gemm:
//   A: M x K row-major, B: K x N row-major, C: M x N row-major
//   C = alpha * A*B + beta * C   (beta==0 skips the C read, same as PTX path)
//
// Tile: 32x32 output per block, 8-wide k step, 256 threads, 2x2 registers/thread.
// As[32][8] + Bs[8][32] shared = 2 KiB per block.

extern "C" __global__ void gemm_tiled_kernel(float alpha,
                                             const float *A,
                                             const float *B,
                                             float beta,
                                             float *C,
                                             int M,
                                             int N,
                                             int K) {
    __shared__ float As[32][8];
    __shared__ float Bs[8][32];

    const int lid = threadIdx.x;            // 0..255
    const int tx16 = threadIdx.x % 16;      // 16x16 thread grid
    const int ty16 = threadIdx.x / 16;
    const int rowBase = blockIdx.y * 32;
    const int colBase = blockIdx.x * 32;

    float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;

    for (int kb = 0; kb < K; kb += 8) {
        // As: 32 rows x 8 cols = 256 elements, one per thread
        {
            const int ar = lid / 8;
            const int ac = lid % 8;
            const int gr = rowBase + ar;
            const int gc = kb + ac;
            As[ar][ac] = (gr < M && gc < K) ? A[gr * K + gc] : 0.f;
        }
        // Bs: 8 rows x 32 cols = 256 elements, one per thread
        {
            const int br = lid / 32;
            const int bc = lid % 32;
            const int gr = kb + br;
            const int gc = colBase + bc;
            Bs[br][bc] = (gr < K && gc < N) ? B[gr * N + gc] : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float a0 = As[ty16 * 2][kk];
            const float a1 = As[ty16 * 2 + 1][kk];
            const float b0 = Bs[kk][tx16 * 2];
            const float b1 = Bs[kk][tx16 * 2 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    const int r0 = rowBase + ty16 * 2;
    const int c0 = colBase + tx16 * 2;
    const bool readC = (beta != 0.f);
    if (r0 < M && c0 < N) {
        const int i = r0 * N + c0;
        C[i] = alpha * acc00 + (readC ? beta * C[i] : 0.f);
    }
    if (r0 < M && c0 + 1 < N) {
        const int i = r0 * N + (c0 + 1);
        C[i] = alpha * acc01 + (readC ? beta * C[i] : 0.f);
    }
    if (r0 + 1 < M && c0 < N) {
        const int i = (r0 + 1) * N + c0;
        C[i] = alpha * acc10 + (readC ? beta * C[i] : 0.f);
    }
    if (r0 + 1 < M && c0 + 1 < N) {
        const int i = (r0 + 1) * N + (c0 + 1);
        C[i] = alpha * acc11 + (readC ? beta * C[i] : 0.f);
    }
}

// Flash attention — one thread block per (batch, head, query row). Threads
// stride over the head dimension. Matches the CPU/PTX semantics exactly,
// including causal masking at ki <= qi.
extern "C" __global__ void flash_attention_cuda_kernel(const float *Q,
                                                       const float *K,
                                                       const float *V,
                                                       float *O,
                                                       int B,
                                                       int H,
                                                       int N,
                                                       int D,
                                                       int causal) {
    const int row = blockIdx.x;             // flattened (b, h, qi)
    const int total = B * H * N;
    if (row >= total) return;
    const int qi = row % N;
    const int bh = row / N;
    const long base = (long) bh * N * D;
    const long qOff = base + (long) qi * D;
    const int kmax = causal ? qi : (N - 1);
    const float scale = rsqrtf((float) D);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float m = -3.402823466e+38f;
        for (int ki = 0; ki <= kmax; ++ki) {
            const long kOff = base + (long) ki * D;
            float dot = 0.f;
            for (int dd = 0; dd < D; ++dd) dot += Q[qOff + dd] * K[kOff + dd];
            dot *= scale;
            if (dot > m) m = dot;
        }
        float s = 0.f, acc = 0.f;
        for (int ki = 0; ki <= kmax; ++ki) {
            const long kOff = base + (long) ki * D;
            float dot = 0.f;
            for (int dd = 0; dd < D; ++dd) dot += Q[qOff + dd] * K[kOff + dd];
            dot *= scale;
            const float p = expf(dot - m);
            s += p;
            acc += p * V[kOff + d];
        }
        if (s > 0.f) acc /= s;
        O[qOff + d] = acc;
    }
}

// MoE gather: output[t, d] = expert_outputs[routing_indices[t], d].
// One block per token, threads stride over the expert dimension. Mirrors
// the Vulkan moe_gather shader semantics (W2.1) — and note the lesson from
// that slice: the token index is blockIdx.x (per-token block), not a flat
// invocation id.
extern "C" __global__ void moe_gather_cuda_kernel(const float *expert_outputs,
                                                  const int *routing_indices,
                                                  float *output,
                                                  int num_tokens,
                                                  int expert_dim) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int route = routing_indices[t];
    const long src = (long) route * expert_dim;
    const long dst = (long) t * expert_dim;
    for (int d = threadIdx.x; d < expert_dim; d += blockDim.x)
        output[dst + d] = expert_outputs[src + d];
}

// MoE scatter: expert_inputs[routing_indices[t], d] += input[t, d].
// Same block-per-token structure. Unique routing indices per launch is the
// caller contract (identical to the Vulkan shader): no atomics, and the
// CPU reference orders the same way.
extern "C" __global__ void moe_scatter_cuda_kernel(const float *input,
                                                   const int *routing_indices,
                                                   float *expert_inputs,
                                                   int num_tokens,
                                                   int token_dim) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int route = routing_indices[t];
    const long src = (long) t * token_dim;
    const long dst = (long) route * token_dim;
    for (int d = threadIdx.x; d < token_dim; d += blockDim.x)
        expert_inputs[dst + d] += input[src + d];
}
