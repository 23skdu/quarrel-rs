#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void quarrel_matvec_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    const float* w_row = w + row * cols;
    for (int col = 0; col < cols; ++col) {
        acc = fmaf(w_row[col], x[col], acc);
    }
    y[row] = acc;
}

extern "C" __global__ void quarrel_matvec_q8_0(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int blocks_per_row = cols / 32;
    float acc = 0.0f;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* ptr = w + (row * blocks_per_row + blk) * 34;
        uint16_t raw_scale = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
        __half h;
        *reinterpret_cast<uint16_t*>(&h) = raw_scale;
        float scale = __half2float(h);
        float block_sum = 0.0f;
        const int8_t* qs = reinterpret_cast<const int8_t*>(ptr + 2);
        const float* x_blk = x + blk * 32;
        for (int i = 0; i < 32; ++i) {
            block_sum = fmaf(static_cast<float>(qs[i]), x_blk[i], block_sum);
        }
        acc = fmaf(scale, block_sum, acc);
    }
    y[row] = acc;
}

extern "C" __global__ void quarrel_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int len,
    float eps
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float sq_sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sq_sum = fmaf(x[i], x[i], sq_sum);
    }
    float inv_rms = rsqrtf(sq_sum / static_cast<float>(len) + eps);
    for (int i = 0; i < len; ++i) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" __global__ void quarrel_rope_f32(
    float* __restrict__ qk,
    int heads,
    int head_dim,
    int rope_dim,
    int pos,
    float theta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = rope_dim / 2;
    if (idx >= heads * pairs) return;
    int head = idx / pairs;
    int pair = idx % pairs;
    float angle = static_cast<float>(pos) / powf(theta, static_cast<float>(2 * pair) / static_cast<float>(rope_dim));
    float s, c;
    sincosf(angle, &s, &c);
    int base = head * head_dim + 2 * pair;
    float x0 = qk[base];
    float x1 = qk[base + 1];
    qk[base] = x0 * c - x1 * s;
    qk[base + 1] = x0 * s + x1 * c;
}

extern "C" __global__ void quarrel_silu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int len
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}
