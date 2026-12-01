#include <metal_stdlib>
using namespace metal;

kernel void quarrel_matvec_f32(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= rows) return;
    float acc = 0.0f;
    device const float* w_row = w + row * cols;
    for (uint col = 0; col < cols; ++col) {
        acc = fma(w_row[col], x[col], acc);
    }
    y[row] = acc;
}

kernel void quarrel_matvec_q8_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= rows) return;
    uint blocks_per_row = cols / 32u;
    float acc = 0.0f;
    for (uint blk = 0; blk < blocks_per_row; ++blk) {
        device const uchar* ptr = w + (row * blocks_per_row + blk) * 34u;
        ushort raw_scale = ushort(ptr[0]) | (ushort(ptr[1]) << 8u);
        float scale = float(as_type<half>(raw_scale));
        float block_sum = 0.0f;
        device const char* qs = reinterpret_cast<device const char*>(ptr + 2);
        device const float* x_blk = x + blk * 32u;
        for (uint i = 0; i < 32u; ++i) {
            block_sum = fma(float(qs[i]), x_blk[i], block_sum);
        }
        acc = fma(scale, block_sum, acc);
    }
    y[row] = acc;
}

kernel void quarrel_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    float sq_sum = 0.0f;
    for (uint i = 0; i < len; ++i) {
        sq_sum = fma(x[i], x[i], sq_sum);
    }
    float inv_rms = rsqrt(sq_sum / float(len) + eps);
    for (uint i = 0; i < len; ++i) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

kernel void quarrel_rope_f32(
    device float* qk [[buffer(0)]],
    constant uint& heads [[buffer(1)]],
    constant uint& head_dim [[buffer(2)]],
    constant uint& rope_dim [[buffer(3)]],
    constant uint& pos [[buffer(4)]],
    constant float& theta [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    uint pairs = rope_dim / 2u;
    if (idx >= heads * pairs) return;
    uint head = idx / pairs;
    uint pair = idx % pairs;
    float angle = float(pos) / pow(theta, float(2u * pair) / float(rope_dim));
    float c = cos(angle);
    float s = sin(angle);
    uint base = head * head_dim + 2u * pair;
    float x0 = qk[base];
    float x1 = qk[base + 1u];
    qk[base] = x0 * c - x1 * s;
    qk[base + 1u] = x0 * s + x1 * c;
}

kernel void quarrel_silu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}

kernel void quarrel_lora_merge_f32(
    device float* base_w [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& in_features [[buffer(4)]],
    constant uint& rank [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= out_features || col >= in_features) return;
    float acc = 0.0f;
    for (uint r = 0; r < rank; ++r) {
        acc = fma(b[row * rank + r], a[r * in_features + col], acc);
    }
    base_w[row * in_features + col] += scale * acc;
}
