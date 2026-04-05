#include <metal_stdlib>
using namespace metal;

/// Compute the barycentric transport map for each source point.
/// For each source point i:
///   log_weights[j] = (f[i] + g[j] - C[i,j]) / ε
///   weights[j] = softmax(log_weights)[j]
///   T(source[i]) = Σ_j weights[j] · target[j]
///   displacement[i] = T(source[i]) - source[i]
///
/// Dispatched as 1D grid of size N (one thread per source point).
kernel void compute_transport_map(
    device const float2* source_points [[buffer(0)]],
    device const float2* target_points [[buffer(1)]],
    device const float*  cost_matrix   [[buffer(2)]],
    device const float*  f             [[buffer(3)]],  // dual potential
    device const float*  g             [[buffer(4)]],  // dual potential
    constant float& epsilon            [[buffer(5)]],
    device float2* displacement        [[buffer(6)]],  // output: N displacement vectors
    constant uint& N                   [[buffer(7)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= N) return;

    uint i = gid;
    float inv_eps = 1.0f / epsilon;
    float f_i = f[i];

    // First pass: find max log-weight for numerical stability
    float max_log_w = -INFINITY;
    for (uint j = 0; j < N; j++) {
        float log_w = (f_i + g[j] - cost_matrix[i * N + j]) * inv_eps;
        max_log_w = max(max_log_w, log_w);
    }

    // Second pass: compute weighted sum (softmax-weighted target positions)
    float2 weighted_sum = float2(0.0f, 0.0f);
    float total_weight = 0.0f;
    for (uint j = 0; j < N; j++) {
        float log_w = (f_i + g[j] - cost_matrix[i * N + j]) * inv_eps;
        float w = exp(log_w - max_log_w);
        weighted_sum += w * target_points[j];
        total_weight += w;
    }

    // Barycentric map T(source[i]) and displacement
    float2 transport_target = weighted_sum / total_weight;
    displacement[i] = transport_target - source_points[i];
}
