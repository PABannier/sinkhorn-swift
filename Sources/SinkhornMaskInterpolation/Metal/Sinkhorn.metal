#include <metal_stdlib>
using namespace metal;

/// Log-domain Sinkhorn update for dual potential f.
/// For each row i, compute: f[i] = -ε · logsumexp_j( (g[j] - C[i,j]) / ε ) + ε · log(a[i])
/// With uniform marginals a[i] = 1/N: ε · log(a[i]) = ε · log(1/N) = -ε · log(N)
///
/// Dispatched as 1D grid of size N (one thread per row).
kernel void sinkhorn_update_f(
    device const float* cost_matrix  [[buffer(0)]],  // N×N, row-major
    device float* f                  [[buffer(1)]],   // dual potential f, length N
    device const float* g            [[buffer(2)]],   // dual potential g, length N
    constant float& epsilon          [[buffer(3)]],   // regularization parameter
    constant uint& N                 [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= N) return;

    uint i = gid;
    float inv_eps = 1.0f / epsilon;

    // Compute logsumexp over j for row i
    // First pass: find max for numerical stability
    float max_val = -INFINITY;
    for (uint j = 0; j < N; j++) {
        float val = (g[j] - cost_matrix[i * N + j]) * inv_eps;
        max_val = max(max_val, val);
    }

    // Second pass: compute sum of exp(val - max_val)
    float sum_exp = 0.0f;
    for (uint j = 0; j < N; j++) {
        float val = (g[j] - cost_matrix[i * N + j]) * inv_eps;
        sum_exp += exp(val - max_val);
    }

    float lse = max_val + log(sum_exp);

    // f[i] = -ε · lse + ε · log(1/N) = -ε · (lse + log(N))
    f[i] = -epsilon * (lse + log(float(N)));
}

/// Log-domain Sinkhorn update for dual potential g.
/// For each column j, compute: g[j] = -ε · logsumexp_i( (f[i] - C[i,j]) / ε ) + ε · log(b[j])
/// With uniform marginals b[j] = 1/N: ε · log(b[j]) = -ε · log(N)
///
/// Dispatched as 1D grid of size N (one thread per column).
kernel void sinkhorn_update_g(
    device const float* cost_matrix  [[buffer(0)]],  // N×N, row-major
    device const float* f            [[buffer(1)]],   // dual potential f, length N
    device float* g                  [[buffer(2)]],   // dual potential g, length N
    constant float& epsilon          [[buffer(3)]],   // regularization parameter
    constant uint& N                 [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= N) return;

    uint j = gid;
    float inv_eps = 1.0f / epsilon;

    // Compute logsumexp over i for column j
    // First pass: find max
    float max_val = -INFINITY;
    for (uint i = 0; i < N; i++) {
        float val = (f[i] - cost_matrix[i * N + j]) * inv_eps;
        max_val = max(max_val, val);
    }

    // Second pass: compute sum of exp(val - max_val)
    float sum_exp = 0.0f;
    for (uint i = 0; i < N; i++) {
        float val = (f[i] - cost_matrix[i * N + j]) * inv_eps;
        sum_exp += exp(val - max_val);
    }

    float lse = max_val + log(sum_exp);

    // g[j] = -ε · lse + ε · log(1/N) = -ε · (lse + log(N))
    g[j] = -epsilon * (lse + log(float(N)));
}
