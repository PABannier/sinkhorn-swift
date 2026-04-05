#include <metal_stdlib>
using namespace metal;

/// Compute the N×N squared Euclidean distance matrix between source and target contour points.
/// Dispatched as a 2D grid of size N×N.
kernel void compute_cost_matrix(
    device const float2* source_points [[buffer(0)]],
    device const float2* target_points [[buffer(1)]],
    device float* cost_matrix          [[buffer(2)]],  // N×N, row-major
    constant uint& N                   [[buffer(3)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    uint i = gid.y;  // source index (row)
    uint j = gid.x;  // target index (column)

    if (i >= N || j >= N) return;

    float2 diff = source_points[i] - target_points[j];
    cost_matrix[i * N + j] = dot(diff, diff);  // ||source[i] - target[j]||^2
}
