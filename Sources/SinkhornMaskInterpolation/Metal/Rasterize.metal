#include <metal_stdlib>
using namespace metal;

// MARK: - Render Pipeline Approach (Triangle Fan from Centroid)

/// Vertex data for rasterizing contour polygons
struct RasterVertex {
    float4 position [[position]];
};

/// Vertex shader for contour polygon rasterization.
/// Receives pre-transformed contour points as normalized device coordinates.
vertex RasterVertex rasterize_vertex(
    device const float2* contour_points [[buffer(0)]],
    constant float2& viewport_size     [[buffer(1)]],  // (width, height)
    uint vid                           [[vertex_id]]
) {
    RasterVertex out;
    float2 p = contour_points[vid];
    // Convert from pixel coordinates to NDC [-1, 1]
    // Metal NDC: x right, y up, origin at center
    out.position = float4(
        (p.x / viewport_size.x) * 2.0f - 1.0f,
        1.0f - (p.y / viewport_size.y) * 2.0f,  // flip Y (pixel coords are top-down)
        0.0f,
        1.0f
    );
    return out;
}

/// Fragment shader: output white (1.0) for filled pixels
fragment float4 rasterize_fragment(RasterVertex in [[stage_in]]) {
    return float4(1.0f, 1.0f, 1.0f, 1.0f);
}

// MARK: - Compute Shader for Displacement Interpolation

/// Interpolate contour points: interpolated[i] = source[i] + t * displacement[i]
kernel void interpolate_contour(
    device const float2* source_points [[buffer(0)]],
    device const float2* displacement  [[buffer(1)]],
    device float2* interpolated        [[buffer(2)]],
    constant float& t                  [[buffer(3)]],
    constant uint& N                   [[buffer(4)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    interpolated[gid] = source_points[gid] + t * displacement[gid];
}
