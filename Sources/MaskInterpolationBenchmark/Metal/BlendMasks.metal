#include <metal_stdlib>
using namespace metal;

/// Alpha-blends two binary masks and re-binarizes at threshold 0.5.
/// output = step(0.5, mix(source, target, t))
kernel void blend_masks(
    texture2d<float, access::read>  source [[texture(0)]],
    texture2d<float, access::read>  target [[texture(1)]],
    texture2d<float, access::write> output [[texture(2)]],
    constant float& t                      [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= source.get_width() || gid.y >= source.get_height()) return;

    float s = source.read(gid).r;
    float tgt = target.read(gid).r;
    float blended = mix(s, tgt, t);
    output.write(float4(step(0.5, blended)), gid);
}

/// Fills a bounding box region with 1.0, everything else with 0.0.
/// bbox = (x_min, y_min, x_max, y_max) in pixel coordinates.
kernel void fill_bbox(
    texture2d<float, access::write> output [[texture(0)]],
    constant float4& bbox                  [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;

    float x = float(gid.x);
    float y = float(gid.y);

    bool inside = (x >= bbox.x && x <= bbox.z && y >= bbox.y && y <= bbox.w);
    output.write(float4(inside ? 1.0 : 0.0), gid);
}

/// Computes bounding box (min_x, min_y, max_x, max_y) of a binary mask using atomics.
/// Initialize min buffers to INT_MAX and max buffers to 0 before dispatch.
kernel void compute_bbox(
    texture2d<float, access::read> mask [[texture(0)]],
    device atomic_uint* min_x           [[buffer(0)]],
    device atomic_uint* min_y           [[buffer(1)]],
    device atomic_uint* max_x           [[buffer(2)]],
    device atomic_uint* max_y           [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= mask.get_width() || gid.y >= mask.get_height()) return;

    float val = mask.read(gid).r;
    if (val > 0.5) {
        atomic_fetch_min_explicit(min_x, gid.x, memory_order_relaxed);
        atomic_fetch_min_explicit(min_y, gid.y, memory_order_relaxed);
        atomic_fetch_max_explicit(max_x, gid.x, memory_order_relaxed);
        atomic_fetch_max_explicit(max_y, gid.y, memory_order_relaxed);
    }
}
