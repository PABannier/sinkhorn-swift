#include <metal_stdlib>
using namespace metal;

// MARK: - IoU (Jaccard Index) via Atomic Counters

/// Computes intersection and union counts for binary masks.
/// After dispatch, read intersection[0] and union_count[0] on CPU:
///   IoU = intersection / union_count
kernel void compute_iou(
    texture2d<float, access::read> pred [[texture(0)]],
    texture2d<float, access::read> gt   [[texture(1)]],
    device atomic_uint* intersection    [[buffer(0)]],
    device atomic_uint* union_count     [[buffer(1)]],
    device atomic_uint* pred_count      [[buffer(2)]],
    device atomic_uint* gt_count        [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= pred.get_width() || gid.y >= pred.get_height()) return;

    float p = pred.read(gid).r;
    float g = gt.read(gid).r;
    bool p_fg = p > 0.5;
    bool g_fg = g > 0.5;

    if (p_fg && g_fg) atomic_fetch_add_explicit(intersection, 1, memory_order_relaxed);
    if (p_fg || g_fg) atomic_fetch_add_explicit(union_count, 1, memory_order_relaxed);
    if (p_fg) atomic_fetch_add_explicit(pred_count, 1, memory_order_relaxed);
    if (g_fg) atomic_fetch_add_explicit(gt_count, 1, memory_order_relaxed);
}

// MARK: - Boundary Extraction

/// Extracts the boundary of a binary mask.
/// A pixel is on the boundary if it is foreground and has at least one
/// background 4-connected neighbor (or is on the image edge).
/// Output: R8Unorm texture where boundary pixels = 1.0, others = 0.0.
kernel void extract_boundary(
    texture2d<float, access::read>  mask   [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = mask.get_width();
    int h = mask.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    float center = mask.read(gid).r;
    if (center <= 0.5) {
        output.write(float4(0.0), gid);
        return;
    }

    // Check 4-connected neighbors
    bool is_boundary = false;
    int2 pos = int2(gid);

    if (pos.x == 0 || pos.x == w - 1 || pos.y == 0 || pos.y == h - 1) {
        is_boundary = true;
    } else {
        if (mask.read(uint2(pos.x - 1, pos.y)).r <= 0.5) is_boundary = true;
        if (mask.read(uint2(pos.x + 1, pos.y)).r <= 0.5) is_boundary = true;
        if (mask.read(uint2(pos.x, pos.y - 1)).r <= 0.5) is_boundary = true;
        if (mask.read(uint2(pos.x, pos.y + 1)).r <= 0.5) is_boundary = true;
    }

    output.write(float4(is_boundary ? 1.0 : 0.0), gid);
}

/// Dilates a binary boundary mask by `radius` pixels (box dilation).
/// For Boundary F-score at 2px, use radius=2.
kernel void dilate_boundary(
    texture2d<float, access::read>  input  [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    constant int& radius                   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = input.get_width();
    int h = input.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    bool found = false;
    for (int dy = -radius; dy <= radius && !found; dy++) {
        for (int dx = -radius; dx <= radius && !found; dx++) {
            int nx = (int)gid.x + dx;
            int ny = (int)gid.y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                if (input.read(uint2(nx, ny)).r > 0.5) {
                    found = true;
                }
            }
        }
    }

    output.write(float4(found ? 1.0 : 0.0), gid);
}

/// Counts boundary precision/recall components:
/// For each pixel that is set in `boundary`, check if it hits `dilated_other`.
/// Increments hit_count if boundary pixel overlaps dilated_other, total_count for every boundary pixel.
kernel void boundary_match(
    texture2d<float, access::read> boundary      [[texture(0)]],
    texture2d<float, access::read> dilated_other [[texture(1)]],
    device atomic_uint* hit_count                [[buffer(0)]],
    device atomic_uint* total_count              [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = boundary.get_width();
    int h = boundary.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    float b = boundary.read(gid).r;
    if (b <= 0.5) return;

    atomic_fetch_add_explicit(total_count, 1, memory_order_relaxed);

    float d = dilated_other.read(gid).r;
    if (d > 0.5) {
        atomic_fetch_add_explicit(hit_count, 1, memory_order_relaxed);
    }
}
