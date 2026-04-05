#include <metal_stdlib>
using namespace metal;

/// Compute spatial gradients using Scharr filter (more accurate than Sobel).
/// Outputs Ix and Iy as separate R16Float textures.
kernel void compute_gradients(
    texture2d<float, access::read>  frame [[texture(0)]],
    texture2d<float, access::write> Ix    [[texture(1)]],
    texture2d<float, access::write> Iy    [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = frame.get_width();
    int h = frame.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    int px = int(gid.x);
    int py = int(gid.y);
    int bx = w - 1;
    int by = h - 1;

    // Clamped read helper — uses scalar ints to avoid macro/member-access conflicts
    #define RD(_px, _py) frame.read(uint2(clamp((_px), 0, bx), clamp((_py), 0, by))).r

    // Scharr filter for Ix (horizontal gradient)
    // [ -3  0   3]
    // [-10  0  10]
    // [ -3  0   3]  / 32
    float gx = (-3.0 * RD(px - 1, py - 1) + 3.0 * RD(px + 1, py - 1)
              - 10.0 * RD(px - 1, py)      + 10.0 * RD(px + 1, py)
               - 3.0 * RD(px - 1, py + 1) + 3.0 * RD(px + 1, py + 1)) / 32.0;

    // Scharr filter for Iy (vertical gradient)
    // [-3  -10  -3]
    // [ 0    0   0]
    // [ 3   10   3]  / 32
    float gy = (-3.0 * RD(px - 1, py - 1) - 10.0 * RD(px, py - 1) - 3.0 * RD(px + 1, py - 1)
               + 3.0 * RD(px - 1, py + 1) + 10.0 * RD(px, py + 1) + 3.0 * RD(px + 1, py + 1)) / 32.0;

    #undef RD

    Ix.write(float4(gx, 0, 0, 1), gid);
    Iy.write(float4(gy, 0, 0, 1), gid);
}

/// Compute temporal derivative It = target - source (at matching resolution).
kernel void compute_temporal_derivative(
    texture2d<float, access::read>  source [[texture(0)]],
    texture2d<float, access::read>  target [[texture(1)]],
    texture2d<float, access::write> It     [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = source.get_width();
    int h = source.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    float s = source.read(gid).r;
    float t = target.read(gid).r;
    It.write(float4(t - s, 0, 0, 1), gid);
}

/// Pyramidal Lucas-Kanade optical flow solver at a single pyramid level.
/// Solves the 2x2 LK system within a window for each pixel:
///   [sum(Ix*Ix)  sum(Ix*Iy)] [vx]   [sum(Ix*It)]
///   [sum(Ix*Iy)  sum(Iy*Iy)] [vy] = [sum(Iy*It)]
///
/// flow_prev is the upsampled flow from the coarser level (zero for the coarsest).
/// The output flow_out = flow_prev + delta.
kernel void lucas_kanade_solve(
    texture2d<float, access::read>  Ix        [[texture(0)]],
    texture2d<float, access::read>  Iy        [[texture(1)]],
    texture2d<float, access::read>  It        [[texture(2)]],
    texture2d<float, access::read>  flow_prev [[texture(3)]],
    texture2d<float, access::write> flow_out  [[texture(4)]],
    constant int& window_radius              [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = Ix.get_width();
    int h = Ix.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    int2 pos = int2(gid);

    // Get previous flow estimate at this pixel
    float2 prev_flow = flow_prev.read(gid).rg;

    // Accumulate the structure tensor and right-hand side over the window
    float sum_IxIx = 0.0;
    float sum_IxIy = 0.0;
    float sum_IyIy = 0.0;
    float sum_IxIt = 0.0;
    float sum_IyIt = 0.0;

    for (int dy = -window_radius; dy <= window_radius; dy++) {
        for (int dx = -window_radius; dx <= window_radius; dx++) {
            int nx = clamp(pos.x + dx, 0, w - 1);
            int ny = clamp(pos.y + dy, 0, h - 1);
            uint2 npos = uint2(nx, ny);

            float ix = Ix.read(npos).r;
            float iy = Iy.read(npos).r;
            float it = It.read(npos).r;

            // Warp the temporal derivative by previous flow
            // It_warped = It + Ix * prev_vx + Iy * prev_vy
            // Actually for iterative refinement, we compute the residual
            float it_warped = it + ix * prev_flow.x + iy * prev_flow.y;

            sum_IxIx += ix * ix;
            sum_IxIy += ix * iy;
            sum_IyIy += iy * iy;
            sum_IxIt += ix * it_warped;
            sum_IyIt += iy * it_warped;
        }
    }

    // Solve 2x2 system: A * delta = b
    float det = sum_IxIx * sum_IyIy - sum_IxIy * sum_IxIy;
    float2 delta = float2(0.0);

    if (abs(det) > 1e-8) {
        // Cramer's rule
        delta.x = (sum_IyIy * (-sum_IxIt) - sum_IxIy * (-sum_IyIt)) / det;
        delta.y = (sum_IxIx * (-sum_IyIt) - sum_IxIy * (-sum_IxIt)) / det;
    }

    float2 new_flow = prev_flow + delta;
    flow_out.write(float4(new_flow, 0, 1), gid);
}
