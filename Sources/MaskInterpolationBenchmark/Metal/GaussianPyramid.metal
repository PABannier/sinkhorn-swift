#include <metal_stdlib>
using namespace metal;

/// Convert RGBA to grayscale (luminance) and store as R16Float.
kernel void rgba_to_grayscale(
    texture2d<float, access::read>  input  [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= input.get_width() || gid.y >= input.get_height()) return;

    float4 rgba = input.read(gid);
    // ITU-R BT.601 luminance
    float gray = 0.299 * rgba.r + 0.587 * rgba.g + 0.114 * rgba.b;
    output.write(float4(gray, 0, 0, 1), gid);
}

/// Gaussian blur + 2x downsample for pyramid construction.
/// Output is half the resolution of input.
/// Uses a 5x5 Gaussian kernel (sigma ≈ 1.0) then samples at every other pixel.
kernel void downsample_gaussian(
    texture2d<float, access::read>  input  [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int ow = output.get_width();
    int oh = output.get_height();
    if ((int)gid.x >= ow || (int)gid.y >= oh) return;

    int iw = input.get_width();
    int ih = input.get_height();

    // Center of the 2x2 block this output pixel corresponds to
    int2 center = int2(gid) * 2;

    // 5x5 Gaussian weights (sigma ≈ 1.0, normalized)
    const float weights[5][5] = {
        {1.0/256, 4.0/256, 6.0/256, 4.0/256, 1.0/256},
        {4.0/256, 16.0/256, 24.0/256, 16.0/256, 4.0/256},
        {6.0/256, 24.0/256, 36.0/256, 24.0/256, 6.0/256},
        {4.0/256, 16.0/256, 24.0/256, 16.0/256, 4.0/256},
        {1.0/256, 4.0/256, 6.0/256, 4.0/256, 1.0/256}
    };

    float sum = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int sx = clamp(center.x + dx, 0, iw - 1);
            int sy = clamp(center.y + dy, 0, ih - 1);
            sum += input.read(uint2(sx, sy)).r * weights[dy + 2][dx + 2];
        }
    }

    output.write(float4(sum, 0, 0, 1), gid);
}

/// Bilinear upsample a flow field by 2x.
/// Each output pixel interpolates from the lower-resolution input.
kernel void upsample_flow(
    texture2d<float, access::read>  input  [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int ow = output.get_width();
    int oh = output.get_height();
    if ((int)gid.x >= ow || (int)gid.y >= oh) return;

    int iw = input.get_width();
    int ih = input.get_height();

    // Map output coordinate to input coordinate space
    float2 src = (float2(gid) + 0.5) * 0.5 - 0.5;
    float2 f = floor(src);
    float2 frac = src - f;
    int2 p0 = int2(f);

    int2 p00 = clamp(p0, int2(0), int2(iw - 1, ih - 1));
    int2 p10 = clamp(p0 + int2(1, 0), int2(0), int2(iw - 1, ih - 1));
    int2 p01 = clamp(p0 + int2(0, 1), int2(0), int2(iw - 1, ih - 1));
    int2 p11 = clamp(p0 + int2(1, 1), int2(0), int2(iw - 1, ih - 1));

    float2 v00 = input.read(uint2(p00)).rg;
    float2 v10 = input.read(uint2(p10)).rg;
    float2 v01 = input.read(uint2(p01)).rg;
    float2 v11 = input.read(uint2(p11)).rg;

    float2 top    = mix(v00, v10, frac.x);
    float2 bottom = mix(v01, v11, frac.x);
    float2 result = mix(top, bottom, frac.y);

    // Scale flow by 2 since we're upsampling
    output.write(float4(result * 2.0, 0, 1), gid);
}
