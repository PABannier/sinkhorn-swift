#include <metal_stdlib>
using namespace metal;

/// Backward-warps a mask using a dense optical flow field.
/// flow_field is RG16Float: (dx, dy) from source to target.
/// For fractional time t, sample source mask at position (gid - t * flow).
/// Uses bilinear interpolation, then re-binarizes at 0.5.
kernel void warp_mask(
    texture2d<float, access::read>  source_mask [[texture(0)]],
    texture2d<float, access::read>  flow_field  [[texture(1)]],
    texture2d<float, access::write> output_mask [[texture(2)]],
    constant float& t                           [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = source_mask.get_width();
    int h = source_mask.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    float2 flow = flow_field.read(gid).rg;
    float2 sample_pos = float2(gid) - t * flow;

    // Bilinear sample from source mask
    float2 f = floor(sample_pos);
    float2 frac = sample_pos - f;
    int2 p0 = int2(f);

    // Clamp to texture bounds
    int2 p00 = clamp(p0, int2(0), int2(w - 1, h - 1));
    int2 p10 = clamp(p0 + int2(1, 0), int2(0), int2(w - 1, h - 1));
    int2 p01 = clamp(p0 + int2(0, 1), int2(0), int2(w - 1, h - 1));
    int2 p11 = clamp(p0 + int2(1, 1), int2(0), int2(w - 1, h - 1));

    float v00 = source_mask.read(uint2(p00)).r;
    float v10 = source_mask.read(uint2(p10)).r;
    float v01 = source_mask.read(uint2(p01)).r;
    float v11 = source_mask.read(uint2(p11)).r;

    float top    = mix(v00, v10, frac.x);
    float bottom = mix(v01, v11, frac.x);
    float result = mix(top, bottom, frac.y);

    output_mask.write(float4(step(0.5, result)), gid);
}

/// Forward-backward consistency warp:
/// Warps source forward by t using forward flow, target backward by (1-t) using backward flow,
/// then blends the two results (OR / average+threshold).
kernel void warp_mask_bidir(
    texture2d<float, access::read>  source_mask  [[texture(0)]],
    texture2d<float, access::read>  target_mask  [[texture(1)]],
    texture2d<float, access::read>  fwd_flow     [[texture(2)]],
    texture2d<float, access::read>  bwd_flow     [[texture(3)]],
    texture2d<float, access::write> output_mask  [[texture(4)]],
    constant float& t                            [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = source_mask.get_width();
    int h = source_mask.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    // Forward warp: sample source at (gid - t * fwd_flow)
    float2 fwd = fwd_flow.read(gid).rg;
    float2 src_pos = float2(gid) - t * fwd;

    float2 f1 = floor(src_pos);
    float2 frac1 = src_pos - f1;
    int2 q0 = int2(f1);
    int2 bounds = int2(w - 1, h - 1);

    float sv00 = source_mask.read(uint2(clamp(q0, int2(0), bounds))).r;
    float sv10 = source_mask.read(uint2(clamp(q0 + int2(1, 0), int2(0), bounds))).r;
    float sv01 = source_mask.read(uint2(clamp(q0 + int2(0, 1), int2(0), bounds))).r;
    float sv11 = source_mask.read(uint2(clamp(q0 + int2(1, 1), int2(0), bounds))).r;
    float src_val = mix(mix(sv00, sv10, frac1.x), mix(sv01, sv11, frac1.x), frac1.y);

    // Backward warp: sample target at (gid - (1-t) * bwd_flow)
    float2 bwd = bwd_flow.read(gid).rg;
    float2 tgt_pos = float2(gid) - (1.0 - t) * bwd;

    float2 f2 = floor(tgt_pos);
    float2 frac2 = tgt_pos - f2;
    int2 r0 = int2(f2);

    float tv00 = target_mask.read(uint2(clamp(r0, int2(0), bounds))).r;
    float tv10 = target_mask.read(uint2(clamp(r0 + int2(1, 0), int2(0), bounds))).r;
    float tv01 = target_mask.read(uint2(clamp(r0 + int2(0, 1), int2(0), bounds))).r;
    float tv11 = target_mask.read(uint2(clamp(r0 + int2(1, 1), int2(0), bounds))).r;
    float tgt_val = mix(mix(tv00, tv10, frac2.x), mix(tv01, tv11, frac2.x), frac2.y);

    // Average + threshold (better than OR for smooth blending)
    float blended = (1.0 - t) * src_val + t * tgt_val;
    output_mask.write(float4(step(0.5, blended)), gid);
}

/// Helper: bilinear sample from a single-channel texture with bounds clamping.
inline float bilinear_sample_mask(texture2d<float, access::read> tex, float2 pos) {
    int w = tex.get_width();
    int h = tex.get_height();
    float2 clamped = clamp(pos, float2(0.0), float2(w - 1, h - 1));
    float2 f = floor(clamped);
    float2 frac = clamped - f;
    int2 p0 = int2(f);
    int2 bounds = int2(w - 1, h - 1);

    float v00 = tex.read(uint2(clamp(p0, int2(0), bounds))).r;
    float v10 = tex.read(uint2(clamp(p0 + int2(1, 0), int2(0), bounds))).r;
    float v01 = tex.read(uint2(clamp(p0 + int2(0, 1), int2(0), bounds))).r;
    float v11 = tex.read(uint2(clamp(p0 + int2(1, 1), int2(0), bounds))).r;

    return mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
}

/// Occlusion-aware bidirectional warp.
/// Detects disoccluded regions via forward-backward consistency check,
/// then uses the temporally closer mask in those regions.
kernel void warp_mask_occlusion_aware(
    texture2d<float, access::read>  source_mask    [[texture(0)]],
    texture2d<float, access::read>  target_mask    [[texture(1)]],
    texture2d<float, access::read>  forward_flow   [[texture(2)]],
    texture2d<float, access::read>  backward_flow  [[texture(3)]],
    texture2d<float, access::write> output_mask    [[texture(4)]],
    constant float& t                              [[buffer(0)]],
    constant float& occlusion_threshold            [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = source_mask.get_width();
    int h = source_mask.get_height();
    if ((int)gid.x >= w || (int)gid.y >= h) return;

    float2 fwd = forward_flow.read(gid).rg;
    float2 bwd = backward_flow.read(gid).rg;

    // Forward-backward consistency check:
    // If flow is consistent, fwd_flow(x) + bwd_flow(x + fwd_flow(x)) ≈ 0
    float2 target_pos = float2(gid) + fwd;
    float2 target_clamped = clamp(target_pos, float2(0), float2(w - 1, h - 1));
    float2 bwd_at_target = backward_flow.read(uint2(target_clamped)).rg;

    float consistency = length(fwd + bwd_at_target);
    bool is_occluded = consistency > occlusion_threshold;

    // Warp both masks
    float2 src_pos = float2(gid) - t * fwd;
    float2 tgt_pos = float2(gid) - (1.0 - t) * bwd;
    float src_val = bilinear_sample_mask(source_mask, src_pos);
    float tgt_val = bilinear_sample_mask(target_mask, tgt_pos);

    float result;
    if (is_occluded) {
        // In occluded regions, trust the temporally closer mask
        result = (t < 0.5) ? src_val : tgt_val;
    } else {
        // In consistent regions, blend
        result = mix(src_val, tgt_val, t);
    }

    output_mask.write(float4(step(0.5, result)), gid);
}
