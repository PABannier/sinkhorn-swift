# Prompt: Implement Apple Optical Flow Mask Warp + Benchmark Against Existing Methods

## Context

I'm benchmarking mask interpolation methods to accelerate on-device video object segmentation. I run EdgeTAM on keyframes (every N frames) and interpolate segmentation masks for intermediate frames.

I already have a benchmark harness with these methods implemented and tested on DAVIS 2017 (5 sequences, 13,865 evaluations on Apple M4 Pro):

| Method | IoU | Dice | Boundary F | Prep (ms) | Interp (ms) |
|--------|-----|------|-----------|-----------|-------------|
| Mask Blend | 0.765 | 0.842 | 0.485 | 0.02 | 0.17 |
| Sinkhorn-512 | 0.741 | 0.827 | 0.270 | 53.5 | 0.50 |
| Sinkhorn-256 | 0.734 | 0.821 | 0.269 | 47.6 | 0.53 |
| Mask Hold | 0.692 | 0.769 | 0.450 | 0.02 | 0.01 |
| BBox Interp | 0.630 | 0.760 | 0.331 | 0.31 | 0.17 |

**Sinkhorn OT lost to naive Mask Blend on every metric.** The main cause is lossy contour rasterization and a 48–53ms prepare cost that makes it slower than just running EdgeTAM.

**Now I need to implement the strongest baseline: dense optical flow warping using Apple's Vision framework.** This is expected to outperform Mask Blend significantly because it accounts for per-pixel motion rather than just fading between masks.

The method must conform to the existing `MaskInterpolationMethod` protocol and run through the same benchmark harness.

## What to Build

### Files to create or modify:

```
Sources/MaskInterpolationBenchmark/
├── Methods/
│   └── OpticalFlowWarpMethod.swift    // NEW — main implementation
├── Metal/
│   └── WarpMask.metal                 // NEW — backward warp + blend kernels
```

---

## Part 1: Optical Flow Estimation (`OpticalFlowWarpMethod.swift`)

### Apple Vision API Usage

Use `VNGenerateOpticalFlowRequest` to compute dense optical flow between the two keyframe RGB images. The API returns a `VNPixelBufferObservation` containing a `CVPixelBuffer` with per-pixel motion vectors.

**Critical API details:**

```swift
import Vision

class OpticalFlowWarpMethod: MaskInterpolationMethod {
    let name: String
    let accuracy: VNGenerateOpticalFlowRequest.ComputationAccuracy
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    
    // Cached state from prepare()
    private var flowTexture: MTLTexture?         // forward flow: source → target
    private var reverseFlowTexture: MTLTexture?  // backward flow: target → source (for bidir variant)
    private var sourceMaskTexture: MTLTexture?
    private var targetMaskTexture: MTLTexture?
    
    // Metal pipeline states
    private var warpPipelineState: MTLComputePipelineState!
    private var bidirBlendPipelineState: MTLComputePipelineState!
    
    init(device: MTLDevice, accuracy: VNGenerateOpticalFlowRequest.ComputationAccuracy = .medium, name: String? = nil) {
        self.device = device
        self.accuracy = accuracy
        self.name = name ?? "flow-apple-\(accuracyString(accuracy))"
        self.commandQueue = device.makeCommandQueue()!
        // Load Metal shaders, create pipeline states...
    }
}
```

**Computing the flow:**

```swift
func computeFlow(source: CVPixelBuffer, target: CVPixelBuffer) -> CVPixelBuffer? {
    // IMPORTANT: The API convention is:
    //   - You create the request with the TARGET image
    //   - You perform the request ON the SOURCE image
    //   - Result = flow vectors FROM source TO target
    //
    // The flow field has the same spatial dimensions as the input images.
    // Each pixel contains (dx, dy) in pixel coordinates.
    
    let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: target, options: [:])
    request.computationAccuracy = self.accuracy
    
    // Output format: kCVPixelFormatType_TwoComponent16Half gives float16 (dx, dy) per pixel
    // Alternative: kCVPixelFormatType_TwoComponent32Float for float32, but float16 is fine
    request.outputPixelFormat = kCVPixelFormatType_TwoComponent16Half
    
    let handler = VNImageRequestHandler(cvPixelBuffer: source, options: [:])
    do {
        try handler.perform([request])
    } catch {
        print("Optical flow failed: \(error)")
        return nil
    }
    
    guard let observation = request.results?.first as? VNPixelBufferObservation else {
        return nil
    }
    
    return observation.pixelBuffer
}
```

**CVPixelBuffer → MTLTexture conversion:**

The flow `CVPixelBuffer` is `kCVPixelFormatType_TwoComponent16Half` — two float16 channels per pixel. Convert it to a `MTLTexture` with `.rg16Float` pixel format for use in the Metal warp kernel.

```swift
func cvPixelBufferToMTLTexture(pixelBuffer: CVPixelBuffer) -> MTLTexture? {
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rg16Float,
        width: width,
        height: height,
        mipmapped: false
    )
    descriptor.usage = [.shaderRead]
    descriptor.storageMode = .shared
    
    guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
    
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    
    guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
    
    texture.replace(
        region: MTLRegionMake2D(0, 0, width, height),
        mipmapLevel: 0,
        withBytes: baseAddress,
        bytesPerRow: bytesPerRow
    )
    
    return texture
}
```

**Alternative — zero-copy via CVMetalTextureCache:**

For production performance, avoid the copy by using a `CVMetalTextureCache` to create a Metal texture backed directly by the `CVPixelBuffer`'s IOSurface:

```swift
var textureCache: CVMetalTextureCache?
CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)

func cvPixelBufferToMTLTextureZeroCopy(pixelBuffer: CVPixelBuffer) -> MTLTexture? {
    guard let cache = textureCache else { return nil }
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    
    var cvTexture: CVMetalTexture?
    let status = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault,
        cache,
        pixelBuffer,
        nil,
        .rg16Float,
        width,
        height,
        0,  // plane index
        &cvTexture
    )
    
    guard status == kCVReturnSuccess, let cvTexture = cvTexture else { return nil }
    return CVMetalTextureGetTexture(cvTexture)
}
```

**IMPORTANT:** The zero-copy path only works if the `CVPixelBuffer` has an IOSurface backing, which `VNPixelBufferObservation.pixelBuffer` should have. If it doesn't (rare), fall back to the copy path. Try zero-copy first, fall back on failure.

Also be aware that the `CVMetalTexture` wrapper must be retained for the lifetime of the texture use. Store it alongside the `MTLTexture`.

### `prepare()` implementation

```swift
func prepare(
    sourceMask: MTLTexture,
    targetMask: MTLTexture,
    sourceFrame: MTLTexture,
    targetFrame: MTLTexture,
    commandBuffer: MTLCommandBuffer
) {
    // 1. Convert sourceFrame and targetFrame MTLTextures to CVPixelBuffers
    //    (or, if the harness already provides CVPixelBuffers, use those directly)
    let sourcePixelBuffer = mtlTextureToCVPixelBuffer(sourceFrame)
    let targetPixelBuffer = mtlTextureToCVPixelBuffer(targetFrame)
    
    // 2. Compute forward flow: source → target
    guard let forwardFlowPB = computeFlow(source: sourcePixelBuffer, target: targetPixelBuffer) else {
        // Fallback: no flow available, will hold source mask
        self.flowTexture = nil
        return
    }
    self.flowTexture = cvPixelBufferToMTLTexture(pixelBuffer: forwardFlowPB)
    
    // 3. For bidirectional variant: compute backward flow: target → source
    if self.useBidirectional {
        guard let reverseFlowPB = computeFlow(source: targetPixelBuffer, target: sourcePixelBuffer) else {
            self.reverseFlowTexture = nil
            return
        }
        self.reverseFlowTexture = cvPixelBufferToMTLTexture(pixelBuffer: reverseFlowPB)
    }
    
    // 4. Cache the mask textures
    self.sourceMaskTexture = sourceMask
    self.targetMaskTexture = targetMask
}
```

**On the MTLTexture → CVPixelBuffer conversion for input frames:**

The benchmark harness likely loads DAVIS frames as `MTLTexture` (RGBA8Unorm). The Vision API needs a `CVPixelBuffer`. You need a conversion in the opposite direction:

```swift
func mtlTextureToCVPixelBuffer(_ texture: MTLTexture) -> CVPixelBuffer {
    let width = texture.width
    let height = texture.height
    
    var pixelBuffer: CVPixelBuffer?
    let attrs: [String: Any] = [
        kCVPixelBufferMetalCompatibilityKey as String: true,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:]
    ]
    CVPixelBufferCreate(
        kCFAllocatorDefault,
        width, height,
        kCVPixelFormatType_32BGRA,
        attrs as CFDictionary,
        &pixelBuffer
    )
    guard let pb = pixelBuffer else { fatalError("Failed to create CVPixelBuffer") }
    
    CVPixelBufferLockBaseAddress(pb, [])
    let baseAddress = CVPixelBufferGetBaseAddress(pb)!
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
    
    texture.getBytes(
        baseAddress,
        bytesPerRow: bytesPerRow,
        from: MTLRegionMake2D(0, 0, width, height),
        mipmapLevel: 0
    )
    CVPixelBufferUnlockBaseAddress(pb, [])
    
    return pb
}
```

**IMPORTANT:** If the benchmark harness already has `CVPixelBuffer` access to the DAVIS frames (e.g., loaded via `CIImage` or `AVAssetReader`), use those directly and skip this conversion. The conversion adds latency that shouldn't be counted in the method's benchmark time. If conversion is unavoidable, **do not include its cost in the prepare timing** — it's harness overhead, not part of the method.

---

## Part 2: Mask Warping (Metal kernel: `WarpMask.metal`)

### Kernel 1: Unidirectional backward warp

```metal
#include <metal_stdlib>
using namespace metal;

kernel void warp_mask_backward(
    texture2d<float, access::read>  source_mask  [[texture(0)]],
    texture2d<half, access::read>   flow_field   [[texture(1)]],  // rg16Float: (dx, dy)
    texture2d<float, access::write> output_mask  [[texture(2)]],
    constant float& t                            [[buffer(0)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= output_mask.get_width() || gid.y >= output_mask.get_height()) return;
    
    // Read flow at this output pixel position
    // flow_field contains displacement FROM source TO target in pixel coordinates
    half2 flow = flow_field.read(gid).rg;
    
    // Backward warp: to find what's at position gid at time t,
    // sample the SOURCE mask at (gid - t * flow)
    float2 sample_pos = float2(gid) - t * float2(flow);
    
    // Bilinear sampling of the source mask
    // Clamp to texture bounds
    float2 clamped = clamp(sample_pos, float2(0.0), float2(source_mask.get_width() - 1, source_mask.get_height() - 1));
    
    int2 p0 = int2(floor(clamped));
    int2 p1 = min(p0 + 1, int2(source_mask.get_width() - 1, source_mask.get_height() - 1));
    float2 frac = clamped - float2(p0);
    
    float v00 = source_mask.read(uint2(p0)).r;
    float v10 = source_mask.read(uint2(p1.x, p0.y)).r;
    float v01 = source_mask.read(uint2(p0.x, p1.y)).r;
    float v11 = source_mask.read(uint2(p1)).r;
    
    float value = mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
    
    // Threshold to re-binarize
    output_mask.write(float4(step(0.5, value)), gid);
}
```

### Kernel 2: Bidirectional warp with forward-backward blending

This is the higher-quality variant. Warp the source mask forward by t AND the target mask backward by (1-t), then blend:

```metal
kernel void warp_mask_bidirectional(
    texture2d<float, access::read>  source_mask    [[texture(0)]],
    texture2d<float, access::read>  target_mask    [[texture(1)]],
    texture2d<half, access::read>   forward_flow   [[texture(2)]],  // source → target
    texture2d<half, access::read>   backward_flow  [[texture(3)]],  // target → source
    texture2d<float, access::write> output_mask    [[texture(4)]],
    constant float& t                              [[buffer(0)]],
    uint2 gid                                      [[thread_position_in_grid]]
) {
    if (gid.x >= output_mask.get_width() || gid.y >= output_mask.get_height()) return;
    
    // Forward warp contribution: sample source at (gid - t * forward_flow)
    half2 fwd_flow = forward_flow.read(gid).rg;
    float2 src_pos = float2(gid) - t * float2(fwd_flow);
    
    // Backward warp contribution: sample target at (gid + (1-t) * backward_flow)  
    half2 bwd_flow = backward_flow.read(gid).rg;
    float2 tgt_pos = float2(gid) + (1.0 - t) * float2(bwd_flow);
    
    // Bilinear sample both
    float src_val = bilinear_sample(source_mask, src_pos);
    float tgt_val = bilinear_sample(target_mask, tgt_pos);
    
    // Blend: weight by temporal distance
    // At t=0 → fully source, at t=1 → fully target
    float blended = mix(src_val, tgt_val, t);
    
    // Threshold
    output_mask.write(float4(step(0.5, blended)), gid);
}

// Helper: bilinear sample with bounds clamping
float bilinear_sample(texture2d<float, access::read> tex, float2 pos) {
    float2 clamped = clamp(pos, float2(0.0), float2(tex.get_width() - 1, tex.get_height() - 1));
    int2 p0 = int2(floor(clamped));
    int2 p1 = min(p0 + 1, int2(tex.get_width() - 1, tex.get_height() - 1));
    float2 frac = clamped - float2(p0);
    
    float v00 = tex.read(uint2(p0)).r;
    float v10 = tex.read(uint2(p1.x, p0.y)).r;
    float v01 = tex.read(uint2(p0.x, p1.y)).r;
    float v11 = tex.read(uint2(p1)).r;
    
    return mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
}
```

### Kernel 3: Flow-warped mask with occlusion detection

More sophisticated: detect disoccluded regions (where forward and backward flow are inconsistent) and handle them separately:

```metal
kernel void warp_mask_occlusion_aware(
    texture2d<float, access::read>  source_mask    [[texture(0)]],
    texture2d<float, access::read>  target_mask    [[texture(1)]],
    texture2d<half, access::read>   forward_flow   [[texture(2)]],
    texture2d<half, access::read>   backward_flow  [[texture(3)]],
    texture2d<float, access::write> output_mask    [[texture(4)]],
    constant float& t                              [[buffer(0)]],
    constant float& occlusion_threshold            [[buffer(1)]],  // default: 1.0 (pixels)
    uint2 gid                                      [[thread_position_in_grid]]
) {
    if (gid.x >= output_mask.get_width() || gid.y >= output_mask.get_height()) return;
    
    half2 fwd = forward_flow.read(gid).rg;
    half2 bwd = backward_flow.read(gid).rg;
    
    // Forward-backward consistency check:
    // If flow is consistent, fwd_flow(x) + bwd_flow(x + fwd_flow(x)) ≈ 0
    float2 target_pos = float2(gid) + float2(fwd);
    float2 target_clamped = clamp(target_pos, float2(0), float2(forward_flow.get_width()-1, forward_flow.get_height()-1));
    half2 bwd_at_target = backward_flow.read(uint2(target_clamped)).rg;
    
    float consistency = length(float2(fwd) + float2(bwd_at_target));
    bool is_occluded = consistency > occlusion_threshold;
    
    // Warp both masks
    float2 src_pos = float2(gid) - t * float2(fwd);
    float2 tgt_pos = float2(gid) + (1.0 - t) * float2(bwd);
    float src_val = bilinear_sample(source_mask, src_pos);
    float tgt_val = bilinear_sample(target_mask, tgt_pos);
    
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
```

---

## Part 3: `interpolate()` Implementation

```swift
func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture {
    guard let flow = self.flowTexture, let srcMask = self.sourceMaskTexture else {
        // No flow computed — return source mask (fallback)
        return self.sourceMaskTexture!
    }
    
    // Create output texture
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .r8Unorm,
        width: srcMask.width,
        height: srcMask.height,
        mipmapped: false
    )
    descriptor.usage = [.shaderWrite, .shaderRead]
    descriptor.storageMode = .shared  // .private for production
    let outputTexture = device.makeTexture(descriptor: descriptor)!
    
    guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
        return srcMask
    }
    
    if useBidirectional, let revFlow = self.reverseFlowTexture, let tgtMask = self.targetMaskTexture {
        // Use bidirectional or occlusion-aware kernel
        encoder.setComputePipelineState(bidirBlendPipelineState)
        encoder.setTexture(srcMask, index: 0)
        encoder.setTexture(tgtMask, index: 1)
        encoder.setTexture(flow, index: 2)
        encoder.setTexture(revFlow, index: 3)
        encoder.setTexture(outputTexture, index: 4)
    } else {
        // Unidirectional backward warp
        encoder.setComputePipelineState(warpPipelineState)
        encoder.setTexture(srcMask, index: 0)
        encoder.setTexture(flow, index: 1)
        encoder.setTexture(outputTexture, index: 2)
    }
    
    var tValue = t
    encoder.setBytes(&tValue, length: MemoryLayout<Float>.size, index: 0)
    
    let threadgroupSize = MTLSize(width: 16, height: 16, depth: 1)
    let gridSize = MTLSize(
        width: (outputTexture.width + 15) / 16 * 16,
        height: (outputTexture.height + 15) / 16 * 16,
        depth: 1
    )
    encoder.dispatchThreads(
        MTLSize(width: outputTexture.width, height: outputTexture.height, depth: 1),
        threadsPerThreadgroup: threadgroupSize
    )
    encoder.endEncoding()
    
    return outputTexture
}
```

---

## Part 4: Variants to Benchmark

Register these variants in the benchmark runner:

```swift
let flowMethods: [MaskInterpolationMethod] = [
    // Unidirectional variants at different accuracy levels
    OpticalFlowWarpMethod(device: device, accuracy: .low, bidirectional: false, 
                          name: "flow-apple-low"),
    OpticalFlowWarpMethod(device: device, accuracy: .medium, bidirectional: false, 
                          name: "flow-apple-med"),
    OpticalFlowWarpMethod(device: device, accuracy: .high, bidirectional: false, 
                          name: "flow-apple-high"),
    
    // Bidirectional variants (compute flow both directions, blend warped masks)
    OpticalFlowWarpMethod(device: device, accuracy: .medium, bidirectional: true, 
                          name: "flow-bidir-med"),
    
    // Occlusion-aware variant
    OpticalFlowWarpMethod(device: device, accuracy: .medium, bidirectional: true, 
                          occlusionAware: true, name: "flow-occ-med"),
]
```

**Expected performance profile:**

| Variant | Prepare (ms) | Interp (ms) | Notes |
|---------|-------------|-------------|-------|
| `flow-apple-low` | ~3 | ~0.15 | Coarse flow, may miss small objects |
| `flow-apple-med` | ~8 | ~0.15 | Best quality/speed tradeoff (expected) |
| `flow-apple-high` | ~25 | ~0.15 | May be slower than EdgeTAM itself |
| `flow-bidir-med` | ~16 | ~0.2 | 2× prepare cost (two flow computations) |
| `flow-occ-med` | ~16 | ~0.25 | Small interpolation overhead for consistency check |

These numbers are estimates based on Apple documentation and reports. **Actual measurement is the point of this benchmark.**

---

## Part 5: Integration with Existing Harness

### Ensure the method runs through the same evaluation pipeline

The existing harness computes IoU, Dice, and Boundary F-score via Metal compute shaders. `OpticalFlowWarpMethod` must return a `MTLTexture` with the same format as the other methods (single-channel, values 0.0 or 1.0 after thresholding).

**Pixel format compatibility check:** The existing methods likely output `r8Unorm` or `r32Float` masks. Match whatever the harness expects. If the metrics kernels read `.r` channel and threshold at 0.5, make sure the warp kernel outputs to the `.r` channel only (as shown in the kernels above).

### Ensure frame data is available

The existing methods (Mask Blend, Sinkhorn, Mask Hold, BBox Interp) only need the two mask textures. Optical flow **also needs the RGB frame textures** from the `sourceFrame` and `targetFrame` parameters in `prepare()`.

Check that the benchmark harness actually passes these — if the DAVIS loader currently only loads masks, extend it to also load the JPEG frames:

```swift
struct DAVISFramePair {
    let sourceFrame: MTLTexture     // RGB JPEG image at keyframe t0
    let targetFrame: MTLTexture     // RGB JPEG image at keyframe t1
    let sourceMask: MTLTexture      // ground-truth mask at t0
    let targetMask: MTLTexture      // ground-truth mask at t1
    let groundTruthMasks: [MTLTexture]  // GT masks at all intermediate frames
}
```

If the harness already has this, great. If not, add JPEG loading — it's required for flow estimation and is a prerequisite for this method.

### Timing isolation

The `prepare()` timing should **only** include:
1. The `VNGenerateOpticalFlowRequest` execution time
2. The CVPixelBuffer → MTLTexture conversion time

It should **NOT** include:
- Loading JPEG frames from disk (harness overhead)
- MTLTexture → CVPixelBuffer conversion of input frames (harness format mismatch, not method cost)

If the conversion overhead is non-trivial, report it separately so we can reason about the real on-device pipeline where frames arrive as `CVPixelBuffer` from the camera and no conversion is needed.

---

## Part 6: Sanity Checks Before Running the Full Sweep

Run these checks before launching the full DAVIS benchmark:

### Check 1: Flow field visualization
For one sequence (e.g., `blackswan`), save the raw flow field as an HSV-encoded image (hue = direction, value = magnitude). Verify it looks reasonable — flow vectors should point from the object's position in the source frame toward its position in the target frame.

```swift
// Quick visualization: convert (dx,dy) → HSV → RGB
// Hue = atan2(dy, dx), Saturation = 1, Value = min(1, magnitude / max_magnitude)
```

Save a few examples to disk. If the flow is garbage (e.g., uniform zero, or random noise), something is wrong with the API call or the image format.

### Check 2: Identity flow
Run flow estimation with `source == target` (same image). The flow field should be approximately zero everywhere. If not, there's a bug.

### Check 3: Mask warp round-trip
Warp source mask by t=1.0 using the full forward flow. The result should closely match the target mask (IoU > 0.9 for rigid objects). If not, either the flow is bad or the warp kernel has a sign/direction bug.

**This is the most common bug:** getting the flow direction convention wrong. Apple's API returns flow FROM source TO target. To backward-warp the source mask to time t, you sample at `(gid - t * flow)`. If you accidentally use `+` instead of `-`, or if the flow convention is reversed, everything breaks silently with IoU around 0.5.

### Check 4: t=0 and t=1 reproduce inputs
- `interpolate(at: 0.0)` must return exactly the source mask (no warp applied)
- `interpolate(at: 1.0)` with unidirectional warp should approximate the target mask

---

## Part 7: Run the Benchmark

Run the full sweep with these configurations:

```
Methods: flow-apple-low, flow-apple-med, flow-apple-high, flow-bidir-med, flow-occ-med
         + existing: mask-blend, sinkhorn-512, mask-hold, bbox-interp
Strides: 2, 3, 4
Sequences: all DAVIS 2017 val sequences (30 sequences) 
           OR at minimum the same 5 sequences used previously for fair comparison
```

Output: append results to the existing CSV, regenerate the summary table and Pareto plot.

**Report these columns:**
```
method, sequence, stride, frame, t, iou, dice, boundary_f, contour_rmse, prepare_ms, interpolate_ms
```

---

## Expected Outcome

Based on the literature and the nature of these methods:

- `flow-apple-med` should significantly beat Mask Blend on IoU and Boundary F, especially on sequences with large object motion (breakdancer, juggle). Expected IoU: 0.82–0.88 at stride=4.
- `flow-bidir-med` should beat unidirectional on sequences with occlusion (where backward warp fills in disoccluded regions that forward warp misses). Small IoU gain (~+0.01–0.03) at 2× prepare cost.
- `flow-apple-low` may underperform Mask Blend on slow-motion sequences where the flow is too coarse.
- `flow-apple-high` will likely match `flow-apple-med` quality but at 3× the latency. Not worth it unless quality is meaningfully better.

If `flow-apple-med` doesn't beat Mask Blend, something is wrong with the implementation. Debug before concluding.
