# Prompt: Baseline Comparison Methods for Mask Interpolation Benchmarking

## Context

I'm building a benchmark suite to evaluate my Sinkhorn OT-based mask interpolation method (see `SinkhornMaskInterpolation` package) against known baselines. The overarching goal is to determine whether contour-level optimal transport actually outperforms simpler, cheaper methods for interpolating segmentation masks between keyframes on iPhone.

All methods share the same setup: EdgeTAM (via CoreML) runs on **keyframes** (every N frames, N ∈ {2, 3, 4}), and a lighter interpolation method fills in the intermediate frames. We measure both **mask quality** (IoU, boundary F-score) and **latency** (ms per interpolated frame on-device).

I already have examples of Metal compute shaders and Swift GPU pipeline code in my project. Implement everything GPU-side with Metal compute shaders unless noted.

## Architecture Overview

Build a Swift package called `MaskInterpolationBenchmark` that defines a common protocol and houses all methods:

```swift
protocol MaskInterpolationMethod {
    var name: String { get }

    /// One-time setup when a new keyframe pair arrives.
    /// Store any precomputed state (flow field, transport plan, etc.)
    func prepare(
        sourceMask: MTLTexture,   // binary mask at keyframe t0
        targetMask: MTLTexture,   // binary mask at keyframe t1
        sourceFrame: MTLTexture,  // RGB frame at t0 (some methods need pixel data)
        targetFrame: MTLTexture,  // RGB frame at t1
        commandBuffer: MTLCommandBuffer
    )

    /// Generate the interpolated mask at fractional time t ∈ (0,1)
    func interpolate(
        at t: Float,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture
}
```

Every method implements this protocol. The benchmark harness calls `prepare` once per keyframe pair, then `interpolate` for each intermediate frame. Latency is measured separately for `prepare` and `interpolate`.

---

## Method 1: Optical Flow Warp (`OpticalFlowWarpMethod`)

### Concept

Compute dense optical flow between the two keyframes, then warp the source mask forward by fraction t of the flow field. This is the most standard baseline in video segmentation acceleration.

### Implementation

#### 1a. Flow Estimation — Two options, implement both as sub-variants:

**Variant A: `VNGenerateOpticalFlowRequest` (Apple Vision framework)**

Use Apple's built-in optical flow API. This runs on the ANE/GPU transparently and produces a dense flow field as a `CVPixelBuffer` of `kCVPixelFormatType_TwoComponent16Half` (two float16 channels: dx, dy).

```swift
func computeAppleFlow(source: CVPixelBuffer, target: CVPixelBuffer) -> CVPixelBuffer {
    let request = VNGenerateOpticalFlowRequest(targetedImage: targetHandler)
    request.computationAccuracy = .medium  // .low / .medium / .high — benchmark all three
    request.outputPixelFormat = kCVPixelFormatType_TwoComponent16Half
    let handler = VNImageRequestHandler(cvPixelBuffer: source)
    try handler.perform([request])
    return request.results?.pixelBuffer
}
```

Convert the resulting `CVPixelBuffer` to a `MTLTexture` for the warp step. Use `.medium` accuracy as default — `.high` may be too slow for real-time, `.low` may be too noisy. Benchmark all three.

**Variant B: Lucas-Kanade on Metal (custom shader)**

Implement a pyramidal Lucas-Kanade optical flow solver as Metal compute shaders. This gives us full control over resolution and iteration count:

- Build a 4-level Gaussian pyramid of both source and target grayscale frames (Metal compute shader: box downsample or Gaussian blur + subsample).
- At each pyramid level (coarse to fine), for each pixel, solve the 2×2 LK system within a 5×5 or 7×7 window to get (dx, dy). Use the Scharr gradient filter for Ix, Iy.
- Upsample the flow from coarser level and refine at the finer level.
- Output: a `MTLTexture` with `.rg16Float` format, same resolution as input.

Metal kernel structure:
```
// Pyramid level construction
kernel void downsample_gaussian(...)

// Gradient computation (Scharr)
kernel void compute_gradients(
    texture2d<float, access::read> frame [[texture(0)]],
    texture2d<float, access::write> Ix [[texture(1)]],
    texture2d<float, access::write> Iy [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
)

// LK solve per pixel at one pyramid level
kernel void lucas_kanade_solve(
    texture2d<float, access::read> Ix [[texture(0)]],
    texture2d<float, access::read> Iy [[texture(1)]],
    texture2d<float, access::read> It [[texture(2)]],    // temporal derivative
    texture2d<float, access::read> flow_prev [[texture(3)]],  // upsampled from coarser
    texture2d<float, access::write> flow_out [[texture(4)]],
    constant int& window_radius [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Accumulate A^T A and A^T b over the window
    // A^T A = [[sum(Ix*Ix), sum(Ix*Iy)], [sum(Ix*Iy), sum(Iy*Iy)]]
    // A^T b = [sum(Ix*It), sum(Iy*It)]
    // Solve 2x2 system, add to flow_prev
}
```

Use 3 iterations per pyramid level, 4 levels. This should run under 2ms at 480×270 resolution.

#### 1b. Mask Warp (Metal kernel: `warp_mask.metal`)

Given the dense flow field F(x,y) = (dx, dy) from source→target and a fractional time t, warp the source mask:

```
kernel void warp_mask(
    texture2d<float, access::read> source_mask [[texture(0)]],
    texture2d<float, access::read> flow_field  [[texture(1)]],  // rg16Float: (dx,dy)
    texture2d<float, access::write> output_mask [[texture(2)]],
    constant float& t [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float2 flow = flow_field.read(gid).rg;
    float2 sample_pos = float2(gid) - t * flow;  // backward warp
    // Bilinear sample source_mask at sample_pos
    // Threshold at 0.5 to re-binarize
    output_mask.write(result, gid);
}
```

**Important:** Use *backward* warping (sample source at displaced position) not forward warping (splat source pixels), because backward warping naturally fills every output pixel with no holes.

Also implement a forward-backward consistency variant: compute flow in both directions, warp source mask forward by t and target mask backward by (1-t), then blend (logical OR or average + threshold). This handles disocclusion regions better.

### Sub-variants to benchmark
| Variant | Flow source | Accuracy | Notes |
|---------|------------|----------|-------|
| `flow-apple-low` | VNGenerateOpticalFlowRequest | .low | Fastest |
| `flow-apple-med` | VNGenerateOpticalFlowRequest | .medium | Default |
| `flow-apple-high` | VNGenerateOpticalFlowRequest | .high | Highest quality |
| `flow-lk-metal` | Custom LK on Metal | 4-level, 3-iter | Full control |
| `flow-bidir` | Apple .medium, both directions | .medium | Forward-backward blend |

---

## Method 2: Adaptive Keyframe Refresh (`AdaptiveRefreshMethod`)

### Concept

Instead of interpolating at all, run EdgeTAM at full rate but **skip** the expensive memory-attention step on most frames, using only the image encoder + mask decoder with a lightweight confidence check. When confidence drops below a threshold, do a full "track step" that updates the memory bank.

This is a different strategy: rather than "run model every N frames and interpolate between", it's "run a stripped-down forward pass every frame but only pay the full cost occasionally."

### Implementation

#### 2a. EdgeTAM Forward Pass Decomposition

EdgeTAM's per-frame pipeline has three stages with distinct costs:
1. **Image encoder** (~25ms on iPhone 15 Pro): encode the current frame.
2. **Memory attention** (~20ms): cross-attend current features against the memory bank.
3. **Mask decoder** (~5ms): predict the mask from attended features.

The key insight: stages 1+3 alone (without memory attention) can still produce a mask — it's just less accurate because it lacks temporal context. We call this the **"amnesic" forward pass**.

Implement two CoreML inference paths:

**Full TrackStep** (all three stages):
```swift
func fullTrackStep(frame: CVPixelBuffer) -> (mask: MTLTexture, confidence: Float) {
    // Run the full EdgeTAM pipeline
    // Update memory bank with this frame's features
    // Return predicted mask and IoU confidence score (sobj from mask decoder)
}
```

**Light step** (encoder + decoder only, skip memory attention):
```swift
func lightStep(frame: CVPixelBuffer, lastMask: MTLTexture) -> (mask: MTLTexture, confidence: Float) {
    // Run image encoder only
    // Use the LAST memory-attended features (cached) instead of recomputing
    // Run mask decoder conditioned on cached features + lastMask as prompt
    // Return mask and confidence
}
```

If EdgeTAM's CoreML export doesn't naturally decompose this way, implement the alternative: **mask prompting**. Run the full model but feed the previous frame's mask as an input prompt (bounding box derived from it). This is cheaper than a blind track step because the prompt constrains the search space.

#### 2b. Confidence-Based Scheduling

```swift
class AdaptiveRefreshScheduler {
    var confidenceThreshold: Float = 0.7     // IoU score below which we trigger full refresh
    var maxSkipFrames: Int = 4               // Force a full TrackStep after this many light steps
    var framesSinceLastFull: Int = 0

    func shouldRunFull(confidence: Float) -> Bool {
        framesSinceLastFull += 1
        if confidence < confidenceThreshold || framesSinceLastFull >= maxSkipFrames {
            framesSinceLastFull = 0
            return true
        }
        return false
    }
}
```

The `confidence` signal comes from EdgeTAM's mask decoder, which outputs an IoU prediction score alongside each mask. Use this as-is — it's a free signal.

#### 2c. Fallback: Warp-Between-Full-Steps

When a light step produces low confidence but we haven't reached `maxSkipFrames` yet, use optical flow warp (Method 1, apple .medium) from the last full-step mask as a fallback instead of trusting the degraded light-step mask. This creates a hybrid: `AdaptiveRefresh + FlowFallback`.

### Sub-variants to benchmark
| Variant | Full step frequency | Confidence threshold | Notes |
|---------|-------------------|---------------------|-------|
| `refresh-every2` | Every 2 frames | 0.7 | Light interleaving |
| `refresh-every4` | Every 4 frames | 0.7 | Aggressive skip |
| `refresh-adaptive` | Confidence-driven | 0.7 | Fully adaptive |
| `refresh-adaptive-flow` | Confidence-driven | 0.7 | Hybrid with flow fallback |

---

## Method 3: Naive Baselines (for lower-bound reference)

Implement these as trivial sanity-check baselines:

### 3a. Mask Hold (`MaskHoldMethod`)
Simply reuse the last keyframe's mask for all intermediate frames. Zero compute cost. This is the lower bound for quality — any interpolation method that doesn't beat this is useless.

```swift
func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture {
    return sourceMask  // just return the last keyframe mask unchanged
}
```

### 3b. Mask Blend (`MaskBlendMethod`)
Alpha-blend source and target masks: `output = (1-t) * source + t * target`, then threshold at 0.5. This is the naive pixel-wise interpolation — it produces ghosting/doubling artifacts for moving objects but is useful as a reference.

```
kernel void blend_masks(
    texture2d<float, access::read> source [[texture(0)]],
    texture2d<float, access::read> target [[texture(1)]],
    texture2d<float, access::write> output [[texture(2)]],
    constant float& t [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float s = source.read(gid).r;
    float tgt = target.read(gid).r;
    float blended = mix(s, tgt, t);
    output.write(float4(step(0.5, blended)), gid);
}
```

### 3c. Bounding Box Interpolation (`BBoxInterpMethod`)
Extract the axis-aligned bounding box of the mask in both keyframes, linearly interpolate the box corners, fill the interpolated box as the mask. Extremely fast, gives a coarse upper bound on the object's location.

---

## Method 4 (the method under test): Sinkhorn OT

Already implemented in the `SinkhornMaskInterpolation` package. Wrap it to conform to the `MaskInterpolationMethod` protocol.

---

## Benchmark Harness

### Dataset

Use **DAVIS 2017** (480p, 30fps) as the primary benchmark dataset. It has per-frame ground truth masks for ~90 video sequences with diverse object types (rigid, deformable, multi-object, occlusion-heavy).

Download the dataset and prepare it as:
```
DAVIS/
├── JPEGImages/480p/{sequence_name}/00000.jpg, 00001.jpg, ...
├── Annotations/480p/{sequence_name}/00000.png, 00001.png, ...
```

For each sequence:
1. Designate keyframes at stride N (e.g., frames 0, 4, 8, 12, ...).
2. Use the **ground-truth masks** at keyframe positions as `sourceMask` / `targetMask` inputs to each method. This isolates the interpolation quality from EdgeTAM's own segmentation errors.
3. Evaluate interpolated masks at intermediate frame positions against ground-truth.

Also run an **end-to-end** variant where EdgeTAM actually produces the keyframe masks (not ground truth), to measure the compounding of segmentation error + interpolation error.

### Metrics

For each interpolated frame, compute:

**Quality metrics:**
- **IoU** (Jaccard index): `|pred ∩ gt| / |pred ∪ gt|`
- **Boundary F-score** (F@2px): precision/recall of predicted boundary within 2px of ground-truth boundary. This is the standard DAVIS metric and is more sensitive to contour accuracy than IoU.
- **Contour RMSE**: average distance from predicted contour points to nearest ground-truth contour point (in pixels). Particularly relevant for our use case since we're blurring/tracking for visual effect.

Implement IoU and boundary F as Metal compute shaders for fast evaluation:

```
kernel void compute_iou(
    texture2d<float, access::read> pred [[texture(0)]],
    texture2d<float, access::read> gt   [[texture(1)]],
    device atomic_uint* intersection    [[buffer(0)]],
    device atomic_uint* union_count     [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float p = pred.read(gid).r;
    float g = gt.read(gid).r;
    bool p_fg = p > 0.5;
    bool g_fg = g > 0.5;
    if (p_fg && g_fg) atomic_fetch_add_explicit(intersection, 1, memory_order_relaxed);
    if (p_fg || g_fg) atomic_fetch_add_explicit(union_count, 1, memory_order_relaxed);
}
```

**Performance metrics:**
- `prepare_ms`: latency of the `prepare` call (one-time per keyframe pair).
- `interpolate_ms`: latency of a single `interpolate` call.
- `amortized_fps`: effective FPS = 1000 / (prepare_ms/N + interpolate_ms), where N is the keyframe stride.
- Peak GPU memory usage during each method.

Use `os_signpost` intervals for all timing. Measure on-device with **Xcode Instruments** (GPU profiler), not wall-clock time, to isolate GPU execution from CPU scheduling jitter.

### Benchmark Runner

```swift
struct BenchmarkResult {
    let methodName: String
    let sequenceName: String
    let keyframeStride: Int
    let frameIndex: Int
    let t: Float               // fractional position within keyframe interval
    let iou: Float
    let boundaryF: Float
    let contourRMSE: Float
    let prepareMs: Double
    let interpolateMs: Double
}

class BenchmarkRunner {
    let methods: [MaskInterpolationMethod]
    let sequences: [DAVISSequence]
    let strides: [Int] = [2, 3, 4]

    func runAll() -> [BenchmarkResult] {
        var results: [BenchmarkResult] = []
        for sequence in sequences {
            for stride in strides {
                for method in methods {
                    let seqResults = runSequence(method: method, sequence: sequence, stride: stride)
                    results.append(contentsOf: seqResults)
                }
            }
        }
        return results
    }

    func runSequence(method: MaskInterpolationMethod, sequence: DAVISSequence, stride: Int) -> [BenchmarkResult] {
        // For each keyframe pair (i, i+stride):
        //   1. Call method.prepare(sourceMask, targetMask, sourceFrame, targetFrame)
        //   2. For each intermediate frame j in (i, i+stride):
        //      t = Float(j - i) / Float(stride)
        //      interpolated = method.interpolate(at: t)
        //      compare interpolated vs ground-truth at frame j
    }
}
```

### Output

Export results as a CSV:
```
method,sequence,stride,frame,t,iou,boundary_f,contour_rmse,prepare_ms,interpolate_ms
sinkhorn-512,blackswan,4,1,0.25,0.91,0.88,2.3,1.8,0.2
flow-apple-med,blackswan,4,1,0.25,0.89,0.85,3.1,3.2,0.1
...
```

Also generate per-sequence summary statistics (mean, p25, p75 per method × stride) and an aggregated Pareto plot of mean IoU vs. amortized FPS across all methods.

---

## File Structure

```
MaskInterpolationBenchmark/
├── Package.swift
├── Sources/
│   └── MaskInterpolationBenchmark/
│       ├── Protocol/
│       │   └── MaskInterpolationMethod.swift         // Protocol definition
│       ├── Methods/
│       │   ├── SinkhornOTMethod.swift                // Wraps SinkhornMaskInterpolation package
│       │   ├── OpticalFlowWarpMethod.swift            // Apple VNRequest + warp shader
│       │   ├── LucasKanadeMetal.swift                 // Custom LK flow estimation
│       │   ├── AdaptiveRefreshMethod.swift             // EdgeTAM adaptive keyframing
│       │   ├── MaskHoldMethod.swift                   // Naive: hold last mask
│       │   ├── MaskBlendMethod.swift                  // Naive: alpha-blend
│       │   └── BBoxInterpMethod.swift                 // Naive: bounding box lerp
│       ├── Metal/
│       │   ├── WarpMask.metal                         // Backward warp kernel
│       │   ├── LucasKanade.metal                      // Pyramid LK kernels
│       │   ├── GaussianPyramid.metal                  // Image pyramid construction
│       │   ├── BlendMasks.metal                       // Alpha-blend kernel
│       │   └── Metrics.metal                          // IoU, boundary F compute shaders
│       ├── Evaluation/
│       │   ├── MetricsComputer.swift                  // IoU, boundary F, contour RMSE
│       │   ├── BenchmarkRunner.swift                  // Main harness
│       │   ├── DAVISLoader.swift                      // Load DAVIS sequences
│       │   └── ResultsExporter.swift                  // CSV + summary stats
│       └── Utils/
│           ├── TextureHelpers.swift
│           └── TimingHelpers.swift                    // os_signpost wrappers
├── Tests/
│   └── MaskInterpolationBenchmarkTests/
│       ├── MetricsAccuracyTests.swift                 // Verify IoU/F computation
│       └── MethodSanityTests.swift                    // Each method produces valid masks
└── README.md
```

---

## Implementation Order

Build in this order, testing incrementally:

1. **Protocol + naive baselines** (MaskHold, MaskBlend, BBoxInterp) — get the harness working end-to-end with trivially simple methods. Validate metrics computation against known IoU values.

2. **DAVIS loader + metrics** — load sequences, compute ground-truth metrics. Verify that MaskHold at stride=1 gives IoU=1.0 (sanity check).

3. **Optical flow warp (Apple VNRequest variant)** — this is the most important baseline. Get `flow-apple-med` working and validated before anything else.

4. **Optical flow warp (custom LK on Metal)** — secondary variant for full GPU control. Compare its flow quality against Apple's implementation on a few sequences.

5. **Sinkhorn OT wrapper** — integrate the existing `SinkhornMaskInterpolation` package behind the protocol.

6. **Adaptive refresh** — this requires CoreML integration and is the most complex. Start with the simple "run EdgeTAM every N frames, hold mask between" variant, then add confidence-based scheduling.

7. **Full benchmark sweep** — run all methods × all strides × all DAVIS sequences. Export CSV. Generate Pareto plot.

---

## What "Winning" Looks Like

The Sinkhorn OT method is worth pursuing if it lands in the **top-right of the Pareto frontier** (high IoU, high amortized FPS). Specifically:

- **OT beats flow-warp on IoU/boundary-F** at the same keyframe stride, especially for deformable objects and topology-preserving motion (things that flow handles poorly, like thin structures).
- **OT is faster than flow estimation** (likely true: Sinkhorn on 512 contour points should be cheaper than dense LK on 480p frames).
- **OT doesn't catastrophically fail** on topology changes, partial occlusion, or fast motion more often than flow-warp does.

If flow-warp (especially the Apple API variant) matches OT quality at lower latency, then OT is not justified and the simpler approach wins. That's a valid outcome — the benchmark exists to answer this honestly.

---

## Notes

- The `AdaptiveRefreshMethod` is not strictly an interpolation method — it runs the model on every frame. Its "prepare" cost is the full EdgeTAM pass, and "interpolate" cost is the light step. Account for this in the amortized FPS calculation: it's `1000 / (full_ms/maxSkipFrames + light_ms)`.
- For multi-object sequences in DAVIS 2017, run each method independently per object and average metrics. Don't try to do joint interpolation across objects — that's a different research problem.
- Apple's `VNGenerateOpticalFlowRequest` accuracy levels have significant latency differences. On iPhone 15 Pro: `.low` ~3ms, `.medium` ~8ms, `.high` ~25ms. The `.high` variant may be slower than just running EdgeTAM, making it pointless — but include it for completeness.
- For the custom LK Metal implementation, operate at quarter resolution (120×68 for 480p input) and upsample the flow bilinearly. The mask warp doesn't need subpixel-accurate flow.
- When computing boundary F-score, dilate both predicted and ground-truth boundaries by 2 pixels before computing precision/recall. This is the standard DAVIS protocol.

