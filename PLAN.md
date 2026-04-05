# Prompt: Contour-Level Optimal Transport for Segmentation Mask Interpolation on Metal

## Context

I'm building a real-time video object segmentation pipeline for iOS. I use EdgeTAM (via CoreML) as the segmentation backbone, which runs at ~8–16 FPS on iPhone depending on the device. My goal is to increase the amortized FPS to 25–30 by running EdgeTAM only on keyframes (every 3–4 frames) and **interpolating segmentation masks for intermediate frames** using optimal transport.

The core idea: treat each binary segmentation mask as a probability distribution over its foreground pixels, compute the optimal transport plan between two consecutive keyframe masks, then use **displacement interpolation** (Wasserstein geodesic) to generate intermediate masks at fractional timesteps t ∈ (0, 1).

To keep this fast enough for real-time use, I want to operate on **contour points** (not the full pixel grid) and implement the **Sinkhorn algorithm in a Metal compute shader** for GPU-accelerated OT solving.

## What to Build

Build a Swift package called `SinkhornMaskInterpolation` with the following components:

### 1. Contour Extraction (`ContourExtractor.swift`)

Given a binary mask as a `MTLTexture` (or a `CVPixelBuffer`), extract an ordered set of contour points.

- Use the marching squares algorithm or equivalent to extract boundary points from the binary mask.
- Subsample the contour to a **fixed budget N** (default N=512, configurable up to 2048). Use uniform arc-length resampling so the points are evenly spaced along the contour.
- Handle multiple connected components: extract contours for each component separately, allocate the point budget proportionally to each component's perimeter.
- Output: a `MTLBuffer` of `float2` contour points, plus a companion `MTLBuffer` of component IDs (so we can reconstruct per-component masks later).

### 2. Cost Matrix Computation (Metal kernel: `cost_matrix.metal`)

Compute the N×N squared Euclidean distance matrix between source contour points and target contour points.

```
kernel void compute_cost_matrix(
    device const float2* source_points [[buffer(0)]],
    device const float2* target_points [[buffer(1)]],
    device float* cost_matrix          [[buffer(2)]],  // N×N, row-major
    constant uint& N                   [[buffer(3)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    // C[i,j] = ||source[i] - target[j]||^2
}
```

- Dispatch as a 2D grid of size N×N.
- Use `float` precision (not `half`) for the cost matrix to avoid numerical issues in Sinkhorn iterations.

### 3. Sinkhorn Algorithm (Metal kernel: `sinkhorn.metal`)

Implement the Sinkhorn-Knopp algorithm with entropic regularization to solve the regularized OT problem:

```
π* = argmin_{π ∈ Π(a,b)} <C, π> - ε·H(π)
```

where:
- `a` and `b` are the marginal distributions (uniform: `1/N` for both source and target contour points)
- `C` is the N×N cost matrix
- `ε` is the entropic regularization parameter (default: median of C divided by 20, tune this)
- `H(π) = -Σ_{ij} π_{ij} log(π_{ij})` is the entropy

**Implementation approach — log-domain Sinkhorn for numerical stability:**

The standard Sinkhorn iteration alternates between scaling vectors `u` and `v`:

```
u ← a / (K @ v)
v ← b / (K^T @ u)
```

where `K = exp(-C/ε)`. But this overflows/underflows for small ε. Use the **log-domain** variant instead:

```
f ← ε·log(a) - ε·logsumexp_j((f_j + g_j - C_{ij}) / ε)   [for each i]
g ← ε·log(b) - ε·logsumexp_i((f_i + g_j - C_{ij}) / ε)   [for each j]
```

where `f` and `g` are the dual potentials (log-scaling vectors).

**Metal implementation strategy:**

Each Sinkhorn iteration requires two matrix-vector-like reductions (one for rows, one for columns). Structure this as:

- **Kernel A** (`sinkhorn_update_f`): For each row `i`, compute `logsumexp` over columns `j` to update `f[i]`. Dispatch N threads (one per row). Each thread loops over N columns — use threadgroup shared memory to tile the cost matrix if N > 512.
- **Kernel B** (`sinkhorn_update_g`): Symmetric — for each column `j`, compute `logsumexp` over rows `i` to update `g[j]`.
- Alternate dispatching Kernel A and Kernel B from the CPU command buffer. Encode all iterations (default: 50, configurable) into **a single command buffer** to minimize CPU-GPU roundtrips.

**Convergence:** After each pair of iterations, optionally check the marginal constraint violation `||π·1 - a||_1`. But for real-time use, just fix the iteration count (50 is usually sufficient for ε in the right range).

**Outputs:** The dual potentials `f` and `g`, from which we can recover the transport plan `π_{ij} = exp((f_i + g_j - C_{ij}) / ε)`.

### 4. Transport Map Extraction (`transport_map.metal`)

We don't need the full N×N coupling matrix. We need the **barycentric transport map**: for each source point `i`, compute the weighted target position:

```
T(source[i]) = Σ_j  π_{ij} · target[j]  /  Σ_j π_{ij}
```

This gives us a displacement vector for each contour point: `displacement[i] = T(source[i]) - source[i]`.

Implement as a single Metal kernel:

```
kernel void compute_transport_map(
    device const float2* source_points [[buffer(0)]],
    device const float2* target_points [[buffer(1)]],
    device const float*  cost_matrix   [[buffer(2)]],
    device const float*  f             [[buffer(3)]],  // dual potential
    device const float*  g             [[buffer(4)]],  // dual potential
    constant float& epsilon            [[buffer(5)]],
    device float2* displacement        [[buffer(6)]],  // output: N displacement vectors
    constant uint& N                   [[buffer(7)]],
    uint gid                           [[thread_position_in_grid]]
) {
    // For each source point i (gid), compute barycentric map
    // Use logsumexp trick: avoid materializing π_{ij} explicitly
    // displacement[i] = (Σ_j exp((f[i]+g[j]-C[i,j])/ε) * target[j]) / (Σ_j exp((f[i]+g[j]-C[i,j])/ε)) - source[i]
}
```

### 5. Displacement Interpolation (`interpolate_mask.metal` + `MaskInterpolator.swift`)

Given the displacement vectors and a fractional timestep `t ∈ (0,1)`:

1. **Interpolate contour points:** `interpolated[i] = source[i] + t · displacement[i]`
2. **Rasterize the interpolated contour** back into a binary mask texture:
   - Fill the interior of the interpolated contour polygon using a GPU scanline fill or a signed distance approach.
   - For multi-component masks, rasterize each component separately and OR them together.

For rasterization, I suggest one of:
- **(a) Compute shader scanline fill:** Sort contour points, do horizontal ray casting per pixel row.
- **(b) Signed distance field:** Compute a coarse SDF from the interpolated contour, threshold at 0. This is more GPU-friendly.
- **(c) Render pipeline:** Use a Metal render pipeline to draw the contour as a filled polygon (triangle fan from centroid). This is likely the simplest and fastest approach.

Pick **(c)** unless you have a strong reason for another approach. The contour polygon vertices are already on the GPU.

### 6. Pipeline Orchestration (`MaskInterpolationPipeline.swift`)

The high-level API should look like:

```swift
class MaskInterpolationPipeline {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    // Configuration
    var contourPointBudget: Int = 512
    var sinkhornIterations: Int = 50
    var epsilonStrategy: EpsilonStrategy = .medianHeuristic(scale: 0.05)

    // Set keyframe masks (call when EdgeTAM produces a new mask)
    func setKeyframeMask(_ mask: MTLTexture, at frameIndex: Int)

    // Interpolate mask for an intermediate frame
    // t = fractional position between last two keyframes: 0.0 = previous keyframe, 1.0 = current keyframe
    func interpolateMask(at t: Float) -> MTLTexture

    // Full pipeline: extract contours, compute OT, cache displacement map
    // Call this once per new keyframe pair
    func computeTransportPlan(from sourceMask: MTLTexture, to targetMask: MTLTexture)
}
```

**Caching strategy:** `computeTransportPlan` is the expensive step (~1–3ms). Call it once when a new keyframe arrives. Then `interpolateMask(at:)` is cheap (~0.1–0.3ms) and can be called for each intermediate frame.

### 7. Edge Cases and Robustness

- **Empty masks:** If either keyframe mask is empty (object left the frame), skip OT and fade opacity or hold last mask.
- **Topology changes:** If the number of connected components differs between keyframes, use component-level matching first (match components by IoU or centroid proximity), then do per-component OT.
- **Very different mask sizes:** If the area ratio between masks exceeds 3:1, the displacement interpolation will look unnatural. Consider falling back to a simple alpha-blend in this case, or use unbalanced OT (add a KL divergence penalty on marginals instead of hard marginal constraints).
- **Epsilon tuning:** Too large ε → blurry transport (everything maps to centroid). Too small ε → numerical instability and noisy transport. The median heuristic (ε = median(C) * scale_factor) is standard; start with scale_factor = 0.05 and expose it as a parameter.

## Performance Budget

Target: the entire interpolation pipeline (contour extraction + Sinkhorn + displacement + rasterization) must complete in **< 5ms on iPhone 14 Pro** (A16 Bionic) so that at 30 FPS (33ms/frame), it leaves ~28ms headroom for other processing.

Rough expected breakdown:
- Contour extraction: ~0.5ms (CPU, could be GPU-accelerated later)
- Cost matrix (512×512): ~0.1ms
- Sinkhorn 50 iterations (512×512): ~1–2ms
- Transport map: ~0.1ms
- Rasterization: ~0.2ms

If Sinkhorn is too slow at N=512, fall back to N=256 (which should be 4× faster).

## File Structure

```
SinkhornMaskInterpolation/
├── Package.swift
├── Sources/
│   └── SinkhornMaskInterpolation/
│       ├── ContourExtractor.swift          // Marching squares + resampling
│       ├── MaskInterpolationPipeline.swift  // High-level API
│       ├── SinkhornSolver.swift             // Metal pipeline state setup, buffer management
│       ├── Metal/
│       │   ├── CostMatrix.metal             // Cost matrix kernel
│       │   ├── Sinkhorn.metal               // Log-domain Sinkhorn iterations
│       │   ├── TransportMap.metal            // Barycentric transport map
│       │   └── Rasterize.metal              // Contour → binary mask
│       └── Utils/
│           ├── MetalHelpers.swift           // Buffer creation, texture helpers
│           └── ContourTypes.swift           // Shared types (ContourPoint, etc.)
├── Tests/
│   └── SinkhornMaskInterpolationTests/
│       ├── SinkhornConvergenceTests.swift   // Verify marginal constraints
│       ├── InterpolationQualityTests.swift  // Compare against naive linear interpolation
│       └── PerformanceTests.swift           // Benchmark on device
└── README.md
```

## Testing Plan

1. **Unit test — Sinkhorn convergence:** Create two known distributions (e.g., two Gaussian blobs), run Sinkhorn, verify that the marginal constraints are satisfied within tolerance (||π·1 - a||_1 < 1e-3).
2. **Unit test — Known transport:** For two concentric circles of different radii, verify the transport map is approximately radial scaling.
3. **Visual test — Interpolation quality:** Take two DAVIS video frames 4 apart, extract ground-truth masks, interpolate at t=0.5, and compare the interpolated mask against the actual frame 2 mask using IoU. Target: IoU > 0.85 for rigid objects, > 0.70 for deformable objects.
4. **Performance test:** Benchmark `computeTransportPlan` and `interpolateMask` separately, report p50 and p99 latency on A16/A17 chips.

## Mathematical Reference

For your reference, here is the Sinkhorn algorithm in pseudocode:

**Input:** Cost matrix C ∈ ℝ^{N×N}, marginals a ∈ Δ_N, b ∈ Δ_N, regularization ε > 0, iterations K

**Log-domain Sinkhorn:**
```
Initialize: f = zeros(N), g = zeros(N)
For k = 1 to K:
    For each i:
        f[i] = -ε · logsumexp_j( (g[j] - C[i,j]) / ε ) + ε · log(a[i])
    For each j:
        g[j] = -ε · logsumexp_i( (f[i] - C[i,j]) / ε ) + ε · log(b[j])
```

**Transport map (barycentric projection):**
```
For each source point i:
    log_weights[j] = (f[i] + g[j] - C[i,j]) / ε    for all j
    weights[j] = softmax(log_weights)[j]
    T(source[i]) = Σ_j weights[j] · target[j]
```

**Displacement interpolation at time t:**
```
interpolated[i] = (1-t) · source[i] + t · T(source[i])
```

## Notes

- Start with the simplest correct implementation first, then optimize. Get Sinkhorn working and validated before worrying about shared memory tiling or other Metal optimizations.
- Use `os_signpost` for performance instrumentation so we can profile on Instruments.
- The contour extraction can initially be done on CPU (it's a simple algorithm and the mask resolution is small). If it becomes a bottleneck, we can port it to Metal later.
- For the rasterization step, consider using `MTLRenderPipelineState` with a simple vertex/fragment shader rather than a compute kernel — the GPU rasterizer is heavily optimized for polygon fill.
- All Metal buffers should use `.storageModeShared` for simplicity during development; switch to `.storageModePrivate` + staging buffers for production if profiling shows it helps.

