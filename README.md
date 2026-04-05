# Mask Interpolation Benchmark

**Real-time segmentation mask interpolation for on-device video object segmentation, benchmarked on Apple Silicon.**

Run EdgeTAM (or any VOS model) on keyframes only, interpolate masks for intermediate frames, and hit real-time FPS without sacrificing quality.

---

![Benchmark Summary](benchmark_suite_results/benchmark_summary.png)

## Why This Exists

On-device video object segmentation models like [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) produce high-quality masks but run at 8-16 FPS on mobile hardware — too slow for real-time applications. A practical workaround: run inference every N frames and **interpolate** masks in between.

But which interpolation method should you use? Naive alpha blending? Optimal transport? Optical flow warping? Each has different quality/speed tradeoffs, and no systematic comparison existed for the on-device Metal/Apple Silicon setting.

This project provides:

- **11 mask interpolation methods** implemented in Swift + Metal, from trivial baselines to Apple Vision optical flow
- **A rigorous benchmark harness** measuring IoU, Dice, Boundary F-score, and per-frame latency
- **30,503 evaluations** across 5 video sequences, 3 keyframe strides, on Apple M4 Pro
- **Publication-quality figures** generated automatically from results

## Key Results

**Bidirectional Apple optical flow (`flow-bidir-med`) is the quality leader**, beating all other methods at every keyframe stride:

| Method | Stride 2 IoU | Stride 4 IoU | Stride 8 IoU | Prepare (ms) | Interp (ms) |
|--------|:---:|:---:|:---:|---:|---:|
| **Bidir Flow (med)** | **0.830** | **0.777** | **0.694** | 41.5 | 0.34 |
| Occ-Aware Flow | 0.821 | 0.774 | 0.690 | 41.4 | 0.35 |
| Mask Blend | 0.811 | 0.765 | 0.689 | 0.02 | 0.18 |
| Apple Flow (med) | 0.807 | 0.706 | 0.616 | 22.3 | 0.26 |
| Sinkhorn-512 | 0.779 | 0.721 | 0.648 | 51.0 | 0.55 |
| Mask Hold | 0.791 | 0.692 | 0.608 | 0.02 | 0.02 |
| BBox Interp | 0.655 | 0.630 | 0.576 | 0.31 | 0.17 |

> Measured on MacBook Pro M4 Pro (24 GB). Full results: [`benchmark_suite_results/`](benchmark_suite_results/)

### Effective FPS (with EdgeTAM at 15 FPS)

In a real pipeline, EdgeTAM runs on every N-th frame (66.7ms per inference). The total time for N frames is `EdgeTAM + prepare + (N-1) * interpolate`. Higher strides amortize both the EdgeTAM and prepare costs across more frames:

| Method | Prep (ms) | Interp (ms) | Stride 2 | Stride 4 | Stride 8 |
|--------|----------:|------------:|:---:|:---:|:---:|
| **Bidir Flow (med)** | 41.7 | 0.37 | **18 FPS** | **37 FPS** | **72 FPS** |
| Occ-Aware Flow | 41.5 | 0.38 | 18 FPS | 37 FPS | 72 FPS |
| Apple Flow (high) | 38.4 | 0.31 | 19 FPS | 38 FPS | 75 FPS |
| Apple Flow (med) | 27.1 | 0.27 | 21 FPS | 42 FPS | 84 FPS |
| Apple Flow (low) | 24.9 | 0.26 | 22 FPS | 43 FPS | 86 FPS |
| Lucas-Kanade | 7.4 | 0.22 | 27 FPS | 54 FPS | 106 FPS |
| Mask Blend | 0.0 | 0.18 | 30 FPS | 60 FPS | 118 FPS |
| Mask Hold | 0.0 | 0.02 | 30 FPS | 60 FPS | 120 FPS |
| Sinkhorn-512 | 51.1 | 0.61 | 17 FPS | 33 FPS | 66 FPS |
| Sinkhorn-256 | 47.0 | 0.80 | 17 FPS | 34 FPS | 67 FPS |
| BBox Interp | 0.3 | 0.17 | 30 FPS | 59 FPS | 117 FPS |
| *EdgeTAM only* | *—* | *—* | *15 FPS* | *15 FPS* | *15 FPS* |

At **stride 4**, Bidir Flow reaches **37 FPS** — 2.5x faster than running EdgeTAM on every frame — while achieving the best mask quality (0.777 IoU). At **stride 8**, it reaches **72 FPS** with 0.694 IoU. Mask Blend hits **60 FPS** at stride 4 with nearly zero overhead, but 1.2 IoU points lower.

### Per-Sequence Breakdown (stride=4)

![Per-Sequence Heatmap](benchmark_suite_results/per_sequence_heatmap.png)

Flow-based methods shine on sequences with large coherent motion (breakdancer, dog, skateboarder) where they track pixels through motion. Mask Blend is competitive on slow or quasi-static sequences (cups).

### When Do Methods Agree? (Real-World Examples)

Each column shows the actual predicted mask (blue) from one method, with Ground Truth in green. All examples at stride 4.

**High concordance** — all 11 methods produce similar masks. Low-motion scenes (cups) or frames near keyframes where even Mask Hold works:

![High Concordance Examples](benchmark_suite_results/examples_high_concordance.png)

**Low concordance** — methods produce visibly different masks. These are the frames that matter:

![Low Concordance Examples](benchmark_suite_results/examples_low_concordance.png)

Key patterns visible in the low-concordance mosaic:
- **juggle** (rows 1-2): The ball leaves the frame between keyframes — flow methods warp the mask to empty space, Sinkhorn sometimes holds a rough shape, all methods fail
- **breakdancer** (rows 3-4): Mid-flip deformation — flow methods track some body parts while Mask Blend smears across the motion
- **skateboarder** (rows 5-6): Large lateral motion — Sinkhorn captures the rough position better than flow methods, which warp in the wrong direction when optical flow estimation fails
- **cups/dog** (rows 7-10): Even in harder frames, flow and blend methods maintain reasonable coverage; Lucas-Kanade consistently underperforms Apple's neural flow

## Methods

### Baselines

| Method | Description | Implementation |
|--------|-------------|----------------|
| **Mask Hold** | Return the source keyframe mask unchanged. Lower bound on quality. | Trivial — cache and return. |
| **Mask Blend** | Alpha-blend source and target masks: `step(0.5, mix(src, tgt, t))`. | Metal kernel: `blend_masks` in [`BlendMasks.metal`](Sources/MaskInterpolationBenchmark/Metal/BlendMasks.metal). |
| **BBox Interp** | Linearly interpolate bounding boxes of foreground regions, fill with 1. | Metal atomics for bbox extraction + fill kernel. |

### Optimal Transport

| Method | Description | Implementation |
|--------|-------------|----------------|
| **Sinkhorn-256/512** | Extract contour points, compute OT plan via Sinkhorn iterations, displacement-interpolate and rasterize. | Full Metal pipeline in [`SinkhornMaskInterpolation/`](Sources/SinkhornMaskInterpolation/). |

Sinkhorn OT has a strong theoretical foundation but suffers from lossy contour rasterization and a 47-51ms prepare cost — slower than just running the segmentation model.

### Optical Flow (Apple Vision)

| Method | Description | Implementation |
|--------|-------------|----------------|
| **Apple Flow (low/med/high)** | `VNGenerateOpticalFlowRequest` computes dense flow source->target; backward-warp source mask by `t * flow`. | [`OpticalFlowWarpMethod.swift`](Sources/MaskInterpolationBenchmark/Methods/OpticalFlowWarpMethod.swift) + [`WarpMask.metal`](Sources/MaskInterpolationBenchmark/Metal/WarpMask.metal). |
| **Bidir Flow** | Compute flow in both directions; warp source forward and target backward, blend by temporal weight. | `warp_mask_bidir` kernel. Two `VNGenerateOpticalFlowRequest` calls per pair. |
| **Occ-Aware Flow** | Bidirectional + forward-backward consistency check. Occluded regions use the temporally closer mask instead of blending. | `warp_mask_occlusion_aware` kernel with configurable threshold. |

### Optical Flow (Lucas-Kanade Metal)

| Method | Description | Implementation |
|--------|-------------|----------------|
| **LK Metal** | Pyramidal Lucas-Kanade (4 levels, 3 iterations) implemented entirely in Metal compute shaders. | [`LucasKanadeMethod.swift`](Sources/MaskInterpolationBenchmark/Methods/LucasKanadeMethod.swift) + [`LucasKanade.metal`](Sources/MaskInterpolationBenchmark/Metal/LucasKanade.metal) + [`GaussianPyramid.metal`](Sources/MaskInterpolationBenchmark/Metal/GaussianPyramid.metal). |

The custom LK implementation runs at 7.4ms prepare (5x faster than Apple Vision) but produces lower-quality flow, resulting in worse IoU at all strides.

## Architecture

```
Sources/
├── SinkhornMaskInterpolation/     # Core OT library (Metal shaders + Swift pipeline)
│   ├── Metal/                     # Sinkhorn solver, cost matrix, rasterization kernels
│   ├── SinkhornSolver.swift
│   ├── ContourExtractor.swift
│   └── MaskInterpolationPipeline.swift
│
├── MaskInterpolationBenchmark/    # Benchmark framework library
│   ├── Protocol/                  # MaskInterpolationMethod protocol
│   ├── Methods/                   # All 6 method implementations
│   ├── Metal/                     # Metrics, warp, blend, LK kernels (5 .metal files)
│   ├── Evaluation/                # BenchmarkRunner, MetricsComputer, DAVISLoader, ResultsExporter
│   └── Utils/                     # TextureHelpers, MetalLibraryLoader
│
└── BenchmarkSuite/                # CLI executable — runs the full sweep
    └── main.swift
```

All Metal shaders are compiled at runtime from source (SPM resource bundling) — no Xcode-specific build steps required.

## Quick Start

### Prerequisites

- macOS 13+ with Apple Silicon (M1/M2/M3/M4)
- Swift 5.9+
- Video sequences with per-frame masks (EdgeTAM output or similar)

### Run the benchmark

```bash
git clone https://github.com/your-org/sinkhorn-swift.git
cd sinkhorn-swift

# Build in release mode
swift build -c release

# Run the benchmark suite
swift run -c release BenchmarkSuite
```

The benchmark loads sequences from `~/Documents/edgetam-swift/benchmark/ground_truth/` by default. Each sequence directory should contain:
- `frame_N_mask.png` — binary masks (1-indexed)
- `frame_N.jpg` — RGB frames (required for optical flow methods)
- `config.json` — sequence metadata

If RGB frames are not present, optical flow methods are automatically skipped and only baseline methods run.

### Extract frames from video (if needed)

If you have source videos but no frame images:

```bash
ffmpeg -i video.mp4 -frames:v 300 -q:v 2 -start_number 1 output_dir/frame_%d.jpg
```

### Generate figures

```bash
python3 plot_benchmark_suite.py
# Outputs 6 PNG figures to benchmark_suite_results/
```

## Evaluation Metrics

| Metric | Description | Computed via |
|--------|-------------|-------------|
| **IoU** (Jaccard) | `intersection / union` of foreground pixels | Metal atomics |
| **Dice** (Sorensen) | `2 * intersection / (pred + gt)` | Metal atomics |
| **Boundary F@2px** | Precision/recall of boundary pixels within 2px tolerance | Metal boundary extraction + dilation + matching |
| **Contour RMSE** | RMS distance from predicted to ground-truth contour points | CPU (optional, O(N^2)) |

All GPU metrics use atomic counters with thresholding at 0.5 — see [`Metrics.metal`](Sources/MaskInterpolationBenchmark/Metal/Metrics.metal).

## Interpretation of Results

### Bidirectional flow is the clear winner on quality

`flow-bidir-med` achieves the highest IoU at every stride, with +1.2 to +1.9 percentage points over Mask Blend. The improvement is largest on high-motion sequences (breakdancer: 0.638 vs 0.624 at stride 4) and sequences with non-rigid deformation (dog: 0.981 vs 0.980).

### Unidirectional flow degrades badly at high strides

At stride 2, unidirectional Apple Flow nearly matches Mask Blend (0.807 vs 0.811 IoU). But at stride 4+, it drops to 0.706 — below Mask Blend. The single-direction warp accumulates errors in occluded regions where the forward flow has no valid correspondence. Bidirectional flow corrects this by warping from both endpoints.

### Occlusion awareness adds boundary quality but not IoU

`flow-occ-med` has the best Boundary F-score at stride 2 (0.565 vs 0.543 for bidir) — the consistency check correctly identifies disoccluded boundaries. However, the hard threshold between "trust closer mask" and "blend" slightly hurts overall IoU. A softer blending scheme might help.

### Sinkhorn OT disappoints

Despite its theoretical elegance, Sinkhorn-based interpolation loses to Mask Blend on every metric. The root causes:
1. **Lossy contour rasterization** — the OT plan operates on contour points, not pixels, losing interior detail
2. **51ms prepare cost** — computing the transport plan takes longer than running EdgeTAM itself
3. **Poor boundary fidelity** — Boundary F of 0.26-0.35 vs 0.48-0.54 for flow/blend methods

### Lucas-Kanade is fast but outclassed

The custom Metal LK implementation prepares in 7.4ms (5.6x faster than Apple Vision) but produces sparse, noisy flow. It consistently underperforms both Apple Flow and Mask Blend. Apple's neural optical flow model is simply a better flow estimator.

### Mask Blend is an excellent baseline

At near-zero compute cost (0.02ms prepare, 0.18ms interpolate), Mask Blend achieves surprisingly strong IoU — only 1-2 points below the best flow method. For latency-critical applications where ~40ms of flow computation is unacceptable, Mask Blend remains the practical choice.

## Recommendation

| Use case | Recommended method | Effective FPS | Why |
|----------|-------------------|:---:|-----|
| **Maximum quality** | `flow-bidir-med` stride 4 | 37 FPS | Best IoU (0.777) at 2.5x EdgeTAM speed |
| **Quality + high FPS** | `flow-bidir-med` stride 8 | 72 FPS | 0.694 IoU at 4.8x EdgeTAM speed |
| **Quality on a budget** | `flow-apple-med` stride 4 | 42 FPS | Half the prepare cost of bidir, 0.706 IoU |
| **30 FPS target** | `mask-blend` stride 2 | 30 FPS | Near-zero cost, 0.811 IoU |
| **60 FPS target** | `mask-blend` stride 4 | 60 FPS | Still strong at 0.765 IoU |
| **120 FPS target** | `mask-blend` stride 8 | 118 FPS | 0.689 IoU, essentially free interpolation |

**Bottom line:** If you can afford ~40ms per keyframe pair (i.e., you're running EdgeTAM at <25 FPS anyway), use bidirectional Apple Flow — it delivers the best quality at 37-72 FPS. If you need every millisecond, Mask Blend achieves 60-120 FPS at only 1-2 IoU points lower.

## Benchmark Environment

| Component | Detail |
|-----------|--------|
| Machine | MacBook Pro (Mac16,7) |
| Chip | Apple M4 Pro |
| Memory | 24 GB unified |
| OS | macOS 15 (Darwin 25.0.0) |
| Swift | 5.9+ |
| Metal | Apple family 9 GPU |
| Dataset | 5 sequences, 1280x720, 1,323 total frames |
| Evaluations | 30,503 interpolated frames |
| Wall-clock | 389 seconds |

## License

MIT

## Citation

If you use this benchmark in your research:

```bibtex
@software{mask_interpolation_benchmark,
  title={Mask Interpolation Benchmark: Comparing Methods for On-Device Video Object Segmentation},
  year={2025},
  url={https://github.com/your-org/sinkhorn-swift}
}
```

## Acknowledgments

- [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) — the VOS model that motivated this work
- Apple Vision framework — `VNGenerateOpticalFlowRequest` for dense optical flow
- [Sinkhorn Distances](https://arxiv.org/abs/1306.0895) (Cuturi, 2013) — the optimal transport algorithm
