import Metal
import os.signpost

/// Full benchmark result for one interpolated frame.
public struct BenchmarkResult {
    public let methodName: String
    public let sequenceName: String
    public let keyframeStride: Int
    public let frameIndex: Int
    public let t: Float
    public let iou: Float
    public let dice: Float
    public let boundaryF: Float
    public let contourRMSE: Float
    public let prepareMs: Double
    public let interpolateMs: Double
}

/// Aggregated per-method+stride summary across all sequences.
public struct MethodSummary {
    public let methodName: String
    public let stride: Int
    public let count: Int
    public let iouMean: Float
    public let iouP25: Float
    public let iouP50: Float
    public let iouP75: Float
    public let diceMean: Float
    public let boundaryFMean: Float
    public let contourRMSEMean: Float
    public let avgPrepareMs: Double
    public let avgInterpolateMs: Double
    public let amortizedFPS: Double
}

/// Main benchmark harness. Runs all methods × strides × sequences.
public class BenchmarkRunner {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let methods: [MaskInterpolationMethod]
    public let sequences: [DAVISSequence]
    public let strides: [Int]
    public let metricsComputer: MetricsComputer

    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        methods: [MaskInterpolationMethod],
        sequences: [DAVISSequence],
        strides: [Int] = [2, 3, 4],
        metricsComputer: MetricsComputer
    ) {
        self.device = device
        self.commandQueue = commandQueue
        self.methods = methods
        self.sequences = sequences
        self.strides = strides
        self.metricsComputer = metricsComputer
    }

    /// Run the complete benchmark suite.
    public func runAll(progress: ((String) -> Void)? = nil) -> [BenchmarkResult] {
        var results: [BenchmarkResult] = []

        for sequence in sequences {
            for stride in strides {
                for method in methods {
                    let msg = "\(method.name) | \(sequence.name) | stride=\(stride)"
                    progress?(msg)
                    let seqResults = runSequence(method: method, sequence: sequence, stride: stride)
                    results.append(contentsOf: seqResults)
                }
            }
        }

        return results
    }

    /// Run one method on one sequence at one stride.
    public func runSequence(
        method: MaskInterpolationMethod,
        sequence: DAVISSequence,
        stride: Int
    ) -> [BenchmarkResult] {
        var results: [BenchmarkResult] = []

        var keyframeA = 0
        while keyframeA + stride < sequence.frameCount {
            // Autorelease pool per keyframe pair to free all temporary Metal resources
            // (cost matrices, dual potentials, interpolated textures, boundary textures)
            autoreleasepool {
                let keyframeB = keyframeA + stride

                guard let maskA = sequence.masks[keyframeA],
                      let maskB = sequence.masks[keyframeB] else {
                    keyframeA += stride
                    return
                }

                let frameA = sequence.frames[keyframeA]
                let frameB = sequence.frames[keyframeB]

                // Measure prepare step
                let prepareMs = measurePrepare(method: method, sourceMask: maskA, targetMask: maskB,
                                               sourceFrame: frameA, targetFrame: frameB)

                // Interpolate each intermediate frame
                for j in 1..<stride {
                    let frameIdx = keyframeA + j
                    let t = Float(j) / Float(stride)

                    guard let gtMask = sequence.masks[frameIdx] else { continue }

                    // Measure interpolation step
                    var interpolated: MTLTexture?
                    let interpMs = measureInterpolate(method: method, t: t, result: &interpolated)

                    guard let pred = interpolated else { continue }

                    // Compute quality metrics
                    let metrics = metricsComputer.computeAll(pred: pred, gt: gtMask)

                    results.append(BenchmarkResult(
                        methodName: method.name,
                        sequenceName: sequence.name,
                        keyframeStride: stride,
                        frameIndex: frameIdx,
                        t: t,
                        iou: metrics.iou,
                        dice: metrics.dice,
                        boundaryF: metrics.boundaryF,
                        contourRMSE: metrics.contourRMSE,
                        prepareMs: prepareMs,
                        interpolateMs: interpMs
                    ))
                }

                keyframeA += stride
            }
        }

        return results
    }

    // MARK: - Timing

    private func measurePrepare(
        method: MaskInterpolationMethod,
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?
    ) -> Double {
        guard let cb = commandQueue.makeCommandBuffer() else { return 0 }
        let start = CFAbsoluteTimeGetCurrent()
        method.prepare(sourceMask: sourceMask, targetMask: targetMask,
                       sourceFrame: sourceFrame, targetFrame: targetFrame,
                       commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    private func measureInterpolate(
        method: MaskInterpolationMethod,
        t: Float,
        result: inout MTLTexture?
    ) -> Double {
        guard let cb = commandQueue.makeCommandBuffer() else { return 0 }
        let start = CFAbsoluteTimeGetCurrent()
        result = method.interpolate(at: t, commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    // MARK: - Summary Statistics

    /// Generate per-method, per-stride summary from raw results.
    public static func summarize(_ results: [BenchmarkResult]) -> [MethodSummary] {
        // Group by (method, stride)
        var groups: [String: [BenchmarkResult]] = [:]
        for r in results {
            let key = "\(r.methodName)|\(r.keyframeStride)"
            groups[key, default: []].append(r)
        }

        return groups.map { (key, group) in
            let parts = key.split(separator: "|")
            let methodName = String(parts[0])
            let stride = Int(parts[1])!

            let count = group.count
            let ious = group.map(\.iou).sorted()
            let dices = group.map(\.dice)
            let bfs = group.map(\.boundaryF)
            let rmses = group.map(\.contourRMSE)
            let prepTimes = group.map(\.prepareMs)
            let interpTimes = group.map(\.interpolateMs)

            let iouMean = ious.reduce(0, +) / Float(count)
            let diceMean = dices.reduce(0, +) / Float(count)
            let bfMean = bfs.reduce(0, +) / Float(count)
            let rmseMean = rmses.reduce(0, +) / Float(count)
            let avgPrep = prepTimes.reduce(0, +) / Double(count)
            let avgInterp = interpTimes.reduce(0, +) / Double(count)

            // Amortized FPS: effective fps = 1000 / (prepare_ms/(stride-1) + interpolate_ms)
            // prepare is called once per keyframe pair which produces (stride-1) interpolated frames
            let interpPerPrepare = max(1, stride - 1)
            let amortized = 1000.0 / (avgPrep / Double(interpPerPrepare) + avgInterp)

            return MethodSummary(
                methodName: methodName,
                stride: stride,
                count: count,
                iouMean: iouMean,
                iouP25: percentile(ious, 25),
                iouP50: percentile(ious, 50),
                iouP75: percentile(ious, 75),
                diceMean: diceMean,
                boundaryFMean: bfMean,
                contourRMSEMean: rmseMean,
                avgPrepareMs: avgPrep,
                avgInterpolateMs: avgInterp,
                amortizedFPS: amortized
            )
        }.sorted { a, b in
            if a.methodName != b.methodName { return a.methodName < b.methodName }
            return a.stride < b.stride
        }
    }
}

// MARK: - Helpers

private func percentile(_ sorted: [Float], _ p: Int) -> Float {
    guard !sorted.isEmpty else { return 0 }
    let idx = Float(p) / 100.0 * Float(sorted.count - 1)
    let lo = Int(idx)
    let hi = min(lo + 1, sorted.count - 1)
    let frac = idx - Float(lo)
    return sorted[lo] * (1 - frac) + sorted[hi] * frac
}
