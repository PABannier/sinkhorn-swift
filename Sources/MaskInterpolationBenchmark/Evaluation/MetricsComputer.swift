import Metal

/// Computes all quality metrics: IoU, Dice, Boundary F-score (F@2px), Contour RMSE.
/// Pre-allocates reusable scratch textures and buffers to avoid memory exhaustion.
public class MetricsComputer {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    // Pipeline states
    private let iouPipeline: MTLComputePipelineState
    private let extractBoundaryPipeline: MTLComputePipelineState
    private let dilateBoundaryPipeline: MTLComputePipelineState
    private let boundaryMatchPipeline: MTLComputePipelineState

    // Pre-allocated scratch resources (lazily sized)
    private var scratchWidth: Int = 0
    private var scratchHeight: Int = 0
    private var predBoundTex: MTLTexture?
    private var gtBoundTex: MTLTexture?
    private var predBoundDilatedTex: MTLTexture?
    private var gtBoundDilatedTex: MTLTexture?

    // Pre-allocated atomic counter buffers (reused every call)
    private let counterBuf0: MTLBuffer
    private let counterBuf1: MTLBuffer
    private let counterBuf2: MTLBuffer
    private let counterBuf3: MTLBuffer
    private let radiusBuf: MTLBuffer

    /// Whether to compute contour RMSE (O(N^2) on CPU — expensive for large masks).
    public var enableContourRMSE: Bool = false

    public init(device: MTLDevice, commandQueue: MTLCommandQueue, library: MTLLibrary) throws {
        self.device = device
        self.commandQueue = commandQueue

        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw BenchmarkError.functionNotFound(name)
            }
            return try device.makeComputePipelineState(function: fn)
        }

        self.iouPipeline = try makePipeline("compute_iou")
        self.extractBoundaryPipeline = try makePipeline("extract_boundary")
        self.dilateBoundaryPipeline = try makePipeline("dilate_boundary")
        self.boundaryMatchPipeline = try makePipeline("boundary_match")

        // Pre-allocate counter buffers
        guard let b0 = device.makeBuffer(length: 4, options: .storageModeShared),
              let b1 = device.makeBuffer(length: 4, options: .storageModeShared),
              let b2 = device.makeBuffer(length: 4, options: .storageModeShared),
              let b3 = device.makeBuffer(length: 4, options: .storageModeShared),
              let rb = device.makeBuffer(length: 4, options: .storageModeShared) else {
            throw BenchmarkError.pipelineCreationFailed("Failed to allocate counter buffers")
        }
        self.counterBuf0 = b0
        self.counterBuf1 = b1
        self.counterBuf2 = b2
        self.counterBuf3 = b3
        self.radiusBuf = rb

        var radius = Int32(2)
        memcpy(rb.contents(), &radius, 4)
    }

    /// Ensure scratch textures are allocated at the right size.
    private func ensureScratch(width: Int, height: Int) {
        if width == scratchWidth && height == scratchHeight { return }
        scratchWidth = width
        scratchHeight = height
        predBoundTex = createMaskTexture(device: device, width: width, height: height, label: "ScratchPredBound")
        gtBoundTex = createMaskTexture(device: device, width: width, height: height, label: "ScratchGTBound")
        predBoundDilatedTex = createMaskTexture(device: device, width: width, height: height, label: "ScratchPredBoundDil")
        gtBoundDilatedTex = createMaskTexture(device: device, width: width, height: height, label: "ScratchGTBoundDil")
    }

    /// Zero the first `count` counter buffers.
    private func zeroCounters(_ count: Int) {
        if count > 0 { memset(counterBuf0.contents(), 0, 4) }
        if count > 1 { memset(counterBuf1.contents(), 0, 4) }
        if count > 2 { memset(counterBuf2.contents(), 0, 4) }
        if count > 3 { memset(counterBuf3.contents(), 0, 4) }
    }

    /// Compute all metrics at once for a predicted mask vs ground truth.
    public func computeAll(pred: MTLTexture, gt: MTLTexture) -> FrameMetrics {
        let iouResult = computeIoUDice(pred: pred, gt: gt)
        let boundaryF = computeBoundaryF(pred: pred, gt: gt)
        let contourRMSE: Float = enableContourRMSE ? computeContourRMSE(pred: pred, gt: gt) : 0

        return FrameMetrics(
            iou: iouResult.iou,
            dice: iouResult.dice,
            boundaryF: boundaryF,
            contourRMSE: contourRMSE
        )
    }

    // MARK: - IoU and Dice (Metal atomics)

    public struct IoUDiceResult {
        public let iou: Float
        public let dice: Float
        public let intersection: Int
        public let union: Int
        public let predCount: Int
        public let gtCount: Int
    }

    public func computeIoUDice(pred: MTLTexture, gt: MTLTexture) -> IoUDiceResult {
        let w = pred.width, h = pred.height

        zeroCounters(4)

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            return IoUDiceResult(iou: 0, dice: 0, intersection: 0, union: 0, predCount: 0, gtCount: 0)
        }

        enc.setComputePipelineState(iouPipeline)
        enc.setTexture(pred, index: 0)
        enc.setTexture(gt, index: 1)
        enc.setBuffer(counterBuf0, offset: 0, index: 0) // intersection
        enc.setBuffer(counterBuf1, offset: 0, index: 1) // union
        enc.setBuffer(counterBuf2, offset: 0, index: 2) // pred_count
        enc.setBuffer(counterBuf3, offset: 0, index: 3) // gt_count
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let intersection = Int(counterBuf0.contents().load(as: UInt32.self))
        let union_ = Int(counterBuf1.contents().load(as: UInt32.self))
        let predCount = Int(counterBuf2.contents().load(as: UInt32.self))
        let gtCount = Int(counterBuf3.contents().load(as: UInt32.self))

        let iou: Float = union_ > 0 ? Float(intersection) / Float(union_) : 1.0
        let dice: Float = (predCount + gtCount) > 0 ? Float(2 * intersection) / Float(predCount + gtCount) : 1.0

        return IoUDiceResult(iou: iou, dice: dice, intersection: intersection, union: union_,
                             predCount: predCount, gtCount: gtCount)
    }

    // MARK: - Boundary F-score (F@2px)

    public func computeBoundaryF(pred: MTLTexture, gt: MTLTexture) -> Float {
        let w = pred.width, h = pred.height
        ensureScratch(width: w, height: h)

        guard let pb = predBoundTex, let gb = gtBoundTex,
              let pbd = predBoundDilatedTex, let gbd = gtBoundDilatedTex else { return 0 }

        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let gridSize = MTLSize(width: w, height: h, depth: 1)

        // Extract both boundaries + dilate — all in one command buffer
        guard let cb = commandQueue.makeCommandBuffer() else { return 0 }

        // Extract pred boundary
        if let enc = cb.makeComputeCommandEncoder() {
            enc.setComputePipelineState(extractBoundaryPipeline)
            enc.setTexture(pred, index: 0)
            enc.setTexture(pb, index: 1)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }
        // Extract GT boundary
        if let enc = cb.makeComputeCommandEncoder() {
            enc.setComputePipelineState(extractBoundaryPipeline)
            enc.setTexture(gt, index: 0)
            enc.setTexture(gb, index: 1)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }
        // Dilate pred boundary
        if let enc = cb.makeComputeCommandEncoder() {
            enc.setComputePipelineState(dilateBoundaryPipeline)
            enc.setTexture(pb, index: 0)
            enc.setTexture(pbd, index: 1)
            enc.setBuffer(radiusBuf, offset: 0, index: 0)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }
        // Dilate GT boundary
        if let enc = cb.makeComputeCommandEncoder() {
            enc.setComputePipelineState(dilateBoundaryPipeline)
            enc.setTexture(gb, index: 0)
            enc.setTexture(gbd, index: 1)
            enc.setBuffer(radiusBuf, offset: 0, index: 0)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()

        // Precision = |pred_boundary ∩ dilated_gt| / |pred_boundary|
        let precision = computeBoundaryOverlap(boundary: pb, dilatedOther: gbd)
        // Recall = |gt_boundary ∩ dilated_pred| / |gt_boundary|
        let recall = computeBoundaryOverlap(boundary: gb, dilatedOther: pbd)

        let denom = precision + recall
        if denom < 1e-8 { return 0 }
        return 2.0 * precision * recall / denom
    }

    private func computeBoundaryOverlap(boundary: MTLTexture, dilatedOther: MTLTexture) -> Float {
        let w = boundary.width, h = boundary.height

        zeroCounters(2)

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return 0 }
        enc.setComputePipelineState(boundaryMatchPipeline)
        enc.setTexture(boundary, index: 0)
        enc.setTexture(dilatedOther, index: 1)
        enc.setBuffer(counterBuf0, offset: 0, index: 0) // hits
        enc.setBuffer(counterBuf1, offset: 0, index: 1) // total
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let hits = counterBuf0.contents().load(as: UInt32.self)
        let total = counterBuf1.contents().load(as: UInt32.self)
        return total > 0 ? Float(hits) / Float(total) : 1.0
    }

    // MARK: - Contour RMSE (CPU-side)

    public func computeContourRMSE(pred: MTLTexture, gt: MTLTexture) -> Float {
        let w = pred.width, h = pred.height
        let predPixels = readMaskPixels(pred)
        let gtPixels = readMaskPixels(gt)

        let predBoundary = extractBoundaryPointsCPU(pixels: predPixels, width: w, height: h)
        let gtBoundary = extractBoundaryPointsCPU(pixels: gtPixels, width: w, height: h)

        if predBoundary.isEmpty && gtBoundary.isEmpty { return 0 }
        if predBoundary.isEmpty || gtBoundary.isEmpty { return Float(max(w, h)) }

        var sumSquaredDist: Float = 0
        for pp in predBoundary {
            var minDist2: Float = Float.greatestFiniteMagnitude
            for gp in gtBoundary {
                let dx = pp.0 - gp.0
                let dy = pp.1 - gp.1
                let d2 = dx * dx + dy * dy
                if d2 < minDist2 { minDist2 = d2 }
            }
            sumSquaredDist += minDist2
        }
        return sqrtf(sumSquaredDist / Float(predBoundary.count))
    }

    private func extractBoundaryPointsCPU(pixels: [UInt8], width: Int, height: Int) -> [(Float, Float)] {
        var boundary: [(Float, Float)] = []
        for y in 0..<height {
            for x in 0..<width {
                if pixels[y * width + x] <= 127 { continue }
                var isBoundary = false
                if x == 0 || x == width - 1 || y == 0 || y == height - 1 {
                    isBoundary = true
                } else {
                    if pixels[y * width + (x - 1)] <= 127 { isBoundary = true }
                    else if pixels[y * width + (x + 1)] <= 127 { isBoundary = true }
                    else if pixels[(y - 1) * width + x] <= 127 { isBoundary = true }
                    else if pixels[(y + 1) * width + x] <= 127 { isBoundary = true }
                }
                if isBoundary {
                    boundary.append((Float(x), Float(y)))
                }
            }
        }
        return boundary
    }
}

// MARK: - Result Structures

public struct FrameMetrics {
    public let iou: Float
    public let dice: Float
    public let boundaryF: Float
    public let contourRMSE: Float
}
