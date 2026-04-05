import Metal

/// Naive baseline: extract bounding boxes from source/target masks,
/// linearly interpolate the box corners, fill the interpolated box.
public final class BBoxInterpMethod: MaskInterpolationMethod {
    public let name: String = "bbox-interp"

    private let device: MTLDevice
    private let bboxPipeline: MTLComputePipelineState
    private let fillPipeline: MTLComputePipelineState

    private var sourceBBox: (Float, Float, Float, Float) = (0, 0, 0, 0)
    private var targetBBox: (Float, Float, Float, Float) = (0, 0, 0, 0)
    private var maskWidth: Int = 0
    private var maskHeight: Int = 0

    private let commandQueue: MTLCommandQueue

    public init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            throw BenchmarkError.pipelineCreationFailed("Failed to create command queue")
        }
        self.commandQueue = queue
        guard let bboxFn = library.makeFunction(name: "compute_bbox"),
              let fillFn = library.makeFunction(name: "fill_bbox") else {
            throw BenchmarkError.functionNotFound("compute_bbox/fill_bbox")
        }
        self.bboxPipeline = try device.makeComputePipelineState(function: bboxFn)
        self.fillPipeline = try device.makeComputePipelineState(function: fillFn)
    }

    public func prepare(
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) {
        maskWidth = sourceMask.width
        maskHeight = sourceMask.height
        sourceBBox = computeBBox(mask: sourceMask)
        targetBBox = computeBBox(mask: targetMask)
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let output = createMaskTexture(device: device, width: maskWidth, height: maskHeight, label: "BBoxOutput") else { return nil }

        // Linearly interpolate bounding box corners
        let minX = sourceBBox.0 * (1 - t) + targetBBox.0 * t
        let minY = sourceBBox.1 * (1 - t) + targetBBox.1 * t
        let maxX = sourceBBox.2 * (1 - t) + targetBBox.2 * t
        let maxY = sourceBBox.3 * (1 - t) + targetBBox.3 * t

        var bbox = SIMD4<Float>(minX, minY, maxX, maxY)
        guard let bboxBuf = device.makeBuffer(bytes: &bbox, length: MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared) else { return nil }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(fillPipeline)
        encoder.setTexture(output, index: 0)
        encoder.setBuffer(bboxBuf, offset: 0, index: 0)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreads(MTLSize(width: maskWidth, height: maskHeight, depth: 1), threadsPerThreadgroup: tgSize)
        encoder.endEncoding()

        return output
    }

    /// Computes bounding box using its own command buffer (needs synchronous readback).
    private func computeBBox(mask: MTLTexture) -> (Float, Float, Float, Float) {
        let w = mask.width, h = mask.height

        // Initialize atomics: min to large values, max to 0
        var minVal: UInt32 = UInt32.max
        var maxVal: UInt32 = 0
        guard let minXBuf = device.makeBuffer(bytes: &minVal, length: 4, options: .storageModeShared),
              let minYBuf = device.makeBuffer(bytes: &minVal, length: 4, options: .storageModeShared),
              let maxXBuf = device.makeBuffer(bytes: &maxVal, length: 4, options: .storageModeShared),
              let maxYBuf = device.makeBuffer(bytes: &maxVal, length: 4, options: .storageModeShared) else {
            return (0, 0, 0, 0)
        }

        guard let cb = commandQueue.makeCommandBuffer(),
              let encoder = cb.makeComputeCommandEncoder() else { return (0, 0, 0, 0) }
        encoder.setComputePipelineState(bboxPipeline)
        encoder.setTexture(mask, index: 0)
        encoder.setBuffer(minXBuf, offset: 0, index: 0)
        encoder.setBuffer(minYBuf, offset: 0, index: 1)
        encoder.setBuffer(maxXBuf, offset: 0, index: 2)
        encoder.setBuffer(maxYBuf, offset: 0, index: 3)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: tgSize)
        encoder.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()

        let mnx = minXBuf.contents().load(as: UInt32.self)
        let mny = minYBuf.contents().load(as: UInt32.self)
        let mxx = maxXBuf.contents().load(as: UInt32.self)
        let mxy = maxYBuf.contents().load(as: UInt32.self)

        if mnx == UInt32.max {
            // Empty mask
            return (0, 0, 0, 0)
        }

        return (Float(mnx), Float(mny), Float(mxx), Float(mxy))
    }
}
