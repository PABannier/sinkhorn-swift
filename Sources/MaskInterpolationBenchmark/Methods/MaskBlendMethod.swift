import Metal

/// Naive baseline: alpha-blend source and target masks, re-binarize at 0.5.
/// Produces ghosting/doubling artifacts for moving objects.
public final class MaskBlendMethod: MaskInterpolationMethod {
    public let name: String = "mask-blend"

    private let device: MTLDevice
    private let blendPipeline: MTLComputePipelineState
    private var cachedSource: MTLTexture?
    private var cachedTarget: MTLTexture?

    public init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        guard let fn = library.makeFunction(name: "blend_masks") else {
            throw BenchmarkError.functionNotFound("blend_masks")
        }
        self.blendPipeline = try device.makeComputePipelineState(function: fn)
    }

    public func prepare(
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) {
        cachedSource = sourceMask
        cachedTarget = targetMask
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let src = cachedSource, let tgt = cachedTarget else { return nil }
        let w = src.width, h = src.height
        guard let output = createMaskTexture(device: device, width: w, height: h, label: "BlendOutput") else { return nil }

        var tVal = t
        guard let tBuffer = device.makeBuffer(bytes: &tVal, length: MemoryLayout<Float>.stride, options: .storageModeShared) else { return nil }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(blendPipeline)
        encoder.setTexture(src, index: 0)
        encoder.setTexture(tgt, index: 1)
        encoder.setTexture(output, index: 2)
        encoder.setBuffer(tBuffer, offset: 0, index: 0)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: tgSize)
        encoder.endEncoding()

        return output
    }
}
