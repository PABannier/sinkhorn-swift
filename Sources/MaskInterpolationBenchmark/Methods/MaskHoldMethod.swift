import Metal

/// Naive baseline: hold the source keyframe mask for all intermediate frames.
/// Zero interpolation cost. Lower bound on quality.
public final class MaskHoldMethod: MaskInterpolationMethod {
    public let name: String = "mask-hold"

    private let device: MTLDevice
    private var cachedSource: MTLTexture?

    public init(device: MTLDevice) {
        self.device = device
    }

    public func prepare(
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) {
        cachedSource = sourceMask
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        return cachedSource
    }
}
