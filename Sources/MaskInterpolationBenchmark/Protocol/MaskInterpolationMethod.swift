import Metal

/// Common protocol for all mask interpolation methods.
///
/// The benchmark harness calls `prepare` once per keyframe pair,
/// then `interpolate` for each intermediate frame.
public protocol MaskInterpolationMethod: AnyObject {
    /// Human-readable method name (used in CSV output).
    var name: String { get }

    /// One-time setup when a new keyframe pair arrives.
    /// Store any precomputed state (flow field, transport plan, etc.)
    func prepare(
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    )

    /// Generate the interpolated mask at fractional time t in (0,1).
    func interpolate(
        at t: Float,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture?
}
