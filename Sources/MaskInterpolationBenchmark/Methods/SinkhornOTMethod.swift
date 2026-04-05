import Metal
import SinkhornMaskInterpolation

/// Wraps the existing SinkhornMaskInterpolation package behind the MaskInterpolationMethod protocol.
/// Uses the [[Bool]] code path (proven stable) instead of direct MTLTexture input.
public final class SinkhornOTMethod: MaskInterpolationMethod {
    public let name: String

    private let device: MTLDevice
    private var pipeline: MaskInterpolationPipeline
    private let config: InterpolationConfig
    private var maskWidth: Int = 0
    private var maskHeight: Int = 0

    public init(device: MTLDevice, config: InterpolationConfig = InterpolationConfig()) throws {
        self.device = device
        self.config = config
        self.pipeline = try MaskInterpolationPipeline(device: device, config: config)
        self.name = "sinkhorn-\(config.contourPointBudget)"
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

        // Convert textures to [[Bool]] and use the stable code path
        let srcBool = textureToBoolArray(sourceMask)
        let tgtBool = textureToBoolArray(targetMask)

        // Recreate pipeline each time to prevent Metal resource accumulation
        if let p = try? MaskInterpolationPipeline(device: device, config: config) {
            pipeline = p
        }
        pipeline.computeTransportPlan(from: srcBool, to: tgtBool)
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        return pipeline.interpolateMask(at: t, width: maskWidth, height: maskHeight)
    }

    private func textureToBoolArray(_ texture: MTLTexture) -> [[Bool]] {
        let w = texture.width, h = texture.height
        var pixels = [UInt8](repeating: 0, count: w * h)
        texture.getBytes(
            &pixels,
            bytesPerRow: w,
            from: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: w, height: h, depth: 1)),
            mipmapLevel: 0
        )
        var result = [[Bool]](repeating: [Bool](repeating: false, count: w), count: h)
        for y in 0..<h {
            for x in 0..<w {
                result[y][x] = pixels[y * w + x] > 127
            }
        }
        return result
    }
}
