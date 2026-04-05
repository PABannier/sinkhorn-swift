import Metal
import Vision
import CoreImage
import CoreVideo
import CoreGraphics
import ImageIO

/// Optical flow warp using Apple's VNGenerateOpticalFlowRequest.
/// Computes dense flow between keyframes, then backward-warps the source mask by t * flow.
///
/// Variants:
///  - Unidirectional: backward-warp source mask only (fastest)
///  - Bidirectional: warp both masks and blend (better quality)
///  - Occlusion-aware: bidirectional + forward-backward consistency check (best quality)
public final class OpticalFlowWarpMethod: MaskInterpolationMethod {
    public enum Accuracy: String {
        case low, medium, high

        var shortName: String {
            switch self {
            case .low: return "low"
            case .medium: return "med"
            case .high: return "high"
            }
        }

        var vnAccuracy: VNGenerateOpticalFlowRequest.ComputationAccuracy {
            switch self {
            case .low: return .low
            case .medium: return .medium
            case .high: return .high
            }
        }
    }

    public let name: String
    public let accuracy: Accuracy
    public let bidirectional: Bool
    public let occlusionAware: Bool
    private let occlusionThreshold: Float

    private let device: MTLDevice
    private let warpPipeline: MTLComputePipelineState
    private let warpBidirPipeline: MTLComputePipelineState?
    private let occlusionPipeline: MTLComputePipelineState?

    private var cachedSource: MTLTexture?
    private var cachedTarget: MTLTexture?
    private var forwardFlow: MTLTexture?
    private var backwardFlow: MTLTexture?

    // Zero-copy texture cache: avoids copying flow CVPixelBuffer → MTLTexture
    private var textureCache: CVMetalTextureCache?
    private var forwardFlowCVTexRef: CVMetalTexture?
    private var backwardFlowCVTexRef: CVMetalTexture?

    public init(
        device: MTLDevice,
        library: MTLLibrary,
        accuracy: Accuracy = .medium,
        bidirectional: Bool = false,
        occlusionAware: Bool = false,
        occlusionThreshold: Float = 1.0,
        name: String? = nil
    ) throws {
        self.device = device
        self.accuracy = accuracy
        self.bidirectional = bidirectional
        self.occlusionAware = occlusionAware
        self.occlusionThreshold = occlusionThreshold

        if let customName = name {
            self.name = customName
        } else if occlusionAware {
            self.name = "flow-occ-\(accuracy.shortName)"
        } else if bidirectional {
            self.name = "flow-bidir-\(accuracy.shortName)"
        } else {
            self.name = "flow-apple-\(accuracy.shortName)"
        }

        guard let warpFn = library.makeFunction(name: "warp_mask") else {
            throw BenchmarkError.functionNotFound("warp_mask")
        }
        self.warpPipeline = try device.makeComputePipelineState(function: warpFn)

        if bidirectional || occlusionAware {
            guard let bidirFn = library.makeFunction(name: "warp_mask_bidir") else {
                throw BenchmarkError.functionNotFound("warp_mask_bidir")
            }
            self.warpBidirPipeline = try device.makeComputePipelineState(function: bidirFn)
        } else {
            self.warpBidirPipeline = nil
        }

        if occlusionAware {
            guard let occFn = library.makeFunction(name: "warp_mask_occlusion_aware") else {
                throw BenchmarkError.functionNotFound("warp_mask_occlusion_aware")
            }
            self.occlusionPipeline = try device.makeComputePipelineState(function: occFn)
        } else {
            self.occlusionPipeline = nil
        }

        // Create CVMetalTextureCache for zero-copy flow texture creation
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache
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
        forwardFlow = nil
        backwardFlow = nil
        forwardFlowCVTexRef = nil
        backwardFlowCVTexRef = nil

        guard let srcFrame = sourceFrame, let tgtFrame = targetFrame else { return }

        // Convert MTLTexture → CVPixelBuffer for Vision framework
        guard let srcBuffer = textureToPixelBuffer(srcFrame),
              let tgtBuffer = textureToPixelBuffer(tgtFrame) else { return }

        // Compute forward flow (source → target)
        if let fwdFlowPB = computeAppleFlow(source: srcBuffer, target: tgtBuffer) {
            if let result = flowPixelBufferToTextureZeroCopy(fwdFlowPB) {
                forwardFlow = result.texture
                forwardFlowCVTexRef = result.cvTexture
            } else {
                forwardFlow = flowPixelBufferToTextureCopy(fwdFlowPB)
            }
        }

        // Compute backward flow for bidirectional or occlusion-aware variants
        if bidirectional || occlusionAware {
            if let bwdFlowPB = computeAppleFlow(source: tgtBuffer, target: srcBuffer) {
                if let result = flowPixelBufferToTextureZeroCopy(bwdFlowPB) {
                    backwardFlow = result.texture
                    backwardFlowCVTexRef = result.cvTexture
                } else {
                    backwardFlow = flowPixelBufferToTextureCopy(bwdFlowPB)
                }
            }
        }
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let src = cachedSource else { return nil }
        let w = src.width, h = src.height
        guard let output = createMaskTexture(device: device, width: w, height: h, label: "FlowWarpOutput") else { return nil }

        var tVal = t
        guard let tBuffer = device.makeBuffer(bytes: &tVal, length: MemoryLayout<Float>.stride, options: .storageModeShared) else { return nil }

        let threadgroupSize = MTLSize(width: 16, height: 16, depth: 1)
        let gridSize = MTLSize(width: w, height: h, depth: 1)

        // Priority: occlusion-aware > bidirectional > unidirectional > fallback
        if occlusionAware,
           let tgt = cachedTarget, let fwdFlow = forwardFlow, let bwdFlow = backwardFlow,
           let pipeline = occlusionPipeline {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(src, index: 0)
            encoder.setTexture(tgt, index: 1)
            encoder.setTexture(fwdFlow, index: 2)
            encoder.setTexture(bwdFlow, index: 3)
            encoder.setTexture(output, index: 4)
            encoder.setBuffer(tBuffer, offset: 0, index: 0)
            var threshold = occlusionThreshold
            encoder.setBytes(&threshold, length: MemoryLayout<Float>.stride, index: 1)
            encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
            encoder.endEncoding()
        } else if bidirectional,
                  let tgt = cachedTarget, let fwdFlow = forwardFlow, let bwdFlow = backwardFlow,
                  let pipeline = warpBidirPipeline {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(src, index: 0)
            encoder.setTexture(tgt, index: 1)
            encoder.setTexture(fwdFlow, index: 2)
            encoder.setTexture(bwdFlow, index: 3)
            encoder.setTexture(output, index: 4)
            encoder.setBuffer(tBuffer, offset: 0, index: 0)
            encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
            encoder.endEncoding()
        } else if let flow = forwardFlow {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(warpPipeline)
            encoder.setTexture(src, index: 0)
            encoder.setTexture(flow, index: 1)
            encoder.setTexture(output, index: 2)
            encoder.setBuffer(tBuffer, offset: 0, index: 0)
            encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
            encoder.endEncoding()
        } else {
            // No flow available — fall back to returning source mask
            return src
        }

        return output
    }

    // MARK: - Apple Vision Optical Flow

    private func computeAppleFlow(source: CVPixelBuffer, target: CVPixelBuffer) -> CVPixelBuffer? {
        let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: target)
        request.computationAccuracy = accuracy.vnAccuracy
        request.outputPixelFormat = kCVPixelFormatType_TwoComponent16Half

        let handler = VNImageRequestHandler(cvPixelBuffer: source)
        do {
            try handler.perform([request])
        } catch {
            print("Optical flow request failed: \(error)")
            return nil
        }

        guard let observation = request.results?.first as? VNPixelBufferObservation else {
            return nil
        }
        return observation.pixelBuffer
    }

    // MARK: - Pixel Buffer Conversion (MTLTexture → CVPixelBuffer)

    private func textureToPixelBuffer(_ texture: MTLTexture) -> CVPixelBuffer? {
        let w = texture.width
        let h = texture.height

        var pixelBuffer: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let status = CVPixelBufferCreate(
            nil, w, h,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let pb = pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        guard let baseAddr = CVPixelBufferGetBaseAddress(pb) else { return nil }

        if texture.pixelFormat == .rgba8Unorm {
            texture.getBytes(
                baseAddr,
                bytesPerRow: bytesPerRow,
                from: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: w, height: h, depth: 1)),
                mipmapLevel: 0
            )
            // Convert RGBA → BGRA in place
            let ptr = baseAddr.bindMemory(to: UInt8.self, capacity: bytesPerRow * h)
            for y in 0..<h {
                for x in 0..<w {
                    let offset = y * bytesPerRow + x * 4
                    let r = ptr[offset]
                    let b = ptr[offset + 2]
                    ptr[offset] = b
                    ptr[offset + 2] = r
                }
            }
        } else {
            // For non-RGBA textures, fill with gray
            memset(baseAddr, 128, bytesPerRow * h)
        }

        return pb
    }

    // MARK: - Flow Texture Conversion (Zero-Copy + Fallback)

    /// Zero-copy: create MTLTexture backed directly by the CVPixelBuffer's IOSurface.
    /// The returned CVMetalTexture must be retained for the lifetime of the texture use.
    private func flowPixelBufferToTextureZeroCopy(_ pixelBuffer: CVPixelBuffer) -> (texture: MTLTexture, cvTexture: CVMetalTexture)? {
        guard let cache = textureCache else { return nil }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pixelBuffer, nil,
            .rg16Float, w, h, 0, &cvTexture
        )
        guard status == kCVReturnSuccess, let cvTex = cvTexture,
              let texture = CVMetalTextureGetTexture(cvTex) else { return nil }
        return (texture, cvTex)
    }

    /// Fallback: copy pixel data from CVPixelBuffer into a new MTLTexture.
    private func flowPixelBufferToTextureCopy(_ pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        let flowW = CVPixelBufferGetWidth(pixelBuffer)
        let flowH = CVPixelBufferGetHeight(pixelBuffer)

        guard let texture = createFlowTexture(device: device, width: flowW, height: flowH, label: "FlowField") else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

        texture.replace(
            region: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: flowW, height: flowH, depth: 1)),
            mipmapLevel: 0,
            withBytes: baseAddr,
            bytesPerRow: bytesPerRow
        )

        return texture
    }
}
