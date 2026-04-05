import Metal

/// Pyramidal Lucas-Kanade optical flow on Metal, then backward-warp the mask.
/// Operates at quarter resolution for speed, upsamples flow bilinearly.
public final class LucasKanadeMethod: MaskInterpolationMethod {
    public let name: String = "flow-lk-metal"

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    // Pipeline states
    private let grayscalePipeline: MTLComputePipelineState
    private let downsamplePipeline: MTLComputePipelineState
    private let upsampleFlowPipeline: MTLComputePipelineState
    private let gradientPipeline: MTLComputePipelineState
    private let temporalDerivPipeline: MTLComputePipelineState
    private let lkSolvePipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState

    // Configuration
    private let pyramidLevels: Int
    private let lkIterations: Int
    private let windowRadius: Int

    // Cached state
    private var cachedSource: MTLTexture?
    private var flowField: MTLTexture?
    private var maskWidth: Int = 0
    private var maskHeight: Int = 0

    public init(
        device: MTLDevice,
        library: MTLLibrary,
        commandQueue: MTLCommandQueue,
        pyramidLevels: Int = 4,
        lkIterations: Int = 3,
        windowRadius: Int = 3
    ) throws {
        self.device = device
        self.commandQueue = commandQueue
        self.pyramidLevels = pyramidLevels
        self.lkIterations = lkIterations
        self.windowRadius = windowRadius

        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw BenchmarkError.functionNotFound(name)
            }
            return try device.makeComputePipelineState(function: fn)
        }

        self.grayscalePipeline = try makePipeline("rgba_to_grayscale")
        self.downsamplePipeline = try makePipeline("downsample_gaussian")
        self.upsampleFlowPipeline = try makePipeline("upsample_flow")
        self.gradientPipeline = try makePipeline("compute_gradients")
        self.temporalDerivPipeline = try makePipeline("compute_temporal_derivative")
        self.lkSolvePipeline = try makePipeline("lucas_kanade_solve")
        self.warpPipeline = try makePipeline("warp_mask")
    }

    public func prepare(
        sourceMask: MTLTexture,
        targetMask: MTLTexture,
        sourceFrame: MTLTexture?,
        targetFrame: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) {
        cachedSource = sourceMask
        maskWidth = sourceMask.width
        maskHeight = sourceMask.height

        guard let srcFrame = sourceFrame, let tgtFrame = targetFrame else { return }

        // Step 1: Convert to grayscale
        let srcGray = convertToGrayscale(srcFrame)
        let tgtGray = convertToGrayscale(tgtFrame)
        guard let sg = srcGray, let tg = tgtGray else { return }

        // Step 2: Build Gaussian pyramids
        let srcPyramid = buildPyramid(sg)
        let tgtPyramid = buildPyramid(tg)

        // Step 3: Coarse-to-fine LK flow estimation
        flowField = computePyramidalLK(srcPyramid: srcPyramid, tgtPyramid: tgtPyramid)
    }

    public func interpolate(at t: Float, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let src = cachedSource, let flow = flowField else { return cachedSource }
        let w = maskWidth, h = maskHeight
        guard let output = createMaskTexture(device: device, width: w, height: h, label: "LKWarpOutput") else { return nil }

        var tVal = t
        guard let tBuffer = device.makeBuffer(bytes: &tVal, length: MemoryLayout<Float>.stride, options: .storageModeShared) else { return nil }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(warpPipeline)
        encoder.setTexture(src, index: 0)
        encoder.setTexture(flow, index: 1)
        encoder.setTexture(output, index: 2)
        encoder.setBuffer(tBuffer, offset: 0, index: 0)
        encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.endEncoding()

        return output
    }

    // MARK: - Pyramid Construction

    private func convertToGrayscale(_ rgba: MTLTexture) -> MTLTexture? {
        let w = rgba.width, h = rgba.height
        guard let gray = createGrayscaleTexture(device: device, width: w, height: h, label: "Grayscale") else { return nil }

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(grayscalePipeline)
        enc.setTexture(rgba, index: 0)
        enc.setTexture(gray, index: 1)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return gray
    }

    private func buildPyramid(_ base: MTLTexture) -> [MTLTexture] {
        var pyramid = [base]
        var current = base

        for level in 1..<pyramidLevels {
            let newW = max(1, current.width / 2)
            let newH = max(1, current.height / 2)
            guard let down = createGrayscaleTexture(device: device, width: newW, height: newH, label: "Pyramid_L\(level)") else { break }

            guard let cb = commandQueue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder() else { break }
            enc.setComputePipelineState(downsamplePipeline)
            enc.setTexture(current, index: 0)
            enc.setTexture(down, index: 1)
            enc.dispatchThreads(MTLSize(width: newW, height: newH, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            pyramid.append(down)
            current = down
        }

        return pyramid
    }

    // MARK: - Pyramidal LK

    private func computePyramidalLK(srcPyramid: [MTLTexture], tgtPyramid: [MTLTexture]) -> MTLTexture? {
        let levels = min(srcPyramid.count, tgtPyramid.count)
        guard levels > 0 else { return nil }

        var currentFlow: MTLTexture?

        // Coarse to fine: start from the smallest level
        for level in stride(from: levels - 1, through: 0, by: -1) {
            let src = srcPyramid[level]
            let tgt = tgtPyramid[level]
            let w = src.width, h = src.height

            // If we have a flow from a coarser level, upsample it
            var flowIn: MTLTexture
            if let prev = currentFlow {
                guard let upsampled = createFlowTexture(device: device, width: w, height: h, label: "FlowUp_L\(level)") else { return nil }
                guard let cb = commandQueue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(upsampleFlowPipeline)
                enc.setTexture(prev, index: 0)
                enc.setTexture(upsampled, index: 1)
                enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                flowIn = upsampled
            } else {
                // Initialize to zero flow
                guard let zeroFlow = createFlowTexture(device: device, width: w, height: h, label: "FlowZero") else { return nil }
                // Zero-fill: RG16Float texture is already zero after creation on shared storage
                flowIn = zeroFlow
            }

            // Compute gradients of source image
            guard let Ix = createGrayscaleTexture(device: device, width: w, height: h, label: "Ix_L\(level)"),
                  let Iy = createGrayscaleTexture(device: device, width: w, height: h, label: "Iy_L\(level)"),
                  let It = createGrayscaleTexture(device: device, width: w, height: h, label: "It_L\(level)") else { return nil }

            guard let cb = commandQueue.makeCommandBuffer() else { return nil }

            // Compute spatial gradients
            if let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(gradientPipeline)
                enc.setTexture(src, index: 0)
                enc.setTexture(Ix, index: 1)
                enc.setTexture(Iy, index: 2)
                enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
            }

            // Compute temporal derivative
            if let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(temporalDerivPipeline)
                enc.setTexture(src, index: 0)
                enc.setTexture(tgt, index: 1)
                enc.setTexture(It, index: 2)
                enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
            }

            cb.commit()
            cb.waitUntilCompleted()

            // Iterative LK refinement
            var radius = Int32(windowRadius)
            guard let radiusBuf = device.makeBuffer(bytes: &radius, length: MemoryLayout<Int32>.stride, options: .storageModeShared) else { return nil }

            for _ in 0..<lkIterations {
                guard let flowOut = createFlowTexture(device: device, width: w, height: h, label: "FlowLK_L\(level)") else { return nil }

                guard let iterCb = commandQueue.makeCommandBuffer(),
                      let enc = iterCb.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(lkSolvePipeline)
                enc.setTexture(Ix, index: 0)
                enc.setTexture(Iy, index: 1)
                enc.setTexture(It, index: 2)
                enc.setTexture(flowIn, index: 3)
                enc.setTexture(flowOut, index: 4)
                enc.setBuffer(radiusBuf, offset: 0, index: 0)
                enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
                iterCb.commit()
                iterCb.waitUntilCompleted()

                flowIn = flowOut
            }

            currentFlow = flowIn
        }

        return currentFlow
    }
}
