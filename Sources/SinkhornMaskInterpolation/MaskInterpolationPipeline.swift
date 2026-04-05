import Metal
import MetalKit
import os.signpost
import simd

/// High-level API for mask interpolation using contour-level optimal transport.
///
/// Usage:
/// 1. Call `computeTransportPlan(from:to:)` once when a new keyframe pair is available.
/// 2. Call `interpolateMask(at:)` for each intermediate frame (cheap).
public class MaskInterpolationPipeline {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public var config: InterpolationConfig

    private let contourExtractor: ContourExtractor
    private let sinkhornSolver: SinkhornSolver
    private let rasterizer: ContourRasterizer

    // Cached state from last computeTransportPlan() call
    private var cachedSourceBuffer: MTLBuffer?
    private var cachedDisplacementBuffer: MTLBuffer?
    private var cachedSourceResult: ContourExtractionResult?
    private var cachedTargetResult: ContourExtractionResult?
    private var cachedN: Int = 0
    private var cachedMaskWidth: Int = 0
    private var cachedMaskHeight: Int = 0

    // Edge case state
    private var sourceMaskEmpty = false
    private var targetMaskEmpty = false
    private var fallbackToAlphaBlend = false
    private var cachedSourceTexture: MTLTexture?
    private var cachedTargetTexture: MTLTexture?

    private let signpostLog = OSLog(subsystem: "com.sinkhorn.interpolation", category: "Pipeline")

    public init(device: MTLDevice, config: InterpolationConfig = InterpolationConfig()) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            throw MetalHelperError.pipelineCreationFailed("Failed to create command queue")
        }
        self.commandQueue = queue
        self.config = config
        self.contourExtractor = ContourExtractor()
        self.sinkhornSolver = try SinkhornSolver(device: device, commandQueue: queue)
        self.rasterizer = try ContourRasterizer(device: device, commandQueue: queue)
    }

    /// Convenience initializer that creates a Metal device automatically.
    public convenience init(config: InterpolationConfig = InterpolationConfig()) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw MetalHelperError.pipelineCreationFailed("No Metal device available")
        }
        try self.init(device: device, config: config)
    }

    // MARK: - Public API

    /// Compute the optimal transport plan between two keyframe masks.
    /// This is the expensive step (~1-3ms). Call once per new keyframe pair.
    ///
    /// - Parameters:
    ///   - sourceMask: Binary mask texture for the source keyframe
    ///   - targetMask: Binary mask texture for the target keyframe
    public func computeTransportPlan(from sourceMask: MTLTexture, to targetMask: MTLTexture) {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "computeTransportPlan", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "computeTransportPlan", signpostID: signpostID) }

        cachedMaskWidth = sourceMask.width
        cachedMaskHeight = sourceMask.height
        cachedSourceTexture = sourceMask
        cachedTargetTexture = targetMask

        // Step 1: Extract contours
        let sourceResult = contourExtractor.extractContour(from: sourceMask, pointBudget: config.contourPointBudget)
        let targetResult = contourExtractor.extractContour(from: targetMask, pointBudget: config.contourPointBudget)

        cachedSourceResult = sourceResult
        cachedTargetResult = targetResult

        // Handle empty masks
        sourceMaskEmpty = sourceResult.points.isEmpty
        targetMaskEmpty = targetResult.points.isEmpty
        if sourceMaskEmpty || targetMaskEmpty {
            fallbackToAlphaBlend = true
            return
        }

        // Check area ratio for fallback
        let sourceArea = Float(sourceResult.points.count)
        let targetArea = Float(targetResult.points.count)
        let ratio = max(sourceArea, targetArea) / max(min(sourceArea, targetArea), 1)
        if ratio > config.areaRatioThreshold {
            fallbackToAlphaBlend = true
            return
        }
        fallbackToAlphaBlend = false

        // Use the minimum of the two point counts as N
        let N = min(sourceResult.points.count, targetResult.points.count)
        cachedN = N

        // Step 2: Upload contour points to GPU
        guard let sourceBuffer = makeBuffer(device: device, array: Array(sourceResult.points.prefix(N)), label: "SourceContour"),
              let targetBuffer = makeBuffer(device: device, array: Array(targetResult.points.prefix(N)), label: "TargetContour") else {
            return
        }
        cachedSourceBuffer = sourceBuffer

        // Step 3: Compute cost matrix
        guard let costBuffer = sinkhornSolver.computeCostMatrix(
            sourceBuffer: sourceBuffer,
            targetBuffer: targetBuffer,
            N: N
        ) else { return }

        // Step 4: Compute epsilon
        let epsilon = sinkhornSolver.computeEpsilon(
            strategy: config.epsilonStrategy,
            costBuffer: costBuffer,
            N: N
        )

        // Step 5: Run Sinkhorn iterations
        guard let (f, g) = sinkhornSolver.runSinkhorn(
            costBuffer: costBuffer,
            N: N,
            epsilon: epsilon,
            iterations: config.sinkhornIterations
        ) else { return }

        // Step 6: Compute transport map (displacement vectors)
        cachedDisplacementBuffer = sinkhornSolver.computeTransportMap(
            sourceBuffer: sourceBuffer,
            targetBuffer: targetBuffer,
            costBuffer: costBuffer,
            f: f,
            g: g,
            epsilon: epsilon,
            N: N
        )
    }

    /// Compute the transport plan from boolean mask arrays (convenience for testing).
    public func computeTransportPlan(from sourceMask: [[Bool]], to targetMask: [[Bool]]) {
        guard let sourceTexture = writeMaskTexture(device: device, mask: sourceMask),
              let targetTexture = writeMaskTexture(device: device, mask: targetMask) else {
            return
        }
        computeTransportPlan(from: sourceTexture, to: targetTexture)
    }

    /// Interpolate a mask at fractional timestep t ∈ [0, 1].
    /// t=0 returns the source keyframe mask, t=1 returns the target keyframe mask.
    /// This is the cheap step (~0.1-0.3ms). Call for each intermediate frame.
    ///
    /// - Parameter t: Fractional position between keyframes (0.0 = source, 1.0 = target)
    /// - Returns: Binary mask texture for the interpolated frame
    public func interpolateMask(at t: Float, width: Int? = nil, height: Int? = nil) -> MTLTexture? {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "interpolateMask", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "interpolateMask", signpostID: signpostID) }

        let w = width ?? cachedMaskWidth
        let h = height ?? cachedMaskHeight

        guard w > 0 && h > 0 else { return nil }

        // Handle edge cases
        if fallbackToAlphaBlend {
            return alphaBlendFallback(t: t, width: w, height: h)
        }

        guard let sourceBuffer = cachedSourceBuffer,
              let dispBuffer = cachedDisplacementBuffer,
              cachedN > 0 else {
            return nil
        }

        // Step 1: Interpolate contour points on GPU
        guard let interpBuffer = sinkhornSolver.interpolateContour(
            sourceBuffer: sourceBuffer,
            displacementBuffer: dispBuffer,
            t: t,
            N: cachedN
        ) else { return nil }

        // Step 2: Rasterize interpolated contour to mask texture
        return rasterizer.rasterize(
            contourBuffer: interpBuffer,
            pointCount: cachedN,
            componentIDs: cachedSourceResult?.componentIDs ?? [],
            pointsPerComponent: cachedSourceResult?.pointsPerComponent ?? [cachedN],
            width: w,
            height: h
        )
    }

    // MARK: - Fallback

    /// Alpha-blend fallback for edge cases (empty masks, large area ratio).
    private func alphaBlendFallback(t: Float, width: Int, height: Int) -> MTLTexture? {
        // If both empty, return empty mask
        if sourceMaskEmpty && targetMaskEmpty {
            return makeMaskTexture(device: device, width: width, height: height)
        }

        // If one is empty, hold the non-empty one and fade
        if sourceMaskEmpty {
            return t > 0.5 ? cachedTargetTexture : makeMaskTexture(device: device, width: width, height: height)
        }
        if targetMaskEmpty {
            return t < 0.5 ? cachedSourceTexture : makeMaskTexture(device: device, width: width, height: height)
        }

        // Area ratio too large: return source for t<0.5, target for t>=0.5
        return t < 0.5 ? cachedSourceTexture : cachedTargetTexture
    }
}

// MARK: - Contour Rasterizer

/// Rasterizes contour polygons into binary mask textures using Metal render pipeline.
class ContourRasterizer {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let renderPipelineState: MTLRenderPipelineState

    init(device: MTLDevice, commandQueue: MTLCommandQueue) throws {
        self.device = device
        self.commandQueue = commandQueue

        let library = try loadMetalLibrary(device: device)

        guard let vertexFunc = library.makeFunction(name: "rasterize_vertex"),
              let fragmentFunc = library.makeFunction(name: "rasterize_fragment") else {
            throw MetalHelperError.functionNotFound("rasterize_vertex/rasterize_fragment")
        }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vertexFunc
        desc.fragmentFunction = fragmentFunc
        desc.colorAttachments[0].pixelFormat = .r8Unorm

        self.renderPipelineState = try device.makeRenderPipelineState(descriptor: desc)
    }

    /// Rasterize contour points into a binary mask texture.
    /// Uses a triangle fan from the centroid for each connected component.
    func rasterize(
        contourBuffer: MTLBuffer,
        pointCount: Int,
        componentIDs: [UInt32],
        pointsPerComponent: [Int],
        width: Int,
        height: Int
    ) -> MTLTexture? {
        guard let texture = makeMaskTexture(device: device, width: width, height: height, label: "InterpolatedMask") else {
            return nil
        }

        // Clear texture to black
        let passDesc = MTLRenderPassDescriptor()
        passDesc.colorAttachments[0].texture = texture
        passDesc.colorAttachments[0].loadAction = .clear
        passDesc.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        passDesc.colorAttachments[0].storeAction = .store

        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return nil }

        // Read contour points for centroid computation and triangle fan construction
        let pointPtr = contourBuffer.contents().bindMemory(to: SIMD2<Float>.self, capacity: pointCount)

        var offset = 0
        for compIdx in 0..<pointsPerComponent.count {
            let count = pointsPerComponent[compIdx]
            guard count >= 3 else {
                offset += count
                continue
            }

            // Compute centroid for this component
            var centroid = SIMD2<Float>(0, 0)
            for i in 0..<count {
                centroid += pointPtr[offset + i]
            }
            centroid /= Float(count)

            // Build triangle fan vertices: centroid, p0, p1, centroid, p1, p2, ..., centroid, pN-1, p0
            var fanVertices: [SIMD2<Float>] = []
            fanVertices.reserveCapacity(count * 3)
            for i in 0..<count {
                let nextI = (i + 1) % count
                fanVertices.append(centroid)
                fanVertices.append(pointPtr[offset + i])
                fanVertices.append(pointPtr[offset + nextI])
            }

            guard let vertexBuffer = makeBuffer(device: device, array: fanVertices, label: "TriangleFan_\(compIdx)") else {
                offset += count
                continue
            }

            var viewportSize = SIMD2<Float>(Float(width), Float(height))
            guard let viewportBuffer = device.makeBuffer(bytes: &viewportSize, length: MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared) else {
                offset += count
                continue
            }

            // If this is the first component, use the pass descriptor with clear.
            // Subsequent components should load existing content.
            let renderPass: MTLRenderPassDescriptor
            if compIdx == 0 {
                renderPass = passDesc
            } else {
                let subPass = MTLRenderPassDescriptor()
                subPass.colorAttachments[0].texture = texture
                subPass.colorAttachments[0].loadAction = .load
                subPass.colorAttachments[0].storeAction = .store
                renderPass = subPass
            }

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) else {
                offset += count
                continue
            }

            encoder.setRenderPipelineState(renderPipelineState)
            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            encoder.setVertexBuffer(viewportBuffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: fanVertices.count)
            encoder.endEncoding()

            offset += count
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return texture
    }
}
