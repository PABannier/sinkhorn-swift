import Metal
import os.signpost

/// Manages Metal compute pipeline states and buffers for the Sinkhorn OT solver.
/// Handles cost matrix computation, Sinkhorn iterations, and transport map extraction.
public class SinkhornSolver {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let library: MTLLibrary

    // Compute pipeline states
    private let costMatrixPipeline: MTLComputePipelineState
    private let sinkhornUpdateFPipeline: MTLComputePipelineState
    private let sinkhornUpdateGPipeline: MTLComputePipelineState
    private let transportMapPipeline: MTLComputePipelineState
    private let interpolateContourPipeline: MTLComputePipelineState

    // Performance logging
    private let signpostLog = OSLog(subsystem: "com.sinkhorn.interpolation", category: "SinkhornSolver")

    public init(device: MTLDevice, commandQueue: MTLCommandQueue) throws {
        self.device = device
        self.commandQueue = commandQueue

        // Load Metal library
        self.library = try loadMetalLibrary(device: device)

        // Create compute pipeline states
        self.costMatrixPipeline = try SinkhornSolver.makePipeline(library: library, functionName: "compute_cost_matrix", device: device)
        self.sinkhornUpdateFPipeline = try SinkhornSolver.makePipeline(library: library, functionName: "sinkhorn_update_f", device: device)
        self.sinkhornUpdateGPipeline = try SinkhornSolver.makePipeline(library: library, functionName: "sinkhorn_update_g", device: device)
        self.transportMapPipeline = try SinkhornSolver.makePipeline(library: library, functionName: "compute_transport_map", device: device)
        self.interpolateContourPipeline = try SinkhornSolver.makePipeline(library: library, functionName: "interpolate_contour", device: device)
    }

    private static func makePipeline(library: MTLLibrary, functionName: String, device: MTLDevice) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: functionName) else {
            throw MetalHelperError.functionNotFound(functionName)
        }
        do {
            return try device.makeComputePipelineState(function: function)
        } catch {
            throw MetalHelperError.pipelineCreationFailed(error.localizedDescription)
        }
    }

    // MARK: - Cost Matrix

    /// Compute the N×N squared Euclidean distance matrix on GPU.
    /// Returns synchronously after GPU completes.
    public func computeCostMatrix(
        sourceBuffer: MTLBuffer,
        targetBuffer: MTLBuffer,
        N: Int
    ) -> MTLBuffer? {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "computeCostMatrix", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "computeCostMatrix", signpostID: signpostID) }

        let costSize = N * N * MemoryLayout<Float>.stride
        guard let costBuffer = device.makeBuffer(length: costSize, options: .storageModeShared) else {
            return nil
        }
        costBuffer.label = "CostMatrix"

        var n = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &n, length: MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            return nil
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }

        encoder.setComputePipelineState(costMatrixPipeline)
        encoder.setBuffer(sourceBuffer, offset: 0, index: 0)
        encoder.setBuffer(targetBuffer, offset: 0, index: 1)
        encoder.setBuffer(costBuffer, offset: 0, index: 2)
        encoder.setBuffer(nBuffer, offset: 0, index: 3)

        let threadgroupSize = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreads(MTLSize(width: N, height: N, depth: 1), threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return costBuffer
    }

    // MARK: - Epsilon Computation

    /// Compute epsilon based on the strategy and cost matrix.
    public func computeEpsilon(strategy: EpsilonStrategy, costBuffer: MTLBuffer, N: Int) -> Float {
        switch strategy {
        case .fixed(let eps):
            return eps
        case .medianHeuristic(let scale):
            return computeMedianEpsilon(costBuffer: costBuffer, N: N, scale: scale)
        }
    }

    private func computeMedianEpsilon(costBuffer: MTLBuffer, N: Int, scale: Float) -> Float {
        let count = N * N
        let ptr = costBuffer.contents().bindMemory(to: Float.self, capacity: count)

        // Sample a subset for efficiency (avoid sorting N*N values)
        let sampleSize = min(count, 10000)
        var samples = [Float](repeating: 0, count: sampleSize)
        let stride = max(1, count / sampleSize)
        for i in 0..<sampleSize {
            samples[i] = ptr[min(i * stride, count - 1)]
        }

        samples.sort()
        let median = samples[sampleSize / 2]
        return max(median * scale, 1e-6)  // Clamp to avoid zero epsilon
    }

    // MARK: - Sinkhorn Iterations

    /// Run log-domain Sinkhorn iterations on GPU.
    /// Encodes all iterations into a single command buffer for minimal CPU-GPU overhead.
    /// Returns dual potentials (f, g).
    public func runSinkhorn(
        costBuffer: MTLBuffer,
        N: Int,
        epsilon: Float,
        iterations: Int
    ) -> (f: MTLBuffer, g: MTLBuffer)? {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "runSinkhorn", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "runSinkhorn", signpostID: signpostID) }

        let vecSize = N * MemoryLayout<Float>.stride

        // Initialize dual potentials to zero
        guard let fBuffer = device.makeBuffer(length: vecSize, options: .storageModeShared),
              let gBuffer = device.makeBuffer(length: vecSize, options: .storageModeShared) else {
            return nil
        }
        fBuffer.label = "DualPotential_f"
        gBuffer.label = "DualPotential_g"
        memset(fBuffer.contents(), 0, vecSize)
        memset(gBuffer.contents(), 0, vecSize)

        var eps = epsilon
        guard let epsBuffer = device.makeBuffer(bytes: &eps, length: MemoryLayout<Float>.stride, options: .storageModeShared) else {
            return nil
        }
        epsBuffer.label = "Epsilon"

        var n = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &n, length: MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            return nil
        }

        // Encode all iterations into a single command buffer
        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return nil }
        commandBuffer.label = "SinkhornIterations"

        let threadgroupWidth = min(N, sinkhornUpdateFPipeline.maxTotalThreadsPerThreadgroup)

        for _ in 0..<iterations {
            // Update f
            guard let encoderF = commandBuffer.makeComputeCommandEncoder() else { return nil }
            encoderF.setComputePipelineState(sinkhornUpdateFPipeline)
            encoderF.setBuffer(costBuffer, offset: 0, index: 0)
            encoderF.setBuffer(fBuffer, offset: 0, index: 1)
            encoderF.setBuffer(gBuffer, offset: 0, index: 2)
            encoderF.setBuffer(epsBuffer, offset: 0, index: 3)
            encoderF.setBuffer(nBuffer, offset: 0, index: 4)
            encoderF.dispatchThreads(
                MTLSize(width: N, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
            )
            encoderF.endEncoding()

            // Update g
            guard let encoderG = commandBuffer.makeComputeCommandEncoder() else { return nil }
            encoderG.setComputePipelineState(sinkhornUpdateGPipeline)
            encoderG.setBuffer(costBuffer, offset: 0, index: 0)
            encoderG.setBuffer(fBuffer, offset: 0, index: 1)
            encoderG.setBuffer(gBuffer, offset: 0, index: 2)
            encoderG.setBuffer(epsBuffer, offset: 0, index: 3)
            encoderG.setBuffer(nBuffer, offset: 0, index: 4)
            encoderG.dispatchThreads(
                MTLSize(width: N, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
            )
            encoderG.endEncoding()
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return (fBuffer, gBuffer)
    }

    // MARK: - Transport Map

    /// Compute the barycentric transport map (displacement vectors) on GPU.
    public func computeTransportMap(
        sourceBuffer: MTLBuffer,
        targetBuffer: MTLBuffer,
        costBuffer: MTLBuffer,
        f: MTLBuffer,
        g: MTLBuffer,
        epsilon: Float,
        N: Int
    ) -> MTLBuffer? {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "computeTransportMap", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "computeTransportMap", signpostID: signpostID) }

        let dispSize = N * MemoryLayout<SIMD2<Float>>.stride
        guard let dispBuffer = device.makeBuffer(length: dispSize, options: .storageModeShared) else {
            return nil
        }
        dispBuffer.label = "Displacement"

        var eps = epsilon
        guard let epsBuffer = device.makeBuffer(bytes: &eps, length: MemoryLayout<Float>.stride, options: .storageModeShared) else {
            return nil
        }

        var n = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &n, length: MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            return nil
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }

        encoder.setComputePipelineState(transportMapPipeline)
        encoder.setBuffer(sourceBuffer, offset: 0, index: 0)
        encoder.setBuffer(targetBuffer, offset: 0, index: 1)
        encoder.setBuffer(costBuffer, offset: 0, index: 2)
        encoder.setBuffer(f, offset: 0, index: 3)
        encoder.setBuffer(g, offset: 0, index: 4)
        encoder.setBuffer(epsBuffer, offset: 0, index: 5)
        encoder.setBuffer(dispBuffer, offset: 0, index: 6)
        encoder.setBuffer(nBuffer, offset: 0, index: 7)

        let threadgroupWidth = min(N, transportMapPipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: N, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
        )
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return dispBuffer
    }

    // MARK: - Contour Interpolation

    /// Interpolate contour points on GPU: interpolated[i] = source[i] + t * displacement[i]
    public func interpolateContour(
        sourceBuffer: MTLBuffer,
        displacementBuffer: MTLBuffer,
        t: Float,
        N: Int
    ) -> MTLBuffer? {
        let signpostID = OSSignpostID(log: signpostLog)
        os_signpost(.begin, log: signpostLog, name: "interpolateContour", signpostID: signpostID)
        defer { os_signpost(.end, log: signpostLog, name: "interpolateContour", signpostID: signpostID) }

        let outSize = N * MemoryLayout<SIMD2<Float>>.stride
        guard let outBuffer = device.makeBuffer(length: outSize, options: .storageModeShared) else {
            return nil
        }
        outBuffer.label = "InterpolatedContour"

        var tVal = t
        guard let tBuffer = device.makeBuffer(bytes: &tVal, length: MemoryLayout<Float>.stride, options: .storageModeShared) else {
            return nil
        }

        var n = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &n, length: MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            return nil
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }

        encoder.setComputePipelineState(interpolateContourPipeline)
        encoder.setBuffer(sourceBuffer, offset: 0, index: 0)
        encoder.setBuffer(displacementBuffer, offset: 0, index: 1)
        encoder.setBuffer(outBuffer, offset: 0, index: 2)
        encoder.setBuffer(tBuffer, offset: 0, index: 3)
        encoder.setBuffer(nBuffer, offset: 0, index: 4)

        let threadgroupWidth = min(N, interpolateContourPipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: N, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
        )
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return outBuffer
    }
}
