import XCTest
import Metal
import simd
@testable import SinkhornMaskInterpolation

final class PerformanceTests: XCTestCase {

    var device: MTLDevice!
    var commandQueue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        device = dev
        commandQueue = device.makeCommandQueue()!
    }

    // MARK: - Benchmark: Full pipeline at N=512

    func testFullPipelinePerformance512() throws {
        let pipeline = try MaskInterpolationPipeline(
            device: device,
            config: InterpolationConfig(contourPointBudget: 512, sinkhornIterations: 50)
        )

        let width = 256
        let height = 256
        let sourceMask = makeCircleMask(width: width, height: height, cx: 80, cy: 128, radius: 40)
        let targetMask = makeCircleMask(width: width, height: height, cx: 176, cy: 128, radius: 45)

        // Warmup
        pipeline.computeTransportPlan(from: sourceMask, to: targetMask)
        _ = pipeline.interpolateMask(at: 0.5, width: width, height: height)

        // Benchmark computeTransportPlan
        measure {
            pipeline.computeTransportPlan(from: sourceMask, to: targetMask)
        }
    }

    func testInterpolateMaskPerformance512() throws {
        let pipeline = try MaskInterpolationPipeline(
            device: device,
            config: InterpolationConfig(contourPointBudget: 512, sinkhornIterations: 50)
        )

        let width = 256
        let height = 256
        let sourceMask = makeCircleMask(width: width, height: height, cx: 80, cy: 128, radius: 40)
        let targetMask = makeCircleMask(width: width, height: height, cx: 176, cy: 128, radius: 45)

        pipeline.computeTransportPlan(from: sourceMask, to: targetMask)

        // Benchmark interpolateMask (the cheap step)
        measure {
            for t in stride(from: Float(0.1), through: 0.9, by: 0.1) {
                _ = pipeline.interpolateMask(at: t, width: width, height: height)
            }
        }
    }

    // MARK: - Benchmark: Sinkhorn iterations at N=256

    func testSinkhornPerformance256() throws {
        let solver = try SinkhornSolver(device: device, commandQueue: commandQueue)
        let N = 256

        let source = makeCirclePoints(center: SIMD2<Float>(100, 100), radius: 40, count: N)
        let target = makeCirclePoints(center: SIMD2<Float>(120, 110), radius: 45, count: N)

        guard let srcBuf = makeBuffer(device: device, array: source),
              let tgtBuf = makeBuffer(device: device, array: target) else {
            XCTFail("Buffer creation failed")
            return
        }

        guard let costBuf = solver.computeCostMatrix(sourceBuffer: srcBuf, targetBuffer: tgtBuf, N: N) else {
            XCTFail("Cost matrix failed")
            return
        }

        let epsilon = solver.computeEpsilon(strategy: .medianHeuristic(scale: 0.05), costBuffer: costBuf, N: N)

        measure {
            _ = solver.runSinkhorn(costBuffer: costBuf, N: N, epsilon: epsilon, iterations: 50)
        }
    }

    // MARK: - Benchmark: Cost matrix at N=512

    func testCostMatrixPerformance512() throws {
        let solver = try SinkhornSolver(device: device, commandQueue: commandQueue)
        let N = 512

        let source = makeCirclePoints(center: SIMD2<Float>(100, 100), radius: 40, count: N)
        let target = makeCirclePoints(center: SIMD2<Float>(120, 110), radius: 45, count: N)

        guard let srcBuf = makeBuffer(device: device, array: source),
              let tgtBuf = makeBuffer(device: device, array: target) else {
            XCTFail("Buffer creation failed")
            return
        }

        measure {
            _ = solver.computeCostMatrix(sourceBuffer: srcBuf, targetBuffer: tgtBuf, N: N)
        }
    }

    // MARK: - Helpers

    private func makeCircleMask(width: Int, height: Int, cx: Int, cy: Int, radius: Float) -> [[Bool]] {
        var mask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        let r2 = radius * radius
        for y in 0..<height {
            for x in 0..<width {
                let dx = Float(x - cx)
                let dy = Float(y - cy)
                if dx * dx + dy * dy <= r2 { mask[y][x] = true }
            }
        }
        return mask
    }

    private func makeCirclePoints(center: SIMD2<Float>, radius: Float, count: Int) -> [SIMD2<Float>] {
        (0..<count).map { i in
            let angle = Float(i) / Float(count) * 2 * .pi
            return center + SIMD2<Float>(cos(angle), sin(angle)) * radius
        }
    }
}
