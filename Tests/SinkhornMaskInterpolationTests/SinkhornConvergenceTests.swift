import XCTest
import Metal
import simd
@testable import SinkhornMaskInterpolation

final class SinkhornConvergenceTests: XCTestCase {

    var device: MTLDevice!
    var commandQueue: MTLCommandQueue!
    var solver: SinkhornSolver!

    override func setUpWithError() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        device = dev
        commandQueue = device.makeCommandQueue()!
        solver = try SinkhornSolver(device: device, commandQueue: commandQueue)
    }

    // MARK: - Test: Marginal constraint satisfaction

    /// Verify that after Sinkhorn iterations, the transport plan approximately
    /// satisfies the marginal constraints: π·1 ≈ a and π^T·1 ≈ b.
    func testMarginalConstraints() throws {
        let N = 64

        // Create two sets of points: a circle and a slightly shifted circle
        let sourcePoints = makeCirclePoints(center: SIMD2<Float>(50, 50), radius: 20, count: N)
        let targetPoints = makeCirclePoints(center: SIMD2<Float>(55, 55), radius: 22, count: N)

        guard let sourceBuffer = makeBuffer(device: device, array: sourcePoints, label: "Source"),
              let targetBuffer = makeBuffer(device: device, array: targetPoints, label: "Target") else {
            XCTFail("Failed to create buffers")
            return
        }

        // Compute cost matrix
        guard let costBuffer = solver.computeCostMatrix(sourceBuffer: sourceBuffer, targetBuffer: targetBuffer, N: N) else {
            XCTFail("Failed to compute cost matrix")
            return
        }

        // Compute epsilon
        let epsilon = solver.computeEpsilon(strategy: .medianHeuristic(scale: 0.05), costBuffer: costBuffer, N: N)
        XCTAssertGreaterThan(epsilon, 0, "Epsilon should be positive")

        // Run Sinkhorn
        guard let (fBuf, gBuf) = solver.runSinkhorn(costBuffer: costBuffer, N: N, epsilon: epsilon, iterations: 100) else {
            XCTFail("Sinkhorn failed")
            return
        }

        // Reconstruct transport plan and check marginals
        let costPtr = costBuffer.contents().bindMemory(to: Float.self, capacity: N * N)
        let fPtr = fBuf.contents().bindMemory(to: Float.self, capacity: N)
        let gPtr = gBuf.contents().bindMemory(to: Float.self, capacity: N)

        // Compute π[i,j] = exp((f[i] + g[j] - C[i,j]) / ε)
        var rowSums = [Float](repeating: 0, count: N)
        var colSums = [Float](repeating: 0, count: N)

        for i in 0..<N {
            for j in 0..<N {
                let logPi = (fPtr[i] + gPtr[j] - costPtr[i * N + j]) / epsilon
                let pi = exp(logPi)
                rowSums[i] += pi
                colSums[j] += pi
            }
        }

        // Target marginal is 1/N for both
        let target: Float = 1.0 / Float(N)
        var rowError: Float = 0
        var colError: Float = 0
        for i in 0..<N {
            rowError += abs(rowSums[i] - target)
            colError += abs(colSums[i] - target)
        }

        // L1 error on marginals should be small
        XCTAssertLessThan(rowError, 0.01, "Row marginal constraint violation too large: \(rowError)")
        XCTAssertLessThan(colError, 0.01, "Column marginal constraint violation too large: \(colError)")
    }

    // MARK: - Test: Known radial transport

    /// For two concentric circles, the optimal transport should be approximately
    /// radial scaling (each point maps to the corresponding point on the target circle).
    func testRadialTransport() throws {
        let N = 64
        let center = SIMD2<Float>(50, 50)

        // Source: circle of radius 15, Target: circle of radius 25 (same center, same ordering)
        let sourcePoints = makeCirclePoints(center: center, radius: 15, count: N)
        let targetPoints = makeCirclePoints(center: center, radius: 25, count: N)

        guard let sourceBuffer = makeBuffer(device: device, array: sourcePoints, label: "Source"),
              let targetBuffer = makeBuffer(device: device, array: targetPoints, label: "Target") else {
            XCTFail("Failed to create buffers")
            return
        }

        guard let costBuffer = solver.computeCostMatrix(sourceBuffer: sourceBuffer, targetBuffer: targetBuffer, N: N) else {
            XCTFail("Failed to compute cost matrix")
            return
        }

        let epsilon = solver.computeEpsilon(strategy: .medianHeuristic(scale: 0.05), costBuffer: costBuffer, N: N)

        guard let (f, g) = solver.runSinkhorn(costBuffer: costBuffer, N: N, epsilon: epsilon, iterations: 50) else {
            XCTFail("Sinkhorn failed")
            return
        }

        guard let dispBuffer = solver.computeTransportMap(
            sourceBuffer: sourceBuffer, targetBuffer: targetBuffer,
            costBuffer: costBuffer, f: f, g: g,
            epsilon: epsilon, N: N
        ) else {
            XCTFail("Transport map failed")
            return
        }

        // Check that displacement is approximately radial
        let dispPtr = dispBuffer.contents().bindMemory(to: SIMD2<Float>.self, capacity: N)

        for i in 0..<N {
            let src = sourcePoints[i]
            let disp = dispPtr[i]
            let transported = src + disp

            // The transported point should be approximately on the target circle
            let distFromCenter = simd_distance(transported, center)
            XCTAssertEqual(distFromCenter, 25.0, accuracy: 3.0,
                "Transported point \(i) distance from center: \(distFromCenter), expected ~25.0")
        }
    }

    // MARK: - Test: Cost matrix correctness

    func testCostMatrixValues() throws {
        let N = 4
        let source: [SIMD2<Float>] = [
            SIMD2<Float>(0, 0),
            SIMD2<Float>(1, 0),
            SIMD2<Float>(0, 1),
            SIMD2<Float>(1, 1)
        ]
        let target = source  // Same points → cost should be 0 on diagonal

        guard let srcBuf = makeBuffer(device: device, array: source, label: "S"),
              let tgtBuf = makeBuffer(device: device, array: target, label: "T") else {
            XCTFail("Buffer creation failed")
            return
        }

        guard let costBuf = solver.computeCostMatrix(sourceBuffer: srcBuf, targetBuffer: tgtBuf, N: N) else {
            XCTFail("Cost matrix failed")
            return
        }

        let costPtr = costBuf.contents().bindMemory(to: Float.self, capacity: N * N)

        // Diagonal should be 0
        for i in 0..<N {
            XCTAssertEqual(costPtr[i * N + i], 0.0, accuracy: 1e-6, "Diagonal cost[\(i)][\(i)] should be 0")
        }

        // C[0,3] = ||(0,0) - (1,1)||^2 = 2.0
        XCTAssertEqual(costPtr[0 * N + 3], 2.0, accuracy: 1e-5)
        // C[1,2] = ||(1,0) - (0,1)||^2 = 2.0
        XCTAssertEqual(costPtr[1 * N + 2], 2.0, accuracy: 1e-5)
    }

    // MARK: - Helpers

    private func makeCirclePoints(center: SIMD2<Float>, radius: Float, count: Int) -> [SIMD2<Float>] {
        (0..<count).map { i in
            let angle = Float(i) / Float(count) * 2 * .pi
            return center + SIMD2<Float>(cos(angle), sin(angle)) * radius
        }
    }
}
