import XCTest
import Metal
import simd
@testable import SinkhornMaskInterpolation

final class InterpolationQualityTests: XCTestCase {

    var device: MTLDevice!
    var pipeline: MaskInterpolationPipeline!

    override func setUpWithError() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        device = dev
        pipeline = try MaskInterpolationPipeline(
            device: device,
            config: InterpolationConfig(contourPointBudget: 128, sinkhornIterations: 50)
        )
    }

    // MARK: - Test: Circle interpolation (rigid object)

    /// Interpolating between two circles at different positions should produce
    /// a circle at the intermediate position.
    func testCircleTranslation() throws {
        let width = 100
        let height = 100
        let radius: Float = 15

        // Source: circle at (30, 50), Target: circle at (70, 50)
        let sourceMask = makeCircleMask(width: width, height: height, cx: 30, cy: 50, radius: radius)
        let targetMask = makeCircleMask(width: width, height: height, cx: 70, cy: 50, radius: radius)

        // Ground truth at t=0.5: circle at (50, 50)
        let expectedMask = makeCircleMask(width: width, height: height, cx: 50, cy: 50, radius: radius)

        pipeline.computeTransportPlan(from: sourceMask, to: targetMask)

        guard let interpolatedTexture = pipeline.interpolateMask(at: 0.5, width: width, height: height) else {
            XCTFail("Interpolation returned nil")
            return
        }

        let interpolated = readMaskTexture(interpolatedTexture)
        let iou = computeIoU(mask1: interpolated, mask2: expectedMask)

        XCTAssertGreaterThan(iou, 0.6,
            "IoU of interpolated circle vs expected: \(iou), should be > 0.6 for rigid translation")
    }

    // MARK: - Test: t=0 returns source, t=1 returns target

    func testBoundaryTimesteps() throws {
        let width = 80
        let height = 80

        let sourceMask = makeCircleMask(width: width, height: height, cx: 25, cy: 40, radius: 12)
        let targetMask = makeCircleMask(width: width, height: height, cx: 55, cy: 40, radius: 12)

        pipeline.computeTransportPlan(from: sourceMask, to: targetMask)

        // t=0 should be close to source
        if let t0Texture = pipeline.interpolateMask(at: 0.0, width: width, height: height) {
            let t0Mask = readMaskTexture(t0Texture)
            let iou0 = computeIoU(mask1: t0Mask, mask2: sourceMask)
            XCTAssertGreaterThan(iou0, 0.6, "t=0 should be close to source mask, IoU: \(iou0)")
        }

        // t=1 should be close to target
        if let t1Texture = pipeline.interpolateMask(at: 1.0, width: width, height: height) {
            let t1Mask = readMaskTexture(t1Texture)
            let iou1 = computeIoU(mask1: t1Mask, mask2: targetMask)
            XCTAssertGreaterThan(iou1, 0.6, "t=1 should be close to target mask, IoU: \(iou1)")
        }
    }

    // MARK: - Test: Empty mask handling

    func testEmptySourceMask() throws {
        let width = 50
        let height = 50

        let emptyMask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        let targetMask = makeCircleMask(width: width, height: height, cx: 25, cy: 25, radius: 10)

        pipeline.computeTransportPlan(from: emptyMask, to: targetMask)

        // Should not crash, should return some texture
        let result = pipeline.interpolateMask(at: 0.5, width: width, height: height)
        XCTAssertNotNil(result, "Should handle empty source mask without crashing")
    }

    func testBothEmptyMasks() throws {
        let width = 50
        let height = 50

        let empty = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)

        pipeline.computeTransportPlan(from: empty, to: empty)

        let result = pipeline.interpolateMask(at: 0.5, width: width, height: height)
        // Should return an empty mask
        if let tex = result {
            let mask = readMaskTexture(tex)
            let foregroundCount = mask.flatMap { $0 }.filter { $0 }.count
            XCTAssertEqual(foregroundCount, 0, "Both-empty interpolation should be empty")
        }
    }

    // MARK: - Test: Contour extraction

    func testContourExtraction() throws {
        let width = 60
        let height = 60
        let mask = makeCircleMask(width: width, height: height, cx: 30, cy: 30, radius: 15)

        let extractor = ContourExtractor()
        let result = extractor.extractContour(from: mask, width: width, height: height, pointBudget: 64)

        XCTAssertEqual(result.points.count, 64, "Should extract exactly 64 points")
        XCTAssertEqual(result.componentCount, 1, "Circle should be one component")

        // All points should be roughly on the circle boundary
        let center = SIMD2<Float>(30, 30)
        for point in result.points {
            let dist = simd_distance(point, center)
            XCTAssertEqual(dist, 15.0, accuracy: 3.0,
                "Contour point at \(point) should be ~15 units from center, got \(dist)")
        }
    }

    // MARK: - Test: Multi-component contour

    func testMultiComponentContour() throws {
        let width = 100
        let height = 50

        // Two circles, far apart
        var mask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        fillCircle(mask: &mask, cx: 20, cy: 25, radius: 10)
        fillCircle(mask: &mask, cx: 75, cy: 25, radius: 10)

        let extractor = ContourExtractor()
        let result = extractor.extractContour(from: mask, width: width, height: height, pointBudget: 64)

        XCTAssertEqual(result.componentCount, 2, "Should find 2 components")
        XCTAssertEqual(result.points.count, 64, "Should extract exactly 64 points total")
        XCTAssertEqual(result.pointsPerComponent.reduce(0, +), 64)
    }

    // MARK: - Helpers

    private func makeCircleMask(width: Int, height: Int, cx: Int, cy: Int, radius: Float) -> [[Bool]] {
        var mask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        fillCircle(mask: &mask, cx: cx, cy: cy, radius: radius)
        return mask
    }

    private func fillCircle(mask: inout [[Bool]], cx: Int, cy: Int, radius: Float) {
        let height = mask.count
        let width = mask[0].count
        let r2 = radius * radius
        for y in 0..<height {
            for x in 0..<width {
                let dx = Float(x - cx)
                let dy = Float(y - cy)
                if dx * dx + dy * dy <= r2 {
                    mask[y][x] = true
                }
            }
        }
    }

    private func computeIoU(mask1: [[Bool]], mask2: [[Bool]]) -> Float {
        var intersection = 0
        var union = 0
        let height = min(mask1.count, mask2.count)
        for y in 0..<height {
            let width = min(mask1[y].count, mask2[y].count)
            for x in 0..<width {
                let a = mask1[y][x]
                let b = mask2[y][x]
                if a || b { union += 1 }
                if a && b { intersection += 1 }
            }
        }
        return union > 0 ? Float(intersection) / Float(union) : 1.0
    }
}
