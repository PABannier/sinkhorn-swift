import Metal
import simd

// MARK: - Core Types

/// A 2D contour point (matches Metal float2)
public typealias ContourPoint = SIMD2<Float>

/// Result of contour extraction from a binary mask
public struct ContourExtractionResult {
    /// Ordered contour points, evenly spaced by arc length
    public let points: [ContourPoint]
    /// Component ID for each point (for multi-component masks)
    public let componentIDs: [UInt32]
    /// Number of connected components found
    public let componentCount: Int
    /// Number of points allocated to each component
    public let pointsPerComponent: [Int]
}

/// Strategy for computing the Sinkhorn regularization parameter epsilon
public enum EpsilonStrategy {
    /// Use median of cost matrix times a scale factor
    case medianHeuristic(scale: Float)
    /// Use a fixed epsilon value
    case fixed(Float)
}

/// Configuration for the interpolation pipeline
public struct InterpolationConfig {
    /// Number of contour points to extract (budget)
    public var contourPointBudget: Int
    /// Number of Sinkhorn iterations
    public var sinkhornIterations: Int
    /// Strategy for computing epsilon
    public var epsilonStrategy: EpsilonStrategy
    /// Area ratio threshold beyond which we fall back to alpha blending
    public var areaRatioThreshold: Float

    public init(
        contourPointBudget: Int = 512,
        sinkhornIterations: Int = 50,
        epsilonStrategy: EpsilonStrategy = .medianHeuristic(scale: 0.05),
        areaRatioThreshold: Float = 3.0
    ) {
        self.contourPointBudget = contourPointBudget
        self.sinkhornIterations = sinkhornIterations
        self.epsilonStrategy = epsilonStrategy
        self.areaRatioThreshold = areaRatioThreshold
    }
}

/// Represents a single connected component's contour
struct ComponentContour {
    /// Raw boundary points from marching squares (ordered)
    var points: [ContourPoint]
    /// Perimeter (arc length)
    var perimeter: Float
}
