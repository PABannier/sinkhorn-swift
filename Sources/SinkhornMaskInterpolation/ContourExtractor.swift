import Metal
import simd

/// Extracts contour points from binary mask textures using marching squares,
/// then resamples to a fixed point budget using uniform arc-length resampling.
public class ContourExtractor {

    /// Extract contour points from a binary mask texture.
    ///
    /// - Parameters:
    ///   - mask: Binary mask as MTLTexture (R8Unorm, >127 = foreground)
    ///   - pointBudget: Total number of contour points to extract
    /// - Returns: Contour extraction result with points and component IDs
    public func extractContour(from mask: MTLTexture, pointBudget: Int) -> ContourExtractionResult {
        // Read mask data to CPU
        let width = mask.width
        let height = mask.height
        let boolMask = readMaskTexture(mask)

        return extractContour(from: boolMask, width: width, height: height, pointBudget: pointBudget)
    }

    /// Extract contour points from a boolean mask array.
    public func extractContour(from mask: [[Bool]], width: Int, height: Int, pointBudget: Int) -> ContourExtractionResult {
        // Step 1: Find connected components
        let components = findConnectedComponents(mask: mask, width: width, height: height)

        if components.isEmpty {
            return ContourExtractionResult(
                points: [],
                componentIDs: [],
                componentCount: 0,
                pointsPerComponent: []
            )
        }

        // Step 2: Extract contour for each component using marching squares
        var componentContours: [ComponentContour] = []
        for component in components {
            let contour = extractComponentContour(component: component, width: width, height: height)
            if contour.perimeter > 0 && contour.points.count >= 3 {
                componentContours.append(contour)
            }
        }

        if componentContours.isEmpty {
            return ContourExtractionResult(
                points: [],
                componentIDs: [],
                componentCount: 0,
                pointsPerComponent: []
            )
        }

        // Step 3: Allocate point budget proportionally to perimeter
        let totalPerimeter = componentContours.reduce(0.0) { $0 + $1.perimeter }
        var pointsPerComponent: [Int] = componentContours.map { contour in
            max(3, Int(round(Float(pointBudget) * contour.perimeter / totalPerimeter)))
        }

        // Adjust to match exact budget
        let totalAllocated = pointsPerComponent.reduce(0, +)
        if totalAllocated != pointBudget {
            let diff = pointBudget - totalAllocated
            // Add/remove from largest component
            if let maxIdx = pointsPerComponent.indices.max(by: { pointsPerComponent[$0] < pointsPerComponent[$1] }) {
                pointsPerComponent[maxIdx] += diff
            }
        }

        // Step 4: Resample each component to its allocated budget
        var allPoints: [ContourPoint] = []
        var allComponentIDs: [UInt32] = []

        for (idx, contour) in componentContours.enumerated() {
            let resampled = resampleContour(
                points: contour.points,
                targetCount: pointsPerComponent[idx]
            )
            allPoints.append(contentsOf: resampled)
            allComponentIDs.append(contentsOf: [UInt32](repeating: UInt32(idx), count: resampled.count))
        }

        return ContourExtractionResult(
            points: allPoints,
            componentIDs: allComponentIDs,
            componentCount: componentContours.count,
            pointsPerComponent: pointsPerComponent
        )
    }

    // MARK: - Connected Components (BFS)

    private func findConnectedComponents(mask: [[Bool]], width: Int, height: Int) -> [[[Bool]]] {
        var visited = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        var components: [[[Bool]]] = []

        for y in 0..<height {
            for x in 0..<width {
                if mask[y][x] && !visited[y][x] {
                    // BFS to find connected component
                    var componentMask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
                    var queue: [(Int, Int)] = [(x, y)]
                    visited[y][x] = true
                    componentMask[y][x] = true

                    while !queue.isEmpty {
                        let (cx, cy) = queue.removeFirst()
                        let neighbors = [(cx-1, cy), (cx+1, cy), (cx, cy-1), (cx, cy+1)]
                        for (nx, ny) in neighbors {
                            if nx >= 0 && nx < width && ny >= 0 && ny < height
                                && mask[ny][nx] && !visited[ny][nx] {
                                visited[ny][nx] = true
                                componentMask[ny][nx] = true
                                queue.append((nx, ny))
                            }
                        }
                    }

                    components.append(componentMask)
                }
            }
        }

        return components
    }

    // MARK: - Marching Squares Contour Extraction

    private func extractComponentContour(component: [[Bool]], width: Int, height: Int) -> ComponentContour {
        // Find boundary pixels: foreground pixels adjacent to background or border
        var boundaryPoints: [ContourPoint] = []

        for y in 0..<height {
            for x in 0..<width {
                guard component[y][x] else { continue }

                let isBoundary = x == 0 || x == width - 1 || y == 0 || y == height - 1
                    || !component[y-1][x] || !component[y+1][x]
                    || !component[y][x-1] || !component[y][x+1]

                if isBoundary {
                    boundaryPoints.append(ContourPoint(Float(x), Float(y)))
                }
            }
        }

        guard boundaryPoints.count >= 3 else {
            return ComponentContour(points: boundaryPoints, perimeter: 0)
        }

        // Order boundary points by tracing the contour
        let ordered = orderBoundaryPoints(boundaryPoints, component: component, width: width, height: height)

        // Compute perimeter
        var perimeter: Float = 0
        for i in 0..<ordered.count {
            let next = (i + 1) % ordered.count
            perimeter += simd_distance(ordered[i], ordered[next])
        }

        return ComponentContour(points: ordered, perimeter: perimeter)
    }

    /// Order boundary points by following the contour.
    /// Uses a nearest-neighbor walk starting from the topmost-leftmost boundary point.
    private func orderBoundaryPoints(_ points: [ContourPoint], component: [[Bool]], width: Int, height: Int) -> [ContourPoint] {
        guard points.count >= 3 else { return points }

        // Build a set for O(1) lookup
        var remaining = Set<Int>()
        for i in 0..<points.count {
            remaining.insert(i)
        }

        // Start from topmost-leftmost point
        let startIdx = points.indices.min { a, b in
            if points[a].y != points[b].y { return points[a].y < points[b].y }
            return points[a].x < points[b].x
        }!

        var ordered: [ContourPoint] = []
        var currentIdx = startIdx
        remaining.remove(currentIdx)
        ordered.append(points[currentIdx])

        // Nearest-neighbor traversal
        while !remaining.isEmpty {
            let current = points[currentIdx]
            var bestIdx = -1
            var bestDist: Float = .infinity

            for idx in remaining {
                let dist = simd_distance_squared(current, points[idx])
                if dist < bestDist {
                    bestDist = dist
                    bestIdx = idx
                }
            }

            // Stop if nearest point is too far (gap in contour = different arc)
            if bestDist > 8.0 { // sqrt(8) ≈ 2.83 pixel distance threshold
                break
            }

            remaining.remove(bestIdx)
            currentIdx = bestIdx
            ordered.append(points[bestIdx])
        }

        return ordered
    }

    // MARK: - Arc-Length Resampling

    /// Resample a closed contour to a target number of evenly-spaced points.
    private func resampleContour(points: [ContourPoint], targetCount: Int) -> [ContourPoint] {
        guard points.count >= 2 else { return points }
        guard targetCount >= 2 else { return Array(points.prefix(targetCount)) }

        // Compute cumulative arc lengths (closed contour)
        var cumLengths: [Float] = [0]
        for i in 1..<points.count {
            cumLengths.append(cumLengths.last! + simd_distance(points[i-1], points[i]))
        }
        // Close the loop
        let totalLength = cumLengths.last! + simd_distance(points.last!, points.first!)

        if totalLength < 1e-6 {
            return [ContourPoint](repeating: points[0], count: targetCount)
        }

        // Sample at uniform arc-length intervals
        var resampled: [ContourPoint] = []
        let step = totalLength / Float(targetCount)

        for k in 0..<targetCount {
            let targetLen = Float(k) * step

            // Find segment containing this arc length
            var segIdx = 0
            for i in 1..<cumLengths.count {
                if cumLengths[i] > targetLen {
                    segIdx = i - 1
                    break
                }
                segIdx = i
            }

            let segStart = cumLengths[segIdx]
            let nextIdx = (segIdx + 1) % points.count
            let segLen = (segIdx < cumLengths.count - 1)
                ? cumLengths[segIdx + 1] - segStart
                : totalLength - cumLengths.last!

            if segLen < 1e-8 {
                resampled.append(points[segIdx])
            } else {
                let frac = (targetLen - segStart) / segLen
                let interpolated = points[segIdx] + frac * (points[nextIdx] - points[segIdx])
                resampled.append(interpolated)
            }
        }

        return resampled
    }
}
