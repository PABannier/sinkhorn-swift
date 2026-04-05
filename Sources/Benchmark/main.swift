import Foundation
import Metal
import CoreGraphics
import ImageIO
import SinkhornMaskInterpolation

// MARK: - Configuration

let groundTruthBase = NSString(string: "~/Documents/edgetam-swift/benchmark/ground_truth").expandingTildeInPath
let outputDir = NSString(string: "~/Documents/sinkhorn-swift/benchmark_results").expandingTildeInPath
let examples = ["breakdancer", "cups", "dog", "juggle", "skateboarder"]
let kValues = Array(1...10)
let contourBudget = 512
let sinkhornIterations = 50

// MARK: - Mask I/O

func loadMask(path: String) -> [[Bool]]? {
    guard let url = CFURLCreateWithFileSystemPath(nil, path as CFString, .cfurlposixPathStyle, false),
          let source = CGImageSourceCreateWithURL(url, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        return nil
    }

    let width = cgImage.width
    let height = cgImage.height

    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width,
        space: CGColorSpaceCreateDeviceGray(),
        bitmapInfo: CGImageAlphaInfo.none.rawValue
    ) else { return nil }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    guard let data = context.data else { return nil }
    let ptr = data.bindMemory(to: UInt8.self, capacity: width * height)

    var mask = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
    for y in 0..<height {
        for x in 0..<width {
            mask[y][x] = ptr[y * width + x] > 127
        }
    }
    return mask
}

/// Count how many frames exist for an example
func countFrames(example: String) -> Int {
    let dir = "\(groundTruthBase)/\(example)"
    var count = 0
    while FileManager.default.fileExists(atPath: "\(dir)/frame_\(count + 1)_mask.png") {
        count += 1
    }
    return count
}

// MARK: - Metrics

func computeIoU(pred: [[Bool]], gt: [[Bool]]) -> Float {
    var intersection = 0
    var union = 0
    let height = min(pred.count, gt.count)
    for y in 0..<height {
        let width = min(pred[y].count, gt[y].count)
        for x in 0..<width {
            let a = pred[y][x]
            let b = gt[y][x]
            if a || b { union += 1 }
            if a && b { intersection += 1 }
        }
    }
    return union > 0 ? Float(intersection) / Float(union) : 1.0
}

func computeDice(pred: [[Bool]], gt: [[Bool]]) -> Float {
    var intersection = 0
    var predCount = 0
    var gtCount = 0
    let height = min(pred.count, gt.count)
    for y in 0..<height {
        let width = min(pred[y].count, gt[y].count)
        for x in 0..<width {
            let a = pred[y][x]
            let b = gt[y][x]
            if a { predCount += 1 }
            if b { gtCount += 1 }
            if a && b { intersection += 1 }
        }
    }
    let denom = predCount + gtCount
    return denom > 0 ? Float(2 * intersection) / Float(denom) : 1.0
}

func percentile(_ sorted: [Float], _ p: Float) -> Float {
    guard !sorted.isEmpty else { return 0 }
    let idx = p / 100.0 * Float(sorted.count - 1)
    let lo = Int(idx)
    let hi = min(lo + 1, sorted.count - 1)
    let frac = idx - Float(lo)
    return sorted[lo] * (1 - frac) + sorted[hi] * frac
}

// MARK: - Benchmark

struct KResult: Codable {
    let k: Int
    let numSamples: Int
    let iouP01: Float
    let iouP05: Float
    let iouP50: Float
    let iouP95: Float
    let iouP99: Float
    let iouMean: Float
    let diceMean: Float
    let allIoU: [Float]
    let allDice: [Float]
}

struct ExampleResult: Codable {
    let example: String
    let totalFrames: Int
    let maskWidth: Int
    let maskHeight: Int
    let results: [KResult]
}

func readMaskFromTexture(_ texture: MTLTexture) -> [[Bool]] {
    let width = texture.width
    let height = texture.height
    var pixels = [UInt8](repeating: 0, count: width * height)
    texture.getBytes(
        &pixels,
        bytesPerRow: width,
        from: MTLRegion(origin: MTLOrigin(x: 0, y: 0, z: 0),
                        size: MTLSize(width: width, height: height, depth: 1)),
        mipmapLevel: 0
    )
    var result = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
    for y in 0..<height {
        for x in 0..<width {
            result[y][x] = pixels[y * width + x] > 127
        }
    }
    return result
}

func runBenchmark() {
    guard let device = MTLCreateSystemDefaultDevice() else {
        print("ERROR: No Metal device available")
        return
    }
    print("Using Metal device: \(device.name)")

    // Create output directory
    try? FileManager.default.createDirectory(atPath: outputDir, withIntermediateDirectories: true)

    var allResults: [ExampleResult] = []

    for example in examples {
        let totalFrames = countFrames(example: example)
        print("\n=== \(example) === (\(totalFrames) frames)")

        // Preload all masks
        print("  Loading masks...")
        var masks: [Int: [[Bool]]] = [:]
        var maskWidth = 0
        var maskHeight = 0
        for f in 1...totalFrames {
            let path = "\(groundTruthBase)/\(example)/frame_\(f)_mask.png"
            guard let mask = loadMask(path: path) else {
                print("  WARNING: Could not load \(path)")
                continue
            }
            masks[f] = mask
            if maskWidth == 0 {
                maskHeight = mask.count
                maskWidth = mask[0].count
            }
        }
        print("  Loaded \(masks.count) masks (\(maskWidth)x\(maskHeight))")

        var kResults: [KResult] = []

        for k in kValues {
            let stride = k + 1  // distance between keyframes

            // Create pipeline for this run
            let config = InterpolationConfig(
                contourPointBudget: contourBudget,
                sinkhornIterations: sinkhornIterations,
                epsilonStrategy: .medianHeuristic(scale: 0.05)
            )
            guard let pipeline = try? MaskInterpolationPipeline(device: device, config: config) else {
                print("  ERROR: Failed to create pipeline")
                continue
            }

            var allIoU: [Float] = []
            var allDice: [Float] = []
            var pairsProcessed = 0

            // Iterate over keyframe pairs
            var keyframeA = 1
            while keyframeA + stride <= totalFrames {
                let keyframeB = keyframeA + stride

                guard let maskA = masks[keyframeA], let maskB = masks[keyframeB] else {
                    keyframeA += stride
                    continue
                }

                // Compute OT plan between keyframe pair
                pipeline.computeTransportPlan(from: maskA, to: maskB)
                pairsProcessed += 1

                // Interpolate each skipped frame
                for skip in 1...k {
                    let frameIdx = keyframeA + skip
                    let t = Float(skip) / Float(stride)

                    guard let gtMask = masks[frameIdx] else { continue }

                    if let interpTexture = pipeline.interpolateMask(at: t, width: maskWidth, height: maskHeight) {
                        let predMask = readMaskFromTexture(interpTexture)
                        let iou = computeIoU(pred: predMask, gt: gtMask)
                        let dice = computeDice(pred: predMask, gt: gtMask)
                        allIoU.append(iou)
                        allDice.append(dice)
                    } else {
                        // Interpolation failed — record 0
                        allIoU.append(0)
                        allDice.append(0)
                    }
                }

                keyframeA += stride
            }

            let sortedIoU = allIoU.sorted()
            let meanIoU = allIoU.isEmpty ? 0 : allIoU.reduce(0, +) / Float(allIoU.count)
            let meanDice = allDice.isEmpty ? 0 : allDice.reduce(0, +) / Float(allDice.count)

            let result = KResult(
                k: k,
                numSamples: allIoU.count,
                iouP01: percentile(sortedIoU, 1),
                iouP05: percentile(sortedIoU, 5),
                iouP50: percentile(sortedIoU, 50),
                iouP95: percentile(sortedIoU, 95),
                iouP99: percentile(sortedIoU, 99),
                iouMean: meanIoU,
                diceMean: meanDice,
                allIoU: allIoU,
                allDice: allDice
            )
            kResults.append(result)

            print("  K=\(String(format: "%2d", k))  samples=\(String(format: "%4d", allIoU.count))  "
                + "IoU p50=\(String(format: "%.3f", result.iouP50))  "
                + "mean=\(String(format: "%.3f", meanIoU))  "
                + "Dice=\(String(format: "%.3f", meanDice))  "
                + "pairs=\(pairsProcessed)")
        }

        let exResult = ExampleResult(
            example: example,
            totalFrames: totalFrames,
            maskWidth: maskWidth,
            maskHeight: maskHeight,
            results: kResults
        )
        allResults.append(exResult)

        // Save per-example JSON
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(exResult) {
            let jsonPath = "\(outputDir)/\(example).json"
            try? data.write(to: URL(fileURLWithPath: jsonPath))
            print("  Saved: \(jsonPath)")
        }
    }

    // Save combined JSON
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(allResults) {
        let jsonPath = "\(outputDir)/all_results.json"
        try? data.write(to: URL(fileURLWithPath: jsonPath))
        print("\nSaved combined results: \(jsonPath)")
    }

    print("\nBenchmark complete!")
}

runBenchmark()
