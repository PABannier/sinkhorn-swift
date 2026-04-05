import Foundation
import Metal
import CoreGraphics
import ImageIO
import MaskInterpolationBenchmark
import SinkhornMaskInterpolation

// MARK: - Configuration

let datasetBase = NSString(string: "~/Documents/edgetam-swift/benchmark/ground_truth").expandingTildeInPath
let outputBase = NSString(string: "~/Documents/sinkhorn-swift/benchmark_suite_results/masks").expandingTildeInPath
let stride = 4

// Examples selected from concordance analysis
let highExamples: [(String, Int)] = [
    ("cups", 289), ("cups", 9),
    ("dog", 89), ("dog", 161),
    ("breakdancer", 33), ("breakdancer", 113),
    ("skateboarder", 137), ("skateboarder", 53),
    ("juggle", 177), ("juggle", 101),
]

let lowExamples: [(String, Int)] = [
    ("juggle", 90), ("juggle", 14),
    ("breakdancer", 143), ("breakdancer", 239),
    ("skateboarder", 119), ("skateboarder", 35),
    ("cups", 251), ("cups", 67),
    ("dog", 117), ("dog", 283),
]

// MARK: - Helpers

func saveMaskTexture(_ texture: MTLTexture, to path: String) {
    let width = texture.width
    let height = texture.height
    var pixels = [UInt8](repeating: 0, count: width * height)
    texture.getBytes(&pixels, bytesPerRow: width,
                     from: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: width, height: height, depth: 1)),
                     mipmapLevel: 0)

    let colorSpace = CGColorSpaceCreateDeviceGray()
    let cfData = CFDataCreate(nil, pixels, pixels.count)!
    let provider = CGDataProvider(data: cfData)!
    guard let cgImage = CGImage(
        width: width, height: height,
        bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
        space: colorSpace,
        bitmapInfo: CGBitmapInfo(rawValue: 0),
        provider: provider, decode: nil,
        shouldInterpolate: false, intent: .defaultIntent
    ) else {
        print("    ERROR: Failed to create CGImage for \(path)")
        return
    }

    let url = URL(fileURLWithPath: path) as CFURL
    guard let dest = CGImageDestinationCreateWithURL(url, "public.png" as CFString, 1, nil) else {
        print("    ERROR: Failed to create destination for \(path)")
        return
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    CGImageDestinationFinalize(dest)
}

// MARK: - Main

func run() {
    setbuf(stdout, nil)

    guard let device = MTLCreateSystemDefaultDevice() else {
        print("ERROR: No Metal device"); return
    }
    guard let commandQueue = device.makeCommandQueue() else {
        print("ERROR: No command queue"); return
    }

    let library: MTLLibrary
    do {
        library = try loadBenchmarkMetalLibrary(device: device)
    } catch {
        print("ERROR: \(error)"); return
    }

    // Create all methods
    var methods: [MaskInterpolationMethod] = []
    methods.append(MaskHoldMethod(device: device))
    if let m = try? MaskBlendMethod(device: device, library: library) { methods.append(m) }
    if let m = try? BBoxInterpMethod(device: device, library: library) { methods.append(m) }
    for budget in [256, 512] {
        let config = InterpolationConfig(
            contourPointBudget: budget, sinkhornIterations: 50,
            epsilonStrategy: .medianHeuristic(scale: 0.05)
        )
        if let m = try? SinkhornOTMethod(device: device, config: config) { methods.append(m) }
    }
    for accuracy in [OpticalFlowWarpMethod.Accuracy.low, .medium, .high] {
        if let m = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: accuracy) { methods.append(m) }
    }
    if let m = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: .medium, bidirectional: true) { methods.append(m) }
    if let m = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: .medium, bidirectional: true, occlusionAware: true) { methods.append(m) }
    if let m = try? LucasKanadeMethod(device: device, library: library, commandQueue: commandQueue) { methods.append(m) }

    print("Methods: \(methods.map(\.name).joined(separator: ", "))")

    let loader = DAVISLoader(device: device, layout: .edgetam(basePath: datasetBase))
    let allExamples = [("high", highExamples), ("low", lowExamples)]

    for (group, examples) in allExamples {
        print("\n=== \(group.uppercased()) CONCORDANCE ===")

        // Group examples by sequence to avoid reloading
        var bySeq: [String: [Int]] = [:]
        for (seq, frame) in examples {
            bySeq[seq, default: []].append(frame)
        }

        for (seqName, frameIndices) in bySeq.sorted(by: { $0.key < $1.key }) {
            autoreleasepool {
                guard let seq = loader.loadSequence(name: seqName, loadFrames: true) else {
                    print("  WARNING: Could not load \(seqName)")
                    return
                }
                print("  \(seqName): \(seq.frameCount) frames loaded")

                for frameIdx in frameIndices {
                    let j = frameIdx % stride
                    guard j > 0 else {
                        print("    frame \(frameIdx): is a keyframe, skipping")
                        continue
                    }
                    let keyA = frameIdx - j
                    let keyB = keyA + stride
                    let t = Float(j) / Float(stride)

                    guard let maskA = seq.masks[keyA], let maskB = seq.masks[keyB] else {
                        print("    frame \(frameIdx): missing keyframe masks (keyA=\(keyA), keyB=\(keyB))")
                        continue
                    }
                    let frameA = seq.frames[keyA]
                    let frameB = seq.frames[keyB]

                    // Create output directory
                    let outDir = "\(outputBase)/\(group)/\(seqName)_\(frameIdx)"
                    try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

                    // Save ground truth mask
                    if let gt = seq.masks[frameIdx] {
                        saveMaskTexture(gt, to: "\(outDir)/ground_truth.png")
                    }

                    print("    frame \(frameIdx) (keyA=\(keyA), keyB=\(keyB), t=\(String(format: "%.2f", t)))")

                    for method in methods {
                        autoreleasepool {
                            // Prepare
                            let prepCB = commandQueue.makeCommandBuffer()!
                            method.prepare(sourceMask: maskA, targetMask: maskB,
                                           sourceFrame: frameA, targetFrame: frameB,
                                           commandBuffer: prepCB)
                            prepCB.commit()
                            prepCB.waitUntilCompleted()

                            // Interpolate
                            let interpCB = commandQueue.makeCommandBuffer()!
                            guard let result = method.interpolate(at: t, commandBuffer: interpCB) else {
                                print("      \(method.name): FAILED")
                                return
                            }
                            interpCB.commit()
                            interpCB.waitUntilCompleted()

                            // Save
                            saveMaskTexture(result, to: "\(outDir)/\(method.name).png")
                        }
                    }
                }
            }
        }
    }

    print("\nDone! Masks saved to \(outputBase)/")
}

run()
