import Foundation
import Metal
import MaskInterpolationBenchmark
import SinkhornMaskInterpolation

// MARK: - Configuration

let datasetBase = NSString(string: "~/Documents/edgetam-swift/benchmark/ground_truth").expandingTildeInPath
let outputDir = NSString(string: "~/Documents/sinkhorn-swift/benchmark_suite_results").expandingTildeInPath
let davisFramesDir = NSString(string: "~/Documents/DAVIS/JPEGImages/480p").expandingTildeInPath
let strides = [2, 4, 8]

// MARK: - JSON Output Structures

struct FrameResult: Codable {
    let method: String
    let sequence: String
    let stride: Int
    let frame: Int
    let t: Float
    let iou: Float
    let dice: Float
    let boundaryF: Float
    let contourRMSE: Float
    let prepareMs: Double
    let interpolateMs: Double
}

struct MethodSequenceSummary: Codable {
    let method: String
    let sequence: String
    let stride: Int
    let count: Int
    let iouMean: Float
    let iouP25: Float
    let iouP50: Float
    let iouP75: Float
    let diceMean: Float
    let boundaryFMean: Float
    let contourRMSEMean: Float
    let avgPrepareMs: Double
    let avgInterpolateMs: Double
}

struct MethodGlobalSummary: Codable {
    let method: String
    let stride: Int
    let count: Int
    let iouMean: Float
    let iouP25: Float
    let iouP50: Float
    let iouP75: Float
    let diceMean: Float
    let boundaryFMean: Float
    let contourRMSEMean: Float
    let avgPrepareMs: Double
    let avgInterpolateMs: Double
    let amortizedFPS: Double
}

struct BenchmarkOutput: Codable {
    let metadata: BenchmarkMetadata
    let perFrame: [FrameResult]
    let perMethodSequence: [MethodSequenceSummary]
    let perMethodGlobal: [MethodGlobalSummary]
}

struct BenchmarkMetadata: Codable {
    let date: String
    let device: String
    let sequences: [String]
    let strides: [Int]
    let methods: [String]
    let totalFramesEvaluated: Int
    let totalWallClockSeconds: Double
}

// MARK: - Helpers

func percentile(_ sorted: [Float], _ p: Float) -> Float {
    guard !sorted.isEmpty else { return 0 }
    let idx = p / 100.0 * Float(sorted.count - 1)
    let lo = Int(idx)
    let hi = min(lo + 1, sorted.count - 1)
    let frac = idx - Float(lo)
    return sorted[lo] * (1 - frac) + sorted[hi] * frac
}

func mean(_ arr: [Float]) -> Float {
    arr.isEmpty ? 0 : arr.reduce(0, +) / Float(arr.count)
}

func meanD(_ arr: [Double]) -> Double {
    arr.isEmpty ? 0 : arr.reduce(0, +) / Double(arr.count)
}

// MARK: - Main

func run() {
    // Disable output buffering so progress is visible in real-time
    setbuf(stdout, nil)

    guard let device = MTLCreateSystemDefaultDevice() else {
        print("ERROR: No Metal device available"); return
    }
    guard let commandQueue = device.makeCommandQueue() else {
        print("ERROR: Failed to create command queue"); return
    }
    print("Metal device: \(device.name)")

    let library: MTLLibrary
    do {
        library = try loadBenchmarkMetalLibrary(device: device)
        print("Metal library loaded (\(library.functionNames.count) functions)")
    } catch {
        print("ERROR: \(error)"); return
    }

    let metricsComputer: MetricsComputer
    do {
        metricsComputer = try MetricsComputer(device: device, commandQueue: commandQueue, library: library)
    } catch {
        print("ERROR: \(error)"); return
    }

    // MARK: - Register Methods

    var methods: [MaskInterpolationMethod] = []

    // Naive baselines
    methods.append(MaskHoldMethod(device: device))
    if let blend = try? MaskBlendMethod(device: device, library: library) {
        methods.append(blend)
    }
    if let bbox = try? BBoxInterpMethod(device: device, library: library) {
        methods.append(bbox)
    }

    // Sinkhorn OT variants
    for budget in [256, 512] {
        let config = InterpolationConfig(
            contourPointBudget: budget,
            sinkhornIterations: 50,
            epsilonStrategy: .medianHeuristic(scale: 0.05)
        )
        if let sinkhorn = try? SinkhornOTMethod(device: device, config: config) {
            methods.append(sinkhorn)
        }
    }

    // Optical flow methods (require RGB frame images)
    // Check for frames: either in EdgeTAM layout (co-located) or separate DAVIS directory
    let hasDAVISFrames = FileManager.default.fileExists(atPath: davisFramesDir)
    let hasEdgeTAMFrames: Bool = {
        guard let seqs = try? FileManager.default.contentsOfDirectory(atPath: datasetBase),
              let first = seqs.first(where: { !$0.hasPrefix(".") }) else { return false }
        return FileManager.default.fileExists(atPath: "\(datasetBase)/\(first)/frame_1.jpg")
    }()
    let hasFrames = hasDAVISFrames || hasEdgeTAMFrames

    if hasFrames {
        if hasEdgeTAMFrames {
            print("RGB frames: co-located in EdgeTAM ground truth directory")
        } else {
            print("RGB frames: \(davisFramesDir)")
        }

        // Unidirectional variants at different accuracy levels
        for accuracy in [OpticalFlowWarpMethod.Accuracy.low, .medium, .high] {
            if let flow = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: accuracy) {
                methods.append(flow)
            }
        }

        // Bidirectional variant (forward + backward flow, blended warp)
        if let bidir = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: .medium, bidirectional: true) {
            methods.append(bidir)
        }

        // Occlusion-aware variant (bidirectional + forward-backward consistency check)
        if let occ = try? OpticalFlowWarpMethod(device: device, library: library, accuracy: .medium, bidirectional: true, occlusionAware: true) {
            methods.append(occ)
        }

        // Lucas-Kanade Metal flow (for comparison)
        if let lk = try? LucasKanadeMethod(device: device, library: library, commandQueue: commandQueue) {
            methods.append(lk)
        }
    } else {
        print("NOTE: No RGB frames found — optical flow methods skipped")
        print("  Place frame_N.jpg files alongside masks, or set DAVIS path")
    }

    print("Methods: \(methods.map(\.name).joined(separator: ", "))")

    // MARK: - Load Sequences

    let loader = DAVISLoader(
        device: device,
        layout: .edgetam(basePath: datasetBase),
        davisFramesPath: hasDAVISFrames ? davisFramesDir : nil
    )
    let loadFrames = hasFrames
    let sequenceNames = loader.listSequences()
    guard !sequenceNames.isEmpty else {
        print("ERROR: No sequences found at \(datasetBase)"); return
    }

    try? FileManager.default.createDirectory(atPath: outputDir, withIntermediateDirectories: true)

    // MARK: - Run Benchmark (one sequence at a time to limit memory)

    print("\nRunning benchmark (\(methods.count) methods x \(strides.count) strides x \(sequenceNames.count) sequences)...")
    let wallStart = CFAbsoluteTimeGetCurrent()
    var rawResults: [BenchmarkResult] = []

    for seqName in sequenceNames {
        // Load sequence inside autorelease pool — release textures after processing
        autoreleasepool {
            guard let seq = loader.loadSequence(name: seqName, loadFrames: loadFrames) else {
                print("  WARNING: Could not load \(seqName)")
                return
            }
            print("  \(seqName): \(seq.frameCount) frames (\(seq.width)x\(seq.height))")

            let runner = BenchmarkRunner(
                device: device,
                commandQueue: commandQueue,
                methods: methods,
                sequences: [seq],
                strides: strides,
                metricsComputer: metricsComputer
            )

            let seqResults = runner.runAll { progress in
                print("    \(progress)")
            }
            rawResults.append(contentsOf: seqResults)
            print("    -> \(seqResults.count) evaluations")
        }
    }

    let wallElapsed = CFAbsoluteTimeGetCurrent() - wallStart
    print(String(format: "\nDone: %d frame evaluations in %.1fs", rawResults.count, wallElapsed))

    // MARK: - Build JSON Output

    // Per-frame results
    let perFrame = rawResults.map { r in
        FrameResult(
            method: r.methodName, sequence: r.sequenceName, stride: r.keyframeStride,
            frame: r.frameIndex, t: r.t,
            iou: r.iou, dice: r.dice, boundaryF: r.boundaryF, contourRMSE: r.contourRMSE,
            prepareMs: r.prepareMs, interpolateMs: r.interpolateMs
        )
    }

    // Per method+sequence+stride summaries
    var perMethodSeq: [MethodSequenceSummary] = []
    var groupMS: [String: [BenchmarkResult]] = [:]
    for r in rawResults {
        let key = "\(r.methodName)|\(r.sequenceName)|\(r.keyframeStride)"
        groupMS[key, default: []].append(r)
    }
    for (key, group) in groupMS {
        let parts = key.split(separator: "|")
        let ious = group.map(\.iou).sorted()
        perMethodSeq.append(MethodSequenceSummary(
            method: String(parts[0]), sequence: String(parts[1]), stride: Int(parts[2])!,
            count: group.count,
            iouMean: mean(group.map(\.iou)),
            iouP25: percentile(ious, 25), iouP50: percentile(ious, 50), iouP75: percentile(ious, 75),
            diceMean: mean(group.map(\.dice)),
            boundaryFMean: mean(group.map(\.boundaryF)),
            contourRMSEMean: mean(group.map(\.contourRMSE)),
            avgPrepareMs: meanD(group.map(\.prepareMs)),
            avgInterpolateMs: meanD(group.map(\.interpolateMs))
        ))
    }
    perMethodSeq.sort { a, b in
        if a.method != b.method { return a.method < b.method }
        if a.sequence != b.sequence { return a.sequence < b.sequence }
        return a.stride < b.stride
    }

    // Per method+stride global summaries
    var perMethodGlobal: [MethodGlobalSummary] = []
    var groupMG: [String: [BenchmarkResult]] = [:]
    for r in rawResults {
        let key = "\(r.methodName)|\(r.keyframeStride)"
        groupMG[key, default: []].append(r)
    }
    for (key, group) in groupMG {
        let parts = key.split(separator: "|")
        let methodName = String(parts[0])
        let stride = Int(parts[1])!
        let ious = group.map(\.iou).sorted()
        let avgPrep = meanD(group.map(\.prepareMs))
        let avgInterp = meanD(group.map(\.interpolateMs))
        let interpPerPrepare = max(1, stride - 1)
        let amortized = 1000.0 / (avgPrep / Double(interpPerPrepare) + avgInterp)

        perMethodGlobal.append(MethodGlobalSummary(
            method: methodName, stride: stride, count: group.count,
            iouMean: mean(group.map(\.iou)),
            iouP25: percentile(ious, 25), iouP50: percentile(ious, 50), iouP75: percentile(ious, 75),
            diceMean: mean(group.map(\.dice)),
            boundaryFMean: mean(group.map(\.boundaryF)),
            contourRMSEMean: mean(group.map(\.contourRMSE)),
            avgPrepareMs: avgPrep, avgInterpolateMs: avgInterp,
            amortizedFPS: amortized
        ))
    }
    perMethodGlobal.sort { a, b in
        if a.method != b.method { return a.method < b.method }
        return a.stride < b.stride
    }

    let metadata = BenchmarkMetadata(
        date: ISO8601DateFormatter().string(from: Date()),
        device: device.name,
        sequences: sequenceNames,
        strides: strides,
        methods: methods.map(\.name),
        totalFramesEvaluated: rawResults.count,
        totalWallClockSeconds: wallElapsed
    )

    let output = BenchmarkOutput(
        metadata: metadata,
        perFrame: perFrame,
        perMethodSequence: perMethodSeq,
        perMethodGlobal: perMethodGlobal
    )

    // MARK: - Save JSON

    let jsonPath = "\(outputDir)/benchmark_results.json"
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    do {
        let data = try encoder.encode(output)
        try data.write(to: URL(fileURLWithPath: jsonPath))
        print("Results saved: \(jsonPath)")
    } catch {
        print("ERROR saving JSON: \(error)")
    }

    // Also export CSV for convenience
    let csvPath = "\(outputDir)/results.csv"
    do {
        try ResultsExporter.exportCSV(results: rawResults, to: csvPath)
        print("CSV saved: \(csvPath)")
    } catch {
        print("WARNING: \(error)")
    }

    // MARK: - Print Summary Table

    print("\n" + String(repeating: "=", count: 110))
    print(String(format: "%-18s %6s %5s %8s %8s %8s %8s %8s %8s %8s",
                 "Method", "Stride", "N", "IoU μ", "IoU p50", "Dice μ", "BF μ", "RMSE μ", "Prep ms", "Interp ms"))
    print(String(repeating: "-", count: 110))

    for s in perMethodGlobal {
        print(String(format: "%-18s %6d %5d %8.4f %8.4f %8.4f %8.4f %8.2f %8.2f %8.3f",
                     s.method, s.stride, s.count,
                     s.iouMean, s.iouP50, s.diceMean, s.boundaryFMean, s.contourRMSEMean,
                     s.avgPrepareMs, s.avgInterpolateMs))
    }
    print(String(repeating: "=", count: 110))
}

run()
