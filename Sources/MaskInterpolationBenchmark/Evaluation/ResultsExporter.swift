import Foundation

/// Exports benchmark results as CSV and JSON, generates summary tables.
public class ResultsExporter {

    /// Export raw results to CSV.
    public static func exportCSV(results: [BenchmarkResult], to path: String) throws {
        var csv = "method,sequence,stride,frame,t,iou,dice,boundary_f,contour_rmse,prepare_ms,interpolate_ms\n"

        for r in results {
            csv += "\(r.methodName),\(r.sequenceName),\(r.keyframeStride),\(r.frameIndex),"
            csv += String(format: "%.4f,%.4f,%.4f,%.4f,%.2f,%.3f,%.3f\n",
                          r.t, r.iou, r.dice, r.boundaryF, r.contourRMSE,
                          r.prepareMs, r.interpolateMs)
        }

        try csv.write(toFile: path, atomically: true, encoding: .utf8)
    }

    /// Export summary statistics to CSV.
    public static func exportSummaryCSV(summaries: [MethodSummary], to path: String) throws {
        var csv = "method,stride,count,iou_mean,iou_p25,iou_p50,iou_p75,"
        csv += "dice_mean,boundary_f_mean,contour_rmse_mean,"
        csv += "avg_prepare_ms,avg_interpolate_ms,amortized_fps\n"

        for s in summaries {
            csv += "\(s.methodName),\(s.stride),\(s.count),"
            csv += String(format: "%.4f,%.4f,%.4f,%.4f,", s.iouMean, s.iouP25, s.iouP50, s.iouP75)
            csv += String(format: "%.4f,%.4f,%.2f,", s.diceMean, s.boundaryFMean, s.contourRMSEMean)
            csv += String(format: "%.3f,%.3f,%.1f\n", s.avgPrepareMs, s.avgInterpolateMs, s.amortizedFPS)
        }

        try csv.write(toFile: path, atomically: true, encoding: .utf8)
    }

    /// Export raw results to JSON.
    public static func exportJSON(results: [BenchmarkResult], to path: String) throws {
        let jsonResults = results.map { r -> [String: Any] in
            return [
                "method": r.methodName,
                "sequence": r.sequenceName,
                "stride": r.keyframeStride,
                "frame": r.frameIndex,
                "t": r.t,
                "iou": r.iou,
                "dice": r.dice,
                "boundary_f": r.boundaryF,
                "contour_rmse": r.contourRMSE,
                "prepare_ms": r.prepareMs,
                "interpolate_ms": r.interpolateMs
            ]
        }

        let data = try JSONSerialization.data(withJSONObject: jsonResults, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: path))
    }

    /// Print a formatted summary table to stdout.
    public static func printSummaryTable(summaries: [MethodSummary]) {
        let header = String(format: "%-20s %6s %5s %8s %8s %8s %8s %8s %8s %10s %8s",
                            "Method", "Stride", "N", "IoU μ", "IoU p25", "IoU p50", "IoU p75",
                            "Dice μ", "BF μ", "RMSE μ", "FPS")
        let separator = String(repeating: "-", count: header.count)

        print("\n" + separator)
        print(header)
        print(separator)

        for s in summaries {
            print(String(format: "%-20s %6d %5d %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %10.2f %8.1f",
                         s.methodName, s.stride, s.count,
                         s.iouMean, s.iouP25, s.iouP50, s.iouP75,
                         s.diceMean, s.boundaryFMean, s.contourRMSEMean,
                         s.amortizedFPS))
        }
        print(separator)
    }

    /// Print per-sequence breakdown for a specific method.
    public static func printPerSequenceBreakdown(results: [BenchmarkResult], methodName: String) {
        let filtered = results.filter { $0.methodName == methodName }
        guard !filtered.isEmpty else { return }

        // Group by (sequence, stride)
        var groups: [String: [BenchmarkResult]] = [:]
        for r in filtered {
            let key = "\(r.sequenceName)|\(r.keyframeStride)"
            groups[key, default: []].append(r)
        }

        print("\nPer-sequence breakdown for \(methodName):")
        let header = String(format: "  %-20s %6s %5s %8s %8s %8s", "Sequence", "Stride", "N", "IoU μ", "Dice μ", "BF μ")
        print(header)

        for key in groups.keys.sorted() {
            let group = groups[key]!
            let parts = key.split(separator: "|")
            let seqName = String(parts[0])
            let stride = String(parts[1])

            let iouMean = group.map(\.iou).reduce(0, +) / Float(group.count)
            let diceMean = group.map(\.dice).reduce(0, +) / Float(group.count)
            let bfMean = group.map(\.boundaryF).reduce(0, +) / Float(group.count)

            print(String(format: "  %-20s %6s %5d %8.4f %8.4f %8.4f",
                         seqName, stride, group.count, iouMean, diceMean, bfMean))
        }
    }
}
