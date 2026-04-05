import Metal
import Foundation

/// Thread-safe cache for the benchmark Metal library.
private let benchmarkLibraryCache = NSCache<NSString, BoxedBenchmarkLibrary>()

private class BoxedBenchmarkLibrary {
    let library: MTLLibrary
    init(_ library: MTLLibrary) { self.library = library }
}

/// Loads the benchmark Metal shader library, compiling from source if needed.
/// SPM copies .metal files as resources; we concatenate and compile at runtime.
public func loadBenchmarkMetalLibrary(device: MTLDevice) throws -> MTLLibrary {
    let cacheKey = NSString(string: "benchmark_\(device.name)")
    if let cached = benchmarkLibraryCache.object(forKey: cacheKey) {
        return cached.library
    }

    let bundle = Bundle.module

    // Try pre-compiled metallib first (Xcode builds)
    if let libURL = bundle.url(forResource: "default", withExtension: "metallib") {
        let library = try device.makeLibrary(URL: libURL)
        benchmarkLibraryCache.setObject(BoxedBenchmarkLibrary(library), forKey: cacheKey)
        return library
    }

    // SPM: compile .metal sources at runtime
    let shaderNames = ["Metrics", "BlendMasks", "WarpMask", "GaussianPyramid", "LucasKanade"]
    var combinedSource = "#include <metal_stdlib>\nusing namespace metal;\n\n"

    for name in shaderNames {
        guard let url = bundle.url(forResource: name, withExtension: "metal") else {
            throw BenchmarkError.metalLibraryNotFound
        }
        var source = try String(contentsOf: url, encoding: .utf8)
        source = source.replacingOccurrences(of: "#include <metal_stdlib>", with: "")
        source = source.replacingOccurrences(of: "using namespace metal;", with: "")
        combinedSource += "// --- \(name).metal ---\n"
        combinedSource += source + "\n\n"
    }

    let options = MTLCompileOptions()
    options.fastMathEnabled = true
    let library = try device.makeLibrary(source: combinedSource, options: options)
    benchmarkLibraryCache.setObject(BoxedBenchmarkLibrary(library), forKey: cacheKey)
    return library
}
