import Foundation

/// Errors specific to the benchmark package.
public enum BenchmarkError: Error, CustomStringConvertible {
    case functionNotFound(String)
    case pipelineCreationFailed(String)
    case metalLibraryNotFound
    case datasetNotFound(String)
    case noMetalDevice

    public var description: String {
        switch self {
        case .functionNotFound(let name):
            return "Metal function '\(name)' not found in library"
        case .pipelineCreationFailed(let detail):
            return "Failed to create Metal pipeline: \(detail)"
        case .metalLibraryNotFound:
            return "Could not find Metal shader library in bundle"
        case .datasetNotFound(let path):
            return "Dataset not found at: \(path)"
        case .noMetalDevice:
            return "No Metal device available"
        }
    }
}
