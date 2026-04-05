import Metal
import MetalKit
import Foundation

// MARK: - Metal Device and Library Helpers

/// Thread-safe cache for compiled Metal library (avoids recompiling on every init)
private let metalLibraryCache = NSCache<NSString, BoxedLibrary>()

private class BoxedLibrary {
    let library: MTLLibrary
    init(_ library: MTLLibrary) { self.library = library }
}

/// Loads the Metal shader library, compiling from source if needed.
/// SPM copies .metal files as resources; we concatenate and compile them at runtime.
func loadMetalLibrary(device: MTLDevice) throws -> MTLLibrary {
    let cacheKey = NSString(string: device.name)
    if let cached = metalLibraryCache.object(forKey: cacheKey) {
        return cached.library
    }

    let bundle = Bundle.module

    // Try pre-compiled metallib first (works in Xcode builds)
    if let libURL = bundle.url(forResource: "default", withExtension: "metallib") {
        let library = try device.makeLibrary(URL: libURL)
        metalLibraryCache.setObject(BoxedLibrary(library), forKey: cacheKey)
        return library
    }

    // SPM: compile .metal sources at runtime
    let shaderNames = ["CostMatrix", "Sinkhorn", "TransportMap", "Rasterize"]
    var combinedSource = "#include <metal_stdlib>\nusing namespace metal;\n\n"

    for name in shaderNames {
        guard let url = bundle.url(forResource: name, withExtension: "metal") else {
            throw MetalHelperError.metalLibraryNotFound
        }
        var source = try String(contentsOf: url, encoding: .utf8)
        // Strip duplicate #include and using directives since we concatenate
        source = source.replacingOccurrences(of: "#include <metal_stdlib>", with: "")
        source = source.replacingOccurrences(of: "using namespace metal;", with: "")
        combinedSource += "// --- \(name).metal ---\n"
        combinedSource += source + "\n\n"
    }

    let options = MTLCompileOptions()
    options.fastMathEnabled = true
    let library = try device.makeLibrary(source: combinedSource, options: options)
    metalLibraryCache.setObject(BoxedLibrary(library), forKey: cacheKey)
    return library
}

// MARK: - Buffer Helpers

/// Creates a Metal buffer filled with the given array
func makeBuffer<T>(device: MTLDevice, array: [T], label: String? = nil) -> MTLBuffer? {
    guard !array.isEmpty else { return nil }
    let buffer = array.withUnsafeBytes { ptr in
        device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count, options: .storageModeShared)
    }
    buffer?.label = label
    return buffer
}

/// Creates a zero-filled Metal buffer of the given size
func makeZeroBuffer(device: MTLDevice, count: Int, type: Any.Type, label: String? = nil) -> MTLBuffer? {
    let size = count * MemoryLayout<Float>.stride  // Assumes float for now
    let buffer = device.makeBuffer(length: size, options: .storageModeShared)
    buffer?.label = label
    // Zero-fill
    if let buffer = buffer {
        memset(buffer.contents(), 0, size)
    }
    return buffer
}

/// Creates a Metal buffer for a single scalar value
func makeScalarBuffer<T>(device: MTLDevice, value: T, label: String? = nil) -> MTLBuffer? {
    var val = value
    let buffer = withUnsafeBytes(of: &val) { ptr in
        device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count, options: .storageModeShared)
    }
    buffer?.label = label
    return buffer
}

// MARK: - Texture Helpers

/// Creates a binary mask texture (R8Unorm) of the given dimensions
func makeMaskTexture(device: MTLDevice, width: Int, height: Int, label: String? = nil) -> MTLTexture? {
    let desc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .r8Unorm,
        width: width,
        height: height,
        mipmapped: false
    )
    desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
    desc.storageMode = .shared
    let texture = device.makeTexture(descriptor: desc)
    texture?.label = label
    return texture
}

/// Reads a binary mask texture back to CPU as a 2D boolean array
func readMaskTexture(_ texture: MTLTexture) -> [[Bool]] {
    let width = texture.width
    let height = texture.height
    var pixels = [UInt8](repeating: 0, count: width * height)
    texture.getBytes(
        &pixels,
        bytesPerRow: width * MemoryLayout<UInt8>.stride,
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

/// Creates a binary mask texture from a 2D boolean array
func writeMaskTexture(device: MTLDevice, mask: [[Bool]]) -> MTLTexture? {
    guard let firstRow = mask.first else { return nil }
    let height = mask.count
    let width = firstRow.count

    guard let texture = makeMaskTexture(device: device, width: width, height: height) else {
        return nil
    }

    var pixels = [UInt8](repeating: 0, count: width * height)
    for y in 0..<height {
        for x in 0..<width {
            pixels[y * width + x] = mask[y][x] ? 255 : 0
        }
    }

    texture.replace(
        region: MTLRegion(origin: MTLOrigin(x: 0, y: 0, z: 0),
                          size: MTLSize(width: width, height: height, depth: 1)),
        mipmapLevel: 0,
        withBytes: pixels,
        bytesPerRow: width * MemoryLayout<UInt8>.stride
    )

    return texture
}

// MARK: - Errors

enum MetalHelperError: Error, CustomStringConvertible {
    case metalLibraryNotFound
    case functionNotFound(String)
    case pipelineCreationFailed(String)
    case bufferCreationFailed
    case textureCreationFailed

    var description: String {
        switch self {
        case .metalLibraryNotFound:
            return "Could not find Metal shader library in bundle"
        case .functionNotFound(let name):
            return "Metal function '\(name)' not found in library"
        case .pipelineCreationFailed(let detail):
            return "Failed to create Metal pipeline: \(detail)"
        case .bufferCreationFailed:
            return "Failed to create Metal buffer"
        case .textureCreationFailed:
            return "Failed to create Metal texture"
        }
    }
}
