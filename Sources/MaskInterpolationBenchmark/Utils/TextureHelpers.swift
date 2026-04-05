import Metal
import CoreGraphics
import ImageIO

// MARK: - Texture Creation

/// Creates an R8Unorm mask texture.
public func createMaskTexture(device: MTLDevice, width: Int, height: Int, label: String? = nil) -> MTLTexture? {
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

/// Creates an RGBA8Unorm texture (for RGB frames).
public func createRGBATexture(device: MTLDevice, width: Int, height: Int, label: String? = nil) -> MTLTexture? {
    let desc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: width,
        height: height,
        mipmapped: false
    )
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .shared
    let texture = device.makeTexture(descriptor: desc)
    texture?.label = label
    return texture
}

/// Creates an RG16Float texture (for flow fields: dx, dy).
public func createFlowTexture(device: MTLDevice, width: Int, height: Int, label: String? = nil) -> MTLTexture? {
    let desc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rg16Float,
        width: width,
        height: height,
        mipmapped: false
    )
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .shared
    let texture = device.makeTexture(descriptor: desc)
    texture?.label = label
    return texture
}

/// Creates an R16Float texture (for grayscale pyramid levels).
public func createGrayscaleTexture(device: MTLDevice, width: Int, height: Int, label: String? = nil) -> MTLTexture? {
    let desc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .r16Float,
        width: width,
        height: height,
        mipmapped: false
    )
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .shared
    let texture = device.makeTexture(descriptor: desc)
    texture?.label = label
    return texture
}

// MARK: - Texture I/O

/// Copies one R8Unorm texture to another via blit.
public func copyTexture(from src: MTLTexture, to dst: MTLTexture, commandBuffer: MTLCommandBuffer) {
    guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
    blit.copy(
        from: src, sourceSlice: 0, sourceLevel: 0,
        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
        sourceSize: MTLSize(width: src.width, height: src.height, depth: 1),
        to: dst, destinationSlice: 0, destinationLevel: 0,
        destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
    )
    blit.endEncoding()
}

/// Reads a mask texture back to CPU as a flat UInt8 array.
public func readMaskPixels(_ texture: MTLTexture) -> [UInt8] {
    let width = texture.width
    let height = texture.height
    var pixels = [UInt8](repeating: 0, count: width * height)
    texture.getBytes(
        &pixels,
        bytesPerRow: width,
        from: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: width, height: height, depth: 1)),
        mipmapLevel: 0
    )
    return pixels
}

/// Reads a mask texture back to CPU as a 2D Bool array [height][width].
public func readMaskBool(_ texture: MTLTexture) -> [[Bool]] {
    let w = texture.width, h = texture.height
    let pixels = readMaskPixels(texture)
    var result = [[Bool]](repeating: [Bool](repeating: false, count: w), count: h)
    for y in 0..<h {
        for x in 0..<w {
            result[y][x] = pixels[y * w + x] > 127
        }
    }
    return result
}

/// Uploads a 2D Bool mask to an R8Unorm texture.
public func writeMaskBool(device: MTLDevice, mask: [[Bool]]) -> MTLTexture? {
    guard let firstRow = mask.first else { return nil }
    let h = mask.count, w = firstRow.count
    guard let texture = createMaskTexture(device: device, width: w, height: h) else { return nil }
    var pixels = [UInt8](repeating: 0, count: w * h)
    for y in 0..<h {
        for x in 0..<w {
            pixels[y * w + x] = mask[y][x] ? 255 : 0
        }
    }
    texture.replace(
        region: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: w, height: h, depth: 1)),
        mipmapLevel: 0,
        withBytes: pixels,
        bytesPerRow: w
    )
    return texture
}

// MARK: - Image Loading

/// Loads a PNG/JPEG image as an RGBA8 MTLTexture.
public func loadImageAsTexture(device: MTLDevice, path: String) -> MTLTexture? {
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
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return nil }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    guard let data = context.data else { return nil }

    guard let texture = createRGBATexture(device: device, width: width, height: height) else { return nil }
    texture.replace(
        region: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: width, height: height, depth: 1)),
        mipmapLevel: 0,
        withBytes: data,
        bytesPerRow: width * 4
    )
    return texture
}

/// Loads a PNG mask image as an R8Unorm MTLTexture (grayscale, threshold at 127).
public func loadMaskAsTexture(device: MTLDevice, path: String) -> MTLTexture? {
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

    // Binarize at threshold 127
    var pixels = [UInt8](repeating: 0, count: width * height)
    for i in 0..<(width * height) {
        pixels[i] = ptr[i] > 127 ? 255 : 0
    }

    guard let texture = createMaskTexture(device: device, width: width, height: height) else { return nil }
    texture.replace(
        region: MTLRegion(origin: MTLOrigin(), size: MTLSize(width: width, height: height, depth: 1)),
        mipmapLevel: 0,
        withBytes: pixels,
        bytesPerRow: width
    )
    return texture
}
