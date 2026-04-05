import Foundation
import Metal

/// Represents a single DAVIS video sequence with frames and ground-truth masks.
public struct DAVISSequence {
    public let name: String
    public let frameCount: Int
    public let width: Int
    public let height: Int

    /// Loaded frames (RGBA8 textures), keyed by 0-based frame index.
    public var frames: [Int: MTLTexture]
    /// Loaded ground-truth masks (R8Unorm textures), keyed by 0-based frame index.
    public var masks: [Int: MTLTexture]
}

/// Loads DAVIS 2017 dataset sequences from disk.
/// Supports two directory layouts:
///   - DAVIS standard: JPEGImages/480p/{seq}/00000.jpg, Annotations/480p/{seq}/00000.png
///   - Custom EdgeTAM: ground_truth/{seq}/frame_1_mask.png
public class DAVISLoader {
    private let device: MTLDevice

    public enum DatasetLayout {
        case davis(basePath: String)      // DAVIS 2017 standard layout
        case edgetam(basePath: String)    // Custom EdgeTAM layout
    }

    public let layout: DatasetLayout

    /// Optional path to DAVIS 2017 JPEGImages/480p for RGB frame loading.
    /// Used with EdgeTAM layout when frame images are not co-located with masks.
    public let davisFramesPath: String?

    public init(device: MTLDevice, layout: DatasetLayout, davisFramesPath: String? = nil) {
        self.device = device
        self.layout = layout
        self.davisFramesPath = davisFramesPath
    }

    /// Lists available sequence names.
    public func listSequences() -> [String] {
        let fm = FileManager.default
        switch layout {
        case .davis(let base):
            let annotDir = "\(base)/Annotations/480p"
            guard let entries = try? fm.contentsOfDirectory(atPath: annotDir) else { return [] }
            return entries.filter { !$0.hasPrefix(".") }.sorted()
        case .edgetam(let base):
            guard let entries = try? fm.contentsOfDirectory(atPath: base) else { return [] }
            return entries.filter {
                var isDir: ObjCBool = false
                fm.fileExists(atPath: "\(base)/\($0)", isDirectory: &isDir)
                return isDir.boolValue && !$0.hasPrefix(".")
            }.sorted()
        }
    }

    /// Load a single sequence. Loads all masks and optionally all frames.
    public func loadSequence(name: String, loadFrames: Bool = true) -> DAVISSequence? {
        switch layout {
        case .davis(let base):
            return loadDAVISSequence(base: base, name: name, loadFrames: loadFrames)
        case .edgetam(let base):
            return loadEdgeTAMSequence(base: base, name: name, loadFrames: loadFrames)
        }
    }

    // MARK: - DAVIS Standard Layout

    private func loadDAVISSequence(base: String, name: String, loadFrames: Bool) -> DAVISSequence? {
        let annotDir = "\(base)/Annotations/480p/\(name)"
        let frameDir = "\(base)/JPEGImages/480p/\(name)"
        let fm = FileManager.default

        // Count annotation files
        guard let annotFiles = try? fm.contentsOfDirectory(atPath: annotDir) else { return nil }
        let pngFiles = annotFiles.filter { $0.hasSuffix(".png") }.sorted()
        guard !pngFiles.isEmpty else { return nil }

        var masks: [Int: MTLTexture] = [:]
        var frames: [Int: MTLTexture] = [:]
        var width = 0, height = 0

        for (idx, file) in pngFiles.enumerated() {
            let maskPath = "\(annotDir)/\(file)"
            guard let maskTex = loadMaskAsTexture(device: device, path: maskPath) else { continue }
            masks[idx] = maskTex
            if width == 0 {
                width = maskTex.width
                height = maskTex.height
            }

            if loadFrames {
                let frameName = file.replacingOccurrences(of: ".png", with: ".jpg")
                let framePath = "\(frameDir)/\(frameName)"
                if let frameTex = loadImageAsTexture(device: device, path: framePath) {
                    frames[idx] = frameTex
                }
            }
        }

        guard !masks.isEmpty else { return nil }

        return DAVISSequence(
            name: name,
            frameCount: pngFiles.count,
            width: width,
            height: height,
            frames: frames,
            masks: masks
        )
    }

    // MARK: - EdgeTAM Custom Layout

    private func loadEdgeTAMSequence(base: String, name: String, loadFrames: Bool) -> DAVISSequence? {
        let seqDir = "\(base)/\(name)"

        // Count frames (1-indexed: frame_1_mask.png, frame_2_mask.png, ...)
        var count = 0
        while FileManager.default.fileExists(atPath: "\(seqDir)/frame_\(count + 1)_mask.png") {
            count += 1
        }
        guard count > 0 else { return nil }

        var masks: [Int: MTLTexture] = [:]
        var frames: [Int: MTLTexture] = [:]
        var width = 0, height = 0

        for i in 0..<count {
            let maskPath = "\(seqDir)/frame_\(i + 1)_mask.png"
            guard let maskTex = loadMaskAsTexture(device: device, path: maskPath) else { continue }
            masks[i] = maskTex
            if width == 0 {
                width = maskTex.width
                height = maskTex.height
            }

            if loadFrames {
                // Try loading frame image from EdgeTAM layout (frame_1.jpg or frame_1.png)
                for ext in ["jpg", "jpeg", "png"] {
                    let framePath = "\(seqDir)/frame_\(i + 1).\(ext)"
                    if let frameTex = loadImageAsTexture(device: device, path: framePath) {
                        frames[i] = frameTex
                        break
                    }
                }

                // Fallback: load from DAVIS 2017 JPEGImages directory if configured
                if frames[i] == nil, let davisPath = davisFramesPath {
                    let davisFramePath = "\(davisPath)/\(name)/\(String(format: "%05d", i)).jpg"
                    if let frameTex = loadImageAsTexture(device: device, path: davisFramePath) {
                        frames[i] = frameTex
                    }
                }
            }
        }

        guard !masks.isEmpty else { return nil }

        return DAVISSequence(
            name: name,
            frameCount: count,
            width: width,
            height: height,
            frames: frames,
            masks: masks
        )
    }
}
