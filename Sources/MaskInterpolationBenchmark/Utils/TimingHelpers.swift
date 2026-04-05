import os.signpost
import Metal

/// Subsystem identifier for all benchmark signposts.
public let benchmarkLog = OSLog(subsystem: "com.sinkhorn.benchmark", category: "Benchmark")

/// Measures GPU execution time of a block by inserting command buffer completion handlers.
/// Returns wall-clock milliseconds between commit and completion.
public func measureGPU(
    label: String,
    commandQueue: MTLCommandQueue,
    _ body: (MTLCommandBuffer) -> Void
) -> Double {
    guard let commandBuffer = commandQueue.makeCommandBuffer() else { return 0 }
    commandBuffer.label = label

    body(commandBuffer)

    let start = CFAbsoluteTimeGetCurrent()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    let end = CFAbsoluteTimeGetCurrent()

    return (end - start) * 1000.0
}

/// Measures wall-clock time of a synchronous block in milliseconds.
public func measureWallClock(_ body: () -> Void) -> Double {
    let start = CFAbsoluteTimeGetCurrent()
    body()
    let end = CFAbsoluteTimeGetCurrent()
    return (end - start) * 1000.0
}
