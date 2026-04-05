// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "SinkhornMaskInterpolation",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "SinkhornMaskInterpolation",
            targets: ["SinkhornMaskInterpolation"]
        ),
        .library(
            name: "MaskInterpolationBenchmark",
            targets: ["MaskInterpolationBenchmark"]
        ),
    ],
    targets: [
        .target(
            name: "SinkhornMaskInterpolation",
            resources: [
                .process("Metal")
            ]
        ),
        .target(
            name: "MaskInterpolationBenchmark",
            dependencies: ["SinkhornMaskInterpolation"],
            resources: [
                .process("Metal")
            ]
        ),
        .executableTarget(
            name: "Benchmark",
            dependencies: ["SinkhornMaskInterpolation"]
        ),
        .executableTarget(
            name: "BenchmarkSuite",
            dependencies: ["MaskInterpolationBenchmark", "SinkhornMaskInterpolation"]
        ),
        .executableTarget(
            name: "MaskExporter",
            dependencies: ["MaskInterpolationBenchmark", "SinkhornMaskInterpolation"]
        ),
        .testTarget(
            name: "SinkhornMaskInterpolationTests",
            dependencies: ["SinkhornMaskInterpolation"]
        ),
    ]
)
