import Darwin
import Foundation
import Metal

@main
struct GPTOSS36LayerSparseProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else { throw ProbeError.usage }
        let shader = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        try prepareSparseFixture(path: CommandLine.arguments[2])
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { throw ProbeError.noMetal }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: shader, options: options)
        let model = try GPTOSSMetalModelFile(path: CommandLine.arguments[2], device: device)
        let backend = try GPTOSSDecodeTokenZeroBackend(
            device: device,
            queue: queue,
            library: library
        )
        let input = (0..<GPTOSS120BLayout.hiddenSize).map {
            sin(Float($0) * 0.013) * 0.125 + cos(Float($0) * 0.007) * 0.0625
        }
        let cold = try backend.decode(input: input, model: model)
        let warm = try backend.decode(input: input, model: model)
        let greedy = try backend.greedyToken(inputToken: 0, model: model)
        let errors = zip(warm.output, input).map { abs($0 - $1) }
        print("Layers: \(GPTOSS120BLayout.numLayers)")
        print("Expert slots: \(model.expertStreamers.reduce(0) { $0 + $1.slotCount })")
        report(label: "Cold", metrics: cold.metrics)
        report(label: "Warm", metrics: warm.metrics)
        report(label: "Greedy", metrics: greedy.metrics)
        print("Zero-model greedy token: \(greedy.token)")
        print(String(format: "Identity max abs error: %.9g", errors.max()!))
        guard errors.max() == 0, greedy.token == 0 else {
            throw ProbeError.identityMismatch
        }
    }

    private static func report(label: String, metrics: GPTOSSDecodeTokenZeroMetrics) {
        print(String(format: "%@ shared compute: %.3f ms", label, metrics.sharedMilliseconds))
        print(String(format: "%@ expert reads: %.3f ms", label, metrics.expertReadMilliseconds))
        print(String(format: "%@ expert compute: %.3f ms", label, metrics.expertComputeMilliseconds))
        print(String(format: "%@ output head: %.3f ms", label, metrics.outputHeadMilliseconds))
    }

    private static func prepareSparseFixture(path: String) throws {
        let descriptor = open(path, O_CREAT | O_TRUNC | O_RDWR, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw ProbeError.posix(errno) }
        defer { close(descriptor) }
        guard ftruncate(descriptor, off_t(GPTOSS120BLayout.metalModelBytes)) == 0 else {
            throw ProbeError.posix(errno)
        }
        var header = [UInt8](repeating: 0, count: 148)
        header.replaceSubrange(0..<12, with: "GPT-OSS v1.0".utf8)
        let fields: [(Int, UInt32)] = [
            (32, 131_072), (36, 36), (40, 128), (44, 4),
            (48, 2_880), (52, 2_880), (60, 64), (64, 64),
            (68, 8), (72, 128), (132, 16), (136, 199_998),
            (140, 275), (144, 1_797_666),
        ]
        for (offset, value) in fields {
            header[offset] = UInt8(truncatingIfNeeded: value)
            header[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
            header[offset + 2] = UInt8(truncatingIfNeeded: value >> 16)
            header[offset + 3] = UInt8(truncatingIfNeeded: value >> 24)
        }
        let count = header.count
        let written = header.withUnsafeBytes {
            pwrite(descriptor, $0.baseAddress!, count, 0)
        }
        guard written == count else { throw ProbeError.posix(errno) }
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
    case identityMismatch
    case posix(Int32)
}
