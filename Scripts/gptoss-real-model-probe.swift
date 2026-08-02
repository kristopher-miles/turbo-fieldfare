import Foundation
import Metal

@main
struct GPTOSSRealModelProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 || CommandLine.arguments.count == 4 else {
            throw ProbeError.usage
        }
        let inputToken = CommandLine.arguments.count == 4
            ? Int(CommandLine.arguments[3]) ?? 0
            : 0
        let shader = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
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
        let result = try backend.greedyToken(inputToken: inputToken, model: model)
        let metrics = result.metrics
        print("Input token: \(inputToken)")
        print("Greedy output token: \(result.token)")
        print(String(format: "Shared compute: %.3f ms", metrics.sharedMilliseconds))
        print(String(format: "Expert reads: %.3f ms", metrics.expertReadMilliseconds))
        print(String(format: "Expert compute: %.3f ms", metrics.expertComputeMilliseconds))
        print(String(format: "Output head: %.3f ms", metrics.outputHeadMilliseconds))
        let total = metrics.sharedMilliseconds + metrics.expertReadMilliseconds
            + metrics.expertComputeMilliseconds + metrics.outputHeadMilliseconds
        print(String(format: "Total: %.3f ms (%.3f token/s)", total, 1_000 / total))
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
}
