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
        let cold = try backend.greedyToken(inputToken: inputToken, model: model)
        let warm = try backend.greedyToken(inputToken: inputToken, model: model)
        print("Input token: \(inputToken)")
        print("Greedy output token: \(cold.token)")
        report(label: "Cold", metrics: cold.metrics)
        report(label: "Warm", metrics: warm.metrics)
        guard cold.token == warm.token else { throw ProbeError.unstableOutput }

        var routedTotals: [Double] = []
        for token in 1...8 {
            let result = try backend.greedyToken(inputToken: token, model: model)
            let total = totalMilliseconds(result.metrics)
            routedTotals.append(total)
            print(String(
                format: "Route token %d -> %d: %.3f ms (expert reads %.3f ms)",
                token, result.token, total, result.metrics.expertReadMilliseconds
            ))
        }
        routedTotals.sort()
        print(String(
            format: "Changing-route median: %.3f ms (%.3f token/s)",
            routedTotals[routedTotals.count / 2],
            1_000 / routedTotals[routedTotals.count / 2]
        ))
    }

    private static func report(label: String, metrics: GPTOSSDecodeTokenZeroMetrics) {
        print(String(format: "%@ shared compute: %.3f ms", label, metrics.sharedMilliseconds))
        print(String(format: "%@ expert reads: %.3f ms", label, metrics.expertReadMilliseconds))
        print(String(format: "%@ expert compute: %.3f ms", label, metrics.expertComputeMilliseconds))
        print(String(format: "%@ output head: %.3f ms", label, metrics.outputHeadMilliseconds))
        let total = totalMilliseconds(metrics)
        print(String(format: "%@ total: %.3f ms (%.3f token/s)", label, total, 1_000 / total))
    }

    private static func totalMilliseconds(_ metrics: GPTOSSDecodeTokenZeroMetrics) -> Double {
        metrics.sharedMilliseconds + metrics.expertReadMilliseconds
            + metrics.expertComputeMilliseconds + metrics.outputHeadMilliseconds
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
    case unstableOutput
}
