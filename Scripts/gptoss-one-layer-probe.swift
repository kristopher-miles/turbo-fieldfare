import Foundation

@main
struct GPTOSSOneLayerProbe {
    static func main() throws {
        guard CommandLine.arguments.count >= 2 else {
            throw ProbeError.usage
        }
        let shared = try Data(
            contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]),
            options: .mappedIfSafe
        )
        let input = (0..<GPTOSS120BLayout.hiddenSize).map {
            sin(Float($0) * 0.013) * 0.125 + cos(Float($0) * 0.007) * 0.0625
        }
        let route = GPTOSSOneLayerReference.route(input: input, sharedWeights: shared)
        print("Experts: \(route.expertIDs.map(String.init).joined(separator: ","))")
        print("Weights: \(route.expertWeights.map { String(format: "%.9g", $0) }.joined(separator: ","))")

        guard CommandLine.arguments.count > 2 else { return }
        var experts: [Int: Data] = [:]
        for argument in CommandLine.arguments.dropFirst(2) {
            let parts = argument.split(separator: ":", maxSplits: 1)
            guard parts.count == 2, let expert = Int(parts[0]) else {
                throw ProbeError.usage
            }
            experts[expert] = try Data(
                contentsOf: URL(fileURLWithPath: String(parts[1])),
                options: .mappedIfSafe
            )
        }
        let output = GPTOSSOneLayerReference.run(
            input: input,
            sharedWeights: shared,
            experts: experts
        )
        print("Output[0..<8]: \(output.prefix(8).map { String(format: "%.9g", $0) }.joined(separator: ","))")
        print(String(format: "Output sum: %.9g", output.reduce(0, +)))
        print(String(format: "Output L2: %.9g", sqrt(output.reduce(0) { $0 + $1 * $1 })))
        if let path = ProcessInfo.processInfo.environment["GPTOSS_LAYER_OUTPUT"] {
            let data = output.withUnsafeBytes { Data($0) }
            try data.write(to: URL(fileURLWithPath: path), options: .atomic)
        }
    }
}

private enum ProbeError: Error {
    case usage
}
