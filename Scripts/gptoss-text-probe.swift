import Foundation
import Metal

@main
struct GPTOSSTextProbe {
    static func main() throws {
        guard (3...4).contains(CommandLine.arguments.count) else { throw ProbeError.usage }
        let shader = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        let modelPath = CommandLine.arguments[2]
        let user = CommandLine.arguments.count == 4
            ? CommandLine.arguments[3]
            : "Reply with one word: Hi"
        let tokenizer = try GPTOSSTokenizer(modelPath: modelPath)
        let system = """
        You are ChatGPT, a large language model trained by OpenAI.
        Knowledge cutoff: 2024-06
        Current date: 2026-08-03

        reasoning effort low

        # Valid channels: analysis, final. Channel must be included for every message.
        """
        let prompt = try tokenizer.harmonyPrompt(system: system, user: user)
        print("Harmony prompt tokens: \(prompt.count)")
        print("Harmony prompt: \(try tokenizer.decode(prompt, includeSpecialTokens: true))")

        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { throw ProbeError.noMetal }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: shader, options: options)
        let model = try GPTOSSMetalModelFile(path: modelPath, device: device)
        let backend = try GPTOSSDecodeTokenZeroBackend(
            device: device,
            queue: queue,
            library: library,
            maxKVTokens: 512
        )

        backend.reset()
        var firstOutput = 0
        var prefillMilliseconds = 0.0
        for token in prompt {
            let result = try backend.greedyNextToken(inputToken: token, model: model)
            firstOutput = result.token
            prefillMilliseconds += totalMilliseconds(result.metrics)
        }
        print(String(
            format: "Sequential prefill: %.3f ms (%.3f token/s)",
            prefillMilliseconds,
            Double(prompt.count) * 1_000 / prefillMilliseconds
        ))

        var generated = [firstOutput]
        var decodeMilliseconds = 0.0
        while generated.count < 32,
              generated.last != GPTOSSTokenizer.returnID,
              generated.last != GPTOSSTokenizer.endOfTextID {
            let result = try backend.greedyNextToken(
                inputToken: generated.last!,
                model: model
            )
            generated.append(result.token)
            decodeMilliseconds += totalMilliseconds(result.metrics)
        }
        let measuredTokens = max(0, generated.count - 1)
        print("Generated IDs: \(generated.map(String.init).joined(separator: ","))")
        print("Generated text: \(try tokenizer.decode(generated, includeSpecialTokens: true))")
        if measuredTokens > 0 {
            print(String(
                format: "Recurrent decode: %.3f ms/token (%.3f token/s)",
                decodeMilliseconds / Double(measuredTokens),
                Double(measuredTokens) * 1_000 / decodeMilliseconds
            ))
        }
    }

    private static func totalMilliseconds(_ metrics: GPTOSSDecodeTokenZeroMetrics) -> Double {
        metrics.sharedMilliseconds + metrics.expertReadMilliseconds
            + metrics.expertComputeMilliseconds + metrics.outputHeadMilliseconds
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
}
