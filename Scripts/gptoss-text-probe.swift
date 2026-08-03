import Darwin
import Foundation
import Metal

@main
struct GPTOSSTextProbe {
    static func main() throws {
        guard (3...4).contains(CommandLine.arguments.count) else { throw ProbeError.usage }
        let shaderPath = CommandLine.arguments[1]
        let shaderAttributes = try FileManager.default.attributesOfItem(atPath: shaderPath)
        guard let shaderSize = shaderAttributes[.size] as? NSNumber,
              shaderSize.intValue <= 16 * 1_024 * 1_024 else {
            throw ProbeError.invalidShaderPath(shaderPath)
        }
        let shader = try String(contentsOfFile: shaderPath, encoding: .utf8)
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
        let targetPromptTokens = ProcessInfo.processInfo.environment["GPTOSS_PROMPT_TOKENS"]
            .flatMap(Int.init)
        let prompt = try makePrompt(
            tokenizer: tokenizer,
            system: system,
            user: user,
            targetTokens: targetPromptTokens
        )
        print("Harmony prompt tokens: \(prompt.count)")
        print("Harmony prompt: \(try tokenizer.decode(prompt, includeSpecialTokens: true))")

        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { throw ProbeError.noMetal }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: shader, options: options)
        let expertSlots = ProcessInfo.processInfo.environment["GPTOSS_EXPERT_SLOTS"]
            .flatMap(Int.init) ?? 12
        let cachePolicy = ProcessInfo.processInfo.environment["GPTOSS_CACHE_POLICY"]
            .flatMap(ExpertCachePolicy.init(rawValue:)) ?? .lfu
        let model = try GPTOSSMetalModelFile(
            path: modelPath,
            device: device,
            slotsPerLayer: expertSlots,
            cachePolicy: cachePolicy
        )
        print("Expert cache: \(expertSlots) slots/layer, \(cachePolicy.rawValue)")
        let activeExperts = ProcessInfo.processInfo.environment["GPTOSS_ACTIVE_EXPERTS"]
            .flatMap(Int.init) ?? GPTOSS120BLayout.topKExperts
        print("Active experts/token: \(activeExperts)")
        let maxKVTokens = ProcessInfo.processInfo.environment["GPTOSS_MAX_KV_TOKENS"]
            .flatMap(Int.init) ?? max(512, prompt.count + 32)
        let kvPrecision = ProcessInfo.processInfo.environment["GPTOSS_KV_PRECISION"]
            .flatMap(GPTOSSKVPrecision.init(rawValue:)) ?? .float32
        let backend = try GPTOSSDecodeTokenZeroBackend(
            device: device,
            queue: queue,
            library: library,
            maxKVTokens: maxKVTokens,
            activeExpertCount: activeExperts,
            kvPrecision: kvPrecision
        )
        print(String(
            format: "KV cache: %d tokens, %@, %.3f GiB",
            maxKVTokens,
            kvPrecision.rawValue,
            Double(backend.kvCacheBytes) / 1_073_741_824
        ))

        backend.reset()
        var firstOutput = 0
        var prefillMetrics = GPTOSSDecodeTokenZeroMetrics()
        let evaluateEveryPromptHead = ProcessInfo.processInfo.environment[
            "GPTOSS_PREFILL_ALL_HEADS"
        ] == "1"
        if evaluateEveryPromptHead {
            for (index, token) in prompt.enumerated() {
                let result = try backend.greedyNextToken(inputToken: token, model: model)
                firstOutput = result.token
                accumulate(result.metrics, into: &prefillMetrics)
                printProgress(index + 1, total: prompt.count, metrics: prefillMetrics)
            }
        } else {
            for (index, token) in prompt.dropLast().enumerated() {
                accumulate(
                    try backend.consumeNextToken(inputToken: token, model: model),
                    into: &prefillMetrics
                )
                printProgress(index + 1, total: prompt.count, metrics: prefillMetrics)
            }
            let result = try backend.greedyNextToken(inputToken: prompt.last!, model: model)
            firstOutput = result.token
            accumulate(result.metrics, into: &prefillMetrics)
        }
        let prefillMilliseconds = totalMilliseconds(prefillMetrics)
        print("Prefill output heads: \(evaluateEveryPromptHead ? prompt.count : 1)")
        print(String(
            format: "Sequential prefill: %.3f ms (%.3f token/s)",
            prefillMilliseconds,
            Double(prompt.count) * 1_000 / prefillMilliseconds
        ))
        printBreakdown(prefillMetrics)

        model.resetExpertCacheHistory()
        var generated = [firstOutput]
        var decodeMilliseconds = 0.0
        var decodeMetrics = GPTOSSDecodeTokenZeroMetrics()
        let benchmarkDecodeTokens = ProcessInfo.processInfo.environment[
            "GPTOSS_DECODE_TOKENS"
        ].flatMap(Int.init)
        let generatedTokenLimit = benchmarkDecodeTokens ?? 32
        while generated.count < generatedTokenLimit,
              benchmarkDecodeTokens != nil
                || (generated.last != GPTOSSTokenizer.returnID
                    && generated.last != GPTOSSTokenizer.endOfTextID) {
            let result = try backend.greedyNextToken(
                inputToken: generated.last!,
                model: model
            )
            generated.append(result.token)
            decodeMilliseconds += totalMilliseconds(result.metrics)
            accumulate(result.metrics, into: &decodeMetrics)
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
            print(String(
                format: "Recurrent breakdown/token: shared %.3f ms, expert reads %.3f ms, expert compute %.3f ms, output head %.3f ms",
                decodeMetrics.sharedMilliseconds / Double(measuredTokens),
                decodeMetrics.expertReadMilliseconds / Double(measuredTokens),
                decodeMetrics.expertComputeMilliseconds / Double(measuredTokens),
                decodeMetrics.outputHeadMilliseconds / Double(measuredTokens)
            ))
            print(String(
                format: "Recurrent expert cache: %d hits, %d misses, %.3f GiB read",
                decodeMetrics.expertCacheHits,
                decodeMetrics.expertCacheMisses,
                Double(decodeMetrics.expertBytesRead) / 1_073_741_824
            ))
        }
    }

    private static func totalMilliseconds(_ metrics: GPTOSSDecodeTokenZeroMetrics) -> Double {
        metrics.sharedMilliseconds + metrics.expertReadMilliseconds
            + metrics.expertComputeMilliseconds + metrics.outputHeadMilliseconds
    }

    private static func makePrompt(
        tokenizer: GPTOSSTokenizer,
        system: String,
        user: String,
        targetTokens: Int?
    ) throws -> [Int] {
        guard let targetTokens else {
            return try tokenizer.harmonyPrompt(system: system, user: user)
        }
        let framing = try tokenizer.harmonyPrompt(system: system, userTokens: [])
        guard targetTokens >= framing.count else {
            throw ProbeError.invalidPromptTarget(targetTokens)
        }
        let needed = targetTokens - framing.count
        let paragraph = """
        Analyze the design of a local mixture-of-experts inference runtime on Apple silicon. Compare bounded expert caching, direct storage reads, Metal compute scheduling, prompt processing, and memory pressure. Explain which measurements would distinguish useful caching from page-cache artifacts, and identify the smallest optimization that preserves numerical behavior. Include concrete observations about latency, throughput, cache misses, bytes read, and peak memory, then summarize the tradeoffs for an engineer choosing a deployment configuration.
        """
        var text = user
        var tokens = try tokenizer.encode(text)
        var section = 1
        while tokens.count < needed {
            text += "\n\nSection \(section). \(paragraph)"
            tokens = try tokenizer.encode(text)
            section += 1
        }
        let prompt = try tokenizer.harmonyPrompt(
            system: system,
            userTokens: Array(tokens.prefix(needed))
        )
        precondition(prompt.count == targetTokens)
        return prompt
    }

    private static func accumulate(
        _ metrics: GPTOSSDecodeTokenZeroMetrics,
        into total: inout GPTOSSDecodeTokenZeroMetrics
    ) {
        total.sharedMilliseconds += metrics.sharedMilliseconds
        total.expertReadMilliseconds += metrics.expertReadMilliseconds
        total.expertComputeMilliseconds += metrics.expertComputeMilliseconds
        total.outputHeadMilliseconds += metrics.outputHeadMilliseconds
        total.expertCacheHits += metrics.expertCacheHits
        total.expertCacheMisses += metrics.expertCacheMisses
        total.expertBytesRead &+= metrics.expertBytesRead
    }

    private static func printBreakdown(_ metrics: GPTOSSDecodeTokenZeroMetrics) {
        print(String(
            format: "Prefill breakdown: shared %.3f ms, expert reads %.3f ms, expert compute %.3f ms, output head %.3f ms",
            metrics.sharedMilliseconds,
            metrics.expertReadMilliseconds,
            metrics.expertComputeMilliseconds,
            metrics.outputHeadMilliseconds
        ))
        print(String(
            format: "Prefill expert cache: %d hits, %d misses, %.3f GiB read",
            metrics.expertCacheHits,
            metrics.expertCacheMisses,
            Double(metrics.expertBytesRead) / 1_073_741_824
        ))
    }

    private static func printProgress(
        _ completed: Int,
        total: Int,
        metrics: GPTOSSDecodeTokenZeroMetrics
    ) {
        guard completed.isMultiple(of: 128), completed < total else { return }
        print(String(
            format: "Prefill progress: %d/%d tokens, %.3f token/s, %d misses",
            completed,
            total,
            Double(completed) * 1_000 / totalMilliseconds(metrics),
            metrics.expertCacheMisses
        ))
        fflush(stdout)
    }
}

private enum ProbeError: Error {
    case usage
    case invalidShaderPath(String)
    case noMetal
    case invalidPromptTarget(Int)
}
