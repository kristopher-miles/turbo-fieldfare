import Foundation
import Metal

@main
struct GPTOSSKVMetalProbe {
    static let capacity = 130
    static let pairsPerHead = GPTOSS120BLayout.headDimension / 2

    static func main() throws {
        guard CommandLine.arguments.count == 2 else { throw ProbeError.usage }
        let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { throw ProbeError.noMetal }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: source, options: options)
        let rope = try pipeline("gptoss_rope_store_kv", library: library, device: device)
        let attention = try pipeline("gptoss_decode_attention", library: library, device: device)
        let sinks = (0..<GPTOSS120BLayout.numAttentionHeads).map {
            Quantization.bf16Bits(Float($0) * 0.001 - 0.03)
        }
        let sinkBuffer = device.makeBuffer(
            bytes: sinks,
            length: sinks.count * MemoryLayout<UInt16>.stride
        )!

        let sliding = try validate(
            window: GPTOSS120BLayout.slidingWindow,
            device: device,
            queue: queue,
            rope: rope,
            attention: attention,
            sinks: sinks,
            sinkBuffer: sinkBuffer
        )
        let full = try validate(
            window: capacity,
            device: device,
            queue: queue,
            rope: rope,
            attention: attention,
            sinks: sinks,
            sinkBuffer: sinkBuffer
        )
        let windowDifference = zip(sliding.output, full.output).map { abs($0 - $1) }.max()!
        print(String(format: "Position 129 sliding max abs error: %.9g", sliding.error))
        print(String(format: "Position 129 full max abs error: %.9g", full.error))
        print(String(format: "Sliding/full max difference: %.9g", windowDifference))
        guard sliding.error < 2e-5, full.error < 2e-5, windowDifference > 1e-6 else {
            throw ProbeError.mismatch
        }
    }

    private static func validate(
        window: Int,
        device: MTLDevice,
        queue: MTLCommandQueue,
        rope: MTLComputePipelineState,
        attention: MTLComputePipelineState,
        sinks: [UInt16],
        sinkBuffer: MTLBuffer
    ) throws -> (output: [Float], error: Float) {
        let qkvCount = GPTOSS120BLayout.attentionQKVDimension
        let kvCount = GPTOSS120BLayout.numKVHeads * capacity * 2
            * GPTOSS120BLayout.headDimension
        let qkv = device.makeBuffer(length: qkvCount * MemoryLayout<Float>.stride)!
        let kv = device.makeBuffer(length: kvCount * MemoryLayout<Float>.stride)!
        let output = device.makeBuffer(
            length: GPTOSS120BLayout.numAttentionHeads
                * GPTOSS120BLayout.headDimension * MemoryLayout<Float>.stride
        )!
        var cpuKV = [Float](repeating: 0, count: kvCount)
        var finalQ = [Float]()

        for position in 0..<capacity {
            let raw = deterministicQKV(position: position)
            let rotated = rotateAndStore(raw, position: position, kv: &cpuKV)
            if position + 1 == capacity { finalQ = rotated }
            raw.withUnsafeBytes {
                qkv.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            try encode(
                position: position,
                window: window,
                final: position + 1 == capacity,
                queue: queue,
                rope: rope,
                attention: attention,
                qkv: qkv,
                kv: kv,
                sinks: sinkBuffer,
                output: output
            )
        }

        let gpu = Array(UnsafeBufferPointer(
            start: output.contents().bindMemory(to: Float.self, capacity: finalQ.count),
            count: finalQ.count
        ))
        let cpu = referenceAttention(
            query: finalQ,
            kv: cpuKV,
            sinks: sinks,
            window: window
        )
        return (gpu, zip(gpu, cpu).map { abs($0 - $1) }.max()!)
    }

    private static func encode(
        position: Int,
        window: Int,
        final: Bool,
        queue: MTLCommandQueue,
        rope: MTLComputePipelineState,
        attention: MTLComputePipelineState,
        qkv: MTLBuffer,
        kv: MTLBuffer,
        sinks: MTLBuffer,
        output: MTLBuffer
    ) throws {
        guard let command = queue.makeCommandBuffer(),
              let encoder = command.makeComputeCommandEncoder() else { throw ProbeError.noMetal }
        var position = UInt32(position)
        var capacity = UInt32(capacity)
        encoder.setComputePipelineState(rope)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(kv, offset: 0, index: 1)
        encoder.setBytes(&position, length: 4, index: 2)
        encoder.setBytes(&capacity, length: 4, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: 72 * pairsPerHead, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        if final {
            var window = UInt32(window)
            encoder.setComputePipelineState(attention)
            encoder.setBuffer(qkv, offset: 0, index: 0)
            encoder.setBuffer(kv, offset: 0, index: 1)
            encoder.setBuffer(sinks, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            encoder.setBytes(&position, length: 4, index: 4)
            encoder.setBytes(&capacity, length: 4, index: 5)
            encoder.setBytes(&window, length: 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: GPTOSS120BLayout.numKVHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
    }

    private static func deterministicQKV(position: Int) -> [Float] {
        (0..<GPTOSS120BLayout.attentionQKVDimension).map {
            sin(Float($0) * 0.017 + Float(position) * 0.11) * 0.125
                + cos(Float($0) * 0.007 - Float(position) * 0.03) * 0.0625
        }
    }

    private static func rotateAndStore(
        _ raw: [Float],
        position: Int,
        kv: inout [Float]
    ) -> [Float] {
        var qkv = raw
        for head in 0..<72 {
            for pair in 0..<pairsPerHead {
                let frequency = ropeFrequency(pair)
                let angle = Float(position) * frequency
                let scale: Float = 1.3465736
                let cosine = cos(angle) * scale
                let sine = sin(angle) * scale
                let index = head * 64 + pair * 2
                let real = raw[index]
                let imaginary = raw[index + 1]
                qkv[index] = real * cosine - imaginary * sine
                qkv[index + 1] = real * sine + imaginary * cosine
                if head >= 64 {
                    let kvHead = head - 64
                    let cache = (kvHead * capacity + position) * 128
                    kv[cache + pair * 2] = qkv[index]
                    kv[cache + pair * 2 + 1] = qkv[index + 1]
                    let value = (72 + kvHead) * 64 + pair * 2
                    kv[cache + 64 + pair * 2] = raw[value]
                    kv[cache + 64 + pair * 2 + 1] = raw[value + 1]
                }
            }
        }
        return Array(qkv.prefix(64 * 64))
    }

    private static func ropeFrequency(_ pair: Int) -> Float {
        let base = exp(Float(pair) * (-log(150_000) / 32))
        let alpha = min(1, max(0, Float(pair) * 0.1074663 - 0.8697008))
        return base + (base * 0.03125 - base) * alpha
    }

    private static func referenceAttention(
        query: [Float],
        kv: [Float],
        sinks: [UInt16],
        window: Int
    ) -> [Float] {
        var output = [Float](repeating: 0, count: query.count)
        let start = capacity > window ? capacity - window : 0
        for head in 0..<64 {
            let kvHead = head / 8
            var scores = [Quantization.bf16ToFloat(sinks[head])]
            for token in start..<capacity {
                let cache = (kvHead * capacity + token) * 128
                var score: Float = 0
                for channel in 0..<64 {
                    score += query[head * 64 + channel] * kv[cache + channel]
                }
                scores.append(score)
            }
            let maximum = scores.max()!
            let scales = scores.map { exp($0 - maximum) }
            let denominator = scales.reduce(0, +)
            for token in start..<capacity {
                let cache = (kvHead * capacity + token) * 128
                let scale = scales[token - start + 1] / denominator
                for channel in 0..<64 {
                    output[head * 64 + channel] += kv[cache + 64 + channel] * scale
                }
            }
        }
        return output
    }

    private static func pipeline(
        _ name: String,
        library: MTLLibrary,
        device: MTLDevice
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw ProbeError.missingKernel(name)
        }
        return try device.makeComputePipelineState(function: function)
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
    case missingKernel(String)
    case mismatch
}
