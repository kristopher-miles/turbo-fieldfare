import Foundation
import Metal

@main
struct GPTOSSSharedMetalProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else { throw ProbeError.usage }
        let shader = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        let shared = try Data(
            contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]),
            options: .mappedIfSafe
        )
        guard shared.count == GPTOSS120BLayout.perLayerSharedBytes else {
            throw ProbeError.invalidSharedSize(shared.count)
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw ProbeError.noMetal
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: shader, options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw ProbeError.missingKernel(name)
            }
            return try device.makeComputePipelineState(function: function)
        }
        let rmsnorm = try pipeline("gptoss_bf16_rmsnorm")
        let matvec = try pipeline("gptoss_bf16_matvec")
        let attentionKernel = try pipeline("gptoss_decode_attention_token_zero")
        let add = try pipeline("gptoss_add_vectors")

        let input = (0..<GPTOSS120BLayout.hiddenSize).map {
            sin(Float($0) * 0.013) * 0.125 + cos(Float($0) * 0.007) * 0.0625
        }
        let cpu = GPTOSSOneLayerReference.route(input: input, sharedWeights: shared)
        let inputBuffer = device.makeBuffer(
            bytes: input,
            length: input.count * MemoryLayout<Float>.stride
        )!
        let sharedBuffer = shared.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: shared.count)
        }!
        func floats(_ count: Int) -> MTLBuffer {
            device.makeBuffer(length: count * MemoryLayout<Float>.stride)!
        }
        let attentionInput = floats(GPTOSS120BLayout.hiddenSize)
        let qkv = floats(GPTOSS120BLayout.attentionQKVDimension)
        let attention = floats(GPTOSS120BLayout.numAttentionHeads * GPTOSS120BLayout.headDimension)
        let attentionOutput = floats(GPTOSS120BLayout.hiddenSize)
        let postAttention = floats(GPTOSS120BLayout.hiddenSize)
        let normalizedMLPInput = floats(GPTOSS120BLayout.hiddenSize)
        let routerLogits = floats(GPTOSS120BLayout.numExperts)

        func execute() throws -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            guard let commandBuffer = queue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw ProbeError.noMetal
            }
            encodeRMSNorm(
                encoder: encoder,
                pipeline: rmsnorm,
                input: inputBuffer,
                gain: sharedBuffer,
                gainOffset: GPTOSS120BLayout.attentionNormOffset,
                output: attentionInput
            )
            encodeMatVec(
                encoder: encoder,
                pipeline: matvec,
                input: attentionInput,
                weights: sharedBuffer,
                weightOffset: GPTOSS120BLayout.attentionQKVWeightOffset,
                biasOffset: GPTOSS120BLayout.attentionQKVBiasOffset,
                output: qkv,
                rows: GPTOSS120BLayout.attentionQKVDimension,
                columns: GPTOSS120BLayout.hiddenSize
            )
            encoder.setComputePipelineState(attentionKernel)
            encoder.setBuffer(qkv, offset: 0, index: 0)
            encoder.setBuffer(
                sharedBuffer,
                offset: GPTOSS120BLayout.attentionSinkOffset,
                index: 1
            )
            encoder.setBuffer(attention, offset: 0, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: GPTOSS120BLayout.numAttentionHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            encodeMatVec(
                encoder: encoder,
                pipeline: matvec,
                input: attention,
                weights: sharedBuffer,
                weightOffset: GPTOSS120BLayout.attentionOutputWeightOffset,
                biasOffset: GPTOSS120BLayout.attentionOutputBiasOffset,
                output: attentionOutput,
                rows: GPTOSS120BLayout.hiddenSize,
                columns: GPTOSS120BLayout.numAttentionHeads * GPTOSS120BLayout.headDimension
            )
            encodeAdd(
                encoder: encoder,
                pipeline: add,
                left: inputBuffer,
                right: attentionOutput,
                output: postAttention
            )
            encodeRMSNorm(
                encoder: encoder,
                pipeline: rmsnorm,
                input: postAttention,
                gain: sharedBuffer,
                gainOffset: GPTOSS120BLayout.mlpNormOffset,
                output: normalizedMLPInput
            )
            encodeMatVec(
                encoder: encoder,
                pipeline: matvec,
                input: normalizedMLPInput,
                weights: sharedBuffer,
                weightOffset: GPTOSS120BLayout.routerWeightOffset,
                biasOffset: GPTOSS120BLayout.routerBiasOffset,
                output: routerLogits,
                rows: GPTOSS120BLayout.numExperts,
                columns: GPTOSS120BLayout.hiddenSize
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        }

        _ = try execute()
        var samples = try (0..<20).map { _ in try execute() }
        samples.sort()
        let gpuPostAttention = read(postAttention, count: GPTOSS120BLayout.hiddenSize)
        let gpuNormalized = read(normalizedMLPInput, count: GPTOSS120BLayout.hiddenSize)
        let logits = read(routerLogits, count: GPTOSS120BLayout.numExperts)
        let ids = logits.indices.sorted {
            logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1]
        }.prefix(GPTOSS120BLayout.topKExperts)
        let maximum = ids.map { logits[$0] }.max()!
        let unnormalized = ids.map { exp(logits[$0] - maximum) }
        let denominator = unnormalized.reduce(0, +)
        let weights = unnormalized.map { $0 / denominator }

        report(name: "post-attention", gpu: gpuPostAttention, cpu: cpu.postAttention)
        report(name: "normalized MLP input", gpu: gpuNormalized, cpu: cpu.normalizedMLPInput)
        print(String(format: "Metal shared path median: %.3f ms", samples[samples.count / 2]))
        print("CPU experts: \(cpu.expertIDs.map(String.init).joined(separator: ","))")
        print("GPU experts: \(ids.map(String.init).joined(separator: ","))")
        print("CPU weights: \(cpu.expertWeights.map { String(format: "%.9g", $0) }.joined(separator: ","))")
        print("GPU weights: \(weights.map { String(format: "%.9g", $0) }.joined(separator: ","))")
        guard Array(ids) == cpu.expertIDs else { throw ProbeError.routeMismatch }
    }

    private static func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        input: MTLBuffer,
        gain: MTLBuffer,
        gainOffset: Int,
        output: MTLBuffer
    ) {
        var vectorCount = UInt32(GPTOSS120BLayout.hiddenSize / 4)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(gain, offset: gainOffset, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&vectorCount, length: MemoryLayout<UInt32>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1)
        )
    }

    private static func encodeMatVec(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        input: MTLBuffer,
        weights: MTLBuffer,
        weightOffset: Int,
        biasOffset: Int,
        output: MTLBuffer,
        rows: Int,
        columns: Int
    ) {
        var rowCount = UInt32(rows)
        var columnVectors = UInt32(columns / 4)
        let simdgroups = 8
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weights, offset: weightOffset, index: 1)
        encoder.setBuffer(weights, offset: biasOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&columnVectors, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + simdgroups - 1) / simdgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroups * 32, height: 1, depth: 1)
        )
    }

    private static func encodeAdd(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        left: MTLBuffer,
        right: MTLBuffer,
        output: MTLBuffer
    ) {
        var count = UInt32(GPTOSS120BLayout.hiddenSize)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(left, offset: 0, index: 0)
        encoder.setBuffer(right, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: Int(count), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private static func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(
            start: buffer.contents().bindMemory(to: Float.self, capacity: count),
            count: count
        ))
    }

    private static func report(name: String, gpu: [Float], cpu: [Float]) {
        let errors = zip(gpu, cpu).map { abs($0 - $1) }
        let rmse = sqrt(errors.reduce(0) { $0 + $1 * $1 } / Float(errors.count))
        print(String(format: "%@ max abs error: %.9g", name, errors.max()!))
        print(String(format: "%@ RMSE: %.9g", name, rmse))
    }
}

private enum ProbeError: Error {
    case usage
    case invalidSharedSize(Int)
    case noMetal
    case missingKernel(String)
    case routeMismatch
}
