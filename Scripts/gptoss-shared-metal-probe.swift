import Foundation
import Metal

@main
struct GPTOSSSharedMetalProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 || CommandLine.arguments.count == 7 else {
            throw ProbeError.usage
        }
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

        if CommandLine.arguments.count == 7 {
            try runExperts(
                arguments: CommandLine.arguments.dropFirst(3),
                device: device,
                queue: queue,
                library: library,
                normalizedInput: normalizedMLPInput,
                postAttention: postAttention,
                sharedWeights: shared,
                input: input,
                expertIDs: Array(ids),
                expertWeights: weights
            )
        }
    }

    private static func runExperts(
        arguments: ArraySlice<String>,
        device: MTLDevice,
        queue: MTLCommandQueue,
        library: MTLLibrary,
        normalizedInput: MTLBuffer,
        postAttention: MTLBuffer,
        sharedWeights: Data,
        input: [Float],
        expertIDs: [Int],
        expertWeights: [Float]
    ) throws {
        var streamers: [PreadExpertStreamer] = []
        var buffers: [Int: MTLBuffer] = [:]
        var data: [Int: Data] = [:]
        for argument in arguments {
            let parts = argument.split(separator: ":", maxSplits: 1)
            guard parts.count == 2, let expertID = Int(parts[0]) else {
                throw ProbeError.usage
            }
            let path = String(parts[1])
            let weights = try Data(
                contentsOf: URL(fileURLWithPath: path),
                options: .mappedIfSafe
            )
            guard weights.count == GPTOSS120BLayout.expertBytes else {
                throw ProbeError.invalidExpertSize(weights.count)
            }
            let streamer = try PreadExpertStreamer(
                layout: StreamLayout(
                    path: path,
                    streamOffset: 0,
                    streamSize: UInt64(weights.count),
                    expertsPerLayer: 1,
                    expertStride: UInt64(weights.count)
                ),
                device: device,
                slotCount: 1
            )
            streamers.append(streamer)
            buffers[expertID] = try streamer.loadExpert(layer: 0, expert: 0).buffer
            data[expertID] = weights
        }
        guard Set(buffers.keys) == Set(expertIDs) else { throw ProbeError.routeMismatch }
        _ = streamers

        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw ProbeError.missingKernel(name)
            }
            return try device.makeComputePipelineState(function: function)
        }
        let swiglu = try pipeline("gptoss_mxfp4_swiglu")
        let down = try pipeline("gptoss_mxfp4_down")
        let accumulate = try pipeline("gptoss_weighted_accumulate")
        let add = try pipeline("gptoss_add_vectors")
        let intermediate = device.makeBuffer(
            length: GPTOSS120BLayout.intermediateSize * MemoryLayout<Float>.stride
        )!
        let expertOutput = device.makeBuffer(
            length: GPTOSS120BLayout.hiddenSize * MemoryLayout<Float>.stride
        )!
        let mixture = device.makeBuffer(
            length: GPTOSS120BLayout.hiddenSize * MemoryLayout<Float>.stride
        )!
        let finalOutput = device.makeBuffer(
            length: GPTOSS120BLayout.hiddenSize * MemoryLayout<Float>.stride
        )!

        func execute() throws -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            guard let commandBuffer = queue.makeCommandBuffer() else { throw ProbeError.noMetal }
            for rank in expertIDs.indices {
                let expert = buffers[expertIDs[rank]]!
                try encodeExpert(
                    commandBuffer: commandBuffer,
                    swiglu: swiglu,
                    down: down,
                    input: normalizedInput,
                    expert: expert,
                    intermediate: intermediate,
                    output: expertOutput
                )
                guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    throw ProbeError.noMetal
                }
                var weight = expertWeights[rank]
                var replace = UInt32(rank == 0 ? 1 : 0)
                encoder.setComputePipelineState(accumulate)
                encoder.setBuffer(expertOutput, offset: 0, index: 0)
                encoder.setBuffer(mixture, offset: 0, index: 1)
                encoder.setBytes(&weight, length: MemoryLayout<Float>.stride, index: 2)
                encoder.setBytes(&replace, length: MemoryLayout<UInt32>.stride, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: GPTOSS120BLayout.hiddenSize, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                encoder.endEncoding()
            }
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw ProbeError.noMetal
            }
            encodeAdd(
                encoder: encoder,
                pipeline: add,
                left: postAttention,
                right: mixture,
                output: finalOutput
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
        let gpu = read(finalOutput, count: GPTOSS120BLayout.hiddenSize)
        let cpu = GPTOSSOneLayerReference.run(
            input: input,
            sharedWeights: sharedWeights,
            experts: data
        )
        report(name: "full layer", gpu: gpu, cpu: cpu)
        print(String(format: "Metal four-expert path median: %.3f ms", samples[samples.count / 2]))
        print("Full output[0..<8]: \(gpu.prefix(8).map { String(format: "%.9g", $0) }.joined(separator: ","))")
    }

    private static func encodeExpert(
        commandBuffer: MTLCommandBuffer,
        swiglu: MTLComputePipelineState,
        down: MTLComputePipelineState,
        input: MTLBuffer,
        expert: MTLBuffer,
        intermediate: MTLBuffer,
        output: MTLBuffer
    ) throws {
        let downOffset = GPTOSS120BLayout.swigluBlockBytes
            + GPTOSS120BLayout.swigluScaleBytes
            + GPTOSS120BLayout.swigluBiasBytes
        try encodeExpertProjection(
            commandBuffer: commandBuffer,
            pipeline: swiglu,
            input: input,
            expert: expert,
            blockOffset: 0,
            scaleOffset: GPTOSS120BLayout.swigluBlockBytes,
            biasOffset: GPTOSS120BLayout.swigluBlockBytes
                + GPTOSS120BLayout.swigluScaleBytes,
            output: intermediate,
            threadgroups: GPTOSS120BLayout.intermediateSize / 4
        )
        try encodeExpertProjection(
            commandBuffer: commandBuffer,
            pipeline: down,
            input: intermediate,
            expert: expert,
            blockOffset: downOffset,
            scaleOffset: downOffset + GPTOSS120BLayout.downBlockBytes,
            biasOffset: downOffset + GPTOSS120BLayout.downBlockBytes
                + GPTOSS120BLayout.downScaleBytes,
            output: output,
            threadgroups: GPTOSS120BLayout.hiddenSize / 8
        )
    }

    private static func encodeExpertProjection(
        commandBuffer: MTLCommandBuffer,
        pipeline: MTLComputePipelineState,
        input: MTLBuffer,
        expert: MTLBuffer,
        blockOffset: Int,
        scaleOffset: Int,
        biasOffset: Int,
        output: MTLBuffer,
        threadgroups: Int
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw ProbeError.noMetal
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(expert, offset: blockOffset, index: 1)
        encoder.setBuffer(expert, offset: scaleOffset, index: 2)
        encoder.setBuffer(expert, offset: biasOffset, index: 3)
        encoder.setBuffer(output, offset: 0, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: threadgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        encoder.endEncoding()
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
    case invalidExpertSize(Int)
    case noMetal
    case missingKernel(String)
    case routeMismatch
}
