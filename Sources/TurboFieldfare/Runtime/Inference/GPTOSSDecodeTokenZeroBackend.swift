import Foundation
import Metal

public struct GPTOSSDecodeTokenZeroMetrics: Sendable {
    public var sharedMilliseconds: Double = 0
    public var expertReadMilliseconds: Double = 0
    public var expertComputeMilliseconds: Double = 0
    public var outputHeadMilliseconds: Double = 0
    public var expertCacheHits: Int = 0
    public var expertCacheMisses: Int = 0
    public var expertBytesRead: UInt64 = 0
}

public enum GPTOSSKVPrecision: String, Sendable {
    case float16
    case float32

    var bytesPerElement: Int {
        switch self {
        case .float16: MemoryLayout<Float16>.stride
        case .float32: MemoryLayout<Float>.stride
        }
    }
}

/// Decode-only GPT-OSS research backend with a bounded configurable-precision KV cache.
public final class GPTOSSDecodeTokenZeroBackend {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let rmsnorm: MTLComputePipelineState
    private let matvec: MTLComputePipelineState
    private let rope: MTLComputePipelineState
    private let attention: MTLComputePipelineState
    private let add: MTLComputePipelineState
    private let swiglu: MTLComputePipelineState
    private let down: MTLComputePipelineState
    private let accumulate: MTLComputePipelineState

    private let attentionInput: MTLBuffer
    private let qkv: MTLBuffer
    private let attentionOutput: MTLBuffer
    private let projectedAttention: MTLBuffer
    private let postAttention: MTLBuffer
    private let normalizedMLPInput: MTLBuffer
    private let routerLogits: MTLBuffer
    private let intermediate: MTLBuffer
    private let expertOutput: MTLBuffer
    private let mixture: MTLBuffer
    private let layerOutput: MTLBuffer
    private let tokenInput: MTLBuffer
    private let finalNormalized: MTLBuffer
    private let logits: MTLBuffer
    private let outputBias: MTLBuffer
    private let kvCache: MTLBuffer
    private let maxKVTokens: Int
    private let kvFloatsPerLayer: Int
    private let kvBytesPerElement: Int
    private let activeExpertCount: Int
    private var nextPosition = 0

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue,
        library: MTLLibrary,
        maxKVTokens: Int = 4_096,
        activeExpertCount: Int = GPTOSS120BLayout.topKExperts,
        kvPrecision: GPTOSSKVPrecision = .float32
    ) throws {
        guard (1...GPTOSS120BLayout.maxContextLength).contains(maxKVTokens) else {
            throw GPTOSSDecodeTokenZeroError.invalidMaxKVTokens(maxKVTokens)
        }
        guard (3...GPTOSS120BLayout.topKExperts).contains(activeExpertCount) else {
            throw GPTOSSDecodeTokenZeroError.invalidActiveExpertCount(activeExpertCount)
        }
        self.device = device
        self.queue = queue
        self.maxKVTokens = maxKVTokens
        self.activeExpertCount = activeExpertCount
        kvBytesPerElement = kvPrecision.bytesPerElement
        let floatsPerLayer = GPTOSS120BLayout.numKVHeads * maxKVTokens * 2
            * GPTOSS120BLayout.headDimension
        kvFloatsPerLayer = floatsPerLayer
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw GPTOSSDecodeTokenZeroError.missingKernel(name)
            }
            return try device.makeComputePipelineState(function: function)
        }
        rmsnorm = try pipeline("gptoss_bf16_rmsnorm")
        matvec = try pipeline("gptoss_bf16_matvec")
        rope = try pipeline(
            kvPrecision == .float16 ? "gptoss_rope_store_kv_fp16" : "gptoss_rope_store_kv"
        )
        attention = try pipeline(
            kvPrecision == .float16
                ? "gptoss_decode_attention_fp16"
                : "gptoss_decode_attention"
        )
        add = try pipeline("gptoss_add_vectors")
        swiglu = try pipeline("gptoss_mxfp4_swiglu")
        down = try pipeline("gptoss_mxfp4_down")
        accumulate = try pipeline("gptoss_weighted_accumulate")

        func floats(_ count: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: count * MemoryLayout<Float>.stride) else {
                throw GPTOSSDecodeTokenZeroError.bufferAllocation
            }
            return buffer
        }
        attentionInput = try floats(GPTOSS120BLayout.hiddenSize)
        qkv = try floats(GPTOSS120BLayout.attentionQKVDimension)
        attentionOutput = try floats(
            GPTOSS120BLayout.numAttentionHeads * GPTOSS120BLayout.headDimension
        )
        projectedAttention = try floats(GPTOSS120BLayout.hiddenSize)
        postAttention = try floats(GPTOSS120BLayout.hiddenSize)
        normalizedMLPInput = try floats(GPTOSS120BLayout.hiddenSize)
        routerLogits = try floats(GPTOSS120BLayout.numExperts)
        intermediate = try floats(GPTOSS120BLayout.intermediateSize)
        expertOutput = try floats(GPTOSS120BLayout.hiddenSize)
        mixture = try floats(GPTOSS120BLayout.hiddenSize)
        layerOutput = try floats(GPTOSS120BLayout.hiddenSize)
        tokenInput = try floats(GPTOSS120BLayout.hiddenSize)
        finalNormalized = try floats(GPTOSS120BLayout.hiddenSize)
        logits = try floats(GPTOSS120BLayout.metalVocabularySize)
        guard let outputBias = device.makeBuffer(
            length: GPTOSS120BLayout.metalVocabularySize * MemoryLayout<UInt16>.stride
        ) else {
            throw GPTOSSDecodeTokenZeroError.bufferAllocation
        }
        memset(outputBias.contents(), 0, outputBias.length)
        self.outputBias = outputBias
        guard let kvCache = device.makeBuffer(
            length: GPTOSS120BLayout.numLayers * floatsPerLayer * kvBytesPerElement,
            options: .storageModePrivate
        ) else {
            throw GPTOSSDecodeTokenZeroError.bufferAllocation
        }
        self.kvCache = kvCache
    }

    public var kvCacheBytes: Int { kvCache.length }

    public func reset() {
        nextPosition = 0
    }

    public func decode(
        input: [Float],
        model: GPTOSSMetalModelFile
    ) throws -> (output: [Float], metrics: GPTOSSDecodeTokenZeroMetrics) {
        reset()
        return try decodeNext(input: input, model: model)
    }

    public func decodeNext(
        input: [Float],
        model: GPTOSSMetalModelFile
    ) throws -> (output: [Float], metrics: GPTOSSDecodeTokenZeroMetrics) {
        guard input.count == GPTOSS120BLayout.hiddenSize else {
            throw GPTOSSDecodeTokenZeroError.invalidInput(input.count)
        }
        _ = input.withUnsafeBytes { bytes in
            memcpy(tokenInput.contents(), bytes.baseAddress!, bytes.count)
        }
        let decoded = try decodeNext(input: tokenInput, model: model)
        let pointer = decoded.output.contents().bindMemory(
            to: Float.self,
            capacity: GPTOSS120BLayout.hiddenSize
        )
        return (
            Array(UnsafeBufferPointer(start: pointer, count: GPTOSS120BLayout.hiddenSize)),
            decoded.metrics
        )
    }

    /// Advances the recurrent state without evaluating the output head.
    public func consumeNextToken(
        inputToken: Int,
        model: GPTOSSMetalModelFile
    ) throws -> GPTOSSDecodeTokenZeroMetrics {
        try loadEmbedding(inputToken, model: model)
        return try decodeNext(input: tokenInput, model: model).metrics
    }

    private func decodeNext(
        input: MTLBuffer,
        model: GPTOSSMetalModelFile
    ) throws -> (output: MTLBuffer, metrics: GPTOSSDecodeTokenZeroMetrics) {
        guard nextPosition < maxKVTokens else {
            throw GPTOSSDecodeTokenZeroError.kvCacheFull(maxKVTokens)
        }
        let position = nextPosition
        var current = input
        var metrics = GPTOSSDecodeTokenZeroMetrics()
        for layer in 0..<GPTOSS120BLayout.numLayers {
            let sharedStart = DispatchTime.now().uptimeNanoseconds
            try encodeShared(
                input: current,
                weights: model.commonWeights,
                layer: layer,
                position: position
            )
            metrics.sharedMilliseconds += milliseconds(since: sharedStart)

            let route = routedExperts()
            let readStart = DispatchTime.now().uptimeNanoseconds
            let expertLoad = try model.loadExpertsWithMetrics(
                layer: layer,
                expertIDs: route.ids
            )
            metrics.expertReadMilliseconds += milliseconds(since: readStart)
            metrics.expertCacheHits += expertLoad.cacheHits
            metrics.expertCacheMisses += expertLoad.cacheMisses
            metrics.expertBytesRead &+= expertLoad.bytesRead

            let computeStart = DispatchTime.now().uptimeNanoseconds
            try encodeExperts(experts: expertLoad.buffers, weights: route.weights)
            metrics.expertComputeMilliseconds += milliseconds(since: computeStart)
            current = layerOutput
        }
        nextPosition += 1
        return (current, metrics)
    }

    public func greedyToken(
        inputToken: Int,
        model: GPTOSSMetalModelFile
    ) throws -> (token: Int, metrics: GPTOSSDecodeTokenZeroMetrics) {
        reset()
        return try greedyNextToken(inputToken: inputToken, model: model)
    }

    public func greedyNextToken(
        inputToken: Int,
        model: GPTOSSMetalModelFile
    ) throws -> (token: Int, metrics: GPTOSSDecodeTokenZeroMetrics) {
        guard (0..<GPTOSS120BLayout.metalVocabularySize).contains(inputToken) else {
            throw GPTOSSDecodeTokenZeroError.invalidToken(inputToken)
        }
        try loadEmbedding(inputToken, model: model)
        var decoded = try decodeNext(input: tokenInput, model: model)
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw GPTOSSDecodeTokenZeroError.commandEncoding
        }
        let start = DispatchTime.now().uptimeNanoseconds
        encodeRMSNorm(
            encoder: encoder,
            input: decoded.output,
            gain: model.commonWeights,
            gainOffset: GPTOSS120BLayout.metalFinalNormOffset,
            output: finalNormalized
        )
        encodeMatVec(
            encoder: encoder,
            input: finalNormalized,
            weights: model.commonWeights,
            weightOffset: GPTOSS120BLayout.metalOutputHeadOffset,
            bias: outputBias,
            biasOffset: 0,
            output: logits,
            rows: GPTOSS120BLayout.metalVocabularySize,
            columns: GPTOSS120BLayout.hiddenSize
        )
        encoder.endEncoding()
        try complete(commandBuffer)
        decoded.metrics.outputHeadMilliseconds = milliseconds(since: start)
        let values = UnsafeBufferPointer(
            start: logits.contents().bindMemory(
                to: Float.self,
                capacity: GPTOSS120BLayout.metalVocabularySize
            ),
            count: GPTOSS120BLayout.metalVocabularySize
        )
        let token = values.indices.max {
            values[$0] == values[$1] ? $0 > $1 : values[$0] < values[$1]
        }!
        return (token, decoded.metrics)
    }

    private func loadEmbedding(_ inputToken: Int, model: GPTOSSMetalModelFile) throws {
        guard (0..<GPTOSS120BLayout.metalVocabularySize).contains(inputToken) else {
            throw GPTOSSDecodeTokenZeroError.invalidToken(inputToken)
        }
        let embeddingOffset = inputToken * GPTOSS120BLayout.hiddenSize
        let embedding = model.commonWeights.contents().bindMemory(
            to: UInt16.self,
            capacity: GPTOSS120BLayout.metalEmbeddingBytes / MemoryLayout<UInt16>.stride
        )
        let input = tokenInput.contents().bindMemory(
            to: Float.self,
            capacity: GPTOSS120BLayout.hiddenSize
        )
        for index in 0..<GPTOSS120BLayout.hiddenSize {
            input[index] = Quantization.bf16ToFloat(embedding[embeddingOffset + index])
        }
    }

    private func encodeShared(
        input: MTLBuffer,
        weights: MTLBuffer,
        layer: Int,
        position: Int
    ) throws {
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw GPTOSSDecodeTokenZeroError.commandEncoding
        }
        let base = GPTOSS120BLayout.metalLayerSharedOffset(layer: layer)
        encodeRMSNorm(
            encoder: encoder,
            input: input,
            gain: weights,
            gainOffset: base + GPTOSS120BLayout.attentionNormOffset,
            output: attentionInput
        )
        encodeMatVec(
            encoder: encoder,
            input: attentionInput,
            weights: weights,
            weightOffset: base + GPTOSS120BLayout.attentionQKVWeightOffset,
            bias: weights,
            biasOffset: base + GPTOSS120BLayout.attentionQKVBiasOffset,
            output: qkv,
            rows: GPTOSS120BLayout.attentionQKVDimension,
            columns: GPTOSS120BLayout.hiddenSize
        )
        var tokenPosition = UInt32(position)
        var tokenCapacity = UInt32(maxKVTokens)
        let kvOffset = layer * kvFloatsPerLayer * kvBytesPerElement
        encoder.setComputePipelineState(rope)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(kvCache, offset: kvOffset, index: 1)
        encoder.setBytes(&tokenPosition, length: MemoryLayout<UInt32>.stride, index: 2)
        encoder.setBytes(&tokenCapacity, length: MemoryLayout<UInt32>.stride, index: 3)
        encoder.dispatchThreads(
            MTLSize(
                width: (GPTOSS120BLayout.numAttentionHeads
                    + GPTOSS120BLayout.numKVHeads) * GPTOSS120BLayout.headDimension / 2,
                height: 1,
                depth: 1
            ),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        var window = UInt32(layer.isMultiple(of: 2)
            ? GPTOSS120BLayout.slidingWindow
            : maxKVTokens)
        encoder.setComputePipelineState(attention)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(kvCache, offset: kvOffset, index: 1)
        encoder.setBuffer(
            weights,
            offset: base + GPTOSS120BLayout.attentionSinkOffset,
            index: 2
        )
        encoder.setBuffer(attentionOutput, offset: 0, index: 3)
        encoder.setBytes(&tokenPosition, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&tokenCapacity, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&window, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: GPTOSS120BLayout.numKVHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        encodeMatVec(
            encoder: encoder,
            input: attentionOutput,
            weights: weights,
            weightOffset: base + GPTOSS120BLayout.attentionOutputWeightOffset,
            bias: weights,
            biasOffset: base + GPTOSS120BLayout.attentionOutputBiasOffset,
            output: projectedAttention,
            rows: GPTOSS120BLayout.hiddenSize,
            columns: GPTOSS120BLayout.numAttentionHeads * GPTOSS120BLayout.headDimension
        )
        encodeAdd(
            encoder: encoder,
            left: input,
            right: projectedAttention,
            output: postAttention
        )
        encodeRMSNorm(
            encoder: encoder,
            input: postAttention,
            gain: weights,
            gainOffset: base + GPTOSS120BLayout.mlpNormOffset,
            output: normalizedMLPInput
        )
        encodeMatVec(
            encoder: encoder,
            input: normalizedMLPInput,
            weights: weights,
            weightOffset: base + GPTOSS120BLayout.routerWeightOffset,
            bias: weights,
            biasOffset: base + GPTOSS120BLayout.routerBiasOffset,
            output: routerLogits,
            rows: GPTOSS120BLayout.numExperts,
            columns: GPTOSS120BLayout.hiddenSize
        )
        encoder.endEncoding()
        try complete(commandBuffer)
    }

    private func routedExperts() -> (ids: [Int], weights: [Float]) {
        let logits = UnsafeBufferPointer(
            start: routerLogits.contents().bindMemory(
                to: Float.self,
                capacity: GPTOSS120BLayout.numExperts
            ),
            count: GPTOSS120BLayout.numExperts
        )
        let ids = logits.indices.sorted {
            logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1]
        }.prefix(activeExpertCount)
        let maximum = ids.map { logits[$0] }.max()!
        let unnormalized = ids.map { exp(logits[$0] - maximum) }
        let denominator = unnormalized.reduce(0, +)
        return (Array(ids), unnormalized.map { $0 / denominator })
    }

    private func encodeExperts(
        experts: [(buffer: MTLBuffer, offset: UInt64, size: UInt64)],
        weights: [Float]
    ) throws {
        guard (3...GPTOSS120BLayout.topKExperts).contains(experts.count),
              weights.count == experts.count,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw GPTOSSDecodeTokenZeroError.commandEncoding
        }
        for rank in experts.indices {
            try encodeExpert(commandBuffer: commandBuffer, expert: experts[rank].buffer)
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw GPTOSSDecodeTokenZeroError.commandEncoding
            }
            var weight = weights[rank]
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
            throw GPTOSSDecodeTokenZeroError.commandEncoding
        }
        encodeAdd(
            encoder: encoder,
            left: postAttention,
            right: mixture,
            output: layerOutput
        )
        encoder.endEncoding()
        try complete(commandBuffer)
    }

    private func encodeExpert(commandBuffer: MTLCommandBuffer, expert: MTLBuffer) throws {
        let downOffset = GPTOSS120BLayout.swigluBlockBytes
            + GPTOSS120BLayout.swigluScaleBytes
            + GPTOSS120BLayout.swigluBiasBytes
        try encodeExpertProjection(
            commandBuffer: commandBuffer,
            pipeline: swiglu,
            input: normalizedMLPInput,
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
            output: expertOutput,
            threadgroups: GPTOSS120BLayout.hiddenSize / 8
        )
    }

    private func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        gain: MTLBuffer,
        gainOffset: Int,
        output: MTLBuffer
    ) {
        var vectorCount = UInt32(GPTOSS120BLayout.hiddenSize / 4)
        encoder.setComputePipelineState(rmsnorm)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(gain, offset: gainOffset, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&vectorCount, length: MemoryLayout<UInt32>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1)
        )
    }

    private func encodeMatVec(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        weights: MTLBuffer,
        weightOffset: Int,
        bias: MTLBuffer,
        biasOffset: Int,
        output: MTLBuffer,
        rows: Int,
        columns: Int
    ) {
        var rowCount = UInt32(rows)
        var columnVectors = UInt32(columns / 4)
        let simdgroups = 8
        encoder.setComputePipelineState(matvec)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weights, offset: weightOffset, index: 1)
        encoder.setBuffer(bias, offset: biasOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&columnVectors, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + simdgroups - 1) / simdgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroups * 32, height: 1, depth: 1)
        )
    }

    private func encodeAdd(
        encoder: MTLComputeCommandEncoder,
        left: MTLBuffer,
        right: MTLBuffer,
        output: MTLBuffer
    ) {
        var count = UInt32(GPTOSS120BLayout.hiddenSize)
        encoder.setComputePipelineState(add)
        encoder.setBuffer(left, offset: 0, index: 0)
        encoder.setBuffer(right, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: GPTOSS120BLayout.hiddenSize, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private func encodeExpertProjection(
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
            throw GPTOSSDecodeTokenZeroError.commandEncoding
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

    private func complete(_ commandBuffer: MTLCommandBuffer) throws {
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
    }

    private func milliseconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
}

public enum GPTOSSDecodeTokenZeroError: Error {
    case invalidInput(Int)
    case invalidToken(Int)
    case invalidMaxKVTokens(Int)
    case invalidActiveExpertCount(Int)
    case kvCacheFull(Int)
    case missingKernel(String)
    case bufferAllocation
    case commandEncoding
}
