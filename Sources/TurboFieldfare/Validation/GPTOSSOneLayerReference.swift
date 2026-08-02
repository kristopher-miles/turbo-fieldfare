import Foundation

/// Slow CPU oracle for the GPT-OSS stage-two gate. It runs one decode layer
/// from OpenAI's Metal-file layout; production inference must use Metal.
public enum GPTOSSOneLayerReference {
    public struct Route: Sendable {
        public let postAttention: [Float]
        public let normalizedMLPInput: [Float]
        public let expertIDs: [Int]
        public let expertWeights: [Float]
    }

    public static func route(input: [Float], sharedWeights: Data) -> Route {
        precondition(input.count == GPTOSS120BLayout.hiddenSize)
        precondition(sharedWeights.count == GPTOSS120BLayout.perLayerSharedBytes)

        return sharedWeights.withUnsafeBytes { rawWeights in
            let weights = rawWeights.bindMemory(to: UInt16.self)
            let attentionInput = rmsNorm(
                input,
                gain: weights,
                gainByteOffset: GPTOSS120BLayout.attentionNormOffset
            )
            var qkv = bf16MatVec(
                input: attentionInput,
                weights: weights,
                weightByteOffset: GPTOSS120BLayout.attentionQKVWeightOffset,
                biasByteOffset: GPTOSS120BLayout.attentionQKVBiasOffset,
                rows: GPTOSS120BLayout.attentionQKVDimension,
                columns: GPTOSS120BLayout.hiddenSize
            )

            let queryCount = GPTOSS120BLayout.numAttentionHeads
                * GPTOSS120BLayout.headDimension
            let keyValueCount = GPTOSS120BLayout.numKVHeads
                * GPTOSS120BLayout.headDimension
            let yarnMultiplier = Float(0.1 * log(32.0) + 1.0)
            for index in 0..<(queryCount + keyValueCount) {
                qkv[index] *= yarnMultiplier
            }

            var attention = [Float](repeating: 0, count: queryCount)
            let keyOffset = queryCount
            let valueOffset = queryCount + keyValueCount
            let sinkOffset = GPTOSS120BLayout.attentionSinkOffset / 2
            let queriesPerKVHead = GPTOSS120BLayout.numAttentionHeads
                / GPTOSS120BLayout.numKVHeads
            for head in 0..<GPTOSS120BLayout.numAttentionHeads {
                let kvHead = head / queriesPerKVHead
                var score: Float = 0
                for channel in 0..<GPTOSS120BLayout.headDimension {
                    score.addProduct(
                        qkv[head * GPTOSS120BLayout.headDimension + channel],
                        qkv[keyOffset + kvHead * GPTOSS120BLayout.headDimension + channel]
                    )
                }
                let sink = Quantization.bf16ToFloat(weights[sinkOffset + head])
                let tokenWeight = 1 / (1 + exp(sink - score))
                for channel in 0..<GPTOSS120BLayout.headDimension {
                    attention[head * GPTOSS120BLayout.headDimension + channel] =
                        tokenWeight
                        * qkv[valueOffset + kvHead * GPTOSS120BLayout.headDimension + channel]
                }
            }

            let attentionOutput = bf16MatVec(
                input: attention,
                weights: weights,
                weightByteOffset: GPTOSS120BLayout.attentionOutputWeightOffset,
                biasByteOffset: GPTOSS120BLayout.attentionOutputBiasOffset,
                rows: GPTOSS120BLayout.hiddenSize,
                columns: queryCount
            )
            let postAttention = zip(input, attentionOutput).map(+)
            let normalizedMLPInput = rmsNorm(
                postAttention,
                gain: weights,
                gainByteOffset: GPTOSS120BLayout.mlpNormOffset
            )
            let logits = bf16MatVec(
                input: normalizedMLPInput,
                weights: weights,
                weightByteOffset: GPTOSS120BLayout.routerWeightOffset,
                biasByteOffset: GPTOSS120BLayout.routerBiasOffset,
                rows: GPTOSS120BLayout.numExperts,
                columns: GPTOSS120BLayout.hiddenSize
            )
            let expertIDs = logits.indices.sorted {
                logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1]
            }.prefix(GPTOSS120BLayout.topKExperts)
            let maximum = expertIDs.map { logits[$0] }.max()!
            let unnormalized = expertIDs.map { exp(logits[$0] - maximum) }
            let denominator = unnormalized.reduce(0, +)

            return Route(
                postAttention: postAttention,
                normalizedMLPInput: normalizedMLPInput,
                expertIDs: Array(expertIDs),
                expertWeights: unnormalized.map { $0 / denominator }
            )
        }
    }

    public static func run(
        input: [Float],
        sharedWeights: Data,
        experts: [Int: Data]
    ) -> [Float] {
        let route = route(input: input, sharedWeights: sharedWeights)
        precondition(Set(experts.keys) == Set(route.expertIDs))

        var mixture = [Float](repeating: 0, count: GPTOSS120BLayout.hiddenSize)
        for (rank, expertID) in route.expertIDs.enumerated() {
            let output = runExpert(
                input: route.normalizedMLPInput,
                weights: experts[expertID]!
            )
            for index in mixture.indices {
                mixture[index].addProduct(output[index], route.expertWeights[rank])
            }
        }
        return zip(route.postAttention, mixture).map(+)
    }

    private static func runExpert(input: [Float], weights data: Data) -> [Float] {
        precondition(data.count == GPTOSS120BLayout.expertBytes)
        return data.withUnsafeBytes { rawWeights in
            let bytes = rawWeights.bindMemory(to: UInt8.self)
            let swigluRows = GPTOSS120BLayout.intermediateSize * 2
            let first = mxfp4MatVec(
                input: input,
                bytes: bytes,
                blockByteOffset: 0,
                scaleByteOffset: GPTOSS120BLayout.swigluBlockBytes,
                biasByteOffset: GPTOSS120BLayout.swigluBlockBytes
                    + GPTOSS120BLayout.swigluScaleBytes,
                rows: swigluRows,
                columns: GPTOSS120BLayout.hiddenSize
            )
            var activated = [Float](repeating: 0, count: GPTOSS120BLayout.intermediateSize)
            for index in activated.indices {
                let swishInput = min(first[index * 2], 7)
                let linearInput = min(max(first[index * 2 + 1], -7), 7)
                let swish = swishInput / (1 + exp(-1.702 * swishInput))
                activated[index] = swish * (linearInput + 1)
            }

            let downBlockOffset = GPTOSS120BLayout.swigluBlockBytes
                + GPTOSS120BLayout.swigluScaleBytes
                + GPTOSS120BLayout.swigluBiasBytes
            return mxfp4MatVec(
                input: activated,
                bytes: bytes,
                blockByteOffset: downBlockOffset,
                scaleByteOffset: downBlockOffset + GPTOSS120BLayout.downBlockBytes,
                biasByteOffset: downBlockOffset + GPTOSS120BLayout.downBlockBytes
                    + GPTOSS120BLayout.downScaleBytes,
                rows: GPTOSS120BLayout.hiddenSize,
                columns: GPTOSS120BLayout.intermediateSize
            )
        }
    }

    private static func rmsNorm(
        _ input: [Float],
        gain: UnsafeBufferPointer<UInt16>,
        gainByteOffset: Int
    ) -> [Float] {
        var squareSum: Float = 0
        for value in input { squareSum.addProduct(value, value) }
        let inverseRMS = 1 / sqrt(squareSum / Float(input.count) + 1e-5)
        let gainOffset = gainByteOffset / 2
        return input.indices.map {
            input[$0] * inverseRMS * Quantization.bf16ToFloat(gain[gainOffset + $0])
        }
    }

    private static func bf16MatVec(
        input: [Float],
        weights: UnsafeBufferPointer<UInt16>,
        weightByteOffset: Int,
        biasByteOffset: Int,
        rows: Int,
        columns: Int
    ) -> [Float] {
        precondition(input.count == columns)
        let weightOffset = weightByteOffset / 2
        let biasOffset = biasByteOffset / 2
        return (0..<rows).map { row in
            var sum = Quantization.bf16ToFloat(weights[biasOffset + row])
            let rowOffset = weightOffset + row * columns
            for column in 0..<columns {
                sum.addProduct(
                    input[column],
                    Quantization.bf16ToFloat(weights[rowOffset + column])
                )
            }
            return sum
        }
    }

    private static func mxfp4MatVec(
        input: [Float],
        bytes: UnsafeBufferPointer<UInt8>,
        blockByteOffset: Int,
        scaleByteOffset: Int,
        biasByteOffset: Int,
        rows: Int,
        columns: Int
    ) -> [Float] {
        precondition(input.count == columns)
        let packedPerRow = columns / 2
        let scalesPerRow = columns / Quantization.mxfp4GroupSize
        return (0..<rows).map { row in
            let biasBits = UInt16(bytes[biasByteOffset + row * 2])
                | UInt16(bytes[biasByteOffset + row * 2 + 1]) << 8
            var sum = Quantization.bf16ToFloat(biasBits)
            let rowBlockOffset = blockByteOffset + row * packedPerRow
            let rowScaleOffset = scaleByteOffset + row * scalesPerRow
            for group in 0..<scalesPerRow {
                let scale = scalbnf(
                    1,
                    Int32(Int(bytes[rowScaleOffset + group]) - 127
                        - Quantization.mxfp4MetalScaleOffset)
                )
                let groupColumn = group * Quantization.mxfp4GroupSize
                let groupByte = rowBlockOffset + group * Quantization.mxfp4GroupSize / 2
                for pair in 0..<(Quantization.mxfp4GroupSize / 2) {
                    let packed = bytes[groupByte + pair]
                    let column = groupColumn + pair * 2
                    sum.addProduct(
                        input[column],
                        Quantization.mxfp4E2M1[Int(packed & 0x0F)] * scale
                    )
                    sum.addProduct(
                        input[column + 1],
                        Quantization.mxfp4E2M1[Int(packed >> 4)] * scale
                    )
                }
            }
            return sum
        }
    }
}
