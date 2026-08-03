/// Fixed architecture and OpenAI Metal storage facts for the first
/// GPT-OSS-120B backend. Keeping these separate from Gemma's `ArchConfig`
/// prevents the existing forward path from accepting an incompatible model.
public enum GPTOSS120BLayout {
    public static let hiddenSize = 2_880
    public static let intermediateSize = 2_880
    public static let numLayers = 36
    public static let numExperts = 128
    public static let topKExperts = 4
    public static let numAttentionHeads = 64
    public static let numKVHeads = 8
    public static let headDimension = 64
    public static let vocabularySize = 201_088
    public static let metalVocabularySize = 200_014
    public static let slidingWindow = 128
    public static let maxContextLength = 131_072

    public static let mxfp4ElementsPerBlock = 32
    public static let bytesPerPackedPair = 1
    public static let bytesPerScale = 1
    public static let bytesPerBF16 = 2
    public static let pageBytes = 16_384

    public static let attentionQKVDimension =
        headDimension * (numAttentionHeads + 2 * numKVHeads)

    public static let attentionNormOffset = 0
    public static let attentionQKVWeightOffset =
        attentionNormOffset + hiddenSize * bytesPerBF16
    public static let attentionQKVBiasOffset =
        attentionQKVWeightOffset + attentionQKVDimension * hiddenSize * bytesPerBF16
    public static let attentionSinkOffset =
        attentionQKVBiasOffset + attentionQKVDimension * bytesPerBF16
    public static let attentionOutputWeightOffset =
        attentionSinkOffset + numAttentionHeads * bytesPerBF16
    public static let attentionOutputBiasOffset =
        attentionOutputWeightOffset
            + hiddenSize * numAttentionHeads * headDimension * bytesPerBF16
    public static let mlpNormOffset =
        attentionOutputBiasOffset + hiddenSize * bytesPerBF16
    public static let routerWeightOffset =
        mlpNormOffset + hiddenSize * bytesPerBF16
    public static let routerBiasOffset =
        routerWeightOffset + numExperts * hiddenSize * bytesPerBF16
    public static let perLayerSharedBytes =
        routerBiasOffset + numExperts * bytesPerBF16

    public static let metalTokenizerEndOffset = 1_798_345
    public static let metalTokenizerRegexOffset = 404
    public static let metalTokenizerRegexBytes = 275
    public static let metalTokenizerTokensOffset =
        metalTokenizerRegexOffset + metalTokenizerRegexBytes
    public static let metalWeightsOffset = 1_802_240
    public static let metalEmbeddingBytes =
        metalVocabularySize * hiddenSize * bytesPerBF16
    public static let metalSharedWeightsBytes = 4_242_751_488
    public static let metalFirstExpertOffset =
        metalWeightsOffset + metalSharedWeightsBytes
    public static let metalModelBytes = 65_238_253_568

    public static func metalLayerSharedOffset(layer: Int) -> Int {
        precondition((0..<numLayers).contains(layer))
        return metalEmbeddingBytes + layer * perLayerSharedBytes
    }

    public static var metalFinalNormOffset: Int {
        metalEmbeddingBytes + numLayers * perLayerSharedBytes
    }

    public static var metalOutputHeadOffset: Int {
        metalFinalNormOffset + hiddenSize * bytesPerBF16
    }

    public static var swigluBlockBytes: Int {
        2 * intermediateSize * hiddenSize / 2
    }

    public static var swigluScaleBytes: Int {
        2 * intermediateSize * hiddenSize / mxfp4ElementsPerBlock
    }

    public static var swigluBiasBytes: Int {
        2 * intermediateSize * bytesPerBF16
    }

    public static var downBlockBytes: Int {
        hiddenSize * intermediateSize / 2
    }

    public static var downScaleBytes: Int {
        hiddenSize * intermediateSize / mxfp4ElementsPerBlock
    }

    public static var downBiasBytes: Int {
        hiddenSize * bytesPerBF16
    }

    public static var expertBytes: Int {
        swigluBlockBytes + swigluScaleBytes + swigluBiasBytes
            + downBlockBytes + downScaleBytes + downBiasBytes
    }

    public static var expertLayerBytes: Int {
        numExperts * expertBytes
    }

    public static func metalExpertOffset(layer: Int, expert: Int) -> Int {
        precondition((0..<numLayers).contains(layer))
        precondition((0..<numExperts).contains(expert))
        return metalFirstExpertOffset + layer * expertLayerBytes + expert * expertBytes
    }

    public static func expertCacheBytes(slotsPerLayer: Int) -> Int {
        precondition(slotsPerLayer >= topKExperts)
        return numLayers * slotsPerLayer * expertBytes
    }

    public static var fullAttentionLayerMask: [UInt8] {
        (0..<numLayers).map { $0.isMultiple(of: 2) ? 0 : 1 }
    }
}
