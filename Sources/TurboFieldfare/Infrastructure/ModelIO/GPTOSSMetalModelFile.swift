import Darwin
import Foundation
import Metal

public enum GPTOSSMetalModelFileError: Error, CustomStringConvertible {
    case openFailed(Int32)
    case readFailed(Int32)
    case invalidHeader(String)
    case invalidFileSize(Int64)
    case mapFailed(Int32)
    case bufferWrapFailed

    public var description: String {
        switch self {
        case .openFailed(let code): return "open failed with errno \(code)"
        case .readFailed(let code): return "pread failed with errno \(code)"
        case .invalidHeader(let detail): return "invalid GPT-OSS Metal header: \(detail)"
        case .invalidFileSize(let size): return "model has \(size) bytes; expected \(GPTOSS120BLayout.metalModelBytes)"
        case .mapFailed(let code): return "mmap failed with errno \(code)"
        case .bufferWrapFailed: return "failed to wrap shared model mapping in an MTLBuffer"
        }
    }
}

public struct GPTOSSExpertLoad {
    public let buffers: [(buffer: MTLBuffer, offset: UInt64, size: UInt64)]
    public let cacheHits: Int
    public let cacheMisses: Int
    public let bytesRead: UInt64
}

/// Low-memory view of OpenAI's official GPT-OSS-120B Metal file. Shared BF16
/// weights are mapped once; routed experts enter per-layer pread cache slots.
public final class GPTOSSMetalModelFile: @unchecked Sendable {
    public let commonWeights: MTLBuffer
    public let expertStreamers: [PreadExpertStreamer]

    public init(
        path: String,
        device: MTLDevice,
        slotsPerLayer: Int = 4,
        cachePolicy: ExpertCachePolicy = .lfu
    ) throws {
        precondition(slotsPerLayer >= GPTOSS120BLayout.topKExperts)
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else {
            throw GPTOSSMetalModelFileError.openFailed(errno)
        }
        defer { close(descriptor) }

        var fileStatus = stat()
        guard fstat(descriptor, &fileStatus) == 0 else {
            throw GPTOSSMetalModelFileError.readFailed(errno)
        }
        guard fileStatus.st_size == GPTOSS120BLayout.metalModelBytes else {
            throw GPTOSSMetalModelFileError.invalidFileSize(fileStatus.st_size)
        }
        try Self.validateHeader(descriptor: descriptor)

        let mapping = mmap(
            nil,
            GPTOSS120BLayout.metalSharedWeightsBytes,
            PROT_READ,
            MAP_PRIVATE,
            descriptor,
            off_t(GPTOSS120BLayout.metalWeightsOffset)
        )
        guard mapping != MAP_FAILED else {
            throw GPTOSSMetalModelFileError.mapFailed(errno)
        }
        guard let commonWeights = device.makeBuffer(
            bytesNoCopy: mapping!,
            length: GPTOSS120BLayout.metalSharedWeightsBytes,
            options: .storageModeShared,
            deallocator: { pointer, length in munmap(pointer, length) }
        ) else {
            munmap(mapping, GPTOSS120BLayout.metalSharedWeightsBytes)
            throw GPTOSSMetalModelFileError.bufferWrapFailed
        }
        self.commonWeights = commonWeights

        var streamers: [PreadExpertStreamer] = []
        streamers.reserveCapacity(GPTOSS120BLayout.numLayers)
        for layer in 0..<GPTOSS120BLayout.numLayers {
            let layerOffset = GPTOSS120BLayout.metalFirstExpertOffset
                + layer * GPTOSS120BLayout.expertLayerBytes
            let layout = StreamLayout(
                path: path,
                streamOffset: UInt64(layerOffset),
                streamSize: UInt64(GPTOSS120BLayout.expertLayerBytes),
                expertsPerLayer: GPTOSS120BLayout.numExperts,
                expertStride: UInt64(GPTOSS120BLayout.expertBytes)
            )
            streamers.append(try PreadExpertStreamer(
                layout: layout,
                device: device,
                slotCount: slotsPerLayer,
                cachePolicy: cachePolicy
            ))
        }
        self.expertStreamers = streamers
    }

    public func loadExperts(layer: Int, expertIDs: [Int]) throws
        -> [(buffer: MTLBuffer, offset: UInt64, size: UInt64)] {
        try loadExpertsWithMetrics(layer: layer, expertIDs: expertIDs).buffers
    }

    public func resetExpertCacheHistory() {
        for streamer in expertStreamers {
            streamer.resetCacheHistory()
        }
    }

    public func loadExpertsWithMetrics(
        layer: Int,
        expertIDs: [Int]
    ) throws -> GPTOSSExpertLoad {
        precondition((0..<GPTOSS120BLayout.numLayers).contains(layer))
        precondition((3...GPTOSS120BLayout.topKExperts).contains(expertIDs.count))
        let streamer = expertStreamers[layer]
        let plan = streamer.planExpertsCached(experts: expertIDs)
        return try GPTOSSExpertLoad(
            buffers: streamer.executeExpertCachePlan(plan),
            cacheHits: plan.hits,
            cacheMisses: plan.misses.count,
            bytesRead: UInt64(plan.misses.count) * streamer.layout.expertStride
        )
    }

    private static func validateHeader(descriptor: Int32) throws {
        var header = [UInt8](repeating: 0, count: 148)
        let headerCount = header.count
        let readCount = header.withUnsafeMutableBytes {
            pread(descriptor, $0.baseAddress!, headerCount, 0)
        }
        guard readCount == headerCount else {
            throw GPTOSSMetalModelFileError.readFailed(errno)
        }
        guard Array(header[0..<12]) == Array("GPT-OSS v1.0".utf8) else {
            throw GPTOSSMetalModelFileError.invalidHeader("magic")
        }
        let expected: [(offset: Int, value: UInt32, name: String)] = [
            (32, 131_072, "context"),
            (36, 36, "layers"),
            (40, 128, "experts"),
            (44, 4, "active experts"),
            (48, 2_880, "hidden size"),
            (52, 2_880, "intermediate size"),
            (60, 64, "head dimension"),
            (64, 64, "attention heads"),
            (68, 8, "KV heads"),
            (72, 128, "attention window"),
            (132, 16, "special tokens"),
            (136, 199_998, "text tokens"),
            (140, 275, "tokenizer regex bytes"),
            (144, 1_797_666, "token bytes"),
        ]
        for field in expected where uint32(header, at: field.offset) != field.value {
            throw GPTOSSMetalModelFileError.invalidHeader(field.name)
        }
    }

    private static func uint32(_ bytes: [UInt8], at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | UInt32(bytes[offset + 1]) << 8
            | UInt32(bytes[offset + 2]) << 16
            | UInt32(bytes[offset + 3]) << 24
    }
}
