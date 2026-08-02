import Darwin
import Foundation
import Metal

@main
struct GPTOSSModelLoaderProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 2 else { throw ProbeError.usage }
        let path = CommandLine.arguments[1]
        try prepareSparseFixture(path: path)
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProbeError.noMetal }
        let model = try GPTOSSMetalModelFile(path: path, device: device)
        print("Common mapped bytes: \(model.commonWeights.length)")
        print("Layer streamers: \(model.expertStreamers.count)")
        print("Expert slots: \(model.expertStreamers.reduce(0) { $0 + $1.slotCount })")
        print("Expert slot bytes: \(GPTOSS120BLayout.expertCacheBytes(slotsPerLayer: 4))")
    }

    private static func prepareSparseFixture(path: String) throws {
        let descriptor = open(path, O_CREAT | O_TRUNC | O_RDWR, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw ProbeError.posix(errno) }
        defer { close(descriptor) }
        guard ftruncate(descriptor, off_t(GPTOSS120BLayout.metalModelBytes)) == 0 else {
            throw ProbeError.posix(errno)
        }

        var header = [UInt8](repeating: 0, count: 148)
        header.replaceSubrange(0..<12, with: "GPT-OSS v1.0".utf8)
        let fields: [(Int, UInt32)] = [
            (32, 131_072), (36, 36), (40, 128), (44, 4),
            (48, 2_880), (52, 2_880), (60, 64), (64, 64),
            (68, 8), (72, 128), (132, 16), (136, 199_998),
            (140, 275), (144, 1_797_666),
        ]
        for (offset, value) in fields {
            header[offset] = UInt8(truncatingIfNeeded: value)
            header[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
            header[offset + 2] = UInt8(truncatingIfNeeded: value >> 16)
            header[offset + 3] = UInt8(truncatingIfNeeded: value >> 24)
        }
        let headerCount = header.count
        let written = header.withUnsafeBytes {
            pwrite(descriptor, $0.baseAddress!, headerCount, 0)
        }
        guard written == headerCount else { throw ProbeError.posix(errno) }
    }
}

private enum ProbeError: Error {
    case usage
    case noMetal
    case posix(Int32)
}
