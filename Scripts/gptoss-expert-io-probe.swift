import Darwin
import Dispatch
import Foundation

@main
struct GPTOSSExpertIOProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else {
            throw ProbeError.usage
        }

        let mode = CommandLine.arguments[1]
        let path = CommandLine.arguments[2]
        if mode == "prepare" {
            try prepare(path: path)
        } else if mode == "run" {
            try run(path: path)
        } else {
            throw ProbeError.usage
        }
    }

    private static func prepare(path: String) throws {
        let descriptor = open(path, O_CREAT | O_TRUNC | O_WRONLY, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw ProbeError.posix("open", errno) }
        defer { close(descriptor) }
        guard fcntl(descriptor, F_NOCACHE, 1) == 0 else {
            throw ProbeError.posix("fcntl(F_NOCACHE)", errno)
        }

        let requiredBytes = GPTOSS120BLayout.expertCacheBytes(
            slotsPerLayer: GPTOSS120BLayout.topKExperts
        )
        let chunkBytes = 8 * 1_024 * 1_024
        let buffer = UnsafeMutableRawPointer.allocate(
            byteCount: chunkBytes,
            alignment: 16_384
        )
        defer { buffer.deallocate() }

        var remaining = requiredBytes
        while remaining > 0 {
            let count = min(remaining, chunkBytes)
            arc4random_buf(buffer, count)
            guard writeAll(descriptor: descriptor, source: buffer, byteCount: count) else {
                throw ProbeError.posix("write", errno)
            }
            remaining -= count
        }
        guard fsync(descriptor) == 0 else { throw ProbeError.posix("fsync", errno) }
        print("Prepared \(requiredBytes) no-cache random bytes")
    }

    private static func run(path: String) throws {
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else { throw ProbeError.posix("open", errno) }
        defer { close(descriptor) }

        var status = stat()
        guard fstat(descriptor, &status) == 0 else {
            throw ProbeError.posix("fstat", errno)
        }

        let blobBytes = GPTOSS120BLayout.expertBytes
        let readCount = GPTOSS120BLayout.numLayers * GPTOSS120BLayout.topKExperts
        let requiredBytes = blobBytes * readCount
        guard status.st_size >= requiredBytes else {
            throw ProbeError.tooSmall(actual: status.st_size, required: requiredBytes)
        }
        guard fcntl(descriptor, F_NOCACHE, 1) == 0 else {
            throw ProbeError.posix("fcntl(F_NOCACHE)", errno)
        }

        let buffers = try (0..<GPTOSS120BLayout.topKExperts).map { _ in
            var pointer: UnsafeMutableRawPointer?
            guard posix_memalign(&pointer, 16_384, blobBytes) == 0, let pointer else {
                throw ProbeError.allocation
            }
            return pointer
        }
        defer { buffers.forEach(free) }

        let start = DispatchTime.now().uptimeNanoseconds
        for layer in 0..<GPTOSS120BLayout.numLayers {
            let results = UnsafeMutablePointer<Bool>.allocate(
                capacity: GPTOSS120BLayout.topKExperts
            )
            defer { results.deallocate() }

            DispatchQueue.concurrentPerform(
                iterations: GPTOSS120BLayout.topKExperts
            ) { rank in
                let linearIndex = layer * GPTOSS120BLayout.topKExperts + rank
                let permutedIndex = (linearIndex * 73) % readCount
                results[rank] = preadAll(
                    descriptor: descriptor,
                    destination: buffers[rank],
                    byteCount: blobBytes,
                    offset: off_t(permutedIndex * blobBytes)
                )
            }
            guard (0..<GPTOSS120BLayout.topKExperts).allSatisfy({ results[$0] }) else {
                throw ProbeError.posix("pread", errno)
            }
        }
        let end = DispatchTime.now().uptimeNanoseconds

        let seconds = Double(end - start) / 1_000_000_000
        let gib = Double(requiredBytes) / Double(1 << 30)
        print(String(format: "Read: %.3f GiB", gib))
        print(String(format: "Elapsed: %.3f s", seconds))
        print(String(format: "Throughput: %.3f GiB/s", gib / seconds))
        print(String(format: "Cold-I/O ceiling: %.3f tokens/s", 1 / seconds))
    }

    private static func writeAll(
        descriptor: Int32,
        source: UnsafeRawPointer,
        byteCount: Int
    ) -> Bool {
        var completed = 0
        while completed < byteCount {
            let result = write(
                descriptor,
                source.advanced(by: completed),
                byteCount - completed
            )
            if result > 0 {
                completed += result
            } else if result < 0, errno == EINTR {
                continue
            } else {
                return false
            }
        }
        return true
    }

    private static func preadAll(
        descriptor: Int32,
        destination: UnsafeMutableRawPointer,
        byteCount: Int,
        offset: off_t
    ) -> Bool {
        var completed = 0
        while completed < byteCount {
            let result = pread(
                descriptor,
                destination.advanced(by: completed),
                byteCount - completed,
                offset + off_t(completed)
            )
            if result > 0 {
                completed += result
            } else if result < 0, errno == EINTR {
                continue
            } else {
                return false
            }
        }
        return true
    }
}

private enum ProbeError: Error, CustomStringConvertible {
    case usage
    case allocation
    case posix(String, Int32)
    case tooSmall(actual: off_t, required: Int)

    var description: String {
        switch self {
        case .usage:
            return "usage: gptoss-expert-io-probe <prepare|run> <probe-file>"
        case .allocation:
            return "failed to allocate aligned expert buffers"
        case .posix(let call, let code):
            return "\(call) failed with errno \(code)"
        case .tooSmall(let actual, let required):
            return "probe file has \(actual) bytes; need \(required)"
        }
    }
}
