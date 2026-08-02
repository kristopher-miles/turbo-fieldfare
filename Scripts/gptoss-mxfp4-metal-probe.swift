import Foundation
import Metal

@main
struct GPTOSSMXFP4MetalProbe {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else { throw ProbeError.usage }
        let shader = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        let expert = try Data(
            contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]),
            options: .mappedIfSafe
        )
        guard expert.count == GPTOSS120BLayout.expertBytes else {
            throw ProbeError.invalidExpertSize(expert.count)
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw ProbeError.noMetal
        }
        let streamLayout = StreamLayout(
            path: CommandLine.arguments[2],
            streamOffset: 0,
            streamSize: UInt64(expert.count),
            expertsPerLayer: 1,
            expertStride: UInt64(GPTOSS120BLayout.expertBytes)
        )
        let readStart = DispatchTime.now().uptimeNanoseconds
        let streamer = try PreadExpertStreamer(
            layout: streamLayout,
            device: device,
            slotCount: 1
        )
        let streamedExpert = try streamer.loadExpert(layer: 0, expert: 0)
        let readMilliseconds = Double(
            DispatchTime.now().uptimeNanoseconds - readStart
        ) / 1e6
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let library = try device.makeLibrary(source: shader, options: options)
        let swiglu = try device.makeComputePipelineState(
            function: library.makeFunction(name: "gptoss_mxfp4_swiglu")!
        )
        let down = try device.makeComputePipelineState(
            function: library.makeFunction(name: "gptoss_mxfp4_down")!
        )

        let input = (0..<GPTOSS120BLayout.hiddenSize).map {
            sin(Float($0) * 0.013) * 0.125 + cos(Float($0) * 0.007) * 0.0625
        }
        let inputBuffer = device.makeBuffer(
            bytes: input,
            length: input.count * MemoryLayout<Float>.stride
        )!
        let expertBuffer = streamedExpert.buffer
        let intermediate = device.makeBuffer(
            length: GPTOSS120BLayout.intermediateSize * MemoryLayout<Float>.stride
        )!
        let output = device.makeBuffer(
            length: GPTOSS120BLayout.hiddenSize * MemoryLayout<Float>.stride
        )!

        let downOffset = GPTOSS120BLayout.swigluBlockBytes
            + GPTOSS120BLayout.swigluScaleBytes
            + GPTOSS120BLayout.swigluBiasBytes
        func execute() throws -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw ProbeError.noMetal
            }
            try encode(
                pipeline: swiglu,
                commandBuffer: commandBuffer,
                input: inputBuffer,
                expert: expertBuffer,
                blockOffset: 0,
                scaleOffset: GPTOSS120BLayout.swigluBlockBytes,
                biasOffset: GPTOSS120BLayout.swigluBlockBytes
                    + GPTOSS120BLayout.swigluScaleBytes,
                output: intermediate,
                threadgroups: GPTOSS120BLayout.intermediateSize / 4
            )
            try encode(
                pipeline: down,
                commandBuffer: commandBuffer,
                input: intermediate,
                expert: expertBuffer,
                blockOffset: downOffset,
                scaleOffset: downOffset + GPTOSS120BLayout.downBlockBytes,
                biasOffset: downOffset + GPTOSS120BLayout.downBlockBytes
                    + GPTOSS120BLayout.downScaleBytes,
                output: output,
                threadgroups: GPTOSS120BLayout.hiddenSize / 8
            )
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        }

        _ = try execute()
        var samples = try (0..<20).map { _ in try execute() }
        samples.sort()
        let median = samples[samples.count / 2]

        let gpu = Array(
            UnsafeBufferPointer(
                start: output.contents().bindMemory(to: Float.self, capacity: GPTOSS120BLayout.hiddenSize),
                count: GPTOSS120BLayout.hiddenSize
            )
        )
        let cpu = GPTOSSOneLayerReference.runExpert(input: input, weights: expert)
        let errors = zip(gpu, cpu).map { abs($0 - $1) }
        let rmse = sqrt(errors.reduce(0) { $0 + $1 * $1 } / Float(errors.count))
        print(String(format: "Expert pread: %.3f ms", readMilliseconds))
        print(String(format: "Metal expert median: %.3f ms", median))
        print(String(format: "Max abs error: %.9g", errors.max()!))
        print(String(format: "RMSE: %.9g", rmse))
        print("Output[0..<8]: \(gpu.prefix(8).map { String(format: "%.9g", $0) }.joined(separator: ","))")
    }

    private static func encode(
        pipeline: MTLComputePipelineState,
        commandBuffer: MTLCommandBuffer,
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
}

private enum ProbeError: Error {
    case usage
    case invalidExpertSize(Int)
    case noMetal
}
