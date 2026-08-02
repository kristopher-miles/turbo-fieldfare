import Foundation

@main
struct GPTOSSStage2Probe {
    static func main() {
        let oneCycle: [UInt8] = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
        let packed = oneCycle + oneCycle
        let checkpoint = Quantization.dequantizeMXFP4Block(
            packed,
            scaleExponent: 127
        )
        let metal = Quantization.dequantizeMXFP4MetalBlock(
            packed,
            storedScaleExponent: 141
        )
        precondition(checkpoint == metal)
        precondition(checkpoint[0..<16].elementsEqual([
            0, 0.5, 1, 1.5, 2, 3, 4, 6,
            -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
        ]))
        precondition(GPTOSS120BLayout.expertBytes == 13_236_480)
        precondition(
            GPTOSS120BLayout.expertCacheBytes(slotsPerLayer: 4) == 1_906_053_120
        )

        print("MXFP4 decode: PASS")
        print("Expert bytes: \(GPTOSS120BLayout.expertBytes)")
        print("Four-slot cache bytes: \(GPTOSS120BLayout.expertCacheBytes(slotsPerLayer: 4))")
    }
}
