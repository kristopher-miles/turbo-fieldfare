import Testing
@testable import TurboFieldfare

@Suite struct GPTOSS120BLayoutTests {
    @Test func officialMetalExpertSizeIsExact() {
        #expect(GPTOSS120BLayout.swigluBlockBytes == 8_294_400)
        #expect(GPTOSS120BLayout.swigluScaleBytes == 518_400)
        #expect(GPTOSS120BLayout.swigluBiasBytes == 11_520)
        #expect(GPTOSS120BLayout.downBlockBytes == 4_147_200)
        #expect(GPTOSS120BLayout.downScaleBytes == 259_200)
        #expect(GPTOSS120BLayout.downBiasBytes == 5_760)
        #expect(GPTOSS120BLayout.expertBytes == 13_236_480)
    }

    @Test func fourSlotCacheFitsTheResearchBudget() {
        #expect(GPTOSS120BLayout.expertCacheBytes(slotsPerLayer: 4) == 1_906_053_120)
        #expect(GPTOSS120BLayout.expertCacheBytes(slotsPerLayer: 4) < 2 * 1_024 * 1_024 * 1_024)
    }

    @Test func officialMetalLayoutClosesAtPublishedFileSize() {
        #expect(GPTOSS120BLayout.perLayerSharedBytes == 53_849_344)
        #expect(GPTOSS120BLayout.metalLayerSharedOffset(layer: 0) == 1_152_080_640)
        #expect(GPTOSS120BLayout.metalFinalNormOffset == 3_090_657_024)
        #expect(GPTOSS120BLayout.metalOutputHeadOffset == 3_090_662_784)
        #expect(GPTOSS120BLayout.metalFirstExpertOffset == 4_244_553_728)
        #expect(GPTOSS120BLayout.metalExpertOffset(layer: 0, expert: 0) == 4_244_553_728)
        let end = GPTOSS120BLayout.metalExpertOffset(layer: 35, expert: 127)
            + GPTOSS120BLayout.expertBytes
        #expect(end == GPTOSS120BLayout.metalModelBytes)
    }

    @Test func attentionAlternatesSlidingThenFull() {
        let mask = GPTOSS120BLayout.fullAttentionLayerMask
        #expect(mask.count == 36)
        #expect(mask[0] == 0)
        #expect(mask[1] == 1)
        #expect(mask.reduce(0) { $0 + Int($1) } == 18)
    }
}
