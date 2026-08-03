// BF16 and MXFP4 operations follow OpenAI's Apache-2.0 gpt-oss Metal
// reference, commit 7b583341fe16729127f6d5b94a7b09ccae97e1a1. Adapted for a compact
// decode-only probe, streamed expert buffers, and runtime source compilation.

#include <metal_common>
#include <metal_compute>
#include <metal_math>
#include <metal_simdgroup>
#include <metal_stdlib>

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

using namespace metal;

kernel void gptoss_bf16_rmsnorm(
    const device float4* input [[buffer(0)]],
    const device bfloat4* gain [[buffer(1)]],
    device float4* output [[buffer(2)]],
    constant uint& vectorCount [[buffer(3)]],
    uint threadID [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[32];
    float4 squareSum4 = 0.0f;
    for (uint index = threadID; index < vectorCount; index += 1024) {
        const float4 value = input[index];
        squareSum4 = metal::fma(value, value, squareSum4);
    }
    const float2 squareSum2 = squareSum4.xy + squareSum4.zw;
    const float squareSum = metal::simd_sum(squareSum2.x + squareSum2.y);
    if (metal::simd_is_first()) {
        partials[simdgroup] = squareSum;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float total = lane < 32 ? partials[lane] : 0.0f;
    total = metal::simd_sum(total);
    const float inverseRMS = metal::precise::rsqrt(
        total / static_cast<float>(vectorCount * 4) + 1e-5f
    );
    for (uint index = threadID; index < vectorCount; index += 1024) {
        output[index] = input[index] * inverseRMS * static_cast<float4>(gain[index]);
    }
}

kernel void gptoss_bf16_matvec(
    const device float4* input [[buffer(0)]],
    const device bfloat4* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& columnVectors [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    const uint row = group * simdgroups + simdgroup;
    if (row >= rows) {
        return;
    }
    input += lane;
    weight += row * columnVectors + lane;
    float4 sum4 = 0.0f;
    for (uint index = lane; index < columnVectors; index += 32) {
        sum4 = metal::fma(*input, static_cast<float4>(*weight), sum4);
        input += 32;
        weight += 32;
    }
    const float2 sum2 = sum4.xy + sum4.zw;
    const float sum = metal::simd_sum(sum2.x + sum2.y);
    if (metal::simd_is_first()) {
        output[row] = sum + static_cast<float>(bias[row]);
    }
}

kernel void gptoss_decode_attention_token_zero(
    const device float* qkv [[buffer(0)]],
    const device bfloat* sinks [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint head [[thread_position_in_grid]]
) {
    if (head >= 64) {
        return;
    }
    constexpr uint headDimension = 64;
    constexpr uint queryCount = 64 * headDimension;
    constexpr uint keyValueCount = 8 * headDimension;
    constexpr uint queriesPerKVHead = 8;
    constexpr float yarnMultiplier = 1.3465735902799727f;
    const uint kvHead = head / queriesPerKVHead;
    float score = 0.0f;
    for (uint channel = 0; channel < headDimension; ++channel) {
        const float query = qkv[head * headDimension + channel] * yarnMultiplier;
        const float key = qkv[queryCount + kvHead * headDimension + channel]
            * yarnMultiplier;
        score = metal::fma(query, key, score);
    }
    const float tokenWeight = 1.0f / (
        1.0f + metal::precise::exp(static_cast<float>(sinks[head]) - score)
    );
    const uint valueOffset = queryCount + keyValueCount + kvHead * headDimension;
    for (uint channel = 0; channel < headDimension; ++channel) {
        output[head * headDimension + channel] = tokenWeight * qkv[valueOffset + channel];
    }
}

kernel void gptoss_rope_store_kv(
    device float2* qkv [[buffer(0)]],
    device float2* kv [[buffer(1)]],
    constant uint& position [[buffer(2)]],
    constant uint& maxTokens [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    constexpr uint pairsPerHead = 32;
    constexpr uint queryHeads = 64;
    constexpr uint keyValueHeads = 8;
    if (index >= (queryHeads + keyValueHeads) * pairsPerHead) {
        return;
    }

    const uint head = index / pairsPerHead;
    const uint pair = index % pairsPerHead;
    const float dimension = static_cast<float>(pair);
    const float baseFrequency = metal::precise::exp(
        dimension * (-metal::precise::log(150000.0f) / 32.0f)
    );
    const float alpha = metal::saturate(metal::fma(
        dimension, 0.1074663f, -0.8697008f
    ));
    const float frequency = metal::mix(baseFrequency, baseFrequency * 0.03125f, alpha);
    float cosine;
    const float sine = metal::precise::sincos(
        static_cast<float>(position) * frequency, cosine
    ) * 1.3465736f;
    cosine *= 1.3465736f;

    const float2 input = qkv[index];
    const float2 rotated = {
        input.x * cosine - input.y * sine,
        input.x * sine + input.y * cosine,
    };
    qkv[index] = rotated;

    if (head >= queryHeads) {
        const uint kvHead = head - queryHeads;
        const uint cacheOffset = (kvHead * maxTokens + position) * 64 + pair;
        kv[cacheOffset] = rotated;
        kv[cacheOffset + pairsPerHead] = qkv[
            (queryHeads + keyValueHeads + kvHead) * pairsPerHead + pair
        ];
    }
}

// One simdgroup handles eight query heads sharing one KV head.
kernel void gptoss_decode_attention(
    const device float2* qkv [[buffer(0)]],
    const device float2* kv [[buffer(1)]],
    const device bfloat* sinks [[buffer(2)]],
    device float2* output [[buffer(3)]],
    constant uint& position [[buffer(4)]],
    constant uint& maxTokens [[buffer(5)]],
    constant uint& window [[buffer(6)]],
    uint kvHead [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint queriesPerKVHead = 8;
    constexpr uint pairsPerHead = 32;
    if (kvHead >= 8 || lane >= pairsPerHead) {
        return;
    }

    float2 query[queriesPerKVHead];
    float2 sum[queriesPerKVHead];
    float maximum[queriesPerKVHead];
    float denominator[queriesPerKVHead];
    for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
        const uint head = kvHead * queriesPerKVHead + queryIndex;
        query[queryIndex] = qkv[head * pairsPerHead + lane];
        sum[queryIndex] = 0.0f;
        maximum[queryIndex] = static_cast<float>(sinks[head]);
        denominator[queryIndex] = 1.0f;
    }

    const uint end = position + 1;
    const uint start = end > window ? end - window : 0;
    for (uint token = start; token < end; ++token) {
        const uint cacheOffset = (kvHead * maxTokens + token) * 64;
        const float2 key = kv[cacheOffset + lane];
        const float2 value = kv[cacheOffset + pairsPerHead + lane];
        for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
            const float score = metal::simd_sum(metal::dot(query[queryIndex], key));
            const float nextMaximum = metal::max(maximum[queryIndex], score);
            const float oldScale = metal::precise::exp(
                maximum[queryIndex] - nextMaximum
            );
            const float tokenScale = metal::precise::exp(score - nextMaximum);
            denominator[queryIndex] = metal::fma(
                denominator[queryIndex], oldScale, tokenScale
            );
            sum[queryIndex] = metal::fma(
                value, tokenScale, sum[queryIndex] * oldScale
            );
            maximum[queryIndex] = nextMaximum;
        }
    }

    for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
        const uint head = kvHead * queriesPerKVHead + queryIndex;
        output[head * pairsPerHead + lane] = sum[queryIndex] / denominator[queryIndex];
    }
}

kernel void gptoss_rope_store_kv_fp16(
    device float2* qkv [[buffer(0)]],
    device half2* kv [[buffer(1)]],
    constant uint& position [[buffer(2)]],
    constant uint& maxTokens [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    constexpr uint pairsPerHead = 32;
    constexpr uint queryHeads = 64;
    constexpr uint keyValueHeads = 8;
    if (index >= (queryHeads + keyValueHeads) * pairsPerHead) {
        return;
    }

    const uint head = index / pairsPerHead;
    const uint pair = index % pairsPerHead;
    const float dimension = static_cast<float>(pair);
    const float baseFrequency = metal::precise::exp(
        dimension * (-metal::precise::log(150000.0f) / 32.0f)
    );
    const float alpha = metal::saturate(metal::fma(
        dimension, 0.1074663f, -0.8697008f
    ));
    const float frequency = metal::mix(baseFrequency, baseFrequency * 0.03125f, alpha);
    float cosine;
    const float sine = metal::precise::sincos(
        static_cast<float>(position) * frequency, cosine
    ) * 1.3465736f;
    cosine *= 1.3465736f;

    const float2 input = qkv[index];
    const float2 rotated = {
        input.x * cosine - input.y * sine,
        input.x * sine + input.y * cosine,
    };
    qkv[index] = rotated;

    if (head >= queryHeads) {
        const uint kvHead = head - queryHeads;
        const uint cacheOffset = (kvHead * maxTokens + position) * 64 + pair;
        kv[cacheOffset] = static_cast<half2>(rotated);
        kv[cacheOffset + pairsPerHead] = static_cast<half2>(qkv[
            (queryHeads + keyValueHeads + kvHead) * pairsPerHead + pair
        ]);
    }
}

kernel void gptoss_decode_attention_fp16(
    const device float2* qkv [[buffer(0)]],
    const device half2* kv [[buffer(1)]],
    const device bfloat* sinks [[buffer(2)]],
    device float2* output [[buffer(3)]],
    constant uint& position [[buffer(4)]],
    constant uint& maxTokens [[buffer(5)]],
    constant uint& window [[buffer(6)]],
    uint kvHead [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint queriesPerKVHead = 8;
    constexpr uint pairsPerHead = 32;
    if (kvHead >= 8 || lane >= pairsPerHead) {
        return;
    }

    float2 query[queriesPerKVHead];
    float2 sum[queriesPerKVHead];
    float maximum[queriesPerKVHead];
    float denominator[queriesPerKVHead];
    for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
        const uint head = kvHead * queriesPerKVHead + queryIndex;
        query[queryIndex] = qkv[head * pairsPerHead + lane];
        sum[queryIndex] = 0.0f;
        maximum[queryIndex] = static_cast<float>(sinks[head]);
        denominator[queryIndex] = 1.0f;
    }

    const uint end = position + 1;
    const uint start = end > window ? end - window : 0;
    for (uint token = start; token < end; ++token) {
        const uint cacheOffset = (kvHead * maxTokens + token) * 64;
        const float2 key = static_cast<float2>(kv[cacheOffset + lane]);
        const float2 value = static_cast<float2>(kv[cacheOffset + pairsPerHead + lane]);
        for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
            const float score = metal::simd_sum(metal::dot(query[queryIndex], key));
            const float nextMaximum = metal::max(maximum[queryIndex], score);
            const float oldScale = metal::precise::exp(
                maximum[queryIndex] - nextMaximum
            );
            const float tokenScale = metal::precise::exp(score - nextMaximum);
            denominator[queryIndex] = metal::fma(
                denominator[queryIndex], oldScale, tokenScale
            );
            sum[queryIndex] = metal::fma(
                value, tokenScale, sum[queryIndex] * oldScale
            );
            maximum[queryIndex] = nextMaximum;
        }
    }

    for (uint queryIndex = 0; queryIndex < queriesPerKVHead; ++queryIndex) {
        const uint head = kvHead * queriesPerKVHead + queryIndex;
        output[head * pairsPerHead + lane] = sum[queryIndex] / denominator[queryIndex];
    }
}

kernel void gptoss_add_vectors(
    const device float* left [[buffer(0)]],
    const device float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    if (index < count) {
        output[index] = left[index] + right[index];
    }
}

kernel void gptoss_weighted_accumulate(
    const device float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& weight [[buffer(2)]],
    constant uint& replace [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    if (index < 2880) {
        output[index] = replace != 0
            ? input[index] * weight
            : metal::fma(input[index], weight, output[index]);
    }
}

inline float gptoss_mxfp4_dot(
    const device float4* input,
    const device uint4* blocks,
    const device uchar* scales,
    uint row,
    uint columnGroups,
    uint lane
) {
    input += 8 * lane;
    blocks += row * columnGroups + lane;
    scales += row * columnGroups + lane;
    uint iterations = (columnGroups - lane + 31) / 32;
    float4 sum4 = 0.0f;

    do {
        const uint4 packed = *blocks;
        const float scale = as_type<float>(static_cast<uint>(*scales) << 23);
        uint4 even = (packed + packed) & 0x1E1E1E1Eu;
        uint4 odd = (packed >> 3) & 0x1E1E1E1Eu;
        even = (even + 0x70707070u) & 0x8E8E8E8Eu;
        odd = (odd + 0x70707070u) & 0x8E8E8E8Eu;

        const uint4 w26AEIMQU = even & 0xFF00FF00u;
        const uint4 w048CGKOS = (even << 8) & 0xFF00FF00u;
        const uint4 w37BFJNRV = odd & 0xFF00FF00u;
        const uint4 w159DHLPT = (odd << 8) & 0xFF00FF00u;
        const float4 w048C = static_cast<float4>(as_type<half4>(w048CGKOS.xy));
        const float4 wGKOS = static_cast<float4>(as_type<half4>(w048CGKOS.zw));
        const float4 w26AE = static_cast<float4>(as_type<half4>(w26AEIMQU.xy));
        const float4 wIMQU = static_cast<float4>(as_type<half4>(w26AEIMQU.zw));
        const float4 w159D = static_cast<float4>(as_type<half4>(w159DHLPT.xy));
        const float4 wHLPT = static_cast<float4>(as_type<half4>(w159DHLPT.zw));
        const float4 w37BF = static_cast<float4>(as_type<half4>(w37BFJNRV.xy));
        const float4 wJNRV = static_cast<float4>(as_type<half4>(w37BFJNRV.zw));

        const float4 w0123 = {w048C.x, w159D.x, w26AE.x, w37BF.x};
        const float4 w4567 = {w048C.y, w159D.y, w26AE.y, w37BF.y};
        const float4 w89AB = {w048C.z, w159D.z, w26AE.z, w37BF.z};
        const float4 wCDEF = {w048C.w, w159D.w, w26AE.w, w37BF.w};
        const float4 wGHIJ = {wGKOS.x, wHLPT.x, wIMQU.x, wJNRV.x};
        const float4 wKLMN = {wGKOS.y, wHLPT.y, wIMQU.y, wJNRV.y};
        const float4 wOPQR = {wGKOS.z, wHLPT.z, wIMQU.z, wJNRV.z};
        const float4 wSTUV = {wGKOS.w, wHLPT.w, wIMQU.w, wJNRV.w};

        float4 partial0 = input[0] * w0123;
        float4 partial1 = input[1] * w4567;
        partial0 = metal::fma(input[2], w89AB, partial0);
        partial1 = metal::fma(input[3], wCDEF, partial1);
        partial0 = metal::fma(input[4], wGHIJ, partial0);
        partial1 = metal::fma(input[5], wKLMN, partial1);
        partial0 = metal::fma(input[6], wOPQR, partial0);
        partial1 = metal::fma(input[7], wSTUV, partial1);
        sum4 = metal::fma(partial0, scale, sum4);
        sum4 = metal::fma(partial1, scale, sum4);

        input += 8 * 32;
        blocks += 32;
        scales += 32;
    } while (--iterations != 0);

    const float2 sum2 = sum4.xy + sum4.zw;
    return metal::simd_sum(sum2.x + sum2.y);
}

kernel void gptoss_mxfp4_swiglu(
    const device float4* input [[buffer(0)]],
    const device uint4* blocks [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device bfloat* bias [[buffer(3)]],
    device float* output [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint threadID [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup float projected[8];
    const uint row = group * simdgroups + simdgroup;
    float sum = gptoss_mxfp4_dot(input, blocks, scales, row, 90, lane);
    if (metal::simd_is_first()) {
        projected[simdgroup] = sum + static_cast<float>(bias[row]);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (threadID * 2 < simdgroups) {
        const float swishInput = metal::min(projected[threadID * 2], 7.0f);
        const float linearInput = metal::clamp(projected[threadID * 2 + 1], -7.0f, 7.0f);
        const float swish = swishInput
            / (1.0f + metal::precise::exp(-1.702f * swishInput));
        output[group * (simdgroups / 2) + threadID] = metal::fma(
            swish, linearInput, swish
        );
    }
}

kernel void gptoss_mxfp4_down(
    const device float4* input [[buffer(0)]],
    const device uint4* blocks [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device bfloat* bias [[buffer(3)]],
    device float* output [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    const uint row = group * simdgroups + simdgroup;
    float sum = gptoss_mxfp4_dot(input, blocks, scales, row, 90, lane);
    if (metal::simd_is_first()) {
        output[row] = sum + static_cast<float>(bias[row]);
    }
}
