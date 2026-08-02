#!/usr/bin/env python3
"""Independent MLX oracle for Scripts/gptoss-one-layer-probe.swift."""

import math
import os
import struct
import sys

import mlx.core as mx

HIDDEN = 2880
INTERMEDIATE = 2880
HEAD_DIM = 64
HEADS = 64
KV_HEADS = 8
EXPERTS = 128
QKV_DIM = HEAD_DIM * (HEADS + 2 * KV_HEADS)
FP4 = mx.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=mx.float32,
)


def raw(path):
    with open(path, "rb") as file:
        return mx.array(bytearray(file.read()), dtype=mx.uint8)


def bf16_matvec(data, weight_offset, bias_offset, rows, columns, vector):
    weights = data[weight_offset : weight_offset + rows * columns * 2].view(mx.bfloat16)
    weights = weights.reshape(rows, columns).astype(mx.float32)
    bias = data[bias_offset : bias_offset + rows * 2].view(mx.bfloat16).astype(mx.float32)
    return weights @ vector + bias


def rms_norm(vector, data, gain_offset):
    gain = data[gain_offset : gain_offset + HIDDEN * 2].view(mx.bfloat16).astype(mx.float32)
    return vector * mx.rsqrt(mx.mean(vector * vector) + 1e-5) * gain


def mxfp4_matvec(data, block_offset, scale_offset, bias_offset, rows, columns, vector):
    packed = data[block_offset : block_offset + rows * columns // 2].reshape(rows, columns // 2)
    nibbles = mx.stack((packed & 0x0F, packed >> 4), axis=-1).reshape(rows, columns)
    scales = data[scale_offset : scale_offset + rows * columns // 32]
    scales = mx.exp(
        (scales.reshape(rows, columns // 32).astype(mx.float32) - 141) * math.log(2)
    )
    weights = FP4[nibbles] * mx.repeat(scales, 32, axis=1)
    bias = data[bias_offset : bias_offset + rows * 2].view(mx.bfloat16).astype(mx.float32)
    return weights @ vector + bias


def route(vector, shared):
    attention_input = rms_norm(vector, shared, 0)
    qkv_weight = HIDDEN * 2
    qkv_bias = qkv_weight + QKV_DIM * HIDDEN * 2
    sink_offset = qkv_bias + QKV_DIM * 2
    out_weight = sink_offset + HEADS * 2
    out_bias = out_weight + HIDDEN * HEADS * HEAD_DIM * 2
    mlp_norm = out_bias + HIDDEN * 2
    router_weight = mlp_norm + HIDDEN * 2
    router_bias = router_weight + EXPERTS * HIDDEN * 2

    qkv = bf16_matvec(shared, qkv_weight, qkv_bias, QKV_DIM, HIDDEN, attention_input)
    qkv[: HEADS * HEAD_DIM + KV_HEADS * HEAD_DIM] *= 0.1 * math.log(32) + 1
    query = qkv[: HEADS * HEAD_DIM].reshape(HEADS, HEAD_DIM)
    key = qkv[HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].reshape(KV_HEADS, HEAD_DIM)
    value = qkv[(HEADS + KV_HEADS) * HEAD_DIM :].reshape(KV_HEADS, HEAD_DIM)
    key = mx.repeat(key, HEADS // KV_HEADS, axis=0)
    value = mx.repeat(value, HEADS // KV_HEADS, axis=0)
    sinks = shared[sink_offset : sink_offset + HEADS * 2].view(mx.bfloat16).astype(mx.float32)
    token_weight = 1 / (1 + mx.exp(sinks - mx.sum(query * key, axis=1)))
    attention = (value * token_weight[:, None]).reshape(-1)
    post_attention = vector + bf16_matvec(
        shared, out_weight, out_bias, HIDDEN, HEADS * HEAD_DIM, attention
    )
    normalized = rms_norm(post_attention, shared, mlp_norm)
    logits = bf16_matvec(shared, router_weight, router_bias, EXPERTS, HIDDEN, normalized)
    ids = mx.argsort(logits)[-4:][::-1]
    selected = logits[ids]
    weights = mx.exp(selected - mx.max(selected))
    weights /= mx.sum(weights)
    return post_attention, normalized, ids, weights


def run_expert(vector, data):
    swiglu_blocks = 2 * INTERMEDIATE * HIDDEN // 2
    swiglu_scales = 2 * INTERMEDIATE * HIDDEN // 32
    swiglu_bias = 2 * INTERMEDIATE * 2
    first = mxfp4_matvec(
        data, 0, swiglu_blocks, swiglu_blocks + swiglu_scales,
        2 * INTERMEDIATE, HIDDEN, vector,
    )
    swish_input = mx.minimum(first[::2], 7)
    linear_input = mx.clip(first[1::2], -7, 7)
    activated = swish_input / (1 + mx.exp(-1.702 * swish_input)) * (linear_input + 1)
    down_blocks = swiglu_blocks + swiglu_scales + swiglu_bias
    return mxfp4_matvec(
        data,
        down_blocks,
        down_blocks + HIDDEN * INTERMEDIATE // 2,
        down_blocks + HIDDEN * INTERMEDIATE // 2 + HIDDEN * INTERMEDIATE // 32,
        HIDDEN,
        INTERMEDIATE,
        activated,
    )


def main():
    if len(sys.argv) != 6:
        raise SystemExit("usage: gptoss-one-layer-mlx.py SHARED ID:EXPERT ...")
    shared = raw(sys.argv[1])
    vector = mx.sin(mx.arange(HIDDEN) * 0.013) * 0.125 + mx.cos(mx.arange(HIDDEN) * 0.007) * 0.0625
    post_attention, normalized, ids, weights = route(vector, shared)
    mx.eval(ids, weights)
    expert_ids = ids.tolist()
    paths = {int(item.split(":", 1)[0]): item.split(":", 1)[1] for item in sys.argv[2:]}
    mixture = mx.zeros((HIDDEN,), dtype=mx.float32)
    for rank, expert_id in enumerate(expert_ids):
        mixture += run_expert(normalized, raw(paths[expert_id])) * weights[rank]
    output = post_attention + mixture
    mx.eval(output)
    values = output.tolist()
    print("Experts:", ",".join(map(str, expert_ids)))
    print("Weights:", ",".join(f"{value:.9g}" for value in weights.tolist()))
    print("Output[0..<8]:", ",".join(f"{value:.9g}" for value in values[:8]))
    print(f"Output sum: {sum(values):.9g}")
    print(f"Output L2: {math.sqrt(sum(value * value for value in values)):.9g}")
    if path := os.environ.get("GPTOSS_LAYER_OUTPUT"):
        with open(path, "rb") as file:
            swift = struct.unpack(f"<{HIDDEN}f", file.read())
        differences = [abs(left - right) for left, right in zip(values, swift)]
        print(f"Swift max abs error: {max(differences):.9g}")
        print(f"Swift RMSE: {math.sqrt(sum(value * value for value in differences) / HIDDEN):.9g}")


if __name__ == "__main__":
    main()
