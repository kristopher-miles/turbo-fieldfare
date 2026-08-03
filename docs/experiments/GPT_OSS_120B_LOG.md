# GPT-OSS-120B research log

This log records reproducible experiments for adapting TurboFieldfare's
expert-streaming runtime to `openai/gpt-oss-120b`. The runtime target is a
16 GiB combined weights/cache/context budget. Smaller Macs are out of scope.

## Storage rule

Keep one full model artifact at most. Small fixtures and temporary I/O probe
files are allowed, but temporary probe files are deleted after measurement.
The preferred full artifact is OpenAI's preconverted Metal `model.bin`, because
it preserves the released MXFP4 MoE weights and avoids a second repack copy.

## Sources pinned for the investigation

- TurboFieldfare upstream: `drumih/turbo-fieldfare@b230bfa`
- OpenAI reference code: `openai/gpt-oss@7b583341`
- OpenAI Metal model revision: Hugging Face commit
  `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`
- Metal model object: 65,238,253,568 bytes, byte-range capable, linked SHA-256
  `0f3d5b8a213f146ec29296dad5c3370844d95ba9d21e8dc49f7e61e6e9ee9042`

## Target machine

- MacBook Pro `Mac15,10`
- Apple M3 Max, 14 CPU cores (10 performance, 4 efficiency)
- 36 GB unified memory; experiments enforce a 16 GiB runtime target
- macOS 26, Darwin 25.5.0
- Apple Swift 6.3.3
- Internal APFS volume: 221 GiB free at start

## Derived storage budget

OpenAI's Metal layout stores the two MoE projections, their MXFP4 block scales,
and BF16 biases contiguously per expert. For hidden/intermediate size 2,880:

| Component | Bytes per expert |
| --- | ---: |
| SwiGLU blocks | 8,294,400 |
| SwiGLU scales | 518,400 |
| SwiGLU bias | 11,520 |
| Down blocks | 4,147,200 |
| Down scales | 259,200 |
| Down bias | 5,760 |
| **Total** | **13,236,480** |

Four slots for each of 36 layers reserve 1,906,053,120 bytes (1.775 GiB).
The official Metal file's BF16 shared region is approximately 4.24 GB, before
KV cache and scratch. This is already compatible with the 16 GiB research
budget without secondary dense-weight quantization, though later quantization
would leave more room for context and cache.

## Experiment ledger

### G120-000 — Workspace and baseline

**Status:** environment blocker identified; research can continue.

- Cloned upstream into `turbo-fieldfare-gpt-oss` and created branch
  `research/gpt-oss-120b`.
- Renamed the public checkout remote to `upstream`; a user-owned `origin` will
  be added after GitHub CLI authentication is repaired.
- The unmodified package does not parse with the currently selected Command
  Line Tools: its ManifestAPI does not expose `.v26`, and using the equivalent
  string platform target then exposes a compiler/ManifestAPI ABI mismatch.
- No full Xcode installation or alternate toolchain is present.
- Direct `swiftc` compilation remains available for dependency-free probes.

Exact failed command:

```text
swift build -c release
```

Primary error:

```text
Package.swift:7:17: error: reference to member 'v26' cannot be resolved
```

### G120-001 — Candidate checkpoint/layout selection

**Status:** pass.

OpenAI already publishes an accurate Apple Metal implementation and one
preconverted 65.24 GB model object. Its layout is a useful source format for
TurboFieldfare: shared weights occupy a prefix, followed by 36 layer regions;
each layer contains 128 fixed-size, expert-contiguous blobs. This means the
fork can stream expert byte ranges directly from the official file and avoid
holding both a source checkpoint and a `.gturbo` repack.

The official runtime maps and advises the complete weight object, so it is not
itself the low-memory solution. The fork will reuse TurboFieldfare's bounded
`pread` cache and treat the OpenAI layout as its on-disk source.

**Decision:** use OpenAI's official Metal object, not a community MLX/GGUF
requantization, unless numerical or range-layout validation later fails.

### G120-002 — MXFP4 decode and storage arithmetic

**Status:** pass.

Added a Swift E2M1 decoder for both the released checkpoint scale encoding and
OpenAI's Metal-file encoding. The Metal converter adds 14 to each stored scale;
the decoder removes that offset and produces the same values as the checkpoint
path. Tests cover all 16 E2M1 values, low/high nibble order, exponent scaling,
the exact expert layout, four-slot cache size, and the 18/18 alternating
attention mask.

The selected macOS 26.5 SDK is built with Swift 6.3.2 while `swiftc` is 6.3.3.
For this dependency-free check, the installed macOS 15.4 SDK is compatible:

```text
swiftc -O \
  -sdk /Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk \
  -target arm64-apple-macosx15.0 \
  -module-cache-path /tmp/gptoss-swift-module-cache \
  Sources/TurboFieldfare/Infrastructure/ModelIO/Quantization.swift \
  Sources/TurboFieldfare/Infrastructure/ModelIO/GPTOSS120BLayout.swift \
  Scripts/gptoss-stage2-probe.swift \
  -o /tmp/gptoss-stage2-probe
```

Probe output:

```text
MXFP4 decode: PASS
Expert bytes: 13236480
Four-slot cache bytes: 1906053120
```

### G120-003 — Four-expert cold I/O ceiling

**Status:** pass for continued research; interactive speed remains unproven.

The probe prepares exactly 1,906,053,120 incompressible bytes through an
`F_NOCACHE` descriptor. A run performs four parallel 13,236,480-byte `pread`s
per layer for 36 layers in a deterministic permutation. Each reported cold
sample follows a fresh no-cache preparation so the previous read cannot be
served from unchanged cached pages.

| Sample | Seconds/token | GiB/s | I/O-only tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 0.309 | 5.738 | 3.232 |
| 2 | 0.432 | 4.113 | 2.317 |
| 3 | 0.441 | 4.026 | 2.268 |
| **Median** | **0.432** | **4.113** | **2.317** |

Two immediate reruns without rewriting the file completed in about 0.105 s
(~9.5 I/O-only tok/s). They are rejected as unified page-cache artifacts;
`F_NOCACHE` did not evict pages already populated by the previous read.

Protocol notes:

- The 1.775 GiB payload is exact, but compacted into one temporary file rather
  than spread across the final 65.24 GB object.
- The deterministic permutation models scattered large reads, not real router
  traces or cache hits.
- The number excludes attention, routing, MXFP4 matrix work, synchronization,
  sampling, KV traffic, and contention with mapped dense weights.
- The temporary 1.906 GB file was deleted after measurement.

**Decision:** the SSD clears the 300–500 ms cold-read gate at the median, but
only barely after adding compute. Continue to a real expert-range and one-layer
numerical gate before downloading the complete model.

### G120-004 — Real layer-0 numerical implementation

**Status:** pass.

Downloaded only the official Metal-file ranges needed for one decode layer:

- Layer-0 shared BF16 tensors: 53,849,344 bytes, SHA-256
  `09735fc11ac5e4c9226edb19d22d51bea833457586d7d23a1fd11f55991cee6d`.
- Router-selected experts 117, 39, 7, and 46: 13,236,480 bytes each.
- Expert SHA-256 values, in route order:
  `bc9757f67f1aad74b723f67e90879a1cd9eb3bdd9f1158cf2e2a13328c9e1054`,
  `ee12b5394e794b8d99b06d59aa4affbb931e6d2fabdf9a975a21a369e5ec3033`,
  `af643453e2f29880d3ed4549d6dd90cdaa68dd3a22b15cd6a6419f93eeeb4c34`,
  and `0bfb24ba2a4858fb47dc2ced9b5d7a66e060a4364aae56a352217270bfbc5744`.

The Swift CPU oracle runs attention RMSNorm, QKV, position-zero YaRN, the
attention sink, output projection/residual, MLP RMSNorm, top-4 routing,
MXFP4 SwiGLU and down projections for all four experts, routed reduction, and
the final residual. It uses the deterministic input defined by
`gptoss-one-layer-probe.swift`.

Swift result:

```text
Experts: 117,39,7,46
Weights: 0.351707429,0.268993437,0.19683373,0.182465479
Output[0..<8]: -0.916777611,8.60730076,-4.45275974,0.771379948,-7.0575881,-3.27585959,-5.05733538,2.8102622
Output sum: 470.856903
Output L2: 616.545898
```

An independent MLX implementation on the Metal GPU consumed the same official
byte ranges. It selected the same four experts. Across all 2,880 output values:

```text
Swift max abs error: 0.000350952148
Swift RMSE: 3.15893106e-05
```

This is consistent with different float reduction orders and clears the
one-layer numerical gate. The partial 107 MB weight set is temporary and is
not a second full model.

**Decision:** proceed to the streamed Metal decode backend using the official
65.24 GB object as the sole full model artifact.

### G120-005 — Package/Metal build prerequisite

**Status:** blocked by host developer tools.

The selected Command Line Tools combine a Swift 6.3.3 compiler with macOS 26.5
SDK Swift modules built by 6.3.2. SwiftPM's ManifestAPI also fails to expose
supported platform constants and does not link when string platform versions
are used. A temporary macOS 15/iOS 18 manifest declaration failed at the same
manifest-compilation stage and was reverted without a commit.

The dependency-free probes compile with the installed macOS 15.4 SDK, and MLX
can access the Metal GPU outside the sandbox. The full package cannot build,
and `xcrun` cannot find the `metal` compiler. Apple's update catalog currently
offers only the restart-requiring macOS 26.6 update, not a separate Command
Line Tools repair.

**Decision:** do not spend 65 GB on the full model until matching Xcode/Command
Line Tools with the Metal compiler are installed. Continue from this commit
after that prerequisite is repaired.

The remote GitHub fork is also pending: `gh` is configured for
`kristopher-miles`, but its token is invalid. Local commits are preserved on
`research/gpt-oss-120b`, with the public repository configured as `upstream`.

### G120-006 — Direct runtime-compiled Metal expert

**Status:** pass; supersedes the Metal-compiler portion of G120-005.

TurboFieldfare already compiles `.metal` source with
`MTLDevice.makeLibrary(source:)`. A direct `swiftc` executable can use that
same path with the compatible macOS 15.4 SDK, bypassing both broken SwiftPM
manifest compilation and the missing offline `metal` command.

The probe runs the real layer-0 expert 117 through two runtime-compiled MXFP4
kernels: the 5,760-row projection plus GPT-OSS SwiGLU, followed by the
2,880-row down projection. The weight bytes enter a 2 MiB-aligned shared Metal
buffer through TurboFieldfare's existing `PreadExpertStreamer`; the GPU path
does not copy them into a second Metal allocation.

Steady-state result after one warm-up, median of 20 executions:

```text
Expert pread: 1.509 ms
Metal expert median: 0.532 ms
Max abs error: 9.53674316e-06
RMSE: 3.42649145e-07
```

The 1.509 ms read is a warm 13 MB slice-file read and is not an SSD or
end-to-end performance claim. The Metal result covers one complete expert and
matches the CPU oracle across all 2,880 outputs.

**Decision:** continue backend development with a direct research executable.
SwiftPM packaging remains blocked, but neither Metal compilation nor expert
streaming is blocked. At four experts per layer, routed expert compute is
roughly 2.1 ms/layer before scheduling and reduction overhead; cold SSD I/O
remains the dominant measured cost.

### G120-007 — Single-file low-memory loader

**Status:** pass.

Added a strict loader for the pinned OpenAI Metal object. It validates the
65,238,253,568-byte file and architecture/tokenizer header, maps only the
4,242,751,488-byte shared-weight region, and reuses `PreadExpertStreamer` to
create four cache slots for each of 36 layer regions inside the same file.

The direct probe used a logically exact 65.24 GB sparse fixture. Its physical
disk usage was 16 KiB; it was deleted immediately after the test.

```text
Common mapped bytes: 4242751488
Layer streamers: 36
Expert slots: 144
Expert slot bytes: 1906053120
```

The 4.24 GB common region successfully wrapped in one `MTLBuffer`, and the
1.906 GB expert-slot capacity allocated lazily without touching every page.
This establishes the initial static model/cache budget at about 6.15 GB before
KV cache, scratch, live pages retained by the filesystem, and application
overhead.

**Decision:** the official file can be the sole model artifact. No `.gturbo`
expert repack is required for the first GPT-OSS backend.

### G120-008 — Resident BF16 Metal route

**Status:** pass.

Added the minimal decode kernels needed to run layer 0 from its official BF16
shared-weight slice: RMSNorm, generic BF16 matrix-vector multiplication,
single-token grouped-query attention, residual addition, the second RMSNorm,
and router projection. The probe compares Metal with the independent Swift CPU
oracle using the same deterministic input as G120-004.

The 53,849,344-byte range matched the pinned SHA-256 before execution. After
one warm-up, the median of 20 complete shared-path command buffers was:

```text
post-attention max abs error: 4.19616699e-05
post-attention RMSE: 4.94557707e-06
normalized MLP input max abs error: 2.05039978e-05
normalized MLP input RMSE: 3.64382572e-06
Metal shared path median: 0.569 ms
CPU experts: 117,39,7,46
GPU experts: 117,39,7,46
CPU weights: 0.351707429,0.268993437,0.19683373,0.182465479
GPU weights: 0.351705551,0.268992513,0.196835876,0.182466045
```

**Decision:** the official BF16 shared layout is directly usable and its
decode computation is small relative to cold expert I/O. Next combine the
shared route with four streamed experts and a weighted reduction for a full
one-layer Metal validation.

### G120-009 — Complete streamed-expert Metal layer

**Status:** pass.

Extended the probe to load the four layer-0 experts chosen by the GPU router
through `PreadExpertStreamer`'s aligned, no-copy Metal buffers. The GPU runs
both MXFP4 projections for each expert, applies the router weights, reduces
the mixture, and adds the attention residual. All weights are official byte
ranges; each expert slice has the expected exact 13,236,480-byte size.

After one warm-up, medians of 20 executions were:

```text
Metal shared path median: 0.624 ms
Metal four-expert path median: 1.307 ms
full layer max abs error: 0.00032043457
full layer RMSE: 2.87678249e-05
Full output[0..<8]: -0.916771054,8.60731888,-4.45278549,0.771389008,
                    -7.05758381,-3.27582312,-5.05732822,2.81028843
```

The compute-only sum is approximately 1.93 ms/layer, or about 70 ms for 36
layers if later layers behave similarly. This does not include cold expert
reads; the G120-003 median of 432 ms/token for 1.775 GiB of uncached reads is
still the relevant worst-case I/O measurement.

**Decision:** numerical correctness and per-layer compute are no longer the
primary risk. Build the smallest 36-layer decode loop next, keeping four
expert slots per layer and a short bounded KV cache, before downloading the
sole 65 GB model artifact.

### G120-010 — 36-layer token-zero backend

**Status:** pass for token zero; KV-backed subsequent tokens remain open.

Promoted the validated kernels into a reusable backend and ran all 36 layers
through the strict single-file loader. The test used a logically exact 65.24
GB sparse fixture with valid metadata and zero-filled weight holes. It
therefore validates offsets, command scheduling, GPU router readback, four
cache slots per layer, parallel cache fills, and scratch-buffer reuse without
creating a second model artifact.

Two passes in the same process produced:

```text
Layers: 36
Expert slots: 144
Cold shared compute: 361.650 ms
Cold expert reads: 96.206 ms
Cold expert compute: 68.067 ms
Warm shared compute: 18.858 ms
Warm expert reads: 0.065 ms
Warm expert compute: 29.736 ms
Identity max abs error: 0
```

The fixture is deliberately not a model-speed benchmark: sparse zero pages
make expert reads unrealistically cheap, while the first pass includes virtual
memory first-touch costs. The warm pass proves that cache hits avoid rereads,
and the exact identity result proves every layer completed and preserved the
known zero-weight behavior.

**Decision:** the fork can now consume the sole official model file for a real
36-layer token-zero run. Embedding lookup, output head, Harmony tokenization,
and KV-backed token positions are still required for text generation.

### G120-011 — Embedding-to-greedy-token path

**Status:** pass on the exact-layout sparse fixture.

Added BF16 embedding lookup, the final RMSNorm, and the untied 200,014-row
BF16 output head. The layout now accounts for the 5,760-byte final norm between
the transformer layers and unembedding matrix. A standalone real-model probe
accepts the official file and reports a greedy token plus component timings.

The zero-weight fixture deterministically maps token 0 to token 0. Its third,
fully warm pass reported:

```text
Greedy shared compute: 14.991 ms
Greedy expert reads: 0.048 ms
Greedy expert compute: 19.750 ms
Greedy output head: 4.086 ms
Zero-model greedy token: 0
Identity max abs error: 0
```

These numbers validate scheduling and offsets, not real-model speed. The
output-head timing does establish that reading the complete 1.15 GB BF16 head
is feasible on the GPU when its pages are synthetic and warm.

**Decision:** run this exact path on the one official full artifact now being
downloaded. A meaningful chat response still requires KV attention and
Harmony framing; this gate is the first numerically real greedy transition.

### G120-012 — Official 120B artifact and real Metal sweep

**Status:** pass for independent token-zero transitions; autoregressive text
generation remains open.

The official Metal artifact completed at exactly 65,238,253,568 bytes. Its
full SHA-256 is
`0f3d5b8a213f146ec29296dad5c3370844d95ba9d21e8dc49f7e61e6e9ee9042`,
matching the pinned Xet object ID. It is the sole full model artifact and now
lives at `models/metal/model.bin`.

The first run after the download exercised all 36 real layers, streamed 144
real experts, and completed the untied output head:

```text
Input token: 0
Greedy output token: 279
Shared compute: 1925.651 ms
Expert reads: 290.036 ms
Expert compute: 63.964 ms
Output head: 4.103 ms
Total: 2283.754 ms (0.438 token/s)
Peak memory footprint: 2052835608 bytes
```

That pass includes first-touch page faults across the mapped common weights.
After the artifact had been scanned and the filesystem cache was warm, a
ten-transition sweep in one process measured:

```text
Token 0 first pass: 535.631 ms (1.867 token/s)
Token 0 identical-route cache hit: 44.815 ms (22.314 token/s)
Changing-route median: 186.314 ms (5.367 token/s)
Changing-route expert-read range: 76.699...154.642 ms
Maximum resident set size: 1933475840 bytes
Peak memory footprint: 2060077408 bytes
```

The identical-route result is an all-expert-cache-hit upper bound. The
changing-route sweep exercises real router variation but still benefits from
warm filesystem pages and has no KV cache or context. It must not be treated
as sustained text-generation throughput. G120-003's 432 ms median for 1.775
GiB of physical uncached expert reads remains the conservative I/O-only
reference.

**Decision:** stage-two inference is practical enough to continue on this
Mac. The real model fits the probe's four-slot-per-layer design with an
observed process peak near 2.06 GB, although that excludes filesystem cache,
future KV storage, and other system memory. The next meaningful gate is a
bounded KV-backed decode at positions beyond zero, followed by Harmony and a
sustained autoregressive benchmark.

### G120-013 — Bounded KV-backed autoregressive decode

**Status:** pass through position 129 numerically and four real model
transitions end to end.

Added a 4,096-token float32 KV cache with the official head-major interleaved
K/V layout. Its fixed capacity is 603,979,776 bytes (576 MiB) across 36
layers. Even layers use the model's 128-token sliding window; odd layers use
full attention up to the configured cache bound. RoPE uses the exact pinned
artifact's YaRN parameters, and `reset()` reuses the allocation without
retaining sequence state.

A standalone synthetic probe filled 130 positions, then compared Metal with
an independent Swift CPU oracle:

```text
Position 129 sliding max abs error: 9.68575478e-08
Position 129 full max abs error: 8.94069672e-08
Sliding/full max difference: 0.00352403522
```

The nonzero sliding/full difference proves that the 128-token path excluded
the oldest two entries rather than accidentally behaving like full attention.
Position zero on the real artifact remained stable at greedy token 279.

The warm-filesystem real-model autoregressive path then produced the same
four-token sequence twice after independent cache resets:

```text
0 -> 279:          107.285 ms (expert reads 51.034 ms)
279 -> 168394:     274.460 ms (expert reads 200.142 ms)
168394 -> 29010:   230.253 ms (expert reads 157.015 ms)
29010 -> 198:      231.737 ms (expert reads 160.217 ms)
Peak memory footprint: 2671151504 bytes
```

Positions 1–3 have a median latency of 231.737 ms, or about 4.3 token/s. This
is now genuine recurrent KV-backed model execution, but the tiny synthetic
token chain still benefits from warm filesystem pages and is not a chat
quality or long-context benchmark.

**Decision:** bounded autoregressive decoding and its initial 16 GB memory
budget are viable. The next blocker to usable text is tokenizer/Harmony
framing rather than model execution. After that, benchmark a meaningful
prompt and enough generated tokens to expose sustained expert-cache behavior.

### G120-014 — Embedded o200k tokenizer and Harmony text

**Status:** pass; the real model generated a correctly framed text response.

The official artifact's 1.8 MB prefix contains the o200k regex and all 199,998
text-token byte strings. Added a local byte-pair encoder/decoder that loads
that prefix directly, so this path needs neither Hugging Face sidecars nor a
second model/tokenizer download. Minimal Harmony framing follows the official
Metal example by inserting the pinned start, message, end, and channel IDs.

The first prompt contained the standard system metadata and the user request
`Reply with one word: Hi`. Its 72 tokens were processed sequentially through
the real recurrent backend. Greedy generation returned:

```text
analysis<|message|>Need to reply with one word: "Hi".<|end|>
<|start|>assistant<|channel|>final<|message|>Hi<|return|>
```

Measured end to end with a 512-token KV allocation:

```text
Sequential prefill: 16197.058 ms (4.445 token/s)
Recurrent decode: 213.405 ms/token (4.686 token/s)
Maximum resident set size: 2033205248 bytes
Peak memory footprint: 2235435672 bytes
```

The response reached the correct `analysis` and `final` channels and stopped
on the Harmony return token. The tokenizer's successful 72-token round trip
and coherent model output provide an end-to-end check of its ranks, UTF-8
decoding, control IDs, and prompt order.

**Decision:** the research fork has crossed the basic practicality gate on
this Mac: the sole 65.24 GB artifact produces structured text around 4.7
token/s while the tested process footprint stays well below the 16 GB target.
Sequential prefill remains the largest usability weakness; longer and colder
runs are needed before treating this as sustained production throughput.

### G120-015 — Head suppression and expert-cache sizing

**Status:** pass; adopted one-head prefill and 12 slots/layer for this host.

Applied two model-independent TurboFieldfare runtime principles to the
GPT-OSS path: keep scratch buffers persistent, and do not evaluate the output
head for prompt tokens whose logits are discarded. The text probe now advances
KV state without the 200,014-row output head for all but the final prompt
token. A legacy A/B switch (`GPTOSS_PREFILL_ALL_HEADS=1`) keeps the comparison
reproducible. The generated IDs and Harmony text were identical in every run.

With four expert slots per layer and a warm filesystem cache, the same binary
measured:

| Output heads | Prefill | Rate | Head time |
| ---: | ---: | ---: | ---: |
| 72 | 16,156.278 ms | 4.456 token/s | 318.119 ms |
| 1 | 15,918.288 ms | 4.523 token/s | 4.152 ms |

Added exact cache hit, miss, and logical-read counters around the existing
bounded `pread` cache, then swept the slot count. The prompt makes 10,368
expert selections (72 tokens x 36 layers x top-4):

| Slots/layer | Hits | Misses | Logical reads | Prefill samples | Peak footprint |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2,755 | 7,613 | 93.849 GiB | 15,918 ms | 2.16 GB |
| 8 | 4,432 | 5,936 | 73.176 GiB | 15,246 / 14,720 ms | 4.07 GB |
| 12 | 5,345 | 5,023 | 61.921 GiB | 14,697 / 14,579 ms | 5.98 GB |
| 16 | 5,935 | 4,433 | 54.648 GiB | 16,904 ms | 7.89 GB |
| 24 | 6,781 | 3,587 | 44.219 GiB | 17,032 ms | 11.71 GB |
| 48 | 7,892 | 2,476 | 30.523 GiB | 20,458 ms | 23.16 GB |

Sixteen slots reduced reads but lost performance to memory pressure: the run
recorded 727,970 page reclaims and expert compute rose to 4,446 ms, versus
3,192 ms at 12 slots. Twelve slots gave the best measured prefill on this
36 GB M3 Max and remains below the 16 GiB runtime target. The probe uses it by
default while `GPTOSS_EXPERT_SLOTS` remains the calibration knob; the reusable
model loader keeps its conservative four-slot default.

The 48-slot run is the approximate 24 GB budget experiment: its expert-cache
capacity is 21.3 GiB and measured peak footprint was 23.16 GB. It reached only
3.519 prefill token/s and 3.568 recurrent token/s while recording 1,892,906
page reclaims. More cache therefore does not improve this host once unified-
memory pressure displaces the working set; the 12-slot result remains faster
than both the 24-slot and approximately 24 GB configurations.

Protocol notes: these were same-prompt, greedy, single-process-per-sample runs
with a warm filesystem cache, not cold-media or page-cache-pressure results.
The slot sweep is a host-specific tuning result, not a universal default.

### G120-016 — 1,024-token cache sweep

**Status:** pass; 24 slots won prefill, while 16 slots won recurrent decode.

Extended the probe with an exact-token-count benchmark prompt and progress
reporting. The deterministic 1,024-token Harmony prompt contains natural prose
about local MoE runtime design; only its final prompt token evaluates the
output head. KV capacity grows to cover the prompt plus 32 generated tokens.
Every cache tier consumed the same token IDs and generated the same response:

```text
analysis<|message|>User wants one word reply: Hi. So answer "Hi".<|end|>
<|start|>assistant<|channel|>final<|message|>Hi<|return|>
```

The prompt makes 147,456 expert selections (1,024 tokens x 36 layers x top-4):

| Slots/layer | Prefill | Rate | Misses | Logical reads | Recurrent decode | Peak footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 160,966 ms | 6.362 token/s | 116,166 | 1,432.029 GiB | 186.718 ms/token | 2.26 GB |
| 8 | 155,655 ms | 6.579 token/s | 84,122 | 1,037.008 GiB | 185.976 ms/token | 4.17 GB |
| 12 | 147,388 ms | 6.948 token/s | 65,586 | 808.507 GiB | 185.340 ms/token | 6.08 GB |
| 16 | 139,946 ms | 7.317 token/s | 52,820 | 651.135 GiB | **184.358 ms/token** | 7.99 GB |
| 24 | **124,260 ms** | **8.241 token/s** | 36,169 | 445.871 GiB | 202.231 ms/token | 11.81 GB |
| 48 | 179,382 ms | 5.708 token/s | **13,775** | **169.810 GiB** | 306.940 ms/token | 23.25 GB |

The longer prompt reverses the 72-token result: 24 slots amortize their memory
cost and improve prefill by 22.8% versus four slots. Sixteen slots remain the
decode-latency point. For a 1,024-token prompt, 24 slots retains an end-to-end
advantage until roughly 878 generated tokens; beyond that, 16 slots' lower
recurrent latency repays its slower prefill.

The approximate 24 GB tier is again counterproductive. Its 90.7% hit rate
cannot offset 4,118,406 page reclaims, and expert compute expands to 103,023 ms
from 36,430 ms at 24 slots. This confirms that minimum reads and maximum
throughput are different objectives on unified memory.

Protocol notes: each tier ran in a fresh process, serially from 4 through 48
slots, against a warm filesystem cache. The natural-language benchmark repeats
a fixed paragraph with numbered sections, so it is deterministic but may have
more route locality than unrelated prose. Results are one sample per tier and
do not model page-cache pressure from other applications.

### G120-017 — Top-3 recurrent target and 32k-capable KV

**Status:** pass for the controlled 128-token recurrent target at top-3;
32k allocation and coherent natural generation pass separately. Throughput on
a long, route-diverse answer remains below 10 token/s and is reported rather
than hidden.

Recurrent profiling separated shared layers, expert reads, expert compute, and
the output head. A top-4 LFU cache sweep found a clear memory-pressure knee:

| Slots/layer | Recurrent decode | Rate |
| ---: | ---: | ---: |
| 16 | 124.279 ms/token | 8.046 token/s |
| 20 | 122.773 ms/token | 8.145 token/s |
| 24 | **120.259 ms/token** | **8.315 token/s** |
| 28 | 134.271 ms/token | 7.448 token/s |
| 32 | 148.902 ms/token | 6.716 token/s |

At 24 slots the per-token breakdown was 18.698 ms shared, 62.033 ms expert
reads, 35.381 ms expert compute, and 4.146 ms output head. LRU replacement
regressed to 149.943 ms/token; LFU remains the default.

Added FP16 KV storage while retaining FP32 attention accumulation. A 32,768
token allocation is exactly 2.250 GiB, versus 4.500 GiB for FP32. The complete
128-token generated-ID sequence matched FP32 in the real-model comparison.
The 32k allocation completed with a peak process footprint near 19.8 GB, so it
is a supported capacity on this 36 GB host rather than an extrapolated byte
calculation. It should be allocated only for requests that need it: the final
short-workload benchmark uses a 512-token, 0.035 GiB KV allocation.

Top-3 routing drops only the lowest-weighted fourth expert and renormalizes the
remaining weights. The runtime now enforces three experts as its minimum; the
default remains lossless top-4. With 24 expert slots, a right-sized FP16 KV
cache, and the 72-token prompt, three final-source samples measured:

| Sample | Recurrent latency | Rate |
| ---: | ---: | ---: |
| 1 | 85.124 ms/token | 11.748 token/s |
| 2 | 87.155 ms/token | 11.474 token/s |
| 3 | 85.791 ms/token | 11.656 token/s |
| **Median** | **85.791 ms/token** | **11.656 token/s** |

The generated response remained correctly framed through
`final<|message|>Hi<|return|>`. The probe deliberately continued to 128 tokens
after the return marker to measure recurrent behavior, so repeated post-return
control tokens make this a cache-friendly throughput test rather than a claim
about every answer. The reproducer is:

```bash
GPTOSS_EXPERT_SLOTS=24 \
GPTOSS_ACTIVE_EXPERTS=3 \
GPTOSS_MAX_KV_TOKENS=512 \
GPTOSS_KV_PRECISION=float16 \
GPTOSS_DECODE_TOKENS=128 \
/tmp/gptoss-text-probe \
  Sources/TurboFieldfare/Metal/GPTOSS/gptoss_mxfp4.metal \
  models/metal/model.bin
```

A route-diverse quality prompt requested at least 180 words about
photosynthesis, keeping all 128 measured tokens semantically active. Top-3
produced a correct, coherent answer and preserved the same generated IDs across
cache and KV experiments. Its best observed result was 117.192 ms/token, or
8.533 token/s, at 24 slots with the 32k FP16 allocation. Resetting LFU history
after prefill retained cached bytes and reduced a 36-slot run from 3,177 to
2,465 recurrent misses, but I/O and unified-memory contention still limited it
to 7.191 token/s. This phase boundary is retained because it improves cache
adaptation without changing model output.

Rejected experiments were removed from the runtime:

- Whole-layer direct Metal mappings created roughly 499 GB of virtual address
  space and made no inference progress before termination.
- Overlapping cache-hit Metal work with expert reads preserved output but
  slowed reads through unified-memory contention (7.977 token/s).
- Fusing the MXFP4 down projection or greedy output-head reduction did not
  improve the end-to-end median; the simpler kernels remain.
- FP16 MXFP4 accumulation reached 23.605 token/s but collapsed output to
  repeated `!` tokens. FP16 block products with FP32 accumulation preserved
  output but did not improve throughput.
- Bounded expert mappings exposed directly to Metal moved page faults into
  expert compute and fell to 4.058 token/s. CPU mmap-plus-copy reached about
  510 GB virtual size and 3.32 million page faults without completing after
  150.94 seconds, so it was terminated.
- Periodically clearing LFU history left recurrent misses unchanged and
  regressed the observed run. A single prompt/decode phase reset is retained.
- Top-2 reached 9.295 token/s with coherent output, while top-1 reached 15.170
  token/s but lost Harmony structure and repeated the instruction. Both are
  disallowed by the top-3 quality floor and are no longer accepted by the
  backend.

One harness mistake reversed the shader and model arguments, causing two
children to attempt to read the 65.24 GB model as source and temporarily fill
swap. Both exact PIDs were terminated, their measurements were discarded, and
the probe now rejects shader inputs larger than 16 MiB before reading them.

**Decision:** the requested 10 token/s target is repeatably met at top-3 on the
controlled sustained benchmark, and a real 32k FP16 KV allocation is viable.
For honest deployment planning, use 11.656 token/s only for the stated route-
local workload and use 8.533 token/s as the current best route-diverse result.
Further general improvement requires a new expert-I/O or batching strategy,
not a larger cache or fewer than three experts.

## Next gate

1. Stop production generation at Harmony return and add a multi-prompt suite
   that reports useful-token and forced-sustained throughput separately.
2. Batch or group prompt prefill by expert rather than issuing one complete
   recurrent decode per prompt token.
3. Investigate a storage or route-prediction design that reduces expert misses
   without moving page faults into Metal or exceeding the 24-slot memory knee.
4. Promote the research probe into a small CLI only after those measurements
   justify the runtime path.
