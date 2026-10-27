# Performance: real-hardware optimization history

How synthesis went from ~7.3 minutes to ~8.9 seconds for "Hello world!" on a real ESP32-S3
(8MB PSRAM), and what didn't work and why. Every number here is from actual flashed
hardware, not a simulation or estimate, unless explicitly marked as a projection. For
work that's genuinely not started yet, see `docs/potential-improvements.md` instead --
this document only covers what's already been implemented and measured.

## At a glance

| Change | Result |
|---|---|
| Baseline (unoptimized) | 439.7 s |
| + weights-only INT8, tiled weight caching, float32 SIMD | 47.1 s (~9.3x) |
| + ESP32-P4 instead of S3 | 28.4 s (~1.66x more, S3 still in use elsewhere below) |
| + `-O2` instead of the Arduino default `-Os` | ~15% faster, no code change |
| + dual-core (`setNumWorkers(2)`) | ~1.21x more, after fixing a core-pinning bug |
| + weight-tile transpose (fused, unstrided SIMD dot product) | 34.1 s (~1.46x more) |
| + register-blocked conv kernels, time split, fused resblocks, faster attention, `-O3` pragma | **8.9 s** (28.1 s -> 8.9 s, ~3.2x, see "Kernels for small channel counts" below) |
| the same on the ESP32-P4 | **4.1 s** (16.35 s -> 4.1 s, ~4.0x; 2.8x slower than real time) |
| INT8 activations (prototype, opt-in) | still ~1.68x *slower* than fused float32 on `decoder` -- not a win yet |
| + fusing INT8 activations the same way (per-window quant) | reverted -- slower AND lower quality |
| DMA-prefetching weight tiles | reverted -- silently corrupted data |

Details, numbers, and the bugs found along the way are below.

## Memory footprint (measured, not the bottleneck)

Flash/RAM was never the constraint this project ran into -- worth stating plainly since
everything else in this document is about compute time. The recommended data set (weights +
slimmed dictionary + neural G2P fallback model, see `docs/model-data.md`) is **4.21 MB
total**, comfortably within a 16MB-flash module's budget with room left for application
code. On real hardware, PSRAM actually used after `begin()` was only **~743 KB**, whether on
an 8MB-PSRAM ESP32-S3 module or a 32MB-PSRAM ESP32-P4 module -- the rest of PSRAM stays free
for the rest of the application.

## Baseline

Before any of the work below, `TinyTTS.speak("Hello world!")` took **~439.7 seconds**
(~7.3 minutes) on real ESP32-S3 hardware, with `decoder` (the HiFi-GAN-style vocoder,
Conv1d/ConvTranspose1d only) accounting for ~90% of that (~393s). The other three stages
(`text_encoder`, `duration_predictor`, `flow`) were comparatively fast even unoptimized.

## What actually worked

### 1. Weights-only INT8 quantization for `decoder`

**Result: ~2-3x on `decoder`.**

`decoder`'s Conv1d/ConvTranspose1d weights are stored as symmetric per-row INT8
(`scale = max(abs(row))/127`, dtype 2 in `WeightStore.h`) instead of float16. Activations
stay float32 throughout -- "weights-only" quantization, not the full-INT8-with-INT16-
activations scheme the original TFLite-Micro-based decoder was forced into by TFLite
Micro's "hybrid model" rejection (a constraint that doesn't apply to hand-written code).

Chosen over full INT8 activations after measuring both: weights-only gave cos_sim
0.999072 / SNR ~27dB on real test utterances vs. full-INT8's ~12.4dB SNR (audible
artifacts). See `research/validate_decoder_int8.py` and
`research/export_weights_and_vectors.py`'s module doc for the numbers and export format.

### 2. Tiled weight caching, not whole-tensor caching

**Result: fixes a real OOM crash.**

`conv1d()`/`convTranspose1d()` (`Ops.h`) decode a small, fixed number of weight rows
(`kWeightTileRows = 8`) into internal RAM at a time, reused across every output timestep
for that tile, instead of re-fetching/re-decoding weights from flash on every single
timestep (the original, T-fold-redundant approach).

A **whole-tensor** cache was tried first and crashed on real hardware with
`std::bad_alloc`: internal RAM left over after FreeRTOS/I2S/WiFi-BT reservations turned
out to be far less than assumed -- even a single ~49KB tensor failed to allocate. The
small fixed tile (worst case ~16KB) fits reliably while still turning most of the
redundant fetch traffic into a per-tile fetch instead of a per-timestep one.

### 3. esp-dsp SIMD acceleration for `conv1d`/`linear`

**Result: the change that actually moved the needle** -- combined with #1 and #2 above,
`decoder` went from ~62.4s to ~41s.

`Ops.h`'s `linear()` (Q/K/V/O projections, FFN -- used throughout `text_encoder`/`flow`)
and `conv1d()`'s gather-pattern dot product use `esp-dsp`'s SIMD-accelerated
`dsps_dotprod_f32`/`dsps_dotprode_f32` (ESP32-S3 PIE instructions) when available,
falling back to a plain scalar loop otherwise (`TINYTTS_HAVE_ESP_DSP`, gated by
`__has_include`, no hard dependency).

**Nothing to vendor for this part.** Arduino-ESP32 cores from ~3.3.x onward bundle their
own precompiled `espressif__esp-dsp` component, found automatically via
`<dsps_dotprod.h>`/`<dsps_mulc.h>`/`<dsps_add.h>` -- no separate install, no vendored
copy needed. (This wasn't always true -- an earlier core version required manually
vendoring esp-dsp, which is why `src/int8-dotprod/` still exists at all; see the
"INT8-activation `conv1d()`" section below for what it now actually contains, which is
unrelated to float32.)

`convTranspose1d`'s scatter pattern (`y[t][co] += x*w`, not a gather) was also given a
SIMD path (`dsps_mulc_f32` scale + `dsps_add_f32` accumulate, since esp-dsp has no
float32 multiply-*accumulate* primitive) -- kept, but it measured as **no real gain**
(~41.06s vs. ~40.75s, noise-level). Two-call overhead evidently cancels out the SIMD win
for this op.

> **Bug found here**: upstream's doc comment claims `dsps_dotprod(e)_f32` accumulates
> into `dest` (`*dest += ...`); every actual implementation (checked directly in the
> vendored source, ansi/ae32/aes3 alike) does `*dest = acc` -- a plain **overwrite**.
> Trusting the doc comment first silently dropped the bias term and every kernel tap but
> the last, corrupting `duration_predictor`'s output (`t_y=67` instead of the correct
> 128) before this was caught and fixed.

### Net result so far (before the weight-tile transpose below)

| Stage | ESP32-S3 baseline | ESP32-S3 (this point) | Desktop (host build, current code) |
|---|---|---|---|
| `text_encoder` | ~1.1-1.3s | 117 ms | 2 ms |
| `duration_predictor` | -- | 247 ms | 8 ms |
| `flow` | -- | 4.4 s | 90 ms |
| `decoder` | ~393 s | 40.6 s | 657 ms |
| **Total** | **~439.7 s** | **~47.1 s** | **~0.76 s** |

**~9.3x faster overall** on the ESP32-S3 itself, verified correct via a real cosine-
similarity/SNR-checked pipeline plus a runtime sanity check (`duration_predictor`'s `t_y`
must equal 128 for "Hello world!" -- any deviation means something upstream broke). See
"Weight-tile transpose" further below for a later change that measurably improves on
this table's `decoder`/total numbers.

The desktop column is the identical, unmodified code compiled for the host build (this
machine: an Intel Core i7-4650U laptop CPU @ 1.7GHz, nothing exotic) instead of an
ESP32 -- ~62x faster than the optimized ESP32-S3 number, and ~581x faster than the
*unoptimized* S3 baseline. It's a reference point, not a target: no PSRAM/flash-fetch
latency, no weight-tiling/internal-RAM pressure, no comparatively weak embedded FPU to
work around. The gap between "desktop" and "optimized ESP32-S3" is roughly the remaining
headroom that's specifically an embedded-hardware problem (memory latency, FPU/SIMD
throughput), not the model architecture itself being slow -- consistent with `conv1d` on
the S3 being ~98.7% compute-, not fetch-, bound (see below).

## Cross-platform: ESP32-P4 (measured)

Tested on a real Guition ESP32-P4 board (16MB flash, 32MB PSRAM) via a timing-only
benchmark sketch (`AudioChunkFn` callback, no I2S/codec output wired up) -- same
weights, same INT8 quantization, same tiled weight caching, same `esp-dsp` SIMD dot
product (P4 gets its own genuine SIMD kernel, `dsps_dotprod_f32_arp4` -- RISC-V
assembly, distinct from S3's Xtensa one, both provided by the Arduino-ESP32 core's own
bundled esp-dsp component, see item 3 above). Required `USBMode=hwcdc,CDCOnBoot=cdc` for
native-USB Serial to work at all, same as the S3 board.

| Stage | ESP32-S3 (240MHz) | ESP32-P4 (400MHz) | Speedup | Desktop (reference) |
|---|---|---|---|---|
| `text_encoder` | 117 ms | 57 ms | 2.05x | 2 ms |
| `duration_predictor` | 247 ms | 115 ms | 2.15x | 8 ms |
| `flow` | 4.4 s | 2.4 s | 1.79x | 90 ms |
| `decoder` | 40.6 s | 25.6 s | 1.59x | 657 ms |
| **Total** | **47.1 s** | **28.4 s** | **1.66x** | **~0.76 s** |

Correctness verified the same way as every other change in this document
(`duration_predictor`'s `t_y=128` for "Hello world!" on the P4 run too).

The overall ratio (1.66x) lands almost exactly on the raw clock ratio (400/240 = 1.67x)
rather than the higher CoreMark-based estimate floated before this was measured (P4
~2491 vs. S3 ~1329 CoreMark, ~1.87x). This workload is dominated by the SIMD
dot-product kernel, and its per-cycle throughput is apparently similar between S3's
`_aes3` and P4's `_arp4` implementations, so the win tracks clock speed almost 1:1
rather than exceeding it via better IPC. `decoder` scales slightly less than the clock
ratio (1.59x vs. 1.67x) while `encoder`/`duration_predictor` scale slightly more
(2.05x/2.15x) -- consistent with `decoder` being dominated by the same SIMD kernel at
both clock speeds, while the smaller stages have more non-SIMD (scalar,
memory-management) overhead that may benefit differently from P4's newer core.

Combined with the 16kHz retraining projection in `docs/potential-improvements.md` (still
an estimate on top of a real measurement -- `research/training/` can now train a 16kHz
model, see `docs/training.md`, but none has been timed on a microcontroller yet): **P4 @
16kHz projected ~11 s**, vs. the S3 @ 44.1kHz 47.1s of the same optimization stage --
about 4.3x faster. (Measured since, after the kernel rework below: P4 @ 16 kHz 2.2 s.)

## Cross-platform: Raspberry Pi (desktop CLI, measured)

Not the Arduino/ESP-IDF microcontroller library -- both boards below run the `desktop/`
CLI's host code path (a normal Linux build of the same, unmodified `Ops.h`/model code),
included as reference points spanning from the weakest to a genuinely capable real chip
this code has been measured on.

**Pi Zero W** (single-core ARM1176JZF-S, ARMv6, no NEON/SIMD, ~1GHz): `text_encoder`
47ms, `duration_predictor` 126ms (`t_y=117`), `flow` 1869ms, `decoder` 13642ms (59904
samples, ~1.36s of audio at 44.1kHz) -- **~15.68s total**. `decoder` alone is ~87% of
that, consistent with it dominating on every other platform in this document too.

**Pi Zero W, decoder on the GPU** (`--qpu`, `QpuVocoder`, see `docs/rpi-zero-gpu.md`):
current code and default model (`t_y=128`), `g2p` 162ms, `text_encoder` 59ms,
`duration_predictor` 158ms, `flow` 1333ms, `decoder` **306ms** (CPU on the same build:
13809ms) -- **~2.0s of synthesis**, 2.8s for the whole CLI run including startup (CPU:
15.5s). The audio matches the CPU decoder to 78.8dB SNR.

**Pi Zero W, flow and decoder on the GPU** (`--qpu`, adding `QpuFlow`): `g2p` 107ms,
`text_encoder` 36ms, `duration_predictor` 94ms (`t_y=128`), `flow` **33ms** (CPU: 1333ms),
`decoder` 308ms -- **~0.58s of synthesis**, 1.0s for the whole CLI run (CPU: 15.3s),
faster than real time. The GPU flow also stays near-linear in length: 80ms at 349 frames
and 135ms at 512, where the CPU takes 7.3s and 14.6s.

**Pi 4 Model B** (quad-core Cortex-A72, ARMv8-A, NEON, ~1.5GHz -- core count directly
confirmed via `nproc`, not assumed): `text_encoder` 13ms, `duration_predictor` 13ms
(`t_y=117`), `flow` 215ms, `decoder` 1515ms -- **~1.76s total**, already faster than the
ESP32-P4's optimized 28.4s by well over an order of magnitude, and within striking
distance of real time despite running unmodified, single-threaded scalar code (this
first measurement predates `-DTINYTTS_BUILD_PARALLEL_OPS=ON` even being enabled at
configure time, so it's genuinely one thread, not just `--threads 1`).

Further experiments on the same Pi 4:

- **`--threads 2`** (`TileSplitter`, same mechanism as the ESP32 dual-core path, now
  with `-DTINYTTS_BUILD_PARALLEL_OPS=ON`): `flow` 222ms, `decoder` 1489ms, ~1.74s total
  -- essentially no change (noise-level), same modest-gain pattern as the ESP32's own
  ~1.21x from this feature. Note this is 2 of the board's 4 real cores, not "most of"
  a 2-core machine as an earlier version of this section assumed before the core count
  was directly checked.
- **NEON-accelerated `Ops.h`, pre-fusion** (real ARM SIMD -- `linear()`'s contiguous dot
  product, plus manually-gathered strided variants for `conv1d()`/`convTranspose1d()`'s
  tap-wise weight access, mirroring the pre-fusion ESP32 `esp-dsp` path; confirmed
  active via `aarch64`, which mandates NEON with no extra compiler flags): `flow` 220ms,
  `decoder` 1498ms, ~1.74s total -- again essentially no change from the plain-scalar
  run, consistent with the same "manual gather adds fixed overhead per short dot
  product" explanation already reached for esp-dsp's own `convTranspose1d` path above.
- **NEON-accelerated `Ops.h`, post weight-tile-transpose fusion** (see the ESP32-S3
  section below for what changed -- the same fusion removes NEON's manual-gather need
  here too, replacing it with genuinely contiguous vector loads): `text_encoder` 11ms,
  `duration_predictor` 9ms (`t_y=117`), `flow` 181ms, `decoder` 1452ms -- **~1.65s
  total**, a real but modest ~6% improvement over the pre-fusion single-thread number
  (1756ms -> 1653ms). Re-run with `--threads 4` (now genuinely using all 4 real cores,
  confirmed via `nproc`, not oversubscribing a smaller chip), best of several runs:
  `text_encoder` 10ms, `duration_predictor` 5ms, `flow` 147ms, `decoder` 1384ms --
  **~1.55s total**, a further ~6.5% on top of the 2-worker fused number.

  The fusion's payoff is dramatically smaller here (~6%) than on ESP32-S3 (~46% total,
  see below) -- plausible explanation: NEON's pre-fusion "manual gather" already issued
  real vector loads/FMAs per 4 elements (just with 4 extra scalar loads to fill the
  vector first), while esp-dsp's pre-fusion strided call (`dsps_dotprode_f32`) apparently
  carried much higher *relative* per-call overhead that the fused, unstrided call
  eliminates -- consistent with NEON being "close to optimal already, just not maximally
  efficient" while esp-dsp's strided path was leaving much more on the table. Not
  independently confirmed by a microbenchmark; a plausible read of the two platforms'
  very different improvement magnitudes for the identical source-level change.

## Compiler optimization level: real, easy win

**Result: ~15% faster, no code change.**

The Arduino ESP32 core compiles sketches at **`-Os`** (optimize for size) by default --
confirmed directly from a verbose `arduino-cli compile` invocation, not assumed. For a
compute-bound workload like this one (`conv1d` is ~98.7% compute, see below), that's
leaving real speed on the table. Tested on the same P4 board, same "Hello world!"
benchmark, overriding only `compiler.optimization_flags` via
`arduino-cli compile --build-property`, no source change:

| Optimization | Flash used | Total time | vs. default (`-Os`) |
|---|---:|---:|---:|
| `-Os` (Arduino default) | 4,543,508 B | 28.4 s | -- |
| `-O2` | 4,567,800 B | 24.7 s | ~15.2% faster |
| `-O3` | 4,570,992 B | 24.65 s | ~15.4% faster |

Correctness verified the same way as everything else in this document (`t_y=128` held
for all three builds). `-O2` captures essentially the entire available win -- `-O3` over
`-O2` is noise-level (24.65s vs. 24.7s, ~0.2%), not worth its marginally larger flash
footprint. The flash-size cost of either is negligible either way (`-O2`/`-O3` add
~24-27KB over `-Os`'s 4.54MB, against a 16MB budget already at only ~27% used).

**Practical takeaway**: pass `--build-property "compiler.optimization_flags=-O2"` to
`arduino-cli compile` (or the equivalent in the Arduino IDE / your build system) when
building a sketch that embeds TinyTTS, for a real ~15% speedup at essentially no cost.
This isn't board-specific -- the same `-Os` default and the same reasoning apply to the
ESP32-S3 numbers throughout this document too, though the exact percentage wasn't
independently re-measured there. (No longer needed: the hot code now sets `-O3` itself,
see "Kernels for small channel counts" below.)

## Dual-core (`TileSplitter`)

**Status: implemented, measured on real hardware. Result: ~1.21x**, after fixing a
genuine core-pinning bug the first measurement pass caught. (Superseded: splitting by
time instead of by channel tile now keeps both cores busy in every decoder stage, see
"Kernels for small channel counts" below.)

`conv1d()`/`convTranspose1d()` split their output/input-channel tiles across a second
FreeRTOS task pinned to the other core, opt-in via `TinyTTS::setNumWorkers(2)` (see
`src/TinyTTS/Concurrency/TileSplitter.h`, `docs/desktop.md`'s `--threads` flag). This
replaces an earlier ~1.5-1.8x *projection* that was never actually measured on hardware
-- this project's own house rule is to record only real, flashed numbers.

**First measurement showed no speedup at all** (~44.7s vs. ~44.4s vocoder time) --
suspicious enough to warrant digging rather than accepting a flat "no gain" result.

> **Bug found here**: `TileSplitter` pinned its worker task to core 1, on the hardcoded
> assumption "the calling thread runs on core 0 as Arduino sketches normally do" -- but
> Arduino-ESP32's own `core/main.cpp` pins the sketch's main task (`loopTask`, where
> `setup()`/`loop()`/every `speak()` call actually runs) to `ARDUINO_RUNNING_CORE`,
> which **defaults to 1, not 0**. Worker and caller were fighting over the *same*
> physical core the entire time -- confirmed with a direct probe (each `TileSplitter`
> participant reporting its own `xPortGetCoreID()`) showing both at core 1 before the
> fix, core 0 and core 1 after. Fixed by determining the calling thread's actual core at
> construction time (`1 - xPortGetCoreID()`) instead of hardcoding core 1.

| | 1 core | 2 cores (bug: same core) | 2 cores (fixed: different cores) |
|---|---:|---:|---:|
| `decoder` (vocoder stage) | ~44.4 s | ~44.7 s | **~36.9 s** |
| total `speak("Hello world!")` | ~49.6 s | ~49.9 s | **~41.0 s** (3 runs, <15 ms spread) |

A genuine **~1.21x** speedup -- smaller than the old ~1.5-1.8x projection (this is a
tiny model, per-call tile counts are modest, and there's real per-call synchronization
overhead: two atomics polled via `delay(1)`, at least one FreeRTOS tick each) -- but
real and reproducible, unlike the pre-fix number. Every stage improved, not just
`decoder` (encoder 117ms->82ms, duration_predictor 239ms->130ms, flow 4380ms->3435ms),
consistent with other stages also calling `conv1d()`/`linear()` with enough tiles to
benefit from the same fix.

## Weight-tile transpose: fusing conv1d()'s per-tap SIMD calls into one

**Status: implemented, measured on real ESP32-S3 hardware. Result: ~1.46x total, ~1.51x
on `decoder` alone** -- the single largest float32-path win in this document after the
original esp-dsp SIMD adoption itself.

`conv1d()`'s float32 tap loop used to call `dsps_dotprode_f32` (esp-dsp's *strided* dot
product) once per kernel tap `kk`, since the weight tile's native `[cin,k]` layout put
each tap's `cin` weight values `k` apart in memory. Both `conv1d()` and
`convTranspose1d()` now transpose their weight tile once per tile-load (`[cin,k]` ->
`[k,cin]` for conv1d, `[cout,k]` -> `[k,cout]` for convTranspose1d) into a small,
reused, STACK-allocated scratch buffer -- not a second heap-sized copy of the whole
tile, see `kMaxRowSize`'s doc in `Ops.h` for why that distinction matters on a chip this
starved for internal RAM. `conv1d()` also gathers each timestep's full receptive-field
window into the same transposed layout. The payoff: what used to be `k` separate
strided/gathered SIMD calls per output channel per timestep collapses into **one** fully
contiguous `dsps_dotprod_f32` call over the whole `cin*k` window -- esp-dsp's plain
unstrided dot product, not the strided variant, runs at meaningfully higher throughput.
`convTranspose1d()`'s scatter update gets the same transpose, letting its old two-call
`mulc()`+`add()` SIMD path (already measured as a wash, see item 3 above) be replaced by
a simpler single-pass loop with no regression.

Measured via a controlled A/B swap on one physical ESP32-S3 board (8MB embedded PSRAM,
16MB flash, custom partition table) -- same board, same flash session, back-to-back,
using a timing-only benchmark sketch (`examples/timing_benchmark/`, no I2S/audio
hardware needed, same methodology as the ESP32-P4 measurement above) with the library's
default `setNumWorkers(2)` (dual-core, unchanged from the previous section):

| Stage | Before (strided per-tap calls) | After (fused, unstrided) |
|---|---:|---:|
| `text_encoder` | 117 ms | 93 ms |
| `duration_predictor` | 240 ms | 178 ms |
| `flow` | 4396 ms | 4009-4014 ms |
| `decoder` | **45055 ms** | **29841-29910 ms** |
| **Total** | **~49.8 s** | **~34.1-34.2 s** |

Reproduced twice for the "after" build (two separate flash+run cycles, `flow`/`decoder`
within 5ms/70ms of each other -- real embedded hardware ran deterministically here, no
run-to-run OS scheduling noise the way a loaded desktop machine's A/B comparison of the
identical change showed for the same measurement earlier in this project). Correctness
verified the same way as everything else in this document
(`duration_predictor`'s `t_y=128` for "Hello world!" held on both builds). The absolute
"before" total here (~49.8s) doesn't exactly match the ~41.0s dual-core figure earlier
in this document -- expected board-to-board/session variance (different physical chip,
possibly different thermal state) rather than a discrepancy in this specific
before/after comparison, which used one board throughout.

## INT8-activation `conv1d()`, real SIMD on ESP32

**Status: prototyped, flashed, correct, opt-in. Result: still a net loss vs. float32**,
even with a working SIMD kernel -- see the final table below.

An earlier full-INT8-activations experiment (via TFLite's post-training quantizer,
`research/validate_int8.py`) measured only ~12.4dB SNR (audible noise) and was shelved.
That experiment used TFLite's asymmetric, *per-tensor* scale for both weights and
activations -- not a clean measurement of what a hand-written path using the *per-row*
weight scale the shipped decoder already has would sound like.

A new prototype (`ops::DecoderPrecision::kInt8Activations`, opt-in via
`TinyTTS::setDecoderPrecision()` / the desktop CLI's `--decoder-precision int8`)
quantizes `conv1d()`'s activations to INT8 *per-timestep* (not per-tensor) and does a
real INT8xINT8 dot product against the existing per-row-scaled INT8 weights, using
`dsps_dp_s8` (vendored into `src/int8-dotprod/`) on ESP32-S3, or an identical-math
scalar loop elsewhere. `convTranspose1d()` is intentionally left float32 -- its scatter
access pattern has no single dot-product primitive to swap in, unlike `conv1d()`'s
per-output-channel gather.

### Quality

Measured on desktop (float32 vs. INT8-activation output, same utterance):
**23.37dB SNR, 0.9977 cosine similarity** -- clearly better than the old per-tensor
TFLite experiment's 12.4dB, in the neighborhood of (if a bit below) the shipped
weights-only scheme's ~22-27dB.

### Speed

Measured on real ESP32-S3 hardware, "Hello world!" -- the full progression, including
two hardware-only-visible bugs found and fixed along the way:

| | `decoder` (vocoder stage) | total `speak()` |
|---|---:|---:|
| float32, 1 core | ~44.4 s | ~49.6 s |
| float32, 2 cores | ~36.9 s | ~41.0 s |
| INT8, scalar (broken SIMD kernel disabled), 1 core | ~88.8 s | ~94.0 s |
| INT8, corrected SIMD kernel, 2 cores | **~51.5 s** | **~55.6 s** |

The first pass (scalar-only, broken kernel disabled) measured INT8 as **~1.9x
*slower*** than float32. (float32's own numbers here predate the weight-tile-transpose
fusion further above, which brought it down to ~29.8s/~34.1s -- INT8's ~51.5s/~55.6s is
unchanged by that section, re-verified after it, see "Tried and reverted: fusing
INT8-activation's per-tap calls" below for why fusing INT8 the same way didn't work.)

> **Bug found here (1 of 2)**: the original SIMD kernel (`dsps_dp_s8_aes3`, from
> `espressif/esp-dsp`) was genuinely broken, not just suspicious. A self-test added
> specifically because of a leftover "always ANSI, remove before release" comment found
> in that vendored file caught it immediately on real hardware: for a 16-element vector,
> expected dot product 2360, the portable scalar reference correctly returned 2360,
> `dsps_dp_s8_aes3` returned 263 -- and different, still-wrong values on different
> inputs (359, -275), ruling out a one-off fluke. It's been removed entirely (not just
> disabled) and replaced -- see below.

> **Bug found here (2 of 2)**: a second, unrelated crash. The per-timestep
> activation-quantization buffers (`xq`/`x_scale` in `Ops.h`'s `conv1d()`) were
> originally declared as `InternalVector<T>` -- which, despite the name, means on-chip
> *internal* SRAM (~300KB total), not "internally managed". `conv1d()`'s existing
> `wtile` buffer safely uses the same allocator because its size is bounded by a fixed
> per-layer channel count, but `xq`/`x_scale` scale with `T`, the full frame count --
> tens of thousands of frames deep into the decoder's upsample stages. This crashed with
> `std::bad_alloc` resizing to a mere 128KB, which looked exactly like PSRAM
> fragmentation (`heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)` reported 4.8MB
> free at the crash site) until a direct `heap_caps_malloc` probe of the identical size
> against `MALLOC_CAP_SPIRAM` succeeded fine -- proving the wrong heap was being
> exhausted, not that the right one was fragmented. Fixed by switching both to
> `PsramVector<T>`, matching how `Mat`'s own large activation buffers are already
> stored.

**Replacement SIMD kernel**: ported from `espressif/esp-nn` instead of hand-writing
Xtensa PIE assembly blind. Rather than risk repeating the exact class of mistake that
produced the `dsps_dp_s8_aes3` bug, `esp_nn_dot_s8_aligned_esp32s3` (vendored into
`src/int8-dotprod/esp_nn_dot_s8_esp32s3.S`) is used instead -- Espressif's own
production quantized-NN kernel library, used for real int8 conv/FC inference, far more
scrutinized than one orphaned esp-dsp function. It requires both operand pointers
16-byte aligned and `len` a multiple of 16 (undefined behavior otherwise -- it's a
128-bit vector load), so `conv1d()`'s INT8 path now allocates `xq`/`wtap` via
`AlignedStlAllocator.h` (16-byte-aligned `heap_caps_aligned_alloc`) and pads `cin` up to
the next multiple of 16 with zero bytes (zero-valued padding doesn't change a dot
product's result) -- guaranteeing the fast path's preconditions are always met by
construction. `dspsDotProdS8()` (`src/int8-dotprod/dsps_dp_s8.h`) still keeps the
portable scalar kernel as a correctness fallback for any caller that doesn't meet those
preconditions.

**Final result with the corrected kernel**: real, verified SIMD (self-test passes,
`t_y=128` holds, no crash) -- but still net slower than float32. The SIMD fix itself is
a genuine win in isolation (~88.8s -> ~51.5s vocoder time, ~1.72x faster than the scalar
path it replaced), but doesn't close the gap to float32's already-mature SIMD path
(~1.41x *slower* than float32 at 2 cores).

Not chased further in this pass, but the likely explanation: this is a genuinely tiny
model with decoder channel counts as small as 16-32 (see the dual-core section above),
so most `conv1d()` calls' INT8 dot products are only 1-2 SIMD vector loads long -- too
short for the kernel's real throughput advantage to outweigh the fixed per-call overhead
this path adds on top (the abs-max-scan + quantize pass over every activation element,
the weight-tile reshape into a padded per-tap layout, and any wasted work from padding
`cin` up to the next multiple of 16 for channel counts that aren't already one).

Weights-only INT8 (item 1 above, ~22-27dB SNR, no speed cost) remains the shipped
default; this prototype stays available via `setDecoderPrecision(kInt8Activations)` for
experimentation, not as something to switch to by default.

### Tried and reverted: fusing INT8-activation's per-tap calls the same way as float32

Given the weight-tile-transpose fusion's large win on the float32 path (see that section
above -- ~1.51x on `decoder`), the obvious follow-up question: does the identical trick
fix this section's own "too short for the kernel's real throughput advantage to outweigh
the fixed per-call overhead" diagnosis? **Tried on real ESP32-S3 hardware. Answer: no --
worse on both speed and quality, not a tradeoff.**

The float32 fusion works because summing `cin*k` products in one pass instead of `k`
separate `cin`-length passes is mathematically identical either way (float addition is
associative here to rounding-level precision). INT8 activations can't do the same thing
for free: this path quantizes activations **per input row** (`x_scale[t]`, `Ops.h`), and
a conv1d output's `k`-tap receptive field generally reads `k` *different* input rows,
each already quantized at its own independently-computed scale. Fusing all `k` taps into
one integer dot product before rescaling would silently apply the wrong scale to every
tap but one -- a correctness bug, not just a missed optimization.

The fix that makes fusion valid: quantize per **window** instead (one shared scale over
the whole receptive field a given output timestep reads, computed fresh each timestep)
instead of per row. Implemented, and correct (`t_y=128` held, clean under
AddressSanitizer) -- but measured on real ESP32-S3 hardware at **~78.3s decoder time**,
dramatically slower than both this section's own prior ~51.5s and float32's fused 29.8s.
The extra abs-max-scan-and-quantize work this requires (`k*cin` elements freshly rescanned
every output timestep, redundantly per weight tile, vs. the per-row scheme's `cin`
elements computed once and shared globally across every conv1d() call that reads that
row) completely swamped the savings from fusing the SIMD calls -- exactly the kind of
fixed-cost-vs-payoff mismatch this section already predicted for short dot products, just
manifesting on the quantization side instead of the dot-product side this time.

It was also measurably worse audio quality: **18.36dB SNR / 0.9927 cosine similarity**,
down from this scheme's already-shipped ~23.37dB / 0.9977 (both measured float32-vs-int8
on the same "Hello world!" utterance) -- a coarser, window-wide scale captures the
activation's dynamic range less precisely than a per-row one. Worse on both axes, so
reverted rather than kept as an opt-in variant.

> **Bug found here**: the first version of this experiment crashed real ESP32-S3
> hardware with `Guru Meditation Error... Stack canary watchpoint triggered (loopTask)`
> -- a genuine stack-buffer overflow, not the usual internal-RAM/PSRAM exhaustion this
> document otherwise warns about. The new per-window quantize buffer was a plain
> `int8_t buf[kMaxRowSize]` stack array, same pattern conv1d()'s float32 fusion already
> used successfully -- but `conv1d()`'s tile lambda can run directly on the *calling*
> thread rather than always on `TileSplitter`'s dedicated worker-task stack (meant to be
> 16KB, actually 4KB at the time -- see "Kernels for small channel counts"), and the
> calling thread here was the Arduino main `loopTask`, whose own default stack is much
> smaller and already mostly spent by the rest of the synthesis call chain before
> `conv1d()` even runs. Fixed (independently of the fusion revert above) by moving these
> scratch buffers to internal-heap allocation (`InternalVector`/`AlignedInternalVector`,
> the same allocator `wtile`/`wtile_i8` already use) instead of the stack -- a real,
> general fix kept even after the fusion itself was reverted, since the same risk applies
> to any future kMaxRowSize-sized scratch buffer regardless of which thread ends up
> running it.

<details>
<summary>Note for anyone re-running this benchmark</summary>

The ~5-6 minute total runtime of 3x float32 + 3x int8 `speak()` calls back-to-back, with
no delay between calls, was originally causing a silent reset partway through (no
crash/panic printed, consistent with a task watchdog reset) -- adding a 2s `delay()`
between runs (matching the shipped `tts_i2s_output` example's own `loop()` pattern)
fixed it.

</details>

## Tang Nano 20K: FPGA accelerator and a CPU without an FPU

On the Sipeed Tang Nano 20K (picorv32 at 54MHz, no FPU) with Tools > AI Accelerator
enabled, `conv1d()` (INT8 and float weights), `linear()` and `convTranspose1d()` run their
dot products on the core's on-chip INT8 engine, and the remaining hot loops run from
internal SRAM with integer arithmetic (`TINYTTS_HOT`, `TINYTTS_FIXED_POINT`). Measured
there: "Hello world!" went from 100 to 34 minutes over those steps, about 1,400 times
slower than real time. The one change that also helps other platforms: attention's
relative-position terms are only computed inside their +-4-frame window, where the
embeddings are non-zero (exact, about half of attention's work for long inputs). See
`docs/tangnano20k.md`.

## Milk-V Duo: decoder and flow on the TPU

The Milk-V Duo 256M / Duo S port runs the desktop CLI on the C906 CPU, with the decoder
(in fixed-size overlapping windows) and the flow (padded to fixed lengths) on the
SG2002/SG2000 TPU in BF16. Measured on a Duo 256M, "Hello world!" with the released
44.1 kHz model:

| Stage | C906 CPU | TPU |
|---|---:|---:|
| flow | 808 ms | 12 ms |
| vocoder | 7,781 ms | 139 ms |
| total, incl. startup | 8.85 s | 0.61 s |
| 16 kHz model (1.04 s of audio): vocoder / total | 3,390 ms / 4.04 s | 49 ms / 0.67 s |

On the CPU alone the vocoder is 88% of the time, as on every other CPU; the board has a
single core, so `--threads` doesn't help (16 kHz model: 3.39 s vocoder, 4.04 s total). With
both on the TPU, the remaining CPU stages (G2P, encoder, duration predictor: ~135 ms) are
about half of the synthesis time. Accuracy on the board matches TPU-MLIR's simulator (22 dB
waveform SNR for the decoder vs. the CPU output). See `docs/milkv-duo.md`.

## Kernels for small channel counts (October 2026)

**Status: implemented, measured on real ESP32-S3 hardware. Result: 28.1 s -> 8.9 s total
for "Hello world!" (~3.2x), decoder 25.0 s -> 7.0 s; the 16 kHz voice 15.3 s -> 4.6 s.** This was item 1 of
`docs/potential-improvements.md`, using what TinySTT had learned on the same chips.

### Baseline, and a benchmark that ran on one core

`examples/timing_benchmark` turned out to run on **one core**: `TileSplitter` only gets
its second core when arduino-audio-tools is part of the build, and arduino-cli adds a
library only for an `#include` of one of its top-level headers -- TinyTTS's own
`__has_include` check doesn't count. The real examples include `AudioTools.h` and so got
both cores; the benchmark now includes `AudioToolsConfig.h` too. Both baselines, same
board (ESP32-S3 rev 0.2, 8 MB embedded PSRAM, USB-UART bridge so `CDCOnBoot=default`),
Arduino-ESP32 3.3.12, default `-Os`:

| | g2p | encoder | dur. pred. | flow | decoder | total |
|---|---:|---:|---:|---:|---:|---:|
| 1 core (benchmark as it was) | 410 | 109 | 233 | 3,232 | 29,872 | 33,869 ms |
| 2 cores | 409 | 79 | 128 | 2,492 | 24,957 | **28,078 ms** |

### Why the decoder was slow

The decoder's channel count halves at every upsample stage while the sequence grows
(32 channels at 1,024 samples down to 2 at 65,536). The old `conv1d()` made one
`dsps_dotprod_f32` call per output value -- about 10 M calls, many only 6-24 elements long
-- plus one `memcpy` per tap to gather the window, and split the cores by 8-channel tiles,
so the stages with 8 or fewer channels used one core. About 650 M multiply-adds ran at
~21 M/s on two cores.

### What changed, step by step (2 cores, ms)

| Step | flow | decoder | total |
|---|---:|---:|---:|
| Baseline | 2,492 | 24,957 | 28,078 |
| Register-blocked float kernel, split by time (at `-Os`) | 2,656 | 14,702 | 18,072 |
| + `#pragma GCC optimize("O3")` in `Ops.h` | 2,232 | 10,708 | 13,610 |
| + fused resblocks, weights decoded once, compile-time Cin, gather `convTranspose1d`, worker stack fix | 2,174 | 6,748 | 9,560 |
| + attention rows split across the cores | 2,018 | 6,743 | 9,399 |
| + polynomial `exp` in softmax | 1,818 | 6,744 | 9,191 |
| + register-blocked attention, `-O3` in `Attention.h` and `DictionaryModel.h` | 1,419 | 6,809 | 8,645 |
| + one stage-sized buffer fewer (PSRAM peak as before, see "Fused resblocks") | 1,420 | 7,042 | **8,879** |

The rows from the fused resblocks to the polynomial `exp` were measured with
`-DTINYTTS_PROFILE` (a few ms of its own); the last two rows are the plain benchmark,
reproduced to the millisecond over two runs.

The 16 kHz voice (`TINYTTS_BENCH_16K`, 1.17 s of audio) on the same board: 15.3 s before
(README, measured with the code before this section), **4,562 ms** after (g2p 228,
encoder 62, duration predictor 114, flow 719, decoder 3,430 ms) -- 3.9x slower than real
time, against 6.0x for the 44.1 kHz voice.

- **Register-blocked kernel** (`ops::detail::conv1dTiles()`): 8 accumulators in registers
  (4 channels x 2 timesteps, or 2 x 4, or 1 x 8 for the narrowest layers), weights in
  internal RAM as `[k][cin][CO]`, so each loaded value feeds several multiply-adds. The
  generated inner loop is a zero-overhead hardware loop of 6 loads and 8 `madd.s` per 8
  multiply-adds, with no spills. The input channel count is a template parameter for
  2/4/8/16/32 so that loop is fully unrolled.
- **Split by time**, not by channel tile, for inputs of 512 or more timesteps; shorter ones
  (encoder, duration predictor, flow) keep splitting by channel tiles, since splitting
  ~20 timesteps makes both cores decode all the weights (that alone made the duration
  predictor slower, 128 -> 198 ms, before the rule was added). Weights up to 32 KB are
  decoded once into internal RAM and shared, so each conv reads its input once.
- **`-O3` for the hot code**, whatever the sketch's optimization level: `Ops.h`,
  `Attention.h` and `DictionaryModel.h` are wrapped in `#pragma GCC push_options` /
  `optimize("O3")`, as in TinySTT. Arduino users no longer need
  `compiler.optimization_flags=-O2` to get it. The kernel step alone went from 14.7 s to
  10.7 s with it; the neural G2P from 400 to 228 ms. Not on the Tang Nano 20K
  (`TINYTTS_SMALL_CODE`, set automatically there): it has no FPU, and the unrolled
  variants would only add code; there the kernels use a runtime channel count.
- **Fused resblocks** (`ops::ConvOut`): conv1 writes LeakyReLU(result), conv2 adds the
  residual in place and writes the next pair's LeakyReLU'd input, and the third pair adds
  1/3 of its result straight into the stage sum. Once the arithmetic was fast, the
  narrow stages were bound by PSRAM traffic (~11 passes over a 512 KB tensor per residual
  pair before, 6 now). A first version kept a sixth stage-sized buffer (LeakyReLU(x),
  shared by the three resblocks), which raised the peak working memory by ~19%; each
  resblock now recomputes it into its own scratch buffer, so the peak is the same as
  before (checked with a heap counter on the host build: 2.58 MB for "Hello world!",
  26.5 MB for a 15 s sentence, both versions). That costs 2.7% on the ESP32-S3 (8.65 s ->
  8.88 s) and 3.6% on the ESP32-P4.
- **`convTranspose1d()` as a gather**: output row `to` only receives taps
  `kk = (to+padding) % stride + m*stride`, so it is computed per output row with the same
  kind of kernel and split by time -- 1,305 ms -> 292 ms.
- **Attention**: rows split across the cores, scores four key rows at a time (four
  independent sums), values with eight channels in registers, read along the rows of v.
  A flow attention call took 111 ms on one core and 72 ms on two before the blocking
  (both at `-Os`); attention in total went from 1,261 ms to 502 ms (profiled).
- **Softmax `exp`**: newlib's `expf` is a software routine of several hundred cycles on
  the S3, and attention calls it ~400k times per utterance. `ops::expNonPositive()` uses
  Cephes' `exp2f` polynomial (relative error ~2e-7); attention time 1,107 -> 906 ms.

Final per-stage profile of the decoder (`-DTINYTTS_PROFILE` plus temporary per-stage
timing, since removed):

| Upsample stage | Channels | Samples | Resblock MACs | Resblock time | Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 32 | 1,024 | 132 M | 949 ms | 139 M/s |
| 1 | 16 | 8,192 | 264 M | 2,124 ms | 124 M/s |
| 2 | 8 | 16,384 | 132 M | 1,319 ms | 100 M/s |
| 3 | 4 | 32,768 | 66 M | 1,040 ms | 63 M/s |
| 4 | 2 | 65,536 | 33 M | 815 ms | 40 M/s |

Stages 0-1 are close to compute-bound; stages 3-4 are still bound by PSRAM (stage 4 moves
~28 MB in ~0.8 s). Internal RAM: 222 KB free after `begin()`, lowest 132 KB during
synthesis.

### Correctness

Desktop: the output matches the previous code to 88.8 dB SNR (at most 1 LSB of 16-bit
audio difference -- float summation order) with 1, 2 and 4 threads; all host tests pass;
AddressSanitizer is clean with 1 and 4 threads, float32 and INT8. The INT8-activation
path is not bit-comparable (its per-row quantization amplifies last-bit differences; the
old code already differs by 48.5 dB between 1 and 2 threads), but stays as far from
float32 as before (20.0 vs 19.9 dB). On the board `t_y=128` holds on every build.

> **Bug found here**: `TileSplitter` asked for a stack of "4096 words", and the docs
> describe a 16 KB worker stack -- but audio-tools' `Task` passes that number straight to
> `xTaskCreatePinnedToCore`, which on ESP32 takes **bytes**. The worker had a 4 KB stack
> all along. The unrolled Cin=32 kernel overflowed it: a "Cache error / MMU entry fault"
> panic in the encoder, invisible on the desktop and under AddressSanitizer. Fixed in
> `TileSplitter::stackDepth()`.

### ESP32-P4 (measured)

Same benchmark on an ESP32-P4 rev 3.2 (32 MB flash, USB-UART bridge, so
`CDCOnBoot=default`; FQBN `esp32:esp32:esp32p4:ChipVariant=postv3,PSRAM=enabled,FlashSize=32M,PartitionScheme=custom,CDCOnBoot=default`),
both cores, default `-Os`. The baseline is the previous library code with the new
benchmark sketch, so it uses both cores too -- it is much faster than the older 28.4 s
P4 number above, which predates the weight-tile transpose:

| | g2p | encoder | dur. pred. | flow | decoder | total |
|---|---:|---:|---:|---:|---:|---:|
| Before | 253 | 42 | 68 | 1,301 | 14,684 | 16,353 ms |
| After | 214 | 29 | 38 | 533 | 3,300 | **4,118 ms** |
| 16 kHz voice, after (1.17 s of audio) | 215 | 29 | 38 | 304 | 1,627 | 2,215 ms (1.9x real time) |

4.0x overall, 4.4x on the decoder -- more than on the S3, consistent with TinySTT's
finding that PSRAM costs the P4 much less: the narrow stages are less memory-bound there.
Profiled (with the earlier sixth buffer, 4.0 s total), `conv1d` is 3.07 s of the 4.0 s
(~650 M multiply-adds at ~215 M/s on two cores,
~3.7 cycles each per core); attention 133 ms, `convTranspose1d` 167 ms, linear 136 ms.
Internal RAM: 442 KB free after `begin()`, lowest 352 KB. `t_y=128` holds.

### Tried and reverted: blocking handoff in `TileSplitter`

Waking the worker and the caller with FreeRTOS binary semaphores instead of polling with
`delay(1)` saved ~35 ms in the flow and encoder, but the decoder got ~250 ms slower (8.65 s
-> 8.87 s total), reproducibly. Not investigated further; reverted.

## What was tried and didn't work (or wasn't worth it)

### DMA-prefetching weight tiles from flash: reverted, silently corrupted data

The idea: overlap the DMA fetch of the *next* weight tile with CPU compute on the
*current* one (GDMA async memcpy, `esp_async_memcpy`), hiding external-memory fetch
latency behind useful work. Implemented as a double-buffered pipeline
(`DmaTilePrefetcher`/`TilePipeline`, since removed) and flashed to real hardware.

**It silently corrupted weight data**: `duration_predictor` produced `t_y=6637` instead
of 128, then crashed downstream with `std::bad_alloc` from a runaway allocation caused
by the garbage duration value.

Root cause: TinyTTS's real, default weight storage is a `const uint8_t[]` compiled into
flash rodata (memory-mapped via the CPU's flash cache/MMU), and ESP-IDF's own
`async_memcpy` docs say DMA requires "DMA-accessible" buffers, explicitly calling out
flash-mapped/MMU-cached read-only data as not necessarily qualifying -- with no error
returned on violation, just wrong bytes. Reverted rather than chase a fix, given the
real (not edge-case) weight storage format hits this exactly.

### Measured before trying again: fetch is not the bottleneck

**Result: fetch is ~1% of total time.**

Before considering a flash→PSRAM copy (which would make weights DMA-accessible and
might make the above approach viable), added temporary instrumentation to measure the
actual fetch-vs-compute split on real hardware. Result, for `decoder`:

| Op | decode (fetch) | compute | decode share |
|---|---|---|---|
| `conv1d` | 468 ms | 34,720 ms | 1.3% |
| `convTranspose1d` | 3 ms | 2,245 ms | 0.1% |

`conv1d` alone is 73.7% of *total* synthesis time (35.2s of 47.1s), and only ~1.3% of
that is fetch. Even a perfect, zero-cost prefetch would save under 1% of total time --
not worth the engineering risk of rebuilding a PSRAM-copy + DMA pipeline. The bottleneck
is squarely **compute** (the dot products in `conv1d`'s ConvResBlock stack, which runs
after every upsample stage on an increasingly long sequence), not memory latency. This
instrumentation was removed after answering the question -- see git history if it's
needed again.

## Lessons that shaped how this was done

- **Real hardware is the only place these bugs show up.** The `std::bad_alloc` crashes
  (whole-tensor cache, then the DMA corruption's downstream effect), the flash-vs-PSRAM
  DMA restriction, and the `dsps_dotprod` overwrite-vs-accumulate bug were all invisible
  on the desktop/host build (uniform malloc'd RAM, no flash-cache-miss latency, no GDMA
  to violate). Every optimization in this document was flashed to real hardware and its
  output checked before being trusted, not just compiled.
- **Never trust a library's doc comment over its actual (vendored, readable) source**
  when a result looks even slightly off -- the `dsps_dotprod` accumulate claim and the
  DMA accessibility assumption were both exactly this class of mistake, one caught by a
  correctness regression (`t_y` deviating from the known-correct value), the other by
  checking ESP-IDF's own docs before committing to the DMA approach a second time.
  `duration_predictor`'s `t_y` for "Hello world!" (must equal 128) has been the standing
  sanity check for every change in this document -- cheap to check, sensitive to almost
  any correctness regression anywhere upstream of `decoder`.
