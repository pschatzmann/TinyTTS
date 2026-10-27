# Potential improvements for TinyTTS on microcontrollers

What's genuinely still open for moving TinyTTS toward real-time (or near real-time)
speech on microcontrollers, based on the current architecture and measured performance
in this repository. For what's already been implemented and measured -- including two
approaches that were tried and turned out to disappoint (dual-core parallelism, INT8
activation quantization) -- see `docs/performance.md` instead; this document only covers
what's still worth doing.

## Current constraints (from existing measurements)

- Current end-to-end timing for `speak("Hello world!")` (~1.49s audio output):
  - ESP32-S3 (optimized, incl. item 1 below): ~8.9s (about 6.0x slower than real time;
    3.9x with the 16 kHz voice)
  - ESP32-P4 (optimized, incl. item 1 below): ~4.1s (about 2.8x slower than real time;
    1.9x with the 16 kHz voice)
- Memory is not the primary blocker (fits in available flash/PSRAM configurations used in this project).
- Compute is the primary blocker; on the ESP32-S3, PSRAM bandwidth also limits the
  decoder's narrow (2-8 channel) stages.
- `decoder` dominates runtime (~80%), and within it `conv1d`; weight fetch/decode is a
  small share.
- Dual-core parallelism (`TileSplitter`) and INT8 activation quantization have both
  already been tried -- real, ~1.2x and disappointing (~1.7x *slower* than the fused float32
  path) respectively, see `docs/performance.md`. Item 1 explains why dual-core gained so
  little; the time split it introduced keeps both cores busy now.

Implication: items 1 and 2 are done; the remaining gains come mainly from integer SIMD on
the ESP32-P4, internal-RAM windows for the narrow decoder stages, better perceived
latency, and/or a structurally lighter decoder path.

## Ranked approaches

### 1) A `conv1d()` built for the decoder's small channel counts (done; parts still open)

**Status: steps 1-4 implemented and measured: ESP32-S3 28.1 s -> 8.9 s, ESP32-P4 16.35 s
-> 4.1 s for "Hello world!" (see "Result" below and `docs/performance.md`, "Kernels for
small channel counts"). Step 5 and integer SIMD on the P4 are still open.** The sections up to "Projection" are
the analysis as written before the work; the ideas come from what TinySTT learned on the
same chips (its `docs/performance.md` and `docs/platform-esp32.md`).

#### Why the decoder is slow

The decoder's channel count halves at every upsample stage while the sequence gets longer
(released 44.1 kHz model, "Hello world!", `t_y=128`):

| Upsample stage | Channels | Samples | Resblock MACs | Dot-product length (cin·k) |
|---|---:|---:|---:|---:|
| 0 | 32 | 1,024 | 132 M | 96–352 |
| 1 | 16 | 8,192 | 264 M | 48–176 |
| 2 | 8 | 16,384 | 132 M | 24–88 |
| 3 | 4 | 32,768 | 66 M | 12–44 |
| 4 | 2 | 65,536 | 33 M | 6–22 |

With `conv_pre` and the ConvTranspose1d layers that is about 650 M MACs, done in 29.8 s on
the ESP32-S3: about 21 M MAC/s on two cores, roughly 5% of what the S3's FPU can do
(about 240 M multiply-adds per second per core). The time goes into overhead, not into
arithmetic:

- `conv1d()`'s float32 path makes one `dsps_dotprod_f32` call per output value: about
  10 M calls, many of them only 6–24 elements long. It also gathers each timestep's
  window with one `memcpy` per tap, about 17 M small copies from PSRAM.
- `TileSplitter` splits the work by tiles of `kWeightTileRows = 8` output channels.
  Stages 2–4 have 8 or fewer channels, so they form a single tile and run on one core.
  That is the likely reason dual-core gave only ~1.21x.

This is the same problem the INT8-activation experiment ran into in `docs/performance.md`:
dot products too short to pay back each call's fixed cost.

#### What to change

1. **`-O3` for the hot code, independent of the sketch's build settings.** TinySTT puts
   `#pragma GCC optimize("O3")` in its `Ops.h`. TinyTTS measured ~15% from `-O2` on the
   ESP32-P4, but users only get it if they change `compiler.optimization_flags`.
   Wrapping `Ops.h` in `push_options`/`pop_options` gives it to everyone.
2. **Profile each decoder stage on the S3 and P4** (`TINYTTS_PROFILE_SCOPE`), to check
   the analysis above before relying on it.
3. **A register-blocked kernel.** TinySTT's batching (`setBatchFrames`) reads its weights
   once per several frames. Here, the equivalent is to keep one timestep's outputs (2–8
   channels in stages 2–4) in registers and loop over taps and input channels. Each
   loaded value then feeds several multiply-adds, with no call per output and no gather
   copy.
4. **Split the work by time, not by output channel,** so every stage uses both cores.
   Wake the worker with a FreeRTOS task notification instead of polling with `delay(1)`.
5. **Run each resblock chain on time windows that fit in internal RAM.** TinySTT measured
   the S3 at 643 MB/s from internal RAM and 59 MB/s from PSRAM; once the kernel is fast,
   the decoder becomes bound by PSRAM traffic. Each of the four large stages makes about
   80 passes over a 512 KB activation tensor, about 170 MB in total, roughly 3 s on the
   S3. This is also the masked CPU window that `ChunkedVocoder` still needs (item 3).

The weight fetch is not the problem (1.3% of `conv1d()`, `docs/performance.md`), so
TinySTT's weight-placement lesson does not apply. Neither does its biggest win, INT8
activations with esp-nn, which relies on 256-element dot products.

#### ESP32-P4

The same steps apply, with two differences:

- **PSRAM matters less.** TinySTT measured only ~10% between PSRAM and internal RAM on
  the P4 (6.3 vs. 5.6 ms per frame), against ~10x on the S3. Step 5 is mainly for
  streaming there.
- **Integer SIMD pays more.** TinySTT's own P4 kernel (`dotS8P4`) was ~15x faster than a
  plain `-O3` loop (0.26 vs. 4.05 ms). Once the data is laid out by time, a 16-bit
  fixed-point decoder kernel vectorized over time looks worthwhile on the P4. Audio
  quality must be checked by SNR against the float32 output.

The P4 numbers in this analysis predated the weight-tile transpose; the baseline
re-measured for "Result" below is 16.35 s.

#### Projection (written before the work)

Assumptions: 1.5–3 cycles per multiply-add for the blocked kernel, 1.7–1.9x from two
cores, and ~3 s of PSRAM traffic on the S3 (partly overlapping compute). The flow only
gets the general gains (`-O3`, better core use): its dot products are longer, so it has
less overhead to remove.

| "Hello world!" | S3 now | S3 projected | P4 now | P4 projected |
|---|---:|---:|---:|---:|
| encoder + duration predictor | 0.27 s | ~0.25 s | 0.17 s | ~0.15 s |
| flow | 4.0 s | ~2.5–3.5 s | 2.4 s | ~1.5–2 s |
| decoder | 29.8 s | ~3–8 s | 25.6 s | ~2–4 s |
| **Total** | **34.1 s** | **~6–11 s** | **~24.7 s** (`-O2`) | **~3.5–6 s** |
| Slower than real time | 23x | ~4–7x | 17x | ~2.5–4x |

That is ~3–6x overall, not real time. Afterwards the flow is half or more of what remains
and needs its own look. Stacked with a 16 kHz model (item 2): S3 ~4–7 s, P4 ~2.5–4 s.
With a 16-bit SIMD decoder on the P4 as well, the P4 could reach roughly 1–2x real time;
that is the least certain number here.

#### Result (measured, ESP32-S3)

Same board and benchmark, Arduino default `-Os`, two cores. The S3 "now" column above
(34.1 s) is an older measurement; the baseline re-measured before this work was 28.1 s
(and the benchmark sketch had been running on one core, see `docs/performance.md`):

| "Hello world!" | Baseline | Projected | Measured |
|---|---:|---:|---:|
| encoder + duration predictor | 0.21 s | ~0.25 s | 0.18 s |
| flow | 2.5 s | ~2.5–3.5 s | 1.4 s |
| decoder | 25.0 s | ~3–8 s | 6.8 s |
| **Total** (incl. g2p) | **28.1 s** | **~6–11 s** | **8.9 s** |
| Slower than real time | 18.9x | ~4–7x | 6.0x |

The output matches the previous float32 code to 88.8 dB SNR (at most 1 LSB). Differences
from the plan:

- The flow gained more than projected (2.5 -> 1.4 s): its cost was mostly attention,
  where newlib's software `expf` in the softmax and single-accumulator dot products were
  the problem, not the convs.
- Step 4's semaphore handoff (instead of `delay(1)` polling) measured slower and was
  reverted; the time split itself is in.
- A real bug turned up on the way: `TileSplitter`'s worker stack was 4 KB, not 16 KB.

**Still open:**

- **Step 5, internal-RAM windows**, for the stages with 8 or fewer channels. They are
  still bound by PSRAM: stage 4 (2 channels) moves ~28 MB in ~0.8 s. Internal RAM is the
  constraint: 132 KB was the lowest free during synthesis in the benchmark, before WiFi or
  I2S. With ~24 KB of window buffers per core, the resblocks' halos (up to 60 samples on
  each side) mean a lot of recomputation for 8 channels. Expected gain about 0.8 s (~10%),
  an estimate.
- **Stage 1 (16 channels, 2.1 s)** runs at ~3.3 cycles per multiply-add per core against
  ~1.75 for the instruction count; the rest is likely FPU and shared-cache stalls with
  both cores busy.
- **ESP32-P4**: measured at 16.35 s -> 4.1 s (2.8x slower than real time; the projection
  was ~3.5–6 s). `conv1d` is 3.07 s of that, at ~3.7 cycles per multiply-add per core, so
  integer SIMD there is the next lever (see above).

#### Trade-offs

- Pros: no retraining and no model change; the output matches the previous float32 path
  to rounding, checked with `t_y=128` and SNR; helps both chips.
- Cons: hand-written kernels per platform; the windowed decoder (step 5) needs the same
  care at window boundaries as `ChunkedVocoder`.

### 2) Retrain at lower native sample rate

**Status: done and measured.** A 16 kHz voice (LJSpeech, fine-tuned with
`research/training/`) ships as `data/ljspeech16k_weights.bin`. On the ESP32-P4, with item
1, "Hello world!" takes 2.2 s for 1.17 s of audio (1.9x slower than real time), against
4.1 s for 1.49 s at 44.1 kHz (2.8x); the vocoder needs ~1.4 s instead of ~2.2 s per second
of audio. On the ESP32-S3: 4.6 s (3.9x), against 8.9 s (6.0x) at 44.1 kHz; 15.3 s before
item 1. The tooling:
`research/training/` can train or fine-tune at any sample rate (`prepare_dataset.py
--sample-rate 16000`), the exported `weights.bin` carries the rate, and the C++ library,
the desktop CLI and the Milk-V TPU tooling all pick it up (`docs/training.md`). On the
desktop CLI, 16 kHz roughly halves vocoder time per second of audio (~205 ms vs. ~400 ms),
and 8 kHz saves little more (~178 ms), because it keeps the same frame rate. The rest of
this section is the original plan.

Train/fine-tune the model for lower output sample rates (16kHz instead of 44.1kHz). The
single biggest remaining lever, and the only one confirmed compute-bound rather than
fetch-bound (see `docs/performance.md`'s fetch-vs-compute measurement).
`text_encoder`/`duration_predictor` operate on phoneme count (sample-rate-independent);
`flow`/`decoder` operate on frame count, which is proportional to sample rate for a
fixed spoken duration (assuming the hop-length/upsample architecture is unchanged).

Original estimate, against the ESP32-S3 measurement at that time (47.1s @ 44.1kHz,
before dual-core and the weight-tile transpose). The desktop measurement above suggests the
8 kHz figure is too optimistic:

| Target rate | Estimated total | vs. current |
|---|---|---|
| 44100 Hz (current) | 47.1 s | -- |
| 16000 Hz | ~18.4 s | ~2.6x faster |
| 8000 Hz | ~10.3 s | ~4.6x faster |

16kHz should stay close to perceptually transparent for a voice-assistant use case; 8kHz
would sound noticeably "telephone-quality" (loses fricative/sibilant detail) but stays
intelligible -- must validate both by listening tests + metrics, not just the timing
projection.

Stacks with the already-measured ESP32-P4 result (`docs/performance.md`): **P4 @ 16kHz
projected ~11s**, ~4.3x faster than the current S3 @ 44.1kHz baseline.

#### Trade-offs

- Pros: large speed gain without complex runtime refactors; stacks with ESP32-P4.
- Cons: requires training pipeline work; potential quality drop at lower sample rate.

### 3) Add streaming decode/output for low first-audio latency

**Status: partly done.** `ChunkedVocoder` (`src/TinyTTS/ChunkedVocoder.h`) runs the decoder
on fixed, overlapping frame windows and hands audio out window by window, matching the
one-pass result to float rounding with 12 frames of context. `TinyTTS::setVocoder()` plugs
it in. So far it's only wired to the Milk-V Duo's TPU decoder (`docs/milkv-duo.md`); the
built-in CPU `Vocoder` still runs in one pass and has no per-frame mask input, which the
windows need at the utterance's ends.

With the built-in CPU vocoder, one `speak()` call still emits audio only after full
synthesis. What's left for microcontrollers: a masked, windowed CPU decoder behind
`ChunkedVocoder`, and immediately writing the produced PCM to output buffers.

- Keep `text_encoder`/`duration_predictor`/`flow` as front-stage planning.
- Decode waveform in chunks with overlap/state carry where required by the decoder.
- Feed an output ring buffer (I2S task drains continuously).

Note this is a genuinely different, finer-grained thing than the desktop CLI's existing
sentence-level chunking (`docs/desktop.md`'s design notes): that splits *text* into
sentences and calls `speak()` once per sentence, which already gets audio started sooner
for multi-sentence input, but each individual `speak()` call still blocks until *that*
sentence's entire decode finishes. This approach would stream PCM out *during* a single
decode pass -- lower latency even for one long sentence, at real implementation cost.

#### Trade-offs

- Pros: dramatically better perceived responsiveness (audio starts earlier).
- Cons: may not significantly reduce total compute time; mainly improves
  latency-to-first-sound; real complexity (state carry across chunk boundaries, ring
  buffer management).

### 4) Replace vocoder with a lighter architecture

**Status: not started -- last resort.**

If throughput remains too far from real-time after the above, switch from the current
HiFi-GAN-style decoder to a lighter vocoder suitable for MCUs.

#### Trade-offs

- Pros: largest long-term speedup potential.
- Cons: major model/training/porting effort; quality tuning needed.

### Beyond microcontrollers: the Raspberry Pi Zero's GPU

On the Pi Zero W, `QpuFlow` and `QpuVocoder` run the flow and the decoder on the VideoCore
IV QPUs: "Hello world!" takes ~0.58 s of synthesis instead of ~15 s, faster than real time.
See `docs/rpi-zero-gpu.md`.

## Phased implementation roadmap

### Phase A: Improve responsiveness quickly

1. Implement chunked decoder output path (first-audio latency reduction, item 3 above) --
   `ChunkedVocoder` exists; the CPU decoder still needs a masked window function.
2. Add profiling hooks for chunk timing and underrun detection.
3. Validate audio continuity (no clicks/pops at chunk boundaries).

### Phase B: Reduce required compute structurally

1. ~~Decoder `conv1d()` for small channel counts (item 1 above)~~ -- done, measured on S3
   and P4; still open: internal-RAM windows, integer SIMD on the P4.
2. ~~Train/fine-tune 16kHz model (item 2 above)~~ -- done, ships in `data/`, measured on
   the P4.
3. ~~Re-measure the 16 kHz voice on the ESP32-S3~~ -- 4.6 s, 3.9x slower than real time.

### Phase C: Last-resort throughput lever

1. Investigate lighter vocoder replacement if phases A-B are still not enough.
2. Prototype with identical front-end to isolate decoder impact.

## Suggested engineering guardrails

- Keep fast correctness sentinel checks in CI/bench runs (existing project checks should remain mandatory).
- Add a repeatable benchmark matrix:
  - board (S3/P4),
  - sample rate,
  - optimization level,
  - latency-to-first-audio and total synthesis time.
- Track both objective and perceptual quality:
  - cosine/SNR where relevant,
  - listening tests for artifacts, intelligibility, and prosody.

## Target framing

Measured with items 1 and 2: the ESP32-P4 is ~1.9x slower than real time with the 16 kHz
voice (2.8x at 44.1 kHz); the ESP32-S3 is ~3.9x slower with the 16 kHz voice (6.0x at
44.1 kHz). What's still open:

- integer SIMD for the decoder on the ESP32-P4 (item 1) -- `conv1d` is ~75% of the P4's
  time, and TinySTT's P4 kernel ran ~15x faster than a plain loop,
- internal-RAM windows for the narrow decoder stages (item 1, ~10% on the S3, less on the
  P4),
- a lighter vocoder (item 4), if those aren't enough.

The most practical near-term wins are:

1. integer SIMD for the decoder on the ESP32-P4 -- plausibly enough for real time there
   with the 16 kHz voice (an estimate),
2. stream audio earlier (better UX latency, item 3),
3. internal-RAM windows for the narrow decoder stages on the ESP32-S3.
