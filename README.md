# Safetensors implementation for [Zigrad](https://github.com/Marco-Christiani/zigrad)

A Zig implementation of the [safetensors](https://huggingface.co/docs/safetensors/index) format, compatible with the official Rust/Python implementation. Validation strictness deliberately tracks the official development branch (`8265111`), so some malformed edge cases that 0.8.0 tolerates are rejected here; bidirectional interop with `safetensors` 0.8.0 is verified for well-formed files (see [docs/rust-feature-parity.md](./docs/rust-feature-parity.md)).

Requires **Zig ≥ 0.17.0** (tested with 0.17.1).

## Quick start

```zig
const std = @import("std");
const stz = @import("safetensors_zg");

pub fn main() !void {
    const allocator = std.heap.page_allocator;

    // Prepare one f32 tensor (2x2). Tensor.data is []const u8 (any alignment).
    const raw align(8) = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const shape = [_]usize{ 2, 2 };
    const tensors = [_]stz.Tensor{.{
        .name = "weights",
        .dtype = .f32,
        .shape = &shape,
        .data = std.mem.sliceAsBytes(&raw),
    }};

    // Serialize: returns one 8-byte-aligned buffer owned by the caller.
    const bytes = try stz.serializeTensors(&tensors, allocator);
    defer allocator.free(bytes);

    // Deserialize: borrows `bytes` (zero-copy) and owns only the parsed metadata.
    var file = try stz.SafeTensorsFile.deserialize(bytes, allocator);
    defer file.deinit();

    const view = try file.get("weights"); // O(1) lookup by name
    const values: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, view.data));
    std.debug.print("{s} {any} {any}\n", .{ view.info.dtype.toString(), view.info.shape, values });
}
```

Build and test:

```sh
zig build test
zig build -Denable_sort=false test   # disable official-style tensor ordering (dtype descending, then name)
zig build -Doptimize=ReleaseFast && ./zig-out/bin/benchmark_stz
```

### Ownership and alignment

- `serializeTensors(tensors: []const Tensor, allocator)` returns a single `[]align(8) u8` allocation owned by the caller; free it with `allocator.free(bytes)` (using the same alignment type). The input `Tensor` slice (e.g. `&tensors`, `list.items`) is only read and copied, never freed. To write a `__metadata__` string-to-string map, use `serializeTensorsWithMetadata(tensors, metadata, allocator)` (`metadata` is `?Metadata`, `null` behaves exactly like `serializeTensors`); keys are written in lexicographical order, matching the official `BTreeMap` ordering. Duplicate input tensor names are rejected with `Error.DuplicateTensorName`, and the reserved tensor name `"__metadata__"` with `Error.InvalidTensorName`; empty names (`""`) and non-UTF-8 names are handled like the official implementation (allowed / rejected respectively). Tensors are written in official order: dtype discriminant descending, then name ascending (disable with `-Denable_sort=false`).
- `Tensor.data` is `[]const u8` (any alignment — the serializer only copies the bytes); `shape` is borrowed by the `Tensor` during serialization only.
- `SafeTensorsFile.deserialize(data, allocator)` is **zero-copy**: `file.raw_data` and every `TensorView.data` borrow the caller's `data` buffer, which must outlive the `SafeTensorsFile`. Escape-free tensor names **and `__metadata__` keys/values** also borrow `data` directly (escaped strings are decoded into the arena); callers cannot tell the two apart, so treat **all** names and metadata strings as borrowed — like `TensorView.data`, they are invalid once `data` is freed. `file.deinit()` frees only the parsed metadata allocated from `allocator`, **not** `data`. The buffer itself need not be 8-byte aligned (each tensor's data address is checked against its `dtype.size()` on `get()`).
- `get(name)` returns `Error.TensorNotFound` if no such tensor exists; duplicate tensor names are rejected at deserialize time. The `__metadata__` map is exposed as `file.metadata` (`Metadata`, a `StringArrayHashMapUnmanaged([]const u8)`) and via `file.getMetadata(key) -> ?[]const u8`; it is never exposed as a tensor (`"__metadata__": null` is accepted as "no metadata", matching the official `Option`). The header is validated as strict JSON: valid UTF-8, no raw control characters, no duplicate known fields, no trailing commas or leading zeros, and unknown property values must be valid JSON (iteratively, so arbitrarily deep nesting cannot overflow the stack).

### Supported dtypes

`BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `F64`, `I64`, `U64` (15 byte-aligned dtypes). Newer official dtypes (`C64`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `F4`, `F6_E2M3`, `F6_E3M2`) return `Error.UnsupportedDtype`; see [docs/dtypes.md](./docs/dtypes.md) for their formats and why they are not included.

## Benchmarks

Workload matches the official [benchmark.rs](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/benches/benchmark.rs): 5 × 2 MB `F32` tensors (10 MB), 100+ iterations after warmup, times in µs.

**Same-machine head-to-head** (this machine, AMD Ryzen 7 9700X / WSL2 x86_64 16 vCPUs; Zig 0.17.1 `-Doptimize=ReleaseFast` vs. official Rust `safetensors` `8265111`, rustc 1.101.0, `cargo bench --bench benchmark`). Both use the system allocator, include the produced buffer/metadata `free`/`Drop` inside the timed region, prevent dead-code elimination, and warm up before sampling. Latest run at `HEAD 5b4be64` (after the core-parity 0–8 round), 3 interleaved runs with both sides pinned to the same logical CPU (`taskset -c 12`):

```
Rust (official impl, criterion 0.8 [lower, estimate, upper]; median run of 3)
Serialize 10_MB       time:   [181.60 µs 183.00 µs 184.56 µs]
Deserialize 10_MB     time:   [1.7573 µs 1.7710 µs 1.7951 µs]

Zig (ours, HEAD 5b4be64; median across 3 runs, ~11.6k / 50k samples each)
Serialization:   10_MB [min=121.683, median=125.408, avg=129.276, max=445.327] (n≈11.6k–11.7k)
Deserialization: 10_MB [min=0.584,   median=0.647,   avg=0.659,   max=52.614]  (n=50000)
```

Across these 3 interleaved runs: Rust serialize estimate 180.95–183.34 µs, deserialize 1.7565–1.7828 µs; Zig serialize median 125.3–125.5 µs (min 121.7–122.2), deserialize median 0.647–0.657 µs (min 0.584–0.594). Using median vs. Rust's criterion estimate, Zig is **~1.46× faster at serialization** (per-run ratios 1.44–1.46×) and **~2.7× faster at deserialization** (per-run 2.71–2.74×) on the same hardware (min vs. lower bound: ~1.5× / ~3.0×). Versus the pre-parity `HEAD ea3bb8d` (deserialize median 0.685 µs, ~2.5×), the core-parity round's redundant-`peek()` elimination sped deserialization up ~5% to 0.647 µs, widening the lead to ~2.7×; serialization is unchanged (~1.5×). Absolute Rust numbers drift a little between sessions (host load), so the ratios are the robust indicator. `max` is occasionally skewed by OS scheduling, so `min`/median are the more reliable indicators.

### New-commit batch A/B (`b761683` → `ea3bb8d`, deserialize-focused)

Benchmarked locally against the pre-pull baseline `b761683` for the pulled commits `65ec331` (name-index `ensureTotalCapacity`), `e372815` (iterative `skipValue` object skipping, DoS fix) and `ad5b569` (reject JSON trailing commas / leading zeros), and `a1114ad` (borrow escape-free tensor names). Method: `c_allocator`, `deserialize + deinit` inside timing, `doNotOptimizeAway`, µs–ms batches of all variants interleaved inside one process with rotating order (separate paired control on the unchanged `serializeTensors` gave 0.0% median difference, IQR ≈ ±0.7%), 3 independent runs × 5 rounds × 20 sub-rounds; numbers below are medians across runs of paired per-sub-round % saved (positive = faster).

| Comparison (saved %, median-based) | 5 × 2 MB (`weight0..4`) | 1000 tensors (`weight{i}`) | 1000 tensors (`model.layers.{i}…` long names) | 10000 tensors (`weight{i}`) | 10000 tensors (`model.layers.{i}…` long names) |
|---|---|---|---|---|---|
| **Net: HEAD `ea3bb8d` vs `b761683`** | **0.00%** (all 3 runs 0.00%) | **+1.75%** (runs 1.44–5.24%) | **+0.95%** (runs 0.86–4.60%) | **+10.35%** (runs 10.19–13.25%) | **+9.50%** (runs 8.75–12.75%) |
| `65ec331` index prealloc vs `b761683` | −1.62% (min-based 0.00%, noise) | +1.49% | +1.89% | +9.27% | +9.50% |
| `ad5b569` strict JSON vs `65ec331` (negative = slower) | −0.18% (min-based −3.59%) | −1.39% | −2.41% | −1.81% | −1.87% |
| `a1114ad` name borrow, isolated¹ | +1.86% | +1.52% | +3.06% | +1.89% | +3.08% |
| Parser loop cleanup `head_z` vs HEAD¹ (later landed as `4726740`) | +8.20% | +7.48% | +8.96% | +7.43% | +8.24% |

¹ Historical probe measurements (the loop cleanup was later landed in `src/root.zig` as `4726740`): `strict_z`/`head_z` check separators only once per iteration (comma at loop bottom, no post-comma or loop-top `peek()`) and use an `inline parseJsonUint` without the redundant `s[1]` bounds check; `head_z` = HEAD + `strict_z` parser loop, so its diff against `strict_z` isolates `a1114ad` name borrowing. Long names are `model.layers.{i}.self_attn.q_proj.weight` (38–41 bytes). See [docs/optimizations.md](./docs/optimizations.md) for full data and reproduction details.

Conclusions:
- **Serialization is untouched** (control A/B ≈ 0.0%).
- **Official 5-tensor 10 MB workload:** net deserialize time at HEAD is unchanged vs. `b761683` (0.0% paired difference in all 3 in-process A/B runs; cross-process `benchmark_stz` runs fluctuate between ~0.66 and ~0.70 µs under host noise, with pre-pull and HEAD overlapping). Gains from index preallocation and name borrowing on 5 short names are offset by the strict-JSON checks.
- **Large headers benefit clearly:** HEAD is **~9.5–10.4% faster at 10,000 tensors** (driven mainly by `65ec331` index preallocation, ~9.3–9.5% here — slightly above the 6–8% measured on macOS — plus ~3% from name borrowing for long names), and **~1–2% (up to ~5%) faster at 1,000 tensors**.
- **Strict-JSON trade-off resolved (`4726740`):** `ad5b569` brought real spec parity with serde_json (verified against official Python 0.8.0), but its implementation peeked again right after every comma (`,` → `peek()` → loop-top `peek()`), costing ~1.4–2.4% on 1k–10k tensor headers (min-based −3.6% on the 5-tensor header) and eating part of `a1114ad`'s name-borrow win. The follow-up landed as `4726740`: `parseHeader` now checks separators once per iteration (comma at loop bottom; the next iteration's `nextToken() != .String` check rejects `,}` naturally, with no loop-top `peek()` at all) plus an `inline parseJsonUint`. Probe measurements showed ~8% faster even on the 10 MB workload (~0.616 → ~0.566 µs in-process); the landed core-package A/B confirms +5–7% deserialize (see [docs/optimizations.md](./docs/optimizations.md), core-package appendix item 0).

For many small tensors (1000 × 8-byte `F64`, same-machine A/B vs. our pre-optimization baseline `2537a1a`, ReleaseFast): serialization ~3.93 ms → ~75 µs (~53×, from pdq sort + single output allocation + dtype packed-key dispatch); deserialization backend allocations ~3013 → ~16 (single bump arena + name index, O(1) `get()`).

**Historical baseline from the original README** (different machine — AMD Ryzen Threadripper PRO 5975WX, Zig 0.14.1 — not directly comparable with the numbers above):

```
Rust (official impl)
Serialize 10_MB       time:   [410.56 µs 411.54 µs 412.55 µs]
Deserialize 10_MB      time:   [2.5461 µs 2.5503 µs 2.5558 µs]

Zig (ours, 0.14.1)
Serialization: 10_MB [min=220.658, avg=311.882, max=330.668]
Deserialization: 10_MB [min=0.831, avg=0.842, max=0.911]
```

![](/speedup.png)

System info:

```
Kernel: 6.6.87.2-microsoft-standard-WSL2
CPU: AMD Ryzen 7 9700X, x86_64 (16 vCPUs)
Zig: 0.17.1   HEAD: ea3bb8d
rustc / cargo: 1.101.0   safetensors: 8265111
```

See [docs/optimizations.md](./docs/optimizations.md) for the full optimization log, per-commit test details, A/B tables, and official interop verification records.
