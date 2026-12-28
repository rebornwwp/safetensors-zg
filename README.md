# Safetensors implementation for [Zigrad](https://github.com/Marco-Christiani/zigrad)

A Zig implementation of the [safetensors](https://huggingface.co/docs/safetensors/index) format, compatible with the official Rust/Python implementation (bidirectional interop verified against `safetensors` 0.8.0).

Requires **Zig ≥ 0.17.0** (tested with 0.17.1).

## Quick start

```zig
const std = @import("std");
const stz = @import("safetensors_zg");

pub fn main() !void {
    const allocator = std.heap.page_allocator;

    // Prepare one f32 tensor (2x2). Tensor.data is []align(8) const u8.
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
zig build -Denable_sort=false test   # disable official-style metadata sorting
zig build -Doptimize=ReleaseFast && ./zig-out/bin/benchmark_stz
```

### Ownership and alignment

- `serializeTensors(tensors: []const Tensor, allocator)` returns a single `[]align(8) u8` allocation owned by the caller; free it with `allocator.free(bytes)` (using the same alignment type). The input `Tensor` slice (e.g. `&tensors`, `list.items`) is only read and copied, never freed.
- `Tensor.data` is `[]align(8) const u8`; `shape` is borrowed by the `Tensor` during serialization only.
- `SafeTensorsFile.deserialize(data, allocator)` is **zero-copy**: `file.raw_data` and every `TensorView.data` borrow the caller's `data` buffer, which must outlive the `SafeTensorsFile`. Escape-free tensor names also borrow `data` directly (escaped names are decoded into the arena); callers cannot tell the two apart, so treat **all** names as borrowed — like `TensorView.data`, they are invalid once `data` is freed. `file.deinit()` frees only the parsed metadata allocated from `allocator`, **not** `data`. The buffer itself need not be 8-byte aligned (each tensor's data address is checked against its `dtype.size()` on `get()`).
- `get(name)` returns `Error.TensorNotFound` if no such tensor exists; duplicate tensor names are rejected at deserialize time. `__metadata__` (string-to-string map) is validated but not exposed as a tensor.

### Supported dtypes

`BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `F64`, `I64`, `U64` (15 byte-aligned dtypes). Newer official dtypes (`C64`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `F4`, `F6_E2M3`, `F6_E3M2`) return `Error.UnsupportedDtype`; see [docs/dtypes.md](./docs/dtypes.md) for their formats and why they are not included.

## Benchmarks

Workload matches the official [benchmark.rs](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/benches/benchmark.rs): 5 × 2 MB `F32` tensors (10 MB), 100+ iterations after warmup, times in µs.

**Same-machine head-to-head** (this machine, WSL2 x86_64 / 16 vCPUs; Zig 0.17.1 `-Doptimize=ReleaseFast` vs. official Rust `safetensors` `8265111`, rustc 1.101.0, `cargo bench --bench benchmark`). Both use the system allocator, include the produced buffer/metadata `free`/`Drop` inside the timed region, prevent dead-code elimination, and warm up before sampling:

```
Rust (official impl, criterion 0.8 [lower, estimate, upper]; representative of 3 runs)
Serialize 10_MB       time:   [185.83 µs 189.51 µs 193.29 µs]
Deserialize 10_MB     time:   [1.6891 µs 1.7034 µs 1.7204 µs]

Zig (ours, HEAD 1e4849c; median of 3 runs, ~12k / 50k samples each)
Serialization:   10_MB [min=104.839, median=120.709, avg=126.931, max=1515.697] (n=11813)
Deserialization: 10_MB [min=0.551,   median=0.641,   avg=0.660,   max=34.385]   (n=50000)
```

Across 3 interleaved runs: Rust serialize estimate 189.5–195.0 µs, deserialize 1.686–1.703 µs; Zig serialize median 119.8–122.4 µs (min 102.4–106.2), deserialize median 0.641 µs (min 0.531–0.551). Using median vs. Rust's criterion estimate, Zig is **~1.6× faster at serialization** and **~2.6× faster at deserialization** on the same hardware (min vs. lower bound: ~1.8× / ~3.1×). `max` is occasionally skewed by OS scheduling, so `min`/median are the more reliable indicators.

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
CPU Arch: x86_64 (16 vCPUs)
Zig: 0.17.1   HEAD: 1e4849c
rustc / cargo: 1.101.0   safetensors: 8265111
```

See [docs/optimizations.md](./docs/optimizations.md) for the full optimization log, per-commit test details, A/B tables, and official interop verification records.
