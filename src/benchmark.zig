//! Benchmarking. See [benchmark.rs](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/benches/benchmark.rs).
//!
//! # ADR
//!
//!   - Only have f32 as benchmark.rs only runs f32 hardcoded.
//!   - It is trivial to use comptime generics in zig but ideally we have something to compare to,
//!     so if more types are ever added to the saftensors benchmarks then lets update this.
//!
//! Fairness with criterion's `b.iter`:
//!   - Every timed iteration uses `c_allocator` (like Rust's `Vec`/`HashMap` system allocator)
//!     and includes the `free`/`deinit` of the produced buffer/metadata inside the timed region.
//!   - Results are passed through `std.mem.doNotOptimizeAway` (the equivalent of `black_box`).
//!   - Warmup is done before sampling; `min` is reported alongside `median`, `avg`, `max`
//!     and the sample count.

const std = @import("std");
const stz = @import("root.zig");

/// Benchmark helper to create a 2MB tensor
fn getSampleData(allocator: std.mem.Allocator) !struct {
    data: []align(8) u8,
    shape: []usize,
    dtype: stz.Dtype,
} {
    // See comments regarding f32
    // 1000 x 500 elements = 500,000 elements; F32 = 4 bytes each => 2,000,000 bytes (~2 MB)
    const shape = try allocator.dupe(usize, &[_]usize{ 1000, 500 });
    const dtype = stz.Dtype.f32;
    const n = shape[0] * shape[1] * dtype.size();
    const data = try allocator.alignedAlloc(u8, .@"8", n);
    @memset(data, 0);
    return .{ .data = data, .shape = shape, .dtype = dtype };
}

const BmResult = struct {
    const Self = @This();
    total_mb: usize,
    avg: f64,
    min: f64,
    median: f64,
    max: f64,
    samples: usize,

    fn _ns_to_us(x: f64) f64 {
        return x / @as(f64, std.time.ns_per_us);
    }

    pub fn as_us(self: Self) Self {
        return Self{
            .total_mb = self.total_mb,
            .avg = _ns_to_us(self.avg),
            .min = _ns_to_us(self.min),
            .median = _ns_to_us(self.median),
            .max = _ns_to_us(self.max),
            .samples = self.samples,
        };
    }

    pub fn print_to_writer(self: Self, writer: anytype) !void {
        try writer.print(
            "{}_MB [min={d:.3}, median={d:.3}, avg={d:.3}, max={d:.3}] (n={d})",
            .{ self.total_mb, self.min, self.median, self.avg, self.max, self.samples },
        );
    }
};

/// Pure statistics over raw nanosecond samples (sorts a copy).
fn computeStats(allocator: std.mem.Allocator, raw: []const u64) !BmResult {
    std.debug.assert(raw.len > 0);
    const sorted = try allocator.dupe(u64, raw);
    defer allocator.free(sorted);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    var total: u64 = 0;
    for (sorted) |x| total += x;
    return .{
        .total_mb = 0,
        .min = @floatFromInt(sorted[0]),
        .median = @floatFromInt(sorted[sorted.len / 2]),
        .avg = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(sorted.len)),
        .max = @floatFromInt(sorted[sorted.len - 1]),
        .samples = sorted.len,
    };
}

/// Collects samples until either the time budget or the sample cap is reached.
const Sampler = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    list: std.ArrayList(u64) = .empty,
    start: std.Io.Timestamp,
    budget_ns: u64,
    max_samples: usize,

    fn init(allocator: std.mem.Allocator, io: std.Io, budget_ns: u64, max_samples: usize) Sampler {
        return .{
            .allocator = allocator,
            .io = io,
            .start = std.Io.Timestamp.now(io, .awake),
            .budget_ns = budget_ns,
            .max_samples = max_samples,
        };
    }

    fn deinit(self: *Sampler) void {
        self.list.deinit(self.allocator);
    }

    fn record(self: *Sampler, t0: std.Io.Timestamp) !void {
        const ns: u64 = @intCast(t0.untilNow(self.io, .awake).toNanoseconds());
        try self.list.append(self.allocator, ns);
    }

    fn shouldContinue(self: *const Sampler) bool {
        return self.list.items.len < self.max_samples and
            self.start.untilNow(self.io, .awake).toNanoseconds() < self.budget_ns;
    }

    fn finish(self: *Sampler, total_mb: usize) !BmResult {
        var r = try computeStats(self.allocator, self.list.items);
        r.total_mb = total_mb;
        return r;
    }
};

fn makeTensors(allocator: std.mem.Allocator, sample: anytype, comptime n_layers: usize) !struct {
    list: std.ArrayList(stz.Tensor),
    total_mb: usize,
} {
    var list = std.ArrayList(stz.Tensor).empty;
    errdefer list.deinit(allocator);
    var total_mb: usize = 0;
    inline for (0..n_layers) |i| {
        const name = std.fmt.comptimePrint("weight{}", .{i});
        try list.append(allocator, stz.Tensor{
            .name = name,
            .dtype = sample.dtype,
            .shape = sample.shape,
            .data = sample.data,
        });
        // See comments regarding f32
        total_mb += sample.data.len / @as(usize, 1e6);
    }
    return .{ .list = list, .total_mb = total_mb };
}

/// Benchmark serialization: builds 5 tensors (total ~10 MB) and measures the time to serialize.
/// Should match the official [benchmark.rs](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/benches/benchmark.rs)
fn benchSerialize(io: std.Io, allocator: std.mem.Allocator) !BmResult {
    const sample = try getSampleData(allocator);
    defer allocator.free(sample.data);
    defer allocator.free(sample.shape);

    const n_layers = 5;
    var built = try makeTensors(allocator, sample, n_layers);
    defer built.list.deinit(allocator);
    std.debug.assert(built.total_mb == n_layers * 2);

    // Warmup (like criterion's 3 s warmup, kept short here).
    for (0..10) |_| {
        const bytes = try stz.serializeTensors(built.list.items, allocator);
        std.mem.doNotOptimizeAway(bytes.ptr);
        allocator.free(bytes);
    }

    var sampler = Sampler.init(allocator, io, 1_500 * std.time.ns_per_ms, 20_000);
    defer sampler.deinit();
    while (sampler.shouldContinue()) {
        const t0 = std.Io.Timestamp.now(io, .awake);
        const bytes = try stz.serializeTensors(built.list.items, allocator);
        std.mem.doNotOptimizeAway(bytes.ptr);
        allocator.free(bytes); // Drop of the returned Vec in criterion's b.iter
        try sampler.record(t0);
    }
    return sampler.finish(built.total_mb);
}

/// Benchmark deserialization: takes a serialized buffer (from 5 tensors) and measures the time to load.
/// Should match the official [benchmark.rs](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/benches/benchmark.rs)
fn benchDeserialize(io: std.Io, allocator: std.mem.Allocator) !BmResult {
    const sample = try getSampleData(allocator);
    defer allocator.free(sample.data);
    defer allocator.free(sample.shape);

    const n_layers = 5;
    var built = try makeTensors(allocator, sample, n_layers);
    defer built.list.deinit(allocator);
    std.debug.assert(built.total_mb == n_layers * 2);

    const serialized = try stz.serialize_tensors(built.list.items, allocator);
    defer allocator.free(serialized);

    for (0..100) |_| {
        var f = try stz.SafeTensorsFile.deserialize(serialized, allocator);
        std.mem.doNotOptimizeAway(f.tensors.ptr);
        f.deinit();
    }

    var sink: usize = 0;
    var sampler = Sampler.init(allocator, io, 1_500 * std.time.ns_per_ms, 50_000);
    defer sampler.deinit();
    while (sampler.shouldContinue()) {
        const t0 = std.Io.Timestamp.now(io, .awake);
        var f = try stz.SafeTensorsFile.deserialize(serialized, allocator);
        // Consume parsed metadata so deserialize cannot be optimized away.
        for (f.tensors) |t| sink += t.data_offset.start + t.data_offset.end;
        f.deinit(); // Drop of SafeTensors in criterion's b.iter
        try sampler.record(t0);
    }
    std.mem.doNotOptimizeAway(sink);
    return sampler.finish(built.total_mb);
}

/// Benchmark runner.
pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.c_allocator;
    const ser_result = try benchSerialize(init.io, allocator);
    const dser_result = try benchDeserialize(init.io, allocator);

    var stdout_buffer: [1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const stdout = &stdout_writer.interface;

    try stdout.print("Serialization: ", .{});
    try ser_result.as_us().print_to_writer(stdout);
    try stdout.print("\nDeserialization: ", .{});
    try dser_result.as_us().print_to_writer(stdout);
    try stdout.print("\n", .{});
    try stdout.flush();
}

test "computeStats reports min, median, avg and max" {
    const a = std.testing.allocator;
    const raw = [_]u64{ 300, 100, 200, 500, 400 };
    const r = try computeStats(a, &raw);
    try std.testing.expectEqual(@as(f64, 100), r.min);
    try std.testing.expectEqual(@as(f64, 300), r.median);
    try std.testing.expectEqual(@as(f64, 300), r.avg);
    try std.testing.expectEqual(@as(f64, 500), r.max);
    try std.testing.expectEqual(@as(usize, 5), r.samples);
}
