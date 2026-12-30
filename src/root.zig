//! Implements the safetensors format https://huggingface.co/docs/safetensors/index
const std = @import("std");
const build_options = @import("build_options");

pub const Error = error{
    InvalidHeader,
    InvalidMetadata,
    DuplicateTensorName,
    InvalidTensorName,
    InvalidOffset,
    NonSequentialOffsets,
    TensorNotFound,
    UnalignedTensor,
    IncompleteBuffer,
    BufferTooSmall,
    TensorShapeOverflow,
    TensorInvalidInfo,
    HeaderOverflow,
    UnsupportedDtype,
};

/// Maximum header size limit [ref](https://github.com/huggingface/safetensors/blob/7bf65ad7d56be10331dd9c15b67d82d1c5f39cc0/safetensors/src/tensor.rs#L8)
pub const MAX_HEADER_SIZE = 100_000_000;

/// `__metadata__` string-to-string map. Keys and values follow the same
/// borrowing contract as `TensorInfo.name` when used in `SafeTensorsFile`.
pub const Metadata = std.StringArrayHashMapUnmanaged([]const u8);

/// Officially supported data types
pub const Dtype = enum {
    bool,
    u8,
    i8,
    f8_e5m2,
    f8_e4m3,
    i16,
    u16,
    f16,
    bf16,
    i32,
    u32,
    f32,
    f64,
    i64,
    u64,

    pub fn size(self: Dtype) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e5m2, .f8_e4m3 => 1,
            .i16, .u16, .f16, .bf16 => 2,
            .i32, .u32, .f32 => 4,
            .i64, .u64, .f64 => 8,
        };
    }

    /// Converts a Dtype enum to its string representation.
    pub fn toString(self: Dtype) []const u8 {
        return switch (self) {
            .bool => "BOOL",
            .u8 => "U8",
            .i8 => "I8",
            .f8_e5m2 => "F8_E5M2",
            .f8_e4m3 => "F8_E4M3",
            .i16 => "I16",
            .u16 => "U16",
            .f16 => "F16",
            .bf16 => "BF16",
            .i32 => "I32",
            .u32 => "U32",
            .f32 => "F32",
            .f64 => "F64",
            .i64 => "I64",
            .u64 => "U64",
        };
    }

    /// Comptime-only: packs a dtype name into a little-endian integer constant.
    fn packKey(comptime s: []const u8) comptime_int {
        return std.mem.readInt(@Int(.unsigned, s.len * 8), s[0..s.len], .little);
    }

    pub fn fromString(str: []const u8) !Dtype {
        // Packed-key dispatch: switch on length, then compare the whole string
        // as a single little-endian integer of the exact width (no OOB reads).
        // Measured ~2-14x faster than the previous eql chain for common dtypes.
        switch (str.len) {
            2 => return switch (std.mem.readInt(u16, str[0..2], .little)) {
                packKey("U8") => .u8,
                packKey("I8") => .i8,
                else => Error.UnsupportedDtype,
            },
            3 => return switch (std.mem.readInt(u24, str[0..3], .little)) {
                packKey("I16") => .i16,
                packKey("U16") => .u16,
                packKey("F16") => .f16,
                packKey("I32") => .i32,
                packKey("U32") => .u32,
                packKey("F32") => .f32,
                packKey("F64") => .f64,
                packKey("I64") => .i64,
                packKey("U64") => .u64,
                else => Error.UnsupportedDtype,
            },
            4 => return switch (std.mem.readInt(u32, str[0..4], .little)) {
                packKey("BOOL") => .bool,
                packKey("BF16") => .bf16,
                else => Error.UnsupportedDtype,
            },
            7 => return switch (std.mem.readInt(u56, str[0..7], .little)) {
                packKey("F8_E5M2") => .f8_e5m2,
                packKey("F8_E4M3") => .f8_e4m3,
                else => Error.UnsupportedDtype,
            },
            else => return Error.UnsupportedDtype,
        }
    }

    /// For Zigrad's style convention
    pub const from_string = fromString;
    /// For Zigrad's style convention
    pub const to_string = toString;
};

/// A simple Tensor type for (de)serialization purposes.
pub const Tensor = struct {
    name: []const u8,
    dtype: Dtype,
    shape: []const usize,
    /// Only read and copied by the serializer; any alignment is accepted.
    data: []const u8,
};

/// Expected byte length of a tensor: `dtype.size()` folded over every non-zero
/// dim with checked multiplication, 0 when any dim is zero. Non-zero dims are
/// bounded even when a zero dim makes the tensor empty (official dev fold:
/// consumers still derive strides from them). Shared by serialize/deserialize
/// so every file we write passes our own reader.
fn expectedByteLen(dtype: Dtype, shape: []const usize) !usize {
    var n: usize = dtype.size();
    var has_zero = false;
    for (shape) |d| {
        if (d == 0) {
            has_zero = true;
            continue;
        }
        n = std.math.mul(usize, n, d) catch return Error.TensorShapeOverflow;
    }
    return if (has_zero) 0 else n;
}

fn stringLess(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn tensorInfoLess(_: void, a: TensorInfo, b: TensorInfo) bool {
    // Official sorts by the (start, end) tuple: an empty span [s,s] sorts
    // before a non-empty span starting at the same s.
    if (a.data_offset.start != b.data_offset.start) return a.data_offset.start < b.data_offset.start;
    return a.data_offset.end < b.data_offset.end;
}

fn tensorIndexNameLess(items: []const Tensor, a: usize, b: usize) bool {
    return std.mem.lessThan(u8, items[a].name, items[b].name);
}

/// Writes `s` as a JSON-escaped quoted string.
fn writeEscapedString(writer: *std.Io.Writer, s: []const u8) !void {
    try writer.writeAll("\"");
    for (s) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x08 => try writer.writeAll("\\b"),
            0x0C => try writer.writeAll("\\f"),
            else => {
                if (c < 0x20) {
                    try writer.print("\\u{x:0>4}", .{c});
                } else {
                    try writer.writeByte(c);
                }
            },
        }
    }
    try writer.writeAll("\"");
}

/// Writes the JSON header for `tensors` in `order` (or natural order if null).
/// `meta_keys` are the sorted keys of `metadata` (empty when no metadata).
/// Used twice: once with a discarding writer to compute the exact JSON length,
/// then directly into the output buffer.
fn writeHeader(
    writer: *std.Io.Writer,
    tensors: []const Tensor,
    order: ?[]const usize,
    metadata: ?Metadata,
    meta_keys: []const []const u8,
) !void {
    try writer.writeAll("{");
    const has_meta = meta_keys.len != 0;
    if (has_meta) {
        try writer.writeAll("\"__metadata__\":{");
        for (meta_keys, 0..) |key, i| {
            if (i != 0) try writer.writeAll(",");
            try writeEscapedString(writer, key);
            try writer.writeAll(":");
            try writeEscapedString(writer, metadata.?.get(key).?);
        }
        try writer.writeAll("}");
    }
    var offset: usize = 0;
    for (0..tensors.len) |pos| {
        const tensor = tensors[if (order) |o| o[pos] else pos];
        if (pos != 0 or has_meta) try writer.writeAll(",");

        const end_offset = offset + tensor.data.len;

        // "__metadata__" is a reserved key in the format. Empty names are
        // legal (official permits them on both read and write).
        if (std.mem.eql(u8, tensor.name, "__metadata__")) return Error.InvalidTensorName;
        try writeEscapedString(writer, tensor.name);
        try writer.writeAll(":{");

        // dtype
        try writer.print("\"dtype\":\"{s}\",", .{tensor.dtype.toString()});

        // shape
        try writer.writeAll("\"shape\":[");
        for (tensor.shape, 0..) |dim, i| {
            // Compact separator like official serde_json::to_string, so a
            // load->resave of an official file is byte-identical.
            if (i != 0) try writer.writeAll(",");
            try writer.print("{}", .{dim});
        }
        try writer.writeAll("],");

        // data_offsets
        // brace is doubled so it's treated as a literal
        try writer.print("\"data_offsets\":[{},{}]}}", .{ offset, end_offset });
        offset = end_offset;
    }
    try writer.writeAll("}");
}

/// Serialize a list of Tensors into a buffer formatted as safetensors.
/// Equivalent to `serializeTensorsWithMetadata(tensors, null, allocator)`.
/// The returned buffer is 8-byte aligned so all supported dtype alignments
/// hold when it is passed to `SafeTensorsFile.deserialize`.
/// NOTE: might make more sense to accept a writer here
pub fn serializeTensors(tensors: []const Tensor, allocator: std.mem.Allocator) ![]align(8) u8 {
    return serializeTensorsWithMetadata(tensors, null, allocator);
}

/// Serialize `tensors` together with an optional `__metadata__` map.
/// Metadata keys are written in lexicographical order (matching the official
/// `BTreeMap` ordering) and appear first in the header. Tensor names equal to
/// the reserved `"__metadata__"` key are rejected with `InvalidTensorName`.
pub fn serializeTensorsWithMetadata(
    tensors: []const Tensor,
    metadata: ?Metadata,
    allocator: std.mem.Allocator,
) ![]align(8) u8 {
    // Sort metadata keys once (lexicographically); stack buffer avoids an
    // allocation for the common small-metadata case.
    var stack_keys: [64][]const u8 = undefined;
    var heap_keys: ?[][]const u8 = null;
    defer if (heap_keys) |k| allocator.free(k);
    const meta_keys: []const []const u8 = blk: {
        const count = if (metadata) |m| m.count() else 0;
        if (count == 0) break :blk &.{};
        const keys = if (count <= stack_keys.len)
            stack_keys[0..count]
        else blk2: {
            heap_keys = try allocator.alloc([]const u8, count);
            break :blk2 heap_keys.?;
        };
        var i: usize = 0;
        var it = metadata.?.iterator();
        while (it.next()) |entry| : (i += 1) keys[i] = entry.key_ptr.*;
        if (count > 1) std.sort.pdq([]const u8, keys, {}, stringLess);
        break :blk keys;
    };
    // Rust's HashMap<String, String> can only hold valid UTF-8; reject invalid
    // metadata strings so we never emit a header the official reader rejects.
    if (meta_keys.len != 0) {
        for (meta_keys) |key| {
            if (!std.unicode.utf8ValidateSlice(key)) return Error.InvalidMetadata;
        }
        var it = metadata.?.iterator();
        while (it.next()) |entry| {
            if (!std.unicode.utf8ValidateSlice(entry.value_ptr.*)) return Error.InvalidMetadata;
        }
    }
    // Validate inputs before writing anything: data length must match shape
    // and dtype, and the shape product must not overflow.
    var total_data_len: usize = 0;
    for (tensors) |tensor| {
        // Like metadata strings, names must be valid UTF-8 so we never emit a
        // header the official reader (or our own) rejects.
        if (!std.unicode.utf8ValidateSlice(tensor.name)) return Error.InvalidTensorName;
        const expected = try expectedByteLen(tensor.dtype, tensor.shape);
        if (tensor.data.len != expected) return Error.TensorInvalidInfo;
        // The per-tensor fold is checked, but the running sum must be too:
        // on 32-bit targets a few ~2 GiB slices wrap usize to a small value.
        total_data_len = std.math.add(usize, total_data_len, tensor.data.len) catch return Error.TensorShapeOverflow;
    }

    // Reject duplicate input names (official UniqueMap semantics) and build the
    // official output order (dtype discriminant descending, then name ascending).
    // Sorting indices by name makes duplicates adjacent regardless of dtype or
    // input order; a stable O(n) counting partition of that name order by dtype
    // size then yields the official order without a second comparison sort.
    // Small lists use stack buffers so the output stays a single allocation.
    var stack_name_order: [64]usize = undefined;
    var stack_final_order: [64]usize = undefined;
    var heap_name_order: ?[]usize = null;
    var heap_final_order: ?[]usize = null;
    defer if (heap_name_order) |o| allocator.free(o);
    defer if (heap_final_order) |o| allocator.free(o);
    const order: ?[]usize = if (tensors.len > 1) blk: {
        const name_order = if (tensors.len <= stack_name_order.len)
            stack_name_order[0..tensors.len]
        else blk2: {
            heap_name_order = try allocator.alloc(usize, tensors.len);
            break :blk2 heap_name_order.?;
        };
        for (0..name_order.len) |i| name_order[i] = i;
        std.sort.pdq(usize, name_order, tensors, tensorIndexNameLess);
        for (name_order[1..], 0..) |idx, i| {
            if (std.mem.eql(u8, tensors[idx].name, tensors[name_order[i]].name)) return Error.DuplicateTensorName;
        }
        if (!build_options.enable_sort) break :blk null;

        // Stable counting partition by dtype discriminant (descending) — the
        // official `prepare` sort key. Our enum declaration order mirrors the
        // official one for the 15 supported dtypes, so @intFromEnum is the
        // bucket. Iterating name_order keeps names ascending within a dtype.
        const final_order = if (tensors.len <= stack_final_order.len)
            stack_final_order[0..tensors.len]
        else blk2: {
            heap_final_order = try allocator.alloc(usize, tensors.len);
            break :blk2 heap_final_order.?;
        };
        const n_dtypes = std.meta.tags(Dtype).len;
        var counts: [n_dtypes]usize = @splat(0);
        for (name_order) |idx| counts[@intFromEnum(tensors[idx].dtype)] += 1;
        var offsets: [n_dtypes]usize = undefined;
        var acc: usize = 0;
        var b: usize = n_dtypes;
        while (b > 0) {
            b -= 1;
            offsets[b] = acc;
            acc += counts[b];
        }
        for (name_order) |idx| {
            const bucket = @intFromEnum(tensors[idx].dtype);
            final_order[offsets[bucket]] = idx;
            offsets[bucket] += 1;
        }
        break :blk final_order;
    } else null;

    // Pass 1: count JSON bytes with a stack-buffered discarding writer (no alloc).
    var discard_buf: [512]u8 = undefined;
    var counter: std.Io.Writer.Discarding = .init(&discard_buf);
    try writeHeader(&counter.writer, tensors, order, metadata, meta_keys);
    const json_len: usize = @intCast(counter.fullCount());
    const padded_len = (json_len + 7) & ~(@as(usize, 7)); // nearest multiple of 8
    if (padded_len > MAX_HEADER_SIZE) return Error.HeaderOverflow;

    // Single output allocation: 8 (header size) + padded header + all tensor
    // data. Checked: even a valid total_data_len can wrap when the header is
    // added (e.g. a single slice of length near maxInt(usize)).
    const file_len = std.math.add(usize, 8 + padded_len, total_data_len) catch return Error.TensorShapeOverflow;
    const out_buffer = try allocator.alignedAlloc(u8, .@"8", file_len);
    errdefer allocator.free(out_buffer);

    // The spec mandates a little-endian u64 header size, independent of host
    // endianness. Like the official serializer, N covers the space padding so
    // readers find tensor data at exactly 8 + N.
    std.mem.writePackedInt(u64, out_buffer[0..8], 0, @as(u64, padded_len), .little);

    // Pass 2: write header directly into the output buffer, then pad with spaces.
    var fw = std.Io.Writer.fixed(out_buffer[8 .. 8 + padded_len]);
    try writeHeader(&fw, tensors, order, metadata, meta_keys);
    std.debug.assert(fw.end == json_len);
    @memset(out_buffer[8 + json_len .. 8 + padded_len], ' ');

    // Append tensor data in the same order as the header.
    var current_offset: usize = 8 + padded_len;
    for (0..tensors.len) |pos| {
        const tensor = tensors[if (order) |o| o[pos] else pos];
        @memcpy(out_buffer[current_offset .. current_offset + tensor.data.len], tensor.data);
        current_offset += tensor.data.len;
    }

    return out_buffer;
}

/// For Zigrad's style convention
pub const serialize_tensors = serializeTensors;
/// For Zigrad's style convention
pub const serialize_tensors_with_metadata = serializeTensorsWithMetadata;

/// Half-open byte range `[start, end)` relative to the beginning of the data section.
pub const DataOffset = struct {
    start: usize,
    end: usize,
};

pub const TensorInfo = struct {
    /// Escape-free names borrow the input buffer; escaped names are decoded
    /// into the arena. Callers cannot tell the two apart: treat every name as
    /// borrowed — it is invalid once the input buffer is freed.
    name: []const u8,
    dtype: Dtype,
    shape: []const usize,
    data_offset: DataOffset,
};

/// View into a tensor (after loading)
pub const TensorView = struct {
    info: TensorInfo,
    data: []const u8,
};

/// Single-threaded bump allocator for parsed metadata. All chunks are released
/// together by `deinit`; individual frees are no-ops. Unlike
/// `std.heap.ArenaAllocator`, it uses no atomic RMW per allocation — a
/// `SafeTensorsFile` is owned by one caller and `deinit` is already exclusive.
const BumpArena = struct {
    const Chunk = struct {
        next: ?*Chunk = null,
        size: usize,
        used: usize = @sizeOf(Chunk), // byte offset from chunk start
    };

    child: std.mem.Allocator,
    head: ?*Chunk = null,
    next_chunk_size: usize = 16 * 1024,

    fn init(child: std.mem.Allocator) BumpArena {
        return .{ .child = child };
    }

    fn deinit(self: *BumpArena) void {
        var cur = self.head;
        while (cur) |chunk| {
            const next = chunk.next;
            const slice: []align(16) u8 = @as([*]align(16) u8, @ptrCast(@alignCast(chunk)))[0..chunk.size];
            self.child.free(slice);
            cur = next;
        }
        self.head = null;
    }

    fn allocator(self: *BumpArena) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
        const self: *BumpArena = @ptrCast(@alignCast(ctx));
        const align_bytes = alignment.toByteUnits();
        var prev: ?*Chunk = null;
        var cur = self.head;
        while (cur) |chunk| {
            const base = @intFromPtr(chunk);
            const start = std.mem.alignForward(usize, base + chunk.used, align_bytes);
            if (start + n <= base + chunk.size) {
                chunk.used = (start - base) + n;
                // Move the active chunk to the front so the hot path stays O(1)
                // even after an oversized allocation forces us to look further.
                if (prev) |p| {
                    p.next = chunk.next;
                    chunk.next = self.head;
                    self.head = chunk;
                }
                return @ptrFromInt(start);
            }
            prev = cur;
            cur = chunk.next;
        }

        const payload = @max(self.next_chunk_size, align_bytes + n);
        self.next_chunk_size = @min(payload * 2, 256 * 1024);
        const total = @sizeOf(Chunk) + payload;
        const mem = self.child.alignedAlloc(u8, .@"16", total) catch return null;
        const chunk: *Chunk = @ptrCast(@alignCast(mem.ptr));
        chunk.* = .{ .next = self.head, .size = total };
        self.head = chunk;

        const base = @intFromPtr(chunk);
        const start = std.mem.alignForward(usize, base + @sizeOf(Chunk), align_bytes);
        chunk.used = (start - base) + n;
        return @ptrFromInt(start);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, _: usize) bool {
        const self: *BumpArena = @ptrCast(@alignCast(ctx));
        _ = alignment;
        if (new_len <= memory.len) return true;
        const mem_start = @intFromPtr(memory.ptr);
        var cur = self.head;
        while (cur) |chunk| {
            const base = @intFromPtr(chunk);
            if (base + chunk.used == mem_start + memory.len and
                mem_start + new_len <= base + chunk.size)
            {
                chunk.used += new_len - memory.len;
                return true;
            }
            cur = chunk.next;
        }
        return false;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        if (resize(ctx, memory, alignment, new_len, ret_addr)) return memory.ptr;
        return null;
    }

    fn free(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize) void {}
};

/// SafeTensors container representing a loaded file.
/// Shapes, the tensor list, the name index and the metadata table are owned by
/// `arena`; escape-free names and metadata keys/values borrow `raw_data`
/// (escaped strings are arena-owned). Treat all of them as borrowed: they are
/// invalid once the input buffer is freed. `raw_data` borrows the caller's
/// buffer and is never freed by `deinit`.
pub const SafeTensorsFile = struct {
    const Self = @This();
    arena: BumpArena,
    header_size: usize,
    tensors: []TensorInfo,
    /// name -> index into `tensors`, owned by `arena`; also enforces unique keys.
    index: std.StringArrayHashMapUnmanaged(usize),
    /// `__metadata__` string-to-string map, owned by `arena`. Keys and values
    /// borrow `raw_data` when escape-free (as with tensor names).
    metadata: Metadata,
    raw_data: []const u8,

    pub fn deinit(self: *Self) void {
        self.arena.deinit();
    }

    /// Look up a `__metadata__` value by key, or null if absent. The returned
    /// slice borrows `raw_data` (or `arena`), just like `TensorInfo.name`.
    pub fn getMetadata(self: Self, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    /// Get a tensor by name in O(1), errors if not found.
    pub fn get(self: Self, name: []const u8) !TensorView {
        const info = self.tensors[self.index.get(name) orelse return Error.TensorNotFound];
        const start = info.data_offset.start + 8 + self.header_size;
        const end = info.data_offset.end + 8 + self.header_size;
        if (end > self.raw_data.len) return Error.IncompleteBuffer;

        // The spec requires alignment to the dtype's own size
        // (e.g. 4 for F32), not to 8 bytes for every dtype. Empty tensors read
        // no bytes, so (like the official reader) they skip the alignment check.
        const data_start_addr = @intFromPtr(self.raw_data.ptr) + start;
        if (start != end and data_start_addr % info.dtype.size() != 0) return Error.UnalignedTensor;

        return TensorView{
            .info = info,
            .data = self.raw_data[start..end],
        };
    }

    /// Deserialize a SafeTensors file from a byte buffer.
    /// Zero-copy: tensor data and escape-free names borrow `data`, which must
    /// outlive the returned file (treat all names as borrowed, like the data).
    pub fn deserialize(data: []const u8, allocator: std.mem.Allocator) !Self {
        if (data.len < 8) return Error.BufferTooSmall;
        const header_size_raw = std.mem.readPackedInt(u64, data[0..8], 0, .little);
        if (header_size_raw > MAX_HEADER_SIZE) return Error.HeaderOverflow;
        // MAX_HEADER_SIZE (100 MB) fits usize even on 32-bit targets.
        const header_size: usize = @intCast(header_size_raw);
        const header_end = 8 + header_size;
        if (header_end > data.len) return Error.BufferTooSmall;

        // Data begins at exactly 8 + N: the spec's space padding is MAY, and
        // the official reader locates data at 8 + N without re-padding N.

        // A single arena owns all parsed metadata, so both successful and
        // error paths release everything with one deinit.
        var arena = BumpArena.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        const parsed = try parseHeaderWithMetadata(data[8..header_end], a);

        // Build the name index once; this also rejects duplicate tensor keys
        // as required by the spec (official UniqueMap). Reserve capacity up
        // front so insertion never grows/rehashes the table mid-loop.
        var index = std.StringArrayHashMapUnmanaged(usize).empty;
        try index.ensureTotalCapacity(a, parsed.tensors.len);
        for (parsed.tensors, 0..) |t, i| {
            const gop = try index.getOrPut(a, t.name);
            if (gop.found_existing) return Error.DuplicateTensorName;
            gop.value_ptr.* = i;
        }

        // Validate the data section like the official implementation:
        // tensors (sorted by offset) must be contiguous, each span must match
        // prod(shape) * dtype.size(), and together they must cover the data
        // section exactly.
        const data_section_len = data.len - header_end;
        var expected_start: usize = 0;
        for (parsed.tensors) |t| {
            const expected = try expectedByteLen(t.dtype, t.shape);
            const s = t.data_offset.start;
            const e = t.data_offset.end;
            if (e - s != expected) return Error.TensorInvalidInfo;
            if (s != expected_start) return Error.NonSequentialOffsets;
            expected_start = e;
        }
        if (expected_start != data_section_len) return Error.IncompleteBuffer;

        return Self{
            .arena = arena,
            .header_size = header_size,
            .tensors = parsed.tensors,
            .index = index,
            .metadata = parsed.metadata,
            .raw_data = data,
        };
    }
};

/// Parse a JSON unsigned integer. Rejects leading zeros ("01") and negative
/// numbers ("-0"), which serde_json rejects for usize fields, and normalizes
/// all parse failures (overflow, non-digit chars) to `Error.InvalidHeader`.
inline fn parseJsonUint(s: []const u8) !usize {
    if (s.len == 0 or s[0] == '-' or (s.len > 1 and s[0] == '0')) return Error.InvalidHeader;
    return std.fmt.parseInt(usize, s, 10) catch return Error.InvalidHeader;
}

const ParsedHeader = struct {
    tensors: []TensorInfo,
    metadata: Metadata,
};

/// Parses JSON header from a slice into tensors and `__metadata__`.
/// Returned names and metadata keys/values may borrow `json` (escape-free
/// strings); `json` must outlive any use of the returned data.
fn parseHeaderWithMetadata(json: []const u8, allocator: std.mem.Allocator) !ParsedHeader {
    // serde_json requires valid UTF-8 and forbids unescaped control characters
    // (other than JSON whitespace \t, \n, \r) anywhere in the header. One
    // linear pass covers both checks before tokenization.
    if (!isValidHeaderText(json)) return Error.InvalidHeader;
    var tensors = std.ArrayList(TensorInfo).empty;
    var metadata = Metadata.empty;
    var seen_metadata = false;

    var scanner = JsonScanner.init(json);
    try scanner.expectToken(.ObjectBegin);
    const outer_empty = (try scanner.peek() == .ObjectEnd);
    if (outer_empty) {
        _ = try scanner.nextToken(); // empty outer object '{}'
    }
    while (!outer_empty) {
        const token = try scanner.nextToken();
        if (token != .String) return Error.InvalidHeader;
        const tensor_name = try unescapeOrBorrow(allocator, scanner.tokenString());
        try scanner.expectToken(.Colon);

        if (std.mem.eql(u8, tensor_name, "__metadata__")) {
            // Spec: a free-form string-to-string map; no other JSON values or
            // duplicate keys are allowed, and the key itself must be unique.
            // Official's Option<UniqueMap> also accepts null as "no metadata".
            if (seen_metadata) return Error.InvalidMetadata;
            seen_metadata = true;
            if (try scanner.peek() == .Null) {
                _ = try scanner.nextToken(); // null = absent metadata
            } else {
                if (try scanner.nextToken() != .ObjectBegin) return Error.InvalidMetadata;
                const meta_empty = (try scanner.peek() == .ObjectEnd);
                if (meta_empty) {
                    _ = try scanner.nextToken(); // empty metadata '{}'
                }
                while (!meta_empty) {
                    const key_token = try scanner.nextToken();
                    if (key_token != .String) return Error.InvalidMetadata;
                    const key = try unescapeOrBorrow(allocator, scanner.tokenString());
                    try scanner.expectToken(.Colon);
                    if (try scanner.nextToken() != .String) return Error.InvalidMetadata;
                    const value = try unescapeOrBorrow(allocator, scanner.tokenString());
                    const gop = try metadata.getOrPut(allocator, key);
                    if (gop.found_existing) return Error.InvalidMetadata;
                    gop.value_ptr.* = value;
                    if (try scanner.peek() == .Comma) {
                        _ = try scanner.nextToken(); // consume ','
                    } else if (try scanner.peek() == .ObjectEnd) {
                        _ = try scanner.nextToken(); // consume '}'
                        break;
                    } else {
                        return Error.InvalidMetadata;
                    }
                }
            }
        } else {
            // Process tensor entry
            try scanner.expectToken(.ObjectBegin);

            var dtype: ?Dtype = null;
            var shape: ?[]usize = null;
            var start_offset: ?usize = null;
            var end_offset: ?usize = null;

            // Parse tensor properties
            while (true) {
                const prop_token = try scanner.nextToken();
                if (prop_token != .String) return Error.InvalidHeader;

                const prop_name = scanner.tokenString();
                try scanner.expectToken(.Colon);

                if (std.mem.eql(u8, prop_name, "dtype")) {
                    if (dtype != null) return Error.InvalidHeader;
                    const dtype_token = try scanner.nextToken();
                    if (dtype_token != .String) return Error.InvalidHeader;
                    dtype = try Dtype.fromString(scanner.tokenString());
                } else if (std.mem.eql(u8, prop_name, "shape")) {
                    if (shape != null) return Error.InvalidHeader;
                    try scanner.expectToken(.ArrayBegin);

                    // Count and parse dims
                    var dimensions = std.ArrayList(usize).empty;
                    if (try scanner.peek() != .ArrayEnd) { // array isnt empty
                        while (true) {
                            const dim_token = try scanner.nextToken();
                            if (dim_token != .Number) return Error.InvalidHeader;

                            // NOTE: while the parser supports scientific notation, this wont.
                            try dimensions.append(allocator, try parseJsonUint(scanner.tokenString()));

                            if (try scanner.peek() == .ArrayEnd) {
                                _ = try scanner.nextToken(); // consume ']'
                                break;
                            }

                            try scanner.expectToken(.Comma);
                        }
                    } else {
                        _ = try scanner.nextToken(); // consume ']'
                    }
                    shape = try dimensions.toOwnedSlice(allocator);
                } else if (std.mem.eql(u8, prop_name, "data_offsets")) {
                    if (start_offset != null or end_offset != null) return Error.InvalidHeader;
                    try scanner.expectToken(.ArrayBegin);

                    // Get start offset
                    const start_token = try scanner.nextToken();
                    if (start_token != .Number) return Error.InvalidHeader;
                    start_offset = try parseJsonUint(scanner.tokenString());

                    try scanner.expectToken(.Comma);

                    // Get end offset
                    const end_token = try scanner.nextToken();
                    if (end_token != .Number) return Error.InvalidHeader;
                    end_offset = try parseJsonUint(scanner.tokenString());

                    try scanner.expectToken(.ArrayEnd);
                } else { // unknown prop: skip its value
                    try scanner.skipValue(allocator);
                }

                if (try scanner.peek() == .Comma) {
                    _ = try scanner.nextToken(); // consume ','
                } else if (try scanner.peek() != .ObjectEnd) {
                    return Error.InvalidHeader;
                } else {
                    _ = try scanner.nextToken(); // consume '}'
                    break;
                }
            }

            // Validate tensor info
            if (dtype == null or shape == null or start_offset == null or end_offset == null) {
                return Error.InvalidHeader;
            }
            if (start_offset.? > end_offset.?) return Error.InvalidOffset;

            // All allocations come from the caller-provided arena, so no
            // per-field errdefer is needed.
            try tensors.append(allocator, TensorInfo{
                .name = tensor_name,
                .dtype = dtype.?,
                .shape = shape.?,
                .data_offset = .{
                    .start = start_offset.?,
                    .end = end_offset.?,
                },
            });
        }

        if (try scanner.peek() == .Comma) {
            _ = try scanner.nextToken(); // consume ','
        } else if (try scanner.peek() == .ObjectEnd) {
            _ = try scanner.nextToken(); // consume '}'
            break;
        } else {
            return Error.InvalidHeader;
        }
    }
    // Reject trailing garbage after the closing brace (serde_json does the same).
    try scanner.expectToken(.End);
    // Always sort by offset: the official impl accepts headers in any order
    // and sorts before validating contiguity. Already-ordered headers (the
    // common case) skip the sort via an O(n) check.
    if (!std.sort.isSorted(TensorInfo, tensors.items, {}, tensorInfoLess)) {
        std.sort.pdq(TensorInfo, tensors.items, {}, tensorInfoLess);
    }
    return .{
        .tensors = try tensors.toOwnedSlice(allocator),
        .metadata = metadata,
    };
}

/// Validates UTF-8 (std's SIMD ASCII fast path) and rejects JSON-illegal
/// control characters (< 0x20 other than \t, \n, \r) with SIMD scanning.
fn isValidHeaderText(s: []const u8) bool {
    if (!std.unicode.utf8ValidateSlice(s)) return false;
    if (std.simd.suggestVectorLength(u8)) |chunk_len| {
        const Chunk = @Vector(chunk_len, u8);
        const limit: Chunk = @splat(0x20);
        const tab: Chunk = @splat('\t');
        const lf: Chunk = @splat('\n');
        const cr: Chunk = @splat('\r');
        var i: usize = 0;
        while (i + chunk_len <= s.len) : (i += chunk_len) {
            const chunk: Chunk = s[i..][0..chunk_len].*;
            const bad = (chunk < limit) & (chunk != tab) & (chunk != lf) & (chunk != cr);
            if (@reduce(.Or, bad)) return false;
        }
        while (i < s.len) : (i += 1) {
            const c = s[i];
            if (c < 0x20 and c != '\t' and c != '\n' and c != '\r') return false;
        }
    } else {
        for (s) |c| {
            if (c < 0x20 and c != '\t' and c != '\n' and c != '\r') return false;
        }
    }
    return true;
}

/// Parse exactly 4 hex digits at `start` into a u16.
fn parseHex4(raw: []const u8, start: usize) !u16 {
    if (start + 4 > raw.len) return Error.InvalidHeader;
    var v: u16 = 0;
    for (raw[start .. start + 4]) |c| {
        const d: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return Error.InvalidHeader,
        };
        v = v * 16 + d;
    }
    return v;
}

/// Like `unescapeDupe`, but borrows `raw` directly when it contains no
/// backslash (zero allocation). The returned slice may point into the
/// caller's header buffer and is only valid while that buffer lives.
fn unescapeOrBorrow(allocator: std.mem.Allocator, raw: []const u8) ![]const u8 {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return raw;
    return unescapeDupe(allocator, raw);
}

/// Duplicate a raw JSON string token, decoding escapes (\" \\ \/ \b \f \n \r \t
/// and \uXXXX incl. UTF-16 surrogate pairs). Fast path: no backslash at all.
fn unescapeDupe(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return allocator.dupe(u8, raw);

    var out = std.ArrayList(u8).empty;
    var i: usize = 0;
    while (i < raw.len) {
        const c = raw[i];
        if (c != '\\') {
            try out.append(allocator, c);
            i += 1;
            continue;
        }
        i += 1;
        if (i >= raw.len) return Error.InvalidHeader;
        switch (raw[i]) {
            '"' => try out.append(allocator, '"'),
            '\\' => try out.append(allocator, '\\'),
            '/' => try out.append(allocator, '/'),
            'b' => try out.append(allocator, 0x08),
            'f' => try out.append(allocator, 0x0C),
            'n' => try out.append(allocator, '\n'),
            'r' => try out.append(allocator, '\r'),
            't' => try out.append(allocator, '\t'),
            'u' => {
                const hi = try parseHex4(raw, i + 1);
                i += 4;
                var codepoint: u21 = hi;
                if (hi >= 0xD800 and hi <= 0xDBFF) {
                    // High surrogate: must be followed by \uDC00-\uDFFF.
                    if (i + 7 > raw.len or raw[i + 1] != '\\' or raw[i + 2] != 'u') return Error.InvalidHeader;
                    const lo = try parseHex4(raw, i + 3);
                    if (lo < 0xDC00 or lo > 0xDFFF) return Error.InvalidHeader;
                    codepoint = 0x10000 + ((@as(u21, hi) - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
                    return Error.InvalidHeader; // lone low surrogate
                }
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(codepoint, &buf) catch return Error.InvalidHeader;
                try out.appendSlice(allocator, buf[0..n]);
            },
            else => return Error.InvalidHeader,
        }
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

/// Token types for `JsonScanner`
const TokenType = enum {
    ObjectBegin, // '{'
    ObjectEnd, // '}'
    ArrayBegin, // '['
    ArrayEnd, // ']'
    Colon, // ':'
    Comma, // ','
    String, // '"..."'
    Number,
    True, // 'true'
    False, // 'false'
    Null, // 'null'
    End, // End of input
};

/// Minimal json scanner for parsing header
const JsonScanner = struct {
    input: []const u8,
    pos: usize = 0,
    token_start: usize = 0,
    token_end: usize = 0,
    current_token: TokenType = .End,

    fn init(input: []const u8) JsonScanner {
        return .{
            .input = input,
        };
    }

    fn peek(self: *@This()) !TokenType {
        self.skipWhitespace();
        if (self.pos >= self.input.len) return .End;

        return switch (self.input[self.pos]) {
            '{' => .ObjectBegin,
            '}' => .ObjectEnd,
            '[' => .ArrayBegin,
            ']' => .ArrayEnd,
            ':' => .Colon,
            ',' => .Comma,
            '"' => .String,
            't' => if (self.pos + 3 < self.input.len and
                std.mem.eql(u8, self.input[self.pos .. self.pos + 4], "true")) .True else Error.InvalidHeader,
            'f' => if (self.pos + 4 < self.input.len and
                std.mem.eql(u8, self.input[self.pos .. self.pos + 5], "false")) .False else Error.InvalidHeader,
            'n' => if (self.pos + 3 < self.input.len and
                std.mem.eql(u8, self.input[self.pos .. self.pos + 4], "null")) .Null else Error.InvalidHeader,
            '0'...'9', '-' => .Number,
            else => Error.InvalidHeader,
        };
    }

    fn nextToken(self: *@This()) !TokenType {
        self.skipWhitespace();
        if (self.pos >= self.input.len) {
            self.current_token = .End;
            return .End;
        }

        self.token_start = self.pos;

        const c = self.input[self.pos];
        self.pos += 1;

        self.current_token = blk: {
            switch (c) {
                '{' => {
                    self.token_end = self.pos;
                    break :blk .ObjectBegin;
                },
                '}' => {
                    self.token_end = self.pos;
                    break :blk .ObjectEnd;
                },
                '[' => {
                    self.token_end = self.pos;
                    break :blk .ArrayBegin;
                },
                ']' => {
                    self.token_end = self.pos;
                    break :blk .ArrayEnd;
                },
                ':' => {
                    self.token_end = self.pos;
                    break :blk .Colon;
                },
                ',' => {
                    self.token_end = self.pos;
                    break :blk .Comma;
                },
                '"' => {
                    // Parse string; a quote closes the string only when preceded
                    // by an even number of backslashes (odd = escaped quote).
                    while (self.pos < self.input.len) {
                        // Global header validation already rejected other control
                        // chars; \t, \n, \r (<= '\r') are legal whitespace only
                        // outside strings.
                        if (self.input[self.pos] <= '\r') return Error.InvalidHeader;
                        if (self.input[self.pos] == '"') {
                            var bs: usize = 0;
                            var i = self.pos;
                            while (i > self.token_start + 1 and self.input[i - 1] == '\\') : (i -= 1) bs += 1;
                            if (bs % 2 == 0) {
                                self.pos += 1;
                                self.token_end = self.pos;
                                break :blk .String;
                            }
                        }
                        self.pos += 1;
                    }
                    return Error.InvalidHeader;
                },
                't' => {
                    if (self.pos + 3 <= self.input.len and
                        std.mem.eql(u8, self.input[self.pos - 1 .. self.pos + 3], "true"))
                    {
                        self.pos += 3;
                        self.token_end = self.pos;
                        break :blk .True;
                    }
                    return Error.InvalidHeader;
                },
                'f' => {
                    if (self.pos + 4 <= self.input.len and
                        std.mem.eql(u8, self.input[self.pos - 1 .. self.pos + 4], "false"))
                    {
                        self.pos += 4;
                        self.token_end = self.pos;
                        break :blk .False;
                    }
                    return Error.InvalidHeader;
                },
                'n' => {
                    if (self.pos + 3 <= self.input.len and
                        std.mem.eql(u8, self.input[self.pos - 1 .. self.pos + 3], "null"))
                    {
                        self.pos += 3;
                        self.token_end = self.pos;
                        break :blk .Null;
                    }
                    return Error.InvalidHeader;
                },
                '0'...'9', '-' => {
                    // Parse number
                    while (self.pos < self.input.len and
                        ((self.input[self.pos] >= '0' and self.input[self.pos] <= '9') or
                            self.input[self.pos] == '.' or self.input[self.pos] == 'e' or
                            self.input[self.pos] == 'E' or self.input[self.pos] == '+' or
                            self.input[self.pos] == '-'))
                    {
                        self.pos += 1;
                    }
                    self.token_end = self.pos;
                    break :blk .Number;
                },
                else => return Error.InvalidHeader,
            }
        };
        return self.current_token;
    }

    fn skipWhitespace(self: *JsonScanner) void {
        while (self.pos < self.input.len and
            (self.input[self.pos] == ' ' or self.input[self.pos] == '\t' or
                self.input[self.pos] == '\n' or self.input[self.pos] == '\r'))
        {
            self.pos += 1;
        }
    }

    fn tokenString(self: *JsonScanner) []const u8 {
        return switch (self.current_token) {
            .String => self.input[self.token_start + 1 .. self.token_end - 1], // Remove quotes
            else => self.input[self.token_start..self.token_end],
        };
    }

    fn expectToken(self: *JsonScanner, expected: TokenType) !void {
        const token = try self.nextToken();
        if (token != expected) return Error.InvalidHeader;
    }

    fn skipValue(self: *JsonScanner, allocator: std.mem.Allocator) !void {
        // Strict iterative JSON value validation: no recursion, so a hostile
        // header with arbitrarily deep nesting cannot overflow the stack.
        var brackets = BracketStack.init(allocator);
        const State = enum(u2) { expect_key, expect_value, expect_colon, after_value };
        var state: State = .expect_key;
        var allow_empty = false; // closing bracket permitted at current depth

        const first = try self.nextToken();
        switch (first) {
            .ObjectBegin => {
                try brackets.push('}');
                state = .expect_key;
                allow_empty = true;
            },
            .ArrayBegin => {
                try brackets.push(']');
                state = .expect_value;
                allow_empty = true;
            },
            .String => {
                try validateSkippedString(self.tokenString());
                return;
            },
            .Number => {
                if (!isValidJsonNumber(self.tokenString())) return Error.InvalidHeader;
                return;
            },
            .True, .False, .Null => return,
            else => return Error.InvalidHeader,
        }

        while (brackets.depth > 0) {
            const token = try self.nextToken();
            const closer: u8 = if (token == .ObjectEnd) '}' else ']';
            switch (state) {
                .expect_key, .expect_value => switch (token) {
                    .ObjectEnd, .ArrayEnd => {
                        if (!allow_empty or closer != brackets.top()) return Error.InvalidHeader;
                        brackets.pop();
                        allow_empty = false;
                        state = .after_value;
                    },
                    .ObjectBegin => {
                        if (state == .expect_key) return Error.InvalidHeader;
                        try brackets.push('}');
                        state = .expect_key;
                        allow_empty = true;
                    },
                    .ArrayBegin => {
                        if (state == .expect_key) return Error.InvalidHeader;
                        try brackets.push(']');
                        state = .expect_value;
                        allow_empty = true;
                    },
                    .String => {
                        try validateSkippedString(self.tokenString());
                        state = if (state == .expect_key) .expect_colon else .after_value;
                        allow_empty = false;
                    },
                    .Number => {
                        if (state == .expect_key) return Error.InvalidHeader;
                        if (!isValidJsonNumber(self.tokenString())) return Error.InvalidHeader;
                        state = .after_value;
                        allow_empty = false;
                    },
                    .True, .False, .Null => {
                        if (state == .expect_key) return Error.InvalidHeader;
                        state = .after_value;
                        allow_empty = false;
                    },
                    else => return Error.InvalidHeader,
                },
                .expect_colon => {
                    if (token != .Colon) return Error.InvalidHeader;
                    state = .expect_value;
                    allow_empty = false;
                },
                .after_value => switch (token) {
                    .Comma => {
                        state = if (brackets.top() == '}') .expect_key else .expect_value;
                        allow_empty = false; // trailing comma forbidden
                    },
                    .ObjectEnd, .ArrayEnd => {
                        if (closer != brackets.top()) return Error.InvalidHeader;
                        brackets.pop();
                        allow_empty = false;
                    },
                    else => return Error.InvalidHeader,
                },
            }
        }
    }
};

/// Bracket stack for `skipValue`: 64 levels fit in a single u64 bitmask with
/// zero allocation; deeper nesting spills into the caller's arena.
const BracketStack = struct {
    bits: u64 = 0, // bit i = 1 for '}', 0 for ']'
    depth: usize = 0,
    heap: ?[]u8 = null,
    allocator: std.mem.Allocator,

    fn init(allocator: std.mem.Allocator) BracketStack {
        return .{ .allocator = allocator };
    }

    fn top(self: *const BracketStack) u8 {
        std.debug.assert(self.depth > 0);
        const idx = self.depth - 1;
        if (idx < 64) {
            return if ((self.bits >> @intCast(idx)) & 1 != 0) '}' else ']';
        }
        return self.heap.?[idx - 64];
    }

    fn push(self: *BracketStack, closer: u8) !void {
        const idx = self.depth;
        if (idx < 64) {
            if (closer == '}') self.bits |= @as(u64, 1) << @intCast(idx);
        } else {
            const hidx = idx - 64;
            if (self.heap == null) {
                self.heap = try self.allocator.alloc(u8, 64);
            } else if (hidx >= self.heap.?.len) {
                self.heap = try self.allocator.realloc(self.heap.?, self.heap.?.len * 2);
            }
            self.heap.?[hidx] = closer;
        }
        self.depth += 1;
    }

    fn pop(self: *BracketStack) void {
        self.depth -= 1;
        const idx = self.depth;
        if (idx < 64) self.bits &= ~(@as(u64, 1) << @intCast(idx));
    }
};

/// RFC 8259 JSON number: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
fn isValidJsonNumber(s: []const u8) bool {
    var i: usize = 0;
    if (i < s.len and s[i] == '-') i += 1;
    if (i >= s.len) return false;
    if (s[i] == '0') {
        i += 1;
    } else if (s[i] >= '1' and s[i] <= '9') {
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    } else {
        return false;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        const frac_start = i;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
        if (i == frac_start) return false;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        const exp_start = i;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
        if (i == exp_start) return false;
    }
    return i == s.len;
}

/// Validate escape sequences and raw control characters in a JSON string
/// token (the quotes are excluded). UTF-8 validity is checked once for the
/// whole header in `deserialize`.
fn validateSkippedString(raw: []const u8) !void {
    var i: usize = 0;
    while (i < raw.len) {
        const c = raw[i];
        if (c < 0x20) return Error.InvalidHeader;
        if (c != '\\') {
            i += 1;
            continue;
        }
        i += 1;
        if (i >= raw.len) return Error.InvalidHeader;
        switch (raw[i]) {
            '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => i += 1,
            'u' => {
                const hi = try parseHex4(raw, i + 1);
                i += 5;
                if (hi >= 0xD800 and hi <= 0xDBFF) {
                    if (i + 6 > raw.len or raw[i] != '\\' or raw[i + 1] != 'u') return Error.InvalidHeader;
                    const lo = try parseHex4(raw, i + 2);
                    if (lo < 0xDC00 or lo > 0xDFFF) return Error.InvalidHeader;
                    i += 6;
                } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
                    return Error.InvalidHeader;
                }
            },
            else => return Error.InvalidHeader,
        }
    }
}

/// Test helper: build an official-style file buffer (LE size prefix holding the
/// padded header length + padded JSON header + zeroed data at exactly 8 + N).
fn testBuffer(allocator: std.mem.Allocator, header: []const u8, data_len: usize) ![]align(8) u8 {
    const padded = (header.len + 7) & ~(@as(usize, 7));
    const buf = try allocator.alignedAlloc(u8, .@"8", 8 + padded + data_len);
    std.mem.writeInt(u64, buf[0..8], @as(u64, padded), .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    if (padded > header.len) @memset(buf[8 + header.len .. 8 + padded], ' ');
    @memset(buf[8 + padded ..], 0);
    return buf;
}

/// Wraps an allocator to count backend allocation calls in tests.
const CountingAllocator = struct {
    child: std.mem.Allocator,
    count: usize = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.count += 1;
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "bump arena serves aligned allocations from few chunks" {
    const a = std.testing.allocator;
    var counter = CountingAllocator{ .child = a };
    var arena = BumpArena.init(counter.allocator());
    defer arena.deinit();

    const ba = arena.allocator();
    const alignments = [_]std.mem.Alignment{ .@"1", .@"2", .@"4", .@"8", .@"16", .@"32", .@"64" };
    for (0..200) |i| {
        const alignment = alignments[i % alignments.len];
        const n = 1 + (i % 37);
        const mem = (ba.rawAlloc(n, alignment, @returnAddress()) orelse return error.OutOfMemory)[0..n];
        try std.testing.expectEqual(@as(usize, 0), @intFromPtr(mem.ptr) % alignment.toByteUnits());
        @memset(mem, @intCast(i & 0xff));
        try std.testing.expectEqual(@as(u8, @intCast(i & 0xff)), mem[n - 1]);
    }
    // Individual frees are no-ops; chunks are only released by deinit.
    try std.testing.expect(counter.count <= 8);
}

test "bump arena resizes the most recent allocation in place" {
    var arena = BumpArena.init(std.testing.allocator);
    defer arena.deinit();
    const ba = arena.allocator();

    const mem = try ba.alloc(u8, 16);
    @memset(mem, 7);
    try std.testing.expect(ba.resize(mem, 64));
    for (mem.ptr[0..16]) |byte| try std.testing.expectEqual(@as(u8, 7), byte);

    const mem2 = try ba.alloc(u8, 16);
    const grown = ba.remap(mem2, 64) orelse return error.OutOfMemory;
    try std.testing.expectEqual(@intFromPtr(mem2.ptr), @intFromPtr(grown.ptr));
}

test "deserialize allocates metadata from a single arena" {
    const a = std.testing.allocator;
    const n = 300;
    var json = std.ArrayList(u8).empty;
    defer json.deinit(a);
    try json.appendSlice(a, "{");
    var entry_buf: [128]u8 = undefined;
    for (0..n) |i| {
        if (i != 0) try json.appendSlice(a, ",");
        const entry = try std.fmt.bufPrint(&entry_buf, "\"t{d}\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ i, i, i + 1 });
        try json.appendSlice(a, entry);
    }
    try json.appendSlice(a, "}");
    const buf = try testBuffer(a, json.items, n);
    defer a.free(buf);

    var counter = CountingAllocator{ .child = a };
    var f = try SafeTensorsFile.deserialize(buf, counter.allocator());
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, n), f.tensors.len);
    try std.testing.expectEqualSlices(u8, "t299", f.tensors[n - 1].name);
    // 300 tensors previously required ~601 backend allocations (one per name
    // and shape, plus list growth); with an arena it is a constant handful.
    try std.testing.expect(counter.count <= 6);
}

test "large unordered header is sorted by offset" {
    const a = std.testing.allocator;
    const n = 500;
    var json = std.ArrayList(u8).empty;
    defer json.deinit(a);
    try json.appendSlice(a, "{");
    var entry_buf: [160]u8 = undefined;
    for (0..n) |i| {
        if (i != 0) try json.appendSlice(a, ",");
        const start = (n - 1 - i) * 4;
        const entry = try std.fmt.bufPrint(&entry_buf, "\"t{d}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ i, start, start + 4 });
        try json.appendSlice(a, entry);
    }
    try json.appendSlice(a, "}");
    const file_buf = try testBuffer(a, json.items, n * 4);
    defer a.free(file_buf);

    var f = try SafeTensorsFile.deserialize(file_buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, n), f.tensors.len);
    for (f.tensors, 0..) |t, i| {
        try std.testing.expectEqual(i * 4, t.data_offset.start);
        try std.testing.expectEqual((i + 1) * 4, t.data_offset.end);
    }
    const name = try std.fmt.allocPrint(a, "t{d}", .{n - 1});
    defer a.free(name);
    const v = try f.get(name);
    try std.testing.expectEqual(@as(usize, 4), v.data.len);
}

test "name index resolves every tensor at large scale" {
    const a = std.testing.allocator;
    const n = 1000;
    var json = std.ArrayList(u8).empty;
    defer json.deinit(a);
    try json.appendSlice(a, "{");
    var entry_buf: [128]u8 = undefined;
    for (0..n) |i| {
        if (i != 0) try json.appendSlice(a, ",");
        const entry = try std.fmt.bufPrint(&entry_buf, "\"t{d}\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ i, i, i + 1 });
        try json.appendSlice(a, entry);
    }
    try json.appendSlice(a, "}");
    const buf = try testBuffer(a, json.items, n);
    defer a.free(buf);

    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, n), f.tensors.len);
    try std.testing.expectEqual(@as(usize, n), f.index.count());
    // Every name must resolve through the index; guards the up-front capacity
    // reservation against off-by-one / load-factor mistakes at scale.
    var name_buf: [16]u8 = undefined;
    for (0..n) |i| {
        const name = try std.fmt.bufPrint(&name_buf, "t{d}", .{i});
        const v = try f.get(name);
        try std.testing.expectEqual(@as(usize, 1), v.data.len);
    }
}

test "serialize sorts large unordered tensor list" {
    const a = std.testing.allocator;
    const n = 100; // > stack_order capacity, exercises heap index path + pdq
    const shape = [_]usize{1};
    var name_bufs: [n][5]u8 = undefined;
    var names: [n][]const u8 = undefined;
    const stride = 8;
    const payloads = try a.alignedAlloc(u8, .@"8", n * stride);
    defer a.free(payloads);
    var backing: [n]Tensor = undefined;
    for (0..n) |i| {
        names[i] = try std.fmt.bufPrint(&name_bufs[i], "t{d:0>4}", .{n - 1 - i});
        const dt: Dtype = if (i % 2 == 0) .f64 else .u8;
        const len = dt.size();
        const off = i * stride;
        @memset(payloads[off .. off + len], @intCast(i + 1));
        backing[i] = .{
            .name = names[i],
            .dtype = dt,
            .shape = &shape,
            .data = @alignCast(payloads[off .. off + len]),
        };
    }
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    const bytes = try serializeTensors(tensors.items, a);
    defer a.free(bytes);

    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, n), f.tensors.len);
    if (build_options.enable_sort) {
        // All f64 tensors come first, sorted by name; then u8 by name.
        try std.testing.expectEqualStrings("t0001", f.tensors[0].name);
        try std.testing.expectEqualStrings("t0099", f.tensors[n / 2 - 1].name);
        try std.testing.expectEqualStrings("t0000", f.tensors[n / 2].name);
    } else {
        try std.testing.expectEqualStrings("t0099", f.tensors[0].name);
        try std.testing.expectEqualStrings("t0098", f.tensors[1].name);
    }
    if (build_options.enable_sort) {
        for (0..n) |i| {
            const v = try f.get(names[i]);
            const len = backing[i].dtype.size();
            const expected: []const u8 = payloads[i * stride .. i * stride + len];
            try std.testing.expectEqualSlices(u8, expected, v.data);
        }
    } else {
        // Without sorting, 1-byte tensors between F64 tensors break alignment.
        const first = try f.get(names[0]); // at offset 0, still aligned
        try std.testing.expectEqualSlices(u8, payloads[0..8], first.data);
        try std.testing.expectError(Error.UnalignedTensor, f.get(names[2]));
    }
}

test "serialize writes output in a single allocation" {
    const a = std.testing.allocator;
    const names = [_][]const u8{ "t9", "t8", "t7", "t6", "t5", "t4", "t3", "t2", "t1", "t0" };
    const shape = [_]usize{3};
    // Stride 8 preserves the 8-byte alignment of each payload slice.
    const stride = 8;
    const payloads = try a.alignedAlloc(u8, .@"8", names.len * stride);
    defer a.free(payloads);
    var backing: [names.len]Tensor = undefined;
    for (names, 0..) |name, i| {
        const off = i * stride;
        @memset(payloads[off .. off + 3], @intCast(i + 1));
        backing[i] = .{
            .name = name,
            .dtype = .u8,
            .shape = &shape,
            .data = @alignCast(payloads[off .. off + 3]),
        };
    }
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);

    var counter = CountingAllocator{ .child = a };
    const bytes = try serializeTensors(tensors.items, counter.allocator());
    defer a.free(bytes);
    try std.testing.expectEqual(@as(usize, 1), counter.count);

    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    // Sorting by name puts t0 first; data must follow the sorted order.
    for (0..names.len) |i| {
        // `names` is reverse-sorted; t{i} was assigned value (names.len - i).
        const v_byte: u8 = @intCast(names.len - i);
        const expected: [3]u8 = .{ v_byte, v_byte, v_byte };
        const name_buf = try std.fmt.allocPrint(a, "t{d}", .{i});
        defer a.free(name_buf);
        const v = try f.get(name_buf);
        try std.testing.expectEqualSlices(u8, &expected, v.data);
    }
}

test "serialize one caller-owned tensor" {
    const testing = std.testing;
    const shape = [_]usize{3};
    const data align(8) = [_]u8{ 1, 2, 3 };
    var backing = [_]Tensor{.{
        .name = "value",
        .dtype = .u8,
        .shape = &shape,
        .data = &data,
    }};
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);

    const bytes = try serializeTensors(tensors.items, testing.allocator);
    defer testing.allocator.free(bytes);
    var file = try SafeTensorsFile.deserialize(bytes, testing.allocator);
    defer file.deinit();
    const view = try file.get("value");
    try testing.expectEqualSlices(u8, &data, view.data);
}

test "serialize empty tensor list" {
    const testing = std.testing;
    // Used to panic in the sortedness check (`items[1..]` on an empty slice).
    const empty = std.ArrayList(Tensor).empty;
    const bytes = try serializeTensors(empty.items, testing.allocator);
    defer testing.allocator.free(bytes);

    // An empty file is just the size prefix and an empty JSON object header.
    try testing.expectEqual(@as(usize, 16), bytes.len);
    try testing.expectEqualSlices(u8, "{}      ", bytes[8..16]);

    var file = try SafeTensorsFile.deserialize(bytes, testing.allocator);
    defer file.deinit();
    try testing.expectEqual(@as(usize, 0), file.tensors.len);
    try testing.expectError(Error.TensorNotFound, file.get("anything"));
}

test "header size is little-endian per spec" {
    const testing = std.testing;
    const shape = [_]usize{3};
    const data align(8) = [_]u8{ 1, 2, 3 };
    var backing = [_]Tensor{.{
        .name = "value",
        .dtype = .u8,
        .shape = &shape,
        .data = &data,
    }};
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);

    const bytes = try serializeTensors(tensors.items, testing.allocator);
    defer testing.allocator.free(bytes);

    const expected_header = "{\"value\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}";
    try testing.expectEqualSlices(u8, expected_header, bytes[8 .. 8 + expected_header.len]);

    // The 8-byte size prefix must be the little-endian encoding of the padded
    // header length (like the official serializer), independent of host
    // endianness (safetensors spec).
    const padded_len = (expected_header.len + 7) & ~(@as(usize, 7));
    var expected_prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &expected_prefix, @as(u64, padded_len), .little);
    try testing.expectEqualSlices(u8, &expected_prefix, bytes[0..8]);
}

test "serialized files are readable by the official reader layout" {
    const testing = std.testing;
    // The official reader locates tensor data at exactly 8 + N (it does not
    // re-pad N), so the written N must include the space padding. Pick a
    // tensor whose JSON header length is not a multiple of 8 to catch the
    // off-by-padding bug.
    const shape = [_]usize{3};
    const data align(8) = [_]u8{ 0xde, 0xad, 0xbe };
    var backing = [_]Tensor{.{
        .name = "value",
        .dtype = .u8,
        .shape = &shape,
        .data = &data,
    }};
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    const bytes = try serializeTensors(tensors.items, testing.allocator);
    defer testing.allocator.free(bytes);

    const n: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    try testing.expect(n % 8 == 0);
    try testing.expectEqual(bytes.len, 8 + n + data.len);

    // Official-style access: header is bytes[8 .. 8+N], data is bytes[8+N ..].
    const header = bytes[8 .. 8 + n];
    try testing.expect(header[0] == '{');
    // Trailing padding must be spaces only.
    var json_end = header.len;
    while (json_end > 0 and header[json_end - 1] == ' ') : (json_end -= 1) {}
    try testing.expect(header[json_end - 1] == '}');
    try testing.expectEqualSlices(u8, &data, bytes[8 + n ..]);

    // And our own reader agrees.
    var file = try SafeTensorsFile.deserialize(bytes, testing.allocator);
    defer file.deinit();
    const view = try file.get("value");
    try testing.expectEqualSlices(u8, &data, view.data);
}

test "all dtypes roundtrip and string dispatch" {
    const testing = std.testing;
    inline for (std.meta.tags(Dtype)) |dt| {
        try testing.expectEqual(dt, try Dtype.fromString(dt.toString()));

        const shape = [_]usize{8 / dt.size()};
        const data: [8]u8 align(8) = @splat(0);
        var backing = [_]Tensor{.{
            .name = "t",
            .dtype = dt,
            .shape = &shape,
            .data = &data,
        }};
        const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
        const bytes = try serializeTensors(tensors.items, testing.allocator);
        defer testing.allocator.free(bytes);
        var file = try SafeTensorsFile.deserialize(bytes, testing.allocator);
        defer file.deinit();
        const view = try file.get("t");
        try testing.expectEqual(dt, view.info.dtype);
        try testing.expectEqualSlices(u8, &data, view.data);
    }
    try testing.expectError(Error.UnsupportedDtype, Dtype.fromString("NOPE"));
    try testing.expectError(Error.UnsupportedDtype, Dtype.fromString("F32X"));
    try testing.expectError(Error.UnsupportedDtype, Dtype.fromString(""));
}

test "roundtrip odd-length f32 tensors (spec alignment)" {
    const testing = std.testing;
    const shape = [_]usize{1};
    const d1: [4]u8 align(8) = @bitCast(@as(f32, 1.0));
    const d2: [4]u8 align(8) = @bitCast(@as(f32, 2.0));
    var backing = [_]Tensor{
        .{ .name = "a", .dtype = .f32, .shape = &shape, .data = &d1 },
        .{ .name = "b", .dtype = .f32, .shape = &shape, .data = &d2 },
    };
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    const bytes = try serializeTensors(tensors.items, testing.allocator);
    defer testing.allocator.free(bytes);
    var file = try SafeTensorsFile.deserialize(bytes, testing.allocator);
    defer file.deinit();
    // "b" lands at data offset 4, which is spec-legal: F32 only requires
    // 4-byte alignment, not 8. This used to fail with UnalignedTensor.
    const va = try file.get("a");
    const vb = try file.get("b");
    try testing.expectEqualSlices(u8, &d1, va.data);
    try testing.expectEqualSlices(u8, &d2, vb.data);
}

test "get rejects offsets misaligned for the dtype" {
    const testing = std.testing;
    const allocator = testing.allocator;
    // u8 at [0,1] then F32 at [1,5]: contiguous and size-correct, but the F32
    // span starts at an address that is not 4-byte aligned.
    const header = "{\"p\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[1,5]}}";
    const buf = try testBuffer(allocator, header, 5);
    defer allocator.free(buf);
    var file = try SafeTensorsFile.deserialize(buf, allocator);
    defer file.deinit();
    try testing.expectError(Error.UnalignedTensor, file.get("w"));
}

test "deserialize accepts unaligned buffer for u8 tensors" {
    const testing = std.testing;
    const allocator = testing.allocator;
    const header = "{\"v\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}";
    const padded = (header.len + 7) & ~(@as(usize, 7));
    const file_size = 8 + padded + 3;
    const backing = try allocator.alloc(u8, file_size + 1);
    defer allocator.free(backing);
    const buf = backing[1..]; // deliberately misaligned start
    std.mem.writeInt(u64, buf[0..8], @as(u64, padded), .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    @memset(buf[8 + header.len .. 8 + padded], ' ');
    @memcpy(buf[8 + padded ..], &[_]u8{ 1, 2, 3 });
    var file = try SafeTensorsFile.deserialize(buf, allocator);
    defer file.deinit();
    const view = try file.get("v");
    try testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3 }, view.data);
}

test "unknown properties are skipped silently" {
    const a = std.testing.allocator;
    const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3],\"extra\":{\"nested\":[1,2]},\"flag\":true,\"note\":\"text\"}}";
    const buf = try testBuffer(a, header, 3);
    defer a.free(buf);
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    const v = try f.get("w");
    try std.testing.expectEqual(@as(usize, 3), v.data.len);
}

test "deeply nested unknown property is skipped without stack overflow" {
    const a = std.testing.allocator;
    // A hostile header may nest an unknown property arbitrarily deep. Skipping
    // it must not recurse once per level: unbounded recursion overflows the
    // stack and crashes the process (a DoS on a few-MB file). Regression guard.
    const levels: usize = 100_000;
    var json = std.ArrayList(u8).empty;
    defer json.deinit(a);
    try json.appendSlice(a, "{\"w\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3],\"evil\":");
    for (0..levels) |_| try json.appendSlice(a, "{\"a\":");
    try json.appendSlice(a, "0");
    for (0..levels) |_| try json.appendSlice(a, "}");
    try json.appendSlice(a, "}}");
    const buf = try testBuffer(a, json.items, 3);
    defer a.free(buf);
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    const v = try f.get("w");
    try std.testing.expectEqual(@as(usize, 3), v.data.len);
}

test "header rejects raw control characters and invalid UTF-8" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"a\tb\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // raw tab in name (#09)
        "{\"a\x00b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // raw NUL (#10)
        "{\"a\xffb\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // invalid UTF-8 (#11)
        "{\"__metadata__\":{\"k\":\"a\x01b\"},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // control in metadata value
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\"extra\":\"a\tb\"}}", // tab in skipped string
        "{\"w\":{\"dtype\":\"\xff\",\"shape\":[1],\"data_offsets\":[0,1]}}", // invalid UTF-8 in dtype
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}\x1f", // trailing control char
        "{\"a\xc0\xafb\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // overlong encoding
        "{\"a\xeda\x80b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // UTF-16 surrogate
        "{\"a\xf4\x90\x80\x80\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", // > U+10FFFF
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 1);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }

    // Valid JSON whitespace and multibyte UTF-8 names/values are accepted.
    const ok = "{\n\t\"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\" : {\r\n\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\n\"__metadata__\":{\"emoji\":\"\xf0\x9f\x9a\x80\"}\n}";
    const buf = try testBuffer(a, ok, 1);
    defer a.free(buf);
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    try std.testing.expectEqualStrings("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", f.tensors[0].name);
    try std.testing.expectEqualStrings("\xf0\x9f\x9a\x80", f.getMetadata("emoji").?);
}

test "unknown property values must be valid JSON (iterative skipValue)" {
    const a = std.testing.allocator;
    const prefix = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],\"extra\":";
    const suffix = "}}";
    const invalid = [_][]const u8{
        "[1,]", // trailing comma in array (Appendix A #06)
        "{\"a\" 1}", // missing colon in object (Appendix A #07)
        "1.2.3", // invalid number (Appendix A #08)
        "{\"a\":1,}", // trailing comma in object
        "{\"a\":1 \"b\":2}", // missing comma
        "[1 2]", // missing comma
        "{\"a\":1]", // mismatched brackets
        "[1}", // mismatched brackets
        "01", // leading zero
        "-", // sign without digits
        "1e", // exponent without digits
        "1e+", // exponent sign without digits
        ".5", // missing leading integer
        "\"\\q\"", // invalid escape
        "\"a\tb\"", // raw tab inside string
        "\"\\uD800\"", // lone high surrogate
        "\"\\uDC00\"", // lone low surrogate
        "{", // truncated object
        "[", // truncated array
    };
    for (invalid) |val| {
        const header = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ prefix, val, suffix });
        defer a.free(header);
        const buf = try testBuffer(a, header, 4);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }

    // Valid values (including braces inside strings and mixed nesting) still pass.
    const valid = "{\"a\":\"}{\",\"b\":[1,-2.5e+3,true,false,null,{\"c\":[]},{}],\"d\":{}}";
    const header = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ prefix, valid, suffix });
    defer a.free(header);
    const buf = try testBuffer(a, header, 4);
    defer a.free(buf);
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 4), (try f.get("w")).data.len);
}

test "malformed headers return errors instead of panicking" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"w\":{\"dtype\":\"U8\",!}}", // invalid char where peek() looks
        "{\"w\":{\"dtype\":\"U8\",tru}}", // invalid literal where peek() looks
        "{\"w\":{", // truncated input
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}} trailing", // garbage after object
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 8);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }
}

test "missing required tensor fields rejected" {
    const a = std.testing.allocator;
    const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[3]}}";
    const buf = try testBuffer(a, header, 8);
    defer a.free(buf);
    try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
}

test "trailing commas are rejected as invalid JSON" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, err: anyerror };
    const cases = [_]Case{
        // serde_json (the official reader) rejects trailing commas; so must we.
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},}", .err = Error.InvalidHeader }, // outer object
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],}}", .err = Error.InvalidHeader }, // tensor object
        .{ .header = "{\"__metadata__\":{\"a\":\"b\",},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", .err = Error.InvalidMetadata }, // metadata object
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, 1);
        defer a.free(buf);
        try std.testing.expectError(case.err, SafeTensorsFile.deserialize(buf, a));
    }
}

test "trailing comma after a property is rejected without top-of-loop peek" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, err: anyerror };
    const cases = [_]Case{
        // Multiple properties followed by ',}' in tensor object and outer object.
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],},}", .err = Error.InvalidHeader },
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},}", .err = Error.InvalidHeader },
        .{ .header = "{\"__metadata__\":{\"a\":\"1\",},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", .err = Error.InvalidMetadata },
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, 1);
        defer a.free(buf);
        try std.testing.expectError(case.err, SafeTensorsFile.deserialize(buf, a));
    }
}

test "leading zeros are rejected as invalid JSON" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, err: anyerror };
    const cases = [_]Case{
        // JSON integers may not have leading zeros ("01"); serde_json rejects them.
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[01],\"data_offsets\":[0,1]}}", .err = Error.InvalidHeader }, // shape dim
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[00,1]}}", .err = Error.InvalidHeader }, // offset start
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,01]}}", .err = Error.InvalidHeader }, // offset end
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, 1);
        defer a.free(buf);
        try std.testing.expectError(case.err, SafeTensorsFile.deserialize(buf, a));
    }
    // A plain "0" is valid and must still be accepted (guard against over-rejection).
    const ok = try testBuffer(a, "{\"w\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}", 0);
    defer a.free(ok);
    var f = try SafeTensorsFile.deserialize(ok, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try f.get("w")).data.len);
}

test "error paths free already-parsed tensors (no leaks)" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, err: anyerror };
    const cases = [_]Case{
        // first tensor valid, second has an unsupported dtype
        .{ .header = "{\"ok\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"bad\":{\"dtype\":\"NOPE\",\"shape\":[1],\"data_offsets\":[3,4]}}", .err = Error.UnsupportedDtype },
        // first tensor valid, second is truncated mid-object
        .{ .header = "{\"ok\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"bad\":{\"dtype\":\"U8\",", .err = Error.InvalidHeader },
        // shape allocated, then a required field turns out to be missing
        .{ .header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[3]}}", .err = Error.InvalidHeader },
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, 8);
        defer a.free(buf);
        try std.testing.expectError(case.err, SafeTensorsFile.deserialize(buf, a));
    }
    // testing.allocator fails the test if any name/shape/list allocation leaks.
}

test "start greater than end rejected at parse time" {
    const a = std.testing.allocator;
    const header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[16,0]}}";
    const buf = try testBuffer(a, header, 16);
    defer a.free(buf);
    // Used to panic later in get() when slicing raw_data[start..end].
    try std.testing.expectError(Error.InvalidOffset, SafeTensorsFile.deserialize(buf, a));
}

test "serialize validates data length against shape and dtype" {
    const a = std.testing.allocator;
    const shape = [_]usize{ 2, 2 };
    const data: [16]u8 align(8) = @splat(0);
    var backing = [_]Tensor{.{
        .name = "w",
        .dtype = .f32,
        .shape = &shape,
        .data = data[0..3], // 3 bytes, but 2x2 f32 requires 16
    }};
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    try std.testing.expectError(Error.TensorInvalidInfo, serializeTensors(tensors.items, a));
}

test "serialize rejects shape product overflow" {
    const a = std.testing.allocator;
    const shape = [_]usize{ std.math.maxInt(usize), 2 };
    const data: [8]u8 align(8) = @splat(0);
    var backing = [_]Tensor{.{
        .name = "w",
        .dtype = .f32,
        .shape = &shape,
        .data = &data,
    }};
    const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    try std.testing.expectError(Error.TensorShapeOverflow, serializeTensors(tensors.items, a));
}

test "tensor names with special characters roundtrip" {
    const a = std.testing.allocator;
    const names = [_][]const u8{ "a\"b", "a\\b", "a\nb", "a\tb\r", "\x01ctrl", "héllo", "😀" };
    for (names) |name| {
        const shape = [_]usize{3};
        const data: [3]u8 align(8) = .{ 1, 2, 3 };
        var backing = [_]Tensor{.{ .name = name, .dtype = .u8, .shape = &shape, .data = &data }};
        const tensors = std.ArrayList(Tensor).fromOwnedSlice(&backing);
        const bytes = try serializeTensors(tensors.items, a);
        defer a.free(bytes);
        var f = try SafeTensorsFile.deserialize(bytes, a);
        defer f.deinit();
        const v = try f.get(name);
        try std.testing.expectEqualSlices(u8, &data, v.data);
    }
}

test "escaped tensor names are decoded on parse" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, name: []const u8 };
    const cases = [_]Case{
        .{ .header = "{\"a\\\\\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .name = "a\\" },
        .{ .header = "{\"q\\\"u\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .name = "q\"u" },
        .{ .header = "{\"\\u0041\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .name = "A" },
        .{ .header = "{\"\\uD83D\\uDE00\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .name = "😀" },
        .{ .header = "{\"a\\nb\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .name = "a\nb" },
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, 3);
        defer a.free(buf);
        var f = try SafeTensorsFile.deserialize(buf, a);
        defer f.deinit();
        _ = try f.get(case.name);
    }
}

test "deserialize borrows escape-free names from the input buffer" {
    const a = std.testing.allocator;
    const header = "{\"weights\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"a\\nb\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[3,5]}}";
    const buf = try testBuffer(a, header, 5);
    defer a.free(buf);

    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();

    // Sorted by offset, weights comes first. An escape-free name must point
    // into the input buffer.
    const plain = f.tensors[0].name;
    try std.testing.expectEqualStrings("weights", plain);
    const buf_start = @intFromPtr(buf.ptr);
    const plain_addr = @intFromPtr(plain.ptr);
    try std.testing.expect(plain_addr >= buf_start and plain_addr + plain.len <= buf_start + buf.len);

    // Escaped names are still decoded into an arena-owned copy, so their
    // pointer lies outside the input buffer.
    const escaped = f.tensors[1].name;
    try std.testing.expectEqualStrings("a\nb", escaped);
    const esc_addr = @intFromPtr(escaped.ptr);
    try std.testing.expect(esc_addr < buf_start or esc_addr >= buf_start + buf.len);
}

test "invalid escapes rejected" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"\\uD800\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", // lone high surrogate
        "{\"\\uDC00\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", // lone low surrogate
        "{\"\\uZZZZ\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", // bad hex
        "{\"abc\\\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", // escaped quote -> unterminated
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 8);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }
}

test "data section validation mirrors official impl" {
    const a = std.testing.allocator;
    const Case = struct { header: []const u8, data_len: usize, err: anyerror };
    const cases = [_]Case{
        // shape claims 40000 bytes but span is 16
        .{ .header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[100,100],\"data_offsets\":[0,16]}}", .data_len = 16, .err = Error.TensorInvalidInfo },
        // overlapping offsets
        .{ .header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"y\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}", .data_len = 16, .err = Error.NonSequentialOffsets },
        // gap between tensors
        .{ .header = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"y\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[8,12]}}", .data_len = 12, .err = Error.NonSequentialOffsets },
        // trailing extra bytes after the last tensor
        .{ .header = "{\"x\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}", .data_len = 8, .err = Error.IncompleteBuffer },
        // data section shorter than declared
        .{ .header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}", .data_len = 8, .err = Error.IncompleteBuffer },
        // shape product overflows usize
        .{ .header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,0]}}", .data_len = 0, .err = Error.TensorShapeOverflow },
    };
    for (cases) |case| {
        const buf = try testBuffer(a, case.header, case.data_len);
        defer a.free(buf);
        try std.testing.expectError(case.err, SafeTensorsFile.deserialize(buf, a));
    }
}

test "zero-sized tensor and unordered header accepted" {
    const a = std.testing.allocator;
    // zero dim -> zero bytes, like the official test_zero_sized_tensor
    const zero_header = "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,0],\"data_offsets\":[0,0]}}";
    const zbuf = try testBuffer(a, zero_header, 0);
    defer a.free(zbuf);
    var zf = try SafeTensorsFile.deserialize(zbuf, a);
    defer zf.deinit();
    const zv = try zf.get("test");
    try std.testing.expectEqual(@as(usize, 0), zv.data.len);

    // tensors may appear in any order in the header; sorted before validation
    const unordered = "{\"b\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[4,7]},\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    const ubuf = try testBuffer(a, unordered, 7);
    defer a.free(ubuf);
    var uf = try SafeTensorsFile.deserialize(ubuf, a);
    defer uf.deinit();
    _ = try uf.get("a");
    _ = try uf.get("b");
}

test "empty tensor name roundtrips like official" {
    const a = std.testing.allocator;
    // Official permits "" on both read and write; load-then-resave must work.
    const shape = [_]usize{3};
    const data: [3]u8 align(8) = .{ 1, 2, 3 };
    const tensors = [_]Tensor{.{ .name = "", .dtype = .u8, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqualSlices(u8, &data, (try f.get("")).data);
}

test "deserialize" {
    const allocator = std.testing.allocator;

    const header =
        \\{
        \\  "weights": {
        \\    "dtype": "F32",
        \\    "shape": [2, 2],
        \\    "data_offsets": [0, 16]
        \\  }
        \\}
    ;

    // Calculate total size with proper alignment
    const header_size = header.len;
    const padded_header_size = (header_size + 7) & ~(@as(usize, 7)); // align to 8 bytes
    const data_size = 4 * @sizeOf(f32); // 2x2 f32 tensor
    const total_size = 8 + padded_header_size + data_size;

    // Allocate aligned buffer
    var aligned_buffer = try allocator.alignedAlloc(u8, .@"8", total_size);
    defer allocator.free(aligned_buffer);

    // Write header size (padded length, like the official serializer)
    std.mem.writePackedInt(u64, aligned_buffer[0..8], 0, @as(u64, padded_header_size), .little);

    // Write header and pad to 8-byte boundary
    @memcpy(aligned_buffer[8 .. 8 + header_size], header);
    if (padded_header_size > header_size) {
        @memset(aligned_buffer[8 + header_size .. 8 + padded_header_size], ' ');
    }

    // Write tensor data (zeros)
    @memset(aligned_buffer[8 + padded_header_size ..], 0);

    var tensors = try SafeTensorsFile.deserialize(aligned_buffer, allocator);
    defer tensors.deinit();

    const tensor = try tensors.get("weights");
    try std.testing.expectEqual(tensor.info.dtype, .f32);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 2 }, tensor.info.shape);
}

test "__metadata__ accepts a string-to-string map" {
    const a = std.testing.allocator;
    const header = "{\"__metadata__\":{\"format\":\"pt\",\"a\\\"b\":\"c\\nd\"},\"w\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}";
    const buf = try testBuffer(a, header, 3);
    defer a.free(buf);

    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 1), f.tensors.len);
    const v = try f.get("w");
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 0, 0 }, v.data);
    try std.testing.expectError(Error.TensorNotFound, f.get("__metadata__"));

    try std.testing.expectEqual(@as(usize, 2), f.metadata.count());
    try std.testing.expectEqualStrings("pt", f.getMetadata("format").?);
    try std.testing.expectEqualStrings("c\nd", f.getMetadata("a\"b").?);
    try std.testing.expectEqual(@as(?[]const u8, null), f.getMetadata("missing"));
    // Escape-free values borrow the input buffer directly (no arena copy).
    const pt = f.getMetadata("format").?;
    try std.testing.expect(@intFromPtr(pt.ptr) >= @intFromPtr(buf.ptr) and
        @intFromPtr(pt.ptr) < @intFromPtr(buf.ptr) + buf.len);
}

test "empty __metadata__ map and no metadata section" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"__metadata__\":{},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 1);
        defer a.free(buf);
        var f = try SafeTensorsFile.deserialize(buf, a);
        defer f.deinit();
        try std.testing.expectEqual(@as(usize, 0), f.metadata.count());
        try std.testing.expectEqual(@as(?[]const u8, null), f.getMetadata("format"));
    }
}

test "__metadata__ rejects invalid values and duplicate keys" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"__metadata__\":{\"a\":1},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":true},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":null},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":[\"x\"]},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":{\"b\":\"c\"}},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":\"1\",\"a\":\"2\"},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"a\":\"1\"},\"__metadata__\":{\"b\":\"2\"},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 1);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidMetadata, SafeTensorsFile.deserialize(buf, a));
    }
}

test "duplicate tensor names are rejected" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}",
        // Escaped key decodes to the same name -> still a duplicate.
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"\\u0077\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}",
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 2);
        defer a.free(buf);
        try std.testing.expectError(Error.DuplicateTensorName, SafeTensorsFile.deserialize(buf, a));
    }
}

test "all supported dtypes roundtrip" {
    const a = std.testing.allocator;
    const all = [_]Dtype{
        .bool, .u8,  .i8,  .f8_e5m2, .f8_e4m3,
        .i16,  .u16, .f16, .bf16,    .i32,
        .u32,  .f32, .f64, .i64,     .u64,
    };
    for (all) |dtype| {
        try std.testing.expectEqual(dtype, try Dtype.fromString(dtype.toString()));
    }
    // Newer official dtypes are intentionally not supported yet (see docs/dtypes.md).
    for ([_][]const u8{ "F4", "F6_E2M3", "F6_E3M2", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ", "C64" }) |name| {
        try std.testing.expectError(Error.UnsupportedDtype, Dtype.fromString(name));
    }

    // Serialize one 8-byte tensor of every dtype and read them all back by name.
    // 8-byte spans keep every offset aligned to its dtype size (the serializer
    // sorts by descending dtype discriminant but does not pad between tensors).
    var data: [8]u8 align(8) = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var backing: [all.len]Tensor = undefined;
    var shapes: [all.len][1]usize = undefined;
    for (all, 0..) |dtype, i| {
        shapes[i] = .{8 / dtype.size()};
        backing[i] = .{
            .name = dtype.toString(),
            .dtype = dtype,
            .shape = &shapes[i],
            .data = &data,
        };
    }
    const list = std.ArrayList(Tensor).fromOwnedSlice(&backing);
    const bytes = try serializeTensors(list.items, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqual(all.len, f.index.count());
    for (all) |dtype| {
        const v = try f.get(dtype.toString());
        try std.testing.expectEqual(dtype, v.info.dtype);
        try std.testing.expectEqualSlices(u8, &data, v.data);
    }
    try std.testing.expectError(Error.TensorNotFound, f.get("nonexistent"));
}

test "serializeTensors accepts a const slice and TensorInfo exposes DataOffset" {
    const a = std.testing.allocator;
    const shape = [_]usize{3};
    const data: [3]u8 align(8) = .{ 10, 20, 30 };
    const tensors = [_]Tensor{.{ .name = "x", .dtype = .u8, .shape = &shape, .data = &data }};

    // A []const Tensor literal works directly; no ArrayList is required.
    const bytes = try serialize_tensors(&tensors, a);
    defer a.free(bytes);

    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    const view = try f.get("x");
    const off: DataOffset = view.info.data_offset;
    try std.testing.expectEqual(@as(usize, 0), off.start);
    try std.testing.expectEqual(@as(usize, 3), off.end);
    try std.testing.expectEqualSlices(u8, &data, view.data);
}

test "serializeTensorsWithMetadata writes sorted __metadata__ and roundtrips" {
    const a = std.testing.allocator;
    const shape = [_]usize{3};
    const data: [3]u8 align(8) = .{ 10, 20, 30 };
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data }};

    var meta = Metadata.empty;
    try meta.put(a, "z", "1");
    try meta.put(a, "format", "pt");
    try meta.put(a, "a\"b", "c\nd");
    defer meta.deinit(a);

    const bytes = try serializeTensorsWithMetadata(&tensors, meta, a);
    defer a.free(bytes);
    const json_len: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    try std.testing.expect(std.mem.startsWith(u8, bytes[8 .. 8 + json_len],
        "{\"__metadata__\":{\"a\\\"b\":\"c\\nd\",\"format\":\"pt\",\"z\":\"1\"},\"w\":"));

    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 3), f.metadata.count());
    try std.testing.expectEqualStrings("pt", f.getMetadata("format").?);
    try std.testing.expectEqualStrings("c\nd", f.getMetadata("a\"b").?);
    try std.testing.expectEqualStrings("1", f.getMetadata("z").?);
    try std.testing.expectEqualSlices(u8, &data, (try f.get("w")).data);

    // Re-serializing a parsed file's metadata must preserve it exactly.
    const copy = try serializeTensorsWithMetadata(&tensors, f.metadata, a);
    defer a.free(copy);
    try std.testing.expectEqualSlices(u8, bytes, copy);
}

test "serializeTensorsWithMetadata with empty or null metadata matches serializeTensors" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data }};
    const plain = try serializeTensors(&tensors, a);
    defer a.free(plain);

    const empty = Metadata.empty;
    const with_empty = try serializeTensorsWithMetadata(&tensors, empty, a);
    defer a.free(with_empty);
    try std.testing.expectEqualSlices(u8, plain, with_empty);

    const with_null = try serializeTensorsWithMetadata(&tensors, null, a);
    defer a.free(with_null);
    try std.testing.expectEqualSlices(u8, plain, with_null);
}

test "negative and overflowing integers are rejected as invalid headers" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[-0],\"data_offsets\":[0,0]}}", // Appendix A #12
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,-1]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1e2],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[18446744073709551616],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,18446744073709551616]}}",
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 4);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }
}

test "duplicate required tensor fields are rejected" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        // Duplicate dtype (same and different values)
        "{\"w\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        // Duplicate shape (including the overwrite case serde_json rejects)
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"shape\":[1],\"data_offsets\":[0,4]}}",
        // Duplicate data_offsets
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],\"data_offsets\":[0,4]}}",
    };
    for (cases) |header| {
        const buf = try testBuffer(a, header, 4);
        defer a.free(buf);
        try std.testing.expectError(Error.InvalidHeader, SafeTensorsFile.deserialize(buf, a));
    }
    // Repeated unknown properties are still ignored, matching serde_json.
    const ok = try testBuffer(a,
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\"extra\":1,\"extra\":2}}", 1);
    defer a.free(ok);
    var f = try SafeTensorsFile.deserialize(ok, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 1), (try f.get("w")).data.len);
}

test "zero-dimensional tensors still bound the non-zero dim product" {
    const a = std.testing.allocator;
    // Appendix A #14: 4 (F32 size) * 2^62 overflows usize even though shape[0] == 0.
    const bad = try testBuffer(a,
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[0,4611686018427387904],\"data_offsets\":[0,0]}}", 0);
    defer a.free(bad);
    try std.testing.expectError(Error.TensorShapeOverflow, SafeTensorsFile.deserialize(bad, a));

    const ok = try testBuffer(a,
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[0,100,100],\"data_offsets\":[0,0]}}", 0);
    defer a.free(ok);
    var f = try SafeTensorsFile.deserialize(ok, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try f.get("w")).data.len);
}

test "serializeTensors rejects duplicate input tensor names" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const data4: [4]u8 align(8) = .{ 1, 2, 3, 4 };
    const tensors = [_]Tensor{
        .{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data },
        .{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data },
    };
    try std.testing.expectError(Error.DuplicateTensorName, serializeTensors(&tensors, a));
    try std.testing.expectError(Error.DuplicateTensorName, serializeTensorsWithMetadata(&tensors, null, a));

    // Non-adjacent duplicates (same dtype) must also be rejected, whether or
    // not official sorting is enabled.
    const non_adjacent = [_]Tensor{
        .{ .name = "a", .dtype = .u8, .shape = &shape, .data = &data },
        .{ .name = "b", .dtype = .u8, .shape = &shape, .data = &data },
        .{ .name = "a", .dtype = .u8, .shape = &shape, .data = &data },
    };
    try std.testing.expectError(Error.DuplicateTensorName, serializeTensors(&non_adjacent, a));

    // Cross-dtype duplicates: same name with different dtype sizes lands in
    // different size groups, so an adjacency-only check would miss them.
    const cross_dtype = [_]Tensor{
        .{ .name = "w", .dtype = .f32, .shape = &shape, .data = &data4 },
        .{ .name = "y", .dtype = .f32, .shape = &shape, .data = &data4 },
        .{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data },
    };
    try std.testing.expectError(Error.DuplicateTensorName, serializeTensors(&cross_dtype, a));
}

test "serializeTensors rejects reserved __metadata__ tensor name" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "__metadata__", .dtype = .u8, .shape = &shape, .data = &data }};
    try std.testing.expectError(Error.InvalidTensorName, serializeTensors(&tensors, a));
}

test "deserialize accepts unpadded N (Appendix A 01)" {
    const a = std.testing.allocator;
    // Official-style file: N=54 (not a multiple of 8), data at exactly 8+N.
    // The spec says padding is MAY; the official reader does not re-pad N.
    var backing: [68]u8 align(8) = undefined;
    const buf = backing[2..68]; // shift so the F32 data address is 4-aligned
    _ = try std.fmt.hexToBytes(buf, "36000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d0000803f");
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    const v = try f.get("t");
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x00, 0x00, 0x80, 0x3f }, v.data);
}

test "deserialize rejects data placed at padded position when N is unpadded (Appendix A 02)" {
    const a = std.testing.allocator;
    // N=54 but two pad spaces sit between header and data: the official reader
    // rejects (the 4 trailing bytes are not covered by any tensor).
    var buf: [68]u8 = undefined;
    _ = try std.fmt.hexToBytes(&buf, "36000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d20200000803f");
    try std.testing.expectError(Error.IncompleteBuffer, SafeTensorsFile.deserialize(&buf, a));
}

test "deserialize rejects coverage mismatch for unpadded N (probe P4)" {
    const a = std.testing.allocator;
    const json = "{\"t\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}";
    // N=57 (not a multiple of 8) with 10 data bytes at 8+N, but the tensor
    // span covers only 3: exact-coverage validation must reject, not misread.
    const n = 57;
    var buf: [8 + n + 10]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], n, .little);
    @memcpy(buf[8 .. 8 + json.len], json);
    @memset(buf[8 + json.len .. 8 + n], ' ');
    for (buf[8 + n ..], 0..) |*b, i| b.* = @intCast(i);
    try std.testing.expectError(Error.IncompleteBuffer, SafeTensorsFile.deserialize(&buf, a));
}

test "unpadded N with empty data section is consistent end-to-end (probe P8)" {
    const a = std.testing.allocator;
    const json = "{\"t\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    // N=57, buffer ends at 8+N (empty data section). deserialize and get must
    // agree: both succeed, not deserialize-ok-then-get-fails.
    const n = 57;
    var buf: [8 + n]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], n, .little);
    @memcpy(buf[8 .. 8 + json.len], json);
    @memset(buf[8 + json.len ..], ' ');
    var f = try SafeTensorsFile.deserialize(&buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try f.get("t")).data.len);
}

test "serialize rejects overflowing non-zero dims even with a zero dim" {
    const a = std.testing.allocator;
    // 4 (F32 size) * 2^62 overflows usize even though shape[0] == 0. The
    // reader rejects this (Appendix A #14); the writer must agree so every
    // file we emit passes our own deserialize.
    const shape = [_]usize{ 0, 4611686018427387904 };
    const data: [0]u8 align(8) = .{};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .f32, .shape = &shape, .data = &data }};
    try std.testing.expectError(Error.TensorShapeOverflow, serializeTensors(&tensors, a));
}

test "zero-dim tensor roundtrips" {
    const a = std.testing.allocator;
    const shape = [_]usize{ 0, 100, 100 };
    const data: [0]u8 align(8) = .{};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .f32, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try f.get("w")).data.len);
}

test "empty tensor may follow non-empty tensor with the same start" {
    const a = std.testing.allocator;
    // Official sorts by the (start, end) tuple, so the empty span [0,0] sorts
    // before [0,4] even when listed after it in the header.
    const header = "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"z\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    const buf = try testBuffer(a, header, 4);
    defer a.free(buf);
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try f.get("z")).data.len);
    try std.testing.expectEqual(@as(usize, 4), (try f.get("a")).data.len);
}

test "serialize rejects invalid UTF-8 tensor names" {
    const a = std.testing.allocator;
    // Rust's String names are always valid UTF-8; emitting 0xFF would produce
    // a header both our reader and the official reader reject.
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "a\xffb", .dtype = .u8, .shape = &shape, .data = &data }};
    try std.testing.expectError(Error.InvalidTensorName, serializeTensors(&tensors, a));
    try std.testing.expectError(Error.InvalidTensorName, serializeTensorsWithMetadata(&tensors, null, a));
}

test "__metadata__ null is treated as absent" {
    const a = std.testing.allocator;
    // Official's Option<UniqueMap> deserializes null as None (Appendix A 03).
    var buf: [92]u8 align(8) = undefined;
    _ = try std.fmt.hexToBytes(&buf, "50000000000000007b225f5f6d657461646174615f5f223a6e756c6c2c2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d20202020202031323334");
    var f = try SafeTensorsFile.deserialize(&buf, a);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 0), f.metadata.count());
    try std.testing.expectEqual(@as(usize, 4), (try f.get("t")).data.len);
}

test "duplicate __metadata__ sections rejected even when null" {
    const a = std.testing.allocator;
    const header = "{\"__metadata__\":null,\"__metadata__\":null,\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const buf = try testBuffer(a, header, 1);
    defer a.free(buf);
    try std.testing.expectError(Error.InvalidMetadata, SafeTensorsFile.deserialize(buf, a));
}

test "non-object __metadata__ value reports InvalidMetadata" {
    const a = std.testing.allocator;
    const header = "{\"__metadata__\":5,\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const buf = try testBuffer(a, header, 1);
    defer a.free(buf);
    try std.testing.expectError(Error.InvalidMetadata, SafeTensorsFile.deserialize(buf, a));
}

test "buffer smaller than 8 bytes rejected" {
    const a = std.testing.allocator;
    const short = [_]u8{ 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expectError(Error.BufferTooSmall, SafeTensorsFile.deserialize(&.{}, a));
    try std.testing.expectError(Error.BufferTooSmall, SafeTensorsFile.deserialize(&short, a));
}

test "declared header beyond buffer rejected" {
    const a = std.testing.allocator;
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], 100, .little);
    @memset(buf[8..], 0);
    try std.testing.expectError(Error.BufferTooSmall, SafeTensorsFile.deserialize(&buf, a));
}

test "header over MAX_HEADER_SIZE rejected" {
    const a = std.testing.allocator;
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], MAX_HEADER_SIZE + 1, .little);
    @memset(buf[8..], 0);
    try std.testing.expectError(Error.HeaderOverflow, SafeTensorsFile.deserialize(&buf, a));
}

test "MAX_HEADER_SIZE boundary is inclusive" {
    const a = std.testing.allocator;
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], MAX_HEADER_SIZE, .little);
    @memset(buf[8..], 0);
    // N == MAX passes the size limit; the buffer is simply too short.
    try std.testing.expectError(Error.BufferTooSmall, SafeTensorsFile.deserialize(&buf, a));
}

test "scalar shape roundtrips" {
    const a = std.testing.allocator;
    const shape = [_]usize{};
    const data: [4]u8 align(8) = @bitCast(@as(f32, 1.5));
    const tensors = [_]Tensor{.{ .name = "s", .dtype = .f32, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    const v = try f.get("s");
    try std.testing.expectEqual(@as(usize, 0), v.info.shape.len);
    try std.testing.expectEqualSlices(u8, &data, v.data);
}

test "NUL-containing name roundtrips via \\u0000 escape" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "a\x00b", .dtype = .u8, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqualSlices(u8, &data, (try f.get("a\x00b")).data);

    // The same name written as a literal \u0000 escape in an external header.
    const header = "{\"a\\u0000b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const buf = try testBuffer(a, header, 1);
    defer a.free(buf);
    var g = try SafeTensorsFile.deserialize(buf, a);
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 1), (try g.get("a\x00b")).data.len);
}

test "large dim count roundtrips" {
    const a = std.testing.allocator;
    const shape: [1000]usize = @splat(1);
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    const v = try f.get("w");
    try std.testing.expectEqual(@as(usize, 1000), v.info.shape.len);
    try std.testing.expectEqualSlices(u8, &data, v.data);
}

test "same-size dtypes order by official discriminant, not name" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [8]u8 align(8) = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const tensors = [_]Tensor{
        .{ .name = "a", .dtype = .f64, .shape = &shape, .data = &data },
        .{ .name = "z", .dtype = .i64, .shape = &shape, .data = &data },
    };
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    if (build_options.enable_sort) {
        // Official sorts by dtype discriminant descending (I64 > F64), then
        // name ascending — not by size then name.
        try std.testing.expectEqualStrings("z", f.tensors[0].name);
        try std.testing.expectEqualStrings("a", f.tensors[1].name);
    } else {
        try std.testing.expectEqualStrings("a", f.tensors[0].name);
    }
}

test "serialize accepts unaligned data slices" {
    const a = std.testing.allocator;
    // The serializer only copies bytes; input data need not be 8-aligned.
    const backing: [4]u8 align(8) = .{ 0xaa, 1, 2, 3 };
    const shape = [_]usize{3};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .u8, .shape = &shape, .data = backing[1..4] }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    var f = try SafeTensorsFile.deserialize(bytes, a);
    defer f.deinit();
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3 }, (try f.get("w")).data);
}

/// Test-only: a slice with a huge runtime length whose pointer is never
/// dereferenced (validation must reject before any copy). The runtime `len`
/// keeps the result a fat `[]const u8`, avoiding a giant comptime array type
/// that breaks LLVM debug info.
fn oversizedSlice(len: usize) []const u8 {
    return @as([*]const u8, @ptrFromInt(1))[0..len];
}

test "serialize rejects total data length overflow" {
    const a = std.testing.allocator;
    // Two slices whose lengths sum past usize: the per-tensor fold is checked
    // but the running total must be too (on 32-bit targets two ~2 GiB slices
    // wrap). The fake pointers are never dereferenced: validation must fail
    // before any copy.
    const half = std.math.maxInt(usize) / 2 + 1;
    const fake = oversizedSlice(half);
    const shape = [_]usize{half};
    const tensors = [_]Tensor{
        .{ .name = "a", .dtype = .u8, .shape = &shape, .data = fake },
        .{ .name = "b", .dtype = .u8, .shape = &shape, .data = fake },
    };
    try std.testing.expectError(Error.TensorShapeOverflow, serializeTensors(&tensors, a));
}

test "serialize rejects file size overflow near maxInt" {
    const a = std.testing.allocator;
    // total_data_len itself fits usize, but 8 + padded header + total wraps.
    const len = std.math.maxInt(usize) - 100;
    const fake = oversizedSlice(len);
    const shape = [_]usize{len};
    const tensors = [_]Tensor{.{ .name = "a", .dtype = .u8, .shape = &shape, .data = fake }};
    try std.testing.expectError(Error.TensorShapeOverflow, serializeTensors(&tensors, a));
}

test "serialize writes compact shape like official" {
    const a = std.testing.allocator;
    // Official serde_json::to_string is compact: no space after the comma
    // between shape dims. Matching it makes load->resave byte-identical.
    const shape = [_]usize{ 2, 2 };
    const data: [16]u8 align(8) = @splat(0);
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .f32, .shape = &shape, .data = &data }};
    const bytes = try serializeTensors(&tensors, a);
    defer a.free(bytes);
    const expected = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    try std.testing.expectEqualSlices(u8, expected, bytes[8 .. 8 + expected.len]);
    const n: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    try std.testing.expectEqual((expected.len + 7) & ~@as(usize, 7), n);
}

test "load then resave of an official multi-dim file is byte-identical" {
    const a = std.testing.allocator;
    const header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    const buf = try testBuffer(a, header, 16);
    defer a.free(buf);
    const padded = (header.len + 7) & ~@as(usize, 7);
    @memset(buf[8 + padded ..], 0xab); // recognizable data pattern
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    const v = try f.get("w");
    const resaved = [_]Tensor{.{ .name = v.info.name, .dtype = v.info.dtype, .shape = v.info.shape, .data = v.data }};
    const out = try serializeTensors(&resaved, a);
    defer a.free(out);
    try std.testing.expectEqualSlices(u8, buf, out);
}

test "get returns empty tensor without alignment check" {
    const a = std.testing.allocator;
    // Unpadded N=57 places the (empty) F32 data at file offset 65, an odd
    // address. Official returns the empty slice without an alignment check;
    // no bytes are read, so get() must not reject it.
    const json = "{\"t\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    const n = 57;
    var backing: [8 + n]u8 align(8) = undefined;
    const buf = backing[0..];
    std.mem.writeInt(u64, buf[0..8], n, .little);
    @memcpy(buf[8 .. 8 + json.len], json);
    @memset(buf[8 + json.len .. 8 + n], ' ');
    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();
    const v = try f.get("t");
    try std.testing.expectEqual(@as(usize, 0), v.data.len);
}

test "serializeTensorsWithMetadata rejects invalid UTF-8 metadata strings" {
    const a = std.testing.allocator;
    const shape = [_]usize{1};
    const data: [1]u8 align(8) = .{7};
    const tensors = [_]Tensor{.{ .name = "w", .dtype = .u8, .shape = &shape, .data = &data }};

    var bad_key = Metadata.empty;
    try bad_key.put(a, "\xff", "v");
    defer bad_key.deinit(a);
    try std.testing.expectError(Error.InvalidMetadata, serializeTensorsWithMetadata(&tensors, bad_key, a));

    var bad_val = Metadata.empty;
    try bad_val.put(a, "k", "\xff");
    defer bad_val.deinit(a);
    try std.testing.expectError(Error.InvalidMetadata, serializeTensorsWithMetadata(&tensors, bad_val, a));
}
