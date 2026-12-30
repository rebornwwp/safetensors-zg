# Review Fixes (C1 + I1–I6 + M1–M9) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Fix all issues from the 2026-12-30 full-codebase review so the library matches official safetensors read/write behavior on every probed case.

**Architecture:** All library code lives in `src/root.zig` (inline tests). Fixes are small, independent, each with a regression test, one commit per task (repo's existing hardening workflow). Parity target: official dev `8265111` strictness (the repo's deliberate direction since `90d0a3c`), with 0.8.0 interop for well-formed files.

**Tech Stack:** Zig 0.17.0, `zig build test` (+ `-Denable_sort=false`), no deps.

**Spec:** the review report in session `ses_d3ace1914ffeU6FCfh22y9EPGE` (summarized per task below); `docs/rust-feature-parity.md` §3/§6/Appendix A is the measured reference.

## Global Constraints

- Zig ≥ 0.17.0; both `zig build test` and `zig build test -Denable_sort=false` must pass after every task.
- Serialize stays a single output allocation (stack buffers ≤ 64 tensors); deserialize stays zero-copy with the documented borrow contract.
- `MAX_HEADER_SIZE = 100_000_000` unchanged.
- One commit per task, English commit messages matching repo style (`fix(parse):`, `feat(serialize):`, …).
- TDD: write the failing test first, watch it fail, then fix. Task 7 pins already-correct behavior (regression tests may pass immediately — if one fails, fix the bug it found).

## Review Focus

1. Unpadded `N` + hostile coverage (accept-and-misread, probe P4) → Task 1 test.
2. Zero-dim shape with huge non-zero dims on **serialize** (roundtrip break) → Task 2 test.
3. Empty tensor sharing `start=0` with a non-empty tensor listed first → Task 3 test.
4. Non-UTF-8 tensor name on serialize (emits unreadable file) → Task 4 test.
5. Header-size limits: `MAX_HEADER_SIZE` boundary inclusivity, truncated buffers → Task 7 tests.

## Decisions locked

- **I1:** unify on dev `8265111` semantics (bound non-zero dims from `dtype.size()` even with a zero dim) on BOTH paths via one shared helper. 0.8.0 accepts some files we reject (stricter, documented).
- **I4:** allow empty tensor name `""` (official permits both sides; fixes load→re-save).
- **I5:** `__metadata__: null` = absent; malformed metadata section → `InvalidMetadata` (not `InvalidHeader`).
- **M5:** adopt official discriminant-descending tensor order via a 15-bucket counting partition (same O(n) technique, byte layout now identical to official).
- **M8:** relax `Tensor.data` to `[]const u8` (serializer only `@memcpy`s; widening is source-compatible).
- **M9:** remove the public `parse_header` alias (and `parseHeader` if then unused) — private contract, drops `__metadata__`, documented as not-for-public-use.
- **M2:** support 32-bit targets by casting header math to `usize` after the `MAX_HEADER_SIZE` bound (100 MB < 2^32).

---

### Task 1: C1 — raw-N data placement (Critical)

**Files:** Modify `src/root.zig`: `deserialize` (:569-634), `testBuffer` (:1320-1328), test "deserialize accepts unaligned buffer for u8 tensors" (:1748-1765), test "deserialize" (:2136-2177). New tests appended near the data-section validation tests.

**Interfaces:** `SafeTensorsFile.header_size` now stores the **raw** `N` from the prefix (was padded). `get()` formula `8 + header_size` unchanged. `testBuffer(allocator, header, data_len)` signature unchanged; it now writes `padded` into `N` (spec-legal official-style file).

- [x] **Step 1: Write failing tests** (hex samples from `docs/rust-feature-parity.md` Appendix A; decode with `std.fmt.hexToBytes` into an `align(8)` stack backing):
  - `"deserialize accepts unpadded N (Appendix A 01)"`: sample `01_N54_unpadded` (66 bytes). Use `buf = backing[2..68]` so the F32 data address is 4-aligned. Expect deserialize OK, `get("t").data == 0000803f`.
  - `"deserialize rejects data placed at padded position when N is unpadded (Appendix A 02)"`: sample `02_N54_data_at_56` (68 bytes) → `Error.IncompleteBuffer`.
  - `"deserialize rejects coverage mismatch for unpadded N (probe P4)"`: build manually: header = `{"t":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}` + 3 spaces (57 bytes), N=57, then 10 data bytes `00..09` at `8+57`. Expect `Error.IncompleteBuffer` (span 3 ≠ section 10).
  - `"unpadded N with empty data section is consistent end-to-end (probe P8)"`: same 57-byte header but tensor `shape:[0]`, `data_offsets:[0,0]`, N=57, buffer ends at `8+57`. Expect deserialize OK **and** `get("t").data.len == 0`.
- [x] **Step 2:** `zig build test` → new tests FAIL (01: IncompleteBuffer; 02: succeeds; P4: succeeds; P8: get fails).
- [x] **Step 3: Implement.** In `deserialize`: delete `padded_header_size`; `data_section_len = data.len - header_end` (plain `-`, `header_end ≤ data.len` already checked at :574); store raw `header_size` in the returned struct; update the :576 comment. Fix fixtures: `testBuffer` writes `padded` into N (:1323); unaligned-u8 test writes `padded` (:1757); "deserialize" test writes `padded_header_size` (:2160).
- [x] **Step 4:** `zig build test` and `zig build test -Denable_sort=false` → all PASS.
- [x] **Step 5: Commit** `fix(deserialize): locate data at raw 8+N like official, drop reader-side re-padding`

### Task 2: I1 — one shape-fold semantics on both paths

**Files:** Modify `src/root.zig`: serialize validation loop (:290-299), deserialize validation loop (:604-617). New helper + tests.

**Interfaces:** `fn expectedByteLen(dtype: Dtype, shape: []const usize) !usize` — starts `n = dtype.size()`, `std.math.mul` over every non-zero dim (overflow → `Error.TensorShapeOverflow`), returns 0 if any dim is zero. Used by both paths.

- [x] **Step 1: Failing tests:**
  - `"serialize rejects overflowing non-zero dims even with a zero dim"`: F32 `shape=[0, 4611686018427387904]` (2^62), empty data → `Error.TensorShapeOverflow` (currently succeeds).
  - `"zero-dim tensor roundtrips"`: F32 `shape=[0,100,100]`, empty data → serialize OK, deserialize OK, `get` returns 0 bytes.
- [x] **Step 2:** run → first test FAILS.
- [x] **Step 3:** add `expectedByteLen`, replace both inline folds with it.
- [x] **Step 4:** both test configs PASS.
- [x] **Step 5: Commit** `fix(serialize): bound non-zero shape dims like deserialize so output roundtrips`

### Task 3: I2 — offset sort tie-breaks on end

**Files:** Modify `src/root.zig:149-151` (`tensorInfoLess`). New test.

- [x] **Step 1: Failing test** `"empty tensor may follow non-empty tensor with the same start"`: header `{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"z":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}`, data_len 4 → deserialize OK, `get("z").data.len == 0`, `get("a").data.len == 4`. (Currently `NonSequentialOffsets`.)
- [x] **Step 2:** run → FAILS.
- [x] **Step 3:** compare `start`, then `end` (official sorts by the `(start, end)` tuple). The `isSorted` fast path uses the same comparator, no other change.
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `fix(parse): sort offsets by (start,end) so empty tensors at shared starts validate`

### Task 4: I3 — serialize validates tensor-name UTF-8

**Files:** Modify `src/root.zig` serialize pre-validation loop (:290-299). New test.

- [x] **Step 1: Failing test** `"serialize rejects invalid UTF-8 tensor names"`: name `"a\xffb"`, U8 shape [1] → `Error.InvalidTensorName` (currently succeeds and emits a file both readers reject).
- [x] **Step 2:** run → FAILS.
- [x] **Step 3:** in the per-tensor validation loop: `if (!std.unicode.utf8ValidateSlice(tensor.name)) return Error.InvalidTensorName;` (same rationale as the metadata check at :277-287).
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `fix(serialize): reject non-UTF-8 tensor names like metadata strings`

### Task 5: I4 — allow empty tensor name

**Files:** Modify `src/root.zig:216` (drop `tensor.name.len == 0 or`). Replace test "serialize rejects empty tensor name" (:2127-2134).

- [x] **Step 1: Failing test** `"empty tensor name roundtrips like official"`: name `""`, U8 shape [3], data {1,2,3} → serialize OK, deserialize OK, `get("").data` equals input. (Currently `InvalidTensorName`.)
- [x] **Step 2:** run → FAILS.
- [x] **Step 3:** remove the empty-name rejection; keep the `"__metadata__"` reserved-name rejection.
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `fix(serialize): allow empty tensor names for official load-then-resave parity`

### Task 6: I5 — accept `__metadata__: null`, InvalidMetadata granularity

**Files:** Modify `src/root.zig` metadata branch (:674-702). New tests.

- [x] **Step 1: Failing tests:**
  - `"__metadata__ null is treated as absent"`: Appendix A sample `03_metadata_null` → deserialize OK, `metadata.count() == 0`, tensor readable.
  - `"duplicate __metadata__ sections rejected even when null"`: `{"__metadata__":null,"__metadata__":null,...}` → `Error.InvalidMetadata`.
  - `"non-object __metadata__ value reports InvalidMetadata"`: `"__metadata__":5` → `Error.InvalidMetadata` (currently `InvalidHeader`).
- [x] **Step 2:** run → FAIL.
- [x] **Step 3:** after `seen_metadata = true`, `peek()`; if `.Null` consume it and skip map parsing; else `nextToken() != .ObjectBegin → Error.InvalidMetadata`, then existing map loop. Outer comma/brace flow unchanged.
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `fix(parse): accept __metadata__ null as absent and report InvalidMetadata for bad sections`

### Task 7: I6 — boundary and edge regression tests (tests only)

**Files:** Modify `src/root.zig` (append tests). No production change expected; if a test fails, fix the bug it exposes in this task.

- [x] **Step 1: Add tests:**
  - `"buffer smaller than 8 bytes rejected"`: `Error.BufferTooSmall` for len 0 and 7.
  - `"declared header beyond buffer rejected"`: N=100, buffer 16 bytes → `Error.BufferTooSmall`.
  - `"header over MAX_HEADER_SIZE rejected"`: N = `MAX_HEADER_SIZE + 1` in a 16-byte buffer → `Error.HeaderOverflow`.
  - `"MAX_HEADER_SIZE boundary is inclusive"`: N = `MAX_HEADER_SIZE`, 16-byte buffer → `Error.BufferTooSmall` (not HeaderOverflow).
  - `"scalar shape roundtrips"`: F32 `shape=[]`, 4-byte data → serialize/deserialize/get OK.
  - `"NUL-containing name roundtrips via \\u0000 escape"`: name `"a\x00b"` serialize → deserialize → `get("a\x00b")` OK; also header with literal `"a\\u0000b"` key → `get("a\x00b")` OK.
  - `"large dim count roundtrips"`: U8 shape = 1000 × `1`, 1-byte data → OK.
- [x] **Step 2:** both configs PASS (these pin existing behavior).
- [x] **Step 3: Commit** `test: pin header-size boundaries, scalar shapes, NUL names, large dim counts`

### Task 8: M1 + M3 — errdefer defense + dead error tags

**Files:** Modify `src/root.zig:363` (add `errdefer allocator.free(out_buffer);` after the output allocation) and `Error` set (:5-28): remove `InvalidHeaderSize`, `InvalidHeaderLength`, `InvalidHeaderStart`, `InvalidHeaderEnd`, `InvalidDtype`, `InvalidTensorShape`, `AlignmentMismatch`, `MetadataOverflow` (grep-verified never returned).

- [x] **Step 1:** make both changes (cleanup; no observable behavior change — unreachable error path + dead tags).
- [x] **Step 2:** both configs PASS.
- [x] **Step 3: Commit** `refactor: guard serialize output allocation and drop unused error tags`

### Task 9: M2 — 32-bit targets compile

**Files:** Modify `src/root.zig`: `deserialize` header read (:571-573) and every `u64`↔`usize` site in tests (:1323, :1644, :1666, :1757, :2160, :2327) and serialize prefix write (:368).

- [x] **Step 1:** `zig build -Dtarget=x86-linux` → FAILS at :585 (already reproduced).
- [x] **Step 2:** in `deserialize`: read `u64`, check `> MAX_HEADER_SIZE`, then `const header_size: usize = @intCast(raw);` (safe: 100 MB < 2^32). Writes: `@as(u64, padded_len)` / `@as(u64, header.len)` etc.; reads used as slice bounds: `@intCast` (bounded by buffer length). Iterate until clean.
- [x] **Step 3:** `zig build -Dtarget=x86-linux` PASSES; 32-bit test compile: `zig test --dep build_options -Mroot=src/root.zig -Mbuild_options=<temp opts.zig with pub const enable_sort = true;> -target x86-linux -fno-emit-bin` PASSES; native `zig build test` both configs PASS.
- [x] **Step 4: Commit** `fix: make header size math 32-bit-target safe`

### Task 10: M5 — official dtype-discriminant ordering

**Files:** Modify `src/root.zig` counting partition (:327-351): bucket by `@intFromEnum(dtype)` (15 buckets, descending) instead of `@ctz(size)` (4 buckets). Update comments. Remove `tensorLess`/`tensorIndexLess` if grep confirms unused. New test.

- [x] **Step 1: Failing test** `"same-size dtypes order by official discriminant, not name"`: I64 `"z"` + F64 `"a"` (8 bytes each) → with `enable_sort`, `f.tensors[0].name == "z"` (official: I64 discriminant > F64). Currently `"a"` first → FAILS. Guard with `if (build_options.enable_sort)`.
- [x] **Step 2:** run → FAILS.
- [x] **Step 3:** `counts: [n_dtypes]usize` where `n_dtypes = @typeInfo(Dtype).@"enum".fields.len`; bucket `@intFromEnum`; accumulate offsets from highest bucket down; stable fill iterating `name_order`. Our enum declaration order mirrors official for the 15 supported dtypes (verified by probe Q1: I64 > F64).
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `feat(serialize): order tensors by official dtype discriminant for byte-identical layout`

### Task 11: M8 + M9 — API surface

**Files:** Modify `src/root.zig:137` (`Tensor.data: []const u8`), remove `parse_header` alias (:858-860) and `parseHeader` (:851-856) if unused elsewhere. Update README `Tensor.data` mentions. New test.

- [x] **Step 1: Failing test** `"serialize accepts unaligned data slices"`: `backing: [4]u8 align(8)`, pass `backing[1..4]` as `Tensor.data` → serialize/deserialize/get OK. Currently a compile error (RED).
- [x] **Step 2:** run → compile FAILS.
- [x] **Step 3:** relax the field type; remove the alias + private `parseHeader` (grep first); existing `@alignCast` call sites in tests still compile (downcast is a no-op). Update README quick-start comment and ownership bullet.
- [x] **Step 4:** both configs PASS.
- [x] **Step 5: Commit** `feat(api): accept unaligned Tensor.data and remove private-contract parse_header alias`

### Task 12: M4 + M7 + M6 — wording, justfile, docs, final verification

**Files:** Modify `build.zig:11-15` (option description: "official-style **tensor** ordering (dtype descending, then name)"), `README.md` (:44 comment; interop claim: strictness tracks dev `8265111`, 0.8.0 interop holds for well-formed files; empty names allowed; `__metadata__: null` accepted), `justfile` (`default: test`, recipe `test: zig build test`), `docs/rust-feature-parity.md` (new landing-status block for this round; §3.1 #1/#2/#3/#5 marked resolved; §6 priority-3 landed; §1.1 ordering row now exact; Appendix A expectations updated: 01 OK / 02 ERR / 03 OK / 15 OK).

- [x] **Step 1:** make the wording/doc edits.
- [x] **Step 2: Final verification:** `zig build test` + `zig build test -Denable_sort=false` + `zig build -Dtarget=x86-linux` + `zig build -Doptimize=ReleaseFast` all pass; run `./zig-out/bin/benchmark_stz` once as a smoke test.
- [x] **Step 3: Commit** `docs: record review-fix round, correct enable_sort wording and parity claims`
