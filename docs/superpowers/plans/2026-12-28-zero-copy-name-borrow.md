# 张量名零拷贝借用 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** deserialize 时无转义的张量名直接借用输入 buffer（零分配），含转义的名字仍解码分配，并同步所有权契约文档。

**Architecture:** 在 `src/root.zig` 新增 `unescapeOrBorrow`（无反斜杠 → 返回原切片；有反斜杠 → 走既有 `unescapeDupe`），仅替换 `parseHeader` 中张量名这一处调用。`TensorInfo.name` 类型不变（`[]const u8`）。契约统一为"所有名字视为借用 buffer"。收益用仓库既有交错 A/B 口径在 `~/workspace/scratch-opt` 验证。

**Tech Stack:** Zig 0.17（无第三方依赖）；`zig build test`；scratch 探针 `zig build-exe -O ReleaseFast -lc`。

**Spec:** `docs/superpowers/specs/2026-12-28-zero-copy-name-borrow-design.md`

## Global Constraints

- Zig ≥ 0.17.0；`zig build test` 与 `zig build -Denable_sort=false test` 都必须全绿。
- 不引入新依赖；`__metadata__` 键路径（`root.zig:548`）保持 `unescapeDupe` 不动。
- scratch 二进制必须在 `~/workspace/scratch-opt` 构建运行（临时目录下新二进制会被 SIGKILL，见 remaining-optimizations.md 环境注记）。
- A/B 口径：`c_allocator`、`deserialize + deinit` 全计入计时、预热、交错轮流、以 min/中位数为主。
- 提交信息沿用仓库 conventional commits 风格（`perf(deserialize):` / `docs:`）。
- 改动前代码基线 commit：`347d849`（spec 提交，代码同 `ad5b569`）。

## Review Focus

- 含转义名字（`\"`、`\uXXXX`、代理对）仍正确解码且为 arena 持有 —— 既有测试 `escaped tensor names are decoded on parse` + Task 1 新测试的"escaped 指针在 buffer 外"断言钉住。
- 同名不同写法（`"w"` 与 `"\u0077"`）的重复检测在混合借用/拷贝下仍拒绝 —— 既有测试 `duplicate tensor names are rejected` 覆盖，Task 1 全量跑验证。
- 错误路径不泄漏 / 不重复释放（借用的名字无需 free）—— 既有 `error paths free already-parsed tensors (no leaks)` 在 `testing.allocator` 泄漏检测下覆盖。
- `get()` 对借用名与转义名都 O(1) 命中 —— 既有转义测试逐个 `get()` + `name index resolves every tensor at large scale` 覆盖。
- pub API `parse_header` 单独使用时返回的 name 可能借用 `json` 参数 —— 无独立测试可测生命周期，由 Task 1 的 doc 注释明确契约（与 `deserialize` 一致）。

---

### Task 1: 核心借用改动（TDD）

**Files:**
- Modify: `src/root.zig`（调用点 :531；新函数放在 `unescapeDupe` :704 附近；doc 注释 :291-296、:410-412、:444、:516、:683-684；新测试放在 `escaped tensor names are decoded on parse` :1584 附近）

**Interfaces:**
- Consumes: 既有 `fn unescapeDupe(allocator: std.mem.Allocator, raw: []const u8) ![]u8`、`fn testBuffer(allocator, header: []const u8, data_len: usize) ![]align(8) u8`
- Produces: `fn unescapeOrBorrow(allocator: std.mem.Allocator, raw: []const u8) ![]const u8`（私有）；`TensorInfo.name` 语义变为"可能借用输入 buffer"。Task 2/3 依赖本任务 commit hash。

- [ ] **Step 1: 写失败测试**

在 `src/root.zig` 转义测试附近新增（注意 Zig 字面量里 `\\n` 是 JSON 文本中的 `\n` 转义）：

```zig
test "deserialize borrows escape-free names from the input buffer" {
    const a = std.testing.allocator;
    const header = "{\"weights\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"a\\nb\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[3,5]}}";
    const buf = try testBuffer(a, header, 5);
    defer a.free(buf);

    var f = try SafeTensorsFile.deserialize(buf, a);
    defer f.deinit();

    // 按 offset 排序后 weights 在前。无转义名必须指向输入 buffer 内部。
    const plain = f.tensors[0].name;
    try std.testing.expectEqualStrings("weights", plain);
    const buf_start = @intFromPtr(buf.ptr);
    const plain_addr = @intFromPtr(plain.ptr);
    try std.testing.expect(plain_addr >= buf_start and plain_addr + plain.len <= buf_start + buf.len);

    // 含转义名仍解码为 arena 持有的拷贝，指针在 buffer 之外。
    const escaped = f.tensors[1].name;
    try std.testing.expectEqualStrings("a\nb", escaped);
    const esc_addr = @intFromPtr(escaped.ptr);
    try std.testing.expect(esc_addr < buf_start or esc_addr >= buf_start + buf.len);
}
```

- [ ] **Step 2: 运行确认失败**

Run: `zig build test -- --test-filter "borrows escape-free"`
Expected: FAIL —— 当前名字被 dupe，`plain_addr` 落在 buffer 范围外。
（若该 build 配置不转发 `--` 后的参数，直接跑 `zig build test`，确认失败的是新测试的 buffer 范围断言。）

- [ ] **Step 3: 实现 `unescapeOrBorrow` 并替换调用点**

在 `unescapeDupe` 旁新增：

```zig
/// Like `unescapeDupe`, but borrows `raw` directly when it contains no
/// backslash (zero allocation). The returned slice may point into the
/// caller's header buffer and is only valid while that buffer lives.
fn unescapeOrBorrow(allocator: std.mem.Allocator, raw: []const u8) ![]const u8 {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return raw;
    return unescapeDupe(allocator, raw);
}
```

`parseHeader` 中 :531 改为：

```zig
const tensor_name = try unescapeOrBorrow(allocator, scanner.tokenString());
```

:548 的 `__metadata__` 键**保持** `unescapeDupe` 不动。

同步 doc 注释（措辞可微调，语义必须到位）：
- `TensorInfo.name`：加字段注释——无转义名借用输入 buffer，转义名 arena 持有；调用方应一律视为借用，buffer 释放后失效。
- `SafeTensorsFile` 结构体注释（:410-412）：把 "All parsed metadata (names, …) is owned by arena" 改为 shapes/tensor list/index 由 arena 持有、无转义名字借用 `raw_data`。
- `deserialize` 注释：补一句名字借用语义（与 `raw_data` 同生命周期要求）。
- `parseHeader` / `parse_header` 注释：返回的 `TensorInfo.name` 可能借用 `json` 参数，`json` 必须活过返回值的使用期。

- [ ] **Step 4: 全量测试两个分支**

Run: `zig build test && zig build -Denable_sort=false test`
Expected: 全部 PASS（原 40 个 + 新增 1 个；`counter.count <= 6` 只会更松）。

- [ ] **Step 5: Commit**

```bash
git add src/root.zig
git commit -m "perf(deserialize): borrow escape-free tensor names from the input buffer"
```

记下 commit hash（Task 3 要用）。

---

### Task 2: 交错 A/B 验证收益

**Files:**
- Create（仓库外，不提交）: `~/workspace/scratch-opt/stz_namebase.zig`、`~/workspace/scratch-opt/stz_namecur.zig`、`~/workspace/scratch-opt/ab_names.zig`、`~/workspace/scratch-opt/name_borrow_results.txt`

**Interfaces:**
- Consumes: Task 1 后的 `src/root.zig`；基线 `git show 347d849:src/root.zig`；既有 `~/workspace/scratch-opt/ab.zig`（交错 A/B 模板）
- Produces: `name_borrow_results.txt`（3 轮 min/median/saved% 输出），Task 3 引用其中的数字。

- [ ] **Step 1: 准备两个变体源码**

```bash
cd ~/workspace/scratch-opt
git -C ~/workspace/safetensors-zg show 347d849:src/root.zig > stz_namebase.zig
cp ~/workspace/safetensors-zg/src/root.zig stz_namecur.zig
```

两个文件都把第 3 行 `const build_options = @import("build_options");` 替换为
`const build_options = struct { pub const enable_sort = true; };`（与既有 `stz_cur.zig` 同款）。

- [ ] **Step 2: 写 A/B 驱动**

复制 `ab.zig` 为 `ab_names.zig`，仅改两处 import 与输出标签：

```zig
const cur = @import("stz_namebase.zig");   // 基线（dupe）
const real = @import("stz_namecur.zig");   // 借用
```

其余逻辑不动（makeBuffer 用 `model.layers.{d}.self_attn.q_proj.weight` 长名、16B F32；N=1000/10000；预热 8 轮；400/120 次交错；min/median/saved%）。输出标签 `cur`/`real` 在结果文件里注明对应 base/borrow。

- [ ] **Step 3: 编译并交错跑 3 轮**

```bash
cd ~/workspace/scratch-opt
zig build-exe ab_names.zig -O ReleaseFast -lc
for i in 1 2 3; do ./ab_names; done | tee name_borrow_results.txt
```

Expected: 10000 张量 saved(min) 稳定为正（探针预期 ~8–12%）；1000 张量 ~0–8%（贴噪声地板，以 min 为准）。若 10000 张量三轮 min 收益均 ≤0，停下排查（确认变体源码替换正确、二进制是新构建），不得直接宣称收益。

- [ ] **Step 4: 记录结果**

确认 `name_borrow_results.txt` 含 3 轮完整输出。本任务无仓库提交。

---

### Task 3: 所有权契约文档同步 + 落地标记

**Files:**
- Modify: `README.md`（Ownership and alignment 一节 :48-53）
- Modify: `docs/parsing-flow.md`（:7-11 差异列表、:73 步骤 5、:87 tokenString 表行、:104-107 所有权约定、:139 流程图）
- Modify: `docs/remaining-optimizations.md`（§4.2 :56-62、§6 :82）
- Modify: `docs/optimizations.md`（附「P1 与规范补齐的详细测试 / 基准记录」§1 的 per-commit 测试表）

**Interfaces:**
- Consumes: Task 1 commit hash；Task 2 `name_borrow_results.txt` 的 min/median 数字
- Produces: 无代码接口；文档契约与代码一致。

- [ ] **Step 1: README 所有权节**

在 "Ownership and alignment" 的 deserialize bullet（:52）补充：无转义张量名直接借用输入 buffer（转义名解码后由 arena 持有）；调用方无法区分两者，应一律视为借用——与 `TensorView.data` 一样，buffer 释放后名字失效。

- [ ] **Step 2: parsing-flow.md 同步**

- :73 步骤 5 的 `name` 描述：`unescapeDupe 复制并解码` → `unescapeOrBorrow：无转义直接借用 header 切片，有转义才解码分配`。
- :87 `tokenString()` 表行末句同步。
- :104-107 所有权约定：`name` 从"由 SafeTensorsFile 持有"改为"无转义名借用 buffer、转义名 arena 持有，一律视为借用"；`shape` 仍 arena 持有。
- :139 流程图 `name dupe` 字样改为 `name 借用/解码`。
- :7-11 头部差异列表追加一条：名字零拷贝借用已落地（附 Task 1 commit hash）。

- [ ] **Step 3: remaining-optimizations.md 落地标记**

- §4.2 标题改为「名字零拷贝（borrow）—— ✅ 已落地（契约变更已批准）」，正文保留收益分析，追加：落地 commit hash、本机 3 轮交错 A/B 实测表（从 `name_borrow_results.txt` 摘录 min/median/saved%）、契约变更说明（所有名字视为借用 buffer，README 已同步）、新增测试名。
- §6 结论中「§4.2 看对所有权语义的取舍」改为已落地一句（附实测区间）。

- [ ] **Step 4: optimizations.md 测试表加行**

在 per-commit 测试表（`| 提交 | 新增测试 / 断言 |`）追加一行：Task 1 hash + `deserialize borrows escape-free names from the input buffer` 的断言摘要（无转义名指针落在 buffer 内、转义名解码且在 buffer 外）。

- [ ] **Step 5: 验证文档与代码一致 + Commit**

Run: `zig build test && zig build -Denable_sort=false test`（确认工作区仍全绿）
人工核对：README / parsing-flow / 代码注释三处契约措辞一致（"一律视为借用"）。

```bash
git add README.md docs/parsing-flow.md docs/remaining-optimizations.md docs/optimizations.md
git commit -m "docs: land zero-copy name borrow with A/B numbers and ownership contract"
```