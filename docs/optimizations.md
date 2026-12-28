# 优化与改进清单

> 基于当前代码（commit `2537a1a`，最低 Zig 0.17.0）对 `src/root.zig`、`src/benchmark.zig`、`build.zig` 的审查结果。
> 标注「已验证」的条目均通过实际编译/运行实验确认（见文末验证记录）。
>
> 性能基线（Zig 0.17.1，`-Doptimize=ReleaseFast`，10MB，修改前 `2537a1a` 同机 5 次中位数）：
> 序列化 min ≈ 119.3 µs / avg ≈ 135.4 µs，反序列化 min ≈ 0.55 µs / avg ≈ 0.57 µs。
> 当前 HEAD（`35fd55e`，含 bump arena、名字索引与 N 含 padding 修复）：序列化 min ≈ 121.7–131.7 µs（中位数 122.5）/ avg ≈ 132–146 µs，反序列化 min ≈ 0.591–0.601 µs / avg ≈ 0.65–0.67 µs。
> 完整 A/B 与逐项测试细节见文末「附：P1 与规范补齐的详细测试 / 基准记录」。

## 1. 正确性与规范兼容（P0）

### 1.1 头部长度固定使用 little-endian【已修复】
- 位置：`src/root.zig:3, 201, 282, 719`（修复前行号）
- 问题：safetensors 规范规定开头 8 字节是 little-endian `u64`，原先使用 `native_endian`（`@import("builtin").target.cpu.arch.endian()`）。x86_64/arm64 上恰好正确，但大端平台上写出的文件无法被其他实现读取，读标准文件也会把长度读错。多字节 dtype（`F32`/`F64` 等）的数据同样按本机字节序解释，存在同类问题。
- 修复：三处 `writePackedInt`/`readPackedInt` 已固定为 `.little`，移除 `native_endian` 常量；新增测试 `header size is little-endian per spec` 断言头部前 8 字节为小端编码（已验证改回 `.big` 时该测试失败）。
- 遗留：大端平台读取多字节张量数据仍需字节序转换（数据区目前按本机序解释），属后续工作。

### 1.2 `JsonScanner.peek()` 非法输入直接 `@panic`【已修复 `7b4ac80`】
- 位置：`src/root.zig:486-507`
- 问题：遇到非法字符或非法 `true`/`false`/`null` 字面量时直接 `@panic("InvalidHeader")`，而 `nextToken()` 返回 `Error.InvalidHeader`。损坏的文件头会导致进程崩溃而非可恢复错误。
- 修复：`peek()` 改为 `!TokenType`，非法字符/字面量返回 `Error.InvalidHeader`，12 处调用点传播错误；另拒绝头部闭括号后的尾部垃圾（与 serde_json 一致）。测试覆盖非法字符、非法字面量、截断输入、尾部垃圾。

### 1.3 字符串转义处理不完整【已修复 `2f35e3d`】
- 位置：`src/root.zig:547-558`（扫描结束引号）、`617-622`（`tokenString`）、`169-172`（序列化写 name）
- 问题：
  - `self.input[self.pos - 1] != '\\'` 只检查前一个字符，`"a\\"`（偶数个反斜杠 + 结束引号）会误判为转义并一直扫到结尾。**实验确认**：名字为 `a\`（JSON 写作 `"a\\"`）的合法文件返回 `InvalidHeader`。应统计连续反斜杠个数的奇偶。
  - `tokenString()` 只去掉两端引号，不解码 `\"`、`\n`、`\uXXXX` 等转义。
  - `serializeTensors` 直接把 `tensor.name` 写进 JSON，名字含 `"` 或 `\` 会生成非法 JSON。
- 修复：扫描器按连续反斜杠奇偶判断结束引号；新增 `unescapeDupe`（支持全部 JSON 转义 + \uXXXX 代理对，无反斜杠时走快速 dupe 路径）用于张量名；序列化侧对名字做完整 JSON 转义。测试覆盖特殊字符往返、转义名解析、非法转义拒绝。

### 1.4 错误路径内存泄漏【已修复 `2899db6`】
- 位置：`src/root.zig:305-307, 387, 424-432`
- 问题：`parseHeader` 中的 `defer tensors.deinit(allocator)` 只释放 `ArrayList` 的 backing buffer，不释放已 append 的 `TensorInfo.name` 和 `shape`。中途返回错误时这些分配全部泄漏。**实验确认**：第一个张量合法、第二个 dtype 非法时，`std.testing.allocator` 报 `1 tests leaked memory`。
- 修复：函数级 errdefer 逐项 deinit 已解析张量；迭代级 errdefer 释放尚未移交所有权的 shape；块级 errdefer 覆盖 name dupe。testing.allocator 泄漏回归测试覆盖三种错误路径。

### 1.5 缺少数值语义校验【已修复 `22491ad`】
- 位置：`src/root.zig:129-217, 259-277, 417-421`
- 问题：
  - `parseHeader` 只检查四个字段是否齐全，未校验 `start_offset <= end_offset`；`get()` 中 `self.raw_data[start..end]` 在 `start > end` 时直接 panic。**实验确认**：`data_offsets:[16,0]` 触发 `panic: start index ... is larger than end index ...`。
  - `serializeTensors` 未校验 `tensor.data.len == ∏shape × dtype.size()`、未校验 `json_len <= MAX_HEADER_SIZE`，也未校验每个张量起始地址 8 字节对齐。
- 修复：parseHeader 拒绝 start > end（InvalidOffset）；serializeTensors 前置校验 data.len == ∏shape×dtype.size()（TensorInvalidInfo）、checked 乘积（TensorShapeOverflow）、json_len <= MAX_HEADER_SIZE（HeaderOverflow）。

### 1.6 库代码中残留调试输出【已修复 `1cefe68`】
- 位置：`src/root.zig:405, 419`
- 问题：解析到未知属性或字段缺失时直接 `std.debug.print` 到 stderr。**实验确认**：含未知属性的合法文件解析时打印 `Unexpected property: ...`。库函数不应有这种副作用。
- 修复：删除两处 std.debug.print；未知属性静默跳过、缺字段返回 InvalidHeader，均有测试。

### 1.7 `get()` 对齐规则比规范更严，导致常见 roundtrip 失败【已修复】
- 位置：`src/root.zig:266-268`（修复前行号）
- 问题：`get()` 对**所有 dtype** 都要求数据起始地址 8 字节对齐（`data_start_addr % 8 != 0`）。而 safetensors 规范（及官方实现）只要求按 **dtype 自身大小**对齐（f32 → 4 字节）。序列化侧按 dtype 大小降序排布、张量间不填充，因此奇数长度的 f32 张量之后的张量会落在 offset ≡ 4 (mod 8) 处——完全合法，但本库读不回来。
- **实验确认**：两个 1 元素 f32 张量（各 4 字节）serialize → deserialize → `get("b")` 返回 `UnalignedTensor`，**库自身的 roundtrip 都会失败**；同理，官方实现生成的含奇数长度 f32 张量的标准文件也无法读取。真实模型中奇数长度的 bias/向量很常见，影响面大。
- 规范依据：官方测试断言 `data().as_ptr() % dtype().bitsize().div_ceil(8) == 0`（`safetensors/src/tensor.rs:1168, 1297-1300`，commit `8265111`）。
- 修复：`get()` 改为 `% info.dtype.size()`；`TensorView.data` 与 `SafeTensorsFile.raw_data` 放宽为 `[]const u8`（去掉 `@alignCast`）；移除 `deserialize` 对整个缓冲区的 8 字节对齐强制检查。新增 3 个回归测试：奇数长度 f32 roundtrip、真正未按 dtype 对齐的 offset 仍拒绝（F32 offset 1）、未对齐 buffer 上的 u8 张量可正常读取。

### 1.8 缺少张量数据校验，错误类型大量闲置【已修复 `7814a25`】
- 位置：`src/root.zig:6-25, 170, 305-450`
- 问题：
  - **shape 与数据长度不匹配被接受**：`shape:[100,100]`（应为 40000 字节）配 `data_offsets:[0,16]` 解析成功。官方实现会校验 `∏shape × dtype.size() == end - start`。
  - **重叠 offset 被接受**：两个张量都声明 `[0,16]` 解析成功，官方实现拒绝重叠/非法 offset。
  - `Error` 枚举中 10 个变体从未使用（`InvalidHeaderSize`、`InvalidHeaderLength`、`InvalidHeaderStart`、`InvalidHeaderEnd`、`InvalidDtype`、`InvalidOffset`、`NonSequentialOffsets`、`AlignmentMismatch`、`TensorShapeOverflow`、`MetadataOverflow`），说明校验逻辑是规划了但未实现。
  - 空张量名返回 `Error.InvalidTensorShape`（`:170`），错误语义不对，应有 `InvalidTensorName` 之类的变体。
- 修复：对照官方 Metadata::validate + read_metadata 补齐——span 必须等于 ∏shape×dtype.size()（含零维处理与溢出检查）；按 offset 排序后必须连续无重叠（NonSequentialOffsets）；数据段必须恰好覆盖（IncompleteBuffer）；接受任意顺序的头部（parseHeader 现在总是排序，enable_sort 只影响序列化侧）；空名改报 InvalidTensorName。测试覆盖 size 不匹配/重叠/间隙/多余或缺失数据/溢出/零维/乱序/空名。
- 遗留已补：重复张量名（含转义写法）现由 `0e462d4` 用 `StringArrayHashMapUnmanaged` 拒绝，见 1.9。

### 1.9 对照 HF docs / 官方 Format 规范逐条核对【已补齐 `0e462d4`】
参考 `https://huggingface.co/docs/safetensors/index` 及官方 `README.md`「Format」、`safetensors/src/tensor.rs`（本地 `/home/reborn/workspace/safetensors`）。

| 规范条款 | 状态 | 说明 |
|---|---|---|
| 开头 8B 为 little-endian u64 头长 | ✅ 1.1 | `MAX_HEADER_SIZE = 100_000_000` 校验同官方 |
| 头以 `{` 开始，可尾部空格填充 | ✅ | `expectToken(.ObjectBegin)` + `skipWhitespace`，序列化填充到 8 字节对齐 |
| `data_offsets` 相对数据区，BEGIN/END 为半开区间 | ✅ 1.8 | span 必须等于 `∏shape × dtype.size()`，连续无洞、恰好覆盖数据区 |
| `__metadata__` 为 string→string 自由 map | ✅ `0e462d4` | 原先 `skipValue()` 放行任意 JSON（数字/布尔/null/数组/嵌套对象），现严格只接受字符串值；键也必须唯一；重复 `__metadata__` 键拒绝；转义键按解码后比较 |
| 重复键不允许（官方 `UniqueMap`） | ✅ `0e462d4` | 建索引时 `getOrPut` 发现重复即报 `Error.DuplicateTensorName`；元数据内重复报 `Error.InvalidMetadata` |
| 0 维张量 / 含 0 维的张量 | ✅ 1.8 | `shape:[]`、含 0 维度均为 0 字节，测试覆盖 |
| 按 dtype 自身大小对齐 | ✅ 1.7 | `data_start_addr % dtype.size()` |
| 数据按 little-endian、'C' 行主序 | ⚠️ 部分 | 头长固定小端；大端平台的多字节张量数据仍需字节序转换（通常运行在小端平台） |
| 官方 dtype 集合 | ⚠️ 保持原有 15 种 | `BOOL/U8/I8/F8_E5M2/F8_E4M3/I16/U16/F16/BF16/I32/U32/F32/F64/I64/U64`。官方新增的 `C64`、`F8_E8M0`、`F8_E4M3FNUZ`、`F8_E5M2FNUZ` 与子字节 `F4/F6_E2M3/F6_E3M2` 按用户决定不纳入代码，统一返回 `UnsupportedDtype`；这些类型的格式说明见 `docs/dtypes.md`（未跟踪） |

### 1.10 空张量列表序列化 panic【已修复 `71a0cec`】
- 位置：`src/root.zig:227`（修复前）
- 问题：2.2 的有序快检无条件切片 `tensors.items[1..]`，空列表时 Debug 构建 panic（`start index 1 is larger than end index 0`，已用独立 probe 复现），ReleaseFast 下安全检查被移除、变成越界读（UB）。官方允许序列化空 dict。
- 修复：`enable_sort and tensors.items.len > 1` 才做快检。空列表现产出合法文件：N=8 + `"{}"` + 6 空格，共 16 字节。
- 测试：`serialize empty tensor list` 断言 16 字节输出、`"{}      "` 头部、deserialize 后 0 张量、`get()` 返回 `TensorNotFound`。默认与 `-Denable_sort=false` 均通过。

### 1.11 头部长度 N 不含 padding → 官方 reader 错位（互操作 bug）【已修复 `bad17b9`】
- 位置：`src/root.zig:261`（修复前）
- 问题：官方先补空格到 8 字节倍数、再把**补齐后长度**写进 N（`tensor.rs:263-272` `n = aligned_metadata_len`），reader 按 `data = buf[8+N..]` 定位数据。本库原先写**未补齐** `json_len` 为 N，数据却放在 `8 + padded_len`：只要 `json_len % 8 != 0`（多数真实文件），官方 Rust/Python 读我们写的文件会把 padding 空格当张量数据、整体错位。自读自写能 roundtrip 是因为 reader 自己重算 padding，掩盖了问题。
- 修复：N 写 `padded_len`；`MAX_HEADER_SIZE` 检查同官方按补齐后长度。reader 不动（规范文件 N 已是 8 的倍数，重算 padding 为 no-op；同时保持对旧格式文件的兼容）。
- 测试：`header size is little-endian per spec` 改为断言 N = 补齐长度（57→64）；新增 `serialized files are readable by the official reader layout`：断言 `N % 8 == 0`、`total == 8+N+data`、头部以 `{` 开始、尾部 padding 全为空格、按官方公式 `buf[8+N..]` 直接取到张量字节。
- 双向互操作实测（**官方 safetensors 0.8.0**，Rust 内核，venv `/tmp/opencode/stvenv`；安装一度超时转后台，最终成功）：
  - 正向：本库写出 mixed（U8+F32+I64，乱序输入，JSON 177B→N=184）/single（57B JSON→N=64）/empty 三个文件，官方 `safetensors.numpy.load_file` 全部读取成功，dtype/shape/数值逐项断言通过。
  - 反向：官方 `save_file` 写出的文件（含空 dict），本库 `deserialize` + `get()` 读回，F32 位模式 `0000c03f/000010c0/00004040/00009840`、I64 `-1234567890123/42` 逐字节正确；空文件 0 张量。
  - **对照实验（证明 bug 真实存在）**：用修复前代码（`bad17b9^`）写 mixed 文件（N=177 未补齐），官方 `load_file` 报错 `SafetensorError: Error while deserializing header: incomplete metadata, file not fully covered`；旧代码写空列表时直接 panic（即 1.10）。修复后同负载全部通过。
  - 脚本与产物：`/tmp/opencode/ab/interop_write.zig`、`interop_read.zig`、`/tmp/opencode/interop_check.py`（官方包断言）、`/tmp/opencode/interop_layout_check.py`（官方布局纯 Python 复刻，备用）、`/tmp/opencode/interop/*.safetensors`。

## 2. 性能与内存分配（P1）

### 2.1 序列化改成单次分配【已优化 `676c839`】
- 位置：`src/root.zig:157-216`
- 问题：先用 `std.Io.Writer.Allocating` 动态增长写 JSON 头，再分配 `totalSize` 的输出 buffer 并 `@memcpy` 头。存在多次分配和一次额外的头部拷贝。
- 落地：`writeHeader` 两遍写入——第一遍用栈缓冲的 `std.Io.Writer.Discarding` 计算精确 JSON 长度，第二遍用 `std.Io.Writer.fixed` 直接写进单次 `alignedAlloc` 的输出缓冲；排序改为索引排序（≤64 个张量用栈缓冲），输出类型改为 `[]align(8) u8` 保证对齐契约。
- 验证：`CountingAllocator` 测试断言 10 张量序列化仅 1 次后端分配；基准 avg 146µs → ~137–144µs（噪声范围内，主要收益在少分配与少一次头部拷贝）。

### 2.2 替换插入排序【已优化 `785e78a`】
- 位置：`src/root.zig:137, 443-449`
- 问题：两处都是 `std.sort.insertion`，O(n²)，张量数量大时（几百到上千）开销明显。
- 落地：两处均换成 `std.sort.pdq` + O(n) 有序检测（有序直接跳过）；500 张量逆序头部、100 张量乱序序列化均有回归测试。

### 2.3 反序列化使用 ArenaAllocator【已优化 `dc2045b`】
- 位置：`src/root.zig:305-450`、`244-256`
- 问题：每个张量的 `name`、`shape` 和 `TensorInfo` 数组各自分配一次，张量多时分配碎片明显，且错误路径难清理。
- 落地：`SafeTensorsFile` 持有 `ArenaAllocator`，`deinit()` 一次释放；1.4 的三层 errdefer 与 `TensorInfo.deinit` 全部删除。`CountingAllocator` 测试断言 300 张量的后端分配 ≤ 6 次（原 ~601 次）。
- 基准注记（同机 A/B，`/tmp/opencode/ab`）：`std.heap.ArenaAllocator` 每次分配都有原子 RMW 开销，1000 张量 c_allocator 下 109µs → 114µs（略慢），FBA 下 137µs → 119µs（快 13%），后端分配次数 ~3013 → ~16。

### 2.3b 非原子 bump arena 替代 std ArenaAllocator【已优化 `c51deb4`】
- 问题：`std.heap.ArenaAllocator` 每次分配做原子 RMW，且 `SafeTensorsFile` 天然为单线程独占、`deinit()` 已是排他的。
- 落地：实现 `BumpArena`（几何增长 chunk，活跃 chunk 前移保持 O(1) 分配，`free` 为 no-op，`deinit` 一次归还全部 chunk），无原子指令。
- 验证：2 个新测试（`bump arena serves aligned allocations from few chunks` 覆盖 1/2/4/8/16/32/64 对齐 200 次分配且后端分配 ≤ 8 次；`bump arena resizes the most recent allocation in place` 覆盖 `resize`/`remap`）。同机 A/B 详见文末。

### 2.4 `get()` 的线性查找【已优化 `0e462d4`】
- 位置：`src/root.zig:415` 附近
- 问题：每次按名字查找都线性遍历 `tensors`，O(n)。
- 落地：因 1.9 要求检测重复名，deserialize 时顺带构建 `StringArrayHashMapUnmanaged(usize)`（name → tensor 下标，内存由 arena 统一释放），`get()` 变为 O(1)；无需惰性构建，也不额外增加后端分配次数（map 的 entries/indexes 各 1 次 bump 分配）。代价：1000 张量场景 deserialize 约 +28µs（~25ns/张量哈希与建表），5 张量 10MB 基准约 +0.03µs。

## 3. 工程、测试与文档（P2）

### 3.1 benchmark 计时噪声、栈缓冲与对比公平性【已统一口径 `1e4849c`】
- 位置：`src/benchmark.zig`
- 落地：与官方 criterion 的 `b.iter` 严格同口径——两边计时循环均用系统分配器（`c_allocator`），把 `free(bytes)` / `file.deinit()` **计入计时**（对应 Rust 的 `Vec`/`SafeTensors` Drop），用 `std.mem.doNotOptimizeAway` 替代 stderr `debug.print` 防优化黑洞，删除 1MB 栈 `FixedBufferAllocator`；按 1.5s 时间预算采样（上限 2 万 / 5 万样本），报告中位数与样本数；`maxInt(u63)` 改为 `maxInt(u64)`。
- 调研记录（`/tmp/opencode/ab/fairness.zig`、`fairness_drop.zig`）：旧口径的 retained arena / FBA 与严格 `c_allocator` + 计入释放相比，min 差异仅 ~1µs；之前一次测得反序列化 0.96µs 属单次噪声，多次复跑严格口径为 0.56µs，与 FBA 一致。故此前 ~1.6× / ~2.7× 的结论在严格口径下仍成立（见文末同机三方对照）。
- 回归测试：`computeStats reports min, median, avg and max` 覆盖 min/median/avg/max/样本数计算。

### 3.2 API 签名与类型语义【已落地 `1e50f19`】
- 位置：`src/root.zig:207, 285`、`src/benchmark.zig`、`README.md`
- 落地：`serializeTensors` 入参由 `std.ArrayList(Tensor)` 按值改为 `[]const Tensor`（`tensorIndexLess` 同步改为 `[]const Tensor`），可直接传 `&tensors` 或 `list.items`；`TensorInfo.data_offset` 的匿名 struct 提升为公开 `DataOffset` 类型；README 快速上手同步简化为数组切片调用。
- 对齐分配：`serializeTensors` 输出改用 `allocator.alignedAlloc(u8, .@"8", 8 + padded_len + total_data_len)`，已在 `676c839` 落地，保证返回值必然满足 `[]align(8) u8` 契约。（原「deserialize 入参改 `[]align(8) const u8`」的建议随 1.7 修复作废——对齐要求已放宽为按 dtype 检查，不再强制缓冲区对齐。）
- 回归测试：`serializeTensors accepts a const slice and TensorInfo exposes DataOffset`（直接传 `&tensors` 并断言 `DataOffset` 字段与数据往返）；README 示例单独编译运行验证。

### 3.3 build.zig 冗余与选项【已清理 `1166803`】
- 位置：`build.zig`
- 落地：`build_options.step.name` 改为 `safetensors-zg build options`；`build_options_module` 在 `addModule`/`createModule` 时各导入一次，删除 `lib.root_module`、`exe.root_module`、两个测试模块上的 4 次重复 `addImport`；`benchmark` 模块 `.optimize` 由硬编码 `.fast` 改为跟随 `-Doptimize`（`justfile` 的基准流程仍为 `-Doptimize=ReleaseFast`，`-Doptimize=Debug` 现可用于调试 benchmark，实测 Debug 下序列化中位数 ~958µs）。
- 验证：`zig build test`、`zig build -Denable_sort=false test`、`zig build -Doptimize=ReleaseFast`、`zig build -Doptimize=Debug` 全通过。

### 3.4 测试覆盖不足【已完成】
- 位置：`src/root.zig`（33 个测试）、`src/benchmark.zig`（1 个测试）
- 已覆盖：多张量 + `enable_sort` 开关、奇数长度 f32 roundtrip（1.7 回归）、`__metadata__` 与未知属性、15 种 dtype、损坏 JSON / 非法 token、未对齐输入、`start > end`、转义张量名、固定 little-endian 头部字节、重复名、错误路径无泄漏，以及 benchmark 统计函数与 const-slice/`DataOffset` API。

### 3.5 README 信息过时、缺少用法与所有权文档【已更新】
- 位置：`README.md`
- 已落地：Zig 版本改为 ≥0.17.0（实测 0.17.1）；补可直接编译运行的 serialize → deserialize → `get()` 快速上手示例；写明 `serializeTensors` 输出缓冲所有权、`Tensor.data` 8 字节对齐、`SafeTensorsFile` 借用调用方缓冲区且 `deinit` 不释放它、对齐按 dtype.size() 检查、`get()` O(1) 与 `TensorNotFound`、15 种 dtype 范围；基准替换为当前 HEAD `35fd55e` 的 5 次实测（序列化 min 121.7–131.7µs / 中位数 122.5，反序列化 min 0.591–1.192µs / 中位数 0.601）并与**本机** `cargo bench` 官方 Rust 结果（194.70µs / 1.6339µs，≈1.6× / ≈2.7×）同机对照，原 Rust/0.14.1 数据明确保留为不同机器的历史基线，并附 1000 小张量 A/B 与详细文档链接。

## 建议执行顺序

1. ~~**P0 全部**~~ **已完成**：1.1 ~ 1.8 全部修复并带回归测试（提交 `1fed214`、`ec204da`、`1cefe68`、`7b4ac80`、`2899db6`、`22491ad`、`2f35e3d`、`7814a25`）。
2. ~~**2.1 + 2.3**~~ **已完成**：`676c839`、`dc2045b`，基准已重测。
3. ~~**2.2 + 2.3b + 2.4 + 1.9**~~ **已完成**：`785e78a`、`c51deb4`、`0e462d4`。
4. ~~**1.10 + 1.11（新发现正确性 bug）**~~ **已完成**：`71a0cec`（空列表 panic）、`bad17b9`（N 含 padding，官方互操作）。
5. ~~**3.5 README**~~ **已完成**：Zig 版本、用法示例、所有权约定、基准数据全部更新。剩余 P2（3.1 基准降噪、3.2 API 签名、3.3 build.zig）。

## 附：parse 路径性能剖析（实验，Zig 0.17.1 / ReleaseFast）

问题：parse 流程最大的性能优化点是什么？用 1000 张量 / 4MB 与 5 张量 / 10MB 两种文件做了对照实验（deserialize + deinit，3000 次取均值）：

| 变体 | 5 张量 (c_alloc) | 1000 张量 (c_alloc) | 1000 张量 (fba) | 分配次数/调用 |
|---|---|---|---|---|
| 基线 | ~620 ns | ~140 µs | ~110 µs | 2001 |
| V1 名字零拷贝（不 dupe，借用头部切片） | ~1170 ns* | ~122 µs | ~113 µs | 1001 |
| V2 = V1 + 手写十进制解析替换 `std.fmt.parseInt` | ~560 ns | ~129 µs | ~104 µs | 1001 |
| V3 = V2 + 排序前 O(n) 有序检测 | ~590 ns | ~119 µs | ~102 µs | 1001 |
| V4 = V3 + `indexOfScalar`（SIMD）找结束引号 | ~750 ns | **~157 µs（更慢）** | ~143 µs | 1001 |
| V6 = V3 + peek 结果缓存 | ~595 ns | ~123 µs | ~108 µs | 1001 |
| 纯 tokenize（只跑 `nextToken`，不构建结果） | — | — | **~27 µs** | 0 |

*V1 的 5 张量数字为噪声，多次重跑在 550–1170ns 间波动。

rdtsc 插桩分解（1000 张量，含插桩自身开销，看比例）：扫描 + 解析循环结构 ≈ 57%，分配相关 ≈ 20%，`parseInt`/`Dtype.fromString` 的测量值大部分是插桩开销，实际占比小。

结论：

1. **数据路径已零拷贝，没有优化空间**；全部成本在头部解析，约 100ns/张量，且**均匀分布**在扫描器调用、key 比对、整数解析、分配上——没有单点银弹。
2. **微优化收益有限甚至为负**：头部 token 都很短（5–14 字节），SIMD 字符串搜索的启动开销反而拖慢（V4）；peek 缓存、快速 parseInt、零拷贝名字各自只有个位数百分比收益。
3. **性价比最高的结构性优化：分配合并**（Arena 或单次 flat 分配 + 名字零拷贝）。真实分配器下约 15–25% 收益，顺带修复 1.4 泄漏，风险低。名字借用头部切片与 `raw_data` 本来就是借用语义一致，但属于 API 语义变更，需文档说明。
4. **理论上限最大的优化：schema 特化的单遍解析器**。头部 schema 固定（`dtype`/`shape`/`data_offsets`），可以不做通用 token 分发：按长度+首字符匹配 key、内联解析数字、直接写入一次性预分配的 flat 缓冲（TensorInfo 数组 + shape 数据），省掉每字段的 ArrayList 与逐 token 函数调用。对上千张量的大模型文件预计 2–4x，但等于重写 parseHeader，工作量和回归风险都大。
5. 场景差异：5 张量基准已是亚微秒级，任何优化的绝对收益都只有几百 ns；**大头部（多张量）才是值得投入的场景**。插入排序仅在输入 offset 无序时才是 O(n²)（本库自己序列化的文件天然有序），有序检测是廉价保险。
6. 务实提醒：当前反序列化已比官方 Rust 快 ~3x，继续压榨的边际收益递减；若要做，先做第 3 点，第 4 点等有真实大模型负载需求再投入。
7. **dtype 分发 packed-key 优化（已提交 `9a3c033`）**：`Dtype.fromString` 的 15 层 eql 链改为「按长度 switch + 精确宽度整数比对」（u16/u24/u32/u56，无越界读）。微基准：F32 12.5ns → 1.15ns（~11x），U64 15.3ns → 1.1ns（~14x），全输入 2–14x；零填充 u64 单 switch 方案（3.7ns）在最好情况反而慢于原链，弃用。端到端收益随张量数线性放大：
   - 1000 张量 / 4MB：143µs → 135µs（~5%）
   - **10000 张量 / 40MB：c_allocator 1479µs → 1344µs（省 ~135µs，~9%）；fba 1116µs → 1025µs（省 ~90µs，~8%）**，每张量省 ~9–14ns，与微基准吻合
   - 占比 ~10% 封顶，印证 dtype 分发只是解析成本的小头；该规模下更大的杠杆是分配合并（10000 张量时 20001 次分配/解析，c_allocator 与 fba 的 ~300µs 差距即 malloc 成本）与扫描循环。
   - 曾试验两层编译期保护（`packKey` 长度守卫、dtype 长度穷尽检查、roundtrip 自检），负向验证均有效，但最终为保持代码精简全部移除——由全 dtype roundtrip 测试兜底（测试覆盖 15 个 dtype 的 dispatch + 完整往返 + 非法字符串）。

## 附：验证记录（Zig 0.17.1）

以下论断经过实际实验核实：

| 论断 | 实验 | 结果 |
|---|---|---|
| 1.3 转义 bug | 构造名字为 `a\`（JSON `"a\\"`）的合法文件并 deserialize | 返回 `InvalidHeader`，确认 bug |
| 1.4 错误路径泄漏 | 第一个张量合法、第二个 dtype 非法，用 `testing.allocator` | 报 `1 tests leaked memory`，确认泄漏 |
| 1.5 `start > end` | `data_offsets:[16,0]` 后调用 `get()` | `panic: start index 88 is larger than end index 72`，确认 panic |
| 1.6 调试输出 | 张量对象含未知属性（数组值） | 打印 `Unexpected property`，确认副作用；解析本身成功 |
| 1.7 对齐规则过严 | 两个 1 元素 f32 张量 serialize → deserialize → get | 修复前 `get("b")` 返回 `UnalignedTensor`；修复后通过 |
| 1.8 重叠 offset | 两个张量均声明 `data_offsets:[0,16]` | 解析成功，官方实现会拒绝 |
| 1.8 size 不匹配 | `shape:[100,100]` 配 `data_offsets:[0,16]` | 解析成功，`data.len=16` 与 shape 声称的 40000 字节不符 |
| 3.2 输出对齐契约 | 用奇数地址起始的 FixedBufferAllocator 做 serialize | 输出仍 8 对齐（std 分配器都按最大对齐返回），属契约层面隐患而非实际 bug |

以下早期论断经实验**证伪**，已从清单移除：

- ~~`skipValue()` 嵌套缺陷~~：实测 `__metadata__` 含 `["}"]`、嵌套对象/数组、`{"e":"{"}` 等混合结构均解析正常。字符串是整体 token、值被递归消费，大括号/中括号不会误判深度。原判断有误。
- ~~benchmark warmup 中 `defer fba.reset()` 作用域错误~~：Zig 的 `defer` 是**块级**作用域，循环体即块，每次迭代结束都会执行（实验输出 `0x1x2x` 证实）。`src/benchmark.zig:146` 的写法是正确的惯用法。原判断有误。

## 附：P1 与规范补齐的详细测试 / 基准记录（Zig 0.17.1）

### 1. 测试命令与结果

```
zig build test                    # 34 pass, 0 fail (33 in root.zig + 1 in benchmark.zig)
zig build -Denable_sort=false test # 34 pass, 0 fail
zig build -Doptimize=ReleaseFast && ./zig-out/bin/benchmark_stz
```

`src/root.zig` 测试数从初始 2 个增至 33 个（另 `src/benchmark.zig` 1 个），分批对应的提交与断言：

| 提交 | 新增测试 / 断言 |
|---|---|
| `dc2045b` (2.3) | `deserialize allocates metadata from a single arena`：构造 300 个 U8 张量头部，`CountingAllocator` 断言后端分配 `<= 6` 次（Arena 前约 601 次），并校验末张量名 `t299`；原有 `error paths free already-parsed tensors (no leaks)` 在 `testing.allocator` 下继续通过 |
| `676c839` (2.1) | `serialize writes output in a single allocation`：10 张量混合 dtype，`CountingAllocator` 断言 `counter.count == 1`（排序用 ≤64 栈缓冲、头部长度用 512B 栈缓冲），并验证排序后 offset 连续与数据往返；`large unordered header is sorted by offset` 等验证 `-Denable_sort=false` 分支 |
| `785e78a` (2.2) | `large unordered header is sorted by offset`：500 个 F32 张量 offset 逆序，断言按 offset 升序且 `get()` 可读；`serialize sorts large unordered tensor list`：100 个张量（超过 64 个栈索引容量，走堆索引）混合 F64/U8，按 dtype 降序 + 名称升序，逐项校验数据往返；关排序时断言 U8 夹在 F64 间触发 `UnalignedTensor` |
| `c51deb4` (2.3b) | `bump arena serves aligned allocations from few chunks`：200 次 1/2/4/8/16/32/64 对齐分配，逐次校验地址对齐与写入内容，`CountingAllocator` 断言后端分配 `<= 8` 次；`bump arena resizes the most recent allocation in place`：校验 `resize` 扩展后原内容保留、`remap` 返回同一指针 |
| `0e462d4` (1.9 + 2.4) | `__metadata__ accepts a string-to-string map`：含转义键/值的字符串 map + 1 张量，断言张量可读且 `__metadata__` 不是张量；`__metadata__ rejects invalid values and duplicate keys`：7 个负例（number/bool/null/array/nested object/重复元数据键/重复 `__metadata__`）全部 `InvalidMetadata`；`duplicate tensor names are rejected`：同名与 `"\u0077"` 转义同名均 `DuplicateTensorName`；`all supported dtypes roundtrip`：15 个已支持 dtype 的 `toString`/`fromString`/`size`、拒绝 `F4`/`F6_E2M3`/`F6_E3M2`/`F8_E8M0`/`F8_E4M3FNUZ`/`F8_E5M2FNUZ`/`C64`、15 个 8 字节张量 serialize→deserialize→`get()` 逐项校验、`index.count() == 15`、`TensorNotFound` |
| `71a0cec` (1.10) | `serialize empty tensor list`：空列表输出 16 字节（N=8 + `"{}"` + 6 空格）、deserialize 0 张量、`TensorNotFound`；修复前 Debug 构建直接 panic |
| `bad17b9` (1.11) | `serialized files are readable by the official reader layout`：N%8==0、total==8+N+data、padding 全空格、按官方公式 `buf[8+N..]` 取数据；`header size is little-endian per spec` 更新为断言补齐后长度（57→64）；另有库外双向互操作脚本验证（见 1.11） |
| `1e4849c` (3.1) | `computeStats reports min, median, avg and max`：验证 5 个乱序样本的 min/median/avg/max/samples；benchmark 改为 c_allocator + 释放计入计时 + doNotOptimizeAway + 中位数与样本数 |
| `1e50f19` (3.2) | `serializeTensors accepts a const slice and TensorInfo exposes DataOffset`：直接传 `&tensors` 调用 `serialize_tensors`、`DataOffset` 类型断言 `start/end`、数据往返；README 示例编译运行通过 |
| `1166803` (3.3) | 无新单测；`zig build test` / `-Denable_sort=false test` / `-Doptimize=ReleaseFast` / `-Doptimize=Debug` 全通过，Debug benchmark 可正常工作 |
| `a1114ad` (remaining-optimizations §4.2) | `deserialize borrows escape-free names from the input buffer`：双张量头部（无转义 `weights` + 转义 `a\nb`），断言无转义名指针落在输入 buffer 范围内、转义名解码为 `a\nb` 且指针在 buffer 外（arena 持有）；契约统一为「名字一律视为借用 buffer」，README / parsing-flow 同步 |

### 2. 项目自带 10MB 基准（5×2MB F32，`ReleaseFast`，5 次 Run）

| 阶段 | Serialization min / avg (µs) | Deserialization min / avg (µs) |
|---|---|---|
| 修改前基线 `2537a1a` | 119.3 / 135.4 | 0.550 / 0.570 |
| 1.8 校验补齐 `7814a25` | 132.1 / 146.2 | 0.544 / 0.613 |
| std Arena + 单次序列化 + pdq `785e78a` | 120.6 / 143.5 | 0.619 / 0.690 |
| BumpArena `c51deb4` | 0.569–0.630 / 0.631–1.849（min 显著改善） | 同上 |
| **HEAD（含索引）`0e462d4`** | **119.2–138.9 / 132.3–187.1** | **0.600–0.631 / 0.677–0.894** |

`max` 列频繁出现 200µs–88ms 离群值（OS 调度），故以 `min` 为主要依据；`avg` 参考中位数。

**同机官方 Rust 严格对照（2026-12-28，USTC 镜像装 rustc/cargo 1.101.0，官方仓库 `8265111`，`cargo bench --bench benchmark`；与 Zig `1e4849c` 统一口径后交错复跑 3 轮）：**

```
Rust (criterion 0.8 [lower, estimate, upper], 3 轮)
Serialize 10_MB     time:   [185.83–191.06 µs  189.51–195.01 µs  193.29–198.91 µs]
Deserialize 10_MB   time:   [1.6725–1.6891 µs  1.6857–1.7034 µs  1.7002–1.7204 µs]

Zig (统一口径，3 轮)
Serialization:   min 102.4–106.2 µs  median 119.8–122.4 µs  avg 124.1–128.7 µs  (n≈11.7k)
Deserialization: min 0.531–0.551 µs  median 0.641 µs        avg 0.660–0.677 µs  (n=50000)
```

口径统一项：同为系统分配器、释放计入计时、`doNotOptimizeAway`/`black_box`、预热后采样。中位数 vs Rust 估计值：序列化 **~1.6×**、反序列化 **~2.6×**；min vs Rust 下限：~1.8× / ~3.1×。此前「~4x」是跨机估算（拿本库 0.60µs 比原 README 中 Threadripper 上的 2.55µs），README 已统一为这组同机严格数据。

### 3. 同机 A/B（` /tmp/opencode/ab`，`ReleaseFast`，30 次取 min/avg）

独立编译基线 `2537a1a`（BASE）与当前 `src/root.zig`（CUR）于同一二进制，分别用 `c_allocator` 和 `FixedBufferAllocator`，两种负载：1000 个 8B F64 张量（头部逆序、大头部）与 5 个 8B 张量（小文件微基准）。

| 场景 | BASE `2537a1a` | 2.3+2.1+2.2（`std.Arena`） | `c51deb4`（BumpArena） | `0e462d4`（+索引） |
|---|---|---|---|---|
| 1000 张量 serialize (c_alloc) | ~3.93 ms | ~72 µs | ~73 µs | ~75 µs (**~53x**) |
| 1000 张量 serialize (fba) | ~3.95 ms | ~71 µs | ~71 µs | ~75 µs (**~53x**) |
| 1000 张量 deserialize (c_alloc) | ~113 µs | ~114 µs | ~120–128 µs | ~148 µs |
| 1000 张量 deserialize (fba) | ~138 µs | ~118 µs | ~106–115 µs | ~124 µs |
| 5 张量 deserialize (c_alloc) | ~560 ns | ~570 ns | ~550 ns | ~600 ns |
| 5 张量 deserialize (fba) | ~560 ns | ~620 ns | ~540 ns | ~580 ns |
| 1000 张量后端分配次数 | ~3013 | ~16 | ~16 | ~16 |

结论：序列化的大收益来自 2.2（O(n²) 插入排序 → pdq + 有序快检）、2.1（单次分配、索引排序免复制 `Tensor`）与 `9a3c033`（dtype packed-key）；反序列化在 FBA 下 BumpArena 净胜 std Arena，在 c_allocator 下两者接近（BumpArena 首块 16KB 的 malloc 成本略高），名字索引建表为 1000 张量增加约 25ns/张量，换取 O(1) `get()` 与规范要求的重复名检测。

### 4. 仍存在的规范差距 / 后续
- 子字节 dtype `F4`、`F6_E2M3`、`F6_E3M2`：需对 `bitsize` 与字节跨度做专门建模（官方 `Metadata::validate` 用 `bitsize` 乘 shape 后按位对齐），规范本身也注明需非传统 API。
- 大端平台张量数据字节序转换（头长已固定小端）。
- P2 剩余：3.1 benchmark 降噪/中位数/`doNotOptimizeAway`、3.2 API 签名（`[]const Tensor`、命名 `DataOffset`）、3.3 `build.zig` 冗余导入与选项名、3.4/3.5 README 用法与所有权文档。
