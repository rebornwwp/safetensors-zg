# Safetensors 解析流程

> 以 `src/root.zig`（基线 commit `2537a1a`，Zig 0.17）为准，用一个最小文件完整走一遍 parse 流程。
> 文中提到的已知问题编号对应 [optimizations.md](./optimizations.md)。
>
> **与当前 HEAD（`bad17b9`）的差异**：下文讲解的是修改前基线的执行路径与示例（当时 N=63 未含补齐空格）。
> 当前实现已做如下变更，阅读时请以此为准：
> - **N（开头 8 字节）现为补齐后的头部长度**（示例中为 64 而非 63），与官方一致；数据段起点恰好是 `8 + N`（见清单 1.11）。
> - 重复张量名（含转义写法）在 deserialize 建名→下标索引时拒绝，`get()` 改为 O(1)（清单 1.9、2.4）。
> - `__metadata__` 严格校验为 string→string 且键唯一（清单 1.9）。
> - 元数据统一由单线程非原子 `BumpArena` 分配，序列化输出单次分配（清单 2.3b、2.1）；排序改用 pdq + O(n) 有序快检（清单 2.2）。
> - 名字零拷贝借用已落地（`a1114ad`）：无转义名直接借用 header 切片，含转义名才解码分配；所有名字一律视为借用 buffer（见下文所有权约定）。
>
> **核心包功能对齐后的进一步变更（`4726740`..`5b4be64`，详见 [rust-feature-parity.md](./rust-feature-parity.md) §6 与 [optimizations.md](./optimizations.md) 本轮记录）**：
> - `__metadata__` 不再跳过：解析为 string→string 表存入 `SafeTensorsFile.metadata`（键唯一、UTF-8 校验），可用 `getMetadata(key)` 查询；键值与名字一样可借用 buffer。写侧新增 `serializeTensorsWithMetadata`。
> - `skipValue()` 不再是「按括号深度计数跳过」，而是**严格的迭代 JSON value 状态机**（括号栈 + `expect_key/expect_value/expect_colon/after_value` 状态，字符串校验转义/控制字符，数字校验 RFC 8259 语法）；仍不递归，深嵌套不栈溢出。未知属性值非法（尾逗号、缺冒号、`1.2.3` 等）现在报 `InvalidHeader`。
> - header 整体先做一次 UTF-8 + 裸控制字符校验（`isValidHeaderText`，SIMD）；字符串 token 内裸 `\t/\n/\r` 也拒绝。
> - 已知字段 `dtype`/`shape`/`data_offsets` 重复出现报 `InvalidHeader`；`parseJsonUint` 拒绝 `-`/前导零并把溢出等错误归一化为 `InvalidHeader`。
> - 零维张量也约束非零维乘积（`n` 初值为 `dtype.size()`），对齐官方 `bitsize().checked_mul` 折叠。
> - 序列化拒绝重复输入名（`DuplicateTensorName`）与保留名 `"__metadata__"`（`InvalidTensorName`）。
> - 三处对象循环不再在循环顶部 `peek()`（分隔符只在每轮末尾检查一次），反序列化因此更快。
>
> **第二轮 review 修复后的进一步变更（`a081c03`..`8800254`，详见 [rust-feature-parity.md](./rust-feature-parity.md) 落地表）**：
> - **deserialize 不再读侧补齐 N**：数据段起点恰为 `8 + N`（N 取文件前缀原始值），`header_size` 存原始 N。下文基线讲解里的 `padded_header_size = (63+7)&~7 = 64`（§1）与 `.header_size = 64`（§3）是历史行为；官方序列化器写入的 N 本就是补齐后长度，故对官方文件两种描述结果一致。
> - **序列化排序改为 dtype discriminant 降序**（15 桶计数分区），同尺寸 dtype（I64 vs F64 等）与官方 `prepare` 完全一致；§0 格式要点里「按 dtype 大小降序」为旧描述。
> - **shape 输出改为紧凑 `,`**（无空格），与官方 serde_json 一致，官方文件 load→resave 字节完全相同。
> - 头部解析入口为 `parseHeaderWithMetadata`（返回 tensors + metadata）；`parseHeader` / `parse_header` 别名已移除。
> - 空张量名 `""` 序列化放行；`__metadata__: null` 视为无 metadata；非 UTF-8 张量名序列化拒绝。
> - `Tensor.data` 放宽为 `[]const u8`（任意对齐）；`get()` 对空张量（0 字节）跳过对齐检查。
> - header 尺寸数学修正为 32 位目标安全；序列化总数据长度与文件总长改用检查加法（溢出报 `TensorShapeOverflow`）。

## 0. 文件格式

示例：一个 2×2 的 F32 张量 `weights`，整个文件 **88 字节**：

```
偏移 0        8        71  72              88
┌────────────┬──────────────────────────┬────────────────┐
│ u64 = 63   │ JSON 头（63 字节）+ 1 空格 │ 16 字节张量数据 │
│ (头长度)    │ 补齐到 8 的倍数 = 64       │ 4 个 f32        │
└────────────┴──────────────────────────┴────────────────┘
```

JSON 头内容（63 字节，补 1 个空格到 64，保证数据段从 8 字节对齐处开始）：

```json
{"weights":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}
```

格式要点：

- 开头 8 字节：JSON 头的字节长度，规范要求 little-endian `u64`（本库已固定 `.little`，与主机字节序无关；见优化清单 1.1，已修复）。
- JSON 头：每个张量一个条目，含 `dtype`、`shape`、`data_offsets`；可选 `__metadata__` 键存放任意字符串字典。
- 头部用空格补齐到 8 的倍数，使数据段起点 8 字节对齐。
- `data_offsets` 是**相对数据段起点**的 `[start, end)`，不是文件绝对偏移。
- 张量数据紧密排布，序列化时按 dtype 大小降序 + 名字排序（`enable_sort`），张量之间不填充。（**当前 HEAD 为 dtype discriminant 降序**，见顶部差异块）

## 1. 入口校验 —— `SafeTensorsFile.deserialize`（`src/root.zig:280`）

```
data.len >= 8 ?                          否 → BufferTooSmall
读 data[0..8] 为 u64（固定小端）→ header_size = 63
header_size <= MAX_HEADER_SIZE(1e8) ?    否 → HeaderOverflow
8 + header_size <= data.len ?            否 → BufferTooSmall
padded_header_size = (63 + 7) & ~7 = 64
```

然后把 `data[8 .. 8+header_size]`（**只有 JSON 原文，不含补齐空格**）交给头部解析（基线为 `parseHeader`，当前 HEAD 为 `parseHeaderWithMetadata`，且不再计算 `padded_header_size`）。

解析完成后还有一道**数据段校验**（对照官方实现）：每个张量 span 必须等于 `∏shape × dtype.size()`（零维 → 0，乘积溢出报错）；按 offset 排序后必须连续无重叠；所有张量必须恰好覆盖整个数据段。任一不满足即返回错误（`TensorInvalidInfo` / `NonSequentialOffsets` / `IncompleteBuffer` 等）。

## 2. 解析 JSON 头 —— `parseHeader`（基线入口；当前 HEAD 为 `parseHeaderWithMetadata`）

手写 `JsonScanner`（`src/root.zig:473`）单遍扫描，不建 DOM、不依赖第三方 JSON 库。示例的 token 流：

```
{  "weights"  :  {  "dtype"  :  "F32"  ,  "shape"  :  [  2  ,  2  ]  ,  "data_offsets"  :  [  0  ,  16  ]  }  }
```

逐步执行：

1. `expectToken(.ObjectBegin)` 吃掉外层 `{`。
2. **外层循环**读 key：`nextToken()` 得到字符串 token，`tokenString()` 返回原 buffer 上的切片 `"weights"`（零拷贝）。
   - 若 key 是 `"__metadata__"` → `expectToken(.Colon)` 后解析 string→string 表（键唯一、UTF-8 校验），存入 `SafeTensorsFile.metadata`，不作为张量。
3. `expectToken(.Colon)` → `expectToken(.ObjectBegin)` 进入张量对象。
4. **内层循环**按属性名分发：
   - `"dtype"` → 读字符串 `"F32"` → `Dtype.fromString` 线性比对得到 `.f32`；
   - `"shape"` → 读 `[`，逐个 `std.fmt.parseInt(usize, ..., 10)` 进 `ArrayList(usize)`，遇 `]` 结束，`toOwnedSlice` 得到 `[2,2]`；
   - `"data_offsets"` → 读 `[0,16]`，两个 `parseInt` 得 `start=0, end=16`；
   - 未知属性 → `skipValue(allocator)` 严格迭代校验后跳过（非法 JSON 值报 `InvalidHeader`；调试输出已移除，见优化清单 1.6）。
5. 四个字段（dtype/shape/start/end）齐全且 `start <= end` → 构造 `TensorInfo`：
   - `name`：`unescapeOrBorrow`——无转义直接借用 header 切片（零分配），有转义才走 `unescapeDupe` 解码分配；
   - `shape`：接管已分配的 `[2,2]`；
   - `data_offset = {start: 0, end: 16}`（相对数据段起点）。
6. 遇 `,` 继续下一个张量，遇 `}` 结束外层循环；闭括号后若有尾部垃圾则报错。
7. **总是**按 `data_offset.start` 排序（官方接受任意顺序的头部；`enable_sort` 现在只影响序列化侧）。
8. `tensors.toOwnedSlice(allocator)` 返回 `[]TensorInfo`。

`JsonScanner` 关键方法：

| 方法 | 作用 |
|---|---|
| `skipWhitespace` | 跳过空格、`\t`、`\n`、`\r` |
| `peek()` | 看下一个 token 类型但不前进（非法输入返回 `Error.InvalidHeader`） |
| `nextToken()` | 前进并切出 token：单字符符号、字符串（扫到结束引号）、数字（`0-9 . e E + -`）、`true/false/null` |
| `tokenString()` | 返回当前 token 的原始切片（字符串去掉两端引号），不分配；张量名随后由 `unescapeOrBorrow` 处理（无转义直接借用，有转义才解码分配） |
| `expectToken()` | `nextToken()` 后比对类型，不符返回 `Error.InvalidHeader` |
| `skipValue(allocator)` | 严格迭代 JSON value 状态机（括号栈 + 状态），校验后跳过整个值，用于未知属性；不递归，深嵌套不栈溢出 |

## 3. 组装结果（`src/root.zig:295`）

```zig
SafeTensorsFile{
    .allocator = allocator,
    .header_size = 64,          // 基线：补齐后的头长度；当前 HEAD 存原始 N（见顶部差异块）
    .tensors = [TensorInfo{ weights, f32, [2,2], {0,16} }],
    .raw_data = data,           // 整个 88 字节 buffer，借用不拷贝
}
```

**到这一步为止，16 字节张量数据一个都没碰**。反序列化只解析头，这是它能到 ~0.8µs（10MB 文件基准）的原因。

所有权约定：

- `tensors` 里的 `shape` 由 arena 持有，`file.deinit()` 负责释放；`name` 无转义时借用 buffer、有转义时 arena 持有——调用方无法区分，**一律视为借用**，buffer 释放后名字失效；
- `raw_data` 是调用方传入的缓冲区，`deinit()` **不释放**它；buffer 释放后所有视图失效。

## 4. 按需取数据 —— `get("weights")`（`src/root.zig:259`）

```
线性遍历 tensors 找到 name == "weights"     找不到 → TensorNotFound
start = 0  + 8 + 64 = 72                   // 相对偏移 → 文件绝对偏移
end   = 16 + 8 + 64 = 88
end <= raw_data.len(88) ?                  否 → IncompleteBuffer
(raw_data.ptr + 72) % dtype.size() == 0 ?  否 → UnalignedTensor（F32 只需 4 对齐）
返回 TensorView{
    .info = TensorInfo 按值拷贝,
    .data = raw_data[72..88],              // 零拷贝切片，[]const u8
}
```

调用方把 `view.data` 转成类型化数据使用（`get()` 已保证按 dtype 对齐，`@alignCast` 只是向类型系统声明）：

```zig
const view = try file.get("weights");
const weights: []const f32 = @ptrCast(@alignCast(view.data));
// 或：const p: [*]const f32 = @ptrCast(@alignCast(view.data.ptr));
```

`TensorView` 是轻量视图，不拥有数据、没有 `deinit`；生命周期同时受 `SafeTensorsFile`（info 内的 name/shape）和原始 buffer（data）约束。

## 5. 流程图总结

```
文件字节
  │ deserialize：长度/上限/对齐校验，读出头长度
  ▼
JSON 头切片 ──parseHeader──▶ []TensorInfo（name 借用/解码 + shape 分配，数据不碰）
  │                              │ enable_sort 按 offset 排序
  ▼                              ▼
SafeTensorsFile{ tensors, raw_data = 整个 buffer }
  │ get(name)：名字查找 → 偏移换算 → 边界/对齐检查
  ▼
TensorView{ info, data = raw_data 的零拷贝子切片 }
  │ bytesAsSlice / @ptrCast
  ▼
[]const f32 等类型化数据
```

## 6. 这条链路上的已知问题

详见 [optimizations.md](./optimizations.md)：

| 步骤 | 问题 | 清单编号 |
|---|---|---|
| 1 读头长度 | ~~`native_endian` 应为固定 `.little`~~ **已修复** | 1.1 |
| 2 扫描 | ~~`peek()` 非法输入直接 panic~~ **已修复**（返回错误，拒绝尾部垃圾） | 1.2 |
| 2 字符串 | ~~转义处理不完整~~ **已修复**（奇偶判断 + unescapeDupe + 序列化 escape） | 1.3 |
| 2 错误路径 | ~~中途报错泄漏 name/shape~~ **已修复**（errdefer 三层清理） | 1.4 |
| 4 取数据 | ~~`start > end` 直接 panic~~ **已修复**（解析期拒绝）；~~强制 8 对齐~~ **已修复**（按 dtype.size()） | 1.5 / 1.7 |
| 2/3 校验 | ~~不校验 size 匹配、不拒绝重叠 offset~~ **已修复**（连续无重叠 + 恰好覆盖 + 任意顺序头部） | 1.8 |

遗留小项（基线状态）：重复张量名未拒绝（官方会拒绝）——现已在 `0e462d4` 修复，见清单 1.9。
