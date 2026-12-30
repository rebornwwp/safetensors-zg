# 与官方 Rust `safetensors` 的功能与行为差异对照

> 整理日期：2026-12-29
> 对照对象：
> - **官方 Rust crate**：`/home/reborn/workspace/safetensors/safetensors`，commit `8265111`（`0.9.0-dev.0`，默认 features = `["std"]`）。下文行号 `tensor.rs:NNN` / `slice.rs:NNN` 均指该 crate 的 `src/` 文件。
> - **官方 Python 交叉验证**：PyPI `safetensors` **0.8.0**（底层同样调用官方 Rust 读取逻辑）。
> - **本仓库（Zig）**：`HEAD 0801dda`（代码同 `ea3bb8d`，`src/root.zig` 未做任何改动），Zig `0.17.1`，`-Doptimize=ReleaseFast`（测试探针与默认 `enable_sort=true` 一致）。
>
> 方法：除逐行阅读两边源码外，搭建双端差分测试（47 组构造文件字节流 + 序列化边界探针）在 Rust crate 与 Zig 上实际运行比对接受/拒绝与返回结果，并对关键分歧用 Python 0.8.0 复核。文末附录提供全部代表性分歧样本的完整十六进制字节，脱离临时目录也可直接复现。

> **落地状态更新（2026-12-30）**：§6「优先级 1（metadata 读写互通）」与「优先级 2（解析严格性对齐）」已作为「核心包 0–8」逐项实现、配回归测试并单独提交（基线 `2e43190` → `5b4be64`，50/50 单测通过，双 `enable_sort` 配置 + `zig build test`）。每项均做了绑核（`taskset -c 12`）单进程配对 A/B，实测数据与「会影响性能吗」结论见 [optimizations.md](./optimizations.md) 本轮记录。附录 A 的 `04`–`12`、`14` 号样本经三方（Rust / Python 0.8.0 / Zig）复核，Zig 现已与官方一致拒绝；`01`/`02`/`03`/`13`/`15` 属「优先级 3 契约对齐」与 `get()` 对齐检查，本轮按约定不动。
>
> | 核心包项 | commit | 内容 |
> |---|---|---|
> | 0 | `4726740` | 消除对象循环顶部冗余 `peek()`（perf 基线，反序列化 +7–10%） |
> | 1 | `f6bc4e3` | `__metadata__` 读侧：`SafeTensorsFile.metadata` + `getMetadata(key)` |
> | 2 | `e28a044` | 写侧 `serializeTensorsWithMetadata` + 拒绝保留名 `"__metadata__"` |
> | 3 | `7699a1b` | 拒绝重复 `dtype`/`shape`/`data_offsets` 字段（附录 A `04`/`05`） |
> | 4 | `b78e301` | `skipValue` 严格迭代 JSON 校验（附录 A `06`/`07`/`08`） |
> | 5 | `8e5b289` | header UTF-8 + 裸控制字符拒绝（附录 A `09`/`10`/`11`） |
> | 6 | `e6b46fa` | `parseJsonUint` 拒 `-`/前导零、溢出归一化 `InvalidHeader`（附录 A `12`） |
> | 7 | `90d0a3c` | 零维张量也约束非零维乘积（附录 A `14`） |
> | 8 | `5b4be64` | 序列化拒绝重复输入名（官方 UniqueMap 语义） |
>
> 下文 §1–§5 为整理时的差异快照，凡属核心包已解决项请以本表与 §6 标注为准。

> **落地状态更新（2026-12-30 第二轮：全库 review 修复）**：2026-12-30 全库代码审查的全部发现（1 Critical + 5 Important + 9 Minor）已逐项修复、配回归测试并单独提交（基线 `9a88bbf` → `2c18109`，分支 `fix/review-round`；双 `enable_sort` 配置 `zig build test` 全绿，`x86-linux` 32 位目标编译通过）。§6「优先级 3（契约对齐）」本轮全部落地；附录 A `01`/`02`/`03`/`15` 号样本 Zig 现已与官方一致（见更新后的预期表）；`13` 号（`get()` 对齐检查）按有意设计保留。
>
> | 项 | commit | 内容 |
> |---|---|---|
> | C1 | `a081c03` | deserialize 按原始 `8+N` 定位数据（§3.1 #1/#2、附录 A 01/02）；`header_size` 改存原始 `N`；测试构造同步改写补齐后长度进 `N` |
> | I1 | `7f71bb6` | serialize/deserialize 共用 `expectedByteLen`：零维张量也约束非零维乘积（官方 dev 语义），写读往返自洽 |
> | I2 | `b33ec1c` | offset 排序按 `(start,end)` 元组比较，同起点的空区间不再误报 `NonSequentialOffsets` |
> | I3 | `8a54007` | serialize 校验张量名 UTF-8（与 metadata 字符串同规则） |
> | I4 | `fd85386` | 允许空张量名 `""` 序列化（§3.1 #5、附录 A 15） |
> | I5 | `6383c1f` | `__metadata__: null` 视为无 metadata（§3.1 #3、附录 A 03）；坏 metadata 段报错归一 `InvalidMetadata` |
> | I6 | `7309142` | 边界回归测试：`MAX_HEADER_SIZE` 边界、截断 buffer、标量 shape、`\u0000` 名字、1000 维 shape |
> | M1+M3 | `bdcc87a` | serialize 输出分配补 `errdefer` 防御；清理 8 个从未使用的错误 tag（`Error` 现 14 个） |
> | M2 | `7ed0e74` | header 尺寸 u64↔usize 边界修正，32 位目标（`x86-linux`）可编译 |
> | M5 | `e90f3cf` | 序列化排序改为官方 dtype discriminant 降序（15 桶计数分区，仍 O(n) 单分配）；同尺寸 dtype（如 I64 vs F64）字节布局与官方完全一致 |
> | M8+M9 | `2c18109` | `Tensor.data` 放宽为 `[]const u8`（序列化器只拷贝字节）；移除指向私有契约的 `parse_header` 公开别名 |
> | M4+M6+M7 | `10f54ab` | `enable_sort` 措辞更正为张量排序；README 互操作声明限定（严格性对标 dev `8265111`，0.8.0 良构文件互通）；justfile `build` 配方更名 `test` |
>
> **最终复查（fresh-context reviewer）追加修复**：复查确认上述 15 项全部正确、回归测试在 `main` 上确实失败（RED 复核 10/10），另发现并修复 3 处代码边角 + 3 处文档：
>
> | 项 | commit | 内容 |
> |---|---|---|
> | 总长溢出 | `451b21f` | 序列化总数据长度累加与文件总长（`8 + padded + total`）改用检查加法，溢出报 `TensorShapeOverflow`（32 位下数个 ~2 GiB 切片可回绕） |
> | 紧凑 shape | `c18fa92` | shape 维间分隔符 `", "` → `","`，与官方 serde_json 一致；官方多维文件 load→resave 现**字节完全相同**（M5 的「字节布局一致」此前对多维 shape 因空格不成立，至此补齐） |
> | 空张量对齐 | `8800254` | `get()` 对 0 字节张量跳过对齐检查（官方返回空切片不查对齐；未补齐 N 文件可把空 F32 张量放在非对齐地址） |
> | 文档 | 本轮收尾 | `parsing-flow.md` 补本轮差异块（raw-N / discriminant / 紧凑 shape / `parseHeaderWithMetadata`）；§3.5 删除已过时的 `ParseIntError` 泄漏声明（`e6b46fa` 早已归一化）；§2.4 `Tensor.data` 对齐描述更新 |

---

## 0. 一页结论

- **性能（同机对照背景）**：10 MB（5×2 MB F32）负载、同绑逻辑核 12（`taskset -c 12`）交错 3 轮中位数下，Zig 序列化 `126.39 µs` vs Rust `191.28 µs`（**~1.5×**），反序列化 `0.685 µs` vs `1.7295 µs`（**~2.5×**）。详细口径见 [optimizations.md](./optimizations.md) 附录。
- **标准文件读取互通良好**：官方正常写出的文件（`N` 为 8 的倍数并补齐空格、15 种已支持 dtype、合法 `__metadata__`、转义/非转义名字、乱序 header、合法未知属性等）两边读取结果一致。
- **主要差异集中在三类**：
  1. **整块功能缺失**：~~`__metadata__` 只能校验不能读取/透传/写入~~（**已补齐 `f6bc4e3`/`e28a044`**）；7 种新 dtype 不支持；无张量切片（`slice.rs`）与局部惰性读取；无文件直写 `serialize_to_file` 与布局预计算 `file_layout`；无 `no_std` 模式与 `View` 数据抽象。
  2. **契约细节不一致（两边互有松紧）**：~~非 8 倍数 `N` 的定位与总长校验方式不同；`__metadata__: null` 官方收、Zig 拒；空名 `""` 两边都能读、Zig 不能序列化~~（**第二轮已落地 `a081c03`/`6383c1f`/`fd85386`**）；数据/指针未按 dtype 对齐时 `deserialize` 两边都收、但 Zig 的 `get()` 拒（有意的类型安全设计，保留）。
  3. **解析严格性差距（Zig 过松，接受官方 serde_json 拒绝的输入）**：~~tensor 内重复字段、未知属性非法 JSON、裸控制字符/非法 UTF-8、`-0`、零维非零维乘积上界~~（**已全部对齐 `7699a1b`/`b78e301`/`8e5b289`/`e6b46fa`/`90d0a3c`**）。
- **官方仓库的 Python 绑定与多框架生态**（`safe_open`、切片直读、并行加载/预取、PyTorch/NumPy/TF/JAX/MLX/Paddle 等）属于绑定层能力，本仓库作为纯 Zig 库暂不具备（见 §5）。

---

## 1. 能力总览矩阵

图例：✅ 完整支持；⚠️ 部分支持或有条件限制；❌ 不支持。

### 1.1 Rust crate 层（`safetensors`）

| 能力项 | 官方 Rust crate | 本仓库 Zig | 说明 / 位置 |
|---|:---:|:---:|---|
| 内存字节切片零拷贝反序列化 | ✅ `SafeTensors::deserialize(&[u8])` | ✅ `SafeTensorsFile.deserialize(data, allocator)` | 两边都不拷贝张量数据；Zig 借用 `data`，arena 持有解析元数据 |
| 按名字 O(1) 查 tensor | ✅ `tensor(name)`（哈希表，但每次 clone `shape`） | ✅ `get(name)`（哈希表，零堆分配，借用 `shape`） | 未找到均报 `TensorNotFound`（Zig）/ `TensorNotFound(String)`（Rust） |
| 遍历/列表辅助 API | ✅ `tensors()` / `iter()` / `names()` / `len()` / `is_empty()` | ⚠️ 公开字段 `file.tensors` / `file.index` | Zig 无同名便捷方法，但字段 `pub`（`tensors` 已按 offset 升序排序），可自行遍历 |
| 仅解析头部返回独立 `Metadata` | ✅ `SafeTensors::read_metadata` → `(usize, Metadata)` | ❌（头部解析为内部实现细节） | 原 `parse_header` 别名仅返回 `[]TensorInfo` 且丢 `__metadata__`，已移除（`2c18109`） |
| `__metadata__` 读取与查询 | ✅ `Metadata::metadata()` → `&Option<HashMap<String,String>>` | ✅ `file.metadata` + `getMetadata(key)`（`f6bc4e3`） | 键值可借用 buffer，arena 持有表结构 |
| `__metadata__` 写入/序列化携带 | ✅ `serialize(data, data_info)`（键按 `BTreeMap` 排序输出） | ✅ `serializeTensorsWithMetadata(tensors, ?Metadata, allocator)`（`e28a044`） | 键字典序输出、排最前；`serializeTensors` 委托传 `null` 保持兼容 |
| dtype 覆盖（字节对齐） | ✅ 19 种 | ⚠️ 15 种 | 缺 `C64`、`F8_E8M0`、`F8_E4M3FNUZ`、`F8_E5M2FNUZ`（`Error.UnsupportedDtype`） |
| dtype 覆盖（子字节 <8 bit） | ✅ `F4`、`F6_E2M3`、`F6_E3M2`（`bitsize()`） | ❌ | 需 `bitsize` + `MisalignedSlice` 模型（见 §2.2） |
| 张量切片 / 惰性分块迭代 | ✅ `slice.rs` 全套（见 §2.3） | ❌ | 只能拿整段 `view.data` 自行切片 |
| 内存序列化为字节 buffer | ✅ `serialize`（`Vec<u8>`） | ✅ `serializeTensors`（`[]align(8) u8`） | 排序规则一致（`e90f3cf` 起）：dtype discriminant 降序、名字字典序升序 |
| 直接流式写文件 | ✅ `serialize_to_file`（原子替换、保留权限、`F_NOCACHE`） | ❌ | Zig 只在内存拼好整文件，调用方自行写盘 |
| 预计算布局（不读张量数据） | ✅ `file_layout` → `FileLayout` | ❌ | Rust 供并行 pread / 外部写入器用 |
| 自定义输入抽象（GPU 拷回等） | ✅ `View` trait（`Cow<[u8]>` + `data_len()`） | ❌ 固定 `Tensor` 结构体 | Zig `data` 为连续内存 `[]const u8`（任意对齐，`2c18109`） |
| 独立构造并校验 `TensorView` | ✅ `TensorView::new(dtype, shape, data)` | ❌（`TensorView` 为普通结构体字段 `.info`/`.data`） | Rust 校验字节数并报 `InvalidTensorView` / `MisalignedSlice` |
| 关闭官方排序策略 | ❌（固定排序） | ✅ `-Denable_sort=false`（默认 `true`） | Zig 特有编译选项（`build.zig:14-19`） |
| `no_std`（仅 `alloc`） | ✅ `default-features = false` | ❌ 依赖 `std.Io.Writer` 等 std 接口 | `lib.rs:3,11-13`、`Cargo.toml [features]` |
| 序列化前输入尺寸一致性校验 | ⚠️ 标准 `TensorView` 安全；自定义 `View` 信任 `data_len()` | ✅ 强制 `data.len == prod(shape)*size` | Zig 还会拒绝 `Error.TensorInvalidInfo` / `TensorShapeOverflow` |

### 1.2 官方仓库生态层（Python 绑定，非 Rust crate 本身）

| 能力项 | 官方 Python 绑定（`bindings/python`） | 本仓库 Zig |
|---|:---:|---|
| `safe_open` 文件级惰性句柄（mmap / 按需 pread） | ✅ | ❌（需调用方先读入 `[]const u8`） |
| `get_slice` 局部切片直读 / `get_tensor(s)` 并行读取 | ✅ | ❌ |
| `metadata()` / `keys()` / `offset_keys()` / `get_tensor_meta()` | ✅ | ⚠️ `keys`/`offset_keys` 可用 `file.index` / `file.tensors` 替代；`metadata` 不可读 |
| 预取与流式加载：`prefetch`、`PrefetchLoader`、`TensorStream` | ✅ | ❌ |
| 框架张量直接构造（`pt`/`np`/`tf`/`jax`/`flax`/`mlx`/`paddle`）与 `device` 放置（cpu/cuda/mps 等）、DLPack | ✅ | ❌ |
| `save_file` / `load_file`（原子写文件） | ✅ | ❌ |

---

## 2. 核心功能差异详解

### 2.1 `__metadata__` 只校验、不暴露、不写入

**官方 Rust 实现：**
- `HashMetadata`（`tensor.rs:612-619`）用 `Option<UniqueMap<String>>` 接收 `__metadata__`，转成 `HashMap<String, String>` 存在 `Metadata.metadata` 字段（`tensor.rs:607`）。
- `Metadata::metadata()`（`tensor.rs:806`）暴露引用；`Serialize for Metadata`（`tensor.rs:695-698`）在写头部时把 `__metadata__` 放在第一个 entry，并用 `BTreeMap` 将键排序输出。
- `serialize(data, data_info: Option<HashMap<String, String>>)`（`tensor.rs:282-289`）与 `serialize_to_file(..., data_info, ...)` 都支持传入 metadata。
- 实测探针传入 `{"format":"pt", "z":"1", "a":"2"}`，Rust 输出头部（trim 后）为：
  ```json
  {"__metadata__":{"a":"2","format":"pt","z":"1"},"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}
  ```
  键顺序为字典序 `a, format, z`，与规范 README「This library writes `__metadata__` keys in sorted order」一致。

**Zig 当前实现：**
- `parseHeader` 遇到 `__metadata__` 时检查 `seen_metadata` 防重复段（`src/root.zig:545`）、要求值必须是 `.String`（`558`）、用 `meta_keys` 检查段内键唯一（`559-561`），但**解析完即丢弃**，未存进任何返回结构。
- `SafeTensorsFile` 字段为 `arena, header_size, tensors, index, raw_data`（`417-426`），没有 metadata 字段。
- `writeHeader`（`152-201`）只遍历张量列表，不写 `__metadata__`；`serializeTensors` 签名也没有 metadata 入参。

**实际影响：**
- PyTorch 生态常见 `"__metadata__":{"format":"pt"}`，部分下游加载器用它判断框架来源。Zig「反序列化 → `serializeTensors` 再保存」会**静默剥离**这段 metadata。
- 校验强度方面两边一致的部分：段内键重复、非 string 值、重复 `__metadata__` 段两边均拒绝（实测用例 07–09 均 `ERR`）。

### 2.2 dtype 覆盖与位宽模型

官方 `Dtype`（`tensor.rs:920-972`）共 **22 个变体**，以 `bitsize()`（`976-1001`）为准（旧 `size()` 自 0.6.0 起标记 `#[deprecated]`）。本仓库支持 15 种（`src/root.zig:34-50`）。

| 类别 | 头部字符串 | 位宽 | Rust crate `deserialize`（实测） | Zig `deserialize`（实测） |
|---|---|---:|---|---|
| 字节级·复数 | `C64` | 64 | ✅ OK | ❌ `UnsupportedDtype` |
| 字节级·MX scale | `F8_E8M0` | 8 | ✅ OK | ❌ `UnsupportedDtype` |
| 字节级·FNUZ FP8 | `F8_E4M3FNUZ` | 8 | ✅ OK | ❌ `UnsupportedDtype` |
| 字节级·FNUZ FP8 | `F8_E5M2FNUZ` | 8 | ✅ OK | ❌ `UnsupportedDtype` |
| 子字节 | `F4` | 4 | ✅ OK（`shape:[2]` 占 1 字节正常解析） | ❌ `UnsupportedDtype` |
| 子字节 | `F6_E2M3` | 6 | ✅（枚举支持，`Dtype::bitsize` 为 6） | ❌ `UnsupportedDtype` |
| 子字节 | `F6_E3M2` | 6 | ✅（同上） | ❌ `UnsupportedDtype` |

注意点：
- `Dtype` 枚举声明顺序按**对齐（alignment）升序**排列（`tensor.rs:917` 注释）。`C64` 虽为 64 bit，但与 `F64`/`I64` 同属 8 字节对齐档（排在 `F32` 之后）。按 `dtype.size()` 降序排序时，同尺寸 dtype（如 `I64` vs `F64`）的相对顺序与 Rust 的 `Dtype` discriminant 降序（`prepare` 排序键 `right.dtype().cmp(&left.dtype())`，`tensor.rs:240`）并不保证一致；本仓库自 `e90f3cf` 起直接按 discriminant 降序分桶，与官方完全一致。
- 子字节类型不是加一行 `size()` 就能支持的：Rust `Metadata::validate` 用 `nbits = bitsize * prod(shape)`、`nbits % 8 != 0` → `MisalignedSlice`（`tensor.rs:753-763`）；`TensorView::new` 同样检查 `nbits.is_multiple_of(8)`（`867-868`）；切片还要处理跨字节边界。本仓库按既有决定保持 15 种（见 [dtypes.md](./dtypes.md)）。
- 生态版本小注：官方 Python **0.8.0** 的 NumPy 后端映射表尚未包含 `F8_E8M0`（实测 `safetensors.numpy.load` 对该头部报 `KeyError: 'F8_E8M0'`，属框架 dtype 映射缺失而非头部解析失败）；本仓库 commit `8265111` 的 Rust crate 本身已支持解析 `F8_E8M0`（对应上游提交「fix(torch): load E8M0 and packed FP4 tensors from bytes」）。

### 2.3 张量切片与局部惰性读取（`slice.rs`）

官方 Rust crate 内建约 1100 行的 `slice` 模块，本仓库完全没有对应功能。

| Rust API（`slice.rs`） | 功能 |
|---|---|
| `TensorIndexer`（`102`） | `Select(usize)`（选定单下标并使该维降维）、`Narrow(Bound<usize>, Bound<usize>, NonZeroUsize)`（`start:stop:step`，`step >= 1`）；支持由整数、`Range*`、`Bound` 转换 |
| `TensorView::sliced_data(&[TensorIndexer])`（`tensor.rs:896`） | 创建 `SliceIterator<'data>` 惰性迭代器，按需逐个产出连续块 `&[u8]`（不拷贝整个张量） |
| `SliceIterator`（`319`） | 迭代器接口 + `remaining_byte_len()`（339）、`newshape()`（348） |
| `IndexOp` trait（`189`） | 支持 `tensor.slice(idx)` 与多维元组 `tensor.slice((i, j..k, ...))` 的便捷切片语法 |
| `slice_byte_ranges`（`397`） | 直接计算切片对应的原始字节区间序列 |
| `slice_layout`（`570`）→ `SliceLayout`（`515`） | 计算 `{ read: Range<usize>, shape: Vec<usize>, copies: Vec<StridedCopy> }`：先按单个连续区间 `read` 读入字节，再按 `StridedCopy`（`src, dst, width, height, src_pitch, dst_pitch`，`498`）做 strided gather 重排 |
| `MAX_SLICE_COPIES`（`556`，`16_384`） | 限制单次 `slice_layout` 的最大 `StridedCopy` 段数，超过报 `InvalidSlice::TooFragmented`，防恶意/病态索引撑爆内存 |
| `InvalidSlice`（`13`） | 细分错误：`TooManySlices`、`SliceOutOfRange`、`MisalignedSlice`（子字节切片未落在字节边界）、`UnorderedRanges`（多段区间重叠或逆序）、`TooFragmented`、`SteppedSlice`、`ShapeOverflow` |

`slice_layout` 的语义细节：`slices` 只给前导若干维，未给出的维保持完整；每维的多个 indexer 必须互不相交且递增，相邻区间自动合并；维中元素全选且未被 `Select` 降维时会尝试与内层维合并以减少拷贝段数；不支持的步长 `step != 1` 在 `slice_layout` 中报 `SteppedSlice`。这些目前都需要 Zig 使用方自己实现。

### 2.4 文件写入、布局预计算与输入抽象

1. **`serialize_to_file`（`tensor.rs:436`）对比纯内存序列化**
   - Rust `buffered_write_to_file`（`366-428`）：
     - 使用 `std::io::BufWriter::with_capacity(1024 * 1024, file)` 直接顺序写 header 和各 tensor 字节，避免在内存分配整份模型大小的 `Vec<u8>`；
     - macOS 下通过 `fcntl(fd, F_NOCACHE, 1)` 绕过页缓存（注释称约 30% 提升）；
     - 若目标文件不存在：`create_new(true)` 直接创建写入，失败时删除残留文件（`395-406`）；
     - 若目标文件已存在：在同目录创建 `tempfile::NamedTempFile`，复制原文件权限（如有），写完关闭句柄后用 `temp.persist(path)` 原子 rename 替换（`411-426`）。这样**不会在被其他进程/自身 mmap 的旧文件上原地 truncate**，也兼容不支持 rename 的对象存储挂载（新文件分支原地写）。
     - 返回写出的 `FileLayout`。
   - Zig `serializeTensors`（`src/root.zig:207-280`）：两次扫描 header（Discarding writer 计数 + fixed writer 写入）合并为**单次 `alignedAlloc` 输出 buffer**，不产生中间 header 分配，内存序列化本身很高效；但没有流式写盘/原子落盘接口。`src/root.zig:206` 也留有 `// NOTE: might make more sense to accept a writer here` 的注释。

2. **`file_layout`（`tensor.rs:328`）与 `FileLayout`（`315`）**
   - `FileLayout` 含 `header: Vec<u8>`（含 8 字节长度前缀和补齐后的 JSON 头）、`tensors: Vec<(String, Range<usize>)>`（按文件写出顺序排列的每个张量名字及其相对数据段起点的字节区间）、`data_len: usize`。
   - `prepare` 只读 `dtype()`、`shape()` 与 `data_len()`，不调用 `data()`；因此可以在不触碰张量数据的前提下预先知道文件布局，配合外部并行 I/O 或 DMA 直接往对应偏移写数据。
   - 本仓库目前无对应接口（虽然内部 `TensorInfo.data_offset` 有偏移信息，但要先完整序列化才知道排序结果，无法在不提供 `data` 的情况下预计算）。

3. **`View` trait 与 `Cow`（`tensor.rs:214-225`）**
   - Rust 只要类型实现 `View`（`dtype()`, `shape()`, `data() -> Cow<[u8]>`, `data_len()`）即可序列化：CPU 张量 `data()` 返回 `Cow::Borrowed` 零拷贝；GPU 张量可在 `data()` 内做 D2H 拷贝返回 `Cow::Owned`，而 `data_len()` 不触发拷贝就能返回字节数。
   - Zig 用固定结构体 `Tensor`，要求调用方事先把数据放在 CPU 且为连续 `[]const u8` 切片（任意对齐，`2c18109` 起放宽；序列化器只拷贝字节）；没有 trait 回调机制。

4. **`no_std`**
   - Rust crate 通过 `#[cfg_attr(not(feature = "std"), no_std)]` 与内部 `mod lib` 抽象（`lib.rs:18-39`）支持关闭 `std` 仅保留 `alloc`（此时不可用 `serialize_to_file` / `IoError`）。
   - Zig 目前 `writeHeader` 用 `std.Io.Writer`（含 `Discarding` 与 `fixed`），未针对 freestanding 环境做验证/开关。

### 2.5 本仓库做得不差或更好的点

为完整起见，以下方面是 Zig 当前实现的优势或刻意取舍：
- **序列化尺寸前置强校验**：`serializeTensors`（`src/root.zig:210-219`）在分配前对每个张量检查 `prod(shape)` 溢出并校验 `data.len == prod(shape) * dtype.size()`。Rust 的 `prepare`（`tensor.rs:247-257`）直接用 `offset + tensor.data_len()` 累加 offset、按 `tensor.data().as_ref()` 拷贝字节——对标准 `TensorView` 是安全的（`TensorView::new` 校验过），但若用户自定义的 `View` 返回不一致的 `data_len()` 与 `data().len()`，Rust 会写出 offset 与实际字节流不匹配的坏文件。
- **按名查询零分配**：Rust `tensor()`、`tensors()`、`iter()` 每次都要 `info.shape.clone()` 分配新的 `Vec<usize>`（`tensor.rs:535, 553, 578`）；Zig `get(name)` 返回的 `TensorView.info.shape` 借用 arena 切片，无任何堆分配，查找失败仅返回 `Error.TensorNotFound` 且不泄漏。
- **类型安全对齐检查**：Zig `get()` 校验数据起始虚拟地址按 `dtype.size()` 对齐（见 §3.1 #4 的取舍），调用方可用 `@alignCast(std.mem.bytesAsSlice(f32, view.data))` 安全转类型；Rust crate 返回 `&[u8]` 不检查指针对齐。
- **可选关闭排序**：`-Denable_sort=false`（默认 `true`）便于特定场景关闭序列化时的官方风格张量排序（dtype discriminant 降序、名字升序）。
- **单个分配序列化 + 借用解析**：Zig 序列化仅 1 次大 buffer 分配（外加 >64 个乱序张量时的一次索引数组分配）；反序列化所有 `shape`/`TensorInfo`/转义名/哈希表统一走非原子的 `BumpArena`（`src/root.zig:311-411`），一次 `deinit` 释放。

---

## 3. 解析与序列化行为差异（双端实测矩阵）

### 3.1 官方接受、Zig 拒绝（或读写不对称）的用例

> **第二轮更新（2026-12-30）**：#1/#2（`a081c03`）、#3（`6383c1f`）、#5（`fd85386`）已修复为与官方一致；下表「Zig 当前 HEAD 实测」列为整理时（`0801dda`）快照。#4 的 `get()` 对齐检查为有意设计，保留。

| # | 场景（构造细节） | 官方 Rust crate 实测 | 官方 Python 0.8.0 实测 | Zig 当前 HEAD 实测 | 根因与位置 | 性质判断 |
|---|---|---|---|---|---|---|
| 1 | **未补齐的非 8 倍数 `N`**：`N=54`（JSON 原文 54 字节，无尾部空格），数据 4 字节直接放在偏移 `8+54=62`，文件总长 66 | **OK**，`n=54`，`tensor("t")` 返回 `0000803f` | **OK**，`keys=['t']` | **ERR** `IncompleteBuffer` | Zig `deserialize` 计算 `padded_header_size = (header_size + 7) & ~7`（`src/root.zig:459`）并据此推 `data_section_len`（`484`）及 `get` 起点（`433`）。规范原文为「The header data **MAY** be trailing padded with whitespace (0x20)」，允许不补齐；Rust `data = &buffer[N_LEN + n..]`（`tensor.rs:522`）严格按 `8+N` 取数据 | **Zig 与规范/官方读取器不一致**，建议后续修（见 §6） |
| 2 | **`N` 写未补齐长度但数据放在补齐后位置**：JSON 长 54，`N=54`，物理上补 2 个空格到 56，数据放在 `8+56`，总长 68 | **ERR** `MetadataIncompleteBuffer`（`data_end(4) + 8 + n(54) = 66 != 68`，`tensor.rs:494`） | **ERR** `incomplete metadata, file not fully covered` | **OK**，正确读出 `data_offset [0,4]` 的数据 | 与 #1 同源：`N` 不含这 2 个空格时，官方认为尾部多出的 4 字节未被索引（防 polyglot）；Zig 把 `N` 当「未补齐的 JSON 长度」再自行补齐 | 同上；另外 Zig `file.header_size` 字段存的是**补齐后值 56**，而 Rust `read_metadata` 返回原始 `n`（注意 Zig 自己的 `serializeTensors` 在 `src/root.zig:263` 写入的是 `padded_len`，因此 Zig 自写自读往返正常，问题只出现在外部未补齐文件与测试辅助构造上） |
| 3 | **`"__metadata__": null`** | **OK**，`metadata()` 为 `None` | **OK**，正常读出 tensor | **ERR** `InvalidHeader` | Rust 字段类型为 `Option<UniqueMap<String>>`（`tensor.rs:616`），serde 对 `Option` 把 `null` 当 `None`。Zig `expectToken(.ObjectBegin)`（`src/root.zig:547`）拒绝 `.Null`，且 `expectToken` 内部固定返回 `Error.InvalidHeader`（`945`）而非 `InvalidMetadata` | Zig 更严（规范写的是 string→string map），但与官方 serde 行为不同；若非 map 报错想统一为 `InvalidMetadata` 也可顺手改 |
| 4 | **数据或基址未满足 `dtype.size()` 对齐**（两种子情况见下） | `deserialize` 和 `tensor()` 都 **OK**，返回 `&[u8]` | OK（`numpy.load` 实测正常返回字节） | `deserialize` **OK**，但 `get(name)` 返回 **`Error.UnalignedTensor`** | Zig `get` 检查 `@intFromPtr(self.raw_data.ptr) + start` 对 `info.dtype.size()` 取模（`src/root.zig:437-440`）；Rust crate 只切 `&[u8]` 从不检查指针对齐（`tensor.rs:576-580`） | **有意设计的安全差异**，非 bug。见下方说明 |
| 5 | **空张量名 `""` 序列化** | `serialize([("", view)], None)` **OK**（65 字节），`deserialize` 回读 `len=1` 成功 | 读取 `{"": ...}` **OK**（`keys=['']`） | 读取 `{"": ...}` **OK**；但 `serializeTensors` 报 **`Error.InvalidTensorName`** | Zig `writeHeader` 有 `if (tensor.name.len == 0) return Error.InvalidTensorName;`（`src/root.zig:163`）；`parseHeader` 读取时不拒空名 | **Zig 自身读写不对称**：能读进官方/合法含 `""` 名的文件，却写不回来；Rust 读写都允许 `""` |

第 4 项的两个实测子用例：
- **基址不对齐**：合法 8 字节对齐文件前加 1 个占位字节，传 `&raw[1..]`（起始地址为奇数）给解析器，tensor 为 `F32 shape=[1]`、offset `[0,4]`。两边 `deserialize` 均 OK；Rust `tensor("t")` OK，Zig `get("t")` → `UnalignedTensor`。
- **内部 offset 不对齐**：`a` 为 `U8 shape=[3]` offset `[0,3]`，`b` 为 `F32 shape=[1]` offset `[3,7]`（总长 127，`N=112`），数据区无空洞且完整覆盖。两边 `deserialize` 均 OK；Rust `tensor("b")` OK 返回 `"4567"` 的 4 字节；Zig `get("b")` → `UnalignedTensor`（`get("a")` 正常）。把 `b` 换成 `F64`、offset `[1,9]`（前置 `U8[1]`）结果相同。
- **对正常文件无影响**：只要文件本身按 dtype 大小对齐（官方 serializer 按对齐降序写且 header 8 字节补齐，天然满足）且调用方传入的 buffer 基址对齐，`get` 不会触发该错误。若未来想让 Zig 也能读取未对齐外部文件而不牺牲类型安全，可以提供不检查对齐的 `getBytes(name)`（返回 `[]const u8`）或保持 `get` 现状并在文档中写明（当前 README 已说明 `get` 按 `dtype.size()` 检查对齐）。

### 3.2 官方拒绝、Zig 接受的用例（解析严格性差距）

以下用例均确认 **官方 Rust crate 拒绝**（多例同时用 Python 0.8.0 复核一致），而 **Zig 当前 `deserialize` 返回 OK**。

| # | 类别 | 具体头部 JSON（张量名/字段值） | 官方 Rust / Python 报错要点 | Zig 实测结果 | 根因与位置 |
|---|---|---|---|---|---|
| 1a | **tensor 内重复字段** | `{"t":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}` | ERR `duplicate field dtype`（Python 同） | OK，正常解析 | `src/root.zig:594-597` 直接对 `dtype` 变量重复赋值，无「是否已赋值」检查 |
| 1b | **tensor 内重复字段且值不同** | `"dtype":"U8","dtype":"F32"`（或 `shape:[2]` 后写 `shape:[1]`，`data_offsets` 同理） | ERR `duplicate field` | OK，**后值覆盖前值**（如 `shape` 变成 `[1]`、`dtype` 变成 `F32`） | `root.zig:594-637` 同样覆盖 `shape` / `start_offset` / `end_offset`。注：serde 规范 README「Duplicate keys are disallowed」 |
| 2a | **未知属性值：数组尾逗号** | `{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":[1,]}}` | ERR `trailing comma`（Python 同） | OK | `skipValue` 的 `.ArrayBegin` 分支（`root.zig:966-981`）只按 `ArrayBegin`/`ArrayEnd` 计深度，`]` 一到深度归零就退出，不检查前一个 token 是不是 `,` |
| 2b | **未知属性值：对象尾逗号** | `"extra":{"a":1,}` | ERR（serde `IgnoredAny` 严格校验） | OK | `.ObjectBegin` 分支（`root.zig:951-965`）只数 `{}` 深度，不校验 key/value/冒号/逗号结构 |
| 2c | **未知属性值：缺冒号 / 缺逗号** | `"extra":{"a" 1}`；`"extra":{"a":1 "b":2}` | ERR（Python 同） | OK（均 OK） | 同上，`nextToken` 取出 `.String`、`.Number` 后落入 `else => {}` 被忽略 |
| 2d | **未知属性值：非法数字字面量** | `"extra":1.2.3` | ERR（serde_json 数字语法检查） | OK | `JsonScanner` 的 `.Number` 扫描贪婪接受 `0-9 . e E + -` 任意组合（`root.zig:909-921`）。已知字段有 `parseJsonUint` 调 `parseInt` 把关会拒，未知字段 `skipValue` 落入 `else => {}` 不检查 |
| 3a | **字符串含未转义裸 Tab `\x09`** | 名字字节为 `61 09 62`（即 `"a<TAB>b"`，JSON 语法不允许裸 `0x09`） | ERR `control character (\u0000-\u001F) found while parsing a string`（Python 同） | OK，`TensorInfo.name` 为含裸 `\t` 的 3 字节 | `JsonScanner` 字符串循环（`root.zig:863-875`）只找闭合 `"`（处理反斜杠奇偶），不拒绝 `< 0x20` 的字节 |
| 3b | **字符串含未转义裸换行 `\x0A` / NUL `\x00`** | 名字字节 `61 0a 62` / `61 00 62` | ERR `control character` | OK，原样保留在名字里 | 同上 |
| 4 | **头部含非法 UTF-8 字节** | 名字字节 `61 ff 62`（`0xFF` 非合法 UTF-8） | ERR `InvalidHeader(utf8)`（Python 报 `invalid utf-8 sequence of 1 bytes`） | OK，`TensorInfo.name` 含 `0xFF` | Rust `read_metadata` 先 `core::str::from_utf8(header_bytes)`（`tensor.rs:489`）校验整个头部；Zig 不校验 UTF-8，且无 `\` 的名字 `unescapeOrBorrow` 直接借用原始字节（`root.zig:714-717`），后续 `serializeTensors` 也会把 `0xFF` 原样写进 JSON |
| 5a | **无符号整数 `-0`（shape）** | `{"t":{"dtype":"F32","shape":[-0],"data_offsets":[0,0]}}` | ERR `invalid type: floating point -0.0, expected usize`（Python 同） | OK，`shape=[0]`（空张量） | serde_json 为保留 IEEE `-0.0` 把 `-0` 解析为浮点，拒绝反序列化进 `usize`；Zig `std.fmt.parseInt(usize, "-0", 10)` 返回 `0`（`root.zig:517-520`） |
| 5b | **无符号整数 `-0`（data_offsets）** | `"data_offsets":[-0,4]`（`shape:[1]`） | ERR 同上 | OK，等价于 `[0,4]` 解析 | 同上 |
| 6a | **零维张量的非零维位宽乘积溢出** | `F32, shape=[0, 4611686018427387904]`（`2^62`），offsets `[0,0]` | ERR `ValidationOverflow`（Python 拒绝，numpy 后端报 array size 超限） | OK，当作 0 字节空张量 | Rust 注释「Bound non-zero dims even when a zero dim makes the tensor empty: consumers still derive strides from them」，从 `dtype.bitsize()`（32）起 `try_fold` `checked_mul` 所有非零维（`tensor.rs:753-758`），`32 * 2^62` 溢出即拒。Zig 从 `n=1` 起乘非零维，`has_zero` 时跳过 `* dtype.size()`（`root.zig:487-496`），`1 * 2^62` 未溢出故通过 |
| 6b | **同上极端值 `u64::MAX`** | `F32, shape=[0, 18446744073709551615]`，offsets `[0,0]` | ERR `ValidationOverflow` | OK | 同上（`u64::MAX` 作为单个 `usize` 未溢出，但若再乘 `dtype.size()` 或乘其他大数就溢出——后者见 §3.3 一致拒绝项） |

补充：这些宽松项在序列化侧的连带风险是「读进来再原样 `serializeTensors` 写出，可能输出官方 Rust/Python 读不回的文件」。例如名字里含裸 `0x00`/`\t` 或非法 UTF-8 字节时，`writeHeader`（`src/root.zig:164-181`）只对 `<0x20` 转义（会转成 `\u0000`，反而在重写后变合法了）并对 `>=0x20` 的字节原样写出——因此**非法 UTF-8 字节重写后仍是非法 UTF-8**，官方读取器会拒绝。

### 3.3 两边行为一致的场景（已验证，无需担心回归）

| 场景 | Rust crate | Zig |
|---|:---:|:---:|
| 标准 8 字节补齐 header + 单/多 tensor（15 种 dtype） | OK | OK（数据切片字节完全一致） |
| 正常 `__metadata__`（string→string map，任意位置如放在 tensor 之后） | OK，`Some(map)` | OK（仅不暴露内容） |
| `__metadata__` 为空 `{}` | OK（`Some({})`，`metadata()` 打印为 `[]`） | OK |
| `__metadata__` 内键重复 / `__metadata__` 段出现两次 / 值为非 string（如数字 `1`） | ERR | ERR（Zig 报 `Error.InvalidMetadata`） |
| 外层张量名重复 | ERR | ERR（`Error.DuplicateTensorName`） |
| `shape` 或 `data_offsets` 内前导零 `[01]`、浮点 `[0.0,4.0]`、尾随逗号（根对象/张量内/shape 内）、`+0` 加号数字、根对象后多余垃圾、张量内 `,}` 尾逗号 | ERR | ERR（拒绝一致；错误 tag 各异，见 §3.5） |
| 合法未知属性（嵌套对象/数组、字符串内含 `,` 或括号、`null` 值、科学计数法数值如未知字段里 `1e3`） | OK，正常跳过 | OK，正常跳过 |
| 未知属性对象内部重复键 `"extra":{"a":1,"a":2}` | OK（serde `IgnoredAny` 不对任意 map 查重） | OK |
| 合法 JSON 转义：代理对 `\ud83d\udd25`（→ UTF-8 `f0 9f 94 a5` 即 `🔥`）、`\/` → `/`、`\uXXXX`、孤立代理（lone surrogate）拒绝 | OK / ERR | 行为一致（代理对解码结果字节完全相同） |
| JSON 头部首个 `{` 之前有前导空白（空格/换行） | OK | OK |
| 头部 tensor 条目顺序乱序（`b` 的 offset 在前、`a` 在后） | OK，按 offset 排序后再校验连续性与返回 | OK，按 offset 排序（`root.zig:685-687`），`file.tensors` 与 `get` 结果一致 |
| `shape` 含 0 维且其余维乘积在「位宽 × 维数」下也溢出（如 `[0, 9223372036854775807, 3]`） | ERR `ValidationOverflow` | ERR `Error.TensorShapeOverflow` |
| `data_offsets` 数组长度不是 2（如 3 个元素）、`start > end`、非连续有空洞、数据区未覆盖到 EOF、header > 100 MB、buffer < 8 字节 | ERR | ERR |
| 未知 dtype 字符串（如 `"FOO"`）或不支持的 dtype | ERR（未知串 serde 报 unknown variant） | ERR（`Error.UnsupportedDtype`；不支持的新官方 dtype 也是这个错，与官方区分方式不同但同属拒绝） |

### 3.4 序列化传入重复名字：两边都失败，但方式不同

对同一个输入 `serialize([("a", v), ("a", v)], None)`（`v` 为 `U8 shape=[1]` 1 字节数据）：
- **官方 Rust**：`Metadata::new`（`tensor.rs:721-724`）不做重名检查，直接 `index_map.insert(k, index)` 覆盖；随后 `Metadata::serialize`（`687-690`）执行 `let mut names = vec![""; self.index_map.len()]; for (name, &index) in &self.index_map { names[index] = name; }`，此时 `names.len() == 1` 而第二个元素的 `index == 1`，**实测直接 panic**：`index out of bounds: the len is 1 but the index is 1`（`tensor.rs:689`，进程退出码 101）。这是官方 crate 自身的一个边界 bug。
- **Zig**：`serializeTensors` 不查输入重名，正常返回 122 字节 buffer（JSON 里有两个 `"a"` 键）；对该 buffer 调用 `deserialize` 时报 `Error.DuplicateTensorName`（返回的 buffer 双方都无法读回）。
- **结论**：两边都不接受重名输入作为合法文件，只是 Rust 立即 panic，Zig 延迟到读取时报错。若未来收紧，Zig 在 `serializeTensors` 前置查重并返回 `Error.DuplicateTensorName` 最干净。

### 3.5 错误模型差异（报错分类方式）

- **官方 Rust**：统一错误枚举 `SafeTensorError`（`tensor.rs:18-52`），区分 `InvalidHeader(Utf8Error)`（UTF-8 错误）、`InvalidHeaderDeserialization(serde_json::Error)`（JSON/字段/查重错误）、`HeaderTooLarge`、`HeaderTooSmall`、`InvalidHeaderLength`、`TensorNotFound(String)`（携带张量名）、`InvalidOffset(String)`（携带张量名）、`TensorInvalidInfo`、`MetadataIncompleteBuffer`、`ValidationOverflow`、`MisalignedSlice`、`InvalidTensorView`、I/O `IoError` 等，且实现了 `Display`/`std::error::Error` 便于格式化链式错误原因。
- **Zig**：自定义 `pub const Error` 现共 14 个 tag（第二轮 `bdcc87a` 清理了 8 个从未使用的 tag），粒度偏向程序判断（如区分 `DuplicateTensorName`、`NonSequentialOffsets`、`UnalignedTensor` 等，比 Rust 的 `InvalidOffset(String)`/`MetadataIncompleteBuffer` 更细）。`parseJsonUint` 自 `e6b46fa` 起把所有解析错误 `catch return Error.InvalidHeader` 归一化（如 `"data_offsets":[0.0,4.0]` 现返回 `InvalidHeader`），`deserialize` 的推断错误集不再泄漏 `std.fmt.ParseIntError`；仍可能返回 `OutOfMemory`。
  - 调用方写 `catch |err| switch (err) { error.InvalidHeader => ..., ... }` 即可覆盖全部解析错误，无需再单独处理 `InvalidCharacter` / `Overflow`。

---

## 4. Rust ↔ Zig 公开 API 对照速查

| 官方 Rust API | 本仓库 Zig 对应 | 备注 |
|---|---|---|
| `Dtype::{...}`（22 个） / `Dtype::bitsize()` / `Dtype::size()`(已弃用) / `Display` | `Dtype`（15 个）/ `dtype.size()` / `dtype.toString()` / `Dtype.fromString(str)`（别名 `from_string`/`to_string`） | Zig 无独立 `bitsize()`；非支持 dtype 的 `fromString` 报 `UnsupportedDtype` |
| `SafeTensors::deserialize(&buf)` | `SafeTensorsFile.deserialize(buf, allocator)` | Zig 额外需要分配器持有元数据（`BumpArena`），调用方 `defer file.deinit()` |
| `SafeTensors::read_metadata(&buf) -> (usize, Metadata)` | 无直接对应（`SafeTensorsFile.deserialize` 内部完成全部工作） | 原 `parse_header` 别名（私有契约、丢 `__metadata__`）已移除（`2c18109`），无公开独立头部解析入口 |
| `st.tensor(name) -> Result<TensorView>` | `file.get(name) -> !TensorView` | 返回内容均为借用视图；Zig 额外在 `get` 时做越界（`IncompleteBuffer`）与对齐（`UnalignedTensor`）检查 |
| `st.tensors()` / `st.iter()` / `st.names()` | 遍历 `file.tensors`（`[]TensorInfo`，含 `.name`）或 `file.index` | `file.tensors` 顺序为 data_offset 升序；Rust `iter()` 按内部 `index_map`（按 offset 排好序后的 `Vec` 索引）顺序迭代 |
| `st.len()` / `st.is_empty()` | `file.tensors.len` / `file.tensors.len == 0` | 直接读公开字段 |
| `Metadata::info(name)` / `tensors()` / `offset_keys()` / `data_len()` / `metadata()` | `file.index.get(name)` → 下标 → `file.tensors[i]` / 遍历 `file.tensors` / 最后元素 `.data_offset.end`（或累加校验值）/ ❌ | Zig `TensorInfo.data_offset` 字段名对应 Rust `data_offsets: (usize, usize)`（Zig 为 `.start`/`.end` 结构体） |
| `TensorView::new(dtype, shape, data)` | 无构造函数，直接字面量 `TensorView{ .info = ..., .data = ... }` | 注意 Zig `TensorView` 是给读取视图用的（带 `.info`），序列化入参用的是另一个结构体 `Tensor`（`.name, .dtype, .shape, .data`）——两套结构体类型不同 |
| `tv.dtype()` / `tv.shape()` / `tv.data()` | `tv.info.dtype` / `tv.info.shape` / `tv.data` | 字段访问替代 getter |
| `tv.sliced_data(&[...])` / `IndexOp::slice` | ❌ 无 | 见 §2.3 |
| `View` trait（自定义类型实现后可传入 `serialize*`） | `Tensor` 结构体（值类型列表 `[]const Tensor`） | Zig `Tensor.data` 为 `[]const u8`（任意对齐，`2c18109`） |
| `serialize(data, data_info)` | `serializeTensors(tensors, allocator)`（别名 `serialize_tensors`） | Zig 无 `data_info` 参数 |
| `serialize_to_file(data, data_info, path) -> FileLayout` | ❌ | 见 §2.4 |
| `file_layout(data, data_info) -> FileLayout` | ❌ | 见 §2.4 |

---

## 5. 与官方 Python 绑定/生态的边界说明

对比时建议区分两个层次，避免把「语言绑定生态差异」误当成「格式规范未对齐」：

1. **格式规范与 Rust crate 核心语义**：这才是本仓库应当对标的范围（本文 §1.1、§2、§3）。
2. **官方 Python 包生态（`bindings/python` + `py_src/safetensors`）**：
   - 底层用 PyO3 把 Rust `SafeTensors` 封装成 `safe_open` 句柄：通过 mmap 或 pread 惰性读文件，`get_tensor(name)` 时按名字构造框架张量（零拷贝借内存或拷到指定 device）；`get_slice(name)` 返回 `PySafeSlice` 支持 NumPy 风格切片下标（`__getitem__`），直接调用 Rust 切片逻辑只读取所需字节。
   - 近期版本还加入了 `PrefetchLoader`、`TensorStream`、多线程并行加载（如 PyTorch 预读）与 `prefetch` 接口（见 `bindings/python/src/lib.rs` 公开方法）。
   - 框架转换支持 6 类后端（`lib.rs:624-637`）：`pt`/`torch`/`pytorch` → PyTorch，`np`/`numpy` → NumPy，`tf`/`tensorflow` → TensorFlow，`jax`/`flax` → JAX/Flax，`mlx` → MLX，`paddle` → Paddle；并处理 `device` 放置与 DLPack。
   - Zig 项目定位是为 Zig 侧（README 提及 Zigrad 生态）提供纯 Zig 的 safetensors 读写库，不包含 Python/C ABI 导出、GPU 运行时管理或第三方张量框架绑定。若未来要接入 C/Python 或特定深度学习框架，属于独立的新增工程，而非对齐 Rust crate 的前置条件。

---

## 6. 若后续收敛差异的建议顺序（仅方案，未实施）

以下按「投入小、收益直接、风险可控」排序，每项独立提交并配回归测试（符合仓库既有工作流）：

### 优先级 1：metadata 读写互通（补齐最重要的实用功能缺口）【已落地 `f6bc4e3` + `e28a044`】
- **读侧**：在 `parseHeader` 把 `__metadata__` 解析结果存入 arena 分配的字符串对切片（键值都已 `unescapeDupe` 进 arena；`meta_keys` 哈希表仅用于查重），`SafeTensorsFile` 新增 `metadata` 字段（如 `[]const MetaEntry` 或 `StringHashMapUnmanaged([]const u8)` 加只读查询 `getMetadata(key)`），随 `deinit` 统一释放。
- **写侧**：为保持现有 Zigrad 调用兼容，**不改 `serializeTensors(tensors, allocator)` 原签名**，而是新增 `serializeTensorsWithMetadata(tensors, metadata_opt, allocator)`（原函数委托给它传 `null`）。`writeHeader` 在写 tensor 前写 `__metadata__`（键排序对齐官方习惯），计入 Pass 1 长度统计；同时序列化前校验 metadata 键不含特殊冲突（`__metadata__` 键本身在 map 内只是普通字符串键，无冲突；张量名若叫 `"__metadata__"` 需注意与官方一致——官方把 `"__metadata__"` 视为保留键，本仓库也建议序列化时拒绝张量名为 `"__metadata__"` 并报 `InvalidTensorName`）。
  - *注*：当前 `parseHeader` 把 `"__metadata__"` 当保留键处理，因此外部文件也不可能有名为 `"__metadata__"` 的 tensor 被读出；但 `serializeTensors` 目前**允许**用户传入 `name = "__metadata__"`，生成的文件 `deserialize` 会把它当 metadata 段解析并报错/行为异常——这是现有实现里顺带发现的一个小隐患，做优先级 1 时值得一并加测试与拒绝分支。

### 优先级 2：解析严格性与 serde_json 对齐（小改动 + 定向回归测试）【已落地，逐项 commit 见下】
1. **tensor 内已知字段查重**【`7699a1b`】：`dtype`/`shape` 本来就用 `?T = null` 表示，解析前先判 `if (dtype != null) return Error.InvalidHeader;`（`shape` 同理）；`start_offset`/`end_offset` 同理（或引入 `seen_offsets` bool）。*实测采用各已知字段分支内直接判 null 的写法（合并条件 + 冷分支查重的变体 A/B 更慢，已弃用）。*
2. **拒绝 `-0`**【`e6b46fa`】：`parseJsonUint` 开头加 `if (s.len == 0 or s[0] == '-') return Error.InvalidHeader;`（`JsonScanner` 的 `.Number` 首字符只可能是 `'0'..'9'` 或 `'-'`，长度也必 > 0），同时把所有 `parseInt` 错误 `catch return Error.InvalidHeader` 归一化，消除 §3.5 的 `InvalidCharacter`/`Overflow` 泄漏。
3. **字符串控制字符 + UTF-8 校验**【`8e5b289`】：
   - `JsonScanner` 字符串扫描循环遇到裸控制字符直接 `return Error.InvalidHeader`（`\t/\n/\r` 在字符串内同样非法，仅字符串外作 JSON 空白合法）；
   - `parseHeaderWithMetadata` 入口先做一次 `isValidHeaderText`（`std.unicode.utf8ValidateSlice` 的 SIMD ASCII 快路径 + SIMD 控制字符扫描），失败返回 `Error.InvalidHeader`，既对齐 Rust `from_utf8`，也让借用名保证是合法 UTF-8。*实测：手写逐字节 UTF-8 校验比 std SIMD 版慢 ~25%，故采用 std + SIMD 控制字符扫描。*
4. **`skipValue` 严格化**【`b78e301`】：改为真正按 JSON value 语法迭代跳过（括号栈 `BracketStack`：64 层内用单个 `u64` 位掩码零分配，更深溢出到 arena；状态机 `expect_key` / `expect_value` / `expect_colon` / `after_value`），字符串走 scanner 的字符串 token 并校验转义/代理对/控制字符，数字 token 对内容做一次轻量 JSON number 语法检查（`-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?`，无需浮点解析，纯游标扫描）。保持迭代不递归（延续 `e372815` 防深嵌套栈溢出 DoS 的性质，100000 层嵌套测试通过）。
5. **零维非零维位宽上界对齐官方**【`90d0a3c`】：`deserialize` 校验循环把 `n` 的初值从 `1` 改为 `t.dtype.size()`（即使 `has_zero` 也对非零维做 `checked_mul`）——完全等价于 Rust `bitsize().checked_mul` 折叠语义，几行代码即可。

### 优先级 3：读写契约对齐的小决策【第二轮已全部落地：`a081c03`/`fd85386`/`6383c1f`，另含 I1/I2/M5 的 `7f71bb6`/`b33ec1c`/`e90f3cf`】
- **非 8 倍数 `N` 的处理**（§3.1 #1/#2）【已落地 `a081c03`，按下述官方语义实现，三处测试构造同步修正】：
  - 若对齐官方与规范「MAY pad」语义：数据段起点改为 `8 + header_size`，`data_section_len = data.len - (8 + header_size)`，总长严格等于 `8 + N + data_end`；`file.header_size` 改存原始 `N`（而非 `padded_header_size`）。`get` 里的起点计算相应变为 `data_offset.start + 8 + self.header_size`。
  - 影响面：官方标准文件 `N % 8 == 0` 完全不受影响；`padded_header_size` 变量在 `deserialize` 中不再需要（注意现有测试构造里写的 `N` 是未补齐的 `header.len` 而数据放在 `8 + padded`：`testBuffer`（`src/root.zig:988-997`，被 30 余处测试调用）在 `991` 行把 `header.len` 写进了 `N`，却在 `994` 行把数据放在 `8+padded`；此外 `src/root.zig:1425`（unaligned u8 测试）与 `src/root.zig:1738`（unknown properties 测试）两处手工构造也是同样写法。这说明**仓库现有测试辅助构造本身就按「`N` = 未补齐长度、数据在 `8+ceil8(N)`」构造**，与 Zig 的 `ceil8(N)` 读取假设互为因果。改优先级 3 时需要同步把这三处的 `N` 改为写 `padded`/`padded_header_size` 并回归全部测试）。这是落地前必须注意的关键细节。
- **空名 `""` 序列化**【已落地 `fd85386`】：去掉 `writeHeader` 的空名 `InvalidTensorName` 分支即与官方一致（读取两边本来就都支持 `""`）；保留名 `"__metadata__"` 仍拒绝。
- **`"__metadata__": null`**【已落地 `6383c1f`】：`__metadata__` 分支先 `peek()`，为 `.Null` 时消费并视为无 metadata（重复出现仍报 `InvalidMetadata`）；非 map 值的报错也已从 `InvalidHeader` 归一为 `Error.InvalidMetadata`。
- **重复名字序列化前置报错**【已落地 `5b4be64`，虽列于优先级 3 但属核心包第 8 项】：把下标**按名排序**使重名必相邻（与 dtype、输入顺序无关），查重后再对该名字序做**稳定 O(n) 计数分区**得到官方输出序（初版按尺寸分桶，`e90f3cf` 起改为按 dtype discriminant 分桶：discriminant 降序、名升序，同尺寸 dtype 的相对顺序也与官方一致），全程只做一次比较排序；重名返回 `Error.DuplicateTensorName`，避免返回读不回的 buffer。*注 1：仅对最终输出序做相邻查重的写法不完备——会漏检非相邻/跨 dtype 重名，且 `enable_sort=false` 时全漏，已弃用。注 2：官方 Rust `serialize` 对重复输入名实际会 panic（`Metadata::new` 越界），Zig 返回干净错误，比官方更安全。*
- **`get()` 对齐检查**：保留（保障 `bytesAsSlice` 类型安全），如需兼容外部未对齐文件可另加 `getBytes(name)` 不做对齐检查。

### 优先级 4：较大的独立功能扩展（按需求单独立项）
- 字节级 4 种新 dtype（`C64`、`F8_E8M0`、`F8_E4M3FNUZ`、`F8_E5M2FNUZ`）：只改 `Dtype` 枚举、`size`、`toString`、`fromString` 的 `packKey` 分支与测试（`docs/dtypes.md` §5 已验证 `packKey` 加这 4 种后仍 ~1.4 ns/次）。`C64` 大小 8 字节与 `F64`/`I64`/`U64` 同档；注意自 `e90f3cf` 起序列化按 discriminant 分桶，新增 dtype 时枚举声明位置必须与官方相对顺序一致（Rust `Dtype` 枚举里 `C64` 在 `F64` 前）。子字节 3 种涉及 `bitsize` 和字节边界模型，工作量大得多，可继续不做。
- 张量切片（对标 `TensorIndexer` / `SliceIterator` / `slice_layout`）：纯 Zig 实现不依赖外部框架，适合后续作为独立模块（如 `src/slice.zig`）。
- 流式写文件与布局预计算（对标 `serialize_to_file` / `file_layout`）：定义公开的 layout 结构，抽出 `prepareHeader` 复用现有排序与 header 写入，支持输出到 `std.Io.Writer` / 文件句柄（带原子临时文件替换逻辑）。
- `View` 回调式输入 / 惰性 `read_metadata` 独立接口：属于 API 形态演进，视 Zigrad 上游使用需求决定。

---

## 附录 A：可复现的分歧样本十六进制字节

下面每个条目给出完整文件字节的十六进制字符串（小端 `u64` 长度前缀 + header + 数据段）。保存为 `.bin` 后：
- Rust 侧：`safetensors::SafeTensors::deserialize(&bytes)`；
- Zig 侧：`SafeTensorsFile.deserialize(bytes, allocator)`（随后对每个名字调 `get`）；
- Python 侧：`safetensors.numpy.load(bytes)`（注意部分官方 dtype 可能卡在 Python 框架映射而非头部解析，本文交叉验证均选用了 `U8`/`F32` 等 Python 认识的 dtype）。

生成文件示例：

```python
import binascii
cases = {
    "01_N54_unpadded": "36000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d0000803f",
    "02_N54_data_at_56": "36000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d20200000803f",
    "03_metadata_null": "50000000000000007b225f5f6d657461646174615f5f223a6e756c6c2c2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d20202020202031323334",
    "04_dup_dtype_same": "48000000000000007b2274223a7b226474797065223a22463332222c226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d2020202031323334",
    "05_dup_shape_overwrite": "48000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b325d2c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d7d7d20202020202031323334",
    "06_unknown_arr_trailing_comma": "48000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d2c226578747261223a5b312c5d7d7d202020202031323334",
    "07_unknown_missing_colon": "48000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d2c226578747261223a7b22612220317d7d7d202031323334",
    "08_unknown_invalid_number": "48000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c345d2c226578747261223a312e322e337d7d2020202031323334",
    "09_raw_tab_in_name": "38000000000000007b22610962223a7b226474797065223a225538222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c315d7d7d2031",
    "10_raw_nul_in_name": "38000000000000007b22610062223a7b226474797065223a225538222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c315d7d7d2031",
    "11_invalid_utf8_in_name": "38000000000000007b2261ff62223a7b226474797065223a225538222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c315d7d7d2031",
    "12_neg_zero_shape": "38000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b2d305d2c22646174615f6f666673657473223a5b302c305d7d7d20",
    "13_inner_unaligned_f32": "70000000000000007b2261223a7b226474797065223a225538222c227368617065223a5b335d2c22646174615f6f666673657473223a5b302c335d7d2c2262223a7b226474797065223a22463332222c227368617065223a5b315d2c22646174615f6f666673657473223a5b332c375d7d7d20202020202031323334353637",
    "14_zero_dim_2pow62": "50000000000000007b2274223a7b226474797065223a22463332222c227368617065223a5b302c343631313638363031383432373338373930345d2c22646174615f6f666673657473223a5b302c305d7d7d202020202020",
    "15_empty_name": "38000000000000007b22223a7b226474797065223a225538222c227368617065223a5b315d2c22646174615f6f666673657473223a5b302c315d7d7d2020202031",
}
for name, h in cases.items():
    raw = binascii.unhexlify(h)
    open(name + ".safetensors", "wb").write(raw)
```

逐项预期结果（均已在本次整理时实测通过核对）：

| 样本名 | 官方 Rust `SafeTensors::deserialize` / `tensor()` | 官方 Python 0.8.0 `numpy.load` | Zig `deserialize` / `get()` |
|---|---|---|---|
| `01_N54_unpadded` | OK，`tensor("t")` 读到 `0000803f` | OK | ~~ERR `IncompleteBuffer`~~ **OK，读到 `0000803f`**（`a081c03`；数据地址需 4 对齐，见回归测试） |
| `02_N54_data_at_56` | ERR `MetadataIncompleteBuffer` | ERR `incomplete metadata, file not fully covered` | ~~OK，`tensor` 数据为 `0000803f`~~ **ERR `IncompleteBuffer`**（`a081c03`） |
| `03_metadata_null` | OK，`metadata()` 为 `None` | OK | ~~ERR `InvalidHeader`~~ **OK，metadata 为空**（`6383c1f`） |
| `04_dup_dtype_same` | ERR `InvalidHeaderDeserialization`（duplicate field） | ERR（duplicate field `dtype`） | ~~OK~~ **ERR `InvalidHeader`**（`7699a1b`） |
| `05_dup_shape_overwrite` | ERR（duplicate field `shape`） | ERR | ~~OK，最终 `shape` 被覆盖为 `[1]`~~ **ERR `InvalidHeader`**（`7699a1b`） |
| `06_unknown_arr_trailing_comma` | ERR（trailing comma） | ERR | ~~OK~~ **ERR `InvalidHeader`**（`b78e301`） |
| `07_unknown_missing_colon` | ERR | ERR | ~~OK~~ **ERR `InvalidHeader`**（`b78e301`） |
| `08_unknown_invalid_number` | ERR | ERR | ~~OK~~ **ERR `InvalidHeader`**（`b78e301`） |
| `09_raw_tab_in_name` | ERR（control character） | ERR | ~~OK，名字含 `0x09`~~ **ERR `InvalidHeader`**（`8e5b289`） |
| `10_raw_nul_in_name` | ERR（control character） | ERR（同族 JSON 语法错误） | ~~OK，名字含 `0x00`~~ **ERR `InvalidHeader`**（`8e5b289`） |
| `11_invalid_utf8_in_name` | ERR `InvalidHeader(utf8)` | ERR `invalid utf-8 sequence` | ~~OK，名字含 `0xFF`~~ **ERR `InvalidHeader`**（`8e5b289`） |
| `12_neg_zero_shape` | ERR（`-0.0` 非 `usize`） | ERR | ~~OK，`shape=[0]`~~ **ERR `InvalidHeader`**（`e6b46fa`） |
| `13_inner_unaligned_f32` | OK，`tensor("b")` 成功 | OK（`numpy.load` 实测返回 `34353637`） | `deserialize` OK，`get("a")` OK，`get("b")` ERR `UnalignedTensor`（有意保留 `get()` 对齐检查；空张量跳过检查 `8800254`） |
| `14_zero_dim_2pow62` | ERR `ValidationOverflow` | ERR | ~~OK，0 字节张量~~ **ERR `TensorShapeOverflow`**（`90d0a3c`） |
| `15_empty_name` | OK | OK（`keys=['']`） | `deserialize` OK，`get("")` OK；空名序列化已允许（`fd85386`），load→re-save 往返一致 |

> 原始双端探针程序与 47 组运行日志在本次会话中保存在 `/tmp/opencode/diff_test/`（临时目录，重启后可能清除，故以上述内联十六进制为准）。

---

## 附录 B：顺带发现的 Zig 现有代码两个边角注意点（非本次新增问题）

> **更新**：两条均已处理——第 1 条的三处测试构造已随 `a081c03` 改为把补齐后长度写进 `N`（`deserialize` 同时改为按原始 `8+N` 定位）；第 2 条的保留名拒绝已落地 `e28a044`。下文为整理时快照。

1. **`testBuffer` 与 `deserialize` 对 `N` 的语义约定一致地偏离官方**：
   `src/root.zig:988-997` 的测试辅助函数写 `std.mem.writeInt(u64, buf[0..8], header.len, .little)`（`N` = 未补齐长度），同时把数据放在 `8 + padded`（补齐后位置）；`src/root.zig:1425` 与 `src/root.zig:1738` 两处手工构造的测试同样如此。相比之下，正式的 `serializeTensors` 在 `src/root.zig:263` 写入的是 `padded_len`（符合官方习惯）。若修改 `deserialize` 按 `8 + N` 定位数据，这三处测试构造都要同步改为把补齐后的长度写进 `N`（`testBuffer` 影响 30 余处调用它的测试）。
2. **张量命名为 `"__metadata__"` 时序列化与反序列化语义冲突**：
   `serializeTensors` 当前不拒绝 `tensor.name == "__metadata__"`，会写出 `"__metadata__":{"dtype":...,"shape":...,"data_offsets":...}`。但读取时 `parseHeader`（`src/root.zig:542`）把 `"__metadata__"` 优先匹配为 metadata 段，期望其 value 全是 `.String`，于是** Zig 自己序列化产出的文件在 Zig `deserialize` 里会报错**。官方 serde `HashMetadata` 同样把 `"__metadata__"` 当保留字段，但 Rust 侧若输入同名 tensor，`serde_json` 序列化会输出两个 `"__metadata__"` 键或直接撞字段。建议后续做 metadata 支持时在 `serializeTensors` 前置拒绝该保留名（`Error.InvalidTensorName`）并加测试。
