# 剩余优化空间分析（deserialize 热路径）

> 基于当前 HEAD `b761683`（Zig 0.17.0，`-O ReleaseFast`，aarch64 macOS）。
> 目的：在 [optimizations.md](./optimizations.md) 的 P0/P1/P2 全部落地之后，量化「还剩多少可榨的空间」，并给出按性价比排序的候选。
> 方法：**删组件探针**——把 deserialize 的某个组件临时删掉（得到不正确的变体，仅用于测成本），对比耗时差即为该组件的真实占比。
> 探针代码在仓库外 `~/workspace/scratch-opt/`（`stz_*.zig` + `bench.zig`），未污染 `src/`。

## 1. 背景：清单已基本清空

[optimizations.md](./optimizations.md) 记录 P0 正确性、P1 性能、P2 工程**全部落地**：单次分配序列化、pdq 排序、BumpArena、O(1) 名字索引、packed dtype 分发等。其文末的 parse 剖析也已踩过一轮点，并**证伪**了几个方向（见 §5）。

本次在当前 HEAD 上重新量化剩余空间，结论与之一致：**低垂果实已摘完，安全且保行为的确定收益只剩个位数 %。**

## 2. 测量方法

- 负载：`serializeTensors` 生成 N 个 F32 张量（名字 `model.layers.{i}.self_attn.q_proj.weight`，各 16B 数据），N = 1000 / 10000。
- 计时：`deserialize + deinit` 全计入，后端用 `c_allocator`（与 optimizations.md 的严格口径一致），预热后采样，报 min / avg。
- 变体（每个只删一个组件，**不是正确代码**，仅测成本）：
  - `borrow`：无反斜杠的名字不 dupe，直接借用 header 切片；
  - `noindex`：跳过 name→下标 哈希表建表；
  - `novalid`：跳过数据段校验遍历；
  - `floor`：以上三者全删；
  - `prealloc`：**保行为**，建表前 `index.ensureTotalCapacity(tensors.len)` 一次预分配。
- 噪声说明：10000 张量的 `avg` 受 OS 调度影响明显（单次曾见 cur avg 2279µs 的离群），故**以 min 为主要依据**，avg 仅作参考；下表给的是多轮复跑的区间。

## 3. 剩余成本拆解

| 剩余组件 | 1000 张量 | 10000 张量 | 能否动 |
|---|---|---|---|
| **名字索引建表** | ~11–15% | ~15–20% | 规范要求查重 + O(1) `get()`，**不能删**，只能优化 |
| **名字 dupe 拷贝** | ~6–8% | ~8–12% | 可改零拷贝，但动所有权语义 |
| 数据段校验 | ~0–3% | ~0–3% | 已经很便宜，**别动** |
| 扫描/解析循环本身 | 其余 ~120ns/张量 | 同 | 结构性地板，见 §4.3 |

读法：`floor`（删掉索引+dupe+校验）后仍剩 ~117–120µs/1000 张量，即**扫描/解析循环本身约 120ns/张量**，这是不动结构就碰不到的地板。索引是剩余最大单项，但它由规范强制（重复名检测）且支撑 O(1) `get()`，无法移除。

## 4. 三个候选（按性价比排序）

### 4.1 索引预分配 —— 安全、保行为、一行 ✅ 已落地

现状：`index` 边插边扩容，触发多次 rehash。
改动：建表前一次 `try index.ensureTotalCapacity(a, tensors.len);`（`ensureTotalCapacity` 收 `usize`，无需 cast）。

**收益随张量数放大**（交错 A/B，每轮 cur/real 交替各测一次抵消漂移，取 min/中位数，3 轮复跑）：

| 规模 | saved(min) | saved(median) | 结论 |
|---|---|---|---|
| 1000 张量 | ~0–2% | ~0.6–1.8% | 绝对值 ~1µs，贴噪声地板，基本可忽略 |
| 10000 张量 | ~7–12% | **~6–8%** | 实打实，稳定 |

- 机理：不预分配时扩容要把已有条目重新哈希搬移（累计 ~n 次额外插入）；小表在缓存内 rehash 便宜，大表超缓存后 rehash + BumpArena 死表累积变贵，故**大头部收益显著**——正命中「大头部才值得投入」的场景。
- 索引大头仍是**每个名字的 Wyhash 哈希**，预分配只省扩容那部分，别期望吃掉整个索引成本。
- 保行为、无 API / 生命周期变化。已配回归测试 `name index resolves every tensor at large scale`（1000 张量逐个 `get()` 命中 + `index.count()`），`zig build test` 与 `-Denable_sort=false` 均 34 全绿。
- 注：早期「~3–5%」为高噪声下的粗估，已被上表交错 A/B 的稳健数据取代。

### 4.2 名字零拷贝（borrow）—— ✅ 已落地 `a1114ad`（契约变更已批准）

无反斜杠的名字不 dupe、直接借用 header 切片；含转义的名字仍走 `unescapeDupe` 解码分配（混合方案，常见情况受益）。

- 收益比预分配大（探针估计 1000 张量 ~6–8%，10000 张量 min ~8–12%；**实测见下表**，低于探针估计——探针基线未含 §4.1 预分配）。
- 代价：`TensorInfo.name` 从「arena 持有」变为「借用调用方 buffer」。与 `raw_data` 既有的借用语义**一致**（buffer 释放后所有视图本就失效），但属**所有权契约变更**：调用方无法区分借用/拷贝，契约统一为「所有名字一律视为借用 buffer」。README / parsing-flow / 代码注释已同步。
- 适合「加载后只读、buffer 生命周期明确覆盖使用期」的场景。方案 A（直接改契约）经批准落地；opt-in 双 API（方案 B）否决。
- 新增回归测试 `deserialize borrows escape-free names from the input buffer`：无转义名指针必须落在输入 buffer 内、转义名解码正确且指针在 buffer 外；双分支全量测试全绿。

**本机实测（aarch64 macOS，Zig 0.17.0 ReleaseFast，c_allocator，deserialize+deinit 全计入，交错 A/B 3 轮，`~/workspace/scratch-opt/ab_names.zig`，基线 `347d849` vs `a1114ad`）：**

| 规模 | saved(min) 三轮 | saved(median) 三轮 |
|---|---|---|
| 1000 张量 | 5.1% / 3.7% / 3.9% | 4.9% / 3.8% / 3.6% |
| 10000 张量 | 4.9% / 3.7% / 4.2% | 3.4% / 4.8% / 4.5% |

三轮均为正收益；10000 张量 min 稳拿 ~4–5%（绝对值 ~1455µs → ~1394µs）。原始输出：`~/workspace/scratch-opt/name_borrow_results.txt`。

### 4.3 schema 特化单遍解析器 —— 理论 2–4x，但是重写 🔒 等需求

头部 schema 固定（`dtype`/`shape`/`data_offsets`），可不做通用 token 分发：按长度+首字符匹配 key、内联解析数字、一次性 flat 预分配（TensorInfo 数组 + shape 数据），省掉每字段 ArrayList 与逐 token 函数调用。

- 唯一能上倍数的杠杆，对上千张量的大头部预计 2–4x（与 optimizations.md 附录第 4 点一致）。
- 代价：等于重写 `parseHeader`，工作量与回归风险都大。
- 建议沿用 optimizations.md 的判断：**等有真实大模型负载需求再投入**。

## 5. 已证伪 / 不要再试（沿用 optimizations.md 附录）

- **SIMD 找结束引号**（`indexOfScalar`）：头部 token 都很短（5–14B），SIMD 启动开销反而拖慢（V4 实测更慢）。
- **peek 结果缓存**：收益甚微（V6）。
- **手写十进制解析替换 `std.fmt.parseInt`**：个位数 %（V2）。
- **packed dtype 分发**：已落地（`9a3c033`），端到端占比 ~10% 封顶。
- **数据段校验**：本次实测 ~0–3%，已经便宜，不必动。

## 6. 结论与建议

低垂果实确实摘得差不多了。**§4.1（索引预分配）已落地**：一行、保行为，10000 张量大头部稳拿 ~6–8%（1000 张量 ~0–2% 可忽略），配回归测试、双分支 34 全绿。**§4.2（名字零拷贝借用）已落地 `a1114ad`**：契约统一为「名字一律视为借用 buffer」（已批准），本机 3 轮交错 A/B 实测 10000 张量 saved(min) ~3.7–4.9%、1000 张量 ~3.7–5.1%，均为正收益。§4.3 等真实需求。继续微优化的边际收益递减，与 optimizations.md 的总体判断一致。

> 测量方法学注记：本机负载高时单次基准噪声可达 ±10%+，足以淹没个位数 % 的真实差异（曾测得 prealloc 忽正忽负）。**必须用交错 A/B**（每轮两变体交替各测一次）抵消慢漂移 + 取 min/中位数拒 OS 尖峰，才能分辨 ~5% 级别的收益。`ab.zig` 即此口径。

## 附：复现方式

```
cd ~/workspace/scratch-opt
zig build-exe bench.zig -O ReleaseFast -lc && ./bench   # 删组件探针，看各组件占比
zig build-exe ab.zig    -O ReleaseFast -lc && ./ab      # 交错 A/B，cur vs 预分配（稳健口径）
```

`bench.zig` 对每个变体跑 `deserialize + deinit`（c_allocator，预热 + 采样），输出 min/avg 及相对 `cur` 的节省百分比。`ab.zig` 每轮 cur/real 交替各测一次、取 min/中位数，抗漂移抗尖峰，是 §4.1 收益的依据。变体源码 `stz_{cur,borrow,noindex,novalid,floor,prealloc}.zig` 均由 `src/root.zig` 复制后做单点改动得到（`build_options` import 替换为本地 `struct { pub const enable_sort = true; }`）；其中 `stz_prealloc.zig` 现为**已落地改动后**的 `src/root.zig` 原样拷贝。

> 环境注记：本机临时目录 `/private/var/folders/.../T/opencode` 下新构建的二进制会被 SIGKILL（疑似安全策略），故探针放在 `~/workspace/scratch-opt` 运行。

## 6. x86_64（WSL2）交叉验证与解析循环补充发现（2026-12-28）

> 在 AMD Ryzen 7 9700X / WSL2 x86_64 / Zig 0.17.1 ReleaseFast 上对 §4.1、§4.2 及 `ad5b569` 严格 JSON 做了单进程 6 变体轮转交错配对复测（消除独立进程 ±6% 频率漂移）。详细原始数据与口径见 [optimizations.md](./optimizations.md) 文末「附录：外部批次提交（`b761683..ea3bb8d`）本机基准与归因」。

- **§4.1 预分配（`65ec331`）**：x86_64 上 10000 张量省 **~9.3–9.5%**（median-based，min-based ~9.0%），比 macOS 的 6–8% 更明显；1000 张量 **~1.5–1.9%**。方向与量级结论一致。
- **§4.2 名字借用（`a1114ad`）**：隔离名字借用的单独贡献约 **+1.5%（短名）/ +3.1%（长名）**（median-based；min-based +2.5~3.8%），与 macOS 的 ~3.6–4.9% 方向一致、数值略低（本探针基线循环更精简，名字 dupe 占比略降）。
- **§4.1/4.2 合入后的新回退抵消项 —— `ad5b569` 严格 JSON 的额外 `peek()`**：`ad5b569` 为拒尾逗号在循环底部消费 `,` 后多 `peek()` 一次，叠加原有的循环顶部 `peek()`，每个属性多出重复 `skipWhitespace()` 与 token 分支，使反序列化比预分配基线**慢 ~1.4–2.4%**（5 张量 min-based 慢 ~3.6%），吃掉了 5 张量小头部的全部净收益（HEAD 对 `b761683` 5 张量净变化 **0.0%**，10000 张量净收益被抵消约 1.8–2% 后仍有 **+9.5~10.4%**）。
- **新的安全候选【已落地 `4726740`】**：分隔符检查合并到每轮迭代末尾一次（循环前处理 `{}` 空对象，循环顶部不再 `peek()`；消费 `,` 后直接靠下一轮 `nextToken() != .String` 拒绝 `,}`）+ `inline parseJsonUint`，保持严格 JSON 语义不变、当时 38/38 `root.zig` 测试全绿，探针实测比当时 HEAD 再快 **7.4–9.0%**（5 张量也省 **8.2%**）。该写法已作为核心包第 0 项 `4726740` 写入 `src/root.zig`（落地后 A/B 见 optimizations.md 核心包附录第 0 项：反序列化 +5–7%）。这补充了 §1「只剩个位数 % 小收益」的判断：在「严格 JSON + 名字借用」的新代码形态下，**去掉重复 peek 的循环结构调整仍有接近两位数的稳定空间**。
