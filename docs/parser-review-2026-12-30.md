# JSON Parser 专项 Review（2026-12-30）

> 范围：`src/root.zig` 的 JSON 解析子系统（`parseJsonUint` / `parseHeaderWithMetadata` /
> `isValidHeaderText` / `parseHex4` / `unescapeOrBorrow` / `unescapeDupe` / `JsonScanner` /
> `skipValue` / `BracketStack` / `isValidJsonNumber` / `validateSkippedString`，约 :646–1317），
> 以及调用方 `SafeTensorsFile.deserialize`（:585–640）。
> 基线：HEAD `06ac65e`（Zig 0.17，macOS aarch64）。
> 方法：人工通读 + 仓库外探针三方对照（官方 Python 0.8.0 = Rust core / Zig HEAD）
> + 独立 reviewer 全量审计（fuzz / 差分 / 泄漏检查 / 交错 A/B，见 §4）。
> 状态：**独立 reviewer 全量审计已返回，逐条核实后记录于 §4。**
> 处理决定（2026-12-30，用户）：**本轮只记录、不修复**；所有发现归档为已知分歧/候选。

## 1. 已确认问题

### F1 张量属性名与 dtype 值未反转义即匹配 —— parity gap【已验证，决定不修复】

> 即 reviewer 审计的 I-1（唯一 Important）。我方先发现属性名路径（P1–P6），
> reviewer 补充并验证了 **dtype 值**路径（P7–P9）与 2 行修复原型。

- 位置：`src/root.zig:728`（`prop_name = scanner.tokenString()` 取原始 token）、
  :731/:736/:761（eql 比较链）、**:735（`Dtype.fromString(scanner.tokenString())`
  同样取原始 token）**。
- 机制：serde_json **先对所有字符串反转义**再做字段名/枚举变体匹配。张量名与
  metadata 键走了 `unescapeOrBorrow`（:677/:697/:700）所以没问题，**属性名和
  dtype 值两处都漏了**。
- 后果（两个方向都有）：
  1. 官方接受的合法文件我们拒绝：转义属性名（`"d\u0074ype"` / `"sh\u0061pe"` /
     `"data_offset\u0073"`）被当成未知属性跳过 → 报「缺必填字段」`InvalidHeader`；
     转义 dtype 值（`"\u004632"` = F32）→ `UnsupportedDtype`；
  2. **官方拒绝的文件我们接受**（更严重）：`"dtype"` + `"d\u0074ype"` 构成官方语义
     下的重复字段，官方报 `duplicate field`，我们却把转义那个当未知属性跳过、正常接受。
     重复键检测（:732/:737/:762）因此可被转义绕过。
- 证据（探针 `~/workspace/scratch-parser-verify/`，`main.zig` + `cases.py`，
  文件构造：LE u64 N=原始头长 + 头 + 数据，无 padding；P1–P6 我方实测，P7–P9
  为核实 reviewer 发现补测，全部双方对照）：

  | 用例 | 头部要点 | 官方 Python 0.8.0 | Zig HEAD | 判定 |
  |---|---|---|---|---|
  | P1 | `"d\u0074ype":"F32"`（其余字段正常） | **OK** keys=['t'] | ERR `InvalidHeader` | 分歧 |
  | P2 | `"dtype":"F32"` + `"d\u0074ype":"U8"` | **ERR** `duplicate field 'dtype'` | **OK** tensors=1 | 分歧（我们更宽松） |
  | P3 | 普通头（对照） | OK | OK | 一致 |
  | P4 | 张量名 `"t"` + `"\u0074"` | ERR `invalid offset for tensor 't'` | ERR `DuplicateTensorName` | 都拒绝（错误分类不同，属既有错误模型差异，见 parity §3.5，不另立项） |
  | P5 | `"__met\u0061data__":{"a":"b"}` | OK meta={'a':'b'} | OK metadata=1 | 一致 |
  | P6 | `"sh\u0061pe":[1]` | **OK** | ERR `InvalidHeader` | 分歧 |
  | P7 | `"dtype":"\u004632"`（= F32） | **OK** | ERR `UnsupportedDtype` | 分歧（dtype 值路径） |
  | P8 | `"data_offset\u0073":[0,4]` | **OK** | ERR `InvalidHeader` | 分歧 |
  | P9 | 全转义 `F8_E5M2` dtype | **OK**（0.8.0 头部层接受） | ERR `UnsupportedDtype` | 分歧，但见下方注 |

  > P9 注：Zig 拒 `F8_E5M2` 本身是**既定 dtype 覆盖决策**（见 dtypes.md / parity §2.2），
  > 与转义无关——即使实施转义修复，P9 仍会拒（理由变为对解码后名字的
  > `UnsupportedDtype`）。转义 gap 本身由 P7（F32，受支持 dtype）干净证明。
- 定级：**Important**。现实写盘器不会转义字段名/枚举值（serde writer 对纯 ASCII
  不加转义），官方写出的文件不受影响；触发面是第三方/手工构造的混淆头。
- **处理决定（2026-12-30，用户）：不修复，仅记录为已知分歧。** 理由：触发面仅限
  混淆/对抗输入，真实世界文件不受影响；保留现状不影响官方文件的读写互通。
  若未来出现相关 interop 需求，可按下方备查方案低成本修复。
- 修复方案（备查，未实施；约 2 行 + 3 条回归测试）：`prop_name` 与 dtype 值两处都
  改走 `try unescapeOrBorrow(allocator, scanner.tokenString())` 后再比较。无反斜杠
  时零分配借用；有转义时解码入 arena，重复键守卫随即在解码名上生效。
  **reviewer 原型已验证**：75 测试全过，P1/P2/P6/P7/P8 全部翻转为官方行为，其余
  探针结果不变；副作用 `"dtype":"\q"` 从 `UnsupportedDtype` 变 `InvalidHeader`
  （都拒绝，更接近 serde 的 invalid-escape 语义）。成本：每属性多一次 5–12B 的
  `indexOfScalar`，可忽略，且可被 §2 C1 对冲。
- 测试缺口（若将来修复需补）：现有转义测试只覆盖张量名/metadata
  （:2030/:2246/:2638），无转义属性名、转义 dtype 值、转义重复键的回归。

## 2. 性能与内存候选（未实施）

> C1/C2 为我方通读提出的候选；V1–V3 为 reviewer 探针实测项（方法见 §4）。
> 全部只记录、不实施。

### C1 token 扫描顺带记录「含反斜杠」，省掉 `unescapeOrBorrow` 的独立 `indexOfScalar`

- 位置：`JsonScanner` 字符串扫描 :1030–1046 本就逐字节走过整个字符串；
  `unescapeOrBorrow` :882 又对同一字符串跑一遍 `std.mem.indexOfScalar(u8, raw, '\\')`。
- 方案：扫描字符串时记录是否见过 `\`（一个 bool 或最后反斜杠位置），
  `tokenString` 侧暴露该标志；无转义直接借用，有转义才进 `unescapeDupe`。
- 预期：保行为；每个字符串 token 省一遍独立扫描（10000 张量 × ~40B 名字 ≈ 400KB
  少扫一遍 + 每名字省一次函数调用/SIMD 启动）。量级未测，预计个位数 % 内。
- 兼治 reviewer 的 M-1：`unescapeOrBorrow` :882 与 `unescapeDupe` :889 对**有转义**
  字符串重复跑两次 `indexOfScalar`（仅转义字符串付出，量级可忽略）——C1 落地后
  两处都省掉。
- 注意：C1 对现有名字/metadata 键值路径独立成立；若将来实施 F1 修复，还能顺带
  对冲属性名/dtype 值新增的扫描。

### C2 UTF-8 校验与控制字符预扫描融合为单遍【已被 V1 取代】

- 原设想：`isValidHeaderText` :836–860 两遍（`utf8ValidateSlice` + SIMD 控制字符）
  融合为一遍，最多省 ~1.7%，但手写融合有变慢风险。
- **reviewer 的 V1 证明控制字符遍可以整个删除**（不止融合），等价性已差分证明、
  收益实测 ~1–2%——比 C2 更优。C2 归档作废，见 V1。

### V1 删除冗余控制字符预扫描【reviewer 已验证：~1–2%，等价性差分证明】

- 机制：tokenizer 在字符串外本就拒绝一切非白空格控制字符（peek/nextToken 的
  switch else 分支）；字符串内循环 :1034 拒绝 ≤'\r'。把 :1034 加强为 `< 0x20`
  （补上 0x0E–0x1F）后，`isValidHeaderText` 的 SIMD 控制字符遍（:838–858）完全
  冗余，可删；**UTF-8 校验保留**。
- 等价性：36,624 差分用例（每个控制字符 × 合法头部每个位置、每个字节值 × 敏感
  位置、30k 随机变异），ReleaseFast + Debug 双模式 **0 接受/拒绝或错误标签差异**；
  75 测试全过。
- 速度：交错 A/B（单进程、c_allocator、deserialize+deinit 全计时，16 轮 × 6 次
  进程运行、4 负载）：**23/24 中位数对比为正**，省 ~0.1–3.9%（典型 1–2%）：
  5×2MB ~1–3.5%、1000 张量 ~0.5–2%、10000 张量 ~0.1–2.4%、metadata/extra ~0.8–3.9%。
- 我方逻辑复核成立：每个字节要么被 skipWhitespace 跳过（仅 4 种白空格）、要么
  进入受校验 token、要么命中拒绝分支，无遗漏路径。若将来实施，需补一条
  「0x0E–0x1F 在字符串内被拒」的回归测试锁住移动后的检查。

### V2 shape 栈缓冲【reviewer 已验证：内存 −29.6%，计时中性】

- 机制：shape 的 ArrayList 首次 append 过度分配（rank-1 实占 72 arena 字节），
  `toOwnedSlice` 收缩虽经 arena remap 成功，但 `BumpArena.resize` 对收缩直接
  返回 true **不回卷 `chunk.used`**（:511），`free` 为 no-op（:532）→ 永不回收。
  （机制我方已对照代码核实。）
- 实测：8 维栈缓冲 + 精确尺寸 dupe 变体，10,000 个 rank-1 张量后端字节
  **4,423,784 → 3,112,944（−29.6%）**，分配次数 16 → 11；75 测试全过；
  计时差在噪声内。
- 适用：多张量/低秩负载的内存敏感场景；不是速度优化。

### V3 packed 属性键分发 / shape 栈缓冲的「速度」收益【实测 = 噪声，不建议】

- reviewer 4 变体交错 A/B（3 轮 × 4 负载）：propkey −0.15%…+2.6%、
  shapebuf −1%…+2.3%，均落在既有文档记录的 ±2–4% 代码布局噪声内。
- 结论：无可靠速度收益主张；shapebuf 的价值仅在 V2 的内存侧。

## 3. 已核查、确认无问题的部分

- `skipValue` 状态机（:1119–1211）：空对象/空数组、尾逗号、键值交替、括号配对、
  嵌套闭合后回到父层 `after_value`、EOF 中断——逐路径推演均正确；迭代式无栈溢出。
- `BracketStack`（:1216–1256）：64 层内 u64 位图零分配，更深 arena 倍增；
  `top()` 的 depth>0 断言在所有调用点由循环条件保证；pop 不清 heap 但 depth 收缩后
  不会读到陈旧值。
- `\uXXXX` 解码（`unescapeDupe` :911–927 / `validateSkippedString` :1302–1312）：
  代理对索引核算正确（含边界长度检查），孤立高/低代理均拒绝，`\u0000` 合法。
- 数字路径：scanner 字符集 `[0-9.eE+-]`（:1079–1090）+ `isValidJsonNumber`
  RFC 8259 文法（:1259–1284）+ `parseJsonUint` 拒前导零/负号/溢出，三层一致；
  `+1` 不开 token、`1e2`/`0.0`/`-0` 在 usize 字段均拒。
- 字符串内控制字符：全局预扫描放行 \t\n\r，但字符串扫描 :1034 对 ≤'\r' 一律拒绝，
  与 serde_json 一致；0x0E–0x1F 由全局预扫描拒绝。
- 引号闭合的反斜杠奇偶判定（:1036–1043）正确；字面量 true/false/null 的前缀匹配
  在 peek 与 nextToken 两处边界条件等价。
- 借用契约：无转义名字/metadata 键值借用输入 buffer，文档与测试一致。
- 外层/属性层/shape/data_offsets 的尾逗号、缺字段、重复字段、越界、排序路径
  均有既有回归测试覆盖（75 测试，`enable_sort` 双配置均绿；早期记录「76」为误计）。

## 4. 独立 reviewer 全量审计（2026-12-30 返回，已逐条核实）

> Reviewer：全新上下文 subagent（session `ses_d3967a74cffedaRnUvJXjJC0bR`），
> 只读审计 + 仓库外探针（`~/workspace/scratch-parser-review/`），官方对照
> safetensors 0.8.0。下列所有发现均经我方对照代码/补测探针复核；
> 按用户决定**只记录、不修复**。

### 审计方法与规模

- ~40k fuzz：36,624 差分用例（ReleaseFast + Debug），无 panic/内存安全问题。
- 泄漏检查：4,000 变异头部 + 200 层嵌套的错误/成功路径 → **6,291 allocs /
  6,291 frees，0 live bytes**；独立 DebugAllocator 复核干净。（reviewer 最初一次
  「LEAK DETECTED」追查为探针自身 buffer 在 `gpa.deinit()` 之后释放的探针瑕疵，
  非库 bug。）
- 双配置测试全绿（75 测试）。
- 性能：交错 A/B、c_allocator、deserialize+deinit 全计时（口径与 optimizations.md 一致）。

### 结论汇总

- **Critical：无。** 所有权/泄漏、溢出守卫、嵌套限制、数字/字符串文法在 fuzz 与
  官方对照下全部成立。
- **Important：1 项** —— I-1，已并入 §1 F1（属性名 + dtype 值原始比较；reviewer
  补验证了 dtype 值路径与 2 行修复原型）。
- **Minor：2 项** —— M-1 转义字符串双重 `indexOfScalar`（并入 §2 C1）；
  M-2 shape arena 过度分配不回收（见 §2 V2）。
- **性能**：V1 验证 ~1–2%（见 §2）；V3 实测为噪声。

### 优点（reviewer 确认，我方复核一致）

- 单 arena 所有权 + 错误路径全覆盖，泄漏检查实证干净。
- 张量名/metadata 键先解码后比较，重复检测跨转义/普通拼写有效。
- 迭代式 skipValue + BracketStack，无递归 DoS（100k 层测试）。
- 数字三层文法与 serde 一致：`parseInt` 单独会接受 `01`/`-0`/`+1`/`1_0`，
  组合管线恰好在 serde 拒绝处全部拒绝；`-0` 作为未知值正确接受。
- 两条解码路径的代理对处理均严格（孤立/错配代理拒绝）。
- parse 前置边界检查（MAX_HEADER_SIZE 含边界 + buffer 长度），无 panic 路径。
- `isSorted` 快路径保持常见有序头 O(n)。

### Declined to judge（reviewer 明确搁置，与既有决定一致）

- 严格未知属性/metadata 校验开销（~6–10%，既定取舍，标准官方文件不触发）。
- schema 特化解析器（等真实需求，remaining-optimizations.md 已归档）。
- 已证伪方向（SIMD 找引号 / peek 缓存 / 手写十进制 / 数据段校验）——无新证据。
- serde 错误消息文本/列号级 parity（双方拒绝相同输入，消息粒度不在功能范围）。
- 被跳过未知值内部的重复键（与 serde `IgnoredAny` 一致，现状正确）。
- propkey/shapebuf 速度差（噪声内，不做主张）。

### 总体判定（reviewer 原文要旨）

解析器健壮、非常接近完全 parity；唯一功能 gap 为 I-1（修复原型已验证）；
剩余空间温和——V1 ~1–2%、V2 内存 −30%，**不再有数量级空间**。
Top-3 建议（escape 修复 / V1 / V2）——**按用户决定不采纳，归档为候选**。

## 5. 复现方式

```bash
cd ~/workspace/scratch-parser-verify
# Zig 侧（root.zig 为 HEAD 拷贝，opts.zig 提供 build_options.enable_sort=true）
zig build-exe -O ReleaseSafe --dep build_options -Mroot=main.zig -Mbuild_options=opts.zig -lc -femit-bin=probe && ./probe
# 官方侧（venv 在 ~/workspace/scratch-parser-review/venv，safetensors 0.8.0）
~/workspace/scratch-parser-review/venv/bin/python cases.py
```

注：本机 `/var/folders/.../T/` 下新构建二进制会被 SIGKILL，探针一律放 `~/workspace/`。
reviewer 的探针（差分 fuzz、泄漏检查、A/B 变体）在 `~/workspace/scratch-parser-review/`。
