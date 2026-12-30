# JSON Parser 专项 Review（2026-12-30）

> 范围：`src/root.zig` 的 JSON 解析子系统（`parseJsonUint` / `parseHeaderWithMetadata` /
> `isValidHeaderText` / `parseHex4` / `unescapeOrBorrow` / `unescapeDupe` / `JsonScanner` /
> `skipValue` / `BracketStack` / `isValidJsonNumber` / `validateSkippedString`，约 :646–1317），
> 以及调用方 `SafeTensorsFile.deserialize`（:585–640）。
> 基线：HEAD `06ac65e`（Zig 0.17，macOS aarch64）。
> 方法：人工通读 + 仓库外探针三方对照（官方 Python 0.8.0 = Rust core / Zig HEAD）。
> 状态：**独立 reviewer 全量审计仍在进行，结果返回后追加到 §4。**
> 处理决定（2026-12-30，用户）：**本轮只记录、不修复**；所有发现归档为已知分歧/候选。

## 1. 已确认问题

### F1 张量属性名未反转义即匹配 —— parity gap【已验证，决定不修复】

- 位置：`src/root.zig:728-761`（`prop_name = scanner.tokenString()` 后直接
  `std.mem.eql(u8, prop_name, "dtype"/"shape"/"data_offsets")`）。
- 机制：serde_json 反序列化结构体时**先对字段键反转义再匹配**；本实现拿原始
  token（含 `\uXXXX` 转义）直接比较。张量名与 metadata 键走了 `unescapeOrBorrow`
  （:677/:697/:700）所以没问题，**唯独张量属性名漏了**。
- 后果（两个方向都有）：
  1. 官方接受的合法文件我们拒绝：`"d\u0074ype"` / `"sh\u0061pe"` 被当成未知属性
     跳过 → 报「缺必填字段」`InvalidHeader`；
  2. **官方拒绝的文件我们接受**（更严重）：`"dtype"` + `"d\u0074ype"` 构成官方语义
     下的重复字段，官方报 `duplicate field`，我们却把转义那个当未知属性跳过、正常接受。
     重复键检测（:732/:737/:762）因此可被转义绕过。
- 证据（探针 `~/workspace/scratch-parser-verify/`，`main.zig` + `cases.py`，
  文件构造：LE u64 N=原始头长 + 头 + 数据，无 padding）：

  | 用例 | 头部要点 | 官方 Python 0.8.0 | Zig HEAD | 判定 |
  |---|---|---|---|---|
  | P1 | `"d\u0074ype":"F32"`（其余字段正常） | **OK** keys=['t'] | ERR `InvalidHeader` | 分歧 |
  | P2 | `"dtype":"F32"` + `"d\u0074ype":"U8"` | **ERR** `duplicate field 'dtype'` | **OK** tensors=1 | 分歧（我们更宽松） |
  | P3 | 普通头（对照） | OK | OK | 一致 |
  | P4 | 张量名 `"t"` + `"\u0074"` | ERR `invalid offset for tensor 't'` | ERR `DuplicateTensorName` | 都拒绝（错误分类不同，属既有错误模型差异，见 parity §3.5，不另立项） |
  | P5 | `"__met\u0061data__":{"a":"b"}` | OK meta={'a':'b'} | OK metadata=1 | 一致 |
  | P6 | `"sh\u0061pe":[1]` | **OK** | ERR `InvalidHeader` | 分歧 |

- 定级：**Important**。现实写盘器不会转义字段名，触发面是混淆/对抗输入与极端
  interop；但「官方拒、我们收」方向破坏严格性契约，且修复成本极低。
- **处理决定（2026-12-30，用户）：不修复，仅记录为已知分歧。** 理由：触发面仅限
  混淆/对抗输入，真实世界文件不受影响；保留现状不影响官方文件的读写互通。
  若未来出现相关 interop 需求，可按下方备查方案低成本修复。
- 修复方案（备查，未实施；约 1 行 + 回归测试）：`prop_name` 改为
  `try unescapeOrBorrow(allocator, scanner.tokenString())` 后再比较。无反斜杠时
  零分配借用，行为与现状完全一致；有转义时解码入 arena，重复键守卫随即在解码名
  上生效。补 P1/P2/P6 三条回归测试（P2 断言 `InvalidHeader`）。
- 备注：若将来实施 F1 修复，属性名路径会多一次 `indexOfScalar`，与 §2 的性能候选
  C1 正好配套（token 扫描顺带记录反斜杠可把这次扫描省掉）。

## 2. 性能候选（未实施，待测量）

### C1 token 扫描顺带记录「含反斜杠」，省掉 `unescapeOrBorrow` 的独立 `indexOfScalar`

- 位置：`JsonScanner` 字符串扫描 :1030–1046 本就逐字节走过整个字符串；
  `unescapeOrBorrow` :882 又对同一字符串跑一遍 `std.mem.indexOfScalar(u8, raw, '\\')`。
- 方案：扫描字符串时记录是否见过 `\`（一个 bool 或最后反斜杠位置），
  `tokenString` 侧暴露该标志；无转义直接借用，有转义才进 `unescapeDupe`。
- 预期：保行为；每个字符串 token 省一遍独立扫描（10000 张量 × ~40B 名字 ≈ 400KB
  少扫一遍 + 每名字省一次函数调用/SIMD 启动）。量级未测，预计个位数 % 内。
- 注意：C1 对现有名字/metadata 键值路径独立成立；若将来实施 F1 修复，还能顺带
  对冲属性名新增的那次扫描。

### C2 UTF-8 校验与控制字符预扫描融合为单遍

- 位置：`isValidHeaderText` :836–860 目前两遍（`utf8ValidateSlice` + SIMD 控制字符）。
- 预期：预扫描约占反序列化 3.5%（见 optimizations.md），融合最多省一半 ≈ 1.7%。
- 风险：std 的 UTF-8 SIMD 快路径已是最优写法，手写融合容易更慢（此前手写逐字节
  UTF-8 校验实测慢 ~25% 的教训）。**优先级低，除非 C1 落地后仍有明显带宽瓶颈。**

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
  均有既有回归测试覆盖（76 测试）。

## 4. 独立 reviewer 审计结果（待追加）

（后台审计进行中；返回后逐条对照代码核实再记录于此。）

## 5. 复现方式

```bash
cd ~/workspace/scratch-parser-verify
# Zig 侧（root.zig 为 HEAD 拷贝，opts.zig 提供 build_options.enable_sort=true）
zig build-exe -O ReleaseSafe --dep build_options -Mroot=main.zig -Mbuild_options=opts.zig -lc -femit-bin=probe && ./probe
# 官方侧（venv 在 ~/workspace/scratch-parser-review/venv，safetensors 0.8.0）
~/workspace/scratch-parser-review/venv/bin/python cases.py
```

注：本机 `/var/folders/.../T/` 下新构建二进制会被 SIGKILL，探针一律放 `~/workspace/`。
