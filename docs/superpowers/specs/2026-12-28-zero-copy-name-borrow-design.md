# 张量名零拷贝借用（deserialize）— 设计

日期：2026-12-28 · 状态：已批准（方案 A）

## 意图与为什么

`parseHeader` 对每个张量名调用 `unescapeDupe`，其快路径（无反斜杠）仍然
`allocator.dupe` 复制一份。`docs/remaining-optimizations.md` §4.2 的删组件探针
实测：改为借用可省 1000 张量 ~6–8%、10000 张量 min ~8–12%。
`scanner.tokenString()` 本就指向调用方 `data` buffer 的 header 切片，借用是现成的。

## 目标

- 无反斜杠的名字零分配：直接借用 header 切片。
- 含转义的名字仍走 `unescapeDupe` 解码分配路径，行为不变。
- 现有测试全绿；新增"无转义名字指针落在 data buffer 范围内"的断言测试。
- 所有权契约同步更新：代码注释、README、parsing-flow.md。

## 非目标 / 反目标

- 不动 `__metadata__` 键（解析期临时查重、不外泄、未测过收益）。
- 不重写 `parseHeader`（那是 §4.3 schema 特化方向，等真实大负载需求）。
- 不引入 opt-in 双 API。
- 反目标：破坏转义解码、或让 `get()` / 重复名检测 / 数据段校验行为漂移。

## 约束

- `TensorInfo.name` 已是 `[]const u8`，类型不变；索引建表、`get()`、排序不受影响。
- buffer 必须活过 `SafeTensorsFile`（`raw_data` 既有契约）；改后名字同此规则。
- 调用方无法区分借用/拷贝 → 契约统一表述为"所有名字视为借用 buffer"。

## 方案

- **A（选定）**：混合借用——无转义 → 借用原切片；有转义 → 解码 + arena 分配。
  改动最小；库为 0.0.1、专供 Zigrad，README 已要求 buffer outlive file，
  实际"加载后只读"场景几乎不受影响。
- **B（否决）**：新增 `deserializeBorrow` 之类 opt-in API，保留旧契约。
  零破坏但 API / 测试面翻倍，对 pre-1.0 库过重。

## 已决定

- 方案 A；只改张量名，`__metadata__` 键不动。
- 新增 `unescapeOrBorrow`（命名可微调）返回 `[]const u8`；`unescapeDupe` 保留作转义路径。
- 文档收尾按仓库惯例：`remaining-optimizations.md` §4.2 标记落地，
  附本机交错 A/B 数据与 commit hash。

## 留给实现者

- 新函数命名与放置位置、新测试的具体写法。
- A/B 测量细节沿用 `remaining-optimizations.md` 既有口径
  （c_allocator、deserialize+deinit 全计入、预热、以 min 为主）。