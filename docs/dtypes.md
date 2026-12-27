# safetensors 数据类型速查（补充文档）

> 参考官方 `safetensors/src/tensor.rs`（本地 `/home/reborn/workspace/safetensors`）的 `Dtype` 枚举与 [FP8 Formats for Deep Learning](https://arxiv.org/pdf/2206.02915.pdf)、ONNX / StableHLO / PyTorch / AMD ROCm 文档。
> 本库当前只支持下表中「已支持」的 15 种字节级 dtype；其余列出供了解，调用 `Dtype.fromString` 会返回 `Error.UnsupportedDtype`。

## 1. 本库支持（15 种）

| safetensors 头部字符串 | `Dtype` 枚举 | 每元素字节数 / 对齐 | 说明 |
|---|---|---|---|
| `BOOL` | `.bool` | 1 | 布尔，1 字节 |
| `U8` / `I8` | `.u8` / `.i8` | 1 | 8 位整数 |
| `F8_E5M2` | `.f8_e5m2` | 1 | OCP/NVIDIA FP8，5 指数 + 2 尾数，有 ±Inf、±0，指数偏置 15，最大 57344 |
| `F8_E4M3` | `.f8_e4m3` | 1 | OCP/NVIDIA FP8，4 指数 + 3 尾数，无 Inf，有 ±0，指数偏置 7，最大 448 |
| `I16` / `U16` | `.i16` / `.u16` | 2 | 16 位整数 |
| `F16` | `.f16` | 2 | IEEE 半精度 |
| `BF16` | `.bf16` | 2 | Brain float（8 指数 + 7 尾数） |
| `I32` / `U32` | `.i32` / `.u32` | 4 | 32 位整数 |
| `F32` | `.f32` | 4 | IEEE 单精度 |
| `F64` | `.f64` | 8 | IEEE 双精度 |
| `I64` / `U64` | `.i64` / `.u64` | 8 | 64 位整数 |

`Dtype.size()` 即每元素字节数，也是 `get()` 检查数据起始地址对齐的依据（规范：`data().as_ptr() % dtype.bitsize().div_ceil(8) == 0`）。

## 2. 官方新增、本库暂不支持的字节级 dtype（4 种）

### FNUZ 后缀是什么

由 Graphcore 提出、AMD（CDNA3 / MI300）与 Qualcomm 采用的 FP8 变体，与 OCP/NVIDIA 的 FP8 不兼容。后缀三个字母分别来自：

- **F = Finite**：没有 ±Inf，溢出变为 NaN
- **N = NaN-only**：只有**一种** NaN 编码
- **UZ = Unsigned Zero**：只有 **一个零** `0x00`，**没有 −0**；原本 IEEE 的 `0x80`（−0）被挪作唯一的 NaN

这样省下 ±0、多种 NaN、Inf 占用的码位，全部留给有效数值；相应地指数偏置比 OCP 版本大 1，最小指数小 1。

| 头部字符串 | PyTorch / HIP 类型 | 位布局 | 指数偏置 | 零 / NaN | 最大有限值 | 硬件 |
|---|---|---|---|---|---|---|
| `F8_E4M3FNUZ` | `torch.float8_e4m3fnuz` / `__hip_fp8_e4m3_fnuz` | `S EEEE MMM` | **8**（OCP E4M3FN 为 7） | 零 `0x00`；NaN `0x80`（`1.0000.000`） | ±240 | Graphcore IPU、AMD CDNA3 |
| `F8_E5M2FNUZ` | `torch.float8_e5m2fnuz` / `__hip_fp8_e5m2_fnuz` | `S EEEEE MM` | **16**（OCP E5M2 为 15） | 零 `0x00`；NaN `0x80`（`1.00000.00`） | ±57344 | 同上 |

对比 OCP/NVIDIA：

| | `E4M3FN` | `E4M3FNUZ` | `E5M2` | `E5M2FNUZ` |
|---|---|---|---|---|
| 偏置 | 7 | 8 | 15 | 16 |
| 最大有限值 | 448 | 240 | 57344 | 57344 |
| 最小次正规值 | 2⁻⁹ | 2⁻¹⁰ | 2⁻¹⁶ | 2⁻¹⁵ |
| −0 | `0x80` | 无 | `0x80` | 无 |
| NaN | `S.1111.111` | `0x80` | `S.11111.{01,10,11}` | `0x80` |
| ±Inf | 无 | 无 | `S.11111.00` | 无 |

> **重要**：FNUZ 与 OCP 同名 FP8 的指数偏置相差 1，且 `0x80` 含义不同（−0 vs NaN），**字节不能直接互换解释**，必须做显式数值转换。

另外两种官方新增字节级 dtype：

| 头部字符串 | 每元素字节数 | 说明 |
|---|---|---|
| `F8_E8M0` | 1 | OCP MX 微缩放格式的 scale 因子（8 位指数、0 位尾数、偏置 127，只表示 2 的幂，PyTorch `torch.float8_e8m0fnu`） |
| `C64` | 8 | 复数，实部/虚部各 32 位浮点（两个 F32） |

## 3. 子字节 dtype（3 种，规范亦注明需专门 API）

| 头部字符串 | 位宽 | 说明 |
|---|---|---|
| `F4` | 4 bit | OCP MXFP4（E2M1） |
| `F6_E2M3` | 6 bit | OCP MXFP6 |
| `F6_E3M2` | 6 bit | OCP MXFP6 |

这些格式每元素不足 1 字节，span 计算需按 `ceil(∏shape × bits / 8)` 与位边界处理，现有 `size()` / `get()` 模型无法直接表达。

## 4. 为什么本库暂不加入这些类型

1. 官方 `safetensors` 是**零拷贝容器**：头部只记录 dtype 名称、shape、offset，数据按原始字节搬运，不解码数值。但一旦在头部宣称支持某个 dtype，就必须保证 `dtype.size()`、对齐校验和 `serializeTensors` 校验与官方一致，并承担相应回归测试面。
2. 本库原先的 15 种 dtype 与项目基线兼容；用户决定保持原有能力范围，不扩大 `Dtype` 枚举。上述新类型仅作为知识记录在本文档，遇到对应文件时 `Dtype.fromString` 明确返回 `Error.UnsupportedDtype`（而不是把字节误读成别的类型）。

## 5. 与 `packKey` 优化的关系

`Dtype.fromString` 的 packed-key 分发是「按字符串长度 switch + 按精确宽度整数一次比较」，与枚举里有多少种 dtype 无关：

- 每新增一个同长度 dtype 只是多一个 `switch` 分支（仍是单次整数比较），不会退化成线性 `eql` 链。
- 实测（Zig 0.17.1 / ReleaseFast，15 种 dtype，20 万次调用）：`packed-key` 约 **1.21 ns/次**，`eql` 链约 **9.0 ns/次**（~7.4x）。
- 即使临时加入上述 4 种字节级 dtype（19 种，含 11 字节 `u88` 分支），实测 `packed-key` 约 **1.42 ns/次** vs `eql` 链 **10–12 ns/次**，仍约 8x，无性能退化。

因此保留或移除这 4 种类型都不影响 `packKey` 优化的有效性；本次按「保持原能力」的决定移除它们，`packKey` 维持原有 15 种 dtype 的精简实现。
