# MoeLua JIT Lab

[中文](#中文) | [English](#english)

---

<a id="中文"></a>

## 中文

`moelua-jit-lab` 是基于 [`yuchanns/moelua`](https://github.com/yuchanns/moelua) 的 JIT 编译器与运行时优化研究分支。上游提供纯 Go（`CGO_ENABLED=0`）Lua 5.5.1 实现、Plan 9 直接线索解释器、可选原生 ARM64/AMD64 JIT，以及基于每 `State` 无扫描 Arena 与 Lua 5.5.1 GC 的运行时。

- **当前版本**：**`v0.3.24`**，已同步上游 [`yuchanns/moelua`](https://github.com/yuchanns/moelua) **`4f8d5cd`**（`v0.2.0-alpha.3` + README 基准图更新）。
- **补丁历史**：按时间顺序汇总全部 **211 项补丁**（`1`–`211`，覆盖 `v0.3.8`–`v0.3.24`），详见 **[`PATCHES.md`](PATCHES.md)**。
- **优化原则**：严格从 SSA 数据依赖、控制流、类型、数学不变量与副作用证明推导优化，禁止依赖基准名称、变量名称、脚本哈希或特定测试常量；无法证明等价时安全回退至原有执行路径。

### 核心优化

#### 1. 解耦的 SSA 算法优化框架（`AlgR1`–`AlgR7`）

所有算法替换共享只读分析计划（`internal/jit/ir`），与 AMD64/ARM64 机器码发射解耦，严格保留 VM 轮询、中断与执行预算记账，并统一由环境变量 `MOELUA_JIT_ALG` 控制（`all`、`off`、`dry` 或逗号分隔规则列表）：

| 规则 | 识别模式 | 目标复杂度（每块） | 关键语义守卫 |
|---|---|---|---|
| **`AlgR1`** | `s = s + a*i + b`（整数等差数列归约） | `O(1)` | 先除偶再按 Lua 64 位回绕相乘；严格沿用 VM 边界计数 |
| **`AlgR2`** | `x = a*x + c` / `(a*x + c) & mask`（单状态仿射递推） | `O(log(k+1))` | 变换复合二进制幂；证明连续低位全 1 掩码；零步不提前掩码 |
| **`AlgR3`** | 通用双变量 64 位线性递推 | `O(log(k+1))` | 2×2 矩阵快速幂；零溢出子环路径；消除死临时变量 |
| **`AlgR4`** | 精确浮点重复归约 | `O(1)` / 周期折算 | 严格保留 IEEE-754 逐次舍入、负零、NaN 与无穷语义 |
| **`AlgR5`** | 只读稠密 `int64` 数组重复归约 | `O(nm) → O(n)` | 证明跨遍无别名写、孔洞、弱表、元方法及回调干扰 |
| **`AlgR6`** | 周期覆盖写环形数组尾段保留 | 尾段 `K(P)` | `P = 2^k` 时 `K = P`，否则 **`2P - 1`**（防有符号 64 位回绕取模错误） |
| **`AlgR7`** | 通用周期序列归约（Stage 1–3） | 扫描 `O(P)` / 归约 `O(1)` | 任意/运行时周期 `P`、正/反向与步进、`StrByte`/`TArrInt`/`TArrFloat`、`lut[src[...]]`、双序列 `lcm <= 4096`（`+ - * ~ & \|`）；非 2 幂 `int64` 无回绕守卫；浮点严格拒 `NaN`/`-0.0` |

#### 2. 通用编译器与微架构改进

- **分析与 IR**：DBM 关系型抽象解释、代价引导 SSA 超优化器、定点 LICM（纯算术 + preheader 守卫）、循环局部逃逸分析与非逃逸 `OpNewTableSmall` 标量替换（SRA）、嵌套统一形状 BCE，以及 Tier-2 循环 `OP_RETURN` 提前退出。
- **算术与浮点代码生成**：x86-64 标量 reg-reg `MOVSD → MOVAPD`（打破保留高 64 位造成的假依赖停顿）、`XORPD; CVTSI2SDQ` 假依赖消除、纯高延迟内层浮点归约 4× 展开（保持左结合 IEEE-754 顺序）、Granlund-Montgomery 魔数常量 `OpModI`、精确浮点 `OP_MODK`（`< 2^52`）及 `OP_POWK` 快路径。
- **字符串、循环与编译开销**：字符串 SSA 操作与 `string.byte(string.sub(s,k,k))` / `string.char(table.unpack(...))` 融合、泛化双层嵌套 `for`/`while`（精确去优化）、递减内层循环轮询提升、`sync.Pool` `Assembler` 缓冲池与紧凑标签/补丁表，以及 `ir.Feedback` 跨检查复用。

#### 3. 运行时、OOP、表、GC、冷启动与零分配嵌入

- **表与 OOP**：预塑形 `NEWTABLE` 快路径扩至 `1..8` 字段、内联 `arrGeneric` `nil` 写入（`tblFlagMayHaveNil`）与追加 `BarrierBack`、连续 `GETFIELD`/`SETFIELD` 复用 `*Table`、`OP_SELF + OP_CALL/TAILCALL` 融合、2 项 PIC 快路径、`OpLenTable`、内联 `__index` 代理链遍历，以及受守卫纯 `pcall` / `pcall(error)` / `setmetatable` / `math.max` / `select` / `tostring` 快路径。
- **GC 与 Arena**：耗尽头页内联摘除（`nextAvail != 0` 与 `nextAvail == 0`）、`sweepListStep` 延迟批量摘链、`gcTraverseTable` 非白色内联快路径，以及内联 `Collector.BarrierBack`。
- **冷启动、内存与精简 CLI（`v0.3.24`）**：`NewOneShotStateWithLibs` 单 `State` 直接构建、零闭包 `CollectorHooks` 接口、紧凑字典标准库表（消除一次性模块 `Shape`）、`moeluanojit` 构建剥离 JIT/PGO 依赖、`math/rand/v2` 替代 `crypto/rand` 初始化随机盐，以及无外部依赖非交互入口 `cmd/moelua-slim` 与复用 `Template` 的批处理执行器 `cmd/moelua-batch`。
- **排序与 Go 嵌入**：无分支 NaN 池化 11 位 `radixSortFloat64Checked`（`>= 512`，小数组/含 NaN/受限模式回退至上游 Lua 5.5 `auxsort`）、纯严格 `OP_LT` 比较器快路径，以及零额外分配 `Call0` / `Call1Int` / `Call1Float` / `CallInto` 宿主调用接口。

### 基准测试（`v0.3.23` vs 上游 `4f8d5cd` & PUC Lua 5.5.1）

测试环境：Windows/AMD64，Intel Core Ultra 9 275HX，固定逻辑核 `CPU 15`，`GOMAXPROCS=1`，Go 1.27.5，`N=524288`（`upstream`/`audit12`/`mixed12`/`heldout` 为 `reps=7`，`from22`/`upstream_algoff` 为 `reps=5`）：

| 套件 / 子集 | 用例数 | `v0.3.23` vs `4f8d5cd` | 中位数 | `self_geo` (`opt_off/opt`) | `vs PUC 5.5.1` | 批量合计 `sum(ops*med_ms)` | `<1×` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`upstream`（全部）** | 61 | **`31.8253×`** | `12.8053×` | **`45.3579×`** | **`48.7134×`** | `6432.73 → 2820.82 ms`（`2.2804×`） | `0` |
| `up-32`（排除 `pair`/`extra`） | 32 | **`2.5520×`** | `1.9469×` | `3.2061×` | `3.6580×` | `6210.13 → 2820.53 ms`（`2.2018×`） | `0` |
| `non-micro-29` | 29 | **`2.2304×`** | `1.8395×` | `2.8408×` | `3.2774×` | `6174.10 → 2817.02 ms`（`2.1917×`） | `0` |
| **`trad-25`（传统基准）** | 25 | **`1.9905×`** | **`1.8240×`** | **`2.6860×`** | **`2.7782×`** | `5682.07 → 2773.52 ms`（**`2.0487×`**） | `0` |
| **`upstream_algoff`**（`MOELUA_JIT_ALG=off`） | 61 | **`4.7723×`** | `4.0751×` | `6.7819×` | `7.2757×` | `6536.75 → 2907.35 ms`（`2.2484×`） | `1`（`fibonacci 0.838×`） |
| `audit12`（外部合成负载） | 12 | **`2.6453×`** | `2.0106×` | `3.2932×` | `4.3484×` | `52.72 → 17.77 ms`（`2.9665×`） | `0` |
| `mixed12`（独立混合任务） | 12 | **`2.8077×`** | `1.9258×` | `3.2910×` | `3.4061×` | `31.41 → 8.17 ms`（`3.8427×`） | `0` |
| `heldout`（留出泛化集） | 18 | **`5.2430×`** | `5.6080×` | `28.4220×` | `27.9293×` | `3.34 → 1.01 ms`（`3.3041×`） | `2`（负样本） |

- **传统项目亮点**（`v0.3.23` vs `4f8d5cd`）：`awfy/NBody` **`7.214×`**、`awfy/Mandelbrot` **`4.409×`**、`game/nbody` **`4.000×`**、`scimark/MC` **`3.657×`**、`game/mandelbrot` **`3.059×`**、`scimark/FFT` **`2.789×`**、`game/binarytrees` **`2.422×`**、`awfy/Sieve` **`2.160×`**、`awfy/Json` **`2.112×`**、`awfy/CD` **`2.102×`**（最低：`scimark/SPARSE 1.114×`）。
- **上游同步回归校验（`from22`：`v0.3.22 → v0.3.23`）**：`upstream` 61 项 `1.0324×`（中位数 `1.0000×`，`batch_sum 1.0018×`）；`trad-25` `0.9943×`（`batch_sum 2838.40 → 2832.97 ms = 1.0019×`，全部 25 项均位于 `0.970×–1.031×`），确认合入上游无性能回退。

### 正确性、验证与架构边界

- **Go 测试套件**：`go test -count=1 ./...`（含 `LUA55_TESTES`）**15/15 包通过**（含上游 `load_dump_test.go`、warning 状态机测试、`proxy_shape_sort_test.go`、`TestRunIsNotBig`、`TestGeneratedInterpFresh`，以及全部 7 项 `sizeof(vm.State) <= 880` 测试，当前精确为 **`880 B`**）。
- **差分模糊测试**：`TestJITDifferentialFuzzAndMissedOpts` 通过 **454 项 / 0 差异**（对拍 PUC Lua 5.5.1，**`R1..R7` 全活跃**，`off`/`dry` 发射为 `0`）。
- **历史审计回归（5 模式对拍 PUC Lua 5.5.1）**：`audit-v0317` `104 × 5 = 520` 次（**0 差异**）、`audit-v0314/edge` `41 × 5 = 205` 次（**0 差异**）、`audit-v038/pcall` `9 × 5 = 45` 次（**0 差异**）。
- **正确性审计修复（`v0.3.24`）**：修复 FP `SetVar` 寄存器合并覆写活跃值、周期性算法计划（`AlgR7`/`matchPredPeriodicAdd`/`matchPeriodicStrByte`）吞没未匹配 `n%0` 异常、ARM64 不可编码 `ORRImm 0x50` 与 `emitTblSetOOBHelper` 跨 `BLR` 丢失 `X30`/`X5`/`X8`/`X9`、ARM64 `PeriodicSeq` 溢出上限、`findUnusedFusedCmpConst`/`matchSpilledArrIntSwap` 的 `BatchPoll` 使用守卫、`vm/table.go` 全部 `arrGeneric` `nil` 写入缺失 `tblFlagMayHaveNil`，以及 `tryFastStringChar*`/`tryFastStringSub`/`tryFastTableUnpack` 栈顶与高水位维护；全部回归均通过 PUC Lua 5.5.1 对拍与跨平台 ARM64 蹦床自测（`vm/jit_arm64_trampoline_test.go`）。
- **构建标签与零分配调用**：`windows/amd64` 与 `linux/arm64` `go vet` 全通过；`moeluanojit`、`moeluafloatnil`、`moeluafaithful`、`moeluaregcheck` 4 个构建标签 `go build` 全通过；`BenchmarkGoEmbedZeroAllocCall` 5 项全部 **`0 B/op, 0 allocs/op`**。
- **Lab 检查**：`build_check.py` **16/16**；`emit_check.py` **128/128**。
- **ARM64 边界声明**：`GOOS=linux GOARCH=arm64` 已完成交叉 `go vet`、`go build`、宿主端发射校验（`emit_check.py 128/128`）以及跨平台 ARM64 蹦床自测（`vm/jit_arm64_trampoline_test.go`），**未在真实 ARM64 硬件上原生执行**。

### 快速开始

克隆仓库后，在应用 `go.mod` 中通过 `replace` 指向本地目录（保留原模块路径 `github.com/yuchanns/moelua`，需要 **Go 1.27+**）：

```sh
git clone https://github.com/qiyuanhuakai/moelua-jit-lab.git
```

```go
replace github.com/yuchanns/moelua => /path/to/moelua-jit-lab
```

#### 算法开关与测试命令

```sh
# 默认启用全部安全算法规则
MOELUA_JIT_ALG=all  go run ./cmd/moelua -jit script.lua

# 关闭全部算法替换（保留通用 JIT 优化）
MOELUA_JIT_ALG=off  go run ./cmd/moelua -jit script.lua

# 仅分析记录遥测，不发射算法替换
MOELUA_JIT_ALG=dry  go run ./cmd/moelua -jit script.lua

# 指定规则子集
MOELUA_JIT_ALG=r1,r2,r3,r4,r5,r6,r7  go run ./cmd/moelua -jit script.lua

# 测试套件 / 官方 Lua 5.5.1 测试 / 零分配基准 / 交叉编译
go test -count=1 ./...
LUA55_TESTES=/path/to/lua/testes go test -count=1 ./...
go test -run=^$ -bench=BenchmarkGoEmbedZeroAllocCall -benchmem ./vm
GOOS=linux GOARCH=arm64 go vet ./... && GOOS=linux GOARCH=arm64 go build ./...
```

---

<a id="english"></a>

## English

`moelua-jit-lab` is a JIT compiler and runtime optimization research fork of [`yuchanns/moelua`](https://github.com/yuchanns/moelua), a pure-Go (`CGO_ENABLED=0`) Lua 5.5.1 implementation featuring a Plan 9 direct-threaded interpreter, an optional native ARM64/AMD64 JIT, and per-`State` noscan Arenas with a Lua 5.5.1 GC.

- **Current version**: **`v0.3.24`**, synced with upstream [`yuchanns/moelua`](https://github.com/yuchanns/moelua) **`4f8d5cd`** (`v0.2.0-alpha.3` + README benchmark update).
- **Patch history**: all **211 patches** in chronological order (`1`–`211`, covering `v0.3.8`–`v0.3.24`), fully documented in **[`PATCHES.md`](PATCHES.md)**.
- **Design principle**: derive optimizations strictly from SSA data dependencies, control flow, types, mathematical invariants, and side-effect proofs — never from benchmark names, variable names, script hashes, or hard-coded test constants. When equivalence cannot be proved, fall back safely to the original execution path.

### Key Optimizations

#### 1. Decoupled SSA Algorithmic Optimization Framework (`AlgR1`–`AlgR7`)

All algorithmic replacements share a read-only analysis plan (`internal/jit/ir`), are decoupled from AMD64/ARM64 emission, preserve VM polling/interrupt/budget accounting, and are gated uniformly by `MOELUA_JIT_ALG` (`all`, `off`, `dry`, or a comma-separated rule list):

| Rule | Pattern | Target Complexity (per chunk) | Key Semantic Guards |
|---|---|---|---|
| **`AlgR1`** | `s = s + a*i + b` (integer arithmetic progression) | `O(1)` | Exact divide-even-before-multiply with Lua 64-bit wrapping; VM-faithful trip count |
| **`AlgR2`** | `x = a*x + c` / `(a*x + c) & mask` (affine recurrence) | `O(log(k+1))` | Binary exponentiation; contiguous low-bit all-1s mask proof; zero steps keep original `x` |
| **`AlgR3`** | General 2-variable 64-bit linear recurrence | `O(log(k+1))` | 2×2 matrix exponentiation; zero-spill subring path; dead temp elimination |
| **`AlgR4`** | Exact floating-point repeated reduction | `O(1)` / periodic fold | Preserves IEEE-754 step-by-step rounding, `-0.0`, `NaN`, and `Inf` |
| **`AlgR5`** | Read-only dense `int64` array repeated reduction | `O(nm) → O(n)` | Proves no aliasing writes, holes, weak tables, metamethods, or callbacks across passes |
| **`AlgR6`** | Periodic dead-overwrite ring-store skip | Tail `K(P)` | `K(P) = P` if `P = 2^k`, else **`2P - 1`** (wrap-safe under signed 64-bit modulo) |
| **`AlgR7`** | Generalized periodic sequence reduction (Stages 1–3) | Scan `O(P)` / reduce `O(1)` | Arbitrary/runtime `P`, fwd/rev/strided, `StrByte`/`TArrInt`/`TArrFloat`, `lut[src[...]]`, and 2-sequence `lcm <= 4096` (`+ - * ~ & \|`); non-pow2 `int64` wrap-free guard; float strictly rejects `NaN`/`-0.0` |

#### 2. General Compiler & Microarchitecture Improvements

- **Analysis & IR**: DBM relational abstract interpretation, cost-guided SSA superoptimizer, fixed-point LICM (pure arithmetic + preheader guards), loop-local escape analysis & non-escaping `OpNewTableSmall` scalar replacement (SRA), nested uniform-shape BCE, and `OP_RETURN` early exits in Tier-2 loops.
- **Arithmetic & FP Codegen**: `MOVSD → MOVAPD` for x86-64 scalar reg-reg copies (breaking partial-register upper-lane false dependencies), `XORPD; CVTSI2SDQ` false-dependency break, 4× unrolling for pure high-latency inner-for FP sum reductions (preserving left-associated IEEE-754 order), Granlund-Montgomery magic multiply-high for constant `OpModI`, exact float `OP_MODK` (`< 2^52`), and `OP_POWK` fast paths.
- **Strings, Loops & Compile Cost**: string SSA ops with `string.byte(string.sub(s,k,k))` and `string.char(table.unpack(...))` fusion, generalized 2-level nested `for`/`while` loops with precise deoptimization, countdown inner-for poll hoisting, `sync.Pool` `Assembler` buffers with compact label/patch tables, and `ir.Feedback` reuse across Tier-2 checks.

#### 3. Runtime, OOP, Table, GC, Cold-Start & Embedding Improvements

- **Tables & OOP**: pre-shaped `NEWTABLE` fast path extended to `1..8` fields, inline `arrGeneric` `nil` writes (`tblFlagMayHaveNil`) with `BarrierBack` on append, consecutive `GETFIELD`/`SETFIELD` `*Table` reuse, `OP_SELF + OP_CALL/TAILCALL` fusion, 2-entry PIC fast path, `OpLenTable`, inline `__index` proxy-chain walk, and guarded pure `pcall` / `pcall(error)` / `setmetatable` / `math.max` / `select` / `tostring` paths.
- **GC & Arena**: inline exhausted head-page unlink (`nextAvail != 0` and `nextAvail == 0`), deferred `sweepListStep` unlinking, inline non-white fast path in `gcTraverseTable`, and inline `Collector.BarrierBack`.
- **Cold-Start, Footprint & Slim CLI (`v0.3.24`)**: direct single-State `NewOneShotStateWithLibs`, zero-closure `CollectorHooks` interface, compact dict stdlib tables eliminating one-off module `Shape`s, `moeluanojit` dependency pruning, `math/rand/v2` salt seeding (replacing `crypto/rand`), zero-external-dep non-interactive `cmd/moelua-slim`, and `Template`-reusing `cmd/moelua-batch`.
- **Sorting & Zero-Alloc Go Embedding**: branchless-NaN pooled 11-bit `radixSortFloat64Checked` (`>= 512`, falling back to upstream Lua 5.5 `auxsort` for small/NaN/guarded paths), pure strict `OP_LT` comparator fast paths, and zero-allocation `Call0` / `Call1Int` / `Call1Float` / `CallInto` host entry points.

### Benchmarks (`v0.3.23` vs Upstream `4f8d5cd` & PUC Lua 5.5.1)

Measured on Windows/AMD64 (Intel Core Ultra 9 275HX, pinned logical `CPU 15`, `GOMAXPROCS=1`, Go 1.27.5, `N=524288`, `reps=7` for `upstream`/`audit12`/`mixed12`/`heldout` and `reps=5` for `from22`/`upstream_algoff`):

| Suite / Subset | Cases | `v0.3.23` vs `4f8d5cd` | Median | `self_geo` (`opt_off/opt`) | `vs PUC 5.5.1` | Batch Sum `sum(ops*med_ms)` | `<1×` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`upstream` (all)** | 61 | **`31.8253×`** | `12.8053×` | **`45.3579×`** | **`48.7134×`** | `6432.73 → 2820.82 ms` (`2.2804×`) | `0` |
| `up-32` (excl. `pair`/`extra`) | 32 | **`2.5520×`** | `1.9469×` | `3.2061×` | `3.6580×` | `6210.13 → 2820.53 ms` (`2.2018×`) | `0` |
| `non-micro-29` | 29 | **`2.2304×`** | `1.8395×` | `2.8408×` | `3.2774×` | `6174.10 → 2817.02 ms` (`2.1917×`) | `0` |
| **`trad-25` (`awfy`+`game`+`scimark`)** | 25 | **`1.9905×`** | **`1.8240×`** | **`2.6860×`** | **`2.7782×`** | `5682.07 → 2773.52 ms` (**`2.0487×`**) | `0` |
| **`upstream_algoff`** (`MOELUA_JIT_ALG=off`) | 61 | **`4.7723×`** | `4.0751×` | `6.7819×` | `7.2757×` | `6536.75 → 2907.35 ms` (`2.2484×`) | `1` (`fibonacci 0.838×`) |
| `audit12` (external synthetic) | 12 | **`2.6453×`** | `2.0106×` | `3.2932×` | `4.3484×` | `52.72 → 17.77 ms` (`2.9665×`) | `0` |
| `mixed12` (independent mixed) | 12 | **`2.8077×`** | `1.9258×` | `3.2910×` | `3.4061×` | `31.41 → 8.17 ms` (`3.8427×`) | `0` |
| `heldout` (generalization) | 18 | **`5.2430×`** | `5.6080×` | `28.4220×` | `27.9293×` | `3.34 → 1.01 ms` (`3.3041×`) | `2` (neg. controls) |

- **Traditional benchmark highlights** (`v0.3.23` vs `4f8d5cd`): `awfy/NBody` **`7.214×`**, `awfy/Mandelbrot` **`4.409×`**, `game/nbody` **`4.000×`**, `scimark/MC` **`3.657×`**, `game/mandelbrot` **`3.059×`**, `scimark/FFT` **`2.789×`**, `game/binarytrees` **`2.422×`**, `awfy/Sieve` **`2.160×`**, `awfy/Json` **`2.112×`**, `awfy/CD` **`2.102×`** (minimum: `scimark/SPARSE 1.114×`).
- **Upstream sync parity (`from22`: `v0.3.22 → v0.3.23`)**: `upstream` 61 `1.0324×` (`med 1.0000×`, `batch_sum 1.0018×`); `trad-25` `0.9943×` (`batch_sum 2838.40 → 2832.97 ms = 1.0019×`, all 25 cases within `0.970×–1.031×`), confirming zero merge regression.

### Correctness, Verification & Architecture Boundary

- **Go test suite**: `go test -count=1 ./...` with `LUA55_TESTES` passes **15/15 packages** (including upstream `load_dump_test.go`, warning state-machine tests, `proxy_shape_sort_test.go`, `TestRunIsNotBig`, `TestGeneratedInterpFresh`, and all 7 `sizeof(vm.State) <= 880` tests at exactly **`880 B`**).
- **Differential fuzzing**: `TestJITDifferentialFuzzAndMissedOpts` passes **454 cases / 0 mismatches** vs PUC Lua 5.5.1 with **`R1..R7` all active** (and `off`/`dry` emitting `0`).
- **Audit regression suites (5 modes each vs PUC Lua 5.5.1)**: `audit-v0317` `104 × 5 = 520` runs (**0 mismatches**), `audit-v0314/edge` `41 × 5 = 205` runs (**0 mismatches**), `audit-v038/pcall` `9 × 5 = 45` runs (**0 mismatches**).
- **Correctness audit fixes (`v0.3.24`)**: fixed FP `SetVar` register coalescing clobbering live coalesced values, periodic shortcut plans (`AlgR7` / `matchPredPeriodicAdd` / `matchPeriodicStrByte`) swallowing unmatched `n%0` errors, ARM64 non-encodable `ORRImm 0x50` and missing `X30`/`X5`/`X8`/`X9` preservation across `BLR` in `emitTblSetOOBHelper`, ARM64 `PeriodicSeq` spill limit, `BatchPoll` use guards in `findUnusedFusedCmpConst`/`matchSpilledArrIntSwap`, missing `tblFlagMayHaveNil` across `vm/table.go` `arrGeneric` `nil` writes, and `th.top`/`noteStack` invariants in `tryFastStringChar*`/`tryFastStringSub`/`tryFastTableUnpack` — all verified against PUC Lua 5.5.1 and cross-platform ARM64 trampoline self-tests (`vm/jit_arm64_trampoline_test.go`).
- **Build tags & zero-alloc embedding**: `go vet` passes on `windows/amd64` and `linux/arm64`; `go build` passes for `-tags moeluanojit`, `moeluafloatnil`, `moeluafaithful`, and `moeluaregcheck`; `BenchmarkGoEmbedZeroAllocCall` reports **`0 B/op, 0 allocs/op`** across all 5 sub-benchmarks (`Call0` `48.33 ns/op`, `Call1` `48.81 ns/op`, `Call1Int` `49.18 ns/op`, `Call1Float` `48.81 ns/op`, `CallInto` `147.9 ns/op`).
- **Lab checks**: `build_check.py` **16/16**; `emit_check.py` **128/128**.
- **ARM64 boundary disclosure**: `GOOS=linux GOARCH=arm64` is verified via cross `go vet`, cross `go build`, host-side codegen validation (`emit_check.py 128/128`), and cross-platform ARM64 trampoline self-tests (`vm/jit_arm64_trampoline_test.go`). It has **not** been executed natively on ARM64 hardware.

### Quick Start

The Go module path remains `github.com/yuchanns/moelua` for drop-in compatibility with upstream. Clone locally and point `go.mod` to your checkout with `replace` (requires **Go 1.27+**):

```sh
git clone https://github.com/qiyuanhuakai/moelua-jit-lab.git
```

```go
replace github.com/yuchanns/moelua => /path/to/moelua-jit-lab
```

#### Algorithmic Switches & Testing

```sh
# Default: all safe algorithmic rules enabled
MOELUA_JIT_ALG=all  go run ./cmd/moelua -jit script.lua

# Disable all algorithmic replacements (keep general JIT optimizations)
MOELUA_JIT_ALG=off  go run ./cmd/moelua -jit script.lua

# Dry-run: analyze and record telemetry without emitting replacements
MOELUA_JIT_ALG=dry  go run ./cmd/moelua -jit script.lua

# Enable a specific subset of rules
MOELUA_JIT_ALG=r1,r2,r3,r4,r5,r6,r7  go run ./cmd/moelua -jit script.lua

# Tests / official Lua 5.5.1 suite / zero-alloc benchmarks / ARM64 cross-check
go test -count=1 ./...
LUA55_TESTES=/path/to/lua/testes go test -count=1 ./...
go test -run=^$ -bench=BenchmarkGoEmbedZeroAllocCall -benchmem ./vm
GOOS=linux GOARCH=arm64 go vet ./... && GOOS=linux GOARCH=arm64 go build ./...
```

---

## Documentation / 文档

- [`PATCHES.md`](PATCHES.md): complete chronological catalog of all 211 patches (`1`–`211`, `v0.3.8`–`v0.3.24`) / 按时间顺序完整汇总全部 211 项补丁（`1`–`211`，`v0.3.8`–`v0.3.24`）。
- [`docs/benchmarks.md`](docs/benchmarks.md): upstream cross-engine benchmark reference (`Apple M1 Max`, `darwin/arm64`) / 上游跨引擎基准参考数据。

## Acknowledgements / 致谢

- [`yuchanns/moelua`](https://github.com/yuchanns/moelua): the upstream Go Lua 5.5.1 engine, Plan 9 direct-threaded interpreter, noscan Arena + Lua 5.5.1 GC, and native JIT baseline that this lab builds upon.
- [PUC-Rio Lua 5.5.1](https://www.lua.org/): language specification, bytecode format, reference implementation (`third_party/lua`), and official conformance suite (`testes/`).
- [Grace](https://github.com/egoist/grace): mathematical inspiration for recurrence and affine fast-exponentiation structures (independently re-implemented for Lua 5.5.1 runtime semantics).
- [V8](https://v8.dev/) and [QuickJS](https://bellard.org/quickjs/): hidden classes (Shapes), inline caches, prototype-epoch invalidation, and compact 16-byte tagged values.
- [modernc.org/lua](https://pkg.go.dev/modernc.org/lua), [Are We Fast Yet](https://github.com/smarr/are-we-fast-yet), [The Computer Language Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/), and Mike Pall's Lua SciMark 2.0a for benchmark suites and baselines.
