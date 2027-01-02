# MoeLua JIT Lab

[中文](#中文) | [English](#english)

<p align="center">
  <img src="docs/assets/bench-v0334.svg" alt="MoeLua v0.3.34 · Windows AMD64 (CPU 15)" width="100%" />
</p>

---

<a id="中文"></a>

## 中文

`moelua-jit-lab` 是基于 [`yuchanns/moelua`](https://github.com/yuchanns/moelua) 的 JIT 编译器与运行时优化研究分支。上游提供纯 Go（`CGO_ENABLED=0`）Lua 5.5.1 实现、Plan 9 直接线索解释器、可选原生 ARM64/AMD64 JIT，以及基于每 `State` 无扫描 Arena 与 Lua 5.5.1 GC 的运行时。

- **当前版本 [v0.3.34](https://github.com/qiyuanhuakai/moelua-jit-lab/releases/tag/v0.3.34)**，基于上游 `4f8d5cd`。
- [补丁记录](PATCHES.md)共 305 个条目，含工具与正确性修复。本版在 4 条正交优化主线合入 12 个 AMD64 + ARM64 对称原子提交：编译延迟与 W^X Slab/OSR 直编 Tier-2、分隔离 GC 页与虚拟代理元表/内联 `1..4` 小数组、多块 DAG 内联器与高阶切片融合、硬件 RSB 影子栈自递归与迭代树归约。
- **优化原则**：严格从 SSA 数据依赖、控制流、类型、数学不变量与副作用证明推导优化，禁止依赖基准名称、变量名称、脚本哈希或特定测试常量；无法证明等价时安全回退至原有执行路径。
- **热点探针与诊断**：以 **140 项 Lua 基准**（含 8 组成对特征探针 `pair/*` 与 13 项边界专项 `extra/*` 和 37 项 Ichor / Grace 移植脚本）结合 Go `-overlay` 零指令原生 CPU 采样、冷退出/源码行号/堆分配诊断与引擎内置 `AlgStats`/`AlgDiag` 遥测构成优化闭环，详见下文 [JIT 性能热点探针与诊断体系](#jit-性能热点探针与诊断体系)。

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
- **通用 SSA/OOP/循环与控制流突破（`v0.3.25`）**：受守卫条件 `error(const, 0)` 叶函数 `pcall` 内联、`AlgR7` 精确二进缩放浮点求和、按需懒编译 7 个重量级蹦床助手、`OpLoadProtoField` 原型表 `__index` 读取与 LICM、字典表 `OP_GETFIELD`/`OP_SELF` `icEnvSlot` 快路径、`OP_SETTABUP` `icOwnSlot` 快路径、单态 `*Proto` 闭包数组叶内联与同帧未别名开放上值放行、动态 1/2-Shape 统一表数组 BCE 与 2 路多态可变 `OP_SELF` 叶内联、2 参纯二元整数自递归（`pureBinRec2Plan`）、递减循环尾迭代剥离 `TailPeelBCE` 与哈希键 `0` 快路径、分支无跳转 SSE2 `OpSelectF` / `if-conversion`、精确内层 `BatchPoll`、循环索引取模强度削减（`strengthReduceIdxMod`）以及热点预首部寄存器优先分配。
- **表与运行期优化（`v0.3.26`–`v0.3.27`）**：`arena.sparePages` 动态空闲页池（`v0.3.27` 修复释放小页/共享页跳过裁剪的残留缺陷，按 `min(8, max(1, activePages/2))` 全分支强制约束并计入位图字节）、`table.create` 空数组首写顺序自动特化、`Upvalue.stackIdx` 32 位加载、`elimDeadLoopVars` 全区域所有权修复、ARM64 `OP_SETLIST`/`call1Off` `LDP`/`STP` 偏移修复、零分配 `feedbackQuickSig` Tier-2 无效果记忆化与 `protoHasLoop` 缓存（`noEffect` `304 → 246`、`sigSkips=49`、`optLoops=35` 零损失），以及 AMD64/ARM64 对称基线自身槽叶方法内联（布尔 DAG、比较与事务性写回，支持 `cArg==1/2`）。
- **编译、GC、OOP、高阶融合与自递归突破（`v0.3.34`）**：256 KiB 严格 W^X `execmem` Slab 子分配器与零拷贝 `FinishBytes`、按需外置闭包助手、解释器预热循环 OSR + 首编直达 Tier-2；隔离式 GC Slab 页与位图按字批清扫、延迟物化虚拟 `{__index = Class}` 代理元表、`Table.inlineSlots` 内联 `1..4` 元素纯数组；通用多块基线 DAG 内联器（支持 `OP_TAILCALL`、事务性尾写与 4 路多态 Shape）、`OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL` 高阶切片融合与预闭包消除；单态 `OP_SELF` + 参数 + 叶调用融合、硬件 `CALL`/`RET` RSB 影子栈自递归（零 `vm.State` 增重），以及通用迭代式二叉树自递归归约（全部 12 项均实现 AMD64 + ARM64 对称发射）。
- **排序与 Go 嵌入**：无分支 NaN 池化 11 位 `radixSortFloat64Checked`（`>= 512`，小数组/含 NaN/受限模式回退至上游 Lua 5.5 `auxsort`）、纯严格 `OP_LT` 比较器快路径，以及零额外分配 `Call0` / `Call1Int` / `Call1Float` / `CallInto` 宿主调用接口。

### JIT 性能热点探针与诊断体系

本项目的每一项补丁均由「探针隔离 → 原生热点定位 → 诊断归因 → 回归验证」闭环驱动，将正式计时与插桩诊断严格分离：

1. **可控语言特征探针（`pair/*` 16 项与 `extra/*` 13 项）**：
   - **成对特征探针（`pair/*`）**：包含 8 组 Lua 5.1 兼容对照（`field` 不变字段读取、`nested` 嵌套字段、`call` 数值叶函数、`method` `SELF` 方法调用、`intrinsic` `math.sqrt` 别名、`slice` 单字符切片取字节、`alloc` 短命表构造、`stride` 数组步长 1 vs 2）。每对通过 `extra_cost = (JIT_B / JIT_A) / (默认_B / 默认_A)` 精准隔离单个语言特征开销。
   - **专项边界探针（`extra/*`）**：覆盖字段更新/别名、多槽、动态接收者、间接字段、混合循环、逃逸分配、条件分支累加、`pcall` 返回值、形态回退（`shape_fallback`）及 `__newindex` 代理等场景；全部探针均校验精确数值结果并对照 PUC Lua 5.5.1。
2. **零指令开销原生机器码 CPU 热点采样**：
   - 配套外部 Lab 工具通过 Go `-overlay` 在**编译期**记录每段机器码边界（`bytecode`、`loop_preheader`、`loop_vec`、`loop_scalar`、`loop_epilogue`、`loop_poll`、`loop_deopt`、`cold`、`poll`、`trampoline`），**不向 JIT 机器码插入任何额外指令**。
   - 将 Go CPU profile 叶子 PC 映射回对应字节码行号与循环子区，并结合自动瓶颈分诊（`cold_exit_bound`、`gc_bound`、`native_callback_bound` 等）排序优化优先级。
3. **冷退出上下文、源码位置与独立堆探针**：
   - 在独立于正式计时的诊断进程中采集按操作码汇总的 `native_to_go_by_opcode`、细粒度 `exit_context`（`SETFIELD` / `SELF` / `NEWTABLE` / `TAILCALL` / `CLOSURE` / `CALL` / 位运算）、Lua 函数首行 / 行号 / PC 级冷退出位置（`sites`）、Tier-2 编译与去优化计数（`region` / `tier2` / `build_reject` / `opt_reject` / `regalloc_reject` / `for_resume` / `preheader_pass` / `body_deopt`），以及进程级 Go 堆分配与 GC 次数（`heap`）。
4. **引擎内置遥测与验证闭环**：
   - 仓库内置 `MOELUA_JIT_ALG`（`all` / `off` / `dry` / 逐规则）与 `AlgStats` / `AlgDiag`（识别 / 发射 / 执行 / 拒绝 / 回退遥测）、`vm/jit_feedback.go` 类型与 `preheader` 失败反馈、SHA-256 离线 PGO 缓存、`cmd/benchcmp` 独立子进程峰值 RSS 探针、454 项 PUC Lua 5.5.1 自动差分模糊测试，以及跨平台 ARM64 蹦床自测。
   - 外部 Python / Go `-overlay` 热点探针与离线看板工具保留在仓库之外，以维持 Go 模块零额外依赖。

### 基准测试 · v0.3.34

Windows AMD64 锁核 `CPU 15` 交错对拍（与 `v0.3.33` `3bf857d` 对比 7 轮，`UP-32` **31/32** 项提速）：`UP-32` 几何平均 **`1.1785×`（+17.85%）**，`TRAD-25` **`1.2171×`（+21.71%）**，批总耗时 **`2716.05 → 1479.71 ms`（`1.8355×`，-1236.3 ms）**。核心突破包括 `awfy/Havlak` **`2.073×`**（`2004 → 967 ms`）、`game/binarytrees` **`2.024×`**（`39.8 → 19.7 ms`）、`awfy/Richards` **`1.581×`**、`awfy/CD` **`1.560×`**、`awfy/DeltaBlue` **`1.415×`**、`awfy/Storage` **`1.412×`**、`awfy/Json` **`1.318×`**、`game/fannkuchredux` **`1.266×`**、`awfy/Permute` **`1.253×`** 与 `awfy/Queens` **`1.132×`**。三态冷/预加载/热态总耗时分别为 `1471.2 / 1449.9 / 1401.2 ms`（`cold/warm` 几何平均 `1.672×`）。

| Lua 脚本组 | 项数 | 对上游 `4f8d5cd`（默认） | 中位数 | 对上游（`alg=off`） | 对 `v0.3.33`（7 轮） |
|---|---:|---:|---:|---:|---:|
| **UP-32** | 32 | **3.2545×**（32/32 ≥ 1×） | 2.4917× | 3.2110× | **1.1785×（+17.85%）** |
| **TRAD-25**（`awfy`/`game`/`scimark`） | 25 | **2.6064×**（25/25 ≥ 1×） | 2.3210× | 2.6442× | **1.2171×（+21.71%）** |
| Pair + Extra | 29 | 502.17× | 423.46× | 10.2836× | — |
| Audit + Mixed | 24 | 5.3211× | 4.0055× | — | — |
| Held-out | 18 | 8.9155× | 8.9768× | — | — |
| Ichor / Grace（纯 Lua 移植） | 37 | **3.1452×**（36/37 ≥ 1×） | 2.3666× | — | — |
| **All 140** | **140** | **11.3433×**（135/140 ≥ 1×） | **4.4539×** | — | — |

所有数据均在 Windows AMD64 实机锁核 `CPU 15` 交错采样（`upstream` 与 `from33` 各 7 轮，外部套件与 `alg=off` 各 5 轮），按每项耗时中位数计算速度比并严格校验 PUC Lua 5.5.1 输出一致。`Pair + Extra` 与部分 `Held-out` 探针命中 `AlgR1`–`AlgR7` 算法替换；关闭算法替换（`MOELUA_JIT_ALG=off`）后 `TRAD-25` 仍保持 `2.6442×`、`Pair + Extra` 保持 `10.2836×`。

[交互看板](https://github.com/qiyuanhuakai/moelua-jit-lab/releases/download/v0.3.34/MoeLua-JIT-Dashboard-v0.3.34.html) · [补丁总览](PATCHES.md) · [闭包探针](tools/callback-profile/README.md)

![140 项实机分项结果](docs/assets/bench-all-140.svg)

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

- **Current release [v0.3.34](https://github.com/qiyuanhuakai/moelua-jit-lab/releases/tag/v0.3.34)**, based on upstream `4f8d5cd`.
- [Patch history](PATCHES.md) lists 305 entries including tools and fixes. This release lands 12 symmetric AMD64 + ARM64 atomic commits across 4 orthogonal tracks: W^X `execmem` slab + OSR direct Tier-2 compile, segregated GC slab pages + virtual proxy metatables + inline `1..4`-element arrays, multi-block baseline DAG inliner + HOF slice fusion, and hardware RSB self-recursion + iterative binary-tree reduction.
- **Design principle**: derive optimizations strictly from SSA data dependencies, control flow, types, mathematical invariants, and side-effect proofs — never from benchmark names, variable names, script hashes, or hard-coded test constants. When equivalence cannot be proved, fall back safely to the original execution path.
- **Hotspot probes & diagnostics**: guided by **140 Lua workloads** (including 8 paired feature probes `pair/*` and 13 targeted edge probes `extra/*` and 37 Lua ports), Go `-overlay` zero-instruction native CPU profiling, cold-exit / source-line / Go-heap diagnostic runs, and in-repo `AlgStats` / `AlgDiag` telemetry — see [JIT Performance Hotspot Probes & Diagnostics](#jit-performance-hotspot-probes--diagnostics).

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
- **General SSA/OOP/Loop Breakthroughs (`v0.3.25`)**: guarded conditional `error(const, 0)` leaf `pcall` inlining, `AlgR7` exact dyadic float sum, lazy on-demand compilation of 7 heavy table/metatable trampoline helpers, Tier-2 prototype-table `__index` reads (`OpLoadProtoField`) with LICM, dict-mode `OP_GETFIELD`/`OP_SELF` `icEnvSlot` fast path, `OP_SETTABUP` `icOwnSlot` fast path, monomorphic-proto closure-array leaf inlining with unaliased same-frame open upvalues, dynamic 1/2-shape uniform table array BCE and 2-way polymorphic mutating `OP_SELF` leaf inlining, 2-arg pure binary integer self-recursion (`pureBinRec2Plan`), countdown `TailPeelBCE` and hash key-0 fast path, branchless SSE2 `OpSelectF` / `if-conversion`, exact inner-loop `BatchPoll`, `strengthReduceIdxMod`, and hot-preheader regalloc prioritization.
- **Table & Runtime Refinements (`v0.3.26`–`v0.3.27`)**: dynamic `arena.sparePages` pool (`v0.3.27` fixes unconditional trimming on every `reclaimEmptyPage` branch via `min(8, max(1, activePages/2))`), `table.create` auto-specialization, 32-bit `Upvalue.stackIdx` Tier-2 loads, region-wide `elimDeadLoopVars` fixes, ARM64 `OP_SETLIST`/`call1Off` `LDP`/`STP` bounds fixes, zero-alloc `feedbackQuickSig` Tier-2 no-effect memoization + `protoHasLoop` caching (`noEffect` `304 → 246`, `sigSkips=49`, `optLoops=35` preserved), and symmetric AMD64/ARM64 baseline own-slot leaf inlining (bool DAGs, comparisons, transactional setters with `cArg==1/2`).
- **Compile Latency, GC/Layout, OOP/HOF & Self-Recursion Breakthroughs (`v0.3.34`)**: 256 KiB strict W^X disjoint-page `execmem` slab sub-allocator, zero-copy `FinishBytes`, lazy out-of-line closure helpers, and interpreter-warmed loop OSR with direct Tier-2 compilation; segregated GC slab pages with word-batched page-linear sweep, lazy-materialized virtual `{__index = Class}` proxy metatables, and inline `1..4`-element pure arrays in `Table.inlineSlots`; general multi-block baseline DAG inliner (`OP_CALL`/`OP_TAILCALL`, transactional tail writes, 4-way polymorphic receiver shapes) and higher-order `OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL` slice-loop fusion / pre-closure elision; monomorphic `OP_SELF` + arg-setup + leaf call fusion, hardware `CALL`/`RET` RSB shadow-stack self-recursion (`0 B` added to `vm.State`), and general iterative binary-tree self-recursion reduction (all 12 commits symmetric on AMD64 + ARM64).
- **Sorting & Zero-Alloc Go Embedding**: branchless-NaN pooled 11-bit `radixSortFloat64Checked` (`>= 512`, falling back to upstream Lua 5.5 `auxsort` for small/NaN/guarded paths), pure strict `OP_LT` comparator fast paths, and zero-allocation `Call0` / `Call1Int` / `Call1Float` / `CallInto` host entry points.

### JIT Performance Hotspot Probes & Diagnostics

Every patch is driven by a strict "isolate via probe → pinpoint native hotspot → attribute exits → verify parity" loop, keeping timed runs completely separate from diagnostic instrumentation:

1. **Controlled Language-Feature Probes (`pair/*` 16 cases & `extra/*` 13 cases)**:
   - **Paired probes (`pair/*`)**: 8 Lua 5.1-compatible A/B pairs (`field`, `nested`, `call`, `method`, `intrinsic`, `slice`, `alloc`, `stride`) isolating single-feature overhead via `extra_cost = (JIT_B / JIT_A) / (interp_B / interp_A)`.
   - **Targeted edge probes (`extra/*`)**: 13 workloads covering field update/aliasing, many slots, changing receivers, indirect arrays, mixed loops, escaping allocations, branched accumulation, `pcall` return values, `shape_fallback`, and `__newindex` proxies — all checked against exact PUC Lua 5.5.1 outputs.
2. **Zero-Instruction-Overhead Native CPU Hotspot Profiling**:
   - External lab tooling uses Go `-overlay` to record compile-time machine-code spans (`bytecode`, `loop_preheader`, `loop_vec`, `loop_scalar`, `loop_epilogue`, `loop_poll`, `loop_deopt`, `cold`, `poll`, `trampoline`) **without emitting any extra instructions into JIT code**.
   - Go CPU profile leaf PCs are mapped back to source lines and loop sub-regions, feeding automatic bottleneck triage (`cold_exit_bound`, `gc_bound`, `native_callback_bound`, etc.).
3. **Cold-Exit Context, Source-Line & Heap Probes**:
   - Dedicated diagnostic subprocesses collect `native_to_go_by_opcode`, fine-grained `exit_context` (`SETFIELD` / `SELF` / `NEWTABLE` / `TAILCALL` / `CLOSURE` / `CALL` / bitwise), function-line / line / PC cold-exit `sites`, Tier-2 compile/reject/deopt counters (`region`, `tier2`, `build_reject`, `opt_reject`, `regalloc_reject`, `for_resume`, `preheader_pass`, `body_deopt`), and Go `heap` allocation/GC counters.
4. **In-Repo Telemetry & Verification Loop**:
   - Built into the repo: `MOELUA_JIT_ALG` (`all` / `off` / `dry` / per-rule) with `AlgStats` / `AlgDiag` (recognized / emitted / executed / rejected / fallback counters), `vm/jit_feedback.go` type and `preheader` failure feedback, SHA-256 offline PGO cache, `cmd/benchcmp` isolated subprocess peak-RSS probe, the 454-case PUC Lua 5.5.1 differential fuzzer, and cross-platform ARM64 trampoline self-tests.
   - External Python / Go `-overlay` probe scripts and offline HTML dashboards remain outside the repo to keep the Go module dependency-free.

### Benchmarks · v0.3.34

On Windows AMD64 (pinned CPU 15, 7 interleaved reps vs `v0.3.33` `3bf857d`), **31/32** UP-32 benchmarks improved: UP-32 geomean **`1.1785×` (+17.85%)**, TRAD-25 geomean **`1.2171×` (+21.71%)**, and total UP-32 batch time dropped **`2716.05 → 1479.71 ms` (`1.8355×`, -1236.3 ms)**. Headline speedups vs `v0.3.33`: `awfy/Havlak` **`2.073×`** (`2004 → 967 ms`), `game/binarytrees` **`2.024×`** (`39.8 → 19.7 ms`), `awfy/Richards` **`1.581×`**, `awfy/CD` **`1.560×`**, `awfy/DeltaBlue` **`1.415×`**, `awfy/Storage` **`1.412×`**, `awfy/Json` **`1.318×`**, `game/fannkuchredux` **`1.266×`**, `awfy/Permute` **`1.253×`**, and `awfy/Queens` **`1.132×`**. Across regimes (`modes_bench`, 5 reps), UP-32 batch sums are `1471.2 ms` cold / `1449.9 ms` preloaded / `1401.2 ms` warm (`cold/warm` geomean `1.672×`).

| Lua suite | Count | vs upstream `4f8d5cd` (default) | Median | vs upstream (`alg=off`) | vs `v0.3.33` (7 reps) |
|---|---:|---:|---:|---:|---:|
| **UP-32** | 32 | **3.2545×** (32/32 ≥ 1×) | 2.4917× | 3.2110× | **1.1785× (+17.85%)** |
| **TRAD-25** (`awfy`/`game`/`scimark`) | 25 | **2.6064×** (25/25 ≥ 1×) | 2.3210× | 2.6442× | **1.2171× (+21.71%)** |
| Pair + Extra | 29 | 502.17× | 423.46× | 10.2836× | — |
| Audit + Mixed | 24 | 5.3211× | 4.0055× | — | — |
| Held-out | 18 | 8.9155× | 8.9768× | — | — |
| Ichor / Grace (Lua ports) | 37 | **3.1452×** (36/37 ≥ 1×) | 2.3666× | — | — |
| **All 140** | **140** | **11.3433×** (135/140 ≥ 1×) | **4.4539×** | — | — |

All numbers are native Windows AMD64 pinned-CPU 15 interleaved paired medians (7 reps for `upstream`/`from33`, 5 reps for external suites and `alg=off`), verified for exact PUC Lua 5.5.1 output parity on all 140/140 cases. `Pair + Extra` and targeted `Held-out` micro-kernels trigger `AlgR1`–`AlgR7` algorithmic replacements; with `MOELUA_JIT_ALG=off`, `TRAD-25` remains `2.6442×` and `Pair + Extra` `10.2836×`.

[Dashboard](https://github.com/qiyuanhuakai/moelua-jit-lab/releases/download/v0.3.34/MoeLua-JIT-Dashboard-v0.3.34.html) · [Patch history](PATCHES.md) · [140 workloads](docs/assets/bench-all-140.svg) · [Callback diagnostics](tools/callback-profile/README.md)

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

- [Patch history / 补丁历史](PATCHES.md) · [Release report / 验证记录](docs/v0.3.33.md) · [Callback profiler / 闭包诊断](tools/callback-profile/README.md)
- [`docs/benchmarks.md`](docs/benchmarks.md): upstream cross-engine benchmark reference (`Apple M1 Max`, `darwin/arm64`) / 上游跨引擎基准参考数据。

## Acknowledgements / 致谢

- [`yuchanns/moelua`](https://github.com/yuchanns/moelua): the upstream Go Lua 5.5.1 engine, Plan 9 direct-threaded interpreter, noscan Arena + Lua 5.5.1 GC, and native JIT baseline that this lab builds upon.
- [PUC-Rio Lua 5.5.1](https://www.lua.org/): language specification, bytecode format, reference implementation (`third_party/lua`), and official conformance suite (`testes/`).
- [Grace](https://github.com/egoist/grace): mathematical inspiration for recurrence and affine fast-exponentiation structures (independently re-implemented for Lua 5.5.1 runtime semantics).
- [V8](https://v8.dev/) and [QuickJS](https://bellard.org/quickjs/): hidden classes (Shapes), inline caches, prototype-epoch invalidation, and compact 16-byte tagged values.
- [modernc.org/lua](https://pkg.go.dev/modernc.org/lua), [Are We Fast Yet](https://github.com/smarr/are-we-fast-yet), [The Computer Language Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/), and Mike Pall's Lua SciMark 2.0a for benchmark suites and baselines.
