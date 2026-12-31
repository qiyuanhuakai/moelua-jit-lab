# MoeLua JIT Lab

[中文](#中文) | [English](#english)

<p align="center">
  <img src="docs/assets/bench-all-140.svg" alt="MoeLua JIT Lab — Full 140-Benchmark Speedup vs Upstream (4f8d5cd)" width="100%" />
</p>

---

<a id="中文"></a>

## 中文

`moelua-jit-lab` 是基于 [`yuchanns/moelua`](https://github.com/yuchanns/moelua) 的 JIT 编译器与运行时优化研究分支。上游提供纯 Go（`CGO_ENABLED=0`）Lua 5.5.1 实现、Plan 9 直接线索解释器、可选原生 ARM64/AMD64 JIT，以及基于每 `State` 无扫描 Arena 与 Lua 5.5.1 GC 的运行时。

- **当前版本**：**`v0.3.26`**，已同步上游 [`yuchanns/moelua`](https://github.com/yuchanns/moelua) **`4f8d5cd`**（`v0.2.0-alpha.3` + README 基准图更新）。
- **补丁历史**：按时间顺序汇总全部 **255 项有效补丁**（`1`–`255`，覆盖 `v0.3.8`–`v0.3.26`；另注 `a0b121f`/`aa50a9e` `PredSearch` 经审计后回滚），详见 **[`PATCHES.md`](PATCHES.md)**。
- **优化原则**：严格从 SSA 数据依赖、控制流、类型、数学不变量与副作用证明推导优化，禁止依赖基准名称、变量名称、脚本哈希或特定测试常量；无法证明等价时安全回退至原有执行路径。
- **热点探针与诊断**：以 **103 项独立 Lua 基准**（含 8 组成对特征探针 `pair/*` 与 13 项边界专项 `extra/*`）结合 Go `-overlay` 零指令原生 CPU 采样、冷退出/源码行号/堆分配诊断与引擎内置 `AlgStats`/`AlgDiag` 遥测构成优化闭环，详见下文 [JIT 性能热点探针与诊断体系](#jit-性能热点探针与诊断体系)。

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
- **表与运行期优化（`v0.3.26`）**：`arena.sparePages` 动态空闲页池（按 `activePages` 约束上限 `min(8, max(1, activePages/2))` 并计入位图字节）、`table.create` 空数组首写顺序自动特化（`tblExtraAutoSpec` 标志位闭环与精准冷回退）、`Upvalue.stackIdx` 32 位加载、`elimDeadLoopVars` 全区域所有权分析修复（保守处理 `owner==0`），以及 ARM64 `OP_SETLIST` / 10 处自递归 `call1Off` `LDP`/`STP` 偏移越界修复。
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

### 基准测试（`v0.3.26` vs 上游 `4f8d5cd`）

当前核心基准矩阵总计 **103 项独立 Lua 运行时基准**：`upstream` **61 项**（`awfy` 14 + `game` 6 + `scimark` 5 + `own` 4 + `micro` 3 + `pair` 16 + `extra` 13）、`audit12` **12 项**（外部合成负载）、`mixed12` **12 项**（独立混合任务）与 `heldout` **18 项**（留出泛化集，未参与调优）；另新增扩展后的 **37 项纯 Lua `ichor_grace` 外部基准集**（共 **140 项**独立脚本，含 +16 项加密/哈希/压缩/JSON/TOML/排序/AI 内核等真实负载），以及 `from25`（`up-32` 配对对照 `v0.3.25` `5d7a58c`）和 `upstream_algoff`（同 61 项算法开关关闭消融）。

测试环境：Windows/AMD64，Intel Core Ultra 9 275HX，固定逻辑核 `CPU 15`，`GOMAXPROCS=1`，Go 1.27.5，`N=524288`（`upstream`/`from25` 为 `reps=7`，`ichor_grace`/`audit12`/`mixed12`/`heldout`/`upstream_algoff` 为 `reps=5`）。全 140 项逐项对比图见本文顶部 [`docs/assets/bench-all-140.svg`](docs/assets/bench-all-140.svg)：

| 套件 / 子集 | 用例数 | `v0.3.26` vs 基线 | 中位数 | `self_geo` (`opt_off/opt`) | `vs 上游解释器 (off/opt)` | 批量合计 `sum(ops*med_ms)` | `<1×` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`全部 140 项`** | 140 | **`10.1173×`** | **`3.6007×`** | **`18.0381×`** | **`19.5581×`** | `8902.90 → 3843.29 ms`（`2.3165×`） | `4`（`≥0.858×`） |
| **`核心 103 项`** | 103 | **`17.3866×`** | **`9.7678×`** | **`30.5590×`** | **`33.5179×`** | `8411.92 → 3563.27 ms`（`2.3607×`） | `1`（负样本 `0.957×`） |
| **`upstream`（全部）** | 61 | **`32.4110×`** | **`13.0367×`** | **`45.9839×`** | **`50.4303×`** | `8301.57 → 3538.26 ms`（`2.3462×`） | `0` |
| `up-32`（排除 `pair`/`extra`） | 32 | **`2.7447×`** | `2.0631×` | `3.4320×` | `3.9824×` | `8006.30 → 3537.86 ms`（`2.2630×`） | `0` |
| `non-micro-29` | 29 | **`2.3584×`** | `2.0026×` | `2.9961×` | `3.5315×` | `7956.82 → 3534.05 ms`（`2.2515×`） | `0` |
| **`trad-25`（传统基准）** | 25 | **`2.0929×`** | **`1.9597×`** | **`2.8375×`** | **`2.9904×`** | `7295.30 → 3476.59 ms`（**`2.0984×`**） | `0` |
| **`from25`（`up-32` vs `v0.3.25`）** | 32 | **`1.0213×`** | `1.0066×` | `3.4797×` | `3.5260×` | `3621.28 → 3572.58 ms`（`1.0136×`） | `14`（波动区间 `0.907–1.240×`） |
| **`upstream_algoff`**（`MOELUA_JIT_ALG=off`） | 61 | **`4.8645×`** | `4.3904×` | — | `7.5192×` | `8519.27 → 3589.27 ms`（`2.3735×`） | `1`（`own/fibonacci 0.912×`） |
| **`ichor_grace`（纯 Lua 外部集）** | 37 | **`2.2411×`** | **`1.5190×`** | **`4.1577×`** | **`4.3657×`** | `490.98 → 280.02 ms`（`1.7534×`） | `3`（`≥0.858×`） |
| `audit12`（外部合成负载） | 12 | **`5.0928×`** | **`3.0655×`** | `6.5162×` | `8.9429×` | `68.61 → 17.43 ms`（`3.9360×`） | `0` |
| `mixed12`（独立混合任务） | 12 | **`5.2429×`** | **`5.7096×`** | `6.6376×` | `6.4967×` | `37.31 → 6.48 ms`（`5.7549×`） | `0` |
| `heldout`（留出泛化集） | 18 | **`10.6215×`** | **`17.7930×`** | `59.3247×` | `60.4817×` | `4.43 → 1.09 ms`（`4.0608×`） | `1`（负样本 `0.957×`） |

- **全 103 项里程碑**：`v0.3.25 → v0.3.26` 中位数 **`8.8252× → 9.7678×`**（**+10.7%**），几何平均 **`16.3945× → 17.3866×`**，`≥ 8.0×` 项目共 **`53/103`**。
- **传统项目亮点**（`v0.3.26` vs `4f8d5cd`）：`awfy/NBody` **`7.528×`**、`scimark/MC` **`7.294×`**、`game/nbody` **`4.404×`**、`awfy/Mandelbrot` **`4.267×`**、`game/mandelbrot` **`3.402×`**、`scimark/FFT` **`2.577×`**、`awfy/Sieve` **`2.460×`**、`game/binarytrees` **`2.442×`**、`awfy/CD` **`2.129×`**、`awfy/Json` **`2.080×`**、`awfy/Permute` **`2.046×`**、`awfy/Havlak` **`2.003×`**（最低：`game/fannkuchredux 1.145×`、`scimark/SPARSE 1.155×`）。
- **外部 `ichor_grace` 37 项亮点**：`shared_vec_sum` **`20.107×`**、`shared_spectral_norm` **`18.188×`**、`grace_matmul` **`8.720×`**、`std_shared_json` **`7.878×`**、`ichor_mandelbrot` **`7.539×`**、`grace_mandelbrot_4k` **`6.029×`**、`std_ichor_json_strict` **`4.680×`**、`shared_sieve` **`4.531×`**、`ichor_sum_proved` **`4.170×`**、`grace_raytrace` **`3.683×`**（37/37 与 PUC Lua 5.5.1 严格一致；3 项微幅 `<1×`：`grace_vm_dispatch 0.858×`、`shared_nbody 0.919×`、`std_grace_sha512 0.997×`）。
- **`audit12` / `mixed12` 亮点**：`audit12/pcall_mixed` **`62.017×`**、`mixed12/skip_bad` **`46.101×`**、`mixed12/rle` **`28.753×`**、`audit12/ascii` **`25.475×`**、`audit12/sort_custom` **`15.587×`**、`mixed12/moving_box` **`10.319×`**、`mixed12/knapsack` **`9.930×`**、`audit12/recursive` **`9.768×`**、`mixed12/pixel_blend` **`9.174×`**。

### 正确性、验证与架构边界

- **Go 测试套件**：`go test -count=1 ./...`（含 `LUA55_TESTES`）**全部通过**（含上游 `load_dump_test.go`、warning 状态机测试、`proxy_shape_sort_test.go`、`TestRunIsNotBig`、`TestGeneratedInterpFresh`、`TestARM64PairOffsetBounds`、`elim_dead_vars` 与 `table.create` / `spare_pages` 回归测试，以及全部 `sizeof(vm.State) <= 880` 约束）。
- **差分模糊测试**：`TestJITDifferentialFuzzAndMissedOpts` 通过 **454 项 / 0 差异**（对拍 PUC Lua 5.5.1，**`R1..R7` 全活跃**，`off`/`dry` 发射为 `0`）。
- **正确性审计修复（`v0.3.24`–`v0.3.26`）**：在 `v0.3.24`–`v0.3.25` 全量审计修复基础上，`v0.3.26` 经扩展后的 37 项 `ichor_grace` 与 `emit_check.py` 额外捕获并修复 **3 类真实缺陷**：`elimDeadLoopVars` 多用途 `OpGetVar` 误删 `OpSetVar`（`f711dbc`，修复 `std_grace_aes_gcm` 与 `std_ichor_sort`）、`owner == 0` 未引用 `OpGetVar` 保守回归（`edfbda8`，修复 `awfy/NBody`）、以及 ARM64 `OP_SETLIST` + 10 处自递归 `call1Off` `LDP`/`STP` 偏移越界（`3ff8305`，修复 `std_grace_sha512` 与 `std_shared_sha256`）；另有 `a0b121f`（`PredSearch`）经审计后回滚（`aa50a9e`）。
- **构建标签与竞态检查**：`windows/amd64` 与 `linux/arm64` `go vet` / `go build` 全通过；`moeluanojit`、`moeluafloatnil`、`moeluafaithful`、`moeluaregcheck` 4 个构建标签 `go build` 全通过；`cmd/moelua-batch`/`cmd/moelua-slim` `CGO_ENABLED=1 go test -race` 全通过。
- **Lab 检查**：`build_check.py` **16/16**；`emit_check.py` **168/168 PASS**（1,301 次 ARM64 代码生成，0 错误，共享蹦床 `792 B`，SHA-256 `2674ba453fdc3918…`，覆盖全部 37 项 `ichor_grace` 与新增 `checks/*`）。
- **ARM64 边界声明**：`GOOS=linux GOARCH=arm64` 已完成交叉 `go vet`、`go build`、宿主端发射校验（`emit_check.py 168/168`）以及跨平台 ARM64 蹦床与偏移界限自测（`vm/jit_arm64_trampoline_test.go`），**未在真实 ARM64 硬件上原生执行**。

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

- **Current version**: **`v0.3.26`**, synced with upstream [`yuchanns/moelua`](https://github.com/yuchanns/moelua) **`4f8d5cd`** (`v0.2.0-alpha.3` + README benchmark update).
- **Patch history**: all **255 active patches** in chronological order (`1`–`255`, covering `v0.3.8`–`v0.3.26`; `a0b121f`/`aa50a9e` `PredSearch` added & reverted after audit), fully documented in **[`PATCHES.md`](PATCHES.md)**.
- **Design principle**: derive optimizations strictly from SSA data dependencies, control flow, types, mathematical invariants, and side-effect proofs — never from benchmark names, variable names, script hashes, or hard-coded test constants. When equivalence cannot be proved, fall back safely to the original execution path.
- **Hotspot probes & diagnostics**: guided by **103 distinct Lua benchmarks** (including 8 paired feature probes `pair/*` and 13 targeted edge probes `extra/*`), Go `-overlay` zero-instruction native CPU profiling, cold-exit / source-line / Go-heap diagnostic runs, and in-repo `AlgStats` / `AlgDiag` telemetry — see [JIT Performance Hotspot Probes & Diagnostics](#jit-performance-hotspot-probes--diagnostics).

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
- **Table & Runtime Refinements (`v0.3.26`)**: dynamic `arena.sparePages` pool (capped by `min(8, max(1, activePages/2))` with bitmap bytes counted in `BackingBytes`), `table.create` empty-array first sequential write auto-specialization (`tblExtraAutoSpec` lifecycle & targeted bail), 32-bit `Upvalue.stackIdx` Tier-2 loads, region-wide `elimDeadLoopVars` owner analysis (conservatively treating `owner == 0` as `usedOutside`), and ARM64 `OP_SETLIST` + 10 self-recursive `call1Off` `LDP`/`STP` pair-offset bounds fixes.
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

### Benchmarks (`v0.3.26` vs Upstream `4f8d5cd`)

The core benchmark matrix totals **103 distinct Lua runtime benchmarks**: `upstream` **61** (`awfy` 14 + `game` 6 + `scimark` 5 + `own` 4 + `micro` 3 + `pair` 16 + `extra` 13), `audit12` **12** (external synthetic), `mixed12` **12** (independent mixed), and `heldout` **18** (untuned generalization set). In addition, the expanded pure-Lua **`ichor_grace`** external suite now covers **37 scripts** (**140 distinct scripts** total, adding 16 real-world crypto/hash/compression/JSON/TOML/sort/AI-kernel workloads), alongside paired `from25` (`up-32` vs `v0.3.25` `5d7a58c`) and `upstream_algoff` (same 61 with `MOELUA_JIT_ALG=off`).

Measured on Windows/AMD64 (Intel Core Ultra 9 275HX, pinned logical `CPU 15`, `GOMAXPROCS=1`, Go 1.27.5, `N=524288`, `reps=7` for `upstream`/`from25` and `reps=5` for `ichor_grace`/`audit12`/`mixed12`/`heldout`/`upstream_algoff`). See the full 140-benchmark chart at the top of this README ([`docs/assets/bench-all-140.svg`](docs/assets/bench-all-140.svg)):

| Suite / Subset | Cases | `v0.3.26` vs Base | Median | `self_geo` (`opt_off/opt`) | `vs Upstream Interp (off/opt)` | Batch Sum `sum(ops*med_ms)` | `<1×` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`All 140`** | 140 | **`10.1173×`** | **`3.6007×`** | **`18.0381×`** | **`19.5581×`** | `8902.90 → 3843.29 ms` (`2.3165×`) | `4` (`≥0.858×`) |
| **`Core 103`** | 103 | **`17.3866×`** | **`9.7678×`** | **`30.5590×`** | **`33.5179×`** | `8411.92 → 3563.27 ms` (`2.3607×`) | `1` (neg ctrl `0.957×`) |
| **`upstream` (all)** | 61 | **`32.4110×`** | **`13.0367×`** | **`45.9839×`** | **`50.4303×`** | `8301.57 → 3538.26 ms` (`2.3462×`) | `0` |
| `up-32` (excl. `pair`/`extra`) | 32 | **`2.7447×`** | `2.0631×` | `3.4320×` | `3.9824×` | `8006.30 → 3537.86 ms` (`2.2630×`) | `0` |
| `non-micro-29` | 29 | **`2.3584×`** | `2.0026×` | `2.9961×` | `3.5315×` | `7956.82 → 3534.05 ms` (`2.2515×`) | `0` |
| **`trad-25` (`awfy`+`game`+`scimark`)** | 25 | **`2.0929×`** | **`1.9597×`** | **`2.8375×`** | **`2.9904×`** | `7295.30 → 3476.59 ms` (**`2.0984×`**) | `0` |
| **`from25` (`up-32` vs `v0.3.25`)** | 32 | **`1.0213×`** | `1.0066×` | `3.4797×` | `3.5260×` | `3621.28 → 3572.58 ms` (`1.0136×`) | `14` (noise band `0.907–1.240×`) |
| **`upstream_algoff`** (`MOELUA_JIT_ALG=off`) | 61 | **`4.8645×`** | `4.3904×` | — | `7.5192×` | `8519.27 → 3589.27 ms` (`2.3735×`) | `1` (`own/fibonacci 0.912×`) |
| **`ichor_grace` (pure-Lua external)** | 37 | **`2.2411×`** | **`1.5190×`** | **`4.1577×`** | **`4.3657×`** | `490.98 → 280.02 ms` (`1.7534×`) | `3` (`≥0.858×`) |
| `audit12` (external synthetic) | 12 | **`5.0928×`** | **`3.0655×`** | `6.5162×` | `8.9429×` | `68.61 → 17.43 ms` (`3.9360×`) | `0` |
| `mixed12` (independent mixed) | 12 | **`5.2429×`** | **`5.7096×`** | `6.6376×` | `6.4967×` | `37.31 → 6.48 ms` (`5.7549×`) | `0` |
| `heldout` (generalization) | 18 | **`10.6215×`** | **`17.7930×`** | `59.3247×` | `60.4817×` | `4.43 → 1.09 ms` (`4.0608×`) | `1` (neg ctrl `0.957×`) |

- **103-benchmark milestone**: `v0.3.25 → v0.3.26` median **`8.8252× → 9.7678×`** (**+10.7%**), geomean **`16.3945× → 17.3866×`**, with **`53/103 ≥ 8.0×`**.
- **Traditional benchmark highlights** (`v0.3.26` vs `4f8d5cd`): `awfy/NBody` **`7.528×`**, `scimark/MC` **`7.294×`**, `game/nbody` **`4.404×`**, `awfy/Mandelbrot` **`4.267×`**, `game/mandelbrot` **`3.402×`**, `scimark/FFT` **`2.577×`**, `awfy/Sieve` **`2.460×`**, `game/binarytrees` **`2.442×`**, `awfy/CD` **`2.129×`**, `awfy/Json` **`2.080×`**, `awfy/Permute` **`2.046×`**, `awfy/Havlak` **`2.003×`** (minimum: `game/fannkuchredux 1.145×`, `scimark/SPARSE 1.155×`).
- **Expanded `ichor_grace` (37 pure-Lua scripts) highlights**: `shared_vec_sum` **`20.107×`**, `shared_spectral_norm` **`18.188×`**, `grace_matmul` **`8.720×`**, `std_shared_json` **`7.878×`**, `ichor_mandelbrot` **`7.539×`**, `grace_mandelbrot_4k` **`6.029×`**, `std_ichor_json_strict` **`4.680×`**, `shared_sieve` **`4.531×`**, `ichor_sum_proved` **`4.170×`**, `grace_raytrace` **`3.683×`** (37/37 SHA-256 parity with PUC Lua 5.5.1; 3 minor `<1×`: `grace_vm_dispatch 0.858×`, `shared_nbody 0.919×`, `std_grace_sha512 0.997×`).
- **`audit12` / `mixed12` highlights**: `audit12/pcall_mixed` **`62.017×`**, `mixed12/skip_bad` **`46.101×`**, `mixed12/rle` **`28.753×`**, `audit12/ascii` **`25.475×`**, `audit12/sort_custom` **`15.587×`**, `mixed12/moving_box` **`10.319×`**, `mixed12/knapsack` **`9.930×`**, `audit12/recursive` **`9.768×`**, `mixed12/pixel_blend` **`9.174×`**.

### Correctness, Verification & Architecture Boundary

- **Go test suite**: `go test -count=1 ./...` with `LUA55_TESTES` **passes across all packages** (including upstream `load_dump_test.go`, warning state-machine tests, `proxy_shape_sort_test.go`, `TestRunIsNotBig`, `TestGeneratedInterpFresh`, `TestARM64PairOffsetBounds`, `elim_dead_vars` / `table.create` / `spare_pages` regression tests, and all `sizeof(vm.State) <= 880` checks).
- **Differential fuzzing**: `TestJITDifferentialFuzzAndMissedOpts` passes **454 cases / 0 mismatches** vs PUC Lua 5.5.1 with **`R1..R7` all active** (and `off`/`dry` emitting `0`).
- **Correctness audit fixes (`v0.3.24`–`v0.3.26`)**: building on the `v0.3.24`–`v0.3.25` audit fixes, expanded `ichor_grace` (37 scripts) and `emit_check.py` caught **3 additional real bugs** fixed in `v0.3.26`: `elimDeadLoopVars` deleting `OpSetVar` for multi-use `OpGetVar` (`f711dbc`, fixing `std_grace_aes_gcm` & `std_ichor_sort`), conservative `owner == 0` `OpGetVar` handling (`edfbda8`, fixing `awfy/NBody`), and ARM64 `OP_SETLIST` + 10 self-recursive `call1Off` `LDP`/`STP` pair-offset overflows (`3ff8305`, fixing `std_grace_sha512` & `std_shared_sha256`). `a0b121f` (`PredSearch`) was reverted in `aa50a9e` after audit.
- **Build tags & race checks**: `go vet` and `go build` pass on `windows/amd64` and `linux/arm64`; `go build` passes for `-tags moeluanojit`, `moeluafloatnil`, `moeluafaithful`, and `moeluaregcheck`; `CGO_ENABLED=1 go test -race` passes on `cmd/moelua-batch` and `cmd/moelua-slim`.
- **Lab checks**: `build_check.py` **16/16**; `emit_check.py` **168/168 PASS** (1,301 ARM64 codegen blobs, 0 errors, shared trampoline `792 B`, SHA-256 `2674ba453fdc3918…`, covering all 37 `ichor_grace` scripts and new `checks/*`).
- **ARM64 boundary disclosure**: `GOOS=linux GOARCH=arm64` is verified via cross `go vet`, cross `go build`, host-side codegen validation (`emit_check.py 168/168`), and cross-platform ARM64 trampoline & pair-offset self-tests (`vm/jit_arm64_trampoline_test.go`). It has **not** been executed natively on ARM64 hardware.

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

- [`PATCHES.md`](PATCHES.md): complete chronological catalog of all 255 active patches (`1`–`255`, `v0.3.8`–`v0.3.26`) / 按时间顺序完整汇总全部 255 项有效补丁（`1`–`255`，`v0.3.8`–`v0.3.26`）。
- [`docs/benchmarks.md`](docs/benchmarks.md): upstream cross-engine benchmark reference (`Apple M1 Max`, `darwin/arm64`) / 上游跨引擎基准参考数据。

## Acknowledgements / 致谢

- [`yuchanns/moelua`](https://github.com/yuchanns/moelua): the upstream Go Lua 5.5.1 engine, Plan 9 direct-threaded interpreter, noscan Arena + Lua 5.5.1 GC, and native JIT baseline that this lab builds upon.
- [PUC-Rio Lua 5.5.1](https://www.lua.org/): language specification, bytecode format, reference implementation (`third_party/lua`), and official conformance suite (`testes/`).
- [Grace](https://github.com/egoist/grace): mathematical inspiration for recurrence and affine fast-exponentiation structures (independently re-implemented for Lua 5.5.1 runtime semantics).
- [V8](https://v8.dev/) and [QuickJS](https://bellard.org/quickjs/): hidden classes (Shapes), inline caches, prototype-epoch invalidation, and compact 16-byte tagged values.
- [modernc.org/lua](https://pkg.go.dev/modernc.org/lua), [Are We Fast Yet](https://github.com/smarr/are-we-fast-yet), [The Computer Language Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/), and Mike Pall's Lua SciMark 2.0a for benchmark suites and baselines.
