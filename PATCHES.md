# MoeLua JIT Lab 补丁总览与技术说明（`v0.3.8`–`v0.3.34`）

> 本文按时间顺序记录从 `v0.3.8` 到 `v0.3.34` 的 305 个条目，含诊断工具与正确性修复。历史回滚另注。编号不代表可独立开启的优化数量。
> 上游基准：原基于 `yuchanns/moelua` `9dfa7c2`，自 **`v0.3.23`** 起合入 `9dfa7c2..4f8d5cd`（`v0.2.0-alpha.3`）并切换至新基线 **`4f8d5cd`**。

## 演进总览与里程碑

| 版本 / 阶段 | 序号范围 | 提交范围 | 补丁数 | 标签 | 核心主题 |
|---|---|---|---:|---|---|
| **`v0.3.8`** | `1–60` | `e6571ae` | 60 | `v0.3.8` | Arena 内联分配、表/Shape IC、Tier-1/Tier-2 框架、首批循环与数学优化 |
| **`v0.3.9` / `B0`** | `61–74` | `26fe09b`–`3fe944a` | 14 | `p62`–`p67`, `B0` | 修复 `#52`/`#57`/`#58` 已知问题；建立解耦 SSA 算法框架与 R1–R5 |
| **`v0.3.10`** | `75` | `d75962c` | 1 | `v0.3.10` | 共享蹦床 `OP_CALL setmetatable`、`assert`/`setmeta` 快速重入 |
| **`v0.3.11`** | `76–80` | `b152897`–`33bd4fc` | 5 | `v0.3.11` | 浮点基数排序、R3 零溢出、字典/黑表快路径、GC 批清扫、开放参数调用 |
| **`v0.3.12`–`v0.3.13`** | `81–89` | `451ffcd`–`4134978` | 9 | `v0.3.12`, `v0.3.13` | PGO 与 355 项差分模糊器、SRA/逃逸、DBM 关系分析、超优化与整数哈希 IC |
| **`v0.3.14`–`v0.3.15`** | `90–115` | `93b20ce`–`21373da` | 26 | `v0.3.15` | 字符串 SSA 融合、周期归约统一开关 `MOELUA_JIT_ALG`、嵌套循环、纯叶内联、SOR 4× |
| **`v0.3.16`** | `116–132` | `2152474`–`0374dfe` | 17 | `v0.3.16` | 泛型叶 `pcall`/调用内联、`OP_POWK`、任意模周期归约、元方法内联、`OpNewTableSmall` |
| **`v0.3.17`–`v0.3.18`** | `133–146` | `5d350f2`–`f483f59` | 14 | `v0.3.18` | R6 安全尾段环形写入消除、数组追加原生化、SIMD 周期扫描、R6 纳入差分模糊 |
| **`v0.3.19`** | `147–161` | `20e64d3`–`30313c1` | 15 | `v0.3.19` | `OpLenTable`、2 项 PIC、尾部参数展开、`InnerWhile` 调优、常量 `OpModI` |
| **`v0.3.20`** | `162–172` | `fcf61f3`–`04370f9` | 11 | `v0.3.20` | 多嵌套 `while`、`string.char(unpack)` 融合、精确浮点 `OP_MODK`、**R7 Stage 1** |
| **`v0.3.21`** | `173–184` | `5a9a77f`–`87fe4e7` | 12 | `v0.3.21` | `arrGeneric nil` 写入、`Assembler` 池化、GM 魔数取模、GC/头页摘链、**R7 Stage 2** |
| **`v0.3.22`** | `185–194` | `5df7a49`–`0c2780c` | 10 | `v0.3.22` | `MOVSD → MOVAPD`、SRA/`5..8` 预塑形、字段 `*Table` 复用、4× 浮点归约、**R7 Stage 3** |
| **`v0.3.23`** | `195` | `c194857` | 1 | `v0.3.23` | 三路合并上游 `9dfa7c2..4f8d5cd`（`v0.2.0-alpha.3`）并切换新基线 `4f8d5cd` |
| **`v0.3.24`** | `196–211` | `6f7c8eb`–`3aa52f9` | 16 | `v0.3.24` | 文档完善、冷启动/内存瘦身与精简/批处理 CLI、全面正确性审计修复（含 ARM64 跨平台蹦床自测） |
| **`v0.3.25`** | `212–247` | `a38c358`–`6e99f45` | 36 | `v0.3.25` | 条件错误叶 `pcall` 内联、R7 二进浮点、懒编译蹦床助手、`__index` `OpLoadProtoField`、字典表 `icEnvSlot`、2 路多态可变 `OP_SELF`、2 参二元自递归、尾剥离 BCE、SSE2 `OpSelectF` 与 11 项审计加固（103 项中位数 `4.00× → 8.83×`） |
| **`v0.3.26`** | `248–255` | `61e3d5a`–`3ff8305` | 8 | `v0.3.26` | `arena.sparePages` 动态页池与记账修复、`Upvalue.stackIdx` 32 位加载、`table.create` 空数组首写自动特化与生命周期收口、`elimDeadLoopVars` 全区域所有权分析修复（`ichor_grace` + `awfy/NBody`）、ARM64 `LDP`/`STP` 偏移越界修复（`OP_SETLIST` + 10 处 `call1Off`）；`a0b121f`/`aa50a9e` `PredSearch` 经审计后回滚 |
| **`v0.3.27`** | `256–258` | `84873f4`–`f0c15ca` | 3 | — | Arena 回收上限、反馈签名、基线叶方法内联 |
| **`v0.3.30`** | `259–268` | `e84f213`–`36ebed4` | 10 | `v0.3.30` | 安全写回、字段地址、回调融合与物化诊断、ARM64 纠错 |
| **`v0.3.31`** | `269–279` | `47ee16e`–`36c13e8` | 11 | `v0.3.31` | 回调逃逸与融合、单上值引用、表槽、尾递推、整数和浮点循环、数据布局 |
| **`v0.3.32`** | `280–286` | `00b5c6d`–`f5ce917` | 7 | `v0.3.32` | 类型传播、寄存器、数值数组、边界守卫、闭包布局 |
| **`v0.3.33`** | `287–293` | `56ea36e`–`a9f0fd9` | 7 | `v0.3.33` | GC、字段热路径、短记录、数组守卫、空遍历实验与撤回 |
| **`v0.3.34`** | `294–305` | `66e2b8e`–`abeffe6` | 12 | `v0.3.34` | `execmem` W^X Slab 与 OSR/直编 Tier-2、分隔离 GC 页与延迟虚拟代理/内联小数组、多块 DAG 内联与高阶切片融合、硬件 RSB 自递归与迭代树归约（12 项全部 AMD64 + ARM64 对称） |

> `v0.3.34` 锁核 Windows AMD64（CPU 15）实测：`UP-32` 较 `v0.3.33` 几何平均 **`+17.85%`**（`TRAD-25` **`+21.71%`**，总批耗时 `2716 → 1480 ms` = **`1.84×`**），全 140 项对上游 `4f8d5cd` 达 **`11.34×`**（中位数 `4.45×`）。[v0.3.33 验证记录](docs/v0.3.33.md)保留历史 QEMU 模拟对照。

---

## 全部补丁时间线（`1`–`305`）

### 1. `v0.3.8`：Arena 内联分配、表/Shape IC、Tier-1/Tier-2 框架与首批循环优化（`1`–`60`）

> 首批 60 项补丁随初始提交 `e6571ae` 合入（括号内标注 `audit-v038` 原始审计编号 `#01`–`#20`、`#22`–`#61`；`#21` 未启用，便于与后续修复记录对应）。

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 1 | `e6571ae` (`#01`) | — | 通用机制 | **循环不变接收者的字段读写（保留形状和别名检查）**：消除热循环内重复的 Shape 与接收者校验，是 OOP/字段访问 Tier-2 化的基础 |
| 2 | `e6571ae` (`#02`) | — | 通用机制 | **排除不能进入二级编译的循环反馈**：降低无效 Tier-2 编译开销与冷启动抖动（后续放行 `SELF`） |
| 3 | `e6571ae` (`#03`) | — | 通用机制 | **持续守卫失败后延迟再次 OSR**：防止去优化抖动风暴，避免退化循环反复触发重编译 |
| 4 | `e6571ae` (`#04`) | — | 通用机制 | **`SETFIELD` 多态缓存命中（双端发射）**：加速多形状对象的属性写入，减少慢路径跳回 |
| 5 | `e6571ae` (`#05`) | — | 通用机制 | **缺失字段赋 `nil` 的安全消除**：省去对本不存在的字段写 `nil` 时的表变更与缓存失效 |
| 6 | `e6571ae` (`#06`) | — | 通用机制 | **活动页内的小记录表内联分配**：绕开 Go 运行时分配路径，显著降低小对象创建延迟 |
| 7 | `e6571ae` (`#07`) | — | 条件专项 | **直接字符串方法的 `SELF` 缓存**：加速 `s:sub`、`s:byte` 等方法查找，绑定 `protoEpoch` 失效约束 |
| 8 | `e6571ae` (`#08`) | — | 条件专项 | **`setmetatable` 改用单值原生接口**：减少切片返回分配，降低构造对象的固定调用成本 |
| 9 | `e6571ae` (`#09`) | — | 条件专项 | **参数数量恰好匹配的开放尾调用**：减少尾递归/转发函数在参数透传时的栈帧整理开销 |
| 10 | `e6571ae` (`#10`) | — | 通用机制 | **闭包头与少量上值引用同槽分配**：把两次 Arena 分配合并为一次，提升局部性与 GC 扫描效率 |
| 11 | `e6571ae` (`#11`) | — | 通用机制 | **GC 链表清扫优化**：降低全程序 GC sweep 阶段 CPU 占用，独立于 JIT 生效 |
| 12 | `e6571ae` (`#12`) | — | 条件专项 | **在 `#09` 基础上覆盖少参/多参开放尾调用**：扩展开放尾调用的适用范围，避免常见变参包装退回慢路径 |
| 13 | `e6571ae` (`#13`) | — | 条件专项 | **原生 `assert` 成功且丢弃返回值快路径**：消除生产/基准代码中大量断言检查的调用开销 |
| 14 | `e6571ae` (`#14`) | — | 通用机制 | **位运算支持可精确转整数的浮点操作数**：减少整数/浮点混写代码中的位运算类型去优化回退 |
| 15 | `e6571ae` (`#15`) | — | 通用机制 | **原生关闭上值（白色前缀快路径）**：加速作用域退出时的上值关闭，减少对 GC 屏障的扰动 |
| 16 | `e6571ae` (`#16`) | — | 通用机制 | **捕获上值的快速分配与跨 GC 重查**：缩短闭包创建延迟，确保 GC 移动/回收后链表安全 |
| 17 | `e6571ae` (`#17`) | — | 通用机制 | **表相等比较与纯代理负缓存**：避免无元表/纯代理表的重复 `__eq` 查表 |
| 18 | `e6571ae` (`#18`) | — | 通用机制 | **原生 `assert` 描述符索引缓存**：为机器码直接守卫 `assert` 身份提供 O(1) 槽位索引 |
| 19 | `e6571ae` (`#19`) | — | 通用机制 | **删除冗余 JIT 上下文字段**：精简 `jitExecCtx` 体积与上下文同步开销 |
| 20 | `e6571ae` (`#20`) | — | 通用机制 | **函数调用与返回时复用相邻栈帧地址**：降低深层/高频 Lua 调用的帧设置与寄存器搬运成本 |
| 21 | `e6571ae` (`#22`) | — | 条件专项 | **原生 `setmetatable` 尾调用缓存**：针对 `return setmetatable({...}, mt)` 构造函数模式消除查找与调用 |
| 22 | `e6571ae` (`#23`) | — | 通用机制 | **表头与外部字段/数组缓冲成对分配**：合并两次分配与原子记账，缩短对象/数组冷分配路径 |
| 23 | `e6571ae` (`#24`) | — | 条件专项 | **将 `#22` 扩展到普通 `OP_CALL` 三种返回形式**：让非尾位置的构造函数同样命中缓存 |
| 24 | `e6571ae` (`#25`) | — | 通用机制 | **将 `#23` 扩至同尺寸档双槽与页切换**：提高成对内联分配命中率，减少退回慢路径 |
| 25 | `e6571ae` (`#26`) | — | 条件专项 | **无终结器小元表的首次安装快路径**：加速 OOP 新实例挂载类元表（保留旧元表保护） |
| 26 | `e6571ae` (`#27`) | — | 条件专项 | **提前筛选两个表实参**：减少非表实参进入 `setmetatable` 缓存路径的判断开销 |
| 27 | `e6571ae` (`#28`) | — | 条件专项 | **依反馈特化带单结果的 `assert(x)`**：让 `local y = assert(x)` 也能保持在机器码内完成 |
| 28 | `e6571ae` (`#29`) | — | 条件专项 | **普通调用筛选后移至描述符解析之后**：与 `#24`/`#27` 协同降低 `setmetatable` 未命中时的分支代价 |
| 29 | `e6571ae` (`#30`) | — | 条件专项 | **固定参数 `string.byte` 单字节快速路径**：为文本/解析热循环提供无装箱字节读取 |
| 30 | `e6571ae` (`#31`) | — | 条件专项 | **将 `#30` 扩展至运行时动态实参个数**：覆盖 `string.byte(s, i, ...)` 的更广泛调用形式 |
| 31 | `e6571ae` (`#32`) | — | 条件专项 | **`string.sub` 单值返回原生接口**：避免单返回值切片构造 Go `[]Value` 切片 |
| 32 | `e6571ae` (`#33`) | — | 通用机制 | **精确跨类型比较 `EQ`/`Ord` 与浮点整数键表访问**：扩大内联比较与表访存覆盖，避免整数/浮点混用去优化 |
| 33 | `e6571ae` (`#34`) | — | 通用机制 | **数组越界读 `nil` 与 `SETLIST` 批量写入**：加速表字面量初始化与稀疏数组安全读取 |
| 34 | `e6571ae` (`#35`) | — | 通用机制 | **槽位活性、类型推导、循环控制流、`CLOSE` 与浮点发射**：奠定 Tier-2 SSA 浮点/整数代码生成与寄存器管理骨架 |
| 35 | `e6571ae` (`#36`) | — | 通用机制 | **`NEWTABLE` 机器码内联分配（双端）**：让对象与数组创建完全留在机器码中，显著改善分配密集型负载 |
| 36 | `e6571ae` (`#37`) | — | 混合 | **`SELF`/字段缓存顺序、递归调用返回、尾调用元表 GC 存活检查**：综合提升面向对象方法调用与递归性能，并保证缓存 GC 安全 |
| 37 | `e6571ae` (`#38`) | — | 条件专项 | **用户比较器 JIT 调用上下文复用**：降低 `table.sort` 回调 Lua 比较器时的帧切换开销 |
| 38 | `e6571ae` (`#39`) | — | 条件专项 | **已编译 Lua 闭包的受保护调用（`pcall` 帧）**：使热 `pcall(fn, ...)` 留在机器码中，大幅缩短调用/异常路径 |
| 39 | `e6571ae` (`#40`) | — | 混合 | **多态尾调用元表缓存与固定参数 `string.byte` 机器码**：分别加速多类构造尾调用与字节扫描 |
| 40 | `e6571ae` (`#41`) | — | 通用机制 | **闭包 `OP_CLOSURE` 机器码内联分配**：减少高频创建短生命周期闭包的运行时跳转 |
| 41 | `e6571ae` (`#42`) | — | 通用机制 | **容量内稀疏写机器码与 `RawSetInt` 增长策略**：避免数组预分配容量内的写入回退到 Go |
| 42 | `e6571ae` (`#43`) | — | 通用机制 | **数组类型漂移重编译、调用来源与上值反馈**：正确应对运行期数组元素类型演进，提升反馈精度 |
| 43 | `e6571ae` (`#44`) | — | 条件专项 | **排序比较器缓存失效/快速返回与浮点数组排序路径**：保障比较器热路径一致性并优化数值排序 |
| 44 | `e6571ae` (`#45`) | — | 通用机制 | **扩大溢出槽数量上限**：减少复杂函数/大循环因溢出槽不足而放弃编译 |
| 45 | `e6571ae` (`#46`) | — | 条件专项 | **单字符 `string.sub` 缓存（含 GC 根）与开放参数 `byte`**：消除单字符切片的字符串对象重复分配 |
| 46 | `e6571ae` (`#47`) | — | 条件专项 | **字段表首次容量 4 与稀疏索引 `<4096` 数组偏好**：减少小对象/稀疏表过早退化为哈希表 |
| 47 | `e6571ae` (`#48`) | — | 通用机制 | **空数组首写直接分配原始缓冲区**：消除首次写入 `a[1]=x` 时的 Go 慢路径调用 |
| 48 | `e6571ae` (`#49`) | — | 混合 | **越界写公共代码、`floor` 内建、死槽消除、`FORPREP` 延迟写**：减小生成码体积、内联常用取整并削减冗余写回 |
| 49 | `e6571ae` (`#50`) | — | 通用机制 | **局部调用来源、`SELF` 内联、数组守卫、`LFALSESKIP`、`sqrt` 外提**：提升循环内不变量与数学函数调用性能 |
| 50 | `e6571ae` (`#51`) | — | 通用机制 | **幂二除模掩码消界、表值跨循环存活、标量双展开**：降低循环边界检查密度并增加标量指令级并行 |
| 51 | `e6571ae` (`#52`) | — | 混合 | **`pcall(error)` 特化、错误位置缓存、浮点基数排序、`unpack`/`char`**：加速错误处理与标准库批处理（**空错误对象语义回归已由第 61 项 `p62` / `26fe09b` 修复**） |
| 52 | `e6571ae` (`#53`) | — | 混合 | **常量步长、空体消除、斐波那契递推、通用展开、空返回叶内联**：引入早期算法级消除与小函数展开 |
| 53 | `e6571ae` (`#54`) | — | 条件专项 | **元表依赖/失效机制、`__index` 读与 `__newindex` 写内联**：将静态可守卫的元表代理读写搬入机器码 |
| 54 | `e6571ae` (`#55`) | — | 通用机制 | **轮询预算、条件回边、局部消界、SIMD 分配、首轮去优化修复**：提升长循环吞吐并加强去优化可靠性 |
| 55 | `e6571ae` (`#56`) | — | 通用机制 | **可变封闭上值、整数条件选择、循环区间消界、`SETUPVAL` 合并**：让计数器闭包与分支整数循环保持在寄存器内 |
| 56 | `e6571ae` (`#57`) | — | 混合 | **调用提示与别名、共享助手、浮点选择、嵌套 `for`、矩阵快速幂**：显著扩大 Tier-2 覆盖面并引入双变量递推快速幂（**`mid` 名称特判已由第 62 项 `p63` / `bff751f` 移除**） |
| 57 | `e6571ae` (`#58`) | — | 混合 | **不变浮点和、周期数组折叠、`repeat` 控制流、支配消界、向量展开**：带来浮点/周期归约大幅加速（**`mixed_loops` 回退由第 63 项 `p64` / `82ddf75` 修复；精确浮点归约由第 69 项 `1467ab5` 迁入 AlgPlan**） |
| 58 | `e6571ae` (`#59`) | — | 混合 | **双链同步遍历、行向量 `Copy`/`DAXPY`、稀疏 `gather-dot`、`while`**：针对数值线性代数与链表遍历建立内核级快路径 |
| 59 | `e6571ae` (`#60`) | — | 混合 | **活性/多槽修复、动态偏移消界、五点 `SOR`、索引闭式求和、对象字段累加**：优化科学计算网格与索引归约（**精确归约后续由第 69 项 `1467ab5` 迁入 AlgPlan**） |
| 60 | `e6571ae` (`#61`) | `v0.3.8` | 混合 | **空数组反馈延迟停用、周期表数组字段和**：防止过早放弃 Tier-2 并扩展 `#58` 的周期求和至对象数组 |

### 2. `v0.3.9 / B0`：修复技术债与建立解耦 SSA 算法框架（`61`–`74`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 61 | `26fe09b` | `p62` | 语义修复 | **修复 `#52` 的 `tryFastPCallError` 空/显式 `nil` 回归**：复用 `normalizeErrVal`，确保无参及显式 `nil` 与 PUC Lua 5.5.1 一致返回 `false, "<no error object>"` |
| 62 | `bff751f` | `p63` | 泛化修复 | **移除 `#57` 的 `mid` 变量名特判**：改用运行期解析的内建身份反馈决定是否内联，彻底消除对调试名/字符串常量的依赖 |
| 63 | `82ddf75` | `p64`, `B0` | 性能修复 | **修复 `#58` 的 `mixed_loops` 回退**：在目标循环仍有未预热字段/`SELF` IC 时推迟停用 Tier-2，冻结可信对照基线 **`B0`** |
| 64 | `697a281` | `p65` | 框架 | **建立解耦的 SSA 算法优化框架**：引入只读优化计划、独立总开关/逐规则开关（`MOELUA_JIT_ALG`）、识别/发射/执行/拒绝/回退遥测及双架构 preheader 操作 |
| 65 | `33a6545` | `p66` | 算法 R1 | **实现 `AlgR1` 整数等差数列归约**：将 `s = s + a*i + b` 归约为每块 **O(1)**，先除偶再按 Lua 64 位回绕语义相乘，严格保留 VM 轮询与边界语义（AMD64+ARM64） |
| 66 | `209a615` | `p67` | 算法 R2 | **实现 `AlgR2` 单状态仿射递推快速幂**：支持 `x = a*x+c` 与低位全 1 连续掩码形式，采用变换复合二进制幂达每块 **O(log(k+1))**，不绑定任何 LCG 常量（AMD64+ARM64） |
| 67 | `5a04dab` | — | 正确性 | **严格校验 `OpUnboxNumFloat` 与嵌套浮点提升**：仅在实际为浮点操作数时应用，防止整数被误解为浮点导致类型漂移 |
| 68 | `89f7114` | — | 算法 R3 | **实现 `AlgR3` 通用双变量 64 位线性递推**：以 2×2 矩阵二进制幂替代 `O(n)` 循环，覆盖 Fibonacci 及任意系数双状态递推（AMD64+ARM64） |
| 69 | `1467ab5` | — | 算法 R4 | **将 `#58`/`#60` 精确浮点归约迁入 `AlgPlan`（`AlgR4FloatExact`）**：统一纳入开关与遥测，保留逐步舍入/负零/NaN 语义安全条件 |
| 70 | `4892c47` | — | 算法 R5 | **实现 `AlgR5` 只读稠密 `int64` 数组重复归约**：在无别名写/元方法/回调干扰证明下将 `O(nm)` 降至 `O(n)`（AMD64+ARM64） |
| 71 | `3b0c700` | — | 通用优化 | **CSV/字符串遍历通用加速**：新增 `intrToNumber`、`tforGMatchFast`、零分配 `NextInto`，移除模式匹配递归 `defer` |
| 72 | `cf27590` | — | 性能修复 | **门控 `p63` 原生提示升级、剔除非循环 `depArrs`、快速重入 `intrinsic1`**：消除 `SPARSE`/`spectralnorm` 回退 |
| 73 | `90abbe0` | — | 类型分析 | **反向传播 `TInt` 穿过常量 `ADDK`/`SUBK`/`MULK`/`IDIVK`/`MODK`**：提升表达式类型证明率，使 `ho_r1_inv_expr_fold` 等改写样例命中 R1 |
| 74 | `3fe944a` | — | 性能修复 | **发布带依赖 Tier-2 时不重置 `nativeCallHits`**：消除 `invalidateProto` 导致的反复重编译抖动 |

### 3. `v0.3.10`–`v0.3.13`：OOP、排序、GC、PGO、SRA 与关系型分析（`75`–`89`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 75 | `d75962c` | `v0.3.10` | OOP | **共享蹦床 `OP_CALL setmetatable` 与 `assert`/`setmeta` 快速重入**：降低构造调用退出与上下文重建成本（AMD64+ARM64） |
| 76 | `b152897` | — | 排序 | **原地池化 11 位 `radixSortFloat64`、纯严格 `OP_LT` 比较器快路径与 `tableSorter` 数组缓存**：显著提升数值数组排序吞吐 |
| 77 | `23cbf39` | — | 算法 P2 | **R3 零溢出子环路径、R5 负向/步进外层循环与框架打磨**：降低 R3 矩阵幂寄存器压力并扩展 R5 适用面（AMD64+ARM64） |
| 78 | `9232ffb` | — | OOP/GC | **共享蹦床字典/哈希 `GETFIELD` 与黑表 `SETFIELD` 快速重入**：缩短字典表读取与三色写屏障路径（AMD64+ARM64） |
| 79 | `5ba0a71` | — | GC/Arena | **`HeaderFast`、`MarkAndClassify`、批量 `FreeObjectFast` 清扫与内联 slab `freeRaw`**：全面降低 GC 标记、清扫和释放成本 |
| 80 | `33bd4fc` | `v0.3.11` | 调用 | **原生开放参数 `OP_CALL (b==0)` 与 `OP_TAILCALL` 代理元表替换**：扩大高频开放参数与构造函数尾调用覆盖（AMD64+ARM64） |
| 81 | `451ffcd` | — | 基础设施 | **离线字节码 SHA-256 PGO 缓存与 355 项 PUC 5.5.1 自动差分模糊测试器**：建立持续泛化性与语义安全回归护城河 |
| 82 | `28c2ccf` | — | 通用优化 | **短串 `OP_EQ` 快路径、原生 `OP_VARARG`/`PREP`、零额外分配 Go 嵌入调用**（`Call0`/`Call1Int`/`Call1Float` 等） |
| 83 | `46588aa` | — | IR/逃逸 | **循环局部逃逸分析、SRA 标量替换、构造器/读取器内联与 Tier-2 IC 延迟**：减少短生命周期小对象堆分配 |
| 84 | `114aede` | — | IR/分析 | **DBM 关系型抽象解释与代价引导的 SSA 超优化器**：增强跨变量区间/差分证明能力并自动发现更优指令序列 |
| 85 | `b373c76` | — | 表/IC | **原生整数哈希 `GETTABLE`/`SETTABLE`、混合容量内写、`>5` 形状链遍历、缺失 `nil` 与 `2→4` 槽扩容**（AMD64+ARM64） |
| 86 | `cb29139` | — | 正确性 | **在 `lHashSetInt` 中单调递增 `s.nextDictGen`**：保证哈希字典写入后依赖它的缓存及时失效（AMD64+ARM64） |
| 87 | `944d028` | — | 正确性 | **在 `nestedB2Inv` 中清除内层循环修改的 `varNodes`**：防止 DBM 关系事实跨修改错误传播 |
| 88 | `86c0320` | `v0.3.12` | 正确性 | **识别常量边界 R5 `b0` `TermJump` 并守卫 `nestedB2Inv` 唯一入口**：修复关系分析入口控制流假设 |
| 89 | `4134978` | `v0.3.13` | 算法 | **在 `MatchPeriodicAddFArr` 中识别超优化生成的 `OpAddI(x,x)` 步长 2**：避免超优化阻断周期归约识别 |

### 4. `v0.3.14`–`v0.3.15`：字符串融合、周期归约统一门控与嵌套循环（`90`–`115`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 90 | `93b20ce` | — | 正确性 | **对齐 `NEWTABLE`/`CLOSURE` 债务守卫与 `s.gcNeedsStep()`**：修复内存/GC 触发边界一致性 |
| 91 | `98de1be` | — | 闭包 | **在 `emitClosure` 中内联 `th.linkTwups(s)`**：避免新建带开放上值闭包时跳回 Go（AMD64+ARM64） |
| 92 | `e3512f2` | — | 排序 | **在 `radixSortFloat64Checked` 中融合 NaN 检测与末趟去翻转**：减少一次全数组扫描 |
| 93 | `39a8fa5` | — | 排序 | **为整数/浮点表新增带计数严格 `OP_LT` 比较器快路径**：作为独立标准库路径评估并严格校验语义 |
| 94 | `89f3543` | — | IR/LICM | **定点迭代 `runLICM`，支持纯算术与 preheader 守卫外提**：将更多循环不变量彻底移出热循环 |
| 95 | `9801e4f` | — | 算法 | **谓词周期归约快路径（`PredAddFInv`/`R1`）**：将带周期模条件的累加折叠（AMD64+ARM64） |
| 96 | `2f9d71a` | — | 算法 | **2 周期表交换浮点归约快路径**：识别双对象交替读写归约（AMD64+ARM64） |
| 97 | `9b96a11` | — | 优化 | **幂等自有槽写入分块（`IdempSlotStorePlan`）**：消除重复覆盖同一对象槽位的冗余写（AMD64+ARM64） |
| 98 | `2786853` | — | 反馈 | **将 `jitNativeHintThreshold` 从 `1024` 降至 `64`**：让含原生调用提示的函数更早晋升 Tier-2 |
| 99 | `275727b` | — | 标准库 | **受守卫原生 `select` 快路径并将 `observedNatives` 扩为 `uint16`**（AMD64+ARM64） |
| 100 | `e11f492` | — | 标准库 | **受守卫原生 `tostring(str)` 快路径**：字符串传入时直接返回自身（AMD64+ARM64） |
| 101 | `811b802` | — | 字符串 | **新增字符串 SSA 操作并融合 `string.byte(string.sub(s,k,k))`**：通用性高，无需周期归约仍可显著提速（AMD64+ARM64） |
| 102 | `fcecca8` | — | 字符串/修复 | **精确整数 `PeriodicStrBytePlan` 归约 + P0 IEEE-754 浮点舍入修复**：修复 `audit-v0314` 发现的小数累加舍入错误，仅在精确安全条件下生效（AMD64+ARM64） |
| 103 | `e90d449` | — | `pcall` | **内联受守卫纯叶函数 `pcall` 调用**：大幅降低无错误热路径 `pcall` 开销（AMD64+ARM64） |
| 104 | `403654e` | — | GC | **内联 `Collector.BarrierBack` 蹦床**：加速黑色对象写入回退标记（AMD64+ARM64） |
| 105 | `b9ab996` | — | 递归 | **纯二元整数自递归快速入口**：缩短递归调用/返回帧操作（AMD64+ARM64） |
| 106 | `46a022e` | — | OOP | **内联遍历纯 `__index` 代理链**：消除多层原型链查找的 Go 回调开销（AMD64+ARM64） |
| 107 | `7bbe6e9` | — | 调用 | **扩展单态 `OP_CALL` 叶函数内联（`Cmp3`/`Arith2`/`FieldGet`）**：加速常见小工具函数（AMD64+ARM64） |
| 108 | `6da4436` | — | 正确性 | **修复 `OptimizeProto` 内层 `IsFor` 回退与 `CondBackedge` 保留**：避免嵌套循环误判 |
| 109 | `3a5d2c4` | — | 正确性 | **修复 `OP_CALL C=0` `liveOut` 覆盖与块局部 `localInt` 定型**：消除多返回值槽位踩踏 |
| 110 | `1b72acd` | — | 循环 | **泛化双层嵌套循环（`IsFor`、`break`、`lStDeopt`）**：扩大复杂双层循环的 Tier-2 覆盖面（AMD64+ARM64） |
| 111 | `06f1af4` | — | 循环 | **在 `FORPREP` 入口预扣 `InnerWhileConstIters`**：减少内层固定次循环的逐轮轮询指令（AMD64+ARM64） |
| 112 | `13fe986` | — | 寄存器 | **寄存器分配对内层循环环块加权 10× 并外提内层不变量**：降低内层循环溢出率 |
| 113 | `6586ac3` | — | 向量 | **融合 `VMulI64` + `VI64ToF64`**：减少向量化循环中的中间转换指令（AMD64+ARM64） |
| 114 | `560026e` | — | 数值 | **`InnerRowSOR` 循环 4× 展开**：提高内存与浮点流水线利用率（AMD64+ARM64） |
| 115 | `21373da` | `v0.3.15` | 门控 | **将 `PeriodicStrByte`/`PeriodicAddFArr`/`ZeroBody`/`IdempStore`/`Fib2x` 全部纳入 `MOELUA_JIT_ALG` 统一开关与遥测**：确保 `off`/`dry` 可彻底关闭所有算法替换 |

### 5. `v0.3.16`：泛型叶内联、元方法内联与对象分配（`116`–`132`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 116 | `2152474` | — | `pcall` | **泛化 Tier-2 纯叶 `pcall(f, ...)` 内联**：支持更通用的纯叶函数签名（AMD64+ARM64） |
| 117 | `4f5b855` | — | `pcall` | **新增 Tier-1 原生 `pcall(error, ...)` 快路径**：降低冷/未升级函数的异常捕获成本（AMD64+ARM64） |
| 118 | `37b07b3` | — | 调用 | **泛化 Tier-2 空函数与纯叶 `OP_CALL` 内联**：消除轻量抽象函数的调用开销（AMD64+ARM64） |
| 119 | `32c2515` | — | 缓存 | **跨 `protoEpoch` 变化保留非 `nil` 元表 `icOwnSlot` 缓存**：避免无关元表变动清空有效自有槽命中 |
| 120 | `266838a` | — | 表/分配 | **在 `emitTblSetOOBHelper` 中内联精确追加 2× slab `grow_arr`**：减少数组顺序扩张回退 Go（AMD64+ARM64） |
| 121 | `224c803` | — | 递归 | **`pureBinRecPlan` 支持可选 `+c` 偏移并拉直 `emitReturn1`**：泛化二元递归并优化返回序列（AMD64+ARM64） |
| 122 | `cea16b9` | — | 稀疏 | **按反馈严格拒绝非内建一元调用并收紧 `emitInnerGatherDot`**：避免 `SPARSE` 误走无效内联路径 |
| 123 | `32c4869` | — | IR | **将无别名的封闭/开放整数上值提升为标量 GPR `LoopVars`**：消除循环内频繁间接读上值槽 |
| 124 | `50a2b26` | — | 算术 | **Tier-1 精确 IEEE-754 原生 `OP_POWK` 快路径**（指数 `0, 1, 2, 3, -1, 0.5`）：避免常用幂运算进入通用库函数 |
| 125 | `a935367` | — | 算法 | **将 `MatchPredPeriodicAdd` 泛化至任意模 `m`，`MatchTableSwapAddF` 扩至 `K=2..4` 轮转**：降低对特定模数/对象数的敏感度 |
| 126 | `e9a8b11` | — | IR/多态 | **新增 `OpLoadSlotNumFloat` 与多态 preheader 形状槽解析**：减少多态对象数值读取时的拆箱与跳出（AMD64+ARM64） |
| 127 | `e259aab` | — | 元方法 | **受守卫纯常量返回 `__index` 元方法内联**（AMD64+ARM64） |
| 128 | `216afb2` | — | 元方法 | **受守卫叶 `__newindex` 上值计数元方法内联**（AMD64+ARM64） |
| 129 | `4f230c6` | — | 正确性 | **为自有槽形状增加 `metaRef!=0` 守卫并收紧 `isFloatConsumedOnly`**（AMD64+ARM64） |
| 130 | `774af69` | — | 排序 | **用无分支 NaN 标志与外提 `hist`/`off` 修复 `radixSortFloat64Checked` 回退** |
| 131 | `8bec016` | — | 分配 | **在 Tier-1 融合预塑形对象字面量 `NEWTABLE + SETFIELD(1..4)`**：加速常见记录构造（AMD64+ARM64） |
| 132 | `0374dfe` | `v0.3.16` | 分配 | **新增 Tier-2 `OpNewTableSmall` 与带 `BarrierBack` 的 `OpStoreArrTable`**：打通二级 IR 内小表创建与引用数组写入（AMD64+ARM64） |

### 6. `v0.3.17`–`v0.3.18`：R6 环形覆盖消除（含回绕修复）与原子化拆分（`133`–`146`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 133 | `5d350f2` | — | 算法 | **消除 R3 与 `matchFibRecurrence` 中的先杀后用循环局部临时变量**（AMD64+ARM64） |
| 134 | `39453ee` | — | 数值 | **消除 `emitInnerGatherDot` 中的冗余寄存器溢出**（自 `v0.3.17 #2` 拆分，AMD64+ARM64） |
| 135 | `31e1e66` | — | 数值 | **`emitInnerGatherDot` 内层循环 2× 展开并保持 IEEE-754 顺序**（自 `v0.3.17 #2` 拆分，AMD64+ARM64） |
| 136 | `5995201` | — | 算法 R6 | **实现 `AlgR6` 周期覆盖写尾段跳过 + `audit-v0317` 安全尾段数学修复**：`R6TailLen(P)` 在 `P=2^k` 时取 `P`，否则取 `2P-1`，彻底消除 Lua 有符号 64 位整数回绕取模错误（AMD64+ARM64） |
| 137 | `c816426` | — | 表/扩容 | **内联 `OP_SETFIELD` 外部槽容量扩张 `4→8..32→64`**（AMD64+ARM64） |
| 138 | `2c36fca` | — | 循环/表 | **Tier-2 顺序数组追加循环在 `arrCap` 内全原生运行**（AMD64+ARM64） |
| 139 | `d0115fd` | — | SIMD | **以 SSE2/NEON 2-wide 向量化 `emitPeriodicAddFArrFast` 扫描（步长 `1/2`）** |
| 140 | `254674e` | — | 编译器 | **通过 `ir.Feedback` 复用 `tier2HasEffect` 的 `OptimizeProto` 结果**：避免重复 IR 构建与优化 |
| 141 | `97ef5e8` | — | `pcall` | **受守卫 Tier-2 `pcall(error, arg?)` 降级（`C ∈ {1,2}`）**（AMD64+ARM64） |
| 142 | `8aabbc6` | — | 语义修复 | **`tryFastPCallError` 返回无前缀消息**：对齐 PUC Lua 5.5.1 并独立配备 `jit_pcall_error_msg_test.go` |
| 143 | `583992e` | — | 字符串 | **快速重入 `string.sub(s,i,j)` 并内联处理负下标 `i==j`**（自 `v0.3.17 #10` 拆分，AMD64+ARM64） |
| 144 | `4261733` | — | 编译器 | **允许带已预热原生提示的无循环原型晋升 Tier-2**（自 `v0.3.17 #10` 拆分） |
| 145 | `c04f74e` | — | 数学 | **内联 Tier-2 `math.max(a,b)`（`C ∈ {2,0}`，按 `intrMathMax` 身份匹配）**（AMD64+ARM64） |
| 146 | `f483f59` | `v0.3.18` | 验证 | **将 R6 整数回绕、方向、周期与反例全面纳入差分模糊测试器**：覆盖 `R1..R6` 全规则 |

### 7. `v0.3.19`：传统基准与通用运行时优化（`147`–`161`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 147 | `20e64d3` | — | OOP/GC | **非紧急 GC 跨代保留活跃 `icTailSetMeta` 形状并内联黑表 `BarrierBack`**（AMD64+ARM64） |
| 148 | `1ae98c6` | — | 正确性 | **始终填充 `ctx.collectorPtr`**：避免开启 `memLimit` 时 `BarrierBack` 空指针解引用 |
| 149 | `332b0ac` | — | Arena/分配 | **在内联 slab 快路径中当 `nextAvail != 0` 时摘除耗尽头页**：减少 `NEWTABLE` 频繁退出（AMD64+ARM64） |
| 150 | `635af49` | — | IR/内联 | **泛化纯数值叶函数内联与嵌套 `InnerWhile` 浮点累加**：显著改善 `moving_box` / `polymorphic` |
| 151 | `f1acc0a` | — | IR/表 | **新增 Tier-2 `OpLenTable`（含 `tblFlagMayHaveNil` 安全位）并支持 LICM 外提**（AMD64+ARM64） |
| 152 | `f47ad14` | — | IR | **允许非 `live-out` 的 `TTable` `LoopVars` 与被支配单前驱守卫/加载证明** |
| 153 | `8e2ab01` | — | IR | **将 `innerHasMemStore` 检查严格限定在内层循环环块内**：消除外层写误阻断内层优化 |
| 154 | `bddfee1` | — | IC | **展开 2 项 PIC 快路径并在多态 `OP_SELF` 优先匹配 `icProtoVal`**（AMD64+ARM64） |
| 155 | `faf32c1` | — | 调用 | **展开固定参数 `OP_TAILCALL`（`0..4`）复制并折叠 `OP_CALL` `numParams` 检查**（AMD64+ARM64） |
| 156 | `0810e69` | — | 字符串 | **通过 `byteStrsPtr` 内联 Tier-1 单字节 `string.char(b)` 快路径**（AMD64+ARM64） |
| 157 | `64c780e` | — | 循环 | **优化 `InnerWhile` 直落、轮询回边与 preheader 常量迭代次数**（AMD64+ARM64） |
| 158 | `c993b33` | — | IR/BCE | **为嵌套循环外提统一形状浮点结构体数组守卫**（AMD64+ARM64） |
| 159 | `79644e0` | — | 反馈 | **在 AMD64/ARM64 上暂阻 preheader 持续失败的计数循环直到下次 `FORPREP`**：削减无效 OSR（如 `shape_fallback`/`NBody` `preFail -97%`） |
| 160 | `baac1b2` | — | 表 | **带哈希键数组追加扩容时保留并特化稠密类型化数组** |
| 161 | `30313c1` | `v0.3.19` | 算术 | **内联正整数常量 `OP_MODK`/`OpModI` 快路径**（AMD64+ARM64） |

### 8. `v0.3.20`：低提升传统基准第 1 轮 + `AlgR7` Stage 1（`162`–`172`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 162 | `fcf61f3` | — | 循环/浮点 | **合并 `InnerWhile` 浮点寄存器、折叠死变量/标志/立即数比较/`×2` 并收敛有界 `while` 轮询**（AMD64+ARM64） |
| 163 | `b553c38` | — | 字符串 | **快速重入融合 `string.char(table.unpack(...))` 并实现多参 `char`/`unpack` 零装箱** |
| 164 | `925fb08` | — | IR/BCE | **外提不变字段加载数组并解锁嵌套统一形状 BCE**（大幅消除 `awfy/NBody` `for_resume`） |
| 165 | `62c323f` | — | IR/表 | **追踪 `empty arr` 依赖、全浮点通用数组压缩、内层 `for` BCE 与去溢出** |
| 166 | `d387e89` | — | IR | **Tier-2 循环支持 `OP_RETURN`/`OP_RETURN0`/`OP_RETURN1` 提前退出** |
| 167 | `7a33950` | — | 寄存器 | **将 `preSpills` 外提到基本块循环外**：减少每轮重复预溢出搬运 |
| 168 | `bdbcdeb` | — | 循环 | **提升多嵌套 `while` 循环（精确去优化、BCE、死 `SetVar` DCE、批量轮询与 2-wide `InnerCopy`）** |
| 169 | `780531d` | — | 算术 | **内联精确浮点 `OP_MODK`（正整数常量且前置 `< 2^52` 守卫）**（AMD64+ARM64） |
| 170 | `65ac07a` | — | 数值 | **`InnerGatherDot` 4× 展开与 `InnerRowSOR` 乒乓/最小保存**（AMD64+ARM64） |
| 171 | `12f60d6` | — | 算法 R7 | **`AlgR7` 通用周期序列归约 Stage 1**：抽象任意正整数（含非 2 幂）与运行时周期 `P`、正/反向与步进、`StrByte`/`TArrInt`、`sum`/`xor`/`min`/`max` 及精确整数 `FloatSum`，非 2 幂强制 `int64` 无回绕守卫（AMD64+ARM64） |
| 172 | `04370f9` | `v0.3.20` | 测试 | **新增 `AlgR7` Stage 1 差分、加速与模糊测试覆盖**（418 项 `0` 差异） |

### 9. `v0.3.21`：低提升传统基准第 2 轮 + `AlgR7` Stage 2（`173`–`184`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 173 | `5a9a77f` | — | 表/GC | **内联 `arrGeneric` `nil` 写入（置 `tblFlagMayHaveNil`）并在追加时执行 `BarrierBack`**：`Havlak SETTABLE -97.6%`、`Towers -99.0%`（AMD64+ARM64） |
| 174 | `be312d9` | — | 表/GC | **内联空表 `OP_SETFIELD nil` 空操作与多态 `BarrierBack`**（AMD64+ARM64） |
| 175 | `bceacdd` | — | 编译内存 | **`sync.Pool` 复用 `Assembler` 缓冲并紧凑化 `patch`/`labels` 表**：`DeltaBlue` 冷编译 `alloc_space -69.1%` / `-4 GC` |
| 176 | `5153dc4` | — | 调用 | **外提返回目标加载并跳过 `retRestore` 蹦床跳转**：缩短函数返回延迟 |
| 177 | `19fe797` | — | IR/BCE | **`OpGuardArrUniformShape` 支持齐次整数槽与常量下界 `#arr` 循环（含 `tableIsUniformSmall` 反馈门控）**：消除大表 `invoice` 悬崖 |
| 178 | `fdb70bb` | — | 算术 | **以 Granlund-Montgomery 魔数高位乘强度削减正整数常量 `OpModI`**（AMD64+ARM64） |
| 179 | `e084a40` | — | GC/Arena | **`sweepListStep` 延迟批量摘链并在 `gcTraverseTable` 内联 `MarkRefFast`**：降低 GC 占空比 |
| 180 | `826ee25` | — | Arena/分配 | **在 `nextAvail == 0` 末槽时内联摘除耗尽头页**：`NEWTABLE` 退出再降 `18%–45%`（AMD64+ARM64） |
| 181 | `b066bbc` | — | GC | **在 `gcTraverseTable` 内联非白色快路径以跳过 `MarkRefFast` 调用**：降低 `CD` GC 分支比例 |
| 182 | `f4373b4` | — | 算法 R7 | **`AlgR7` Stage 2a：扩展至稠密 `TArrFloat`**（精确整数 `sum` + 严格拒 `NaN`/`-0.0` 的 `min`/`max`，AMD64+ARM64） |
| 183 | `48bdbf2` | — | 算法 R7 | **`AlgR7` Stage 2b：扩展至只读查找表组合 `lut[src[...]]`**（扫描期无符号越界守卫，AMD64+ARM64） |
| 184 | `87fe4e7` | `v0.3.21` | 测试 | **新增 `AlgR7` Stage 2 差分、加速与模糊测试覆盖**（431 项 `0` 差异） |

### 10. `v0.3.22`–`v0.3.23`：低提升传统基准第 3 轮、`AlgR7` Stage 3 与合入上游 `v0.2.0-alpha.3`（`185`–`195`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 185 | `5df7a49` | — | 算法 R7 | **`AlgR7` Stage 3：双周期序列逐点组合 `f(seq1, seq2)`**：支持 `+ - * ~ & |`，编译期/运行时欧几里得 `gcd`/`lcm <= 4096` 与双索引无回绕守卫，20M 次微基准 `113.5×–282.2×`（AMD64+ARM64） |
| 186 | `6f94a18` | — | 测试 | **新增 `AlgR7` Stage 3 双序列 `lcm` 差分、加速与模糊测试**（总计 **454 项 `0` 差异**） |
| 187 | `54a0604` | — | IR/SRA | **非逃逸 `OpNewTableSmall` 标量替换（SRA）Pass**：完全消除局限于循环/函数内的非逃逸小表分配 |
| 188 | `b1e6e40` | — | 表/分配 | **预塑形 `NEWTABLE` 快路径扩展至 `5..8` 字段**（AMD64+ARM64） |
| 189 | `de22b68` | — | OOP | **连续 `GETFIELD`/`SETFIELD` 复用已解析 `*Table` 指针**（AMD64+ARM64） |
| 190 | `b14d15b` | — | OOP | **融合 `OP_SELF` 与相邻 `0`-arg `OP_CALL`/`OP_TAILCALL`**（AMD64+ARM64） |
| 191 | `5dac7a1` | — | AMD64/循环 | **标量 reg-reg `MOVSD → MOVAPD` + 递减内层循环轮询外提**：打破 x86-64 保留高 64 位造成的假依赖停顿，直接引爆 `game/mandelbrot`（`~2.6×`）、`awfy/Mandelbrot`（`~2.5×`）、`awfy/NBody`（`~2.3×`）、`game/nbody`（`~2.1×`） |
| 192 | `d175928` | — | IR/后端 | **融合原地 `AddIImm+SetVar`、零溢出数组交换并消除死融合比较常量**（AMD64+ARM64） |
| 193 | `cc6e24c` | — | 数值/AMD64 | **纯高延迟内层浮点归约 2× 展开并插入 `XORPD` 打破 `CVTSI2SDQ` 假依赖**（保持左结合 IEEE-754 顺序） |
| 194 | `0c2780c` | `v0.3.22` | 数值 | **紧凑纯高延迟内层浮点归约由 2× 升级至 4× 展开**：进一步提升 `game/spectralnorm` 等浮点核吞吐 |
| 195 | `c194857` | `v0.3.23` | 同步/基线 | **三路合并上游 `yuchanns/moelua` `9dfa7c2..4f8d5cd`（PR #134/#135/#136/#138/#139）**：合入 `LoadOptions`/`'B'` 固定缓冲/`Dump`、Lua 5.5 `Warning` 状态机、`auxsort`、0.2 边界统一及全部 4 处无 IC 槽防护；保留全部 `dev` 热路径并将 `nativeRegistry` 5 索引缩为 `uint16`（`sizeof(vm.State)=880 B`）、迁出 `intrGMatchIter` 恢复 `TestRunIsNotBig` / `TestGeneratedInterpFresh`。相对 `v0.3.22` 同场 `from22` `trad-25 = 0.9943×`（`batch_sum = 1.0019×`），零合并回退；切换基线至 `4f8d5cd` |

### 11. `v0.3.24`：文档完善、冷启动/内存瘦身与全面正确性审计修复（`196`–`211`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 196 | `6f7c8eb` | — | 文档 | **新增完整补丁汇总文档 `PATCHES.md`**：系统整理仓库演进里程碑、补丁机制与 `AlgR1`–`AlgR7` 规则体系 |
| 197 | `e9135e1` | — | 文档 | **更新 `README.md` 为 MoeLua JIT Lab 项目说明（`v0.3.23`）**：补充核心优化、基准测试与正确性边界说明 |
| 198 | `17e4e84` | — | 文档 | **移除上游 logo 并将 `README.md` 改为中英双语（ZH/EN）**：统一双语技术文档结构 |
| 199 | `cf849b8` | — | 冷启动/CLI | **`vm.NewOneShotStateWithLibs` 单 `State` 一次性直接构建**：跳过可复用 `Template` 快照压缩、缓存与克隆；冻结启动串 Arena 经 `frozenStringTable.ownsArena` 由该 `State` 独占并计入内存账本直到 `Close()`（`sizeof(vm.State)` 增量 `0 B`），接入 `cmd/moelua:newCLIState` 同时保持 `moelua.New`/`BuildTemplate`/`Clone` 语义不变 |
| 200 | `1de8109` | — | GC/内存 | **零闭包 `arena.CollectorHooks` 接口与 `NewCollectorWithHooks`**：通过零成本类型别名 `(*stateGCHooks)(s)` 替代 17 个堆分配绑定方法闭包，每次 `Clone` 减少 `17 allocs/op`（`LibAll 37→20`，`LibSafe`/`LibBase 27→10`），单 `State` 活跃堆降 `416 B`，并保持 `arena.Callbacks` 向后兼容 |
| 201 | `055705a` | — | 表/内存 | **标准库模块改用紧凑字典表（`State.newStdLibTable`）与懒字典 `_LOADED`**：将 `math`/`table`/`string`/`strMeta`/`utf8`/`package`/`coroutine`/`io`/`fileMethods`/`os`/`debug` 切换至最小 4 槽字典模式，消除一次性模块 `Shape`；与 `CollectorHooks` 协同使每 `State` Go 活跃堆降 `31.8%`（`LibAll 45,064→30,712 B`，活跃对象 `198→65`；`LibSafe -24.2%`） |
| 202 | `ae96e4f` | — | 构建瘦身 | **`moeluanojit` 构建排除 `jit.go`/`jit_pgo.go`/`jit_preshape.go` 并新增零依赖 `vm/jit_stub.go`**：从非 JIT 构建彻底剥离 `internal/jit/ir`、`internal/jit/execmem`、`crypto/sha256`、`encoding/json*`，二进制缩减 `15.2%–15.6%`（Windows `6.29→5.33 MB`，Linux `6.14→5.18 MB`），Linux 峰值 RSS 降 `14.3%`（`6.76→5.79 MiB`） |
| 203 | `802ad28` | — | CLI/瘦身 | **新增非交互精简 CLI 入口 `cmd/moelua-slim`**：零外部依赖（剥离 `chzyer/readline`/`net`/`net/netip`/`dnsmessage`），显式拒绝 `-i` 与 TTY 交互（退出码 1），保留全部脚本/管道/`-e`/`-l`/`-E`/`-W`/`-v`/`-jit`/`LUA_INIT`/SIGINT 行为并支持 `-tags moelualibbase`；Windows `inittrace` Go 初始化耗时降 `82.8%`（`2.9→0.50 ms`） |
| 204 | `423aabf` | — | CLI/批处理 | **新增 `cmd/moelua-batch` 受信任批量文件与分帧管道执行器**：复用单个 `vm.Template` 对多任务执行 `Clone`，避免多脚本重复冷启动与标准库构造 |
| 205 | `17eacb6` | — | 冷启动/依赖 | **用 `math/rand/v2` 替代 `crypto/rand` 初始化 `globalRandSalt`**：从 `moeluanojit` 精简构建中再剥离 31 个标准库包（含 `crypto/internal/fips140/*` 32 MiB BSS `drbg.memory` 与 `math/big`，依赖 `113→82`），`slim-nojit-all` 体积降至 `4.65 MiB`（Windows）/ `4.54 MiB`（Linux，较完整构建 `-49.9%/-50.3%`），`inittrace` 全包初始化归 `0 ms` |
| 206 | `84c86c8` | — | 正确性/IR | **修复 FP `SetVar` 寄存器合并覆写活跃值缺陷（C3）**：在 `internal/jit/ir/regalloc.go` 检查目标物理寄存器 `vr` 是否承载任意更早且仍在 `idx` 之后活跃（`lastUse[gj.ID] > idx`）的值，防止跨重赋值踩踏已合并的浮点值 |
| 207 | `f484b4c` | — | 正确性/算法 | **修复周期性算法计划吞没未匹配 `n%0` 异常（H2）并收紧 ARM64 R7 溢出上限（L1）**：在 `alg_periodic.go`（R7 单块、菱形 `min`/`max`、双序列）、`opt.go`（`matchPredPeriodicAdd` 3 块菱形与 1 块 `Select`）和 `str_pcall.go`（`matchPeriodicStrByte`）拒绝含未匹配或非常量非零非 BCE `OpModI` 的循环跳过计划，确保除以零错误与 PUC Lua 5.5.1 一致抛出；将 ARM64 `PeriodicSeq` 在 `!HasSeq2 && (HasLut || PeriodicSrcArrFloat)` 时的 `needSpills` 上限由 `25` 收紧至 `24`（`HasSeq2` 保持 `19`） |
| 208 | `13f1df2` | — | 正确性/ARM64 | **修复 ARM64 不可编码 `ORRImm 0x50`（C1）并保存 `emitTblSetOOBHelper` 跨 `BLR` 的 `X30` 与活跃寄存器（C2）**：将 `emitGetFieldDictHelper` 中不可编码的 `ORRImm(0x50)` 改为 `MOVZ+ORR`（并审计全部 50+ ARM64 逻辑立即数）；在 `emitTblSetOOBHelper` 全部 5 处 `BLR(X16)` 前后经空闲 `optSpill+80` 保存/恢复 `X30`（并在 `lHSInsDoBar` 保存/恢复被 `lBarrierBack` 破坏的 `X5`/`X8` 与重载 `X9`）；新增跨平台自测 `vm/jit_arm64_trampoline_test.go`（可直接在 AMD64 与 ARM64 上验证逻辑立即数可编码、非叶助手 LR 守卫、蹦床汇编与 `PeriodicSeq` 溢出限制） |
| 209 | `4df930d` | — | 正确性/IR | **在 `findUnusedFusedCmpConst` 与 `matchSpilledArrIntSwap` 守卫 `BatchPoll` 使用（L2）**：阻止死常量/数组加载消除误删被 `blk.Term.BatchPollCnt`/`BatchPollLo` 引用的值；新增 `vm/jit_audit_v0324_ir_test.go` 覆盖 C3/H2/L2 全回归与正例校验 |
| 210 | `4c3619b` | — | 正确性/VM | **在 `vm/table.go` 全部 5 处 `arrGeneric` `nil` 写入路径设置 `tblFlagMayHaveNil`（H1）**：覆盖 `RawSetInt` 快路径、`rawSetIntSlow` 三种类型化数组提升路径与 `trySetExistingInt`，修复热 Tier-2 `OpLenTable` 与 PUC Lua 5.5.1 的长度分歧 |
| 211 | `3aa52f9` | `v0.3.24` | 正确性/VM | **在 `tryFastStringCharOpen`/`tryFastStringCharUnpack`/`tryFastStringSub`（`C!=0`）恢复 `th.top` 并在 `tryFastTableUnpack` 调用 `noteStack`（M1）**：修复快路径残留过高栈顶导致的高水位清理与 GC 扫描隐患；新增 `vm/jit_audit_v0324_vm_test.go` 覆盖 H1/M1 对拍与 GC 终结器回归 |
| 212 | `a38c358` | — | 文档 | **导出全量 103 项对比图 `docs/assets/bench-all-103.svg` 并在 `README.md`/`PATCHES.md` 补充 JIT 热点探针与诊断体系说明**：修正基准表列头口径并汇总全部 103 项基准资产 |
| 213 | `97f5a0b` | — | 反馈/JIT | **不变守卫 2-strike `preheader_fail` 暂阻并在 Tier-2 升级重置 `blockedFor`（AMD64+ARM64）**：消除 `extra/shape_fallback` 高频无效 OSR（`preheader_fail` `12,294 → 7`） |
| 214 | `7c9ff02` | — | IR/上值 | **在 `OpGuardCalleeClosedInt` 放行同帧未别名开放上值（AMD64+ARM64）**：消除 `closure_upval` 全部 `262,133` 次 `preheader_fail`（`B 1.87× → 39.06×`） |
| 215 | `01045c3` | — | IR/元表 | **新增 Tier-2 原型表 `__index` 字段读取 `OpLoadProtoField` 并支持 LICM 外提（AMD64+ARM64）**：严格绑定 `protoEpoch`/形状/元表守卫，使 `meta_index` 惩罚由 `14.15×` 降至 `~1.1×`（`B 1.22× → 86.55×`） |
| 216 | `51df116` | — | 表/IC | **为 `OP_SETTABUP` 填充并执行 `icOwnSlot` 快路径（AMD64+ARM64）**：消除 `mixed12/object_pool` 封闭表上值写入的 `24,297` 次 Go 冷退出 |
| 217 | `1fef2f5` | — | `pcall`/IR | **将 Tier-2 纯叶 `pcall` 内联泛化至条件 `error(const, 0)` 叶函数（AMD64+ARM64）**：零抛错 SSA 降级（`ok=false, v=const`），严格守卫规范内建 `error` 与 `level==0`；直接推动 `audit12/pcall_mixed` `2.44× → 35.41×`、`mixed12/skip_bad` `2.29× → 36.28×` |
| 218 | `d0d1b6b` | — | 算法 R7 | **在 R7 `PeriodicSeq` 浮点求和支持精确二进缩放浮点（AMD64+ARM64）**：以 `K ∈ {2^16, 1.0}` 零误差缩放覆盖非整数二进小数（严格拒非二进/`-0.0`/`NaN`/`Inf`），`audit-ext/modk` `B 4.09× → 48.67×` |
| 219 | `3df8c75` | — | 蹦床/启动 | **按需懒编译 7 个重量级表/元表/字典蹦床助手（AMD64+ARM64）**：拆分为 `getJITExtraHelpers()`，仅在原型实际调用时编译，降低冷编译体积与耗时（`micro/pcall` `5.84× → 7.44×`、`micro/call` `8.89× → 14.42×`） |
| 220 | `5202a82` | — | 正确性/IR | **加固条件错误叶 `pcall` 校验、循环携带槽与空前驱合并**：移除 `cArg==1/2` 提前返回确保校验 `CmpPC` 与 `[SkipPC, RetPC)`；拒绝循环携带 `a+1` 异构错误常量；空前驱也记录 `condErrSeen[succBlk]=true`（含 3 项 PUC 5.5.1 回归） |
| 221 | `2690a2d` | — | 闭包/算术 | **单态 `*Proto` 闭包数组叶内联、统一上值快照与快速非负/梅森取模（AMD64+ARM64）**：新增 `OpLoadArrClosure`/`OpGuardArrUniformClosure`/`OpLoadUniformClosureUV`，解除 `audit12/events` 间接调用瓶颈 |
| 222 | `c8401dd` | — | OOP/多态 | **动态 IC 与 2 路多态可变 `OP_SELF` 叶方法内联（AMD64+ARM64）**：支持自有槽 `OP_SETFIELD` 写 `self` 与 2 类对象菱形分派，推动 `mixed12/moving_box` `1.17× → 11.29×`、`audit12/polymorphic` `1.12× → 5.91×` |
| 223 | `e1a0638` | — | 正确性/IR | **修复 `OpLoadUniformClosureUV` 预首部跳 `fail` 与 `markWrittenShapes` 支配性**：避免从预首部误跳 `e.deopt`；分离 `block0NonNil` 与块内 `seenNonNil` 防非支配读误抑 `__newindex` 守卫 |
| 224 | `16eed34` | — | 递归/后端 | **新增 2 参纯二元整数自递归快速路径 `pureBinRec2Plan`（AMD64+ARM64）**：硬件栈直呼并支持叶对短路与溢出/轮询完整帧物化，`audit12/recursive` `2.02× → 9.40×` |
| 225 | `c08b907` | — | IR/BCE | **跨 `OpSetVar` 传播被支配数组 BCE**：在 `runDominatedStoreAndInnerWhileBCE` 追踪 `(arr, LoopVar)` 等价性 |
| 226 | `75440e3` | — | IR/控制流 | **合并共享单一头部的多回边 `LoopWhile` 循环**：解锁 Lua 5.5 跳转线索化的 `while ... if/else` 独立与嵌套循环 |
| 227 | `b9344e2` | — | IR/选择 | **将小型纯标量菱形 `if-conversion` 为无分支 `OpSelectI`**：减少短分支预测失败 |
| 228 | `1dcbb65` | — | 表/后端 | **为 `OpLoadArrInt` 新增线外哈希键 `0` 快路径（AMD64+ARM64）**：在 `idx==0` 且其余访问已 BCE 证明时直查 `nodes[0]`，消除 `knapsack` 540 次末轮去优化 |
| 229 | `b1cde19` | — | IR/后端 | **新增二分查找 `InnerWhile` BCE、GPR `OpSelectI`/`OpCmpI` 合并与原地 `CMOVQ`**：`mixed12/prefix_search` `1.06× → 3.28×` |
| 230 | `7abd328` | — | IR/后端 | **外提内层 `while` 只读字段、槽位精确 CSE 与 BCE 槽位标签写消除（AMD64+ARM64）**：减少 `NBody` 等嵌套循环冗余重载与标签写入 |
| 231 | `288cee1` | — | IR/后端 | **提升上三角 `RMW` 浮点槽（带两两互异守卫 `len<=32`）与内层轮询预留（AMD64+ARM64）**：保持外层循环寄存器驻留并修正直落发射 |
| 232 | `37f75bb` | — | 浮点/后端 | **新增无分支 SSE2 `OpSelectF`、比较-选择融合与 BCE 浮点数组 SIB 直寻址（AMD64+ARM64）**：严格保留 `NaN`/`-0.0` 语义 |
| 233 | `60222b9` | — | IR/选择 | **将 BCE 已证明的单臂条件整数数组写入 `if-conversion` 为无分支 `OpSelectI` + 存储** |
| 234 | `6b27857` | — | 正确性/IR | **前置 `RMW` 退出写回并加固 `tryCondArrStore` 别名与索引追踪**：防内层后读取旧值及别名数组/更新索引误覆写 |
| 235 | `3dc4008` | — | 正确性/IR | **集成 `OpLoadProtoField` CSE 失效与被调用者 `error` 预首部守卫**：消除跨作者合入接缝隐患 |
| 236 | `3b0f5dd` | — | 正确性/IR | **为 `Term.CondVal` 访问补齐 `TermCondBr` 守卫**：修复 `goto.lua` `NextVal==0` 引发的 panic |
| 237 | `43e5e2d` | — | 清理 | **区分懒编译扩展助手偏移量命名与核心蹦床偏移量**：避免符号歧义 |
| 238 | `6646466` | — | IR/寄存器 | **下沉 `select` 比较、优先分配热点预首部/变量并扩展死输入 GPR/FP 复用**：`scimark/MC` 提速至 `8.38×` |
| 239 | `308bfd9` | — | IR/BCE | **新增递减循环移位偏移加载尾迭代剥离 `TailPeelBCE` 与直写 `dstG` `OpLoadArrInt`（AMD64+ARM64）**：剥离 `j==weight` 边界迭代使热循环零越界/键 0 检查，`mixed12/knapsack` `6.60× → 11.06×` |
| 240 | `e39efc6` | — | IR/轮询 | **为计数内层循环添加精确 `BatchPoll` 并收紧 `OpGuardArrUniformShape`/`OpGuardShape`/`OpLoadArrTable`（AMD64+ARM64）**：以精确 `hi-lo+1` 替代固定 32-tick 预扣，`awfy/NBody` 达 `8.03×` |
| 241 | `e87422f` | — | 性能修复 | **中途 Tier-2 升级时不清空 `ctx.blockedFor`**：修复 `game/spectralnorm` 回退（`1.20× → 1.68×`，反超 `v0.3.23`） |
| 242 | `a5911b7` | — | 表/IC | **为字典模式 `OP_GETFIELD` 与 `OP_SELF` 新增 `icEnvSlot` 快路径（AMD64+ARM64）**：消除 `v0.3.24` 紧凑字典标准库导致的 150k–210k 字典冷退出，`mixed12/pixel_blend` `0.95× → 8.83×`、`path_components` `1.59× → 8.26×`、`audit12/stencil` `1.02× → 1.31×` |
| 243 | `f5bc09b` | — | 算术/IR | **强度削减循环索引取模 `strengthReduceIdxMod` 并添加 `[0, 2k)` `OpModI` 快路径（AMD64+ARM64）** |
| 244 | `7dd14dc` | — | 正确性/AMD64 | **修复 `OpGuardTabUpPCall` 预首部守卫踩踏 `R11`（`x64OptGPRs[5]`）**：改存 `*ICEntry` 至 `jitCtxOptVecTmp` |
| 245 | `944db22` | — | IR/多态 | **动态 1/2-Shape 统一表数组 BCE（`runUniformDynShapeBCE`）与 `OpCmpShapeDyn` 分支融合（AMD64+ARM64）**：`mixed12/moving_box` `5.62× → 11.29×`、`audit12/polymorphic` `4.78× → 5.91×` |
| 246 | `21d94e7` | — | 正确性/IR | **加固 `runUniformDynShapeBCE` 的 `varFromArr` 溯源与 2-Shape 菱形表身份检查**：防止非数组初值或双元素加载误消除守卫 |
| 247 | `6e99f45` | `v0.3.25` | 正确性/字符串 | **守卫 `emitPeriodicStrByte` 非 2 幂周期有符号 `int64` 回绕（AMD64+ARM64）**：修复由 `6646466` 暴露的预存回绕缺陷（`audit-v0314/edge/wrap_*.lua`）并补齐 PUC 5.5.1 回归测试 |

### `v0.3.26`（`248`–`255`）：`arena.sparePages` 动态池、`table.create` 自动特化与 `ichor_grace`/ARM64 正确性修复

> 注：`a0b121f`（`PredSearch` 等值谓词搜索快循环，AMD64+ARM64）在集成审计后已由 `aa50a9e` 完整回滚，不计入有效补丁。

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 248 | `61e3d5a` | — | Arena/性能 | **缓存最多 8 个带清零位图的空闲 64 KiB 页（`arena.sparePages`）**：避免高频申请/释放大页时反复向 Go 运行时归还与重分配 |
| 249 | `6ebc449` | — | 正确性/JIT | **Tier-2 使用 32 位加载读取 `Upvalue.stackIdx`（AMD64+ARM64）**：匹配结构体字段宽度，消除高 32 位脏数据风险 |
| 250 | `d4b0fab` | — | 表/性能 | **`table.create` 空数组首写顺序自动特化**：记录 `tblExtraAutoSpec` 并在首次顺序写入 `t[1] = v` 时直接特化为类型化数组，消除后续通用槽位装箱 |
| 251 | `3ea5384` | — | 正确性/Arena | **按 `activePages` 动态约束 `sparePages` 缓存上限并计入位图字节**：`activePages==0` 时（含 shared-slab 分支）裁至 `<=1`；独立 64 KiB 页采用 `min(8, max(1, activePages/2))`；`BackingBytes` 计入 `cap(sparePages[i].bits)*8` 并附回归测试 |
| 252 | `f144597` | — | 正确性/表 | **将 JIT/ASM 泛型追加冷回退改为仅针对 `tblExtraAutoSpec` 并闭环标志位生命周期（AMD64+ARM64）**：经 `TBL_EXTRA_FLAGS` 消除非 `table.create` 空泛型数组的冷退出回退；在 `lSparseInCap` 与 `resizeTable(arrActionAlloc)` 清除该标志 |
| 253 | `f711dbc` | — | 正确性/IR | **在 `elimDeadLoopVars` 中引入全区域不动点值所有权分析（AMD64+ARM64）**：修复扩展 `ichor_grace` 套件捕获的 `std_grace_aes_gcm` 与 `std_ichor_sort` JIT 错误编译（多用途 `OpGetVar` 误删 `OpSetVar`） |
| 254 | `edfbda8` | — | 正确性/IR | **在 `elimDeadLoopVars` 将 `owner == 0` 的未引用 `OpGetVar` 保守视作 `usedOutside`（AMD64+ARM64）**：修复 `f711dbc` 在 `hoistInnerWhileInvariantSlots` 与 `runDCE` 之间误删 `awfy/NBody` `iBody` `OpSetVar` 导致的去优化状态陈旧缺陷 |
| 255 | `3ff8305` | `v0.3.26` | 正确性/ARM64 | **修复 ARM64 `OP_SETLIST` 与 10 处自递归 `call1Off` 的 `LDP`/`STP` 偏移越界（`>= 512`）**：`emit_check.py` + 扩展 `ichor_grace` 在 `std_grace_sha512`/`std_shared_sha256` 捕获 `pair offset 512 out of [-512, 504]`；`OP_SETLIST` 按需 `ADDImm` 推进 `X4`（`n<=32` 零额外指令），新增 `storePair`（超界回退 `STR`+`STR`）并补 `TestARM64PairOffsetBounds` |

### `v0.3.27`（`256`–`258`）：Arena `sparePages` 动态上限修复、Tier-2 反馈签名记忆化与通用自身槽叶方法内联

> 注：实验性 A2（`e45a8a8` 跨 `OP_SELF` 复用 `*Table`）经 CPU 15 7 轮配对 A/B 验证回退（`UP-32` `1.005× → 0.995×`），已回滚未保留。

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 256 | `84873f4` | — | 正确性/Arena | **在 `reclaimEmptyPage` 全分支强制执行动态 `sparePages` 上限**：修复释放非 `PageSize` 小页/共享页时跳过裁剪导致的约 `448 KiB` 残留（`activePages==1` 时由 `8` 裁至 `1`），新增 `TestSparePagesTrimmedWhenSmallPagesDropActivePages` |
| 257 | `a6c563b` | — | 性能/JIT | **零分配 `feedbackQuickSig` 记忆化无效果 Tier-2 检查并缓存 `protoHasLoop`**：签名涵盖 `algFlags`/IC/`polyRef`/前 8 个自身槽位类型与 `arrKind`/上值，避免重复反馈收集与 SSA 优化；`UP-32` `tier2_diag` 中 `sigSkips` `0 → 49`、`noEffect` `304 → 246`（全部 `35` 个 `optLoops` 零损失） |
| 258 | `f0c15ca` | — | 性能/JIT | **扩展 AMD64/ARM64 基线叶方法内联（布尔 DAG、自身槽比较与事务性自身槽写回）**：新增 `leafPlanSelfFieldBool`、`leafPlanSelfFieldCmp`、`leafPlanSelfFieldSet`（Phase 1 守卫 `isProto == 0`/非 `nil` 或 `noMeta`/`epoch`/黑对象 GC 屏障后再提交；允许 `cArg==1/2` 语句调用与捕获 `nil`）；补全 `OP_SELF` 被调 `FieldFeedback` 的 `NoMeta`/`OwnNilSafe`/`ProtoEpoch` 并收集 `OP_SETFIELD` 反馈；附 5 项 4,000 次迭代双态一致性测试 |

### `v0.3.30`（`259`–`268`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 259 | `e84f213` | — | 正确性 | 叶方法写回守卫覆盖重复字段、元方法和 GC 屏障。 |
| 260 | `43317e9` | — | AMD64 | 合并两种表槽布局的最终偏移。 |
| 261 | `92dd2c0` | — | ARM64 | 复用外置槽与内联槽的移位加法。 |
| 262 | `0ec1524` | — | IR | 验证被调函数中回调形参的全部使用位置，拒绝逃逸或不明用途。 |
| 263 | `51fea23` | — | Tier-2 | 融合数值遍历末尾的回调，保留原型、上值类型和栈别名守卫。 |
| 264 | `73e2fa5` | — | 工具 | 独立闭包物化探针，仅诊断，不改变默认执行。 |
| 265 | `8b2576e` | — | ARM64 | 整数哈希更新按 tagNil 判断删除。 |
| 266 | `62f9567` | — | 正确性 | 已删除整数键的再次写入尊重 __newindex。 |
| 267 | `86e26fe` | — | ARM64 | 嵌套调用预设表形状时读取当前函数的 IC。 |
| 268 | `36ebed4` | — | ARM64 | Tier-2 字段名、形状和 pcall 守卫使用当前帧常量与 IC。 |

#263 和 #264 依赖 #262 的分析。#264 仅在显式运行探针时生效。

---

### `v0.3.31`（`269`–`279`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 269 | `47ee16e` | — | IR | 验证回调实参的标量计算及对应元方法指令，拒绝未知用途。 |
| 270 | `f4c4ee7` | — | Tier-2 | 融合允许第二个只读整数捕获，限制写回次数并检查别名。 |
| 271 | `68c0b2a` | — | 双后端 | 对已验证形状的固定表槽折叠偏移，分开处理内联和外置存储。 |
| 272 | `f0f33c3` | — | Tier-2 | 回调整数算术支持非零常量取模与整除。 |
| 273 | `d0c3af2` | — | Arena | 移除字典头尾部填充，槽位由 32 字节缩至 24 字节。 |
| 274 | `2a69b6b` | — | 双后端 | 按轮询预算分批复合纯整数仿射自尾调用，支持低位掩码。 |
| 275 | `3875510` | — | SSA | 同一基本块中，共享相同被除数和非零常量除数的商余计算。 |
| 276 | `ddc1220` | — | AMD64 | 清除异寄存器 SQRTSD 的旧目标依赖。 |
| 277 | `5467345` | — | 闭包 | 单上值子闭包延迟填充私有引用槽，保留原有分配与 GC 计费。 |
| 278 | `828b290` | — | AMD64 | 仅对尾调用执行新增栈帧别名检查，修复普通递归的额外开销。 |
| 279 | `36c13e8` | — | AMD64 | 完整首批 SETLIST 的值全部确认为浮点时按浮点数组布局写入。 |

#269、#270、#272 扩展 #262 和 #263。#278 调整 #274 的守卫范围。#277 推迟引用槽写入，仍分配闭包。各项消融与限制见[本版报告](docs/v0.3.31.md)。

---

### `v0.3.32`（`280`–`286`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 280 | `00b5c6d` | — | ARM64 | 引入首批纯浮点 SETLIST 守卫和紧凑存储，与 AMD64 对齐。 |
| 281 | `36b1bc7` | — | 双后端 | 合并稠密整数和浮点数组的基线读写路径。 |
| 282 | `fa79d9e` | — | IR | 直接按字节码槽索引类型与活跃状态，按位记录读取集合。 |
| 283 | `d9a46ec` | — | IR | 在标量分支汇合处传播类型提示，为只读输入生成精确标签守卫。 |
| 284 | `3ee8a94` | — | SSA | 按正余数和掩码的范围及偏移量，提升数组长度检查。 |
| 285 | `e071dc1` | — | 寄存器 | 按实际浮点溢出压力重新分配低频不变量和临时寄存器。 |
| 286 | `f5ce917` | — | 闭包 | 改绑时直接指向目标上值，单上值闭包从 48 降至 32 字节。 |

#280 对齐 #279，#286 在 #277 的基础上去掉预留引用槽。测量和局限见[验证报告](docs/v0.3.32.md)。

---

### `v0.3.33`（`287`–`293`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 287 | `56ea36e` | — | GC | 复用已解析对象头与弱表模式缺失缓存，清扫时先读取下一对象。 |
| 288 | `2adb283` | — | AMD64 | 让 GETFIELD、SELF 与 GETTABUP 常用命中路径连续，低频分支延后生成。 |
| 289 | `85b20a7` | — | 表布局 | 三四字段记录将值槽并入表分配，更新两种后端和扩容路径。 |
| 290 | `be4213b` | — | 实验 | 为已证明空区间的回调遍历消除调用建帧，保留闭包分配。已由 #293 撤回。 |
| 291 | `b2518c0` | — | 双后端 | 非空循环中共享未偏移索引的下界证明，逐行检查上界。 |
| 292 | `aa41905` | — | IR | 将多数组常量区间的长度检查提至外层循环之前。 |
| 293 | `a9f0fd9` | — | 撤回 | 撤回 #290，非空遍历有额外开销。实验补丁随 Probes 提供。 |

本版保留 5 项代码改动，另 2 个条目记录实验与撤回。测量和局限见[验证报告](docs/v0.3.33.md)。

---

### `v0.3.34`（`294`–`306`）

| # | 提交 | 标签 | 分类 | 机制、意义与作用 |
|---:|---|---|---|---|
| 294 | `66e2b8e` | — | 编译 / 内存 | **256 KiB 严格 W^X 互斥页 Slab 子分配器（`internal/jit/execmem`）**：消除每次 JIT 函数发布时的 OS 虚拟内存分配/权限切换系统调用，支持跨页隔离封口、超限回退与无锁并发回收。 |
| 295 | `044851a` | — | 编译 / IR | **零拷贝 `FinishBytes`、128 位原型指纹、DBM Slab 池与 IR 快路径**：消除代码生成尾部拷贝与缓存哈希碰撞风险，缩短 Tier-1/Tier-2 编译路径延迟。 |
| 296 | `106366d` | — | 双后端 | **按需外置闭包助手与紧凑 `SETFIELD`（AMD64 + ARM64）**：将 `emitFindOpenUpvalHelper` 与 `emitAllocClosureHelper` 移出内联函数体并按需编译，压缩代码体积并全面切换 `FinishBytes`。 |
| 297 | `0004712` | — | 编译 / OSR | **解释器预热循环 OSR 与首编直达 Tier-2**：循环函数先经解释器预热（`jitLoopOSRThreshold = 48`）并直接编译为 Tier-2，避免 Tier-1 → Tier-2 双重编译与 `memLimit` 编译风暴。 |
| 298 | `af36df7` | — | Arena / GC | **隔离式 GC Slab 页、按字批清扫与快速标记传播**：将 GC 对象页与纯缓冲页彻底隔离（保持 `sizeof(pageMeta) == 48`），以位图按字线性清扫取代链表逐节点遍历。 |
| 299 | `1cb8667` | — | 双后端 / OOP | **延迟物化虚拟 `{__index = Class}` 代理元表（AMD64 + ARM64）**：`setmetatable(obj, {__index = Class})` 直接以 `tblExtraVirtualProxy` 记录原型而零分配代理表；仅在 `getmetatable`/`debug.getmetatable` 观测时按需物化，所有非 `__index` 元方法探针零物化。 |
| 300 | `c340390` | — | 双后端 / 表 | **`Table.inlineSlots` 内联 `1..4` 元素纯数组（AMD64 + ARM64）**：小纯数组直接内联于表头尾部（`arrRef = self + inlineSlotsWordOff`），消除独立数组缓冲分配并降低分配密集型负载（如 `binarytrees`）GC 压力。 |
| 301 | `7fc2693` | — | 双后端 / 内联 | **通用多块基线 DAG 内联器与 4 路多态 Shape（AMD64 + ARM64）**：支持 `OP_CALL`/`OP_TAILCALL`、0..2 上值、2 层纯子调用、受守卫 `assert()`/`error()`、带预检与 GC 写屏障校验的事务性尾写（`SETFIELD`/`SETTABLE`）、4 路 `AltShapes`（`CMOV`/`CSEL`）及虚拟代理 `OP_EQ` 对称快路径。 |
| 302 | `a81fe79` | — | 双后端 / HOF | **高阶索引切片循环融合与预闭包消除（AMD64 + ARM64）**：识别 `OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL`（含 1 跳委托器与 4 路 Shape），`HOFHasSomeEq` 消除闭包/上值分配并以原生循环扫描 `arrInt`/`arrFloat`/`arrGeneric`（含虚拟代理 `__eq` 快路径与 upfront `poll` 预算），`HOFEachEmpty` 在空切片上直接跳过闭包创建。 |
| 303 | `f690ee2` | — | 双后端 / 内联 | **`OP_SELF` + 纯参数准备 + 叶 `OP_CALL` 融合与寄存器驻留叶体（AMD64 + ARM64）**：将单态 `OP_SELF` + `MOVE`/`LOAD*` + 叶调用在 `selfPC` 处直接融合，并通过寄存器驻留 `emitSelfLeafBody` 与延迟 `emitGetField` 回退消除中间寄存器读写（兼容 4 路多态非融合路径）。 |
| 304 | `fce5e78` | — | 双后端 / 递归 | **硬件 `CALL`/`RET` RSB 影子栈自递归（AMD64 + ARM64）**：利用 `fastRecBuf[24]` 与硬件 `CALL`/`RET`（ARM64 保存 `X30` 且零 `SP` 变更）加速小自递归函数，不增加 `vm.State` 体积；所有冷退出/分配/元方法/尾调用/返回路径精确延迟物化栈帧。 |
| 305 | `abeffe6` | — | 双后端 / 递归 | **通用迭代式二叉树自递归归约（AMD64 + ARM64）**：匹配 1 参 1 上值只读二叉树整数求和递推（支持任意 1 基索引 `1..255`、任意 `int64` 常量及非空/判空基例），以 64 项显式工作栈迭代求值，并在哈希整数键、元表、环/深度 `>64`、轮询耗尽或上值变更时精确回退。 |
| 306 | `3328163` | `v0.3.34` | 正确性 / ARM64 | **修复 `emitVirtualProxySetMeta` 读取陈旧 `jitCtxIC`/`jitCtxClUpvals`**：改为使用 JIT-to-JIT 实时更新的 `a64IC`/`a64ClUpvals` 寄存器，修复 QEMU 8.2.2 实测捕获的 `TestVirtualProxyMetatableSemantics/jit` 回归。 |

**`v0.3.34`（`3328163`）双平台验证与基准汇总**：Windows AMD64 锁核 `CPU 15` 交错 4 轮（`1,704` 次运行，0 错误）与 Linux ARM64 QEMU 8.2.2 交错 3 轮（`852` 次 + 聚焦 7 项 `42` 次，0 错误）共 `2,598` 次全部通过 PUC Lua 5.5.1 输出 SHA-256 校验；4 套 ARM64 QEMU 单元测试（`vm` 86、`ir` 15、`arena` 6、`execmem` 1）全通过。相对 `v0.3.33`（`3bf857d`）：Windows AMD64 `UP-32` 几何平均 **`1.165×`（+16.5%）**，`TRAD-25` **`1.213×`（+21.3%）**，批总耗时 `2796.80 → 1542.34 ms`（`1.813×`）；7 项聚焦基准双平台全升：`awfy/Havlak`（x64 `2.045×` / QEMU `1.480×`）、`game/binarytrees`（`2.047×` / `1.640×`）、`awfy/Richards`（`1.572×` / `1.100×`）、`awfy/CD`（`1.548×` / `1.319×`）、`awfy/DeltaBlue`（`1.387×` / `1.078×`）、`awfy/Permute`（`1.252×` / `1.037×`）、`awfy/Queens`（`1.162×` / `1.038×`）。相对上游 `4f8d5cd`：`UP-32` x64 **`3.129×`** / QEMU **`1.364×`**，`Ichor/Grace` 37 项 x64 **`3.019×`** / QEMU **`2.946×`**，全 140 项 x64 **`9.647×`**（中位数 `4.348×`）/ QEMU **`6.460×`**（中位数 `3.584×`）。详见[双平台验证报告](docs/v0.3.34.md)。

---

## SSA 通用算法优化规则体系（`AlgR1`–`AlgR7`）

所有算法优化统一受 `MOELUA_JIT_ALG` 控制（支持 `all`、`off`、`dry` 及逐规则组合），诊断遥测包含识别/发射/执行/拒绝/回退次数。

| 规则 | 首次引入 | 识别模式 | 目标复杂度（每块） | 关键语义守卫 |
|---|---|---|---|---|
| **`AlgR1`** | `p66` (`33a6545`) | `s = s + a*i + b`（整数等差归约） | `O(1)` | 先除偶再按 64 位回绕相乘；VM 边界计数；无副作用 |
| **`AlgR2`** | `p67` (`209a615`) | `x = a*x+c` / `(a*x+c) & mask` | `O(log(k+1))` | 连续低位全 1 掩码证明；零步不提前掩码；不绑定常量 |
| **`AlgR3`** | `p68` (`89f7114`) | 双变量 64 位线性递推 | `O(log(k+1))` | 2×2 矩阵二进制幂；零溢出子环优化（`23cbf39`）；去死临时（`5d350f2`） |
| **`AlgR4`** | `p68-r4` (`1467ab5`) | 精确浮点重复归约（迁自 `#58`/`#60`） | `O(1)` / 周期折算 | 严格保持 IEEE-754 逐次舍入、负零、NaN 与无穷语义 |
| **`AlgR5`** | `p69-r5` (`4892c47`) | 只读稠密 `int64` 数组重复归约 | `O(nm) → O(n)` | 证明跨遍无别名写、孔洞、弱表、元方法及回调干扰 |
| **`AlgR6`** | `v0.3.18` (`5995201`) | 周期覆盖写环形数组尾段保留 | 尾段 `K(P)` | `P=2^k` 时 `K=P`，否则 **`K=2P-1`**（防有符号回绕取模错误） |
| **`AlgR7`** | `v0.3.20`–`v0.3.25` | 通用周期序列归约（单/查表/双序列 `lcm<=4096`） | 扫描 `O(P)` / 归约 `O(1)` | 支持任意正整数/运行时 `P`、正反向与步进、`StrByte`/`TArrInt`/`TArrFloat`/`lut`；精确二进缩放浮点求和（`d0d1b6b`）；非 2 幂 `int64` 无回绕守卫（含 `emitPeriodicStrByte` `6e99f45`）；浮点严格拒 `NaN`/`-0.0`；拒绝含未匹配非 BCE `OpModI` 循环（`f484b4c`） |

## JIT 性能热点探针与诊断方法

仓库中全部 255 项有效补丁的发现、归因与回归验证均依托独立的「探针与诊断闭环」（正式计时与插桩诊断进程严格分离）：

- **全量 103 项基准与探针矩阵 + 37 项 `ichor_grace` 外部纯 Lua 套件**：包含 `upstream` 61 项（`awfy` 14 + `game` 6 + `scimark` 5 + `own` 4 + `micro` 3 + **`pair` 16 项成对语言特征探针** + **`extra` 13 项边界专项探针**）、`audit12` 12 项外部合成负载、`mixed12` 12 项独立混合任务、`heldout` 18 项留出泛化集（含负样本），以及扩展至 **37 项**的纯 Lua `ichor_grace` 外部基准集（新增 16 项加密/哈希/压缩/解析/排序/AI 内核等真实负载，在 `v0.3.26` 开发期间直接捕获 `elimDeadLoopVars` 与 ARM64 `LDP`/`STP` 两处真实缺陷）。其中 `pair/*` 覆盖 `field`、`nested`、`call`、`method`、`intrinsic`、`slice`、`alloc`、`stride` 8 组 A/B 对照，用 `extra_cost = (JIT_B / JIT_A) / (默认_B / 默认_A)` 隔离单一特征成本。
- **Go `-overlay` 零指令原生 CPU 热点采样**：外部 Lab 工具在编译期记录 `bytecode`、`loop_preheader`、`loop_vec`、`loop_scalar`、`loop_epilogue`、`loop_poll`、`loop_deopt`、`cold`、`poll`、`trampoline` 地址区间（不向 JIT 代码插入额外指令），将 CPU profile 叶子 PC 映射至源码行与循环子区，驱动自动瓶颈分诊（`cold_exit_bound`、`gc_bound`、`native_callback_bound`）。
- **冷退出上下文、源码位置与独立堆探针**：在独立诊断进程采集 `native_to_go_by_opcode`、细分 `exit_context`、Lua 行号/PC 级冷退出位置（`sites`）、Tier-2 编译/拒绝/去优化计数与进程级 Go 堆分配/GC 计数（`heap`）。
- **仓库内置遥测与验证**：提供 `MOELUA_JIT_ALG`（`all`/`off`/`dry`/逐规则）与 `AlgStats`/`AlgDiag`、`vm/jit_feedback.go` 类型与 `preheader` 失败反馈、SHA-256 离线 PGO 缓存、`cmd/benchcmp` 子进程峰值 RSS 探针、454 项 PUC Lua 5.5.1 自动差分模糊器及跨平台 ARM64 蹦床自测；外部 Python/Go `-overlay` 工具与离线看板保留在仓库外以保持 Go 模块零额外依赖。

**历史验证汇总（`v0.3.27` / `f0c15ca`）**：`go test -count=1 ./...` 全包 PASS（含 `LUA55_TESTES`、`TestARM64PairOffsetBounds`、**454+ 项 `R1..R7` 自动差分模糊 0 差异**、新增 `TestSparePagesTrimmedWhenSmallPagesDropActivePages`、`TestFeedbackQuickSigTransitionsAndZeroAlloc`、`TestTier2NoEffectMemoAndLoopFreeFlag`、`TestLeafInlineSelfFieldBoolCmpSetParity` 及 `cmd/moelua-slim`/`cmd/moelua-batch` `-race`）、4 个构建标签全通过、`GOOS=linux GOARCH=arm64` 交叉 `go vet`/`go build` 全通过、`build_check.py` **16/16**、`emit_check.py` **168/168 PASS**（0 错误）；锁核 `CPU 15` 上 `from26`（`UP-32` vs `v0.3.26` `40bf476`）批量总耗时 **`2822.96 → 2743.44 ms`（`1.0290×`）**，`trad-25` 对拍上游 **`2.1622×`**，`ichor_grace` 37 项 **`2.3651×`**，全 140 项 **`9.4736×`**（中位数 `3.6347×`，`135/140 ≥ 1×`）。
