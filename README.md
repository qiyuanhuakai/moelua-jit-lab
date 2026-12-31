<p align="center">
  <img src="docs/assets/moelua-logo.jpg" alt="MoeLua logo" width="256" height="256">
</p>

# MoeLua JIT Lab

`moelua-jit-lab` is a JIT compiler and runtime optimization research fork of [`yuchanns/moelua`](https://github.com/yuchanns/moelua), a pure-Go (`CGO_ENABLED=0`) Lua 5.5.1 implementation with a Plan 9 direct-threaded interpreter, an optional native ARM64/AMD64 JIT, and per-`State` noscan Arenas with a Lua 5.5.1 GC.

- **Current version**: **`v0.3.23`** (`c194857`), synced with upstream [`yuchanns/moelua`](https://github.com/yuchanns/moelua) **`4f8d5cd`** (`v0.2.0-alpha.3` + README benchmark update).
- **Patch history**: **60 base patches** (`v0.3.8`: `01–20`, `22–61`) + **135 incremental commits** (`p62`–`v0.3.23`), fully documented in **[`PATCHES.md`](PATCHES.md)**.
- **Design principle**: derive optimizations strictly from SSA data dependencies, control flow, types, mathematical invariants, and side-effect proofs — never from benchmark names, variable names, script hashes, or hard-coded test constants. When equivalence cannot be proved, fall back safely to the original execution path.

---

## Key Optimizations

### 1. Decoupled SSA Algorithmic Optimization Framework (`AlgR1`–`AlgR7`)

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

### 2. General Compiler & Microarchitecture Improvements

- **Analysis & IR**: DBM relational abstract interpretation, cost-guided SSA superoptimizer, fixed-point LICM (pure arithmetic + preheader guards), loop-local escape analysis & non-escaping `OpNewTableSmall` scalar replacement (SRA), nested uniform-shape BCE, and `OP_RETURN` early exits in Tier-2 loops.
- **Arithmetic & FP Codegen**: `MOVSD → MOVAPD` for x86-64 scalar reg-reg copies (breaking partial-register upper-lane false dependencies), `XORPD; CVTSI2SDQ` false-dependency break, 4× unrolling for pure high-latency inner-for FP sum reductions (preserving left-associated IEEE-754 order), Granlund-Montgomery magic multiply-high for constant `OpModI`, exact float `OP_MODK` (`< 2^52`), and `OP_POWK` fast paths.
- **Strings, Loops & Compile Cost**: string SSA ops with `string.byte(string.sub(s,k,k))` and `string.char(table.unpack(...))` fusion, generalized 2-level nested `for`/`while` loops with precise deoptimization, countdown inner-for poll hoisting, `sync.Pool` `Assembler` buffers with compact label/patch tables, and `ir.Feedback` reuse across Tier-2 checks.

### 3. Runtime, OOP, Table, GC & Embedding Improvements

- **Tables & OOP**: pre-shaped `NEWTABLE` fast path extended to `1..8` fields, inline `arrGeneric` `nil` writes (`tblFlagMayHaveNil`) with `BarrierBack` on append, consecutive `GETFIELD`/`SETFIELD` `*Table` reuse, `OP_SELF + OP_CALL/TAILCALL` fusion, 2-entry PIC fast path, `OpLenTable`, inline `__index` proxy-chain walk, and guarded pure `pcall` / `pcall(error)` / `setmetatable` / `math.max` / `select` / `tostring` paths.
- **GC & Arena**: inline exhausted head-page unlink (`nextAvail != 0` and `nextAvail == 0`), deferred `sweepListStep` unlinking, inline non-white fast path in `gcTraverseTable`, and inline `Collector.BarrierBack`.
- **Sorting & Zero-Alloc Go Embedding**: branchless-NaN pooled 11-bit `radixSortFloat64Checked` (`>= 512`, falling back to upstream Lua 5.5 `auxsort` for small/NaN/guarded paths), pure strict `OP_LT` comparator fast paths, and zero-allocation `Call0` / `Call1Int` / `Call1Float` / `CallInto` host entry points.

---

## Benchmarks (`v0.3.23` vs Upstream `4f8d5cd` & PUC Lua 5.5.1)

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

---

## Correctness, Verification & Architecture Boundary

- **Go test suite**: `go test -count=1 ./...` with `LUA55_TESTES` passes **15/15 packages** (including upstream `load_dump_test.go`, warning state-machine tests, `proxy_shape_sort_test.go`, `TestRunIsNotBig`, `TestGeneratedInterpFresh`, and all 7 `sizeof(vm.State) <= 880` tests at exactly **`880 B`**).
- **Differential fuzzing**: `TestJITDifferentialFuzzAndMissedOpts` passes **454 cases / 0 mismatches** vs PUC Lua 5.5.1 with **`R1..R7` all active** (and `off`/`dry` emitting `0`).
- **Audit regression suites (5 modes each vs PUC Lua 5.5.1)**: `audit-v0317` `104 × 5 = 520` runs (**0 mismatches**), `audit-v0314/edge` `41 × 5 = 205` runs (**0 mismatches**), `audit-v038/pcall` `9 × 5 = 45` runs (**0 mismatches**).
- **Build tags & zero-alloc embedding**: `go vet` passes on `windows/amd64` and `linux/arm64`; `go build` passes for `-tags moeluanojit`, `moeluafloatnil`, `moeluafaithful`, and `moeluaregcheck`; `BenchmarkGoEmbedZeroAllocCall` reports **`0 B/op, 0 allocs/op`** across all 5 sub-benchmarks (`Call0` `48.33 ns/op`, `Call1` `48.81 ns/op`, `Call1Int` `49.18 ns/op`, `Call1Float` `48.81 ns/op`, `CallInto` `147.9 ns/op`).
- **Lab checks**: `build_check.py` **16/16**; `emit_check.py` **128/128**.
- **ARM64 boundary disclosure**: `GOOS=linux GOARCH=arm64` is verified via cross `go vet`, cross `go build`, and host-side codegen validation (`emit_check.py 128/128`). It has **not** been executed natively on ARM64 hardware.

---

## Quick Start

### Clone & Use

The Go module path remains `github.com/yuchanns/moelua` for drop-in compatibility with upstream. Clone locally and point `go.mod` to your checkout with `replace`:

```sh
git clone https://github.com/qiyuanhuakai/moelua-jit-lab.git
```

```go
// go.mod in your application:
replace github.com/yuchanns/moelua => /path/to/moelua-jit-lab
```

Requires **Go 1.27+**.

### Controlling Algorithmic Optimizations

```sh
# Default: all safe algorithmic rules enabled
MOELUA_JIT_ALG=all  go run ./cmd/moelua -jit script.lua

# Disable all algorithmic replacements (keep general JIT optimizations)
MOELUA_JIT_ALG=off  go run ./cmd/moelua -jit script.lua

# Dry-run: analyze and record telemetry without emitting replacements
MOELUA_JIT_ALG=dry  go run ./cmd/moelua -jit script.lua

# Enable a specific subset of rules
MOELUA_JIT_ALG=r1,r2,r3,r4,r5,r6,r7  go run ./cmd/moelua -jit script.lua
```

### Go Embedding Example

```go
package main

import (
	"fmt"

	"github.com/yuchanns/moelua"
)

func main() {
	s, err := moelua.New(moelua.WithJIT())
	if err != nil {
		panic(err)
	}
	defer s.Close()

	chunk, err := moelua.Compile("=example", `
		local s = 0
		for i = 1, 1000000 do
			s = s + i
		end
		return s
	`)
	if err != nil {
		panic(err)
	}
	fn, err := s.Load(chunk)
	if err != nil {
		panic(err)
	}
	out, err := s.Call1(fn)
	if err != nil {
		panic(err)
	}
	fmt.Println(out.Int()) // 500000500000
}
```

### Testing

```sh
# Default test suite (interpreter + native JIT + 454-case differential fuzzer)
go test -count=1 ./...

# With the official PUC-Rio Lua 5.5.1 test suite
LUA55_TESTES=/path/to/lua/testes go test -count=1 ./...

# Zero-allocation Go embed call benchmarks
go test -run=^$ -bench=BenchmarkGoEmbedZeroAllocCall -benchmem ./vm

# Alternative build tags & ARM64 cross-check
go build -tags moeluanojit ./...
go build -tags moeluafloatnil ./...
go build -tags moeluafaithful ./...
go build -tags moeluaregcheck ./...
GOOS=linux GOARCH=arm64 go vet ./... && GOOS=linux GOARCH=arm64 go build ./...
```

---

## Documentation

- [`PATCHES.md`](PATCHES.md): complete catalog of all 60 `v0.3.8` base patches (`01–20`, `22–61`) and all 135 incremental commits (`p62`–`v0.3.23`), including mechanisms, significance, and `AlgR1`–`AlgR7` semantic guards.
- [`docs/benchmarks.md`](docs/benchmarks.md): upstream cross-engine benchmark reference (`Apple M1 Max`, `darwin/arm64`).

## Acknowledgements

- [`yuchanns/moelua`](https://github.com/yuchanns/moelua): the upstream Go Lua 5.5.1 engine, Plan 9 direct-threaded interpreter, noscan Arena + Lua 5.5.1 GC, and native JIT baseline that this lab builds upon.
- [PUC-Rio Lua 5.5.1](https://www.lua.org/): language specification, bytecode format, reference implementation (`third_party/lua`), and official conformance suite (`testes/`).
- [Grace](https://github.com/egoist/grace): mathematical inspiration for recurrence and affine fast-exponentiation structures (independently re-implemented for Lua 5.5.1 runtime semantics).
- [V8](https://v8.dev/) and [QuickJS](https://bellard.org/quickjs/): hidden classes (Shapes), inline caches, prototype-epoch invalidation, and compact 16-byte tagged values.
- [modernc.org/lua](https://pkg.go.dev/modernc.org/lua), [Are We Fast Yet](https://github.com/smarr/are-we-fast-yet), [The Computer Language Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/), and Mike Pall's Lua SciMark 2.0a for benchmark suites and baselines.
