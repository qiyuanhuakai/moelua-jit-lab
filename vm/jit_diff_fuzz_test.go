//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

type diffCase struct {
	name string
	src  string
}

func genDiffFuzzCases(seed int64) []diffCase {
	rng := rand.New(rand.NewSource(seed))
	cases := make([]diffCase, 0, 360)
	add := func(cat string, i int, src string) {
		cases = append(cases, diffCase{name: fmt.Sprintf("%s_%03d", cat, i), src: src})
	}

	// 1. Integer arithmetic wraparound & bit ops (50 cases).
	for i := range 50 {
		a := rng.Int63()
		if rng.Intn(2) == 0 {
			a = -a
		}
		b := rng.Int63n(1000) - 500
		if b == 0 {
			b = 7
		}
		sh := rng.Intn(70) - 5
		mask := (uint64(1) << uint(rng.Intn(24)+1)) - 1
		ops := []string{"+", "-", "*"}
		op := ops[rng.Intn(len(ops))]
		add("intwrap", i, fmt.Sprintf(`
			local x, y = %d, %d
			local s = x %s y
			s = s + (x // %d) - (x %% %d)
			s = (s << %d) ~ (s >> %d)
			s = (s & %d) | ((~s) & 0x55)
			return s
		`, a, b, op, b, b, sh, (sh+13)%66-2, mask))
	}

	// 2. R1 arithmetic progressions & near-misses (40 cases).
	for i := range 40 {
		n := 200 + rng.Intn(4000)
		step := rng.Intn(7) - 3
		if step == 0 {
			step = 1
		}
		start, end := 1, n
		if step < 0 {
			start, end = n, 1
		}
		a := rng.Intn(9) - 4
		b := rng.Intn(17) - 8
		if i%4 == 0 {
			// Near-miss with conditional branch inside loop.
			add("r1_near", i, fmt.Sprintf(`
				local s = 0
				for i = %d, %d, %d do
					if i %% 3 == 0 then s = s + i * %d + %d else s = s - i end
				end
				return s
			`, start, end, step, a, b))
		} else {
			add("r1", i, fmt.Sprintf(`
				local s = %d
				for i = %d, %d, %d do s = s + (%d * i + %d) end
				return s
			`, rng.Intn(100)-50, start, end, step, a, b))
		}
	}

	// 3. R2 affine recurrences with & without mask (35 cases).
	for i := range 35 {
		n := 100 + rng.Intn(1500)
		a := []int64{1, 2, 3, 5, -1, -3, 1103515245}[rng.Intn(7)]
		c := int64(rng.Intn(101) - 50)
		x0 := int64(rng.Intn(50) - 25)
		if i%3 == 0 {
			mask := (uint64(1) << uint(rng.Intn(30)+8)) - 1
			add("r2_mask", i, fmt.Sprintf(`
				local x = %d
				for i = 1, %d do x = (x * %d + %d) & %d end
				return x
			`, x0, n, a, c, mask))
		} else {
			add("r2", i, fmt.Sprintf(`
				local x = %d
				for i = 1, %d do x = x * %d + %d end
				return x
			`, x0, n, a, c))
		}
	}

	// 4. R3 2-variable linear & affine recurrences (35 cases).
	for i := range 35 {
		n := 50 + rng.Intn(800)
		a, b := rng.Intn(5)-2, rng.Intn(5)-2
		c, d := rng.Intn(5)-2, rng.Intn(5)-2
		e, f := rng.Intn(7)-3, rng.Intn(7)-3
		if i%2 == 0 {
			e, f = 0, 0
		}
		if i%5 == 0 {
			// Subring form u*I + v*J.
			u, v := rng.Intn(5)-2, rng.Intn(5)-2
			a, b, c, d = u, v, v, u+v
		}
		add("r3", i, fmt.Sprintf(`
			local x, y = %d, %d
			for i = 1, %d do
				x, y = %d*x + %d*y + %d, %d*x + %d*y + %d
			end
			return x ~ (y << 1)
		`, rng.Intn(11)-5, rng.Intn(11)-5, n, a, b, e, c, d, f))
	}

	// 5. Float & R4 exact dyadic/integer reductions + NaN/-0.0/Inf (35 cases).
	for i := range 35 {
		n := 200 + rng.Intn(1500)
		switch i % 5 {
		case 0:
			add("r4_dyadic", i, fmt.Sprintf(`
				local s = 0.0
				for i = 1, %d do s = s + 0.25 end
				return s
			`, n))
		case 1:
			add("r4_idx", i, fmt.Sprintf(`
				local s = 0.0
				for i = 1, %d do s = s + i end
				return s
			`, n))
		case 2:
			add("flt_negzero", i, fmt.Sprintf(`
				local z = -0.0
				local s = z
				for i = 1, %d do s = s + z end
				return 1.0 / s
			`, 1+(i%7)))
		case 3:
			add("flt_nan_cmp", i, `
				local n = 0.0/0.0
				local r = 0
				if n == n then r = r + 1 end
				if n < 1.0 then r = r + 2 end
				if n <= 1.0 then r = r + 4 end
				if not (n ~= n) then r = r + 8 end
				return r
			`)
		case 4:
			add("flt_2p53", i, fmt.Sprintf(`
				local f = 9007199254740992.0
				local k = 9007199254740993
				local a = (f == k) and 1 or 0
				local b = (f < k) and 2 or 0
				local c = (k <= f) and 4 or 0
				local d = (9007199254740992 == f) and 8 or 0
				return a + b + c + d + (%d %% 3)
			`, i))
		}
	}

	// 6. Dense & nested array reductions (R5 + BCE + holes + mutation) (35 cases).
	for i := range 35 {
		n := 16 + rng.Intn(64)
		switch i % 4 {
	case 0:
		add("r5_basic", i, fmt.Sprintf(`
				local a = {}
				for i = 1, %d do a[i] = (i * 13 + %d) %% 97 - 48 end
				local s = 0
				for r = 1, %d do
					for i = 1, %d do s = s + a[i] end
				end
				return s
			`, 64+rng.Intn(64), i, 1200+rng.Intn(800), 64))
	case 1:
		add("r5_outer_neg", i, fmt.Sprintf(`
				local a = {}
				for i = 1, %d do a[i] = i - %d end
				local s = 0
				for r = %d, 1, -%d do
					for i = 1, %d do s = s + a[i] * 2 end
				end
				return s
			`, 64+rng.Intn(32), i%10, 1200+rng.Intn(800), 1+(i%3), 64))
		case 2:
			add("arr_float_mut", i, fmt.Sprintf(`
				local a = {}
				for i = 1, %d do a[i] = i * 0.5 end
				local s = 0.0
				for r = 1, %d do
					for i = 2, %d - 1 do
						a[i] = (a[i-1] + a[i+1]) * 0.5
						s = s + a[i]
					end
				end
				return s
			`, n, 8, n))
		case 3:
			add("arr_hole_promote", i, fmt.Sprintf(`
				local a = {}
				for i = 1, %d do a[i] = i end
				a[%d] = nil
				a[%d] = "tag"
				local s = 0
				for i = 1, %d do
					local v = a[i]
					if type(v) == "number" then s = s + v else s = s + 1 end
				end
				return s
			`, n, 1+(i%n), 1+((i+3)%n), n))
		}
	}

	// 7. Temp tables, field mutations, virtual-object & escaping patterns (30 cases).
	for i := range 30 {
		n := 200 + rng.Intn(800)
		switch i % 3 {
		case 0:
			add("tbl_noescape", i, fmt.Sprintf(`
				local s = 0
				for i = 1, %d do
					local t = { x = i, y = i %% 7 }
					s = s + t.x * t.y
				end
				return s
			`, n))
		case 1:
			add("tbl_ring_escape", i, fmt.Sprintf(`
				local q = {}
				local s = 0
				for i = 1, %d do
					local t = { id = i, v = i %% 5 }
					local k = (i %% 16) + 1
					if q[k] then s = s + q[k].id * q[k].v end
					q[k] = t
				end
				return s
			`, n))
		case 2:
			add("tbl_poly_fields", i, fmt.Sprintf(`
				local a = { x = 1, y = 2 }
				local b = { y = 3, x = 4 }
				local c = { z = 5, x = 6, y = 7 }
				local arr = { a, b, c }
				local s = 0
				for i = 1, %d do
					local o = arr[(i %% 3) + 1]
					s = s + o.x + o.y
					if i %% 10 == 0 then o.x = o.x + 1 end
				end
				return s
			`, n))
		}
	}

	// 8. Closures, upvalues, recursion, tail calls, varargs (30 cases).
	for i := range 30 {
		switch i % 3 {
		case 0:
			add("closure_uv", i, fmt.Sprintf(`
				local function make(base)
					local acc = base
					return function(d) acc = acc + d; return acc end
				end
				local f = make(%d)
				local s = 0
				for i = 1, 200 do s = s + f(i %% 5) end
				return s
			`, i))
		case 1:
			add("tailrec", i, fmt.Sprintf(`
				local function sum(n, acc)
					if n <= 0 then return acc end
					return sum(n - 1, acc + (n %% 7))
				end
				return sum(%d, %d)
			`, 100+i*10, i))
		case 2:
			add("vararg", i, fmt.Sprintf(`
				local function addall(a, ...)
					local s = a or 0
					local n = select("#", ...)
					for i = 1, n do
						local v = select(i, ...)
						s = s + v
					end
					return s
				end
				local function fwd(...) return addall(...) end
				local s = 0
				for i = 1, 80 do s = s + fwd(i, %d, i %% 3, 1) end
				return s
			`, i))
		}
	}

	// 9. pcall/error, string ops, metamethods, weak GC churn (35 cases).
	for i := range 35 {
		switch i % 5 {
		case 0:
			add("pcall_err", i, fmt.Sprintf(`
				local function f(x)
					if x %% 4 == 0 then error("boom") end
					return x * 3
				end
				local s = 0
				for i = 1, 120 do
					local ok, v = pcall(f, i + %d)
					if ok then s = s + v else s = s + 1 end
				end
				return s
			`, i))
		case 1:
			add("str_ops", i, fmt.Sprintf(`
				local t = "abcdefghij0123456789"
				local s = 0
				for i = 1, 150 do
					local k = ((i + %d) %% #t) + 1
					local ch = string.sub(t, k, k)
					s = s + string.byte(ch)
				end
				return s .. ":" .. #string.rep("xy", %d)
			`, i, 1+(i%6)))
		case 2:
			add("meta_ops", i, fmt.Sprintf(`
				local mt = {
					__index = function(o, k) return k == "extra" and %d or 0 end,
					__eq = function(a, b) return a.v == b.v end,
					__lt = function(a, b) return a.v < b.v end,
					__add = function(a, b) return a.v + b.v end,
				}
				local x = setmetatable({ v = %d }, mt)
				local y = setmetatable({ v = %d }, mt)
				local s = x + y + x.extra
				if x == y then s = s + 100 end
				if x < y then s = s + 200 end
				return s
			`, 1+i, i%5, (i+2)%5))
		case 3:
			add("meta_proxy_sub", i, fmt.Sprintf(`
				local Base = {}
				function Base:get() return self.x end
				local Sub = setmetatable({}, { __index = Base })
				function Sub.new(v)
					local o = setmetatable({ x = v }, { __index = Base })
					return setmetatable(o, { __index = Sub })
				end
				local s = 0
				for i = 1, 200 do
					local o = Sub.new(i + %d)
					s = s + o:get()
				end
				return s
			`, i))
		case 4:
			add("sort_cmp", i, fmt.Sprintf(`
				local a = {}
				for i = 1, 120 do a[i] = (i * 37 + %d) %% 91 end
				table.sort(a, function(x, y) return x > y end)
				local s = 0
				for i = 1, #a do s = s + a[i] * i end
				return s
			`, i))
		}
	}

	// 10. Math intrinsics, float-step for loops, pairs/ipairs, goto/break (30 cases).
	for i := range 30 {
		switch i % 3 {
		case 0:
			add("math_intr", i, fmt.Sprintf(`
				local sqrt, floor, abs = math.sqrt, math.floor, math.abs
				local s = 0.0
				for k = 1, 200 do
					local x = (k + %d) * 0.75
					s = s + sqrt(x) + floor(x) + abs(-x)
				end
				return s
			`, i))
		case 1:
			add("for_float", i, fmt.Sprintf(`
				local s = 0.0
				for x = 0.0, %d.0, 0.5 do s = s + x end
				return s
			`, 20+i))
		case 2:
			add("tfor_break", i, fmt.Sprintf(`
				local t = {}
				for k = 1, 50 do t[k] = k + %d end
				local s = 0
				for idx, v in ipairs(t) do
					if idx > %d then break end
					s = s + v
				end
				return s
			`, i, 10+(i%35)))
		}
	}

	cases = append(cases, genR6DiffCases(rand.New(rand.NewSource(seed^0x5236)))...)
	return cases
}

// genR6DiffCases generates deterministic differential fuzz cases exercising R6
// periodic dead-overwrite ring-store prefix skipping across power-of-two and
// non-power-of-two periods, forward/reverse steps, signed 64-bit wraparound
// offsets, boundary trip counts, scalar/table stores, and negative counterexamples.
func genR6DiffCases(rng *rand.Rand) []diffCase {
	cases := make([]diffCase, 0, 44)
	add := func(name, src string) {
		cases = append(cases, diffCase{name: "r6_" + name, src: src})
	}
	pow2 := []int{1, 2, 4, 8, 16, 64, 256}
	nonPow2 := []int{3, 5, 7, 11, 31, 63, 127, 251, 257}

	// Power-of-two and non-power-of-two periods (fwd + rev, scalar int & float).
	for _, p := range pow2 {
		n := 70000 + rng.Intn(4000)
		add(fmt.Sprintf("pow2_fwd_P%d", p), fmt.Sprintf(`
			local a = {}
			for j = 1, %d do a[j] = 0 end
			for i = 1, %d do a[(i %% %d) + 1] = i * 3 + 1 end
			return table.concat(a, ",")
		`, p, n, p))
	}
	for _, p := range nonPow2 {
		n := 70000 + rng.Intn(4000)
		if p%2 == 0 {
			add(fmt.Sprintf("nonp2_fwd_P%d", p), fmt.Sprintf(`
				local a = {}
				for j = 1, %d do a[j] = 0 end
				for i = 1, %d do a[(i %% %d) + 1] = i + 7 end
				return table.concat(a, ",")
			`, p, n, p))
		} else {
			add(fmt.Sprintf("nonp2_rev_P%d", p), fmt.Sprintf(`
				local a = {}
				for j = 1, %d do a[j] = 0 end
				for i = %d, 1, -1 do a[((i - 1) %% %d) + 1] = i * 2 - 3 end
				return table.concat(a, ",")
			`, p, n, p))
		}
	}

	// Signed 64-bit wraparound offsets near math.maxinteger / math.mininteger.
	for _, p := range []int{3, 5, 7, 11, 16, 31} {
		add(fmt.Sprintf("wrap_max_add_P%d", p), fmt.Sprintf(`
			local a = {}
			for j = 1, %d do a[j] = 0 end
			local off = math.maxinteger - 9998
			for i = 1, 10000 do a[(i + off) %% %d + 1] = i end
			return table.concat(a, ",")
		`, p, p))
		add(fmt.Sprintf("wrap_min_sub_P%d", p), fmt.Sprintf(`
			local a = {}
			for j = 1, %d do a[j] = 0 end
			local off = math.mininteger + 9998
			for i = -1, -10000, -1 do a[(i + off) %% %d + 1] = i end
			return table.concat(a, ",")
		`, p, p))
	}

	// Boundary trip counts: N < P, N == P, N == 2P-1, N == 2P, N > 65536.
	for _, tc := range []struct{ tag string; p, n int }{
		{"lt_P", 7, 6},
		{"eq_P", 7, 7},
		{"eq_2Pm1", 7, 13},
		{"eq_2P", 7, 14},
		{"gt_64k", 11, 70013},
		{"wrap_sub_2P", 7, 14},
	} {
		offExpr := "0"
		if tc.tag == "wrap_sub_2P" {
			offExpr = "-(math.mininteger + 5)"
		}
		add("bound_"+tc.tag, fmt.Sprintf(`
			local a = {}
			for j = 1, %d do a[j] = 0 end
			local off = %s
			for i = 1, %d do a[(i - off) %% %d + 1] = i end
			return table.concat(a, ",")
		`, tc.p, offExpr, tc.n, tc.p))
	}

	// Non-escaping small record stores {x = i} (both pre-allocated and empty).
	add("rec_empty_P16", `
		local a = {}
		for i = 1, 70000 do
			local o = {x = i}
			a[(i % 16) + 1] = o
		end
		local s = 0
		for j = 1, 16 do s = s + a[j].x * j end
		return s`)
	add("rec_pre_P7_wrap", `
		local a = {}
		for j = 1, 7 do a[j] = {x = 0} end
		local off = math.maxinteger - 9998
		for i = 1, 10000 do
			local o = {x = i}
			a[(i + off) % 7 + 1] = o
		end
		local s = 0
		for j = 1, 7 do s = s + a[j].x * j end
		return s`)
	add("rec_pre_P256_rev", `
		local a = {}
		for j = 1, 256 do a[j] = {x = 0} end
		for i = 80000, 1, -1 do
			local o = {x = i}
			a[(i % 256) + 1] = o
		end
		local s = 0
		for j = 1, 256 do s = s + a[j].x end
		return s`)

	// Negative counterexamples: must stay bit-exact and never mis-skip.
	add("neg_rmw", `
		local a = {}
		for j = 1, 7 do a[j] = 0 end
		for i = 1, 20000 do
			local idx = (i % 7) + 1
			a[idx] = a[idx] + i
		end
		return table.concat(a, ",")`)
	add("neg_newindex", `
		local calls = 0
		local mt = {__newindex = function(t, k, v) calls = calls + 1; rawset(t, k, v) end}
		local a = setmetatable({}, mt)
		for i = 1, 10000 do a[(i % 16) + 1] = i end
		local s = calls
		for j = 1, 16 do s = s + a[j] end
		return s`)
	add("neg_hash_keys", `
		local a = {[999999] = 42}
		for j = 1, 16 do a[j] = 0 end
		for i = 1, 70000 do a[(i % 16) + 1] = i end
		local s = a[999999]
		for j = 1, 16 do s = s + a[j] end
		return s`)
	add("neg_escape", `
		local a = {}
		for j = 1, 16 do a[j] = {x = 0} end
		local last
		for i = 1, 70000 do
			local o = {x = i}
			a[(i % 16) + 1] = o
			last = o
		end
		local s = last.x
		for j = 1, 16 do s = s + a[j].x end
		return s`)
	add("neg_step2", `
		local a = {}
		for j = 1, 8 do a[j] = 0 end
		for i = 1, 70000, 2 do a[(i % 8) + 1] = i end
		return table.concat(a, ",")`)
	add("neg_step_neg2", `
		local a = {}
		for j = 1, 8 do a[j] = 0 end
		for i = 70000, 1, -2 do a[(i % 8) + 1] = i end
		return table.concat(a, ",")`)

	// R7 generalized periodic sequence reduction cases (non-pow2/pow2/runtime P, stride, ops, wraparound, counterexamples).
	addR7 := func(name, src string) {
		cases = append(cases, diffCase{name: "r7_" + name, src: src})
	}
	for _, p := range []int{3, 5, 7, 11, 31, 251} {
		addR7(fmt.Sprintf("arr_sum_P%d", p), fmt.Sprintf(`
			local a = {}
			for i = 1, %d do a[i] = (i * 17) %% 101 - 50 end
			local s = 0
			for i = 1, 30000 do s = s + a[((i - 1) %% %d) + 1] end
			return s`, p, p))
	}
	addR7("arr_sum_P16_mask_rev", `
		local a = {}
		for i = 1, 16 do a[i] = i * 9 - 40 end
		local s = 0
		for i = 30000, 1, -1 do s = s + a[((i - 1) & 15) + 1] end
		return s`)
	addR7("arr_sum_P7_stride3", `
		local a = {3, 7, 11, 13, 17, 19, 23}
		local s = 0
		for i = 1, 30000, 3 do s = s + a[((i - 1) % 7) + 1] end
		return s`)
	addR7("arr_sum_P7_negstride3", `
		local a = {3, 7, 11, 13, 17, 19, 23}
		local s = 0
		for i = 30000, 1, -3 do s = s + a[((i - 1) % 7) + 1] end
		return s`)
	addR7("arr_sum_runtime_P13", `
		local function run(a, p, n)
			local s = 0
			for i = 1, n do s = s + a[((i - 1) % p) + 1] end
			return s
		end
		local a = {}
		for i = 1, 16 do a[i] = i * 5 - 20 end
		return run(a, 13, 25000)`)
	addR7("arr_xor_P5", `
		local a = {}
		for i = 1, 5 do a[i] = (1 << i) * 3 - 1 end
		local x = 99
		for i = 1, 30001 do x = x ~ a[((i - 1) % 5) + 1] end
		return x`)
	addR7("arr_min_P7", `
		local a = {}
		for i = 1, 7 do a[i] = (i * 19) % 41 - 20 end
		local m = 999
		for i = 1, 30000 do
			local v = a[((i - 1) % 7) + 1]
			if v < m then m = v end
		end
		return m`)
	addR7("arr_max_P7", `
		local a = {}
		for i = 1, 7 do a[i] = (i * 19) % 41 - 20 end
		local m = -999
		for i = 1, 30000 do
			local v = a[((i - 1) % 7) + 1]
			if v > m then m = v end
		end
		return m`)
	addR7("strbyte_xor_P7_rev", `
		local s = "PeriodicR7!"
		local sb = string.byte
		local x = 0
		for i = 30000, 1, -1 do x = x ~ sb(s, ((i - 1) % 7) + 1) end
		return x`)
	addR7("arr_float_sum_exact", `
		local a = {}
		for i = 1, 7 do a[i] = (i % 2 == 0) and -i or i end
		local s = 0.0
		for i = 1, 30000 do s = s + a[((i - 1) % 7) + 1] end
		return s`)
	addR7("arr_float_sum_negzero", `
		local a = {}
		for i = 1, 7 do a[i] = 0 end
		local s = -0.0
		for i = 1, 10000 do s = s + a[((i - 1) % 7) + 1] end
		return string.format("%q", tostring(s))`)
	addR7("arr_flt_sum_P7_exact", `
		local a, a0 = {}, {1.0, -3.0, 5.0, -2.0, 4.0, 0.0, -1.0}
		for k = 1, #a0 do a[k] = a0[k] end
		local s = 0.0
		for i = 1, 30000 do s = s + a[((i - 1) % 7) + 1] end
		return s`)
	addR7("arr_flt_sum_P7_decimal", `
		local a, a0 = {}, {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
		for k = 1, #a0 do a[k] = a0[k] end
		local s = 0.0
		for i = 1, 10000 do s = s + a[((i - 1) % 7) + 1] end
		return string.format("%.17g", s)`)
	addR7("arr_flt_sum_negzero_elem", `
		local a, a0 = {}, {0.0, -0.0, 1.0, -1.0, 0.0}
		for k = 1, #a0 do a[k] = a0[k] end
		local s = 0.0
		for i = 1, 10000 do s = s + a[((i - 1) % 5) + 1] end
		return (1.0 / s < 0) and "-0" or "+0"`)
	addR7("arr_flt_min_P7", `
		local a, a0 = {}, {3.5, -1.25, 9.75, -4.5, 2.0, 0.5, 7.125}
		for k = 1, #a0 do a[k] = a0[k] end
		local m = 100.0
		for i = 1, 30000 do
			local idx = ((i - 1) % 7) + 1
			local v = a[idx]
			if v < m then m = v end
		end
		return m`)
	addR7("arr_flt_max_P11_stride3", `
		local a, a0 = {}, {1.25, -9.5, 4.0, 11.75, -2.5, 0.5, 3.0, 7.5, -1.0, 6.25, 2.5}
		for k = 1, #a0 do a[k] = a0[k] end
		local m = -100.0
		for i = 1, 30000, 3 do
			local idx = ((i - 1) % 11) + 1
			local v = a[idx]
			if v > m then m = v end
		end
		return m`)
	addR7("arr_flt_min_nan_fallback", `
		local nan = 0.0 / 0.0
		local a, a0 = {}, {1.0, nan, -3.0, 2.0, 4.0}
		for k = 1, #a0 do a[k] = a0[k] end
		local m = 10.0
		for i = 1, 10000 do
			local idx = ((i - 1) % 5) + 1
			local v = a[idx]
			if v < m then m = v end
		end
		return m`)
	addR7("arr_flt_min_negzero_fallback", `
		local a, a0 = {}, {1.0, -0.0, 0.0, 2.0, 3.0}
		for k = 1, #a0 do a[k] = a0[k] end
		local m = 0.0
		for i = 1, 10000 do
			local idx = ((i - 1) % 5) + 1
			local v = a[idx]
			if v < m then m = v end
		end
		return (1.0 / m < 0) and "-0" or "+0"`)
	addR7("lut_int_strbyte_sum_P7", `
		local s = "Periodic!"
		local sb = string.byte
		local lut = {}
		for i = 1, 128 do lut[i] = (i * 13) % 37 - 18 end
		local acc = 0
		for i = 1, 30000 do acc = acc + lut[sb(s, ((i - 1) % 7) + 1)] end
		return acc`)
	addR7("lut_int_arr_xor_P5", `
		local src, lut = {}, {}
		local s0, l0 = {2, 4, 1, 5, 3}, {11, 22, 33, 44, 55}
		for k = 1, #s0 do src[k] = s0[k] end
		for k = 1, #l0 do lut[k] = l0[k] end
		local x = 7
		for i = 1, 30001 do x = x ~ lut[src[((i - 1) % 5) + 1]] end
		return x`)
	addR7("lut_flt_arr_sum_P7", `
		local src, lut = {}, {}
		local s0, l0 = {2, 5, 1, 4, 3, 6, 2}, {10.0, -20.0, 30.0, -40.0, 50.0, -60.0}
		for k = 1, #s0 do src[k] = s0[k] end
		for k = 1, #l0 do lut[k] = l0[k] end
		local acc = 0.0
		for i = 1, 30000 do acc = acc + lut[src[((i - 1) % 7) + 1]] end
		return acc`)
	addR7("lut_flt_arr_min_P7", `
		local src, lut = {}, {}
		local s0, l0 = {2, 5, 1, 4, 3, 6, 2}, {1.5, -2.5, 3.5, -4.5, 5.5, -6.5}
		for k = 1, #s0 do src[k] = s0[k] end
		for k = 1, #l0 do lut[k] = l0[k] end
		local m = 100.0
		for i = 1, 30000 do
			local idx = ((i - 1) % 7) + 1
			local v = lut[src[idx]]
			if v < m then m = v end
		end
		return m`)
	addR7("lut_metatable_fallback", `
		local src, s0 = {}, {1, 2, 9, 1, 2}
		for k = 1, #s0 do src[k] = s0[k] end
		local lut = setmetatable({10, 20}, {__index = function() return 7 end})
		local acc = 0
		for i = 1, 5000 do acc = acc + lut[src[((i - 1) % 5) + 1]] end
		return acc`)
	addR7("lut_self_alias_P5", `
		local a, a0 = {}, {2, 3, 4, 5, 1}
		for k = 1, #a0 do a[k] = a0[k] end
		local acc = 0
		for i = 1, 30000 do acc = acc + a[a[((i - 1) % 5) + 1]] end
		return acc`)
	addR7("arr_wrap_nonpow2", `
		local a = {1, 2, 3, 4, 5, 6, 7}
		local s = 0
		local lo = math.maxinteger - 3000
		local hi = math.maxinteger
		for i = lo, hi do s = s + a[((i - 1) % 7) + 1] end
		return s`)
	addR7("arr_wrap_pow2", `
		local a = {1, 2, 3, 4, 5, 6, 7, 8}
		local s = 0
		local lo = math.maxinteger - 3000
		local hi = math.maxinteger
		for i = lo, hi do s = s + a[((i - 1) & 7) + 1] end
		return s`)
	addR7("neg_mt_arr", `
		local a = setmetatable({1, 2, 3}, {__index = function() return 7 end})
		local s = 0
		for i = 1, 3000 do s = s + a[((i - 1) % 5) + 1] end
		return s`)
	addR7("neg_decimal_arr", `
		local a = {0.1, 0.2, 0.3, 0.4, 0.5}
		local s = 0.0
		for i = 1, 3000 do s = s + a[((i - 1) % 5) + 1] end
		return s`)
	// Stage 3: 2-sequence pointwise composition f(seq1(i), seq2(i)) with lcm(P1, P2).
	addR7("seq2_add_P3_P5", `
		local a, b = {}, {}
		local a0, b0 = {3, -7, 11}, {2, 5, -1, 8, -4}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 1, 30000 do s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1]) end
		return s`)
	addR7("seq2_sub_P6_P10", `
		local a, b = {}, {}
		local a0, b0 = {10, -3, 7, 2, -9, 4}, {1, 8, -5, 3, 6, -2, 11, -4, 0, 5}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 1, 30000 do s = s + (a[((i - 1) % 6) + 1] - b[((i - 1) % 10) + 1]) end
		return s`)
	addR7("seq2_sub_rev_order_P6_P10", `
		local a, b = {}, {}
		local a0, b0 = {10, -3, 7, 2, -9, 4}, {1, 8, -5, 3, 6, -2, 11, -4, 0, 5}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 1, 30000 do s = s + (b[((i - 1) % 10) + 1] - a[((i - 1) % 6) + 1]) end
		return s`)
	addR7("seq2_mul_P3_P5_stride3", `
		local a, b = {}, {}
		local a0, b0 = {2, -3, 5}, {7, -11, 13, -17, 19}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 1, 30000, 3 do s = s + (a[((i - 1) % 3) + 1] * b[((i - 1) % 5) + 1]) end
		return s`)
	addR7("seq2_xor_P5_P7", `
		local a, b = {}, {}
		local a0, b0 = {3, 17, 29, 41, 53}, {7, 13, 23, 37, 47, 59, 71}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local x = 1234
		for i = 1, 30001 do x = x ~ (a[((i - 1) % 5) + 1] ~ b[((i - 1) % 7) + 1]) end
		return x`)
	addR7("seq2_and_sum_P4_P6_rev", `
		local a, b = {}, {}
		local a0, b0 = {0xFF, 0x0F, 0xF0, 0x55}, {0x33, 0x77, 0xAA, 0xCC, 0x1E, 0xE1}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 30000, 1, -1 do s = s + (a[((i - 1) & 3) + 1] & b[((i - 1) % 6) + 1]) end
		return s`)
	addR7("seq2_or_xor_P3_P4_neg2", `
		local a, b = {}, {}
		local a0, b0 = {1, 4, 16}, {2, 8, 32, 64}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local x = 0
		for i = 30000, 1, -2 do x = x ~ (a[((i - 1) % 3) + 1] | b[((i - 1) & 3) + 1]) end
		return x`)
	addR7("seq2_str_str_add_P3_P5", `
		local s1, s2 = "AbC!", "12345!"
		local sb = string.byte
		local acc = 0
		for i = 1, 30000 do acc = acc + (sb(s1, ((i - 1) % 3) + 1) + sb(s2, ((i - 1) % 5) + 1)) end
		return acc`)
	addR7("seq2_arr_str_xor_P5_P7", `
		local a, a0 = {}, {11, 22, 33, 44, 55}
		for k = 1, #a0 do a[k] = a0[k] end
		local s = "MoeLua!"
		local sb = string.byte
		local x = 77
		for i = 1, 30001 do x = x ~ (a[((i - 1) % 5) + 1] ~ sb(s, ((i - 1) % 7) + 1)) end
		return x`)
	addR7("seq2_str_arr_sub_P5_P3", `
		local s = "zYxWv!"
		local sb = string.byte
		local b, b0 = {}, {10, 20, 30}
		for k = 1, #b0 do b[k] = b0[k] end
		local acc = 0
		for i = 1, 30000 do acc = acc + (sb(s, ((i - 1) % 5) + 1) - b[((i - 1) % 3) + 1]) end
		return acc`)
	addR7("seq2_min_P3_P5", `
		local a, b = {}, {}
		local a0, b0 = {10, -5, 7}, {3, 12, -8, 1, 6}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local m = 9999
		for i = 1, 30000 do
			local idx1 = ((i - 1) % 3) + 1
			local idx2 = ((i - 1) % 5) + 1
			local v = a[idx1] - b[idx2]
			if v < m then m = v end
		end
		return m`)
	addR7("seq2_max_P6_P10", `
		local a, b = {}, {}
		local a0, b0 = {2, -4, 6, -8, 10, -12}, {1, 3, -5, 7, -9, 11, -13, 15, -17, 19}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local m = -9999
		for i = 1, 30000 do
			local idx1 = ((i - 1) % 6) + 1
			local idx2 = ((i - 1) % 10) + 1
			local v = a[idx1] + b[idx2]
			if v > m then m = v end
		end
		return m`)
	addR7("seq2_runtime_P7_P9", `
		local function run(a, b, p1, p2, n)
			local s = 0
			for i = 1, n do s = s + (a[((i - 1) % p1) + 1] * b[((i - 1) % p2) + 1]) end
			return s
		end
		local a, b = {}, {}
		for i = 1, 16 do a[i] = i - 8; b[i] = (i * 3) - 20 end
		return run(a, b, 7, 9, 30000)`)
	addR7("seq2_runtime_shared_P6_P10", `
		local function run(a, b, p1, p2, n)
			local s = 0
			for i = 1, n do s = s + (a[((i - 1) % p1) + 1] - b[((i - 1) % p2) + 1]) end
			return s
		end
		local a, b = {}, {}
		for i = 1, 16 do a[i] = i * 5 - 30; b[i] = (i * 2) - 10 end
		return run(a, b, 6, 10, 30000)`)
	addR7("seq2_offsets_bases_P3_P5", `
		local a, b = {}, {}
		local a0, b0 = {99, 1, 2, 3, 99}, {88, 77, 4, 5, 6, 7, 8}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = 1, 30000 do s = s + (a[((i + 2) % 3) + 2] + b[((i - 4) % 5) + 3]) end
		return s`)
	addR7("seq2_float_sum_exact", `
		local a, b = {}, {}
		local a0, b0 = {1, -2, 3}, {4, -5, 6, -7, 2}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0.0
		for i = 1, 30000 do s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1]) end
		return s`)
	addR7("seq2_float_sum_mul_ovf", `
		local a, b = {}, {}
		local a0, b0 = {math.mininteger, 1, 2}, {-1, 1, 1, 1, 1}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0.0
		for i = 1, 3000 do s = s + (a[((i - 1) % 3) + 1] * b[((i - 1) % 5) + 1]) end
		return s`)
	addR7("seq2_wrap_seq1_nonpow2", `
		local a, b = {}, {}
		local a0, b0 = {1, 2, 3}, {10, 20, 30, 40}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = math.maxinteger - 3000, math.maxinteger do
			s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) & 3) + 1])
		end
		return s`)
	addR7("seq2_wrap_seq2_nonpow2", `
		local a, b = {}, {}
		local a0, b0 = {1, 2, 3, 4}, {10, 20, 30, 40, 50}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = math.mininteger, math.mininteger + 3000 do
			s = s + (a[((i - 1) & 3) + 1] + b[((i - 1) % 5) + 1])
		end
		return s`)
	addR7("seq2_wrap_both_pow2", `
		local a, b = {}, {}
		local a0, b0 = {1, 2, 3, 4}, {10, 20, 30, 40, 50, 60, 70, 80}
		for k = 1, #a0 do a[k] = a0[k] end
		for k = 1, #b0 do b[k] = b0[k] end
		local s = 0
		for i = math.maxinteger - 3000, math.maxinteger do
			s = s + (a[((i - 1) & 3) + 1] + b[((i - 1) & 7) + 1])
		end
		return s`)
	addR7("seq2_lcm_gt_4096_runtime", `
		local function run(a, b, p1, p2, n)
			local s = 0
			for i = 1, n do s = s + (a[((i - 1) % p1) + 1] + b[((i - 1) % p2) + 1]) end
			return s
		end
		local a, b = {}, {}
		for i = 1, 80 do a[i] = i; b[i] = i * 2 end
		return run(a, b, 67, 71, 10000)`)
	addR7("seq2_neg_mt_seq2", `
		local a, a0 = {}, {1, 2, 3}
		for k = 1, #a0 do a[k] = a0[k] end
		local b = setmetatable({10, 20}, {__index = function() return 9 end})
		local s = 0
		for i = 1, 3000 do s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1]) end
		return s`)
	addR7("seq2_self_alias_P3_P5", `
		local a, a0 = {}, {3, -1, 4, 1, -5, 9}
		for k = 1, #a0 do a[k] = a0[k] end
		local s = 0
		for i = 1, 30000 do s = s + (a[((i - 1) % 3) + 1] + a[(i % 5) + 1]) end
		return s`)

	return cases
}

type diffResult struct {
	ok  bool
	typ string
	val string
}

func runMoeLuaDiffCase(src string, jitOn bool, algFlags ir.AlgFlags, pgoIn *PGOProfile, wantReport bool, trackPGO bool) (diffResult, ir.AlgReport, *PGOProfile, error) {
	s, err := NewStateWithLibs(LibBase|LibMath|LibString|LibTable, true, 0, nil)
	if err != nil {
		return diffResult{}, ir.AlgReport{}, nil, err
	}
	defer s.Close()
	if pgoIn != nil {
		s.LoadPGOProfile(pgoIn)
	}
	s.SetJITEnabled(jitOn)
	if jitOn {
		s.SetJITAlgFlags(algFlags)
	}
	if trackPGO {
		s.EnablePGOTracking()
	}
	cl, err := s.loadChunkString(src, "=diff", "t", NilValue(), false, false)
	if err != nil {
		return diffResult{ok: false, typ: "err", val: "compile"}, ir.AlgReport{}, nil, nil
	}
	vals, err := s.Call(cl)
	var rep ir.AlgReport
	if wantReport {
		rep = s.JITAlgReport()
	}
	var prof *PGOProfile
	if trackPGO {
		prof = s.SnapshotPGOProfile()
	}
	if err != nil {
		return diffResult{ok: false, typ: "err", val: "runtime"}, rep, prof, nil
	}
	if len(vals) == 0 {
		return diffResult{ok: true, typ: "nil", val: "nil"}, rep, prof, nil
	}
	v := vals[0]
	var typ, str string
	switch {
	case v.IsInt():
		typ = "integer"
		str = fmt.Sprintf("%d", v.Int())
	case v.IsFloat():
		typ = "float"
		f := v.Float()
		switch {
		case math.IsNaN(f):
			str = "nan"
		case math.IsInf(f, 1):
			str = "inf"
		case math.IsInf(f, -1):
			str = "-inf"
		default:
			str = fmt.Sprintf("%.17g", f)
		}
	case v.IsString():
		typ = "string"
		str = s.strVal(v)
	case v.IsBool():
		typ = "boolean"
		if v.IsTrue() {
			str = "true"
		} else {
			str = "false"
		}
	case v.IsNil():
		typ = "nil"
		str = "nil"
	default:
		typ = "other"
		str = s.FormatValue(v)
	}
	return diffResult{ok: true, typ: typ, val: str}, rep, prof, nil
}

func runPUCLuaBatch(t *testing.T, luaExe string, cases []diffCase) ([]diffResult, error) {
	t.Helper()
	dir := t.TempDir()
	driverPath := filepath.Join(dir, "driver.lua")
	listPath := filepath.Join(dir, "cases.txt")
	var listBuf strings.Builder
	for i, tc := range cases {
		p := filepath.Join(dir, fmt.Sprintf("c%03d.lua", i))
		if err := os.WriteFile(p, []byte(tc.src), 0o600); err != nil {
			return nil, err
		}
		listBuf.WriteString(p)
		listBuf.WriteByte('\n')
	}
	if err := os.WriteFile(listPath, []byte(listBuf.String()), 0o600); err != nil {
		return nil, err
	}
	driver := `
local list = arg[1]
for path in io.lines(list) do
  local fn, cerr = loadfile(path)
  if not fn then
    io.write("ERR\tcompile\t\n")
  else
    local ok, v = pcall(fn)
    if not ok then
      io.write("ERR\truntime\t\n")
    else
      local tp = type(v)
      if tp == "number" then
        tp = math.type(v)
        if tp == "integer" then
          io.write("OK\tinteger\t" .. string.format("%d", v) .. "\n")
        else
          if v ~= v then
            io.write("OK\tfloat\tnan\n")
          elseif v == math.huge then
            io.write("OK\tfloat\tinf\n")
          elseif v == -math.huge then
            io.write("OK\tfloat\t-inf\n")
          else
            io.write("OK\tfloat\t" .. string.format("%.17g", v) .. "\n")
          end
        end
      elseif tp == "string" then
        io.write("OK\tstring\t" .. v:gsub("\n", "\\n") .. "\n")
      elseif tp == "boolean" then
        io.write("OK\tboolean\t" .. tostring(v) .. "\n")
      elseif tp == "nil" then
        io.write("OK\tnil\tnil\n")
      else
        io.write("OK\tother\t" .. tostring(v) .. "\n")
      end
    end
  end
end
`
	if err := os.WriteFile(driverPath, []byte(driver), 0o600); err != nil {
		return nil, err
	}
	cmd := exec.Command(luaExe, "-E", driverPath, listPath)
	out, err := cmd.Output()
	if err != nil {
		return nil, err
	}
	lines := strings.Split(strings.TrimSuffix(string(bytes.ReplaceAll(out, []byte("\r\n"), []byte("\n"))), "\n"), "\n")
	if len(lines) != len(cases) {
		return nil, fmt.Errorf("PUC batch line count %d != %d", len(lines), len(cases))
	}
	res := make([]diffResult, len(cases))
	for i, line := range lines {
		parts := strings.SplitN(line, "\t", 3)
		if len(parts) < 3 {
			return nil, fmt.Errorf("bad PUC line %d: %q", i, line)
		}
		res[i] = diffResult{ok: parts[0] == "OK", typ: parts[1], val: parts[2]}
	}
	return res, nil
}

func TestJITDifferentialFuzzAndMissedOpts(t *testing.T) {
	// Verify JIT is available in this build.
	probe, err := NewStateWithLibs(LibBase, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	probe.SetJITEnabled(true)
	jitAvail := probe.JITEnabled()
	probe.Close()
	if !jitAvail {
		t.Skip("JIT unavailable in this build tag/platform")
	}

	cases := genDiffFuzzCases(20261230)
	if len(cases) < 300 {
		t.Fatalf("expected >= 300 fuzz cases, got %d", len(cases))
	}

	const luaExe = `D:\moeluajitlab\work35\lua55.exe`
	var puc []diffResult
	if _, statErr := os.Stat(luaExe); statErr == nil {
		var perr error
		puc, perr = runPUCLuaBatch(t, luaExe, cases)
		if perr != nil {
			t.Fatalf("PUC Lua 5.5.1 batch failed: %v", perr)
		}
	} else {
		t.Logf("PUC Lua binary not found at %s; comparing interp vs JIT modes only", luaExe)
	}

	// Track missed-optimization rejection reasons across the entire corpus.
	type rejKey struct {
		rule   string
		reason string
	}
	rejectCounts := make(map[rejKey]uint64)
	emittedByRule := make(map[string]uint64)
	execByRule := make(map[string]uint64)
	fallbackByRule := make(map[string]uint64)
	mismatches := 0

	for i, tc := range cases {
		interp, _, _, err := runMoeLuaDiffCase(tc.src, false, 0, nil, false, false)
		if err != nil {
			t.Fatalf("%s interp error: %v", tc.name, err)
		}
		jitOff, offRep, _, err := runMoeLuaDiffCase(tc.src, true, 0, nil, true, false)
		if err != nil {
			t.Fatalf("%s jit(alg=off) error: %v", tc.name, err)
		}
		if offRep.R6.Emitted != 0 || offRep.R6.Executed != 0 {
			t.Fatalf("%s jit(alg=off) unexpectedly emitted/executed R6: %+v", tc.name, offRep.R6)
		}
		if offRep.R7.Emitted != 0 || offRep.R7.Executed != 0 {
			t.Fatalf("%s jit(alg=off) unexpectedly emitted/executed R7: %+v", tc.name, offRep.R7)
		}
		if strings.HasPrefix(tc.name, "r6_") || strings.HasPrefix(tc.name, "r7_") {
			jitDry, dryRep, _, derr := runMoeLuaDiffCase(tc.src, true, ir.AlgDefault|ir.AlgDryRun|ir.AlgTrace, nil, true, false)
			if derr != nil {
				t.Fatalf("%s jit(alg=dry) error: %v", tc.name, derr)
			}
			if dryRep.R6.Emitted != 0 || dryRep.R6.Executed != 0 {
				t.Fatalf("%s jit(alg=dry) unexpectedly emitted/executed R6: %+v", tc.name, dryRep.R6)
			}
			if dryRep.R7.Emitted != 0 || dryRep.R7.Executed != 0 {
				t.Fatalf("%s jit(alg=dry) unexpectedly emitted/executed R7: %+v", tc.name, dryRep.R7)
			}
			if jitDry != interp {
				t.Errorf("MISMATCH %s jit_dry=%+v vs interp=%+v", tc.name, jitDry, interp)
				mismatches++
			}
		}
		jitAll, rep, pgoProf, err := runMoeLuaDiffCase(tc.src, true, ir.AlgDefault|ir.AlgTrace, nil, true, true)
		if err != nil {
			t.Fatalf("%s jit(alg=all) error: %v", tc.name, err)
		}
		jitPGO, _, _, err := runMoeLuaDiffCase(tc.src, true, ir.AlgDefault, pgoProf, false, false)
		if err != nil {
			t.Fatalf("%s jit(pgo) error: %v", tc.name, err)
		}

		ref := interp
		refName := "interp"
		if puc != nil {
			ref = puc[i]
			refName = "puc551"
			if interp != ref {
				t.Errorf("MISMATCH %s interp=%+v vs %s=%+v\nsrc=%s", tc.name, interp, refName, ref, tc.src)
				mismatches++
			}
		}
		for mode, got := range map[string]diffResult{
			"jit_off": jitOff,
			"jit_all": jitAll,
			"jit_pgo": jitPGO,
		} {
			if got != ref {
				t.Errorf("MISMATCH %s %s=%+v vs %s=%+v\nsrc=%s", tc.name, mode, got, refName, ref, tc.src)
				mismatches++
			}
		}

		// Aggregate AlgReport stats.
		for _, pair := range []struct {
			name string
			st   ir.AlgRuleStats
		}{
			{"R1", rep.R1}, {"R2", rep.R2}, {"R3", rep.R3}, {"R4", rep.R4}, {"R5", rep.R5}, {"R6", rep.R6}, {"R7", rep.R7},
		} {
			emittedByRule[pair.name] += pair.st.Emitted
			execByRule[pair.name] += pair.st.Executed
			fallbackByRule[pair.name] += pair.st.Fallbacks
			for reason, cnt := range pair.st.Rejected {
				rejectCounts[rejKey{pair.name, reason.String()}] += cnt
			}
		}
	}

	type rejRow struct {
		Rule   string `json:"rule"`
		Reason string `json:"reason"`
		Count  uint64 `json:"count"`
	}
	rows := make([]rejRow, 0, len(rejectCounts))
	for k, c := range rejectCounts {
		rows = append(rows, rejRow{Rule: k.rule, Reason: k.reason, Count: c})
	}
	slices.SortFunc(rows, func(a, b rejRow) int {
		if a.Count != b.Count {
			if a.Count > b.Count {
				return -1
			}
			return 1
		}
		if a.Rule != b.Rule {
			return strings.Compare(a.Rule, b.Rule)
		}
		return strings.Compare(a.Reason, b.Reason)
	})
	summary, _ := json.Marshal(struct {
		Cases     int               `json:"cases"`
		PUCCheck  bool              `json:"puc_check"`
		Mismatch  int               `json:"mismatches"`
		Emitted   map[string]uint64 `json:"emitted"`
		Executed  map[string]uint64 `json:"executed"`
		Fallbacks map[string]uint64 `json:"fallbacks"`
		TopReject []rejRow          `json:"top_rejections"`
	}{
		Cases:     len(cases),
		PUCCheck:  puc != nil,
		Mismatch:  mismatches,
		Emitted:   emittedByRule,
		Executed:  execByRule,
		Fallbacks: fallbackByRule,
		TopReject: rows[:min(len(rows), 15)],
	})
	t.Logf("DIFF_FUZZ_SUMMARY %s", summary)
	if mismatches != 0 {
		t.Fatalf("differential fuzz reported %d mismatches", mismatches)
	}
	if emittedByRule["R6"] == 0 || execByRule["R6"] == 0 {
		t.Fatalf("expected R6 emitted>0 and executed>0, got emitted=%d executed=%d", emittedByRule["R6"], execByRule["R6"])
	}
	if emittedByRule["R7"] == 0 || execByRule["R7"] == 0 {
		t.Fatalf("expected R7 emitted>0 and executed>0, got emitted=%d executed=%d", emittedByRule["R7"], execByRule["R7"])
	}
}
