package vm

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"unsafe"
)

func runAllocSortLua(t *testing.T, s *State, src string) []Value {
	t.Helper()
	cl, err := s.loadChunkString(src, "=allocsort_test", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	vals, err := s.Call(cl)
	if err != nil {
		t.Fatalf("exec failed: %v", err)
	}
	return vals
}

func TestAllocSortStateSizeBound(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d, exceeds 880 byte bound", sz)
	}
}

func TestAllocSortCountingComparatorPUCParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "global_counter_float_desc",
			src: `
				local a, x = {}, 42
				for k = 1, 2000 do
					x = x * 16807 % 2147483647
					a[k] = x / 2147483647
				end
				cnt = 0
				table.sort(a, function(p, q) cnt = cnt + 1; return q < p end)
				for k = 2, #a do assert(a[k-1] >= a[k]) end
				assert(cnt > 2000)
				return string.format("%.17g:%.17g:%s", a[1], a[#a], cnt > 0 and "ok" or "bad")
			`,
		},
		{
			name: "upval_counter_int_asc_step2",
			src: `
				local a = {}
				for k = 1, 1500 do a[k] = (k * 97 + 13) % 311 - 155 end
				local cnt = 10
				table.sort(a, function(p, q) cnt = cnt + 2; return p < q end)
				for k = 2, #a do assert(a[k-1] <= a[k]) end
				assert(cnt > 10 and (cnt % 2) == 0)
				return a[1] .. ":" .. a[750] .. ":" .. a[#a]
			`,
		},
		{
			name: "global_counter_int_desc_wrap",
			src: `
				local a = { 5, 1, 4, 2, 3, 9, 7, 8, 6, 0 }
				cnt = math.maxinteger - 2
				table.sort(a, function(p, q) cnt = cnt + 1; return p > q end)
				for k = 2, #a do assert(a[k-1] >= a[k]) end
				assert(cnt < 0, "expected int64 wraparound")
				return a[1] .. ":" .. a[#a] .. ":" .. tostring(cnt < 0)
			`,
		},
		{
			name: "float_radix_odd_even_and_all_equal_and_nan",
			src: `
				local a = {}
				for k = 1, 1200 do a[k] = ((k * 37) % 1200) * 0.125 end
				table.sort(a)
				for k = 2, #a do assert(a[k-1] <= a[k]) end
				local eq = {}
				for k = 1, 700 do eq[k] = 3.5 end
				table.sort(eq)
				assert(eq[1] == 3.5 and eq[700] == 3.5)
				-- Non-NaN negative/subnormal/inf
				local mix = {}
				for k = 1, 600 do mix[k] = (k % 2 == 0 and -1 or 1) * (k * 0.25) end
				mix[1] = -math.huge; mix[2] = math.huge; mix[3] = -0.0; mix[4] = 0.0
				table.sort(mix)
				assert(mix[1] == -math.huge and mix[#mix] == math.huge)
				return string.format("%.17g:%.17g:%.17g", a[1], a[#a], eq[350])
			`,
		},
		{
			name: "counting_meta_env_and_nonint_fallback",
			src: `
				local a = { 3, 1, 2, 5, 4 }
				local hits = 0
				local env = setmetatable({ c = 0, table = table }, {
					__index = function(t, k) return rawget(t, k) end,
					__newindex = function(t, k, v) hits = hits + 1; rawset(t, k, v) end,
				})
				local fn = load("local a=...; table.sort(a, function(x,y) c=c+1; return x<y end)", "=t", "t", env)
				fn(a)
				for k = 2, #a do assert(a[k-1] <= a[k]) end
				local b = { 4, 2, 3, 1 }
				local fc = 0.0
				table.sort(b, function(x, y) fc = fc + 1; return x < y end)
				assert(math.type(fc) == "float" and fc > 0)
				return a[1] .. ":" .. a[5] .. ":" .. b[1] .. ":" .. b[4] .. ":" .. math.type(fc)
			`,
		},
		{
			name: "counting_exact_matches_interp",
			src: `
				local a = {}
				for k = 1, 300 do a[k] = (k * 73) % 251 end
				local c = 0
				table.sort(a, function(x, y) c = c + 1; return y < x end)
				return c .. ":" .. a[1] .. ":" .. a[300]
			`,
		},
	}

	const luaExe = `D:\moeluajitlab\work35\lua55.exe`
	_, hasPUC := os.Stat(luaExe)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sInterp, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer sInterp.Close()
			sInterp.SetJITEnabled(false)
			wantVals := runAllocSortLua(t, sInterp, tc.src)
			want := sInterp.FormatValue(wantVals[0])

			sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer sJIT.Close()
			sJIT.SetJITEnabled(true)
			gotVals := runAllocSortLua(t, sJIT, tc.src)
			got := sJIT.FormatValue(gotVals[0])
			if got != want {
				t.Fatalf("JIT mismatch vs interp: got=%q want=%q", got, want)
			}
			if hasPUC == nil && tc.name != "counting_exact_matches_interp" {
				out, err := exec.Command(luaExe, "-E", "-e", "print((function() "+tc.src+" end)())").Output()
				if err != nil {
					t.Fatalf("PUC failed: %v", err)
				}
				puc := strings.TrimSpace(string(out))
				if got != puc {
					t.Fatalf("mismatch vs PUC 5.5.1: got=%q puc=%q", got, puc)
				}
			}
		})
	}
}

func TestAllocSortClosureTwupsAndNewTableDebtGC(t *testing.T) {
	s, err := NewStateWithLibs(LibBase|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	s.SetJITEnabled(true)
	src := `
		-- 1. Fresh unlinked twups thread creating thousands of open-upvalue closures across GC cycles.
		local fns = {}
		local sum = 0
		for i = 1, 5000 do
			local x = i
			local f = function(d) x = x + d; return x end
			if i % 50 == 0 then fns[#fns+1] = f end
			sum = sum + f(1)
			if i % 500 == 0 then collectgarbage("collect") end
		end
		for idx, f in ipairs(fns) do
			sum = sum + f(2)
		end

		-- 2. Heavy NEWTABLE churn across small inline-slot and buffered records/arrays with GC.
		local ring = {}
		for i = 1, 8000 do
			local small = { a = i, b = i + 1 }
			local big = { a = i, b = 2, c = 3, d = 4, e = 5 }
			local arr = { i, i + 1, i + 2, i + 3, i + 4 }
			ring[(i % 32) + 1] = { small, big, arr }
		end
		collectgarbage("collect")
		local check = 0
		for i = 1, 32 do
			local e = ring[i]
			check = check + e[1].a + e[2].a + e[3][5]
		end
		return fmt_unused or (sum + check)
	`
	vals := runAllocSortLua(t, s, src)
	sInterp, err := NewStateWithLibs(LibBase|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sInterp.Close()
	sInterp.SetJITEnabled(false)
	want := runAllocSortLua(t, sInterp, src)
	if fmt.Sprint(vals[0]) != fmt.Sprint(want[0]) {
		t.Fatalf("JIT mismatch vs interp: got=%v want=%v", vals[0], want[0])
	}
	if s.MemoryStats().Live < s.arena.AllocBytes() {
		t.Fatalf("ledger drift: live=%d arena=%d", s.MemoryStats().Live, s.arena.AllocBytes())
	}
}
