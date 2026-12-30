package vm

import (
	"fmt"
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
