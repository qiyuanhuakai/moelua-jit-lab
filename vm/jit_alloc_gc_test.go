package vm

import (
	"math"
	"testing"
	"unsafe"
)

func runAllocGCLua(t *testing.T, s *State, src string) []Value {
	t.Helper()
	cl, err := s.loadChunkString(src, "=allocgc_test", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	vals, err := s.Call(cl)
	if err != nil {
		t.Fatalf("exec failed: %v", err)
	}
	return vals
}

func TestAllocGCStateSizeBound(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d, exceeds 880 byte bound", sz)
	}
}

func TestAllocGCIncrementalAndGenerationalStress(t *testing.T) {
	for _, mode := range []string{"incremental", "generational"} {
		t.Run(mode, func(t *testing.T) {
			s, err := NewStateWithLibs(LibBase|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(true)
			src := `
				collectgarbage("` + mode + `")
				collectgarbage("collect")

				-- 1. Heavy inline-slot table, array, dict, closure, upvalue, and string churn.
				local ring = {}
				local acc = 0
				for i = 1, 20000 do
					local obj = { id = i, v = i % 7 }
					if i % 16 == 0 then
						obj[1] = i
						obj[2] = i + 1
						obj[3] = i + 2
						obj["extra_" .. (i % 5)] = i * 2
						obj.fn = function(x) return x + obj.id end
					end
					local k = (i % 64) + 1
					local prev = ring[k]
					if prev then
						acc = acc + prev.id * prev.v
					end
					ring[k] = obj
				end

				-- 2. Weak keys (ephemeron), weak values, and all-weak tables.
				local wk = setmetatable({}, { __mode = "k" })
				local wv = setmetatable({}, { __mode = "v" })
				local wkv = setmetatable({}, { __mode = "kv" })
				local pinned = {}
				for i = 1, 200 do
					local k = { i = i }
					local v = { v = i * 3 }
					wk[k] = v
					wv[i] = v
					wkv[k] = v
					if i % 20 == 0 then
						pinned[#pinned + 1] = k
					end
				end
				collectgarbage("collect")
				collectgarbage("collect")
				local wkCount, wvCount, wkvCount = 0, 0, 0
				for _ in pairs(wk) do wkCount = wkCount + 1 end
				for _ in pairs(wv) do wvCount = wvCount + 1 end
				for _ in pairs(wkv) do wkvCount = wkvCount + 1 end
				assert(wkCount == 10, "ephemeron count=" .. wkCount)
				assert(wvCount == 10, "weak value count=" .. wvCount)
				assert(wkvCount == 10, "all-weak count=" .. wkvCount)

				-- 3. Finalizer ordering & resurrection.
				local order = {}
				local res
				local mt = { __gc = function(o)
					order[#order + 1] = o.id
					if o.id == 2 then res = o end
				end }
				for i = 1, 3 do
					setmetatable({ id = i }, mt)
				end
				collectgarbage("collect")
				assert(#order == 3 and order[1] == 3 and order[2] == 2 and order[3] == 1, "bad __gc order")
				assert(res and res.id == 2, "resurrection failed")

				-- 4. Verify ledger count tracks live bytes cleanly (positive and finite).
				local kb = collectgarbage("count")
				assert(kb > 0 and kb == kb, "invalid gc count")
				return acc, kb
			`
			vals := runAllocGCLua(t, s, src)
			if len(vals) != 2 || !vals[0].IsInt() || !vals[1].IsNumber() {
				t.Fatalf("unexpected returns: %v", vals)
			}
			kb, _ := vals[1].ToFloat()
			if math.IsNaN(kb) || kb <= 0 {
				t.Fatalf("invalid collectgarbage('count')=%v", kb)
			}
			stats := s.MemoryStats()
			if stats.Live <= 0 || stats.Live < s.arena.AllocBytes() {
				t.Fatalf("ledger drift: stats.Live=%d arena=%d", stats.Live, s.arena.AllocBytes())
			}
			// Allocate and discard a large batch of mixed tables/strings; arena & ledger deltas must match.
			if err := s.CollectFull(); err != nil {
				t.Fatalf("baseline gc failed: %v", err)
			}
			churnSrc := `
				for i = 1, 5000 do
					local t = { a = i, b = i * 2 }
					if i % 4 == 0 then t[1] = i; t[2] = i + 1; t["k" .. (i % 8)] = i end
				end
				collectgarbage("collect")
			`
			runAllocGCLua(t, s, churnSrc)
			if err := s.CollectFull(); err != nil {
				t.Fatalf("warmup gc failed: %v", err)
			}
			baseLive := s.arena.AllocBytes()
			baseMemLive := s.mem.Live()
			runAllocGCLua(t, s, churnSrc)
			if err := s.CollectFull(); err != nil {
				t.Fatalf("post-churn gc failed: %v", err)
			}
			deltaArena := s.arena.AllocBytes() - baseLive
			deltaMem := s.mem.Live() - baseMemLive
			if deltaArena != deltaMem {
				t.Fatalf("ledger/arena delta mismatch after churn+GC: arena=%d mem=%d", deltaArena, deltaMem)
			}
		})
	}
}

func TestAllocGCBatchedSweepMemoryLedgerExact(t *testing.T) {
	s, err := NewStateWithLibs(LibBase|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	s.SetJITEnabled(true)
	runAllocGCLua(t, s, `
		local sum = 0
		for round = 1, 10 do
			local t = {}
			for i = 1, 2000 do
				t[i] = { a = i, b = i + 1, c = "s" .. i }
			end
			for i = 1, 2000 do
				if i % 2 == 0 then t[i] = nil end
			end
			collectgarbage("collect")
			sum = sum + #t
		end
		return sum
	`)
	if err := s.CollectFull(); err != nil {
		t.Fatalf("gc failed: %v", err)
	}
	if s.arena.AllocBytes() <= 0 || s.mem.Live() < s.arena.AllocBytes() {
		t.Fatalf("unexpected ledger/arena bytes: live=%d arena=%d", s.mem.Live(), s.arena.AllocBytes())
	}
	// Trigger full GC in generational mode too, verifying repeated minor/major transitions.
	runAllocGCLua(t, s, `
		collectgarbage("generational")
		local keep = {}
		for i = 1, 5000 do
			local x = { i = i, s = tostring(i) }
			if i % 50 == 0 then keep[#keep+1] = x end
		end
		collectgarbage("collect")
		assert(#keep == 100)
	`)
}
