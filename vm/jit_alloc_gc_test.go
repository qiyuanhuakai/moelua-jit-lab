package vm

import (
	"math"
	"testing"
	"unsafe"
)

func runAllocGCLua(t *testing.T, s *State, src string) []Value {
	t.Helper()
	cl, err := s.loadChunkString(src, "=allocgc_test", "t", NilValue(), false, false)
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

func TestVirtualProxyMetatableSemantics(t *testing.T) {
	for _, jitOn := range []bool{false, true} {
		if jitOn && !JITSupported() {
			continue
		}
		name := "interp"
		if jitOn {
			name = "jit"
		}
		t.Run(name, func(t *testing.T) {
			s, err := NewStateWithLibs(LibBase|LibTable|LibString|LibDebug, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(jitOn)
			runAllocGCLua(t, s, `
				local Base = {}
				function Base:get() return self.x end
				function Base.new(x)
					return setmetatable({ x = x }, { __index = Base })
				end

				local Sub = {}
				setmetatable(Sub, { __index = Base })
				function Sub:get() return self.x * 10 end
				function Sub.new(x)
					local obj = Base.new(x)
					return setmetatable(obj, { __index = Sub })
				end

				-- Warm JIT virtual proxy fast path.
				local objs = {}
				for i = 1, 200 do
					objs[i] = Base.new(i)
					assert(objs[i]:get() == i)
				end

				-- Distinct materialized metatables per instance (exact Lua 5.5 semantics).
				local a, b = Base.new(7), Base.new(8)
				assert(a ~= b and not (a == b))
				assert(#a == 0)
				local ma, mb = getmetatable(a), getmetatable(b)
				assert(type(ma) == "table" and type(mb) == "table")
				assert(not rawequal(ma, mb))
				assert(ma.__index == Base and mb.__index == Base)

				-- Mutating one materialized proxy must not affect siblings.
				ma.__index = { get = function() return 999 end }
				ma.__eq = function() return true end
				assert(a:get() == 999)
				assert(b:get() == 8)
				assert(a == b)

				-- Clearing metatable and subclass replacement.
				assert(setmetatable(b, nil) == b)
				assert(getmetatable(b) == nil and b.get == nil)
				local sub = Sub.new(5)
				assert(sub:get() == 50)
				assert(getmetatable(sub).__index == Sub)

				-- GC must keep proto alive when only referenced via virtual proxy metaRef.
				local holder
				do
					local Ephemeral = { tag = "alive" }
					local function make(v)
						return setmetatable({ v = v }, { __index = Ephemeral })
					end
					for i = 1, 50 do holder = make(i) end
				end
				collectgarbage("collect")
				collectgarbage("collect")
				assert(holder.tag == "alive" and holder.v == 50)
				assert(getmetatable(holder).__index.tag == "alive")
			`)

			// Audit regression #1 & #2:
			// (a) pairs() / tostring() on warmed virtual proxies must not materialize wrappers
			//     (0 B retained growth after full GC) and must not poison memExceeded under tight memLimit.
			// (b) debug.getmetatable() and getmetatable() under tight memLimit must surface OOM cleanly
			//     without leaving s.memExceeded poisoned for subsequent zero-alloc operations.
			runAllocGCLua(t, s, `
				do
					local C = {}
					function C:val() return self.v end
					function C.new(v) return setmetatable({ v = v }, { __index = C }) end
					assert(C.new(0):val() == 0)
					_G._vp_new = C.new
				end
				_G._vp_objs = {}
				for i = 1, 500 do _G._vp_objs[i] = _G._vp_new(i) end
				_G._vp_arr = { 1, 2, 3 }
				function _G._vp_probe(n)
					local sum = 0
					for i = 1, n do
						local o = _G._vp_objs[i]
						for k, v in pairs(o) do
							if k == "v" then sum = sum + v end
						end
						local str = tostring(o)
						assert(type(str) == "string")
					end
					return sum
				end
				function _G._vp_oom_test()
					-- pairs() on virtual proxy must succeed without materialization or memExceeded poisoning.
					local n = 0
					for k, v in pairs(_G._vp_objs[200]) do n = n + v end
					assert(n == 200)
					-- debug.getmetatable() and getmetatable() must report OOM cleanly without poisoning subsequent rawset.
					local ok1 = pcall(debug.getmetatable, _G._vp_objs[200])
					assert(not ok1, "expected debug.getmetatable OOM under tight memLimit")
					rawset(_G._vp_arr, 1, 99)
					assert(_G._vp_arr[1] == 99)
					local ok2 = pcall(getmetatable, _G._vp_objs[201])
					assert(not ok2, "expected getmetatable OOM under tight memLimit")
					rawset(_G._vp_arr, 2, 88)
					assert(_G._vp_arr[2] == 88)
					return true
				end
				assert(_G._vp_probe(1) == 1)
			`)
			probeFn := GetGlobalRaw(s, "_vp_probe")
			oomFn := GetGlobalRaw(s, "_vp_oom_test")
			if err := s.CollectFull(); err != nil {
				t.Fatalf("CollectFull before pairs/tostring: %v", err)
			}
			beforeLive := s.arena.AllocBytes()
			res, err := s.Call(probeFn, IntValue(500))
			if err != nil || len(res) != 1 || res[0].Int() != 125250 {
				t.Fatalf("_vp_probe(500) = %v, %v", res, err)
			}
			if err := s.CollectFull(); err != nil {
				t.Fatalf("CollectFull after pairs/tostring #1: %v", err)
			}
			if err := s.CollectFull(); err != nil {
				t.Fatalf("CollectFull after pairs/tostring #2: %v", err)
			}
			// 500 materialized proxies would retain ~40 KiB; exact non-materializing delta is 0 B
			// (allow only <= 1 KiB transient intern-bucket slack if buckets grew during 500 tostring calls).
			if got := s.arena.AllocBytes(); got-beforeLive > 1024 {
				t.Fatalf("pairs/tostring materialized virtual proxies: live bytes %d -> %d (+%d B)", beforeLive, got, got-beforeLive)
			}
			if jitOn {
				objsTbl := s.asTable(GetGlobalRaw(s, "_vp_objs"))
				for i := int64(200); i <= 500; i++ {
					if !s.asTable(objsTbl.RawGetInt(s, i)).hasVirtualProxy() {
						t.Fatalf("_vp_objs[%d] lost virtual proxy flag after pairs/tostring", i)
					}
				}
				// Verify tight memLimit on pairs, debug.getmetatable, and getmetatable.
				// First trigger an OOM probe to flush any evictable emergency-GC caches (e.g. JIT/spare),
				// then set the limit to MemoryUsage()+16 so an 80B Table allocation is guaranteed to OOM.
				s.SetMemoryLimit(1)
				_, _ = s.NewTable(0, 1)
				_ = s.consumeMemErr()
				s.SetMemoryLimit(s.MemoryUsage() + 16)
				oomRes, oomErr := s.Call(oomFn)
				s.SetMemoryLimit(0)
				if oomErr != nil || len(oomRes) != 1 || !oomRes[0].IsTrue() {
					t.Fatalf("_vp_oom_test under tight memLimit failed: res=%v err=%v", oomRes, oomErr)
				}
				if !s.asTable(objsTbl.RawGetInt(s, 200)).hasVirtualProxy() {
					t.Fatalf("_vp_objs[200] should remain virtual proxy after OOM in debug.getmetatable")
				}
			}
		})
	}
}

func TestInlineSmallArrayTableSemantics(t *testing.T) {
	for _, jitOn := range []bool{false, true} {
		if jitOn && !JITSupported() {
			continue
		}
		name := "interp"
		if jitOn {
			name = "jit"
		}
		t.Run(name, func(t *testing.T) {
			s, err := NewStateWithLibs(LibBase|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(jitOn)
			runAllocGCLua(t, s, `
				local function make_trees(d)
					if d == 0 then return { false, false } end
					return { make_trees(d - 1), make_trees(d - 1) }
				end
				local function count_trees(n)
					if n[1] then return 1 + count_trees(n[1]) + count_trees(n[2]) end
					return 1
				end
				assert(count_trees(make_trees(10)) == 2047)

				-- 1..4 element generic & float-unboxed arrays + growth + promotion + string fields + rehash.
				for i = 1, 100 do
					local t1 = { i }
					local t2 = { i + 0.5, i + 1.5 }
					local t3 = { i, i + 1, i + 2 }
					local t4 = { 1.25, 2.5, 3.75, 4.0 }
					assert(#t1 == 1 and t1[1] == i)
					assert(#t2 == 2 and t2[1] == i + 0.5 and t2[2] == i + 1.5)
					assert(#t3 == 3 and t3[3] == i + 2)
					assert(#t4 == 4 and t4[4] == 4.0)

					-- In-place float -> generic promotion on inline array.
					t2[1] = "str"
					assert(t2[1] == "str" and t2[2] == i + 1.5)

					-- Spill beyond 4 elements.
					t4[5] = 5.5
					t4[6] = 6.5
					assert(#t4 == 6 and t4[1] == 1.25 and t4[6] == 6.5)

					-- Add string fields (growShapeSlots) & hash keys to inline array table.
					t3.a = "hello"
					t3.b = i * 2
					t3[100] = "sparse"
					assert(t3[1] == i and t3[3] == i + 2 and t3.a == "hello" and t3.b == i * 2 and t3[100] == "sparse")
				end
				collectgarbage("collect")
			`)
			if err := s.CollectFull(); err != nil {
				t.Fatalf("CollectFull: %v", err)
			}
			if s.mem.Live() < s.arena.AllocBytes() {
				t.Fatalf("ledger drift: mem.Live=%d arena=%d", s.mem.Live(), s.arena.AllocBytes())
			}
		})
	}
}
