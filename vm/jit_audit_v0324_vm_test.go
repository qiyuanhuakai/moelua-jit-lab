//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
)

func runAuditV0324Parity(t *testing.T, name, src string) string {
	t.Helper()
	p, err := compiler.Compile("="+name, src)
	if err != nil {
		t.Fatalf("%s compile: %v", name, err)
	}
	runMode := func(jit, simd bool) (string, error) {
		s := NewTestState()
		defer s.Close()
		if jit {
			s.SetJITEnabled(true)
			if !s.JITEnabled() {
				t.Fatalf("%s: JIT unavailable", name)
			}
			s.SetJITSIMDEnabled(simd)
		}
		var out bytes.Buffer
		s.SetOutput(&out)
		cl, err := s.Load(p)
		if err != nil {
			return "", err
		}
		_, err = s.Call(ClosureValue(cl))
		return out.String(), err
	}
	outNo, errNo := runMode(false, false)
	outSc, errSc := runMode(true, false)
	outSi, errSi := runMode(true, true)
	if (errNo == nil) != (errSc == nil) || (errNo == nil) != (errSi == nil) {
		t.Fatalf("%s error mismatch:\n  noJIT: %v\n  scal:  %v\n  simd:  %v", name, errNo, errSc, errSi)
	}
	if errNo != nil {
		t.Fatalf("%s runtime error: %v", name, errNo)
	}
	if outNo != outSc || outNo != outSi {
		t.Fatalf("%s output mismatch:\n  noJIT: %q\n  scal:  %q\n  simd:  %q", name, outNo, outSc, outSi)
	}
	for _, luaExe := range []string{`D:\moeluajitlab\work35\lua55.exe`, `D:\moeluajitlab\lua55.exe`} {
		if _, err := os.Stat(luaExe); err == nil {
			cmd := exec.Command(luaExe, "-e", src)
			b, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("%s lua55 failed: %v\n%s", name, err, string(b))
			}
			puc := strings.ReplaceAll(string(b), "\r\n", "\n")
			if outSc != puc {
				t.Fatalf("%s PUC 5.5.1 mismatch:\n  jit: %q\n  puc: %q", name, outSc, puc)
			}
			break
		}
	}
	return outSc
}

func TestAuditV0324VM_H1_MayHaveNilFlagDirectPaths(t *testing.T) {
	t.Run("RawSetInt_arrGeneric_fast_path", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()
		tbl, err := s.NewTable(4, 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := int64(1); i <= 4; i++ {
			if err := tbl.RawSetInt(s, i, IntValue(i*10)); err != nil {
				t.Fatal(err)
			}
		}
		if tbl.arrKind != arrGeneric {
			t.Fatalf("expected arrGeneric, got %d", tbl.arrKind)
		}
		if tbl.hdr.Flags&tblFlagMayHaveNil != 0 {
			t.Fatalf("dense table should not have tblFlagMayHaveNil set")
		}
		if err := tbl.RawSetInt(s, 4, NilValue()); err != nil {
			t.Fatal(err)
		}
		if tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
			t.Fatalf("RawSetInt arrGeneric nil write must set tblFlagMayHaveNil")
		}
		if got := tbl.Len(s); got != 3 {
			t.Fatalf("Len after RawSetInt(4, nil) = %d, want 3", got)
		}
	})

	t.Run("rawSetIntSlow_typed_promotions_to_generic_nil", func(t *testing.T) {
		cases := []struct {
			name string
			vals []Value
			kind arrKind
		}{
			{"arrInt", []Value{IntValue(1), IntValue(2), IntValue(3), IntValue(4)}, arrInt},
			{"arrFloat", []Value{FloatValue(1.5), FloatValue(2.5), FloatValue(3.5), FloatValue(4.5)}, arrFloat},
			{"arrBool", []Value{BoolValue(true), BoolValue(false), BoolValue(true), BoolValue(false)}, arrBool},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				s := NewTestState()
				defer s.Close()
				tbl, err := s.NewTable(0, 0)
				if err != nil {
					t.Fatal(err)
				}
				for i, v := range tc.vals {
					if err := tbl.RawSetInt(s, int64(i+1), v); err != nil {
						t.Fatal(err)
					}
				}
				if tbl.arrKind != tc.kind {
					t.Fatalf("expected arrKind=%d, got %d", tc.kind, tbl.arrKind)
				}
				// Writing nil at an interior index promotes typed array -> arrGeneric.
				if err := tbl.RawSetInt(s, 2, NilValue()); err != nil {
					t.Fatal(err)
				}
				if tbl.arrKind != arrGeneric {
					t.Fatalf("expected arrGeneric after interior nil, got %d", tbl.arrKind)
				}
				if tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
					t.Fatalf("%s promotion on nil write must set tblFlagMayHaveNil (flags=%#x)", tc.name, tbl.hdr.Flags)
				}
			})
		}
	})

	t.Run("trySetExistingInt_arrGeneric_in_place_nil", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()
		tbl, err := s.NewTable(4, 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := int64(1); i <= 4; i++ {
			if err := tbl.RawSetInt(s, i, IntValue(i)); err != nil {
				t.Fatal(err)
			}
		}
		if tbl.arrKind != arrGeneric || tbl.hdr.Flags&tblFlagMayHaveNil != 0 {
			t.Fatalf("unexpected initial state: arrKind=%d flags=%#x", tbl.arrKind, tbl.hdr.Flags)
		}
		if !tbl.trySetExistingInt(s, 4, NilValue()) {
			t.Fatalf("expected trySetExistingInt(4, nil) to succeed")
		}
		if tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
			t.Fatalf("trySetExistingInt arrGeneric nil write must set tblFlagMayHaveNil")
		}
		if got := tbl.Len(s); got != 3 {
			t.Fatalf("Len after trySetExistingInt(4, nil) = %d, want 3", got)
		}
	})
}

func TestAuditV0324VM_H1_HotOpLenTableParity(t *testing.T) {
	t.Run("table_remove_arrGeneric_hot_loop", func(t *testing.T) {
		src := `
local function measure(t, n)
  local acc = 0
  for i = 1, n do
    acc = acc + #t
  end
  return acc
end
-- Warm up Tier-2 OpLenTable on dense arrGeneric first.
local warm = {}
for i = 1, 20 do warm[i] = {id = i} end
local wsum = measure(warm, 300)

-- Now shrink via table.remove (trailing and interior) and measure in hot Tier-2 #t loop.
local t = {}
for i = 1, 10 do t[i] = {v = i} end
local out = {}
for step = 1, 10 do
  out[#out + 1] = tostring(measure(t, 50))
  table.remove(t)
end
out[#out + 1] = tostring(measure(t, 50))

-- Also mutate mid-loop while OpLenTable is hot.
local t2 = {}
for i = 1, 12 do t2[i] = "s" .. i end
local s2 = 0
for i = 1, 120 do
  if i == 40 then table.remove(t2) end
  if i == 60 then table.remove(t2, 3) end
  if i == 80 then table.remove(t2) end
  s2 = s2 + #t2
end
print(wsum, table.concat(out, ","), s2, #t2)
`
		got := runAuditV0324Parity(t, "table_remove_arrGeneric_hot_loop", src)
		// 39*12 + 20*11 + 20*10 + 41*9 = 468 + 220 + 200 + 369 = 1257
		want := "6000\t500,450,400,350,300,250,200,150,100,50,0\t1257\t9\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("rawset_nil_arrGeneric_and_typed_hot_loop", func(t *testing.T) {
		src := `
local function sum_len(t, n)
  local s = 0
  for i = 1, n do
    s = s + #t
  end
  return s
end

-- Warm up Tier-2 OpLenTable.
local dummy = { {1}, {2}, {3}, {4} }
local _ = sum_len(dummy, 300)

-- 1. arrGeneric rawset trailing nil.
local tg = {}
for i = 1, 6 do tg[i] = {x = i} end
rawset(tg, 6, nil)
rawset(tg, 5, nil)
local lg = sum_len(tg, 100)

-- 2. arrInt -> interior nil promotion, then trailing nil to force unique border = 1.
local ti = {10, 20, 30, 40}
rawset(ti, 2, nil)
rawset(ti, 4, nil)
rawset(ti, 3, nil)
local li = sum_len(ti, 100)

-- 3. arrFloat -> interior nil promotion, then trailing nil to force unique border = 1.
local tf = {1.5, 2.5, 3.5, 4.5}
rawset(tf, 2, nil)
rawset(tf, 4, nil)
rawset(tf, 3, nil)
local lf = sum_len(tf, 100)

-- 4. arrBool -> interior nil promotion, then trailing nil to force unique border = 1.
local tb = {true, false, true, false}
rawset(tb, 2, nil)
rawset(tb, 4, nil)
rawset(tb, 3, nil)
local lb = sum_len(tb, 100)

-- 5. Mid-loop promotion of arrInt/arrFloat/arrBool via t[2] = nil followed by clearing tail.
local mi = {1, 2, 3, 4}
local mf = {1.25, 2.25, 3.25, 4.25}
local mb = {true, true, false, true}
local sm = 0
for i = 1, 120 do
  if i == 50 then
    mi[2] = nil; mi[3] = nil; mi[4] = nil
    mf[2] = nil; mf[3] = nil; mf[4] = nil
    mb[2] = nil; mb[3] = nil; mb[4] = nil
  end
  sm = sm + #mi + #mf + #mb
end

print(lg, li, lf, lb, sm)
`
		got := runAuditV0324Parity(t, "rawset_nil_arrGeneric_and_typed_hot_loop", src)
		// lg = 4*100 = 400; li = lf = lb = 1*100 = 100
		// sm = 49*(4+4+4) + 71*(1+1+1) = 588 + 213 = 801
		want := "400\t100\t100\t100\t801\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("table_move_with_nil_hot_loop", func(t *testing.T) {
		src := `
local function sum_len(t, n)
  local s = 0
  for i = 1, n do
    s = s + #t
  end
  return s
end
local w = { {1}, {2}, {3} }
local _ = sum_len(w, 300)

local dst = { "a", "b", "c", "d", "e" }
local src = {}
-- Move 3 nils from empty src[1..3] into dst[3..5].
table.move(src, 1, 3, 3, dst)
local l1 = sum_len(dst, 100)

-- Also move within the same table from beyond end into tail inside hot loop.
local dst2 = { "x", "y", "z", "w" }
local s2 = 0
for i = 1, 100 do
  if i == 50 then
    table.move(dst2, 5, 6, 3)
  end
  s2 = s2 + #dst2
end
print(l1, s2, #dst, #dst2)
`
		got := runAuditV0324Parity(t, "table_move_with_nil_hot_loop", src)
		// l1 = 2*100 = 200; s2 = 49*4 + 51*2 = 196 + 102 = 298
		want := "200\t298\t2\t2\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("trySetExistingInt_proto_and_meta_nil_hot_loop", func(t *testing.T) {
		src := `
local function sum_len(t, n)
  local s = 0
  for i = 1, n do
    s = s + #t
  end
  return s
end
local w = { {1}, {2}, {3}, {4} }
local _ = sum_len(w, 300)

-- Make t a proto table (used as __index) so JIT/interp fast path falls back to setISlow/trySetExistingInt.
local proto = { {1}, {2}, {3}, {4} }
local child = setmetatable({}, { __index = proto })
local _ = child[1]
proto[4] = nil
proto[3] = nil
local lp = sum_len(proto, 100)

-- Also test mid-loop proto nil write.
local p2 = { "a", "b", "c", "d" }
local _ = setmetatable({}, { __index = p2 })
local sp2 = 0
for i = 1, 100 do
  if i == 40 then
    p2[4] = nil
  end
  sp2 = sp2 + #p2
end
print(lp, sp2, #proto, #p2)
`
		got := runAuditV0324Parity(t, "trySetExistingInt_proto_and_meta_nil_hot_loop", src)
		// lp = 2*100 = 200; sp2 = 39*4 + 61*3 = 156 + 183 = 339
		want := "200\t339\t2\t3\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})
}

func makeABC(op bytecode.OpCode, a, b, c uint32) bytecode.Instruction {
	return bytecode.Instruction(op) |
		(bytecode.Instruction(a) << bytecode.PosA) |
		(bytecode.Instruction(b) << bytecode.PosB) |
		(bytecode.Instruction(c) << bytecode.PosC)
}

func TestAuditV0324VM_M1_TryFastStringCharTopInvariant(t *testing.T) {
	t.Run("direct_th_top_restored_in_open_and_unpack_helpers", func(t *testing.T) {
		// Direct unit check on tryFastStringCharOpen and tryFastStringCharUnpack to
		// guarantee th.top == ev.base + ev.bp.maxStack after 0, 1, and >maxStack args.
		s := NewTestState()
		defer s.Close()
		s.SetJITEnabled(true)
		th := s.cur()
		if err := th.ensureStack(s, 96); err != nil {
			t.Fatal(err)
		}
		bp := &boundProto{maxStack: 10}
		ev := frameEnv{
			base:  4,
			bp:    bp,
			stack: th.stackSlice(s.arena),
		}
		regs := windowIn(ev.stack, ev.base)
		wantTop := ev.base + int(bp.maxStack)

		for _, tc := range []struct {
			name string
			args []int64
			want string
		}{
			{"zero_args", nil, ""},
			{"one_arg", []int64{65}, "A"},
			{"gt_maxStack_args", func() []int64 {
				out := make([]int64, 26)
				for i := range out {
					out[i] = int64('A' + i)
				}
				return out
			}(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
		} {
			a := 1
			for i, v := range tc.args {
				ev.stack[ev.base+a+1+i] = IntValue(v)
			}
			th.top = ev.base + a + 1 + len(tc.args)
			w := makeABC(bytecode.OP_CALL, uint32(a), 0, 2)
			if !s.tryFastStringCharOpen(th, &ev, w, regs) {
				t.Fatalf("%s: tryFastStringCharOpen returned false", tc.name)
			}
			if th.top != wantTop {
				t.Fatalf("%s: th.top = %d, want %d (base=%d maxStack=%d)", tc.name, th.top, wantTop, ev.base, bp.maxStack)
			}
			if !regs[a].IsString() || s.strVal(regs[a]) != tc.want {
				t.Fatalf("%s: got %v, want %q", tc.name, regs[a], tc.want)
			}
		}

		// Also verify tryFastStringCharUnpack restores th.top even if lowered earlier (e.g. OP_NEWTABLE).
		tbl, err := s.NewTable(0, 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := int64(0); i < 3; i++ {
			if err := tbl.RawSetInt(s, i+1, IntValue(65+i)); err != nil {
				t.Fatal(err)
			}
		}
		regs[2] = TableValue(tbl)
		th.top = ev.base + 1 // simulate lowered th.top
		wUnpack := makeABC(bytecode.OP_CALL, 1, 2, 0)
		if !s.tryFastStringCharUnpack(th, &ev, wUnpack, regs) {
			t.Fatalf("tryFastStringCharUnpack returned false")
		}
		if th.top != wantTop {
			t.Fatalf("tryFastStringCharUnpack: th.top = %d, want %d", th.top, wantTop)
		}
		if !regs[0].IsString() || s.strVal(regs[0]) != "ABC" {
			t.Fatalf("tryFastStringCharUnpack: got %v, want %q", regs[0], "ABC")
		}

		// Empty unpack range (i > j) must also restore th.top.
		emptyTbl, err := s.NewTable(0, 0)
		if err != nil {
			t.Fatal(err)
		}
		regs[2] = TableValue(emptyTbl)
		th.top = ev.base + 1
		if !s.tryFastStringCharUnpack(th, &ev, wUnpack, regs) {
			t.Fatalf("tryFastStringCharUnpack(empty) returned false")
		}
		if th.top != wantTop {
			t.Fatalf("tryFastStringCharUnpack(empty): th.top = %d, want %d", th.top, wantTop)
		}
		if !regs[0].IsString() || s.strVal(regs[0]) != "" {
			t.Fatalf("tryFastStringCharUnpack(empty): got %v, want empty string", regs[0])
		}
	})

	t.Run("string_char_open_and_unpack_gc_finalizer_parity", func(t *testing.T) {
		src := `
local finalized = {}
local function make_obj(name)
  return setmetatable({ name = name }, {
    __gc = function(self)
      finalized[#finalized + 1] = self.name
    end
  })
end

local function ret0() end
local function ret1() return 66 end
local function ret_many()
  return 66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,
         97,98,99,100,101,102,103,104,105,106,107,108,109,110,111
end

local empty_t = {}
local one_t = { 66 }
local big_t = {}
for i = 1, 40 do
  big_t[i] = 65 + ((i - 1) % 26)
end

-- Exercise string.char(openret()) and string.char(65, openret()) and
-- string.char(table.unpack(...)) with 0, 1, and >maxStack args in a hot loop,
-- interleaved with collectgarbage(), finalizers, live locals, and subsequent calls.
local function run_case(iter)
  local s0 = string.char(ret0())
  local s1 = string.char(ret1())
  local s1p = string.char(65, ret0())
  local s2p = string.char(65, ret1())
  local sm = string.char(65, ret_many())
  local u0 = string.char(table.unpack(empty_t))
  local u1 = string.char(table.unpack(one_t))
  local ub = string.char(table.unpack(big_t))
  local up0 = string.char(65, table.unpack(empty_t))
  local up1 = string.char(65, table.unpack(one_t))
  local upb = string.char(65, table.unpack(big_t))

  -- Live local allocated after open-arg calls must stay rooted across GC.
  local live = make_obj("live_" .. iter)
  do
    local dead = make_obj("dead_" .. iter)
    local _ = dead.name
  end
  -- Trigger another 0-arg and >maxStack open-arg string.char right before GC.
  local s_zero_before_gc = string.char(ret0())
  local s_big_before_gc = string.char(65, table.unpack(big_t))
  collectgarbage("collect")
  collectgarbage("collect")
  assert(live.name == "live_" .. iter)
  return s0 .. "|" .. s1 .. "|" .. s1p .. "|" .. s2p .. "|" .. #sm .. "|" ..
         u0 .. "|" .. u1 .. "|" .. #ub .. "|" .. up0 .. "|" .. up1 .. "|" .. #upb .. "|" ..
         s_zero_before_gc .. "|" .. #s_big_before_gc .. "|" .. live.name
end

local last
for i = 1, 80 do
  last = run_case(i)
end
collectgarbage("collect")
collectgarbage("collect")

-- Verify all 80 dead objects and all 80 live objects (after loop exit) were finalized.
local dead_count, live_count = 0, 0
for i = 1, #finalized do
  if string.sub(finalized[i], 1, 5) == "dead_" then
    dead_count = dead_count + 1
  elseif string.sub(finalized[i], 1, 5) == "live_" then
    live_count = live_count + 1
  end
end
print(last, dead_count, live_count)
`
		got := runAuditV0324Parity(t, "string_char_open_and_unpack_gc_finalizer_parity", src)
		want := "|B|A|AB|41||B|40|A|AB|41||41|live_80\t80\t80\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("dead_temp_above_maxStack_not_pinned_after_open_string_char", func(t *testing.T) {
		// Specifically verifies that after a >maxStack open-arg call followed by
		// string.char(65, ...), th.top is restored to base+maxStack so GC clears and
		// collects temporary objects that previously sat above maxStack.
		src := `
local collected = 0
local function mk()
  return setmetatable({}, { __gc = function() collected = collected + 1 end })
end
local function push_temps()
  return mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk(),
         mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk()
end
local function sink(...)
  return select("#", ...)
end
local big = {}
for i = 1, 30 do big[i] = 65 + (i % 26) end

local function step()
  -- Put 20 collectible objects high on the stack above maxStack, then drop them.
  local n = sink(push_temps())
  -- Now run open-arg string.char with >maxStack integer args; if th.top stays above
  -- maxStack or stale slots aren't cleared, GC behavior diverges.
  local s = string.char(65, table.unpack(big))
  -- Also run 0-arg open string.char followed by GC.
  local function z() end
  local e = string.char(z())
  collectgarbage("collect")
  return n, #s, #e
end

local rn, rs, re
for i = 1, 60 do
  rn, rs, re = step()
end
collectgarbage("collect")
collectgarbage("collect")
print(rn, rs, re, collected)
`
		got := runAuditV0324Parity(t, "dead_temp_above_maxStack_not_pinned_after_open_string_char", src)
		want := "20\t31\t0\t1200\n"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})
}
