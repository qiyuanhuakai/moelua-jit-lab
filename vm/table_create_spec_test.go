package vm

import (
	"math"
	"testing"
)

func TestTableCreateSpecialization(t *testing.T) {
	t.Run("specializes_int_float_bool_in_place", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()

		cl, err := s.LoadChunk([]byte(`
			local ti = table.create(128, 0)
			for i = 1, 128 do ti[i] = i * 3 - 5 end

			local tf = table.create(64, 0)
			tf[1] = -0.0
			tf[2] = 0/0
			tf[3] = 1/0
			for i = 4, 64 do tf[i] = i * 0.5 end

			local tb = table.create(100, 0)
			for i = 1, 100 do tb[i] = (i % 2 == 0) end

			local ts = table.create(32, 0)
			ts[5] = 42

			local tstr = table.create(16, 0)
			tstr[1] = "first"
			tstr[2] = 2

			return ti, tf, tb, ts, tstr
		`), "=tcreate_spec")
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(cl)
		if err != nil {
			t.Fatal(err)
		}
		if len(res) != 5 {
			t.Fatalf("got %d results, want 5", len(res))
		}
		ti := s.AsTable(res[0])
		tf := s.AsTable(res[1])
		tb := s.AsTable(res[2])
		ts := s.AsTable(res[3])
		tstr := s.AsTable(res[4])

		if ti.arrKind != arrInt || ti.arrLen != 128 || ti.arrCap != 128 {
			t.Fatalf("ti: kind=%d len=%d cap=%d", ti.arrKind, ti.arrLen, ti.arrCap)
		}
		if tf.arrKind != arrFloat || tf.arrLen != 64 || tf.arrCap != 64 {
			t.Fatalf("tf: kind=%d len=%d cap=%d", tf.arrKind, tf.arrLen, tf.arrCap)
		}
		if !math.Signbit(tf.arrFloatAt(s.arena, 0)) || !math.IsNaN(tf.arrFloatAt(s.arena, 1)) || !math.IsInf(tf.arrFloatAt(s.arena, 2), 1) {
			t.Fatalf("tf special floats corrupted: %v %v %v", tf.arrFloatAt(s.arena, 0), tf.arrFloatAt(s.arena, 1), tf.arrFloatAt(s.arena, 2))
		}
		if tb.arrKind != arrBool || tb.arrLen != 100 || tb.arrCap != 100 {
			t.Fatalf("tb: kind=%d len=%d cap=%d", tb.arrKind, tb.arrLen, tb.arrCap)
		}
		if ts.arrKind != arrGeneric || ts.arrLen != 5 {
			t.Fatalf("sparse ts: kind=%d len=%d, want generic len=5", ts.arrKind, ts.arrLen)
		}
		if tstr.arrKind != arrGeneric || tstr.arrLen != 2 {
			t.Fatalf("tstr: kind=%d len=%d, want generic len=2", tstr.arrKind, tstr.arrLen)
		}
	})

	t.Run("mixed_promotion_under_tight_memlimit_zero_extra_alloc", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()

		cl, err := s.LoadChunk([]byte(`
			local t = table.create(10000, 0)
			t[1] = 10
			t[2] = 20
			t[3] = 30
			return t, "mixed"
		`), "=tcreate_lim_setup")
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(cl)
		if err != nil {
			t.Fatal(err)
		}
		tbl := s.AsTable(res[0])
		str := res[1]
		if tbl.arrKind != arrInt {
			t.Fatalf("expected arrInt before promotion, got %d", tbl.arrKind)
		}
		// Tight limit: way below allocating a second 160 KB array backing.
		cur := s.MemoryUsage()
		s.SetMemoryLimit(cur + 4096)
		if err := tbl.RawSetInt(s, 4, str); err != nil {
			t.Fatalf("unexpected OOM during in-place promotion: %v", err)
		}
		if tbl.arrKind != arrGeneric || tbl.arrLen != 4 || tbl.arrCap != 10000 {
			t.Fatalf("after promotion: kind=%d len=%d cap=%d", tbl.arrKind, tbl.arrLen, tbl.arrCap)
		}
		for i := int64(1); i <= 3; i++ {
			v := tbl.RawGetInt(s, i)
			if !v.IsInt() || v.Int() != i*10 {
				t.Fatalf("tbl[%d] = %v, want %d", i, v, i*10)
			}
		}
		if v := tbl.RawGetInt(s, 4); !v.IsString() || s.StringData(s.AsString(v)) != "mixed" {
			t.Fatalf("tbl[4] = %v, want mixed", v)
		}
	})

	t.Run("trailing_nil_and_growth_beyond_cap", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()

		cl, err := s.LoadChunk([]byte(`
			local t = table.create(8, 0)
			t[1] = 100
			assert(#t == 1)
			t[1] = nil
			assert(#t == 0 and t[1] == nil)

			for i = 1, 32 do t[i] = i * 2 end
			assert(#t == 32)
			for i = 1, 32 do assert(t[i] == i * 2) end

			local fb = table.create(4, 0)
			fb[1] = true
			fb[2] = false
			fb[3] = 3.5
			assert(fb[1] == true and fb[2] == false and fb[3] == 3.5 and fb[4] == nil)

			local ff = table.create(4, 0)
			ff[1] = -0.0
			ff[2] = "x"
			assert(math.type(ff[1]) == "float" and (1 / ff[1]) == -math.huge and ff[2] == "x")

			return "ok"
		`), "=tcreate_edge")
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(cl)
		if err != nil || len(res) != 1 || s.StringData(s.AsString(res[0])) != "ok" {
			t.Fatalf("res=%v err=%v", res, err)
		}
	})

	t.Run("resize_alloc_clears_autospec", func(t *testing.T) {
		s := NewTestState()
		defer s.Close()
		res := runTableCreateChunk(t, s, false, `return table.create(8, 0)`)
		tbl := s.AsTable(res[0])
		if tbl.extraFlags&tblExtraAutoSpec == 0 {
			t.Fatalf("table.create(8, 0) should arm tblExtraAutoSpec")
		}
		if !tbl.resizeTable(s, true, 16, 0, false, NilValue(), NilValue()) {
			t.Fatalf("resizeTable failed")
		}
		if tbl.arrKind != arrGeneric || tbl.arrCap != 16 || tbl.extraFlags != 0 {
			t.Fatalf("after arrActionAlloc: kind=%d cap=%d extraFlags=%#x", tbl.arrKind, tbl.arrCap, tbl.extraFlags)
		}
	})

	for _, useJIT := range []bool{false, true} {
		name := "interp"
		if useJIT {
			name = "jit"
		}
		t.Run("flag_lifecycle_"+name, func(t *testing.T) {
			if useJIT && !JITSupported() {
				t.Skip("JIT not supported")
			}
			testTableCreateFlagLifecycle(t, useJIT)
		})
	}
}

func runTableCreateChunk(t *testing.T, s *State, useJIT bool, src string) []Value {
	t.Helper()
	if JITSupported() {
		s.SetJITEnabled(useJIT)
	}
	cl, err := s.LoadChunk([]byte(src), "=tcreate_lifecycle")
	if err != nil {
		t.Fatal(err)
	}
	res, err := s.Call(cl)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func testTableCreateFlagLifecycle(t *testing.T, useJIT bool) {
	s := NewTestState()
	defer s.Close()

	// Each helper is warmed with many calls so the JIT variant runs the final call
	// through compiled code (tblSetOOB helper: lSparseInCap / lAppGen).
	res := runTableCreateChunk(t, s, useJIT, `
		local function sparse(t) t[5] = 42; return t end
		local function sparsek(t, k) t[k] = "v"; return t end
		local function boolfill(n)
			local t = table.create(16, 0)
			for i = 1, n do t[i] = (i % 3 == 0) end
			return t
		end
		local function hashed()
			local t = table.create(16, 4)
			t[1] = 1
			return t
		end
		local function hashedfill(n)
			local t = table.create(16, 100)
			for i = 1, n do t[i] = i end
			return t
		end
		local function intfill(n)
			local t = table.create(10000, 0)
			for i = 1, n do t[i] = i end
			return t
		end
		local a, b, c, d, e, f
		for _ = 1, 2000 do
			a = sparse(table.create(32, 0))
			b = sparsek(table.create(32, 0), 7)
			d = hashed()
			e = hashedfill(12)
		end
		for _ = 1, 40 do c = boolfill(256) end
		for _ = 1, 4 do f = intfill(10001) end
		return a, b, c, d, e, f, sparse, boolfill
	`)
	if len(res) != 8 {
		t.Fatalf("got %d results, want 8", len(res))
	}
	if useJIT {
		for _, idx := range []int{6, 7} {
			cl := s.asClosure(res[idx])
			if int(cl.protoIdx) >= len(s.jit.funcs) || s.jit.funcs[cl.protoIdx] == nil {
				t.Fatalf("result %d: helper was not JIT-compiled; test would not cover JIT paths", idx)
			}
		}
	}

	// (a) sparse in-cap generic writes (JIT lSparseInCap) end the auto-spec window.
	for i, want := range []struct {
		len uint32
		key int64
	}{{5, 5}, {7, 7}} {
		tbl := s.AsTable(res[i])
		if tbl.arrKind != arrGeneric || tbl.arrLen != want.len || tbl.extraFlags != 0 {
			t.Fatalf("sparse[%d]: kind=%d len=%d extraFlags=%#x, want generic len=%d flags=0",
				i, tbl.arrKind, tbl.arrLen, tbl.extraFlags, want.len)
		}
		for k := int64(1); k < want.key; k++ {
			if v := tbl.RawGetInt(s, k); !v.IsNil() {
				t.Fatalf("sparse[%d][%d] = %v, want nil", i, k, v)
			}
		}
		if v := tbl.RawGetInt(s, want.key); v.IsNil() {
			t.Fatalf("sparse[%d][%d] is nil", i, want.key)
		}
	}

	// (b) table.create(16, 0) bool fill 1..256 specializes and grows correctly.
	tb := s.AsTable(res[2])
	if tb.arrKind != arrBool || tb.arrLen != 256 || tb.arrCap < 256 || tb.extraFlags != 0 {
		t.Fatalf("boolfill: kind=%d len=%d cap=%d extraFlags=%#x", tb.arrKind, tb.arrLen, tb.arrCap, tb.extraFlags)
	}
	for i := int64(1); i <= 256; i++ {
		if v := tb.RawGetInt(s, i); !v.IsBool() || v.IsTrue() != (i%3 == 0) {
			t.Fatalf("boolfill[%d] = %v", i, v)
		}
	}

	// (c) table.create(16, 4): nrec <= maxShapeProps uses shape record slots (no hash
	// part), so auto-spec still applies; table.create(16, 100) has a real hash part,
	// never arms auto-spec, and its appends (t[1] = 1, ...) stay generic.
	td := s.AsTable(res[3])
	if td.hasHash() || td.arrKind != arrInt || td.arrLen != 1 || td.extraFlags != 0 {
		t.Fatalf("create(16,4): hash=%v kind=%d len=%d extraFlags=%#x", td.hasHash(), td.arrKind, td.arrLen, td.extraFlags)
	}
	if v := td.RawGetInt(s, 1); !v.IsInt() || v.Int() != 1 {
		t.Fatalf("create(16,4)[1] = %v", v)
	}
	te := s.AsTable(res[4])
	if !te.hasHash() || te.arrKind != arrGeneric || te.arrLen != 12 || te.extraFlags != 0 {
		t.Fatalf("create(16,100): hash=%v kind=%d len=%d extraFlags=%#x", te.hasHash(), te.arrKind, te.arrLen, te.extraFlags)
	}
	for i := int64(1); i <= 12; i++ {
		if v := te.RawGetInt(s, i); !v.IsInt() || v.Int() != i {
			t.Fatalf("hashedfill[%d] = %v", i, v)
		}
	}

	// (d) table.create(10000, 0) int fill 1..10001 crosses arrCap (large-span Realloc).
	tf := s.AsTable(res[5])
	if tf.arrKind != arrInt || tf.arrLen != 10001 || tf.arrCap < 10001 || tf.extraFlags != 0 {
		t.Fatalf("intfill: kind=%d len=%d cap=%d extraFlags=%#x", tf.arrKind, tf.arrLen, tf.arrCap, tf.extraFlags)
	}
	for i := int64(1); i <= 10001; i++ {
		if v := tf.RawGetInt(s, i); !v.IsInt() || v.Int() != i {
			t.Fatalf("intfill[%d] = %v", i, v)
		}
	}
}
