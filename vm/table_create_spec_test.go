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
}
