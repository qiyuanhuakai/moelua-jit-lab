package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITNewTableSmallIRActivation(t *testing.T) {
	s, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatalf("NewStateWithLibs: %v", err)
	}
	defer s.Close()
	src := `
		local a = {}
		for i = 1, 256 do a[i] = {x = 0} end
		for i = 1, 2000 do
			local o = {x = i}
			a[i % 256 + 1] = o
		end
		return a[1].x
	`
	cl, err := s.loadChunkString(src, "=esc_small_ir", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	bp := s.boundProtoOf(s.asClosure(cl))
	// Warm once so a is arrGeneric and SETFIELD ICs are populated.
	if _, err := s.Call(cl); err != nil {
		t.Fatalf("exec failed: %v", err)
	}
	fb := &ir.Feedback{
		ArrKinds: map[uint8]uint8{0: uint8(arrGeneric)},
	}
	regs := ir.OptimizeProto(bp.proto, fb, 6, 12, 32)
	sawGuard, sawNew, sawStoreBCE := false, false, false
	for _, r := range regs {
		for _, in := range r.Preheader {
			if !in.Dead && in.Op == ir.OpGuardICAddChain {
				sawGuard = true
			}
		}
		for _, blk := range r.Blocks {
			for _, in := range blk.Insts {
				if in.Dead {
					continue
				}
				if in.Op == ir.OpNewTableSmall {
					sawNew = true
				}
				if in.Op == ir.OpStoreArrTable && in.BCE {
					sawStoreBCE = true
				}
			}
		}
	}
	if !sawGuard || !sawNew || !sawStoreBCE {
		t.Fatalf("expected OpGuardICAddChain+OpNewTableSmall+OpStoreArrTable(BCE), got guard=%v new=%v storeBCE=%v (regs=%d)",
			sawGuard, sawNew, sawStoreBCE, len(regs))
	}
}

func TestJITNewTableSmallNoUnrollDeoptExact(t *testing.T) {
	// Regression: OpNewTableSmall must NOT be unrolled (emitUnrollLoop pre-subtracts
	// factor from cntVal before body deopts on slab page full / GC debt).
	for _, stopGC := range []bool{false, true} {
		prefix := ""
		name := "gc_on"
		if stopGC {
			prefix = `collectgarbage("stop"); `
			name = "gc_stop"
		}
		t.Run(name, func(t *testing.T) {
			src := prefix + `return function()
local N = 524288
local a = {}; for i = 1, N//4 do local o = {x = i}; a[i % 256 + 1] = o end
local s = 0; for i = 1, 256 do s = s + a[i].x end
return s
end`
			s, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatalf("NewStateWithLibs: %v", err)
			}
			defer s.Close()
			s.SetJITEnabled(true)
			cl, err := s.loadChunkString(src, "=esc_unroll_reg", "t", NilValue(), false, false, false)
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			vals, err := s.Call(cl)
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			fn := vals[0]
			for r := 0; r < 6; r++ {
				out, err := s.Call(fn)
				if err != nil {
					t.Fatalf("rep=%d err=%v", r, err)
				}
				if got := out[0].Int(); got != 33521792 {
					t.Fatalf("rep=%d mismatch: got=%d want=33521792", r, got)
				}
			}
		})
	}
}

func TestJITNewTableSmallEscapeParityAndGC(t *testing.T) {
	pucPath := `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"alloc_escape_1field", `
			local a = {}
			for i = 1, 256 do a[i] = {x = 0} end
			for i = 1, 20000 do
				local o = {x = i}
				a[i % 256 + 1] = o
			end
			local s = 0
			for i = 1, 256 do s = s + a[i].x end
			return tostring(s)
		`},
		{"alloc_escape_2fields_mixed", `
			local a = {}
			for i = 1, 128 do a[i] = {x = 0, y = 0.0} end
			for i = 1, 12000 do
				local o = {x = i, y = i * 0.25}
				a[(i & 127) + 1] = o
			end
			local sx, sy = 0, 0.0
			for i = 1, 128 do sx = sx + a[i].x; sy = sy + a[i].y end
			return string.format("%d|%.17g", sx, sy)
		`},
		{"alloc_escape_const_and_bool", `
			local a = {}
			for i = 1, 64 do a[i] = {k = 7, ok = true} end
			for i = 1, 6000 do
				local o = {k = i, ok = (i % 3 == 0)}
				a[(i & 63) + 1] = o
			end
			local s = 0
			for i = 1, 64 do s = s + a[i].k + (a[i].ok and 100 or 1) end
			return tostring(s)
		`},
		{"alloc_escape_gc_barrier_stress", `
			local a = {}
			for i = 1, 256 do a[i] = {x = i, y = i * 0.5} end
			collectgarbage("collect")
			collectgarbage("collect")
			local function fill(base, n)
				for i = 1, n do
					local o = {x = base + i, y = (base + i) * 0.5}
					a[(i & 255) + 1] = o
				end
			end
			for r = 1, 10 do
				fill(r * 1000, 4000)
				collectgarbage("step", 2)
			end
			collectgarbage("collect")
			collectgarbage("collect")
			local sx, sy = 0, 0.0
			for i = 1, 256 do sx = sx + a[i].x; sy = sy + a[i].y end
			return string.format("%d|%.17g", sx, sy)
		`},
		{"alloc_escape_nil_and_liveout_fallback", `
			local a = {}
			local last = nil
			for i = 1, 2000 do
				local o = {x = i}
				a[(i & 31) + 1] = o
				last = o
			end
			local b = {}
			for i = 1, 200 do
				local o = {x = (i % 7 == 0) and nil or i}
				b[(i & 31) + 1] = o
			end
			local sb = 0
			for i = 1, 32 do if b[i].x ~= nil then sb = sb + b[i].x end end
			return string.format("%d|%d", last.x + a[1].x, sb)
		`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sOff, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatalf("NewStateWithLibs(off): %v", err)
			}
			defer sOff.Close()
			sOff.SetJITEnabled(false)
			resOff := runAllocSortLua(t, sOff, tc.src)
			off := sOff.FormatValue(resOff[0])

			sOn, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatalf("NewStateWithLibs(on): %v", err)
			}
			defer sOn.Close()
			sOn.SetJITEnabled(true)
			resOn := runAllocSortLua(t, sOn, tc.src)
			on := sOn.FormatValue(resOn[0])

			if off != on {
				t.Fatalf("mismatch off=%q on=%q", off, on)
			}
			if hasPUC {
				cmd := exec.Command(pucPath, "-e", "print((function() "+tc.src+" end)())")
				out, err := cmd.CombinedOutput()
				if err != nil {
					t.Fatalf("PUC error: %v\n%s", err, out)
				}
				puc := strings.TrimSpace(string(out))
				if on != puc {
					t.Fatalf("PUC mismatch puc=%q jit=%q", puc, on)
				}
			}
		})
	}
}
